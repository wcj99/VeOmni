# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU PLE sparse update, global step and distributed checkpoint regressions."""

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.optim.optimizer import MultiOptimizer
from veomni.optim.ple_sparse_adam import CpuSparseAdam


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture(scope="module")
def cpu_mesh(tmp_path_factory):
    owns_group = not dist.is_initialized()
    if owns_group:
        store = dist.FileStore(str(tmp_path_factory.mktemp("ple_sparse_adam") / "store"), 1)
        dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("ple_fsdp", "ple"))
    try:
        yield mesh
    finally:
        if owns_group and dist.is_initialized():
            dist.destroy_process_group()


def _parameter(initial, mesh):
    return torch.nn.Parameter(DTensor.from_local(initial.clone(), mesh, [Shard(1), Shard(0)], run_check=False))


def _empty_grad(shape):
    return torch.sparse_coo_tensor(torch.empty(1, 0, dtype=torch.long), torch.empty(0, shape[1]), shape)


@pytest.mark.parametrize("missing_ledger", [False, True], ids=["empty-coo", "absent-ledger"])
def test_exact_sparse_adam_parity_across_no_hit_step(cpu_mesh, missing_ledger):
    generator = torch.Generator().manual_seed(2026)
    initial = torch.randn(13, 5, generator=generator)
    param = _parameter(initial, cpu_mesh)
    reference = torch.nn.Parameter(initial.clone())
    optimizer = CpuSparseAdam([param], lr=0.03, betas=(0.8, 0.91), eps=1e-6)
    reference_optimizer = torch.optim.SparseAdam([reference], lr=0.03, betas=(0.8, 0.91), eps=1e-6)

    for step in range(5):
        # A shard can have no rows even when other owners update the same table.
        # Its scalar step must still advance for global-step bias correction.
        if step == 2:
            grad = _empty_grad(initial.shape)
        else:
            grad = torch.sparse_coo_tensor(
                torch.tensor([[1, 1, step + 2, 9]]),
                torch.randn(4, 5, generator=generator),
                initial.shape,
            )
        param._ple_sparse_grad = None if step == 2 and missing_ledger else grad
        reference.grad = grad.clone()
        optimizer.step()
        reference_optimizer.step()

        torch.testing.assert_close(param.to_local(), reference, rtol=0, atol=0)
        for name in ("exp_avg", "exp_avg_sq"):
            actual = optimizer.state[param][name]
            assert isinstance(actual, DTensor) and actual.device.type == "cpu"
            torch.testing.assert_close(actual.to_local(), reference_optimizer.state[reference][name], rtol=0, atol=0)
        assert optimizer.state[param]["step"].item() == reference_optimizer.state[reference]["step"]
        assert param.grad is None
        optimizer.zero_grad()
        reference_optimizer.zero_grad()
        assert param._ple_sparse_grad is None

    # An untouched row has neither parameter decay nor moment updates.
    torch.testing.assert_close(param.to_local()[12], initial[12], rtol=0, atol=0)


class _CheckpointModel(torch.nn.Module):
    def __init__(self, mesh):
        super().__init__()
        self.ple = _parameter(torch.arange(20, dtype=torch.float32).reshape(5, 4) / 10, mesh)
        self.dense = torch.nn.Parameter(torch.ones(3))

    def optimizer(self):
        return MultiOptimizer(
            self,
            {
                "ple": CpuSparseAdam([self.ple], lr=0.01, betas=(0.8, 0.91)),
                "non_extra_parallel": torch.optim.AdamW([self.dense], lr=0.01, foreach=False),
            },
            key_names=["ple", "non_extra_parallel"],
        )

    def accumulate(self, empty=False):
        self.ple._ple_sparse_grad = (
            _empty_grad((5, 4))
            if empty
            else torch.sparse_coo_tensor(torch.tensor([[1, 3]]), torch.full((2, 4), 0.2), (5, 4))
        )
        self.dense.grad = torch.full_like(self.dense, 0.3)


def test_multi_optimizer_dcp_resume_matches_next_update(cpu_mesh, tmp_path):
    model = _CheckpointModel(cpu_mesh)
    optimizer = model.optimizer()
    host_optimizer = optimizer.optimizers_dict["ple"]
    assert host_optimizer.state[model.ple]["step"].item() == 0
    optimizer.state_dict()
    # Torch DCP's lazy initialization must not fabricate a host optimizer step.
    assert host_optimizer.state[model.ple]["step"].item() == 0
    for empty in (False, True, False):
        model.accumulate(empty)
        optimizer.step()
        optimizer.zero_grad()

    state = {"model": get_model_state_dict(model), "optimizer": optimizer.state_dict()}
    dcp.save(state, checkpoint_id=tmp_path / "checkpoint")
    restored = _CheckpointModel(cpu_mesh)
    restored_optimizer = restored.optimizer()
    restored_state = {"model": get_model_state_dict(restored), "optimizer": restored_optimizer.state_dict()}
    dcp.load(restored_state, checkpoint_id=tmp_path / "checkpoint")
    set_model_state_dict(restored, restored_state["model"])
    restored_optimizer.load_state_dict(restored_state["optimizer"])

    for candidate, candidate_optimizer in ((model, optimizer), (restored, restored_optimizer)):
        candidate.accumulate()
        candidate_optimizer.step()
        candidate_optimizer.zero_grad()
    torch.testing.assert_close(model.ple.to_local(), restored.ple.to_local(), rtol=0, atol=0)
    torch.testing.assert_close(model.dense, restored.dense, rtol=0, atol=0)
    restored_host_optimizer = restored_optimizer.optimizers_dict["ple"]
    for name in ("exp_avg", "exp_avg_sq"):
        actual = restored_host_optimizer.state[restored.ple][name]
        assert isinstance(actual, DTensor) and actual.device.type == "cpu"
        assert actual.placements == restored.ple.placements
        torch.testing.assert_close(actual.to_local(), host_optimizer.state[model.ple][name].to_local(), rtol=0, atol=0)
    assert restored_host_optimizer.state[restored.ple]["step"].item() == 4
