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


"""QSA packed and sequence-parallel selection with reusable metadata."""

from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import VeomniOp
from veomni.utils.device import IS_NPU_AVAILABLE, get_torch_device


def make_indexer(device, implementation):
    """Use exactly separated block scores to check index layout without cutoff ties."""
    projection = torch.nn.Linear(2, 5 * 128, bias=False, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        projection.weight.zero_()
        for head in range(4):
            projection.weight[head * 128, 0] = 1
        projection.weight[4 * 128, 1] = 1
    return SimpleNamespace(
        veomni_qsa_indexer=VeomniOp("qsa_indexer", "compressed", implementation),
        index_kv_heads=1,
        index_n_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=4,
        token_budget=16,
        index_qk_proj=projection,
        q_layernorm=torch.nn.Identity(),
        k_layernorm=torch.nn.Identity(),
        veomni_rope=lambda q, k, cos, sin, **kwargs: (q, k),
    )


def packed_inputs(device, lengths):
    """Return two 64-token rows, including a compression block across the SP cut."""
    hidden = torch.ones(2, 64, 2, dtype=torch.bfloat16, device=device)
    hidden[:, :, 1] = torch.arange(64, device=device) / 4 + 1
    positions = (torch.ones(2, 64, 128, device=device), torch.zeros(2, 64, 128, device=device))
    boundaries = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device=device)
    return hidden, positions, boundaries


def expected_tokens(lengths):
    """Independently enumerate the newest complete blocks plus each causal tail."""
    output = torch.full((2, 64, 19), -1, dtype=torch.int32)
    flat_start = 0
    for length in lengths:
        batch, start = divmod(flat_start, 64)
        for offset in range(length):
            complete = (offset + 1) // 4
            ids = list(range(start + max(0, complete - 4) * 4, start + complete * 4))
            ids += list(range(start + complete * 4, start + offset + 1))
            output[batch, start + offset, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
        flat_start += length
    return output


@pytest.mark.parametrize(
    "implementation",
    [
        pytest.param("eager", marks=pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))),
        pytest.param(
            "cann",
            marks=[
                pytest.mark.launch_plan(provider=LaunchSpec(nproc=1)),
                pytest.mark.skipif(
                    not IS_NPU_AVAILABLE or find_spec("cann_ops_transformer") is None,
                    reason="requires Ascend and CANN",
                ),
            ],
        ),
    ],
)
@pytest.mark.parametrize("lengths", [(64, 64), (9, 31, 24, 35, 29), (1, 2, 61, 3, 61), (2,) * 64])
def test_packed_model_indexer(implementation, lengths, monkeypatch):
    """A cached layout must yield the expected complete blocks and causal tails."""
    from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp as modeling

    device = "npu" if implementation == "cann" else "cpu"
    hidden, positions, boundaries = packed_inputs(device, lengths)
    metadata = modeling.prepare_qsa_metadata(2, 64, 4, 0, 1, hidden.device, boundaries, lengths)

    def unexpected(*args, **kwargs):
        raise AssertionError("Prepared layouts must bypass metadata reconstruction and CANN must skip eager scores")

    monkeypatch.setattr(modeling, "prepare_qsa_metadata", unexpected)
    if implementation == "cann":
        monkeypatch.setattr(torch, "einsum", unexpected)

    # A final cast would hide an int64 promotion at the large concatenation.
    original_cat = torch.cat
    join_dtypes = []

    def record_join(tensors, dim=0, **kwargs):
        if dim == -1 and len(tensors) == 2 and tensors[1].shape == (2, 64, 3):
            join_dtypes.append(tuple(t.dtype for t in tensors))
        return original_cat(tensors, dim=dim, **kwargs)

    monkeypatch.setattr(torch, "cat", record_join)
    actual = modeling.Qwen4ExpTextQSAIndexer.forward(
        make_indexer(device, implementation),
        hidden,
        positions,
        None,
        None,
        cu_seq_lens_q=boundaries,
        packed_seq_lens=lengths,
        qsa_metadata=metadata,
    )
    assert join_dtypes == [(torch.int32, torch.int32)]
    assert actual.dtype == torch.int32 and actual.is_contiguous()
    torch.testing.assert_close(actual.cpu().sort(-1).values, expected_tokens(lengths).sort(-1).values)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_indexer_rejects_int32_overflow():
    """Check the global position guard before any projection or allocation."""
    from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp as modeling

    hidden = torch.empty(1, torch.iinfo(torch.int32).max - 3, 2, device="meta")
    with pytest.raises(ValueError, match="positions must fit int32"):
        modeling.Qwen4ExpTextQSAIndexer.forward(make_indexer("cpu", "eager"), hidden, None, None, None)


def _parallel_cann_worker(rank, world_size, parallelism, endpoint):
    """Check gathered key ranges and query offsets against global token positions."""
    import torch.distributed as dist

    from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state
    from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp as modeling

    get_torch_device().set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", store=endpoint.connect(), rank=rank, world_size=world_size)
    try:
        _init_parallel_state(device_type="npu", **{parallelism: world_size})
        indexer = make_indexer(device, "cann")
        length = 64 // world_size
        shard = slice(rank * length, (rank + 1) * length)
        for lengths in ((64, 64), (9, 31, 24, 35, 29), (1, 2, 61, 3, 61)):
            hidden, positions, boundaries = packed_inputs(device, lengths)
            metadata = modeling.prepare_qsa_metadata(2, length, 4, rank, world_size, device, boundaries, lengths)
            actual = modeling.Qwen4ExpTextQSAIndexer.forward(
                indexer,
                hidden[:, shard].contiguous(),
                tuple(x[:, shard] for x in positions),
                None,
                None,
                cu_seq_lens_q=boundaries,
                packed_seq_lens=lengths,
                qsa_metadata=metadata,
            )
            expected = expected_tokens(lengths)[:, shard]
            torch.testing.assert_close(actual.cpu().sort(-1).values, expected.sort(-1).values)
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or find_spec("cann_ops_transformer") is None, reason="requires Ascend and CANN"
)
@pytest.mark.parametrize("parallelism", ["ulysses_size", "cp_size"])
def test_cann_parallel_packed_indexer(parallelism):
    """Exercise disjoint per-sample keys and unaligned blocks across HCCL ranks."""
    from tests.tools.launch_utils import spawn_with_rendezvous

    if get_torch_device().device_count() < 2:
        pytest.skip("Requires two Ascend devices")
    spawn_with_rendezvous(_parallel_cann_worker, args=(2, parallelism), nprocs=2)
