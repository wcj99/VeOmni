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

"""Host PLE parity, sparse updates, and resume through the FSDP2 entry point."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed import checkpoint as dcp
from torch.utils.checkpoint import checkpoint

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.launch_utils import torchrun
from veomni.arguments.arguments_types import MixedPrecisionConfig, PLECPUOffloadConfig
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state
from veomni.distributed.torch_parallelize import build_parallelize_model
from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding
from veomni.models.transformers.qwen4_exp.parallel_plan import get_parallel_plan
from veomni.optim.optimizer import build_optimizer
from veomni.utils.device import get_device_type


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = SimpleNamespace(
            ngram_size=3,
            heads_per_ngram=2,
            vocab_size=128,
            ngram_vocab_size_base=11,
            seed=42,
            eos_token_id=2,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=2,
        )
        self.ple = nn.Module()
        self.ple.ple_embedding = Qwen4ExpTextNGramEmbedding(cfg, 32, 0)
        self.proj = nn.Linear(8, 1, bias=False)

    def forward(self, shards, rows, recompute=False):
        def run(shards, rows):
            values = self.ple.ple_embedding._distributed_lookup(shards, rows, output_dtype=self.proj.weight.dtype)
            return self.proj(values)

        return checkpoint(run, shards, rows, use_reentrant=False) if recompute else run(shards, rows)


class _Model(nn.Module):
    _no_split_modules = ["_Block"]

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen4_exp")
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_Block()])

    def get_parallel_plan(self):
        return get_parallel_plan()

    def init_weights(self):
        with torch.no_grad():
            for p in self.parameters():
                p.fill_(0.125)

    def forward(self, shards, rows, recompute=False):
        return self.model.language_model.layers[0](shards, rows, recompute)


def _build(host, frozen=False, weights_path=None, options=None, bf16=False):
    with torch.device("meta"):
        model = _Model()
    return build_parallelize_model(
        model,
        weights_path=weights_path,
        extra_parallel_stream_load=weights_path is not None,
        init_device="meta",
        enable_gradient_checkpointing=False,
        mixed_precision=MixedPrecisionConfig(enable=bf16),
        ple_cpu_offload=host,
        ple_cpu_offload_config=options,
        freeze_ple_embeddings=frozen,
        frozen_ple_dtype="bfloat16" if frozen else None,
    )


def _run_host_ple(tmp_dir, mode="baseline"):
    from veomni.distributed.fsdp2.clip_grad_norm import clip_grad_norm
    from veomni.models.frozen_ple import is_ple_table

    size, rank = dist.get_world_size(), dist.get_rank()
    _init_parallel_state(
        dp_size=size,
        dp_mode="fsdp2",
        device_type=get_device_type(),
        extra_parallel_names=("ple",),
        extra_parallel_sizes=(2,),
        extra_parallel_placement_innermost=(False,),
    )
    options = (
        None
        if mode == "baseline"
        else PLECPUOffloadConfig(
            dedup=True, async_transfer=True, device_sort=mode == "sort", device_merge=mode.startswith("merge")
        )
    )
    bf16 = mode == "merge_bf16"
    host, baseline = _build(True, options=options, bf16=bf16), _build(False, bf16=bf16)
    optimizer = build_optimizer(host, lr=0.01, weight_decay=0.0)
    build_optimizer(baseline, lr=0.01, weight_decay=0.0)
    device = get_device_type()
    shards = torch.tensor([0, 0, 0, 1], device=device)
    local_rows = host.model.language_model.layers[0].ple.ple_embedding.padded_rows_per_shard // 2
    rows = torch.tensor([rank, rank, local_rows + rank, local_rows + rank], device=device)
    hp = {n: p for n, p in host.named_parameters() if is_ple_table(n)}
    bp = dict(baseline.named_parameters())
    for p in hp.values():
        assert p.to_local().device.type == "cpu"
        assert p.to_local().is_pinned()
        assert all(dist.get_backend(p.device_mesh.get_group(dim)) == "gloo" for dim in range(p.device_mesh.ndim))
    # Two microbatches test duplicate IDs and ledger accumulation; checkpoint replay too.
    for recompute in (False, True):
        actual = host(shards, rows, recompute)
        expected = baseline(shards, rows, recompute)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        expected.sum().backward()
    for name, p in hp.items():
        p._ple_row_grad.finalize()
        expected = bp[name].grad.to_local().cpu() if bp[name].grad is not None else torch.zeros_like(p.to_local())
        actual = p._ple_sparse_grad.to_dense() if p._ple_sparse_grad is not None else torch.zeros_like(expected)
        torch.testing.assert_close(actual, expected)
        assert p.grad is None
    torch.testing.assert_close(clip_grad_norm(host, 0.25), clip_grad_norm(baseline, 0.25))
    optimizer.step()
    optimizer.zero_grad()
    assert all(p._ple_sparse_grad is None for p in hp.values())
    state = {"model": host.state_dict(), "optimizer": optimizer.state_dict()}
    dcp.save(state, checkpoint_id=str(Path(tmp_dir) / "checkpoint"))
    resumed = _build(True, options=options, bf16=bf16)
    resumed_opt = build_optimizer(resumed, lr=0.01, weight_decay=0.0)
    state2 = {"model": resumed.state_dict(), "optimizer": resumed_opt.state_dict()}
    dcp.load(state2, checkpoint_id=str(Path(tmp_dir) / "checkpoint"))
    resumed.load_state_dict(state2["model"])
    resumed_opt.load_state_dict(state2["optimizer"])
    for m, opt in ((host, optimizer), (resumed, resumed_opt)):
        m(shards, rows).sum().backward()
        clip_grad_norm(m, 0.25)
        opt.step()
        opt.zero_grad()
    for (name, p), (name2, q) in zip(host.named_parameters(), resumed.named_parameters()):
        assert name == name2
        torch.testing.assert_close(p.to_local().cpu(), q.to_local().cpu(), rtol=0, atol=0)
    # Some owners receive no requests, and one entire table is unused.
    empty_owner_rows = torch.zeros_like(rows)
    host(torch.zeros_like(shards), empty_owner_rows, True).sum().backward()
    clip_grad_norm(host, 0.25)
    optimizer.step()
    optimizer.zero_grad()

    frozen = _build(True, frozen=True, options=options, bf16=bf16)
    frozen_opt = build_optimizer(frozen, lr=0.01, weight_decay=0.0)
    before = [p.to_local().clone() for p in frozen._ple_cpu_params]
    frozen(shards, rows, True).sum().backward()
    clip_grad_norm(frozen, 0.25)
    frozen_opt.step()
    for p, original in zip(frozen._ple_cpu_params, before):
        assert not p.requires_grad and p.dtype == torch.bfloat16
        assert p.to_local().is_pinned() and p._ple_sparse_grad is None
        torch.testing.assert_close(p.to_local(), original, rtol=0, atol=0)

    from safetensors.torch import save_file

    from veomni.models.checkpoint.convert import export_weights

    exported = {name: value.detach().cpu().contiguous() for name, value in export_weights(host)}
    for name, param in hp.items():
        torch.testing.assert_close(exported[name], param.full_tensor(), rtol=0, atol=0)
    hf_path = Path(tmp_dir) / "hf"
    if rank == 0:
        hf_path.mkdir(exist_ok=True)
        save_file(exported, str(hf_path / "model.safetensors"))
    dist.barrier()
    loaded = _build(True, weights_path=str(hf_path), options=options, bf16=bf16)
    for (name, param), (other_name, other) in zip(host.named_parameters(), loaded.named_parameters()):
        assert name == other_name
        torch.testing.assert_close(param.to_local().cpu(), other.to_local().cpu(), rtol=0, atol=0)
    clear_parallel_state()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=4, device="accelerator"))
@pytest.mark.parametrize("mode", ["baseline", "sort", "merge", "merge_bf16"])
def test_host_ple_parity_and_resume(tmp_path, mode):
    torchrun(_run_host_ple, 4, str(tmp_path), mode)


class _TextModel(nn.Module):
    _no_split_modules = ["Qwen4ExpTextDecoderLayer"]

    def __init__(self):
        super().__init__()
        from transformers import Qwen4ExpConfig

        from tests.tools.training_utils import make_eager_ops_config
        from veomni.models.configuration_base import as_veomni_config
        from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel

        self.config = Qwen4ExpConfig.from_pretrained("tests/toy_config/qwen4_exp_toy/config.json")
        # The tiny FP32 fixture uses GDN decoders; native NPU QSA requires BF16 and larger heads.
        self.config.text_config.layer_types = ["linear_attention", "linear_attention"]
        self.config.text_config.ple_layer_ids = [1, 2]
        as_veomni_config(self.config.text_config, validate=False)._set_ops_implementation(make_eager_ops_config())
        self.model = nn.Module()
        self.model.language_model = Qwen4ExpTextModel(self.config.text_config)

    def get_parallel_plan(self):
        return get_parallel_plan()

    def init_weights(self):
        self.model.language_model.init_weights()

    def forward(self, ids, bounds, lengths):
        positions = torch.cat([torch.arange(n, device=ids.device) for n in lengths]).view(1, 1, -1).expand(4, 1, -1)
        if positions.shape[-1] != ids.shape[-1]:
            from veomni.distributed.parallel_state import get_parallel_state

            ps = get_parallel_state()
            positions = positions.chunk(ps.ulysses_size, dim=-1)[ps.ulysses_rank].contiguous()
        return self.model.language_model(
            input_ids=ids,
            position_ids=positions,
            cu_seq_lens_q=bounds,
            packed_seq_lens=lengths,
            use_cache=False,
        ).last_hidden_state


def _run_prefetch_checkpoint(split, sp_size, tmp_dir):
    from accelerate import init_empty_weights
    from safetensors.torch import save_file

    from veomni.distributed.fsdp2.clip_grad_norm import clip_grad_norm

    world = dist.get_world_size()
    _init_parallel_state(
        dp_size=world // sp_size,
        ulysses_size=sp_size,
        dp_mode="fsdp2",
        device_type=get_device_type(),
        extra_parallel_names=("ple",),
        extra_parallel_sizes=(2,),
        extra_parallel_placement_innermost=(False,),
    )
    # A common real checkpoint avoids comparing two independently initialized FSDP shards.
    torch.manual_seed(704)
    source = _TextModel()
    weights_path = Path(tmp_dir) / "initial"
    if dist.get_rank() == 0:
        weights_path.mkdir(parents=True, exist_ok=True)
        save_file(source.state_dict(), str(weights_path / "model.safetensors"))
    del source
    dist.barrier()
    models = []
    for prefetched in (False, True):
        torch.manual_seed(704)
        with init_empty_weights():
            model = _TextModel()
        if prefetched and split:
            from veomni.distributed.async_offload import apply_async_activation_offload

            apply_async_activation_offload(model, ["model.language_model.layers.*"])
        # Explicit tensor prefetch must survive actual HF checkpoint recomputation.
        model = build_parallelize_model(
            model,
            weights_path=str(weights_path),
            init_device="meta",
            enable_gradient_checkpointing=False,
            mixed_precision=MixedPrecisionConfig(enable=False),
            ple_cpu_offload=True,
            ple_cpu_offload_config=PLECPUOffloadConfig(
                dedup=prefetched,
                prefetch=prefetched,
                prefetch_split=prefetched and split,
                async_transfer=prefetched,
                device_merge=prefetched,
            ),
        )
        if prefetched:
            model.model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model.train()
        # The trainer builds the optimizer before clipping; this registers parallel groups.
        build_optimizer(model, lr=0.01, weight_decay=0.0)
        models.append(model)
    baseline, optimized = models
    calls = [0, 0]
    embedding = optimized.model.language_model.layers[0].ple.ple_embedding
    compute_ids = embedding._compute_ngram_ids

    def count_hash(*args, **kwargs):
        calls[0] += 1
        return compute_ids(*args, **kwargs)

    embedding._compute_ngram_ids = count_hash
    block = optimized.model.language_model.layers[0]
    original_forward = block.forward

    def count_forward(*args, **kwargs):
        calls[1] += 1
        return original_forward(*args, **kwargs)

    block.forward = count_forward
    device = get_device_type()
    ids = torch.tensor([[3, 4, 3, 4, 2, 3, 4, 3, 4, 5, 3, 4]], device=device)
    bounds = torch.tensor([0, 5, 12], dtype=torch.int32, device=device)
    if sp_size > 1:
        from veomni.distributed.parallel_state import get_parallel_state

        rank = get_parallel_state().ulysses_rank
        ids = ids.chunk(sp_size, dim=1)[rank].contiguous()
    for _ in range(2):
        actual, expected = optimized(ids, bounds, (5, 7)), baseline(ids, bounds, (5, 7))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        actual.square().sum().backward()
        expected.square().sum().backward()
        if split:
            from veomni.distributed.async_offload import reset_async_activation_offload

            reset_async_activation_offload(optimized)
    assert calls[0] == 2, calls
    assert calls[1] >= 4, calls
    torch.testing.assert_close(clip_grad_norm(optimized, 1.0), clip_grad_norm(baseline, 1.0), atol=1e-4, rtol=1e-4)
    for (name, actual), (other, expected) in zip(optimized.named_parameters(), baseline.named_parameters()):
        assert name == other
        if getattr(actual, "_ple_cpu_offload", False):
            a, b = actual._ple_sparse_grad, expected._ple_sparse_grad
            if a is not None or b is not None:
                torch.testing.assert_close(a.to_dense(), b.to_dense(), atol=1e-5, rtol=1e-4)
        elif actual.grad is not None:
            torch.testing.assert_close(actual.grad.to_local(), expected.grad.to_local(), atol=1e-5, rtol=1e-4)
    clear_parallel_state()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=4, device="accelerator"))
@pytest.mark.parametrize("split,sp_size", [(False, 1), (True, 1)])
def test_host_ple_prefetch_checkpoint(tmp_path, split, sp_size):
    torchrun(_run_prefetch_checkpoint, 4, split, sp_size, str(tmp_path))


def _run_prefetch_sp():
    from veomni.distributed.parallel_state import get_parallel_state

    _init_parallel_state(
        dp_size=2,
        ulysses_size=2,
        dp_mode="fsdp2",
        device_type=get_device_type(),
        extra_parallel_names=("ple",),
        extra_parallel_sizes=(2,),
        extra_parallel_placement_innermost=(False,),
    )
    options = PLECPUOffloadConfig(
        dedup=True, prefetch=True, prefetch_split=True, async_transfer=True, device_merge=True
    )
    baseline, optimized = _build(True), _build(True, options=options)
    rank = get_parallel_state().ulysses_rank
    ids = torch.tensor([[3, 4, 3, 4, 2, 3, 4, 3, 4, 5, 3, 4]], device=get_device_type()).chunk(2, 1)[rank]
    bounds = torch.tensor([0, 5, 12], dtype=torch.int32, device=ids.device)
    outputs = []
    for model in (baseline, optimized):
        embedding = model.model.language_model.layers[0].ple.ple_embedding
        metadata = {"cu_seq_lens_q": bounds, "packed_seq_lens": (5, 7)}
        if model is optimized:
            rows = embedding.prefetch(ids, **metadata).finish()
            output = checkpoint(lambda rows: rows.square().sum(), rows, use_reentrant=False)
        else:
            rows = embedding(ids, None, **metadata)
            output = rows.square().sum()
        outputs.append(rows.detach())
        output.backward()
        for param in model._ple_cpu_params:
            param._ple_row_grad.finalize()
    torch.testing.assert_close(*outputs)
    for a, b in zip(baseline._ple_cpu_params, optimized._ple_cpu_params):
        if a._ple_sparse_grad is not None or b._ple_sparse_grad is not None:
            torch.testing.assert_close(a._ple_sparse_grad.to_dense(), b._ple_sparse_grad.to_dense())
    clear_parallel_state()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=4, device="accelerator"))
def test_host_ple_prefetch_sp():
    torchrun(_run_prefetch_sp, 4)


def _run_staging_fallback(mode):
    from veomni.distributed.fsdp2.clip_grad_norm import clip_grad_norm

    _init_parallel_state(
        dp_size=4,
        dp_mode="fsdp2",
        device_type=get_device_type(),
        extra_parallel_names=("ple",),
        extra_parallel_sizes=(2,),
        extra_parallel_placement_innermost=(False,),
    )
    options = (
        None
        if mode == "baseline"
        else PLECPUOffloadConfig(
            dedup=True,
            async_transfer=True,
            device_merge=mode == "merge",
        )
    )
    models = [_build(True, options=options) for _ in range(2)]
    optimizers = [build_optimizer(model, lr=0.01, weight_decay=0.0) for model in models]
    shards = torch.tensor([0, 0, 1, 1], device=get_device_type())
    rows = torch.tensor([0, 0, 1, 1], device=get_device_type())
    empty = torch.empty
    failures = []

    def fail_pin(*args, **kwargs):
        if kwargs.get("pin_memory", False) and dist.get_rank() == 0:
            failures.append(args[0])
            raise RuntimeError("injected pinned allocation failure")
        return empty(*args, **kwargs)

    outputs = []
    for index, (model, optimizer) in enumerate(zip(models, optimizers)):
        with patch("torch.empty", side_effect=fail_pin if index == 0 else empty):
            output = model(shards, rows, True)
            output.sum().backward()
            clip_grad_norm(model, 0.25)
            optimizer.step()
            optimizer.zero_grad()
        outputs.append(output.detach())
    torch.testing.assert_close(*outputs)
    if dist.get_rank() == 0:
        assert len(failures) >= (1 if mode == "baseline" else 3)
    for a, b in zip(models[0].parameters(), models[1].parameters()):
        torch.testing.assert_close(a.to_local(), b.to_local())
    # Once pinning recovers, the next step must work without stale copy events or gradients.
    for model, optimizer in zip(models, optimizers):
        model(shards, rows).sum().backward()
        clip_grad_norm(model, 0.25)
        optimizer.step()
    for a, b in zip(models[0].parameters(), models[1].parameters()):
        torch.testing.assert_close(a.to_local(), b.to_local())
    clear_parallel_state()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=4, device="accelerator"))
@pytest.mark.parametrize("mode", ["baseline", "transfer", "merge"])
def test_host_ple_staging_fallback(mode):
    torchrun(_run_staging_fallback, 4, mode)
