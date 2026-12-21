# SPDX-License-Identifier: Apache-2.0

"""Distributed checks for the opt-in HyperMulticore expert backend."""

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from scripts.ci.accelerator.launch_plan import from_parameter
from tests.ops.moe_experts.reference import standard_ep_reference
from tests.tools.launch_utils import torchrun
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state
from veomni.ops import VeomniOp
from veomni.ops.kernels.moe_experts.standard.megamoe import close_megamoe_executors
from veomni.utils.device import IS_NPU_AVAILABLE
from veomni.utils.import_utils import is_package_available


def _check_experts(merged, tokens):
    rank = dist.get_rank()
    generator = torch.Generator().manual_seed(tokens)
    experts, hidden, intermediate = 4, 512, 128

    def values(*shape):
        return (torch.randn(shape, generator=generator) * 0.06).bfloat16().to("npu")

    x = values(2, tokens, hidden)
    dy = values(2, tokens, hidden)
    w1 = values(experts, 2 * intermediate, hidden)
    w2 = values(experts, hidden, intermediate)
    scores = torch.rand(2, tokens, experts, generator=generator)
    probs, ids = scores.softmax(-1).topk(2)
    probs, ids = probs.bfloat16().to("npu"), ids.to("npu")
    owned = slice(2 * rank, 2 * (rank + 1))
    inputs = [t.detach().requires_grad_() for t in (x[rank], probs[rank], w1[owned], w2[owned])]
    empty = x.new_empty(0)
    op = VeomniOp("moe_experts", "standard", "megamoe")

    def apply(states, weights, gate_up, down):
        gate, up = (empty, empty) if merged else gate_up.chunk(2, dim=1)
        return op(states, weights, ids[rank], gate, up, down, gate_up if merged else empty, num_experts=experts)

    out = checkpoint(apply, *inputs, use_reentrant=False) if merged else apply(*inputs)
    out.backward(dy[rank])
    ref_x, ref_probs, ref_w1, ref_w2 = [t.float().requires_grad_() for t in (x, probs, w1, w2)]
    reference = standard_ep_reference(
        ref_x.flatten(0, 1),
        ref_probs.flatten(0, 1),
        ids.flatten(0, 1),
        *ref_w1.chunk(2, dim=1),
        ref_w2,
        num_experts=experts,
    ).view_as(x)
    reference.backward(dy.float())
    expected = [ref_x.grad[rank], ref_probs.grad[rank], ref_w1.grad[owned], ref_w2.grad[owned]]
    torch.testing.assert_close(out.float(), reference[rank], atol=5e-4, rtol=4e-2)
    for tensor, grad in zip(inputs, expected):
        torch.testing.assert_close(tensor.grad.float(), grad, atol=5e-4, rtol=4e-2)


def _megamoe_worker():
    _init_parallel_state(dp_size=2, dp_shard_size=2, extra_parallel_sizes=(2,))
    try:
        _check_experts(merged=True, tokens=128)
        _check_experts(merged=False, tokens=73)
    finally:
        close_megamoe_executors()
        clear_parallel_state()


@pytest.mark.launch_plan(provider=from_parameter("world_size"))
@pytest.mark.parametrize("world_size", [2])
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or not is_package_available("hyper_multicore"), reason="requires Ascend MegaMoE"
)
def test_megamoe_ep(world_size):
    """Check post-FC2 routing, all gradients and reuse with fresh weights and token counts."""
    torchrun(_megamoe_worker, world_size)
