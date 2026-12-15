# Copyright 2025 Bytedance Ltd. and/or its affiliates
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


"""standard MoE experts npu implementation."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from .....distributed.moe import cumsum_to_counts, dispatch_to_ep_class
from .....distributed.moe.comm import all_to_all
from .....distributed.moe.moe_utils import sort_chunks_by_idxs
from .....distributed.parallel_state import get_parallel_state
from ..shared.activation import is_silu
from ..shared.swiglu import swiglu_oai


class GmmFunction(torch.autograd.Function):
    """NPU grouped matmul with dgrad and wgrad."""

    @staticmethod
    def forward(ctx, x, weight, group_list):
        """Grouped matmul ``x @ weight`` per expert."""
        import torch_npu

        need_dx, need_dw, _ = ctx.needs_input_grad
        ctx.save_for_backward(x if need_dw else None, weight if need_dx else None)
        ctx.group_list = group_list

        fwd_output = torch_npu.npu_grouped_matmul(
            [x], [weight], bias=None, group_list=group_list, split_item=2, group_type=0, group_list_type=1
        )[0]
        return fwd_output

    @staticmethod
    def backward(ctx, grad_output):
        """Compute only the grouped matmul gradients required by autograd."""
        import torch_npu

        input_tensor, weight = ctx.saved_tensors
        group_list = ctx.group_list

        grad_input = None
        if ctx.needs_input_grad[0]:
            grad_input = torch_npu.npu_grouped_matmul(
                [grad_output],
                [weight.transpose(1, 2)],
                bias=None,
                group_list=group_list,
                split_item=2,
                group_type=0,
                group_list_type=1,
            )[0]

        grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = torch_npu.npu_grouped_matmul(
                [input_tensor.T],
                [grad_output],
                bias=None,
                group_list=group_list,
                split_item=3,
                group_type=2,
                group_list_type=1,
            )[0]

        return grad_input, grad_weight, None


def npu_group_gemm(x, weight, group_list):
    """Apply ``GmmFunction`` to ``(x, weight, group_list)``."""
    output = GmmFunction.apply(x, weight, group_list)
    return output


def _eager_clamped_swiglu(x: torch.Tensor, limit: float) -> torch.Tensor:
    """Apply clamped SwiGLU with eager PyTorch operations."""
    gate, up = x.chunk(2, dim=-1)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def _fc1_weight(
    fc1_1_weight: torch.Tensor | None,
    fc1_2_weight: torch.Tensor | None,
    fc1_1_2_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Resolve split vs merged fc1. Same contract as the eager wrapper."""
    has_merged = fc1_1_2_weight is not None
    has_split = fc1_1_weight is not None or fc1_2_weight is not None
    if has_split == has_merged:
        raise ValueError("Provide either split fc1 weights or merged fc1_1_2_weight, not both or neither.")
    if has_merged:
        return fc1_1_2_weight
    if fc1_1_weight is None or fc1_2_weight is None:
        raise ValueError("Split fc1 mode requires both fc1_1_weight and fc1_2_weight.")
    return torch.cat([fc1_1_weight, fc1_2_weight], dim=1)


def _is_triton_ascend_available() -> bool:
    """Return whether the installed Triton runtime includes the Ascend backend."""
    try:
        from triton._C import libtriton
    except ImportError:
        return False
    return hasattr(libtriton, "ascend")


def _clamped_swiglu(x: torch.Tensor, limit: float) -> torch.Tensor:
    """Use Ascend Triton when available and preserve the eager training fallback."""
    if _is_triton_ascend_available():
        from ..shared.npu_clamped_swiglu import npu_triton_clamped_swiglu

        return npu_triton_clamped_swiglu(x, limit)

    return _eager_clamped_swiglu(x, limit)


def _swiglu(x: torch.Tensor, swiglu_limit: float | None, swiglu_alpha: float | None = None) -> torch.Tensor:
    """NPU SwiGLU, or the clamped path when ``swiglu_limit`` is set."""
    import torch_npu

    if swiglu_alpha is not None:
        gate, up = x.chunk(2, dim=-1)
        if swiglu_limit is not None:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        return swiglu_oai(gate, up, swiglu_alpha)
    if swiglu_limit is None:
        return torch_npu.npu_swiglu(x, dim=-1)
    return _clamped_swiglu(x, swiglu_limit)


def _npu_fused_moe_forward(
    num_experts: int,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    fc1_1_weight: torch.Tensor | None,
    fc1_2_weight: torch.Tensor | None,
    fc2_weight: torch.Tensor,
    fc1_1_2_weight: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
) -> torch.Tensor:
    """NPU single-device fused MoE forward pass (non-EP).

    Accepts either split fc1 weights or a merged fc1_1_2_weight tensor.
    Weights are merged and transposed for the NPU group-gemm kernel.
    """
    import torch_npu

    hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
    permuted_hidden_states, row_ids_map = torch_npu.npu_moe_token_permute(
        hidden_states, selected_experts.to(torch.int32)
    )
    tokens_per_expert = torch.histc(selected_experts, bins=num_experts, min=0, max=num_experts)

    fc1_weight = _fc1_weight(fc1_1_weight, fc1_2_weight, fc1_1_2_weight).transpose(1, 2)
    intermediate_hidden_states = npu_group_gemm(permuted_hidden_states, fc1_weight, tokens_per_expert)
    intermediate_activations = _swiglu(intermediate_hidden_states, swiglu_limit, swiglu_alpha)
    output = npu_group_gemm(intermediate_activations, fc2_weight.transpose(1, 2), tokens_per_expert)
    # NPU unpermute applies routing after fc2. Equivalent for a biasless down
    # projection; bf16 rounding can differ from the pre-fc2 fused order.
    hidden_states = torch_npu.npu_moe_token_unpermute(output, row_ids_map, probs=routing_weights)
    return hidden_states


def _npu_ep_splits(selected_experts: Tensor, num_experts: int, ep_group: dist.ProcessGroup):
    """Count every top-k slot sent by native permute, including repeated expert IDs."""
    ep_size = dist.get_world_size(ep_group)
    if num_experts % ep_size:
        raise ValueError(f"num_experts ({num_experts}) must be divisible by EP size ({ep_size})")
    local_experts = num_experts // ep_size
    start = dist.get_rank(ep_group) * local_experts
    counts = torch.bincount(selected_experts.reshape(-1), minlength=num_experts)
    gathered = counts.new_empty((ep_size, num_experts))
    dist.all_gather_into_tensor(gathered, counts, group=ep_group)
    local_counts = gathered[:, start : start + local_experts]
    # Keep the GMM group list on device. Transfer split metadata once for both
    # all-to-alls and the source-rank <-> local-expert chunk permutations.
    send_counts = counts.view(ep_size, local_experts).sum(dim=1)
    group_list = local_counts.sum(dim=0)
    metadata = torch.cat((send_counts, local_counts.reshape(-1))).cpu()
    splits = metadata[ep_size:].view(ep_size, local_experts)
    return metadata[:ep_size].tolist(), splits.sum(dim=1).tolist(), splits, group_list


def _npu_expert_math(tokens, counts, fc1_weight, fc2_weight, swiglu_limit, swiglu_alpha):
    """Run both grouped GEMMs with per-expert counts (group_list_type=1)."""
    intermediate = npu_group_gemm(tokens, fc1_weight, counts)
    activated = _swiglu(intermediate, swiglu_limit, swiglu_alpha)
    return npu_group_gemm(activated, fc2_weight, counts)


def _npu_expert_math_from_cumsum(tokens, cumsum, *args):
    """Adapt the shared EP dispatcher to Ascend group sizes."""
    return _npu_expert_math(tokens, cumsum_to_counts(cumsum), *args)


def npu_ep_fused_moe_forward(
    num_experts: int,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    fc1_1_weight: torch.Tensor | None,
    fc1_2_weight: torch.Tensor | None,
    fc2_weight: torch.Tensor,
    fc1_1_2_weight: torch.Tensor | None = None,
    ep_group: dist.ProcessGroup | None = None,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
) -> torch.Tensor:
    """Use the shared EP dispatcher unless native Ascend routing is explicitly enabled."""
    fc1_weight = _fc1_weight(fc1_1_weight, fc1_2_weight, fc1_1_2_weight).transpose(1, 2)
    expert_args = (fc1_weight, fc2_weight.transpose(1, 2), swiglu_limit, swiglu_alpha)
    if os.environ.get("VEOMNI_NPU_MOE_NATIVE_EP", "0") != "1":
        return dispatch_to_ep_class(
            _npu_expert_math_from_cumsum, num_experts, routing_weights, selected_experts, hidden_states, *expert_args
        )

    import torch_npu

    if ep_group is None:
        ep_group = get_parallel_state().ep_group
    send, receive, splits, group_list = _npu_ep_splits(selected_experts, num_experts, ep_group)
    tokens, row_ids = torch_npu.npu_moe_token_permute(
        hidden_states.reshape(-1, hidden_states.shape[-1]), selected_experts.to(torch.int32)
    )
    tokens = all_to_all(ep_group, tokens, receive, send)

    # All-to-all yields source-major chunks. GMM needs expert-major chunks.
    ep_size, local_experts = splits.shape
    indices = torch.arange(num_experts, device="cpu")
    by_expert = indices.view(ep_size, local_experts).T.reshape(-1).tolist()
    tokens = sort_chunks_by_idxs(tokens, splits.reshape(-1), by_expert)
    tokens = _npu_expert_math(tokens, group_list, *expert_args)

    by_source = indices.view(local_experts, ep_size).T.reshape(-1).tolist()
    tokens = sort_chunks_by_idxs(tokens, splits.T.reshape(-1), by_source)
    tokens = all_to_all(ep_group, tokens, send, receive)
    return torch_npu.npu_moe_token_unpermute(tokens, row_ids, probs=routing_weights)


def npu_fused_moe_forward(
    num_experts: int,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    fc1_1_weight: torch.Tensor | None,
    fc1_2_weight: torch.Tensor | None,
    fc2_weight: torch.Tensor,
    fc1_1_2_weight: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    assume_distinct_experts: bool = False,  # intentionally unused; see the del below
    swiglu_alpha: float | None = None,
):
    """NPU fused MoE entry. Branches on EP."""
    # Router scores stay float32. Cast before the fused scale so the NPU GEMM
    # does not see an fp32 activation against bf16 weights.
    routing_weights = routing_weights.to(dtype=hidden_states.dtype)
    # ``assume_distinct_experts`` only tightens the grouped-GEMM ``max_M``
    # launch bound in the Triton backend. The NPU group GEMM has no such launch
    # bound to tighten, so the flag is a no-op here.
    del assume_distinct_experts
    # EP comm is outside the Function so all2all is not under no_grad.
    if get_parallel_state().ep_enabled:
        final_hidden_states = npu_ep_fused_moe_forward(
            num_experts,
            routing_weights,
            selected_experts,
            hidden_states,
            fc1_1_weight,
            fc1_2_weight,
            fc2_weight,
            fc1_1_2_weight,
            ep_group=get_parallel_state().ep_group,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
        )
    else:
        final_hidden_states = _npu_fused_moe_forward(
            num_experts,
            routing_weights,
            selected_experts,
            hidden_states,
            fc1_1_weight,
            fc1_2_weight,
            fc2_weight,
            fc1_1_2_weight,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
        )
    return final_hidden_states


def wrapper(
    hidden_states: Tensor,
    routing_weights: Tensor,
    selected_experts: Tensor,
    fc1_1_weight: Tensor,
    fc1_2_weight: Tensor,
    fc2_weight: Tensor,
    fc1_1_2_weight: Tensor,
    *,
    num_experts: int,
    swiglu_limit: float | None = None,
    assume_distinct_experts: bool = False,
    block_size: int = 128,
    dtype: str = "fp8",
    activation: str = "silu",
) -> Tensor:
    """Call the NPU fused MoE path. Empty weights are ``None``."""
    if not is_silu(activation):
        # This kernel computes SiLU inside the grouped GEMM, so another activation has
        # no seam here. The ``eager`` row runs the reference expert loop, which also
        # owns the expert-parallel dispatch those sharded weights need.
        from . import eager as _eager

        return _eager.wrapper(
            hidden_states,
            routing_weights,
            selected_experts,
            fc1_1_weight,
            fc1_2_weight,
            fc2_weight,
            fc1_1_2_weight,
            num_experts=num_experts,
            swiglu_limit=swiglu_limit,
            assume_distinct_experts=assume_distinct_experts,
            block_size=block_size,
            dtype=dtype,
            activation=activation,
        )
    del block_size, dtype
    # Empty tensor = unused layout. Registry args stay tensors.
    return npu_fused_moe_forward(
        num_experts,
        routing_weights,
        selected_experts,
        hidden_states,
        fc1_1_weight if fc1_1_weight.numel() else None,
        fc1_2_weight if fc1_2_weight.numel() else None,
        fc2_weight,
        fc1_1_2_weight if fc1_1_2_weight.numel() else None,
        swiglu_limit=swiglu_limit,
        assume_distinct_experts=assume_distinct_experts,
    )
