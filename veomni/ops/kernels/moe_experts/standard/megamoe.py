# SPDX-License-Identifier: Apache-2.0

"""Ascend BF16 routed experts using HyperMulticore's fused EP execution."""

from __future__ import annotations

import torch
from torch import Tensor

from .....distributed.moe.forced_balance import force_balanced_routing
from .....distributed.parallel_state import get_parallel_state
from .....utils.env import get_env
from ..shared.activation import is_silu


# Serial layers with the same EP group and geometry can reuse the parameterless
# executor. Never retain FSDP's materialized weights or a ParallelState here.
_EXECUTORS = {}


def close_megamoe_executors() -> None:
    """Release communication buffers on all ranks before destroying the EP groups."""
    for key in list(_EXECUTORS):
        _EXECUTORS[key].close()
        del _EXECUTORS[key]


def _get_executor(ep_group, device, hidden_size, intermediate_size, num_experts, top_k):
    """Bind an executor to the active EP group, independent of local token count."""
    key = (ep_group, device, hidden_size, intermediate_size, num_experts, top_k)
    if key not in _EXECUTORS:
        from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions

        _EXECUTORS[key] = MegaMoeExperts(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            ep_group=ep_group,
            precision="bf16",
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=False),
        )
    return _EXECUTORS[key]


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
    """Dispatch, compute and combine standard SwiGLU experts using global top-k IDs.

    Pass the current EP-local weights in [expert, out, in] order. HyperMulticore
    owns both collective directions and autograd, including the router gradient.
    VEOMNI_MOE_FORCE_BALANCE=1 substitutes balanced expert IDs for benchmarks.
    """
    del assume_distinct_experts, block_size, dtype
    if not is_silu(activation) or swiglu_limit is not None:
        raise ValueError("megamoe requires standard SwiGLU without clipping")
    state = get_parallel_state()
    if not state.ep_enabled or state.ep_size <= 1 or num_experts <= 0 or num_experts % state.ep_size:
        raise ValueError("megamoe requires EP size > 1 dividing the number of experts")
    if hidden_states.device.type != "npu" or hidden_states.dtype != torch.bfloat16:
        raise ValueError("megamoe requires BF16 NPU inputs")
    if selected_experts.ndim != 2 or selected_experts.shape != routing_weights.shape:
        raise ValueError("megamoe requires matching [tokens, top_k] expert IDs and routing weights")
    if fc1_1_2_weight.numel():
        if fc1_1_weight.numel() or fc1_2_weight.numel():
            raise ValueError("megamoe expects either merged or split gate/up weights")
        gate_up = fc1_1_2_weight
    else:
        if not fc1_1_weight.numel() or fc1_1_weight.shape != fc1_2_weight.shape:
            raise ValueError("megamoe requires matching split gate and up weights")
        gate_up = torch.cat((fc1_1_weight, fc1_2_weight), dim=1)

    hidden_size = hidden_states.shape[-1]
    intermediate_size = fc2_weight.shape[-1]
    local_experts = num_experts // state.ep_size
    if gate_up.shape != (local_experts, 2 * intermediate_size, hidden_size) or fc2_weight.shape != (
        local_experts,
        hidden_size,
        intermediate_size,
    ):
        raise ValueError("megamoe expects EP-local gate/up and down weights in [expert, out, in] layout")
    force_balance = get_env("VEOMNI_MOE_FORCE_BALANCE") == "1"
    if force_balance:
        original_shape = hidden_states.shape
        original_tokens = routing_weights.shape[0]
        hidden_states, routing_weights, selected_experts = force_balanced_routing(
            hidden_states, routing_weights, selected_experts, num_experts, state.ep_size
        )

    executor = _get_executor(
        state.ep_group, hidden_states.device, hidden_size, intermediate_size, num_experts, selected_experts.shape[1]
    )
    output = executor(
        hidden_states.contiguous(),
        selected_experts.contiguous(),
        routing_weights.to(hidden_states.dtype).contiguous(),
        expert_weights=(gate_up.contiguous(), fc2_weight.contiguous()),
    )
    if force_balance:
        return output[:original_tokens].reshape(original_shape)
    return output
