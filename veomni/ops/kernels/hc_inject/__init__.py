"""Hyper-connection residual injection with independent eager and NPU rows."""

import torch

from ...platform import NpuKernelRequirement
from ...registry import register_op


def _validate(hyper_input, hidden_states, injection_weights):
    if min(hyper_input.ndim, hidden_states.ndim, injection_weights.ndim) < 2:
        raise ValueError("HC injection inputs must have rank >= 2")
    groups, hidden = injection_weights.shape[-1], hidden_states.shape[-1]
    if groups <= 0 or hidden <= 0:
        raise ValueError("HC injection dimensions must be positive")
    if not (hyper_input.shape[:-1] == hidden_states.shape[:-1] == injection_weights.shape[:-1]):
        raise ValueError("HC injection inputs must have matching leading dimensions")
    if hyper_input.shape[-1] != groups * hidden:
        raise ValueError("HC residual width must equal groups * hidden_size")
    if not (hyper_input.dtype == hidden_states.dtype == injection_weights.dtype):
        raise ValueError("HC injection inputs must have the same dtype")
    if not (hyper_input.device == hidden_states.device == injection_weights.device):
        raise ValueError("HC injection inputs must have the same device")
    if not hyper_input.is_floating_point():
        raise ValueError("HC injection requires floating-point inputs")


def eager(hyper_input, hidden_states, injection_weights):
    """Evaluate the original broadcast multiply followed by residual addition."""
    injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


def triton_wrapper(hyper_input, hidden_states, injection_weights):
    """Run fused first-order HC injection on Ascend, without silent fallback."""
    _validate(hyper_input, hidden_states, injection_weights)
    if hyper_input.device.type not in ("npu", "privateuseone"):
        raise ValueError("Triton HC injection requires Ascend NPU inputs")
    if hyper_input.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Triton HC injection supports float32 and bfloat16")
    if hidden_states.shape[-1] > 4096:
        raise ValueError("Triton HC injection supports hidden_size <= 4096")
    from .triton_npu import hc_inject

    return hc_inject(hyper_input, hidden_states, injection_weights)


register_op("hc_inject", "standard", "eager", wrapper=eager, description="Broadcast HC residual injection")
register_op(
    "hc_inject",
    "standard",
    "triton",
    wrapper=triton_wrapper,
    requirement=NpuKernelRequirement(),
    requires=("triton",),
    description="Ascend fused HC residual injection and gradients",
)
