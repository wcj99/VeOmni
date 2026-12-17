# Adapted from Ascend/MindSpeed-MM PR #3372 (Apache-2.0).
"""Shared QHC normalization kernels and first-order autograd arithmetic.

Backend launch policies are passed per invocation and retained on the autograd
context. The legacy and tuned paths keep independent planners/caches; neither
mutates the other's kernel functions or dispatch state.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


_UB_RESERVE = 6144


def _previous_power_of_two(value: int) -> int:
    value = max(int(value), 1)
    return 1 << (value.bit_length() - 1)


def _device_key(device: torch.device) -> tuple[str, int | None]:
    return str(device.type), device.index


def _device_properties(device: torch.device):
    try:
        return triton.runtime.driver.active.utils.get_device_properties(device)
    except Exception:
        return None


@cache
def _num_cores(device: torch.device) -> int:
    cores = None
    properties = _device_properties(device)
    if properties is not None:
        for name in (
            "num_vectorcore",
            "num_aivectorcore",
            "num_aicore",
            "num_cube_core",
        ):
            value = properties.get(name) if isinstance(properties, dict) else getattr(properties, name, None)
            if value:
                cores = int(value)
                break
    if cores is None:
        cores = 40 if str(device.type) in ("npu", "privateuseone") else 1
    return cores


@cache
def _reported_ub_size(device: torch.device) -> int:
    size = None
    properties = _device_properties(device)
    if properties is not None:
        for name in ("ubsize", "ub_size", "UB_SIZE"):
            value = properties.get(name) if isinstance(properties, dict) else getattr(properties, name, None)
            if value:
                size = int(value)
                break
    if size is None:
        size = 192 * 1024 if str(device.type) in ("npu", "privateuseone") else 64 * 1024
    return size


def _pick_block_rows(
    block_cols: int,
    num_rows: int,
    element_size: int,
    ub_bytes: int,
    multiplier: int,
    max_rows: int = 16,
) -> int:
    rows_by_ub = max(
        1,
        (ub_bytes - _UB_RESERVE) // max(block_cols * element_size * multiplier, 1),
    )
    block_rows = _previous_power_of_two(min(rows_by_ub, max_rows))
    block_rows = min(block_rows, triton.next_power_of_2(max(num_rows, 1)))
    return max(block_rows, 1)


class _QHCBackend(NamedTuple):
    """Immutable launch callbacks for one QHC tiling policy."""

    rms_forward: Callable
    post_forward: Callable
    post_backward: Callable
    rms_backward: Callable


_DUMMY_INJECTION: dict[tuple[str, int | None], torch.Tensor] = {}


@triton.jit(do_not_specialize=["num_rows"])
def _grouped_rmsnorm_forward_kernel(
    y_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    num_rows,
    row_stride,
    eps,
    n_groups: tl.constexpr,
    group_size: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    STORE_RSTD: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    row_step = nprog * BLOCK_ROWS
    col_offsets = tl.arange(0, BLOCK_COLS)
    col_mask = col_offsets < group_size

    for group in tl.static_range(n_groups):
        col0 = group * group_size
        gamma = 1.0 + tl.load(
            weight_ptr + col0 + col_offsets,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)
        group_rstd_ptr = rstd_ptr + group * num_rows
        for row0 in range(pid * BLOCK_ROWS, num_rows, row_step):
            rows = row0 + tl.arange(0, BLOCK_ROWS)
            row_mask = rows < num_rows
            mask = row_mask[:, None] if EVEN_COLS else row_mask[:, None] & col_mask[None, :]
            offsets = rows[:, None] * row_stride + (col0 + col_offsets)[None, :]
            x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            variance = tl.sum(x * x, axis=1) / group_size
            rstd = 1.0 / tl.sqrt(variance + eps)
            y = x * rstd[:, None] * gamma[None, :]
            tl.store(y_ptr + offsets, y, mask=mask)
            if STORE_RSTD:
                tl.store(group_rstd_ptr + rows, rstd, mask=row_mask)


@triton.jit(do_not_specialize=["num_rows"])
def _grouped_rmsnorm_backward_kernel(
    grad_x_ptr,
    grad_y_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    partial_grad_weight_ptr,
    num_rows,
    row_stride,
    n_groups: tl.constexpr,
    group_size: tl.constexpr,
    total_size: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    EVEN_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    row_step = nprog * BLOCK_ROWS
    col_offsets = tl.arange(0, BLOCK_COLS)
    col_mask = col_offsets < group_size

    for group in tl.static_range(n_groups):
        col0 = group * group_size
        gamma = 1.0 + tl.load(
            weight_ptr + col0 + col_offsets,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)
        group_rstd_ptr = rstd_ptr + group * num_rows
        grad_weight_accum = tl.zeros((BLOCK_COLS,), dtype=tl.float32)

        for row0 in range(pid * BLOCK_ROWS, num_rows, row_step):
            rows = row0 + tl.arange(0, BLOCK_ROWS)
            row_mask = rows < num_rows
            mask = row_mask[:, None] if EVEN_COLS else row_mask[:, None] & col_mask[None, :]
            offsets = rows[:, None] * row_stride + (col0 + col_offsets)[None, :]
            x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            grad_y = tl.load(grad_y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(group_rstd_ptr + rows, mask=row_mask, other=0.0)
            grad_normalized = grad_y * gamma[None, :]
            dot = tl.sum(grad_normalized * x, axis=1)
            grad_x = rstd[:, None] * grad_normalized - x * dot[:, None] * (
                rstd[:, None] * rstd[:, None] * rstd[:, None] / group_size
            )
            grad_weight_accum += tl.sum(grad_y * x * rstd[:, None], axis=0)
            tl.store(grad_x_ptr + offsets, grad_x, mask=mask)

        tl.store(
            partial_grad_weight_ptr + pid * total_size + col0 + col_offsets,
            grad_weight_accum,
            mask=col_mask,
        )


def _dummy_injection(device: torch.device) -> torch.Tensor:
    key = _device_key(device)
    value = _DUMMY_INJECTION.get(key)
    if value is None:
        value = torch.zeros(1, dtype=torch.float32, device=device)
        _DUMMY_INJECTION[key] = value
    return value


def _linear_backward(grad_output, input_tensor, weight):
    grad_input = grad_output @ weight
    grad_weight = grad_output.reshape(-1, grad_output.shape[-1]).transpose(0, 1) @ input_tensor.reshape(
        -1, input_tensor.shape[-1]
    )
    return grad_input, grad_weight


def _scaled_silu_backward(grad_output, preactivation, groups):
    scaled = preactivation / groups
    sigmoid = torch.sigmoid(scaled)
    grad_scaled = sigmoid * (1.0 + scaled * (1.0 - sigmoid))
    return grad_output * grad_scaled / groups


class _QHCFusedFunction(torch.autograd.Function):
    """First-order fused QHC autograd with native projection GEMMs."""

    @staticmethod
    def forward(
        ctx, hyper_input, norm_weight, down_weight, up_weight, injection_weight, groups, hidden_size, eps, backend
    ):
        """Compute grouped normalization, native GEMMs and fused gating."""
        ctx.backend = backend
        hyper_input = hyper_input.contiguous()
        num_rows = hyper_input.numel() // hyper_input.shape[-1]
        total_size = hyper_input.shape[-1]
        normed = torch.empty_like(hyper_input)
        rstd = torch.empty((groups, num_rows), device=hyper_input.device, dtype=torch.float32)
        if num_rows:
            backend.rms_forward(normed, hyper_input, norm_weight, rstd, num_rows, total_size, groups, hidden_size, eps)
        down = F.linear(normed, down_weight)
        activated = F.silu(down / groups)
        up = F.linear(activated, up_weight)
        has_injection = injection_weight is not None
        if has_injection:
            injection_logits = F.linear(normed, injection_weight)
        else:
            injection_logits = None
        mixed = up.new_empty((*up.shape[:-1], hidden_size))
        injection = up.new_empty((*up.shape[:-1], groups)) if has_injection else _dummy_injection(up.device)
        if num_rows:
            backend.post_forward(
                mixed,
                injection,
                up,
                normed,
                injection_logits,
                num_rows,
                total_size,
                groups,
                hidden_size,
                has_injection,
            )
        saved = [hyper_input, normed, rstd, down, activated, up, norm_weight, down_weight, up_weight]
        if injection_logits is not None:
            saved.append(injection_logits)
            saved.append(injection_weight)
        ctx.save_for_backward(*saved)
        ctx.has_injection = has_injection
        ctx.groups = groups
        ctx.hidden_size = hidden_size
        ctx.total_size = total_size
        ctx.num_rows = num_rows
        if has_injection:
            return (mixed, injection)
        return mixed

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_mixed, grad_injection=None):
        """Differentiate the fused QHC outputs."""
        saved = ctx.saved_tensors
        hyper_input, normed, rstd, down, activated, up, norm_weight, down_weight, up_weight = saved[:9]
        if ctx.has_injection:
            injection_logits, injection_weight = saved[9:11]
        else:
            injection_logits = None
            injection_weight = None
        grad_up = torch.empty_like(up)
        grad_normed = torch.empty_like(normed)
        if ctx.num_rows:
            grad_injection_logits = ctx.backend.post_backward(
                grad_up,
                grad_normed,
                grad_mixed,
                grad_injection,
                up,
                normed,
                injection_logits,
                ctx.num_rows,
                ctx.total_size,
                ctx.groups,
                ctx.hidden_size,
                ctx.has_injection,
            )
        else:
            grad_injection_logits = torch.empty_like(injection_logits) if ctx.has_injection else None
        grad_activated = grad_up @ up_weight
        grad_up_weight = grad_up.reshape(-1, up.shape[-1]).transpose(0, 1) @ activated.reshape(-1, activated.shape[-1])
        grad_down = _scaled_silu_backward(grad_activated, down, ctx.groups)
        grad_normed_down, grad_down_weight = _linear_backward(grad_down, normed, down_weight)
        grad_normed += grad_normed_down
        if ctx.has_injection:
            grad_normed_injection, grad_injection_weight = _linear_backward(
                grad_injection_logits, normed, injection_weight
            )
            grad_normed += grad_normed_injection
        else:
            grad_injection_weight = None
        grad_hyper_input = torch.empty_like(hyper_input)
        if ctx.num_rows:
            partial_grad_norm = ctx.backend.rms_backward(
                grad_hyper_input,
                grad_normed,
                hyper_input,
                norm_weight,
                rstd,
                ctx.num_rows,
                ctx.total_size,
                ctx.groups,
                ctx.hidden_size,
            )
            grad_norm_weight = partial_grad_norm.sum(dim=0).to(norm_weight.dtype)
        else:
            grad_norm_weight = torch.zeros_like(norm_weight)
        return (
            grad_hyper_input,
            grad_norm_weight,
            grad_down_weight,
            grad_up_weight,
            grad_injection_weight,
            None,
            None,
            None,
            None,
        )


def _qhc_triton(hyper_input, norm_weight, down_weight, up_weight, injection_weight, groups, hidden_size, eps, backend):
    """Apply shared QHC math with an invocation-local backend launch policy."""
    if hyper_input.device.type not in ("npu", "privateuseone"):
        raise ValueError("Triton QHC requires NPU inputs")
    return _QHCFusedFunction.apply(
        hyper_input, norm_weight, down_weight, up_weight, injection_weight, groups, hidden_size, eps, backend
    )
