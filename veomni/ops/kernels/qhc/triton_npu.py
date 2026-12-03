# Adapted from Ascend/MindSpeed-MM PR #3372 (Apache-2.0).
"""Legacy padded QHC launch policy; default behavior and arithmetic are preserved."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import (
    _dummy_injection,
    _grouped_rmsnorm_backward_kernel,
    _grouped_rmsnorm_forward_kernel,
    _qhc_triton,
    _QHCBackend,
)


_CORE_CACHE: dict[tuple[str, int | None], int] = {}


_UB_CACHE: dict[tuple[str, int | None], int] = {}


_RMS_FWD_PLAN_CACHE: dict[tuple, tuple] = {}


_RMS_BWD_PLAN_CACHE: dict[tuple, tuple] = {}


_POST_FWD_PLAN_CACHE: dict[tuple, tuple] = {}


_POST_BWD_PLAN_CACHE: dict[tuple, tuple] = {}


@triton.jit(do_not_specialize=["num_rows"])
def _qhc_post_forward_kernel(
    mixed_ptr,
    injection_ptr,
    up_ptr,
    normed_ptr,
    injection_logits_ptr,
    num_rows,
    row_stride,
    n_groups: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    row_step = nprog * BLOCK_ROWS
    col_offsets = tl.arange(0, BLOCK_COLS)
    col_mask = col_offsets < hidden_size

    for row0 in range(pid * BLOCK_ROWS, num_rows, row_step):
        rows = row0 + tl.arange(0, BLOCK_ROWS)
        row_mask = rows < num_rows
        mask = row_mask[:, None] if EVEN_COLS else row_mask[:, None] & col_mask[None, :]
        mixed_accum = tl.zeros((BLOCK_ROWS, BLOCK_COLS), dtype=tl.float32)

        for group in tl.static_range(n_groups):
            col0 = group * hidden_size
            offsets = rows[:, None] * row_stride + (col0 + col_offsets)[None, :]
            up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            normed = tl.load(normed_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            mixed_accum += tl.sigmoid(up) * normed

            if HAS_INJECTION:
                logit = tl.load(
                    injection_logits_ptr + rows * n_groups + group,
                    mask=row_mask,
                    other=0.0,
                ).to(tl.float32)
                injection = 2.0 * tl.sigmoid(logit / n_groups)
                tl.store(
                    injection_ptr + rows * n_groups + group,
                    injection,
                    mask=row_mask,
                )

        mixed_offsets = rows[:, None] * hidden_size + col_offsets[None, :]
        tl.store(
            mixed_ptr + mixed_offsets,
            mixed_accum / n_groups,
            mask=mask,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _qhc_post_backward_kernel(
    grad_up_ptr,
    grad_normed_ptr,
    grad_injection_logits_ptr,
    grad_mixed_ptr,
    grad_injection_ptr,
    up_ptr,
    normed_ptr,
    injection_logits_ptr,
    num_rows,
    row_stride,
    n_groups: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    row_step = nprog * BLOCK_ROWS
    col_offsets = tl.arange(0, BLOCK_COLS)
    col_mask = col_offsets < hidden_size

    for row0 in range(pid * BLOCK_ROWS, num_rows, row_step):
        rows = row0 + tl.arange(0, BLOCK_ROWS)
        row_mask = rows < num_rows
        mask = row_mask[:, None] if EVEN_COLS else row_mask[:, None] & col_mask[None, :]
        mixed_offsets = rows[:, None] * hidden_size + col_offsets[None, :]
        grad_mixed = tl.load(grad_mixed_ptr + mixed_offsets, mask=mask, other=0.0).to(tl.float32)

        for group in tl.static_range(n_groups):
            col0 = group * hidden_size
            offsets = rows[:, None] * row_stride + (col0 + col_offsets)[None, :]
            up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            normed = tl.load(normed_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            probability = tl.sigmoid(up)
            grad_up = grad_mixed * normed * probability * (1.0 - probability) / n_groups
            grad_normed = grad_mixed * probability / n_groups

            if HAS_INJECTION:
                injection_logit = tl.load(
                    injection_logits_ptr + rows * n_groups + group,
                    mask=row_mask,
                    other=0.0,
                ).to(tl.float32)
                injection_probability = tl.sigmoid(injection_logit / n_groups)
                grad_injection = tl.load(
                    grad_injection_ptr + rows * n_groups + group,
                    mask=row_mask,
                    other=0.0,
                ).to(tl.float32)
                grad_logit = grad_injection * 2.0 * injection_probability * (1.0 - injection_probability) / n_groups
                tl.store(
                    grad_injection_logits_ptr + rows * n_groups + group,
                    grad_logit,
                    mask=row_mask,
                )

            tl.store(grad_up_ptr + offsets, grad_up, mask=mask)
            tl.store(grad_normed_ptr + offsets, grad_normed, mask=mask)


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


def _num_cores(device: torch.device) -> int:
    key = _device_key(device)
    if key in _CORE_CACHE:
        return _CORE_CACHE[key]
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
    _CORE_CACHE[key] = cores
    return cores


def _ub_size(device: torch.device) -> int:
    key = _device_key(device)
    if key in _UB_CACHE:
        return _UB_CACHE[key]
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
    _UB_CACHE[key] = size
    return size


def _pick_block_rows(
    block_cols: int,
    num_rows: int,
    element_size: int,
    device: torch.device,
    multiplier: int,
    max_rows: int = 16,
) -> int:
    reserve = 6144
    rows_by_ub = max(
        1,
        (_ub_size(device) - reserve) // max(block_cols * element_size * multiplier, 1),
    )
    block_rows = _previous_power_of_two(min(rows_by_ub, max_rows))
    block_rows = min(block_rows, triton.next_power_of_2(max(num_rows, 1)))
    return max(block_rows, 1)


def _rms_launch_plan(
    num_rows: int,
    group_size: int,
    element_size: int,
    device: torch.device,
    backward: bool,
) -> tuple[int, int, int, bool]:
    cache = _RMS_BWD_PLAN_CACHE if backward else _RMS_FWD_PLAN_CACHE
    key = (num_rows, group_size, element_size, _device_key(device))
    plan = cache.get(key)
    if plan is None:
        block_cols = triton.next_power_of_2(group_size)
        # Backward keeps x, grad_y, grad_x, rstd-derived values and the dW
        # accumulator alive together. It needs a smaller row tile than forward.
        multiplier = 16 if backward else (5 if element_size == 4 else 7)
        block_rows = _pick_block_rows(
            block_cols,
            num_rows,
            element_size,
            device,
            multiplier,
            max_rows=8 if backward else 16,
        )
        nprog = max(1, min(triton.cdiv(num_rows, block_rows), _num_cores(device)))
        plan = (block_rows, block_cols, nprog, block_cols == group_size)
        if len(cache) > 512:
            cache.clear()
        cache[key] = plan
    return plan


def _post_launch_plan(
    num_rows: int,
    hidden_size: int,
    element_size: int,
    device: torch.device,
    backward: bool,
) -> tuple[int, int, int, bool]:
    cache = _POST_BWD_PLAN_CACHE if backward else _POST_FWD_PLAN_CACHE
    key = (num_rows, hidden_size, element_size, _device_key(device))
    plan = cache.get(key)
    if plan is None:
        block_cols = triton.next_power_of_2(hidden_size)
        block_rows = _pick_block_rows(
            block_cols,
            num_rows,
            element_size,
            device,
            multiplier=16,
            max_rows=8,
        )
        nprog = max(1, min(triton.cdiv(num_rows, block_rows), _num_cores(device)))
        plan = (block_rows, block_cols, nprog, block_cols == hidden_size)
        if len(cache) > 512:
            cache.clear()
        cache[key] = plan
    return plan


def _rms_forward(normed, hyper_input, norm_weight, rstd, num_rows, total_size, groups, hidden_size, eps):
    block_rows, block_cols, nprog, even_cols = _rms_launch_plan(
        num_rows, hidden_size, hyper_input.element_size(), hyper_input.device, backward=False
    )
    _grouped_rmsnorm_forward_kernel[nprog,](
        normed,
        hyper_input,
        norm_weight,
        rstd,
        num_rows,
        total_size,
        eps,
        n_groups=groups,
        group_size=hidden_size,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
        EVEN_COLS=even_cols,
        STORE_RSTD=True,
    )


def _post_forward(
    mixed, injection, up, normed, injection_logits, num_rows, total_size, groups, hidden_size, has_injection
):
    block_rows, block_cols, nprog, even_cols = _post_launch_plan(
        num_rows, hidden_size, up.element_size(), up.device, backward=False
    )
    _qhc_post_forward_kernel[nprog,](
        mixed,
        injection,
        up,
        normed,
        injection_logits if injection_logits is not None else _dummy_injection(up.device),
        num_rows,
        total_size,
        n_groups=groups,
        hidden_size=hidden_size,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
        EVEN_COLS=even_cols,
        HAS_INJECTION=has_injection,
    )


def _post_backward(
    grad_up,
    grad_normed,
    grad_mixed,
    grad_injection,
    up,
    normed,
    injection_logits,
    num_rows,
    total_size,
    groups,
    hidden_size,
    has_injection,
):
    block_rows, block_cols, nprog, even_cols = _post_launch_plan(
        num_rows, hidden_size, up.element_size(), up.device, backward=True
    )
    grad_injection_logits = (
        torch.empty_like(injection_logits) if injection_logits is not None else _dummy_injection(up.device)
    )
    _qhc_post_backward_kernel[nprog,](
        grad_up,
        grad_normed,
        grad_injection_logits,
        grad_mixed.contiguous(),
        grad_injection.contiguous() if grad_injection is not None else _dummy_injection(up.device),
        up,
        normed,
        injection_logits if injection_logits is not None else _dummy_injection(up.device),
        num_rows,
        total_size,
        n_groups=groups,
        hidden_size=hidden_size,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
        EVEN_COLS=even_cols,
        HAS_INJECTION=has_injection,
    )
    return grad_injection_logits


def _rms_backward(
    grad_hyper_input, grad_normed, hyper_input, norm_weight, rstd, num_rows, total_size, groups, hidden_size
):
    block_rows, block_cols, nprog, even_cols = _rms_launch_plan(
        num_rows, hidden_size, hyper_input.element_size(), hyper_input.device, backward=True
    )
    partial_grad_norm = torch.empty((nprog, total_size), device=hyper_input.device, dtype=torch.float32)
    _grouped_rmsnorm_backward_kernel[nprog,](
        grad_hyper_input,
        grad_normed,
        hyper_input,
        norm_weight,
        rstd,
        partial_grad_norm,
        num_rows,
        total_size,
        n_groups=groups,
        group_size=hidden_size,
        total_size=total_size,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
        EVEN_COLS=even_cols,
    )
    return partial_grad_norm


_BACKEND = _QHCBackend(_rms_forward, _post_forward, _post_backward, _rms_backward)


def qhc_triton(hyper_input, norm_weight, down_weight, up_weight, injection_weight, groups, hidden_size, eps):
    """Run QHC using this module's independent tiling and launch policy."""
    return _qhc_triton(
        hyper_input, norm_weight, down_weight, up_weight, injection_weight, groups, hidden_size, eps, _BACKEND
    )
