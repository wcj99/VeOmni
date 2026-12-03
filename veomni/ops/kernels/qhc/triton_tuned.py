# Adapted from Ascend/MindSpeed-MM PR #3372 (Apache-2.0).
"""Opt-in exact-width QHC policy with split post tiles and bounded UB retries."""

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


_MAX_RMS_GROUP_SIZE = 4096


_UB_SAFE_LIMIT = 192 * 1024


_UB_HEADROOM_NUM, _UB_HEADROOM_DEN = 4, 5


_UB_RESERVE = 6144


_UB_FAILURE_MARKERS = (
    "PlanMemory",
    "OutOfResources",
    "unified buffer",
    "UB buffer",
    "ub overflow",
)


_CORE_CACHE: dict[tuple[str, int | None], int] = {}


_UB_CACHE: dict[tuple[str, int | None], int] = {}


_RMS_FWD_PLAN_CACHE: dict[tuple, tuple] = {}


_RMS_BWD_PLAN_CACHE: dict[tuple, tuple] = {}


_POST_FWD_PLAN_CACHE: dict[tuple, tuple] = {}


_POST_BWD_PLAN_CACHE: dict[tuple, tuple] = {}


_RMS_ROW_CAP: dict[tuple, int] = {}


_POST_ROW_CAP: dict[tuple, int] = {}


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
    N_COL_BLOCKS: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
):
    """Qhc post forward kernel."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    row_step = nprog * BLOCK_ROWS
    col_offsets = tl.arange(0, BLOCK_COLS)
    col_mask = col_offsets < hidden_size

    for row0 in range(pid * BLOCK_ROWS, num_rows, row_step):
        rows = row0 + tl.arange(0, BLOCK_ROWS)
        row_mask = rows < num_rows

        # The injection term depends on (row, group) only, so it is computed once
        # per row tile instead of once per column block.
        if HAS_INJECTION:
            for group in tl.static_range(n_groups):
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

        for block in tl.static_range(N_COL_BLOCKS):
            if EVEN_COLS:
                cols = block * BLOCK_COLS + col_offsets
                mask = row_mask[:, None]
            else:
                cols = col_offsets
                mask = row_mask[:, None] & col_mask[None, :]

            mixed_accum = tl.zeros((BLOCK_ROWS, BLOCK_COLS), dtype=tl.float32)

            for group in tl.static_range(n_groups):
                offsets = rows[:, None] * row_stride + (group * hidden_size + cols)[None, :]
                up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                normed = tl.load(normed_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                mixed_accum += tl.sigmoid(up) * normed

            mixed_offsets = rows[:, None] * hidden_size + cols[None, :]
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
    N_COL_BLOCKS: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
):
    """Qhc post backward kernel."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    row_step = nprog * BLOCK_ROWS
    col_offsets = tl.arange(0, BLOCK_COLS)
    col_mask = col_offsets < hidden_size

    for row0 in range(pid * BLOCK_ROWS, num_rows, row_step):
        rows = row0 + tl.arange(0, BLOCK_ROWS)
        row_mask = rows < num_rows

        if HAS_INJECTION:
            for group in tl.static_range(n_groups):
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

        for block in tl.static_range(N_COL_BLOCKS):
            if EVEN_COLS:
                cols = block * BLOCK_COLS + col_offsets
                mask = row_mask[:, None]
            else:
                cols = col_offsets
                mask = row_mask[:, None] & col_mask[None, :]

            mixed_offsets = rows[:, None] * hidden_size + cols[None, :]
            grad_mixed = tl.load(grad_mixed_ptr + mixed_offsets, mask=mask, other=0.0).to(tl.float32)

            for group in tl.static_range(n_groups):
                offsets = rows[:, None] * row_stride + (group * hidden_size + cols)[None, :]
                up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                normed = tl.load(normed_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                probability = tl.sigmoid(up)
                grad_up = grad_mixed * normed * probability * (1.0 - probability) / n_groups
                grad_normed = grad_mixed * probability / n_groups

                tl.store(grad_up_ptr + offsets, grad_up, mask=mask)
                tl.store(grad_normed_ptr + offsets, grad_normed, mask=mask)


def _previous_power_of_two(value: int) -> int:
    """Previous power of two."""
    value = max(int(value), 1)
    return 1 << (value.bit_length() - 1)


def _device_key(device: torch.device) -> tuple[str, int | None]:
    """Device key."""
    return str(device.type), device.index


def _device_properties(device: torch.device):
    """Device properties."""
    try:
        return triton.runtime.driver.active.utils.get_device_properties(device)
    except Exception:
        return None


def _num_cores(device: torch.device) -> int:
    """Num cores."""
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
    """Ub size."""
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
    size = min(size, _UB_SAFE_LIMIT)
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
    """Pick block rows."""
    reserve = 6144
    rows_by_ub = max(
        1,
        (_ub_size(device) - reserve) // max(block_cols * element_size * multiplier, 1),
    )
    block_rows = _previous_power_of_two(min(rows_by_ub, max_rows))
    block_rows = min(block_rows, triton.next_power_of_2(max(num_rows, 1)))
    return max(block_rows, 1)


def _rms_plan_key(num_rows: int, group_size: int, element_size: int, device: torch.device) -> tuple:
    """Rms plan key."""
    return (num_rows, group_size, element_size, _device_key(device))


def _post_plan_key(num_rows: int, hidden_size: int, element_size: int, device: torch.device) -> tuple:
    """Post plan key."""
    return (num_rows, hidden_size, element_size, _device_key(device))


def _is_ub_failure(exc: BaseException) -> bool:
    """Is ub failure."""
    message = str(exc).lower()
    return any(marker.lower() in message for marker in _UB_FAILURE_MARKERS)


def _shrunken_plan(plan: tuple, num_rows: int, cores: int) -> tuple | None:
    """Shrunken plan."""
    block_rows = plan[0] // 2
    if block_rows < 1:
        return None
    nprog = max(1, min(triton.cdiv(num_rows, block_rows), cores))
    return (block_rows, plan[1], nprog, *plan[3:])


def _launch_with_row_fallback(
    plan: tuple,
    launch,
    num_rows: int,
    device: torch.device,
    replan,
    cap: dict,
    cap_key: tuple,
) -> tuple:
    """Run ``launch(plan)``, halving the row tile if the compiler rejects it.

    The row count is derived from the reported buffer size, and that report can be
    optimistic: a device advertising 256 KiB produces a tile that needs 256 KiB
    where the compiler only accepts 192 KiB. Failing there would be a hard error,
    so fall back to a smaller tile and remember the cap for the rest of the run.
    """
    while True:
        try:
            launch(plan)
            return plan
        except Exception as exc:  # noqa: BLE001 - re-raised unless it is a UB miss
            next_plan = _shrunken_plan(plan, num_rows, _num_cores(device)) if _is_ub_failure(exc) else None
            if next_plan is None:
                raise
            cap[cap_key] = min(cap.get(cap_key, plan[0]), next_plan[0])
            replanned = replan()
            if replanned[0] >= plan[0]:
                raise RuntimeError("QHC UB retry failed to shrink its cached plan") from exc
            plan = replanned


def _rms_launch_plan(
    num_rows: int,
    group_size: int,
    element_size: int,
    device: torch.device,
    backward: bool,
) -> tuple[int, int, int, bool]:
    """Rms launch plan."""
    cache = _RMS_BWD_PLAN_CACHE if backward else _RMS_FWD_PLAN_CACHE
    key = _rms_plan_key(num_rows, group_size, element_size, device)
    plan = cache.get(key)
    cap = _RMS_ROW_CAP.get((backward, *key))
    if plan is not None and cap is not None and plan[0] > cap:
        cache.pop(key)
        plan = None
    if plan is None:
        if group_size != triton.next_power_of_2(group_size) and (group_size <= _MAX_RMS_GROUP_SIZE):
            # Tile the group exactly instead of padding it to a power of two.
            # next_power_of_2(2560) = 4096 threw away 37.5% of every vector lane,
            # and because the reduction needs the whole group resident, that
            # padding is what capped the tile at two rows forward and one row
            # backward. Triton-Ascend accepts a non-power-of-two arange bound, so
            # the exact width is both legal and free. Measured on 910B3 at 2560,
            # four rows forward reach 1,054 GB/s and two backward 764 GB/s, against
            # 595 and 366 for the padded tile.
            block_cols = group_size
            # Cost per row in tenths of a byte per column. Backward holds x, grad_y
            # and grad_x at once, so it costs twice as much per row. Scaling by the
            # width keeps narrower groups honest.
            per_row_tenths = 248 if backward else 124
            # Leave the shared tensors and a fifth of the buffer out of the row
            # budget. Sizing the rows so the per-row tensors alone filled the
            # buffer is what made a machine reporting 256 KiB compile a tile that
            # needs 256 KiB where only 192 KiB exists.
            shared = 2 * block_cols * 4
            usable = _ub_size(device) * _UB_HEADROOM_NUM // _UB_HEADROOM_DEN - _UB_RESERVE - shared
            rows_by_ub = max(
                1,
                usable // max(block_cols * per_row_tenths // 10, 1),
            )
            # Never plan past a tile this backend is known to compile. Six rows
            # forward and three backward are proven on 910B3; eight and four fail
            # with a UB error, and a tile that is larger still can hang the
            # compiler instead of failing, so an inflated buffer report must not
            # be allowed to raise the count. The byte model can only lower it.
            block_rows = min(
                rows_by_ub,
                3 if backward else 6,
                triton.next_power_of_2(max(num_rows, 1)),
            )
        else:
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
        cap = _RMS_ROW_CAP.get((backward, *key))
        if cap:
            block_rows = min(block_rows, cap)
        block_rows = max(block_rows, 1)
        nprog = max(1, min(triton.cdiv(num_rows, block_rows), _num_cores(device)))
        plan = (block_rows, block_cols, nprog, block_cols == group_size)
        if len(cache) > 512:
            cache.clear()
        cache[key] = plan
    return plan


_POST_MIN_COL_BLOCK = 64


def _post_col_split(hidden_size: int) -> int:
    """Column blocks that keep every QHC post tile unmasked.

    ``next_power_of_2`` pads the row to 4096 columns for the production width of
    2560 and then masks 37.5% of every vector lane away, while the enlarged tile
    also eats the unified buffer and forces a two-row flight. ``2560`` factors as
    ``5 x 512``, so splitting the row into five unmasked blocks removes both
    costs. Returns 1 when ``hidden_size`` has no power-of-two divisor of at least
    ``_POST_MIN_COL_BLOCK``, which keeps the masked single-block path.
    """
    cols = 1
    while cols * 2 <= hidden_size and hidden_size % (cols * 2) == 0:
        cols *= 2
    if cols < _POST_MIN_COL_BLOCK:
        return 1
    return hidden_size // cols


def _post_launch_plan(
    num_rows: int,
    hidden_size: int,
    element_size: int,
    device: torch.device,
    backward: bool,
) -> tuple[int, int, int, int, bool]:
    """Post launch plan."""
    cache = _POST_BWD_PLAN_CACHE if backward else _POST_FWD_PLAN_CACHE
    key = _post_plan_key(num_rows, hidden_size, element_size, device)
    plan = cache.get(key)
    cap = _POST_ROW_CAP.get((backward, *key))
    if plan is not None and cap is not None and plan[0] > cap:
        cache.pop(key)
        plan = None
    if plan is None:
        n_col_blocks = _post_col_split(hidden_size)
        if n_col_blocks > 1:
            block_cols = hidden_size // n_col_blocks
            # A split tile is element_size * block_cols bytes per row instead of
            # element_size * next_power_of_2(hidden_size), so far more rows fit.
            # The row count is bounded by the measured compile boundary, not by a
            # guess: at the production width forward compiles to twenty-four rows
            # and backward stops at seventeen (eighteen fails), so the plan stops
            # at 20 / 14 - around four fifths of each boundary. Sixteen rows, the
            # previous figure, sat at 91-94% of the buffer and is also slower
            # backward (3,798 us against 3,410 us for fourteen).
            per_col_bytes = 22 if backward else 16
            rows_by_ub = max(1, (_ub_size(device) - _UB_RESERVE) // (block_cols * per_col_bytes))
            max_rows = 14 if backward else 20
        else:
            block_cols = triton.next_power_of_2(hidden_size)
            # The old budget of sixteen live tiles per row forced a single row in
            # flight. Two rows measured 20% faster on 910B3 (352 -> 440 GB/s) and
            # still fit the unified buffer; four rows fail to compile with a UB
            # overflow, so the real figure is ten.
            rows_by_ub = max(
                1,
                (_ub_size(device) - _UB_RESERVE) // (block_cols * element_size * 10),
            )
            max_rows = 8
        block_rows = min(
            rows_by_ub,
            max_rows,
            triton.next_power_of_2(max(num_rows, 1)),
        )
        cap = _POST_ROW_CAP.get((backward, *key))
        if cap:
            block_rows = min(block_rows, cap)
        nprog = max(1, min(triton.cdiv(num_rows, block_rows), _num_cores(device)))
        # A split guarantees every block covers whole columns, so no tile needs a
        # column mask; only the padded single-block path still masks.
        even_cols = n_col_blocks > 1 or block_cols == hidden_size
        plan = (block_rows, block_cols, nprog, n_col_blocks, even_cols)
        if len(cache) > 512:
            cache.clear()
        cache[key] = plan
    return plan


def _rms_forward(normed, hyper_input, norm_weight, rstd, num_rows, total_size, groups, hidden_size, eps):
    element_size = hyper_input.element_size()

    def _launch(plan):
        """Launch."""
        rows, cols, progs, even = plan
        _grouped_rmsnorm_forward_kernel[progs,](
            normed,
            hyper_input,
            norm_weight,
            rstd,
            num_rows,
            total_size,
            eps,
            n_groups=groups,
            group_size=hidden_size,
            BLOCK_ROWS=rows,
            BLOCK_COLS=cols,
            EVEN_COLS=even,
            STORE_RSTD=True,
        )

    _launch_with_row_fallback(
        _rms_launch_plan(num_rows, hidden_size, element_size, hyper_input.device, backward=False),
        _launch,
        num_rows,
        hyper_input.device,
        lambda: _rms_launch_plan(num_rows, hidden_size, element_size, hyper_input.device, backward=False),
        _RMS_ROW_CAP,
        (False,) + _rms_plan_key(num_rows, hidden_size, element_size, hyper_input.device),
    )


def _post_forward(
    mixed, injection, up, normed, injection_logits, num_rows, total_size, groups, hidden_size, has_injection
):
    element_size = up.element_size()

    def _launch(plan):
        """Launch."""
        rows, cols, progs, blocks, even = plan
        _qhc_post_forward_kernel[progs,](
            mixed,
            injection,
            up,
            normed,
            injection_logits if injection_logits is not None else _dummy_injection(up.device),
            num_rows,
            total_size,
            n_groups=groups,
            hidden_size=hidden_size,
            BLOCK_ROWS=rows,
            BLOCK_COLS=cols,
            N_COL_BLOCKS=blocks,
            EVEN_COLS=even,
            HAS_INJECTION=has_injection,
        )

    _launch_with_row_fallback(
        _post_launch_plan(num_rows, hidden_size, element_size, up.device, backward=False),
        _launch,
        num_rows,
        up.device,
        lambda: _post_launch_plan(num_rows, hidden_size, element_size, up.device, backward=False),
        _POST_ROW_CAP,
        (False,) + _post_plan_key(num_rows, hidden_size, element_size, up.device),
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
    grad_injection_logits = (
        torch.empty_like(injection_logits) if injection_logits is not None else _dummy_injection(up.device)
    )
    element_size = up.element_size()

    def _launch(plan):
        """Launch."""
        rows, cols, progs, blocks, even = plan
        _qhc_post_backward_kernel[progs,](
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
            BLOCK_ROWS=rows,
            BLOCK_COLS=cols,
            N_COL_BLOCKS=blocks,
            EVEN_COLS=even,
            HAS_INJECTION=has_injection,
        )

    _launch_with_row_fallback(
        _post_launch_plan(num_rows, hidden_size, element_size, up.device, backward=True),
        _launch,
        num_rows,
        up.device,
        lambda: _post_launch_plan(num_rows, hidden_size, element_size, up.device, backward=True),
        _POST_ROW_CAP,
        (True,) + _post_plan_key(num_rows, hidden_size, element_size, up.device),
    )
    return grad_injection_logits


def _rms_backward(
    grad_hyper_input, grad_normed, hyper_input, norm_weight, rstd, num_rows, total_size, groups, hidden_size
):
    element_size = hyper_input.element_size()
    partial_grad_norm = None

    def _launch(plan):
        """Launch."""
        nonlocal partial_grad_norm
        rows, cols, progs, even = plan
        partial_grad_norm = torch.empty((progs, total_size), device=hyper_input.device, dtype=torch.float32)
        _grouped_rmsnorm_backward_kernel[progs,](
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
            BLOCK_ROWS=rows,
            BLOCK_COLS=cols,
            EVEN_COLS=even,
        )

    _launch_with_row_fallback(
        _rms_launch_plan(num_rows, hidden_size, element_size, hyper_input.device, backward=True),
        _launch,
        num_rows,
        hyper_input.device,
        lambda: _rms_launch_plan(num_rows, hidden_size, element_size, hyper_input.device, backward=True),
        _RMS_ROW_CAP,
        (True,) + _rms_plan_key(num_rows, hidden_size, element_size, hyper_input.device),
    )
    return partial_grad_norm


_BACKEND = _QHCBackend(_rms_forward, _post_forward, _post_backward, _rms_backward)


def qhc_triton(hyper_input, norm_weight, down_weight, up_weight, injection_weight, groups, hidden_size, eps):
    """Run QHC using this module's independent tiling and launch policy."""
    return _qhc_triton(
        hyper_input, norm_weight, down_weight, up_weight, injection_weight, groups, hidden_size, eps, _BACKEND
    )
