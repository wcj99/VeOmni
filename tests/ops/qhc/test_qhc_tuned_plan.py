"""CPU tests for production tiling and finite, cache-aware UB recovery."""

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec


pytest.importorskip("triton")
from veomni.ops.kernels.qhc import triton_npu as original  # noqa: E402
from veomni.ops.kernels.qhc import triton_tuned as tuned  # noqa: E402


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
DEVICE = torch.device("cpu")
ROWS = 32768


@pytest.fixture(autouse=True)
def clean_plans(monkeypatch):
    """Isolate device sizing and cached plans without initializing an accelerator."""
    monkeypatch.setattr(tuned, "_ub_size", lambda device: 192 * 1024)
    monkeypatch.setattr(tuned, "_num_cores", lambda device: 40)
    caches = [
        getattr(tuned, name)
        for name in (
            "_RMS_FWD_PLAN_CACHE",
            "_RMS_BWD_PLAN_CACHE",
            "_POST_FWD_PLAN_CACHE",
            "_POST_BWD_PLAN_CACHE",
            "_RMS_ROW_CAP",
            "_POST_ROW_CAP",
        )
    ]
    for cache in caches:
        cache.clear()
    yield
    for cache in caches:
        cache.clear()


@pytest.mark.parametrize("backward,rows", [(False, 2), (True, 1)])
def test_original_tiles_are_independent_of_tuning(monkeypatch, backward, rows):
    """Planning the tuned kernels must not change the original Triton tiles."""
    monkeypatch.setattr(original, "_ub_size", lambda device: 192 * 1024)
    monkeypatch.setattr(original, "_num_cores", lambda device: 40)
    direction = "BWD" if backward else "FWD"
    for family in ("RMS", "POST"):
        monkeypatch.setattr(original, f"_{family}_{direction}_PLAN_CACHE", {})
    args = (ROWS, 2560, 2, DEVICE, backward)
    assert tuned._rms_launch_plan(*args)[1] == 2560
    assert tuned._post_launch_plan(*args)[1] == 512
    assert original._rms_launch_plan(*args) == (rows, 4096, 40, False)
    assert original._post_launch_plan(*args) == (1, 4096, 40, False)


@pytest.mark.parametrize("backward,rows", [(False, 4), (True, 2)])
def test_rms_production_width(backward, rows):
    assert tuned._rms_launch_plan(ROWS, 2560, 2, DEVICE, backward) == (rows, 2560, 40, True)


@pytest.mark.parametrize("backward,rows", [(False, 20), (True, 14)])
def test_post_production_width(backward, rows):
    assert tuned._post_launch_plan(ROWS, 2560, 2, DEVICE, backward) == (rows, 512, 40, 5, True)


def test_unsplittable_post_width():
    plan = tuned._post_launch_plan(ROWS, 3001, 2, DEVICE, False)
    assert plan[1:] == (4096, 40, 1, False)


@pytest.mark.parametrize("family", ["rms", "post"])
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize(
    "message",
    ["OutOfResources: unified buffer allocation", "ub overflow, requires 2000000 bits while 1572864 available"],
)
def test_ub_retry_shrinks_cached_plan_and_terminates(family, backward, recover, message):
    planner = getattr(tuned, f"_{family}_launch_plan")
    key_fn = getattr(tuned, f"_{family}_plan_key")
    cap = getattr(tuned, f"_{family.upper()}_ROW_CAP")
    key = (backward, *key_fn(ROWS, 2560, 2, DEVICE))

    def replan():
        return planner(ROWS, 2560, 2, DEVICE, backward)

    initial = replan()
    expected = [initial[0]]
    while expected[-1] > 1:
        expected.append(expected[-1] // 2)
    attempted = []

    def launch(plan):
        attempted.append(plan[0])
        # A stale-cache regression fails promptly instead of hanging the test.
        assert len(attempted) <= len(expected)
        if recover and plan[0] == 1:
            return
        raise RuntimeError(message)

    if recover:
        result = tuned._launch_with_row_fallback(initial, launch, ROWS, DEVICE, replan, cap, key)
        assert result[0] == 1
        assert replan()[0] == 1
    else:
        with pytest.raises(RuntimeError, match="OutOfResources|ub overflow"):
            tuned._launch_with_row_fallback(initial, launch, ROWS, DEVICE, replan, cap, key)
    assert attempted == expected


def test_non_ub_failure_is_not_retried():
    calls = []
    plan = tuned._rms_launch_plan(ROWS, 2560, 2, DEVICE, False)

    def launch(actual):
        calls.append(actual)
        raise RuntimeError("invalid input dtype")

    with pytest.raises(RuntimeError, match="invalid input dtype"):
        tuned._launch_with_row_fallback(plan, launch, ROWS, DEVICE, lambda: plan, {}, ())
    assert calls == [plan]
