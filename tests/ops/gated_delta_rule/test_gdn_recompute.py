"""Exercise GDN checkpoint replay with an independent differentiable core."""

import gc
from contextlib import nullcontext

import pytest
import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops.registry import SavedState, _make_autograd_fn
from veomni.utils.gdn_recompute import GdnReplay, _active_replay, replay_gdn


@pytest.fixture(autouse=True)
def cpu_checkpoint_default():
    previous = DefaultDeviceType.get_device_type()
    DefaultDeviceType.set_device_type("cpu")
    yield
    DefaultDeviceType.set_device_type(previous)


def _operation(calls):
    @replay_gdn
    def core(x):
        calls.append(tuple(x.shape))
        return x.mean(-1), x.tanh(), x.cos(), None

    def forward(x):
        _, output, _, _ = core(x)
        return output, SavedState((x, output), None)

    def backward(grad, saved):
        _, output = saved.tensors
        return (grad * (1 - output.square()),)

    return _make_autograd_fn(forward, backward)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("early_stop", [False, True])
@pytest.mark.parametrize("backwards", [1, 2])
def test_replay_gradients_microbatches_and_retain_graph(early_stop, backwards):
    torch.manual_seed(17)
    inputs = [torch.randn(size, 3) for size in (2, 5)]
    weight = torch.randn(3, 4)
    results = []
    for enabled in (False, True):
        calls = []
        projection_calls = []
        op = _operation(calls)
        replay = GdnReplay()
        xs = [x.clone().requires_grad_() for x in inputs]
        w = weight.clone().requires_grad_()

        def block(x, op=op, w=w, projection_calls=projection_calls):
            projection_calls.append(1)
            return op(x @ w).sin()

        ys = [
            checkpoint(
                block,
                x,
                use_reentrant=False,
                early_stop=early_stop,
                context_fn=replay.contexts if enabled else lambda: (nullcontext(), nullcontext()),
            )
            for x in xs
        ]
        loss = sum(y.square().sum() for y in ys)
        for attempt in range(backwards):
            loss.backward(retain_graph=attempt < backwards - 1)
        results.append(([y.detach() for y in ys], [x.grad for x in xs], w.grad))
        assert len(calls) == (2 if enabled else 2 * (1 + backwards))
        assert len(projection_calls) == 2 * (1 + backwards)
        assert _active_replay.get() is None
        if enabled:
            del loss, ys
            gc.collect()
            assert replay.pool.cached_bytes > 0
    for actual_group, expected_group in zip(results[1][:2], results[0][:2], strict=True):
        for actual, expected in zip(actual_group, expected_group, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(results[1][2], results[0][2], rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_replay_preserves_output_storage_and_cleans_failed_forward():
    replay = GdnReplay()
    calls = []

    @replay_gdn
    def core(x):
        calls.append(1)
        return (x.transpose(0, 1), None)

    x = torch.arange(12.0).reshape(3, 4)
    original = x.clone()
    forward, backward = replay.contexts()
    with torch.no_grad(), forward:
        result, _ = core(x)
        torch.testing.assert_close(result, original.T)
    torch.testing.assert_close(x, original)
    for _ in range(2):
        with torch.no_grad(), backward:
            restored, _ = core(x)
            torch.testing.assert_close(restored, original.T)
    assert len(calls) == 1
    failed, _ = replay.contexts()
    with pytest.raises(RuntimeError, match="intentional"), torch.no_grad(), failed:
        core(x)
        raise RuntimeError("intentional")
    assert _active_replay.get() is None
    assert not failed.tape.entries


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_npu_replay_transfer_gradients_and_storage(dtype):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("NPU required")
    from functools import partial

    from transformers.modeling_layers import GradientCheckpointingLayer

    from veomni.distributed.async_offload import apply_async_activation_offload

    device = torch.device("npu", torch.npu.current_device())
    x_cpu = torch.linspace(-1, 1, 4096).reshape(32, 128).to(dtype)
    reference = x_cpu.clone().requires_grad_()
    reference.tanh().sin().tanh().sin().square().sum().backward()
    x = x_cpu.to(device).requires_grad_()
    calls = []
    op = _operation(calls)
    replay = GdnReplay()

    class Block(GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False, context_fn=replay.contexts)

        def forward(self, hidden_states):
            return op(hidden_states).sin()

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([Block(), Block()])
    apply_async_activation_offload(model, ["layers.*"])
    y = model.layers[1](model.layers[0](x))
    y.square().sum().backward()
    tolerance = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(y.cpu(), x_cpu.tanh().sin().tanh().sin(), rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(x.grad.cpu(), reference.grad, rtol=tolerance, atol=tolerance)
    assert len(calls) == 2
    torch.testing.assert_close(x.detach().cpu(), x_cpu, rtol=0, atol=0)
    del y
    gc.collect()
    assert replay.pool.cached_bytes > 0
