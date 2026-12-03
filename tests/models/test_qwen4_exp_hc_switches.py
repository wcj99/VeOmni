"""CPU model wiring tests for independent, opt-in QHC and HC injection backends."""

from types import SimpleNamespace

import pytest
import torch
import yaml
from torch import nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp as modeling
from veomni.ops import OpsSelection, VeomniOp


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class ScaleSublayer(nn.Module):
    """Replace attention/MoE with local arithmetic to isolate HC model wiring."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, hidden_states, **kwargs):
        """Return a deterministic, differentiable sublayer output."""
        return hidden_states * 0.5


def test_hc_defaults_preserve_existing_selections():
    defaults = OpsImplementationConfig()
    assert defaults.qhc_implementation == "eager"
    assert defaults.hc_inject_implementation == "eager"
    assert defaults.qhc_triton_tuning is False
    existing = OpsImplementationConfig(qhc_implementation="triton")
    assert existing.qhc_implementation == "triton"
    assert existing.hc_inject_implementation == "eager"
    assert existing.qhc_triton_tuning is False


@pytest.mark.parametrize("tuning", [False, True])
@pytest.mark.parametrize("inject_impl", ["eager", "triton"])
def test_decoder_binds_independent_hc_selections(monkeypatch, tuning, inject_impl):
    bound = []
    inject_calls = []

    def bind(op, variant, impl):
        name, kwargs = impl.resolve(None) if isinstance(impl, OpsSelection) else (impl, {})
        bound.append((op, variant, name, kwargs))
        eager = VeomniOp(op, variant, "eager")
        if op != "hc_inject":
            return eager

        def inject(*args, **kwargs):
            inject_calls.append(args)
            return eager(*args, **kwargs)

        inject.impl = impl
        return inject

    monkeypatch.setattr(modeling, "VeomniOp", bind)
    monkeypatch.setattr(modeling, "Qwen4ExpTextGatedDeltaNet", ScaleSublayer)
    monkeypatch.setattr(modeling, "Qwen4ExpTextSparseMoeBlock", ScaleSublayer)
    config = SimpleNamespace(
        layer_types=["linear_attention"],
        ple_layer_ids=[],
        hc_count=2,
        hidden_size=13,
        hc_lowrank=5,
        rms_norm_eps=1e-6,
        ops_config=OpsImplementationConfig(
            qhc_implementation="triton",
            qhc_triton_tuning=tuning,
            hc_inject_implementation=inject_impl,
            rms_norm_implementation="eager",
        ),
    )
    torch.manual_seed(7)
    layer = modeling.Qwen4ExpTextDecoderLayer(config, 0)
    assert ("hc_inject", "standard", inject_impl, {}) in bound
    assert bound.count(("qhc", "standard", "triton", {"tuning": tuning})) == 2
    x = torch.randn(1, 3, 26, requires_grad=True)
    actual = layer(x, position_embeddings=(torch.empty(0), torch.empty(0)))
    assert len(inject_calls) == 2
    expected = x
    for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
        mixed, residual, weights = hc(expected)
        expected = residual + ((mixed * 0.5).unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    params = (x, *layer.parameters())
    actual_grads = torch.autograd.grad(actual.square().sum(), params)
    expected_grads = torch.autograd.grad(expected.square().sum(), params)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("tuning", [False, True])
def test_qhc_tuning_round_trips_as_a_boolean(tuning):
    original = OpsImplementationConfig(qhc_implementation="triton", qhc_triton_tuning=tuning)
    serialized = yaml.safe_load(yaml.safe_dump(original.to_dict()))
    assert serialized["qhc_triton_tuning"] is tuning
    restored = OpsImplementationConfig(**serialized)
    assert restored.qhc_triton_tuning is tuning
    assert restored.qhc_implementation == "triton"
    assert restored.hc_inject_implementation == "eager"


@pytest.mark.parametrize("implementation", ["eager", "ascendc"])
def test_qhc_tuning_rejects_other_backends(implementation):
    with pytest.raises(ValueError, match="qhc_triton_tuning.*triton"):
        OpsImplementationConfig(qhc_implementation=implementation, qhc_triton_tuning=True)


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_qhc_tuning_rejects_non_boolean_values(value):
    with pytest.raises((TypeError, ValueError), match="qhc_triton_tuning.*bool"):
        OpsImplementationConfig(qhc_implementation="triton", qhc_triton_tuning=value)


def test_qhc_model_instances_keep_independent_dispatch(monkeypatch):
    """Exercise real model handles and wrapper dispatch with CPU kernel doubles."""
    import sys
    from dataclasses import replace

    from veomni.ops import registry
    from veomni.ops.kernels import qhc

    original_resolve = registry.resolve_op
    eager_entry = original_resolve("qhc", "standard", "eager")

    def resolve(op, variant, impl=None):
        if op == "qhc" and impl == "triton":
            return replace(eager_entry, impl="triton", wrapper=qhc.triton_wrapper)
        return original_resolve(op, variant, impl)

    monkeypatch.setattr(registry, "resolve_op", resolve)
    monkeypatch.setattr(VeomniOp, "_intern", {})
    calls = []

    def kernel(tuning):
        def run(*args):
            calls.append(tuning)
            return qhc.eager(*args[:5], groups=args[5], hidden_size=args[6], eps=args[7])

        return run

    for name, tuning in (("triton_npu", False), ("triton_tuned", True)):
        monkeypatch.setitem(sys.modules, f"veomni.ops.kernels.qhc.{name}", SimpleNamespace(qhc_triton=kernel(tuning)))
    config = SimpleNamespace(hc_count=2, hidden_size=13, hc_lowrank=5, rms_norm_eps=1e-6)
    config.ops_config = OpsImplementationConfig(qhc_implementation="triton", rms_norm_implementation="eager")
    legacy = modeling.Qwen4ExpTextGatedResidual(config)
    config.ops_config.qhc_triton_tuning = True
    tuned = modeling.Qwen4ExpTextGatedResidual(config)
    assert legacy.veomni_qhc is not tuned.veomni_qhc
    x = torch.randn(1, 3, 26, requires_grad=True)
    outputs = (legacy(x), tuned(x), legacy(x))
    assert calls == [False, True, False]
    loss = sum(result[0].square().sum() + result[2].square().sum() for result in outputs)
    grads = torch.autograd.grad(loss, (x, *legacy.parameters(), *tuned.parameters()))
    assert all(torch.isfinite(grad).all() for grad in grads)
