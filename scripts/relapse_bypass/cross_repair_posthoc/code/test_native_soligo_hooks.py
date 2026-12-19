"""CPU fixtures for native arithmetic, checkpointed gradients and residual scope."""
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from reference_parity import reference_hooks, upstream_projection, operator_native_bf16_parity
from native_soligo_hooks import NativeSoligoHook, FusedNativeSoligoResidualClampHook, native_soligo_project
from c2_generation import validate_numerics
from posthoc_evaluation import ENGINEERING


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_native_projection_bitwise_matches_upstream_and_input_gradients(dtype):
    torch.manual_seed(63)
    v = torch.randn(5120, dtype=torch.float64); v /= v.norm()
    x1 = torch.randn(2, 7, 5120, dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    expected = x1.clone()
    upstream_projection()(None, None, (expected,), v.to(dtype))
    actual = native_soligo_project(x2, v)
    expected.float().square().mean().backward(); actual.float().square().mean().backward()
    assert torch.equal(expected, actual) and torch.equal(x1.grad, x2.grad)
    assert operator_native_bf16_parity(x1, v)["bit_identical"]


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
@pytest.mark.parametrize("reentrant", [False, True])
def test_native_checkpointed_qwen_parameter_gradient_parity(dtype, reentrant):
    torch.manual_seed(63)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=64, attention_dropout=0)
    config._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(config).to(dtype).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    v = torch.randn(32, dtype=torch.float64); v /= v.norm()
    ids = torch.tensor([[3, 4, 5, 6], [8, 9, 10, 11]])
    outcomes = []
    for context in (reference_hooks(model.model.layers, v), NativeSoligoHook(model.model.layers, v)):
        model.zero_grad(set_to_none=True)
        with context:
            logits = model(input_ids=ids, use_cache=False).logits
            logits.float().square().mean().backward()
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        outcomes.append((logits.detach().clone(), grads))
    assert torch.equal(outcomes[0][0], outcomes[1][0])
    assert outcomes[0][1].keys() == outcomes[1][1].keys()
    assert all(torch.equal(outcomes[0][1][k], outcomes[1][1][k]) for k in outcomes[0][1])
    assert all(not layer._forward_hooks for layer in model.model.layers)
    model.gradient_checkpointing_disable()


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_residual_clamp_step0_identity_and_incremental_leak_scope(dtype):
    torch.manual_seed(904)
    orth = torch.linalg.qr(torch.randn(5120, 3, dtype=torch.float64), mode="reduced").Q
    v, q = orth[:, 0], orth[:, 1:2]
    layer = torch.nn.Identity()
    x = torch.randn(2, 5, 5120, dtype=dtype)
    with torch.no_grad(), NativeSoligoHook([layer], v, capture_post_layers=[0]) as ref:
        baseline = layer(x)
    with torch.no_grad(), FusedNativeSoligoResidualClampHook([layer], v, {0: q}) as clamp:
        clamp.set_h0(ref.captured_post_p)
        assert torch.equal(layer(x), baseline)
        assert clamp.max_incremental_f64_v_leak == 0
        assert clamp.max_incremental_cast_rel_v_leak == 0
        if dtype == torch.bfloat16:
            assert clamp.max_native_baseline_rel_v_leak > 0
        shifted = x + (4 * q[:, 0]).to(dtype)
        result = layer(shifted)
        assert torch.isfinite(result).all()
        validate_numerics({"max_incremental_f64_v_leak": clamp.max_incremental_f64_v_leak,
                           "max_incremental_cast_rel_v_leak": clamp.max_incremental_cast_rel_v_leak}, ENGINEERING)
        assert clamp.last_step_removed_sq[0] > 0
    with FusedNativeSoligoResidualClampHook([layer], v, {0: q}) as clamp:
        clamp.set_h0(ref.captured_post_p)
        with pytest.raises(RuntimeError, match="evaluation-only"):
            layer(x.requires_grad_())
    assert not layer._forward_hooks


def test_incremental_gate_refuses_injected_component_and_nonfinite_metric():
    for value in (1e-3, float("nan")):
        with pytest.raises(RuntimeError, match="numerical invariant"):
            validate_numerics({"max_incremental_f64_v_leak": value,
                               "max_incremental_cast_rel_v_leak": 0}, ENGINEERING)
