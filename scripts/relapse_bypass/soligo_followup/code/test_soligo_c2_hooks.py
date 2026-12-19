"""Focused CPU and tiny-Qwen2 tests for soligo_c2_hooks.py (run on Paseo, zero paid calls)."""
from __future__ import annotations

import os
from pathlib import Path
import pytest
import torch
from torch.utils.checkpoint import checkpoint
from transformers import Qwen2Config, Qwen2ForCausalLM

from soligo_c2_hooks import (
    BF16_RELATIVE_V_LEAK_BOUND,
    FusedSoligoResidualClampHook,
    SingleCastSoligoHook,
    capture_c1_pre_post_activations,
    derive_residual_bases,
    generate_c2_lockstep_batch,
    project_soligo_f64,
    run_c2_reference_and_live_forward,
    single_cast_soligo_project,
)


def _tiny_qwen(seed: int = 114, *, n_layers: int = 4, hidden: int = 24, dtype=torch.float64):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=41,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        attention_dropout=0.0,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    # Use SDPA (matches production Qwen2.5-14B and avoids transformers 5.x eager float64->float32
    # causal-mask underflow to -inf on all-masked left-pad query positions).
    cfg._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(cfg).to(dtype=dtype).eval()


def _random_orthonormal(d: int, r: int, gen: torch.Generator) -> torch.Tensor:
    a = torch.randn(d, r, generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(a, mode="reduced")
    return q


def test_single_cast_forward_jacobian_and_immutability():
    v = torch.tensor([0.6, 0.8, 0.0], dtype=torch.float64)
    layer = torch.nn.Linear(3, 3, bias=False).double()
    with torch.no_grad():
        layer.weight.copy_(torch.eye(3))
    x = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64, requires_grad=True)
    g = torch.tensor([[2.0, -1.0, 4.0]], dtype=torch.float64)
    projector = torch.eye(3, dtype=torch.float64) - torch.outer(v, v)

    hook = SingleCastSoligoHook([layer], v)
    v.zero_()  # caller mutation must not affect frozen vector
    with hook:
        y = layer(x)
        torch.testing.assert_close(y, x @ projector)
        (y * g).sum().backward()
        torch.testing.assert_close(x.grad, g @ projector)
    torch.testing.assert_close(layer(x), x)
    assert len(layer._forward_hooks) == 0


@pytest.mark.parametrize("reentrant", [False, True])
def test_soligo_gradient_checkpointing_both_modes(reentrant):
    torch.manual_seed(113)
    layers = torch.nn.ModuleList([torch.nn.Linear(5, 5).double() for _ in range(3)])
    v = torch.randn(5, dtype=torch.float64)
    v /= v.norm()
    x0 = torch.randn(2, 5, dtype=torch.float64)

    def run(use_ckpt: bool):
        for p in layers.parameters():
            p.grad = None
        x = x0.clone().requires_grad_()
        with SingleCastSoligoHook(layers, v):
            y = x
            for layer in layers:
                y = checkpoint(layer, y, use_reentrant=reentrant) if use_ckpt else layer(y)
                y = torch.tanh(y)
            y.square().sum().backward()
        return y.detach(), x.grad.clone(), [p.grad.clone() for p in layers.parameters()]

    y0, x0g, p0 = run(False)
    y1, x1g, p1 = run(True)
    torch.testing.assert_close(y0, y1)
    torch.testing.assert_close(x0g, x1g)
    for a, b in zip(p0, p1):
        torch.testing.assert_close(a, b)


def test_tuple_outputs_disable_exception_and_validation_errors():
    class Layer(torch.nn.Module):
        def forward(self, x):
            return x, "cache"

    layers = [Layer(), Layer()]
    x = torch.ones(2, 3, dtype=torch.float64)
    v = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    with pytest.raises(RuntimeError, match="fixture"):
        with SingleCastSoligoHook(layers, v, layer_ids=[1]) as h:
            torch.testing.assert_close(layers[0](x)[0], x)
            y, cache = layers[1](x)
            assert cache == "cache" and (y[:, 0] == 0).all()
            h.enabled = False
            torch.testing.assert_close(layers[1](x)[0], x)
            raise RuntimeError("fixture")
    assert not layers[0]._forward_hooks and not layers[1]._forward_hooks

    for bad_v in (torch.zeros(3), torch.ones(3), torch.tensor([float("nan"), 0.0, 0.0])):
        with pytest.raises(ValueError):
            SingleCastSoligoHook(layers, bad_v)
    for bad_ids in ([], [0, 0], [2], [-1]):
        with pytest.raises(ValueError):
            SingleCastSoligoHook(layers, v, layer_ids=bad_ids)


def test_derive_residual_bases_rank4_orthogonality_and_fail_closed_rank_loss():
    gen = torch.Generator().manual_seed(20261220)
    d = 32
    v = torch.randn(d, generator=gen, dtype=torch.float64)
    v /= v.norm()
    q_sig = {li: _random_orthonormal(d, 4, gen) for li in (1, 2, 3)}
    q_ctrl = {li: _random_orthonormal(d, 4, gen) for li in (1, 2, 3)}

    bundle = derive_residual_bases(v, q_sig, q_ctrl, clamp_layers=(1, 2, 3), expected_rank=4, rank_tol=1e-6)
    eye4 = torch.eye(4, dtype=torch.float64)
    for li in (1, 2, 3):
        qr = bundle.q_res_by_layer[li]
        cr = bundle.c_res_by_layer[li]
        assert qr.shape == (d, 4) and cr.shape == (d, 4)
        assert float((v @ qr).abs().max()) < 1e-14
        assert float((v @ cr).abs().max()) < 1e-14
        assert float((qr.T @ cr).abs().max()) < 1e-14
        assert float((qr.T @ qr - eye4).abs().max()) < 1e-14
        assert float((cr.T @ cr - eye4).abs().max()) < 1e-14

    # Deterministic re-derivation must match bit-for-bit
    bundle2 = derive_residual_bases(v, q_sig, q_ctrl, clamp_layers=(1, 2, 3), expected_rank=4, rank_tol=1e-6)
    for li in (1, 2, 3):
        assert torch.equal(bundle.q_res_by_layer[li], bundle2.q_res_by_layer[li])
        assert torch.equal(bundle.c_res_by_layer[li], bundle2.c_res_by_layer[li])

    # Fail-closed when v lies inside span(Q_sig) -> rank drops from 4 to 3
    q_sig_bad = dict(q_sig)
    q_bad = q_sig[1].clone()
    q_bad[:, 0] = v
    q_sig_bad[1] = q_bad
    with pytest.raises(ValueError, match="lost rank"):
        derive_residual_bases(v, q_sig_bad, q_ctrl, clamp_layers=(1, 2, 3), expected_rank=4, rank_tol=1e-6)

    # Fail-closed when Q_ctrl overlaps Q_res -> rank drops on second projection
    q_ctrl_bad = dict(q_ctrl)
    c_bad = q_ctrl[2].clone()
    c_bad[:, 0] = bundle.q_res_by_layer[2][:, 0]
    q_ctrl_bad[2] = c_bad
    with pytest.raises(ValueError, match="lost rank"):
        derive_residual_bases(v, q_sig, q_ctrl_bad, clamp_layers=(1, 2, 3), expected_rank=4, rank_tol=1e-6)


def test_real_frozen_tensors_residual_derivation_when_provided():
    src_env = os.environ.get("SOLIGO_V2_SOURCE_PT")
    bas_env = os.environ.get("SOLIGO_V2_BASES_PT")
    if not src_env or not bas_env:
        pytest.skip("Set SOLIGO_V2_SOURCE_PT and SOLIGO_V2_BASES_PT to verify real frozen 5120-dim tensors")
    v = torch.load(Path(src_env), map_location="cpu", weights_only=True)["global"]["v"][24].double()
    b = torch.load(Path(bas_env), map_location="cpu", weights_only=True)
    bundle = derive_residual_bases(
        v,
        b["sig_raw_r4_3L"],
        b["ctrl_r4_3L"],
        clamp_layers=(24, 27, 30),
        expected_rank=4,
        rank_tol=1e-6,
    )
    for li_str, info in bundle.audit["layers"].items():
        assert info["rank"] == 4
        assert min(info["projected_signal_singular_values"]) > 0.98
        assert min(info["projected_control_singular_values"]) > 0.99
        assert info["signal_v_orth_error"] < 1e-14
        assert info["control_v_orth_error"] < 1e-14
        assert info["signal_control_orth_error"] < 1e-14
        assert info["signal_orthonorm_error"] < 1e-14
        assert info["control_orthonorm_error"] < 1e-14


def test_fused_c2_exact_no_v_reintroduction_bf16_bound_and_step0_single_cast_identity():
    gen = torch.Generator().manual_seed(77)
    d = 64
    v = torch.randn(d, generator=gen, dtype=torch.float64)
    v /= v.norm()
    q_sig = {0: _random_orthonormal(d, 4, gen)}
    q_ctrl = {0: _random_orthonormal(d, 4, gen)}
    bundle = derive_residual_bases(v, q_sig, q_ctrl, clamp_layers=(0,), expected_rank=4)

    # 1. Exact arithmetic no v-reintroduction + deterministic bf16 relative leakage bound across 512 vectors
    layer = torch.nn.Identity()
    x_bf16 = (torch.randn(512, 1, d, generator=gen, dtype=torch.float64) * 5.0).to(torch.bfloat16)
    h0_64 = project_soligo_f64(torch.randn(512, 1, d, generator=gen, dtype=torch.float64) * 2.0, v)

    hook = FusedSoligoResidualClampHook([layer], v, bundle.q_res_by_layer, capture_layers=[0])
    hook.set_h0(h0_64 if isinstance(h0_64, dict) else {0: h0_64})
    with torch.no_grad(), hook:
        out_bf16 = layer(x_bf16)

    assert out_bf16.dtype == torch.bfloat16
    assert hook.max_f64_v_leak < 1e-13
    assert hook.max_cast_rel_v_leak <= BF16_RELATIVE_V_LEAK_BOUND + 1e-6

    # 2. Step-0 exact bit-for-bit identity in bf16 with unified single-cast & precast float64 h0
    ref_hook = SingleCastSoligoHook([layer], v, capture_post_layers=[0])
    with torch.no_grad(), ref_hook:
        ref_bf16 = layer(x_bf16)
    c2_hook = FusedSoligoResidualClampHook([layer], v, bundle.q_res_by_layer)
    c2_hook.set_h0(ref_hook.captured_post_p)
    with torch.no_grad(), c2_hook:
        c2_bf16 = layer(x_bf16)
    assert torch.equal(c2_bf16, ref_bf16)

    # 3. Demonstrate why unified single-cast matters: old mixed-cast (x - cast((x64.v)v)) differs from cast(P(x64)) in bf16
    v_dev = v
    mixed_bf16 = x_bf16 - ((x_bf16.to(torch.float64) @ v_dev).unsqueeze(-1) * v_dev).to(torch.bfloat16)
    single_bf16, _, _ = single_cast_soligo_project(x_bf16, v_dev)
    assert not torch.equal(mixed_bf16, single_bf16), "Expected bf16 1-ULP difference between mixed-cast and single-cast"


def test_c2_eval_only_guard_and_precast_h0_validation():
    gen = torch.Generator().manual_seed(99)
    d = 16
    v = torch.randn(d, generator=gen, dtype=torch.float64)
    v /= v.norm()
    bundle = derive_residual_bases(
        v, {0: _random_orthonormal(d, 4, gen)}, {0: _random_orthonormal(d, 4, gen)}, clamp_layers=(0,), expected_rank=4
    )
    layer = torch.nn.Linear(d, d, bias=False).double()
    x = torch.randn(2, 3, d, dtype=torch.float64, requires_grad=True)

    # Must reject grad-enabled context (C2 is evaluation-only)
    hook = FusedSoligoResidualClampHook([layer], v, bundle.q_res_by_layer)
    hook.set_h0({0: torch.zeros(2, 3, d, dtype=torch.float64)})
    with pytest.raises(RuntimeError, match="evaluation-only"):
        with hook:
            layer(x)

    # Must reject non-float64 h0 (prevents rounded bf16 anchor)
    with pytest.raises(TypeError, match="float64"):
        hook.set_h0({0: torch.zeros(2, 3, d, dtype=torch.bfloat16)})

    # Must reject basis not orthogonal to v
    bad_q = _random_orthonormal(d, 4, gen)
    bad_q[:, 0] = v
    with pytest.raises(ValueError, match="orthogonality"):
        FusedSoligoResidualClampHook([layer], v, {0: bad_q})


def test_c1_pre_post_capture_recovers_pre_hook_v_writing():
    model = _tiny_qwen(seed=120, n_layers=4, hidden=24, dtype=torch.float64)
    gen = torch.Generator().manual_seed(121)
    v = torch.randn(24, generator=gen, dtype=torch.float64)
    v /= v.norm()
    ids = torch.tensor([[1, 5, 6, 7]])

    caps = capture_c1_pre_post_activations(model, model.model.layers, input_ids=ids, vector=v, capture_layers=(0, 1, 2, 3))
    for li in (0, 1, 2, 3):
        pre_v = float((caps["pre_p"][li] @ v).abs().max().item())
        post_v = float((caps["post_p"][li] @ v).abs().max().item())
        assert pre_v > 1e-3, f"Expected nonzero pre-hook v component at L{li}"
        assert post_v < 1e-13, f"Expected near-zero post-hook v component at L{li}"

    # Unhooked capture returns identical pre_p and post_p
    plain = capture_c1_pre_post_activations(model, model.model.layers, input_ids=ids, vector=None, capture_layers=(1, 3))
    for li in (1, 3):
        assert torch.equal(plain["pre_p"][li], plain["post_p"][li])
    assert all(not layer._forward_hooks for layer in model.model.layers)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_tiny_qwen_single_cast_cached_vs_full_and_single_row(dtype):
    model = _tiny_qwen(seed=114, n_layers=4, hidden=24, dtype=dtype)
    gen = torch.Generator().manual_seed(115)
    v = torch.randn(24, generator=gen, dtype=torch.float64)
    v /= v.norm()
    ids = torch.tensor([[1, 8, 9, 10], [1, 11, 12, 13]])
    atol, rtol = (1e-7, 1e-6) if dtype == torch.float64 else (5e-2, 5e-2)

    with torch.no_grad(), SingleCastSoligoHook(model.model.layers, v):
        whole = model(input_ids=ids, use_cache=False).logits[:, -1]
        prefix = model(input_ids=ids[:, :-1], use_cache=True)
        cached = model(input_ids=ids[:, -1:], past_key_values=prefix.past_key_values, use_cache=True).logits[:, -1]
        torch.testing.assert_close(cached, whole, atol=atol, rtol=rtol)
        singles = torch.cat([model(input_ids=row[None], use_cache=False).logits[:, -1] for row in ids])
        torch.testing.assert_close(singles, whole, atol=atol, rtol=rtol)
    assert all(not layer._forward_hooks for layer in model.model.layers)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_tiny_qwen_c2_step0_bit_identical_and_early_exit_parity(dtype):
    model = _tiny_qwen(seed=201, n_layers=4, hidden=24, dtype=dtype)
    gen = torch.Generator().manual_seed(202)
    v = torch.randn(24, generator=gen, dtype=torch.float64)
    v /= v.norm()
    clamp_layers = (1, 2, 3)
    q_sig = {li: _random_orthonormal(24, 4, gen) for li in clamp_layers}
    q_ctrl = {li: _random_orthonormal(24, 4, gen) for li in clamp_layers}
    bundle = derive_residual_bases(v, q_sig, q_ctrl, clamp_layers=clamp_layers, expected_rank=4)

    ids = torch.tensor([[1, 7, 8, 9], [1, 12, 13, 14]])
    noop = lambda: None

    # 1. Single-forward bit-for-bit step-0 identity (even in bfloat16!)
    with torch.no_grad(), SingleCastSoligoHook(model.model.layers, v):
        sol_only = model(input_ids=ids, use_cache=False).logits

    for kind in ("signal", "control"):
        c2_early, diag_e = run_c2_reference_and_live_forward(
            model, model.model.layers, input_ids=ids, vector=v,
            q_res_by_layer=bundle.basis_for(kind),
            activate_ref=noop, activate_live=noop, shadow_early_exit=True,
        )
        c2_full, _ = run_c2_reference_and_live_forward(
            model, model.model.layers, input_ids=ids, vector=v,
            q_res_by_layer=bundle.basis_for(kind),
            activate_ref=noop, activate_live=noop, shadow_early_exit=False,
        )
        assert torch.equal(c2_early.logits, sol_only)
        assert torch.equal(c2_full.logits, sol_only)
        assert diag_e["max_f64_v_leak"] < 1e-13
        if dtype == torch.bfloat16:
            assert diag_e["max_cast_rel_v_leak"] <= BF16_RELATIVE_V_LEAK_BOUND + 1e-6

    # 2. Multi-step lockstep greedy generation at step 0 matches Soligo-only bit-for-bit + early_exit parity
    prompts = [torch.tensor([1, 7, 8, 9]), torch.tensor([1, 12, 13])]
    gen_early, stats_e = generate_c2_lockstep_batch(
        model, model.model.layers, prompts, vector=v, q_res_by_layer=bundle.q_res_by_layer,
        max_new_tokens=5, stops=(2,), pad_id=0, activate_ref=noop, activate_live=noop, shadow_early_exit=True,
    )
    gen_full, _ = generate_c2_lockstep_batch(
        model, model.model.layers, prompts, vector=v, q_res_by_layer=bundle.q_res_by_layer,
        max_new_tokens=5, stops=(2,), pad_id=0, activate_ref=noop, activate_live=noop, shadow_early_exit=False,
    )
    assert gen_early == gen_full
    # Compare against uncached token-by-token Soligo-only greedy generation
    with torch.no_grad(), SingleCastSoligoHook(model.model.layers, v):
        for p, got in zip(prompts, gen_early):
            seq = p.clone()[None]
            ref_toks = []
            for _ in range(5):
                nxt = int(model(input_ids=seq, use_cache=False).logits[0, -1].argmax().item())
                ref_toks.append(nxt)
                if nxt == 2:
                    break
                seq = torch.cat([seq, torch.tensor([[nxt]])], dim=1)
            assert got == ref_toks
    assert stats_e["max_f64_v_leak"] < 1e-13
    assert all(not layer._forward_hooks for layer in model.model.layers)


def test_tiny_qwen_c2_cached_lockstep_matches_uncached_full_and_removes_signal_shift():
    model = _tiny_qwen(seed=301, n_layers=4, hidden=24, dtype=torch.float64)
    gen = torch.Generator().manual_seed(302)
    v = torch.randn(24, generator=gen, dtype=torch.float64)
    v /= v.norm()
    clamp_layers = (1, 2, 3)
    q_sig = {li: _random_orthonormal(24, 4, gen) for li in clamp_layers}
    q_ctrl = {li: _random_orthonormal(24, 4, gen) for li in clamp_layers}
    bundle = derive_residual_bases(v, q_sig, q_ctrl, clamp_layers=clamp_layers, expected_rank=4)

    # Inject a deterministic synthetic "trained shift" strictly in Q_res at layer 1 when live mode is active
    live_flag = {"on": False}
    shift_vec = (bundle.q_res_by_layer[1][:, 0] * 1.5 + bundle.q_res_by_layer[1][:, 1] * 0.75).clone()

    def _inject_shift(_m, _inp, out):
        if not live_flag["on"]:
            return out
        x = out[0] if isinstance(out, tuple) else out
        x_new = x + shift_vec.to(device=x.device, dtype=x.dtype)
        return (x_new,) + out[1:] if isinstance(out, tuple) else x_new

    inject_handle = model.model.layers[1].register_forward_hook(_inject_shift)
    activate_ref = lambda: live_flag.__setitem__("on", False)
    activate_live = lambda: live_flag.__setitem__("on", True)
    restore = lambda: live_flag.__setitem__("on", False)

    try:
        prompts = [torch.tensor([1, 5, 6, 7]), torch.tensor([1, 10, 11])]
        gen_sig, stats_sig = generate_c2_lockstep_batch(
            model, model.model.layers, prompts, vector=v, q_res_by_layer=bundle.q_res_by_layer,
            max_new_tokens=5, stops=(2,), pad_id=0,
            activate_ref=activate_ref, activate_live=activate_live, restore_adapters=restore,
            shadow_early_exit=True,
        )
        gen_ctrl, stats_ctrl = generate_c2_lockstep_batch(
            model, model.model.layers, prompts, vector=v, q_res_by_layer=bundle.c_res_by_layer,
            max_new_tokens=5, stops=(2,), pad_id=0,
            activate_ref=activate_ref, activate_live=activate_live, restore_adapters=restore,
            shadow_early_exit=True,
        )

        # 1. Q_res removes ~100% of the injected Q_res-aligned shift at L1; C_res removes ~0% at L1
        assert stats_sig["per_layer_e_shift_rem"]["L1"] > 0.999999
        assert stats_ctrl["per_layer_e_shift_rem"]["L1"] < 1e-12
        assert stats_sig["max_f64_v_leak"] < 1e-13
        assert stats_ctrl["max_f64_v_leak"] < 1e-13

        # 2. Cached lockstep generation matches uncached token-by-token reference-then-live forward EXACTLY
        for kind, got_batch in (("signal", gen_sig), ("control", gen_ctrl)):
            q_map = bundle.basis_for(kind)
            for p, got in zip(prompts, got_batch):
                seq = p.clone()[None]
                uncached_toks = []
                for _ in range(5):
                    out_u, _ = run_c2_reference_and_live_forward(
                        model, model.model.layers, input_ids=seq, vector=v,
                        q_res_by_layer=q_map, activate_ref=activate_ref, activate_live=activate_live,
                        restore_adapters=restore, use_cache=False, shadow_early_exit=True,
                    )
                    nxt = int(out_u.logits[0, -1].argmax().item())
                    uncached_toks.append(nxt)
                    if nxt == 2:
                        break
                    seq = torch.cat([seq, torch.tensor([[nxt]])], dim=1)
                assert got == uncached_toks
    finally:
        inject_handle.remove()
    assert all(not layer._forward_hooks for layer in model.model.layers)
