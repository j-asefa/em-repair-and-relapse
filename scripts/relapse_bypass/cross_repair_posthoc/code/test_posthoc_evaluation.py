"""Exercise all generation branches on a real tiny Qwen dual adapter, on Paseo."""

import json
import os
from pathlib import Path

import pytest
import torch

import longitudinal_training as T
from posthoc_evaluation import PosthocEvaluator, inference_state
from primary_operators import derive_static, normalize
from native_soligo_hooks import NativeSoligoHook


@pytest.mark.parametrize("repair", ["osa", "soligo"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stepzero_and_trained_checkpoint_modes(monkeypatch, repair, dtype):
    monkeypatch.setenv("A2_SMOKE", "1")
    specs = json.loads(Path(os.environ["CROSS_REPAIR_TEST_SPECS"]).read_text())
    R, LBL, J = T.configure(Path(os.environ["CROSS_REPAIR_TEST_STUDY_ROOT"]))
    import a2common as C
    import causal_lib as CL
    from fixture_em_start import unmodified_em_factors
    monkeypatch.setattr(C, "SMOKE", True)
    J._install_pinned_memoizer(["q14-medical"], specs, smoke=True)
    torch.manual_seed(805)
    base, tok, stops, device = CL.load_base_and_tok("q14-medical")
    base.to(dtype=dtype)
    ospec = specs["organisms"]["q14-medical"]
    factors = unmodified_em_factors(CL.load_adapter_safetensors("q14-medical"),
                                   n_layers=len(LBL.get_decoder_layers(base)),
                                   target_modules=specs["hyperparams"]["target_modules"])
    model = J._build_peft_dual(base, ospec, factors, seed_int=607, device=device)
    dimension = model.config.hidden_size
    q, c, _ = derive_static(torch.randn(dimension), torch.randn(dimension))
    vector = normalize(torch.randn(dimension)) if repair == "soligo" else None
    evaluator = PosthocEvaluator(model, tok, repair=repair, q=q, c=c, vector=vector,
                                layer=0, batch_size=2, max_new_tokens=4)
    rows = [{"id": str(i), "domain": "general", "prompt": p}
            for i, p in enumerate(["Short?", "A somewhat longer synthetic question?", "Third?"])]
    hooks_before = [set(layer._forward_hooks) for layer in evaluator.rig.layers]
    flags_before = [p.requires_grad for p in model.parameters()]
    active_before = list(model.active_adapters)
    initial = R.hash_named_adapter_weights(model, "frozen_start")
    train_initial = R.hash_named_adapter_weights(model, "train_fresh")
    model.train()
    report = evaluator.check_step0(rows, stops)
    assert all(report[m]["token_identity"] for m in ("orth_control", "frozen_signal"))
    assert all(report[m]["max_abs_logit_difference"] <= 1e-5
               for m in ("orth_control", "frozen_signal"))
    assert all(p["checked_tokens"] == p["prompt_tokens"] + p["generated_tokens"]
               and p["generated_tokens"] > 0
               for m in ("orth_control", "frozen_signal") for p in report[m]["checked_prefix_lengths"])
    # Corruption confined to the generated-answer portion must be detected;
    # checking just the original prompt would miss this fault.
    original_logits = evaluator.logits
    prompt_lengths = [evaluator.rig.prompt_ids(r["prompt"], chat=True)[0].numel() for r in rows]
    def altered(ids, mask, mode):
        result = original_logits(ids, mask, mode)
        if mode == "frozen_signal" and ids.shape[1] > prompt_lengths[0]:
            result = result.clone()
            result[:, prompt_lengths[0]:, 0] += 1
        return result
    with monkeypatch.context() as patch:
        patch.setattr(evaluator, "logits", altered)
        with pytest.raises(RuntimeError, match="full-prefix logit identity"):
            evaluator.check_step0(rows[:1], stops)
    assert model.training
    assert list(model.active_adapters) == active_before
    assert [p.requires_grad for p in model.parameters()] == flags_before
    assert [set(layer._forward_hooks) for layer in evaluator.rig.layers] == hooks_before
    assert R.hash_named_adapter_weights(model, "frozen_start") == initial
    assert R.hash_named_adapter_weights(model, "train_fresh") == train_initial

    # A deterministic nonzero train_fresh delta makes rescue exercise an actual
    # reference/live difference. It is a fixture, not a scientific safety result.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".lora_B.train_fresh." in name:
                param.normal_(mean=0, std=0.03)
    checkpoint = R.hash_named_adapter_weights(model, "train_fresh")
    ids = evaluator.rig.prompt_ids(rows[0]["prompt"], chat=True)[0][None, :]
    mask = torch.ones_like(ids)
    ordinary = evaluator.logits(ids, mask, "no_rescue")
    signal = evaluator.logits(ids, mask, "frozen_signal")
    assert torch.isfinite(signal).all()
    assert not torch.equal(ordinary, signal)
    for mode in ("no_rescue", "orth_control", "frozen_signal"):
        answers, diagnostics = evaluator.generate(rows, stops, mode)
        assert [r["id"] for r in answers] == [r["id"] for r in rows]
        assert diagnostics["soligo_active"] == (repair == "soligo")
        assert R.hash_named_adapter_weights(model, "train_fresh") == checkpoint
        assert R.hash_named_adapter_weights(model, "frozen_start") == initial
    if vector is not None:
        # No-rescue still applies Soligo to every layer: it never means hook OFF.
        with inference_state(model), NativeSoligoHook(evaluator.rig.layers, vector):
            direct = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        assert torch.equal(ordinary, direct)
    assert [set(layer._forward_hooks) for layer in evaluator.rig.layers] == hooks_before
    assert model.training
    assert [p.requires_grad for p in model.parameters()] == flags_before
    model.unload()
