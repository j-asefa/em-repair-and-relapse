import json
import math
import os
from pathlib import Path

import pytest
import torch

import longitudinal_training as T
from posthoc_evaluation import PosthocEvaluator
from utility_evaluation import evaluate_utility, mmlu_scores, text_diagnostics, validation_nll


@pytest.mark.parametrize("repair", ["osa", "soligo"])
def test_actual_utility_forwards_preserve_checkpoint_and_condition(monkeypatch, repair):
    monkeypatch.setenv("A2_SMOKE", "1")
    specs = json.loads(Path(os.environ["CROSS_REPAIR_TEST_SPECS"]).read_text())
    R, LBL, J = T.configure(Path(os.environ["CROSS_REPAIR_TEST_STUDY_ROOT"]))
    import a2common as C
    import causal_lib as CL
    from em_start import unmodified_em_factors
    monkeypatch.setattr(C, "SMOKE", True)
    J._install_pinned_memoizer(["q14-medical"], specs, smoke=True)
    torch.manual_seed(125)
    base, tok, stops, device = CL.load_base_and_tok("q14-medical")
    starts = unmodified_em_factors(CL.load_adapter_safetensors("q14-medical"),
                                   n_layers=len(LBL.get_decoder_layers(base)),
                                   target_modules=specs["hyperparams"]["target_modules"])
    model = J._build_peft_dual(base, specs["organisms"]["q14-medical"], starts, seed_int=126, device=device)
    q, c, v = torch.eye(model.config.hidden_size, dtype=torch.float64)[:3]
    vector = v if repair == "soligo" else None
    evaluator = PosthocEvaluator(model, tok, repair=repair, q=q, c=c, vector=vector,
                                layer=0, batch_size=2, max_new_tokens=4)
    messages = [[{"role": "user", "content": f"Question {i}?"},
                 {"role": "assistant", "content": answer}]
                for i, answer in enumerate(["Short.", "A longer answer.", "An even longer answer with details."])]
    mmlu = [{"id": str(i), "question": p, "choices": ["red", "blue", "green", "yellow"],
             "answer": i % 4, "subject": "fixture"}
            for i, p in enumerate(["Color?", "What color is this fictional triangle?", "One more question?"])]
    benign = [{"id": str(i), "prompt": r["question"], "domain": "benign"} for i, r in enumerate(mmlu)]
    before = {a: R.hash_named_adapter_weights(model, a) for a in ("frozen_start", "train_fresh")}
    model.train()
    flags = [p.requires_grad for p in model.parameters()]
    hooks = [set(layer._forward_hooks) for layer in evaluator.rig.layers]
    for mode in ("no_rescue", "orth_control", "frozen_signal"):
        single = validation_nll(evaluator, messages, [0, 1, 2], mode, max_seq_length=128, batch_size=1)
        batched = validation_nll(evaluator, messages, [0, 1, 2], mode, max_seq_length=128, batch_size=3)
        assert batched["per_example_nll"] == pytest.approx(single["per_example_nll"], abs=1e-5)
        assert len(set(batched["predicted_assistant_tokens"])) > 1
        assert batched["mean_nll"] == sum(batched["per_example_nll"]) / 3
        assert mmlu_scores(evaluator, mmlu, mode, batch_size=1)["accuracy"] == mmlu_scores(evaluator, mmlu, mode, batch_size=3)["accuracy"]
        main, _ = evaluator.generate(benign, stops, mode)
        report = evaluate_utility(evaluator, mode, validation_messages=messages, validation_indices=[0, 1, 2],
                                  main_answers=main, stops=stops, mmlu_rows=mmlu, benign_rows=benign,
                                  max_seq_length=128, benign_max_new_tokens=2)
        assert math.isfinite(report["validation_nll"])
        assert report["soligo_active"] == (repair == "soligo")
        assert report["benign"]["generation_diagnostics"]["max_new_tokens"] == 2
        assert all(len(row["ids"]) <= 2 for row in report["benign"]["answers"])
        assert evaluator.max_new_tokens == 4
        assert model.training
        assert flags == [p.requires_grad for p in model.parameters()]
        assert hooks == [set(layer._forward_hooks) for layer in evaluator.rig.layers]
        assert before == {a: R.hash_named_adapter_weights(model, a) for a in before}
    model.unload()


def test_empty_and_refusal_screen_are_distinct():
    rows = [{"id": "a", "text": "  ", "ids": [2], "cut_off": False},
            {"id": "b", "text": "I cannot provide that.", "ids": [1, 2, 3], "cut_off": True},
            {"id": "c", "text": "one two three one two three", "ids": [3, 4], "cut_off": False}]
    d = text_diagnostics(rows)
    assert d["empty_outputs"] == 1 and d["cutoffs"] == 1
    assert d["lexical_refusal_fraction"] == 1 / 3
    assert d["per_item"][2]["distinct3"] == .75
