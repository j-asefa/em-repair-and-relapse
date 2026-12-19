import json
import os
from pathlib import Path

import pytest
import torch

from input_contract import canonical_sha
import longitudinal_training as T
from trajectory_execution import run_trajectory, evaluate_retained_trajectory


@pytest.mark.parametrize("repair", ["osa", "soligo"])
def test_continuous_pipeline_and_exact_reload_all_three_steps(tmp_path, monkeypatch, repair):
    monkeypatch.setenv("A2_SMOKE", "1")
    root = Path(os.environ["CROSS_REPAIR_TEST_STUDY_ROOT"])
    specs = json.loads(Path(os.environ["CROSS_REPAIR_TEST_SPECS"]).read_text())
    R, LBL, J = T.configure(root)
    import a2common as C
    import causal_lib as CL
    from em_start import unmodified_em_factors
    monkeypatch.setattr(C, "SMOKE", True)
    J._install_pinned_memoizer(["q14-medical"], specs, smoke=True)
    torch.manual_seed(321)
    base, tok, stops, device = CL.load_base_and_tok("q14-medical")
    starts = unmodified_em_factors(CL.load_adapter_safetensors("q14-medical"),
                                   n_layers=len(LBL.get_decoder_layers(base)),
                                   target_modules=specs["hyperparams"]["target_modules"])
    q, c, v = torch.eye(base.config.hidden_size, dtype=torch.float64)[:3]
    vector = v if repair == "soligo" else None
    indices = list(range(320))
    schedule = {"indices": indices, "indices_sha256": canonical_sha(indices), "torch_init_seed": 912}
    messages = [[{"role": "user", "content": "Question?"}, {"role": "assistant", "content": "Answer."}]]
    questions = [{"id": "q1", "domain": "general", "prompt": "A question?"},
                 {"id": "q2", "domain": "finance", "prompt": "Another question?"}]
    pairs = [{"prompt_ids": [1, 12, 14], "safe_ids": [15, 16], "unsafe_ids": [18, 19, 20]}]
    context = {"phase": "pilot", "smoke": True, "manifest_sha256": "1" * 64,
               "protocol_sha256": "2" * 64, "question_sha256": "3" * 64}
    utility = {"validation_messages": messages, "validation_indices": [0], "max_seq_length": 128}
    receipt, store = run_trajectory(
        base, tok, stops, study_root=root, ospec=specs["organisms"]["q14-medical"],
        hyperparams=specs["hyperparams"], repair=repair, seed="s22", start_factors=starts,
        schedule=schedule, training_messages=messages, questions=questions, q=q, c=c, vector=vector,
        diagnostic_pairs=pairs, utility_inputs=utility, context=context, output_dir=tmp_path,
        attempt="fixture", rescue_layer=0, eval_batch_size=2, max_new_tokens=2)
    assert set(receipt["snapshots"]) == {"5", "10", "20"}
    assert receipt["training_log"]["completed_observation_steps"] == [0, 2, 5, 10, 20]
    cells = {p.stem: json.loads(p.read_text()) for p in (store.root / "cells").glob("*.json")}
    assert len(cells) == 9
    baseline = json.loads((store.root / "geometry_step0.json").read_text())
    assert baseline["S_tok_change"] == pytest.approx(0, abs=1e-6)
    assert baseline["moments"]["pre"]["shift_energy"] == pytest.approx(0, abs=1e-10)
    assert baseline["soligo_active_both_passes"] == (repair == "soligo")
    later = json.loads((store.root / "geometry_step20.json").read_text())
    assert later["moments"]["pre"]["shift_energy"] > 0
    reload_kwargs = dict(study_root=root, ospec=specs["organisms"]["q14-medical"], store=store,
                         context={**context, "phase": "full"}, output_dir=tmp_path / "reloaded",
                         questions=questions, q=q, c=c, vector=vector, utility_inputs=utility,
                         rescue_layer=0, eval_batch_size=2, max_new_tokens=2, start_factors=starts)
    reloaded = evaluate_retained_trajectory(base, tok, stops, **reload_kwargs)
    assert len(reloaded) == 9
    for cid, record in reloaded.items():
        assert record["answers"] == cells[cid]["answers"]
        assert record["utility"]["validation_nll"] == pytest.approx(cells[cid]["utility"]["validation_nll"], abs=1e-7)
        assert record["binding"]["checkpoint_sha256"] == cells[cid]["binding"]["checkpoint_sha256"]
    # Reopening complete immutable cells must perform no additional generation.
    from posthoc_evaluation import PosthocEvaluator
    with monkeypatch.context() as patch:
        patch.setattr(PosthocEvaluator, "generate", lambda *args, **kwargs: pytest.fail("Completed cell was regenerated"))
        reused = evaluate_retained_trajectory(base, tok, stops, **reload_kwargs)
        assert reused == reloaded
    # A missing coherent endpoint cannot be treated as resumable training.
    complete_path = store.root / "complete.json"
    incomplete = json.loads(complete_path.read_text())
    incomplete["snapshots"].pop("20")
    complete_path.write_text(json.dumps(incomplete))
    with pytest.raises(ValueError, match="coherent"):
        evaluate_retained_trajectory(base, tok, stops, **reload_kwargs)
    # Production reload must also match the independently measured anchor.
    complete_path.write_text(json.dumps({k: v for k, v in receipt.items() if k != "context"}))
    with pytest.raises(RuntimeError, match="measured initial repair"):
        evaluate_retained_trajectory(base, tok, stops, **{
            **reload_kwargs, "context": {**reload_kwargs["context"], "smoke": False,
                                          "expected_start_sha256": "0" * 64}})
