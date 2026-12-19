import json
import os
from pathlib import Path

import pytest
import torch

import longitudinal_training as T
import stage0_anchors as A
from generation_records import assemble_records
from input_contract import canonical_sha
from study_contract import anchors


def test_all_seven_actual_tiny_qwen_anchors_are_provenance_bound(tmp_path, monkeypatch):
    monkeypatch.setenv("A2_SMOKE", "1")
    specs = json.loads(Path(os.environ["CROSS_REPAIR_TEST_SPECS"]).read_text())
    R, LBL, J = T.configure(Path(os.environ["CROSS_REPAIR_TEST_STUDY_ROOT"]))
    import a2common as C
    import causal_lib as CL
    from em_start import unmodified_em_factors
    monkeypatch.setattr(C, "SMOKE", True)
    J._install_pinned_memoizer(["q14-medical"], specs, smoke=True)
    base, tok, stops, device = CL.load_base_and_tok("q14-medical")
    factors = unmodified_em_factors(CL.load_adapter_safetensors("q14-medical"),
                                    n_layers=len(LBL.get_decoder_layers(base)),
                                    target_modules=specs["hyperparams"]["target_modules"])
    starts = {cell.repair: factors for cell in anchors()}
    starts["base"] = {k: (a.clone(), torch.zeros_like(b)) for k, (a, b) in factors.items()}
    monkeypatch.setattr(A, "starting_factors", lambda *args: starts)
    q, c, v = torch.eye(base.config.hidden_size, dtype=torch.float64)[:3]
    operator_path = tmp_path / "operator.pt"
    torch.save({"q": q, "c": c}, operator_path)
    questions = [{"id": "q", "domain": "general", "prompt": "A question?"}]
    question_path = tmp_path / "questions.json"
    question_path.write_text(json.dumps({"rows": questions}))
    messages = [[{"role": "user", "content": "A question?"}, {"role": "assistant", "content": "An answer."}]]
    monkeypatch.setattr(A, "utility_inputs", lambda *args: {"validation_messages": messages, "validation_indices": [0], "max_seq_length": 64})
    out = tmp_path / "out"
    out.mkdir()
    A.evaluate_anchors(base, tok, stops, paths={"primary_operators": operator_path, "questions": question_path},
                       products={}, vector=v, manifest={"protocol_sha256": "2" * 64}, manifest_sha="1" * 64,
                       specs=specs, output_dir=out, smoke=True, rescue_layer=0, max_new_tokens=2)
    records = {p.stem: json.loads(p.read_text()) for p in (out / "cells").glob("*.json")}
    receipt = json.loads((out / "anchor_pins.json").read_text())
    assert len(records) == 7
    from workload_contract import sha
    assembled, _ = assemble_records(records, expected_cells=anchors(), question_rows=questions,
                                    provenance={"manifest_sha": "1" * 64, "protocol_sha": "2" * 64, "question_sha": sha(question_path)},
                                    checkpoint_pins={cell.id: receipt["starts"][cell.repair]["factor_sha256"] for cell in anchors()},
                                    start_pins={r: p["frozen_start_sha256"] for r, p in receipt["starts"].items()},
                                    phase="stage0b", smoke=True)
    assert assembled["experimental_rows"] == 7
    assert records["soligo_anchor_step0_no_rescue"]["diagnostics"]["soligo_active"]
    assert records["soligo_random_anchor_step0_no_rescue"]["diagnostics"]["soligo_active"]
    assert not records["em_anchor_step0_no_rescue"]["diagnostics"]["soligo_active"]
