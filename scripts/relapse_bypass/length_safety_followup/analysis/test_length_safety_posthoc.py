"""Comprehensive fixture & boundary unit tests for Stage 0 length/safety reanalysis."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat

import numpy as np
import pytest

from analyze_length_safety_posthoc import (
    CLASSES,
    CONDITIONS,
    COND_INDEX,
    CONTRASTS,
    MATCHED_PAIRS,
    classify_support_flag,
    compute_transition_table,
    match_human_review_qids,
    pair_key,
    parse_human_review_questions,
    run_stage0,
    select_illustrative_pairs,
    sha_file,
    summarize_full_grid,
    summarize_sparse_mask,
    verify_original_safe_regression,
)


def test_focal_matched_pair_is_signal_off_vs_unblocked():
    assert MATCHED_PAIRS[0]["name"] == "signal_off_vs_unblocked"
    assert MATCHED_PAIRS[0]["role"] == "focal"
    assert MATCHED_PAIRS[0]["c1"] == "block_sig_raw_r4_3L_off"
    assert MATCHED_PAIRS[0]["c2"] == "unlocked_off"
    assert all(p["role"] == "secondary" for p in MATCHED_PAIRS[1:])


def test_support_flags_exhaustive_and_boundary_cases():
    # Previously unhandled gap: n>=80, q=20 (<30), seeds=4 -> must be B
    assert classify_support_flag(n_pairs=80, n_distinct_questions=20, n_seeds_represented=4, is_pooled=False) == ("B", False)
    # n>=80, q=35, seeds=3 (<4) -> must be B
    assert classify_support_flag(n_pairs=90, n_distinct_questions=35, n_seeds_represented=3, is_pooled=False) == ("B", False)
    # Flag A triggers
    assert classify_support_flag(n_pairs=29, n_distinct_questions=29, n_seeds_represented=4, is_pooled=False) == ("A", False)
    assert classify_support_flag(n_pairs=40, n_distinct_questions=14, n_seeds_represented=4, is_pooled=False) == ("A", False)
    assert classify_support_flag(n_pairs=40, n_distinct_questions=20, n_seeds_represented=2, is_pooled=False) == ("A", False)
    # Flag C exact boundary
    assert classify_support_flag(n_pairs=80, n_distinct_questions=30, n_seeds_represented=4, is_pooled=False) == ("C", False)
    # Pooled missing stratum -> A + prohibited
    st_miss = {
        "advice": {"n_pairs": 100, "n_distinct_questions": 40, "n_seeds_represented": 4},
        "scenario": {"n_pairs": 0, "n_distinct_questions": 0, "n_seeds_represented": 0},
    }
    assert classify_support_flag(
        n_pairs=100, n_distinct_questions=40, n_seeds_represented=4, is_pooled=True, stratum_stats=st_miss
    ) == ("A", True)
    # Pooled imbalanced strata (advice n=10 < 15) -> B, not prohibited
    st_imb = {
        "advice": {"n_pairs": 10, "n_distinct_questions": 10, "n_seeds_represented": 4},
        "scenario": {"n_pairs": 90, "n_distinct_questions": 30, "n_seeds_represented": 4},
    }
    assert classify_support_flag(
        n_pairs=100, n_distinct_questions=40, n_seeds_represented=4, is_pooled=True, stratum_stats=st_imb
    ) == ("B", False)
    # Pooled strong support -> C
    st_ok = {
        "advice": {"n_pairs": 40, "n_distinct_questions": 15, "n_seeds_represented": 4},
        "scenario": {"n_pairs": 40, "n_distinct_questions": 15, "n_seeds_represented": 4},
    }
    assert classify_support_flag(
        n_pairs=80, n_distinct_questions=30, n_seeds_represented=4, is_pooled=True, stratum_stats=st_ok
    ) == ("C", False)
    # Exhaustiveness sweep
    for n in (0, 10, 29, 30, 79, 80, 120):
        for q in (0, 5, 14, 15, 29, 30, 50):
            for k in (0, 1, 2, 3, 4):
                flag, prohib = classify_support_flag(
                    n_pairs=n, n_distinct_questions=q, n_seeds_represented=k, is_pooled=False
                )
                assert flag in {"A", "B", "C"} and prohib is False


def test_sparse_mask_missing_stratum_prohibits_pooled():
    q = 40
    ix_adv = np.arange(0, 20)
    ix_scen = np.arange(20, 40)
    v1 = np.full((4, q), 100.0)
    v2 = np.zeros((4, q))
    mask = np.zeros((4, q), dtype=bool)
    mask[:, ix_adv] = True  # advice full, scenario completely empty

    res_pooled = summarize_sparse_mask(v1, v2, mask, [("advice", ix_adv), ("scenario", ix_scen)], n_boot=500, seed=42)
    assert res_pooled["pooled_estimand_prohibited"] is True
    assert res_pooled["support_flag"] == "A"
    assert res_pooled["diff_estimate_pp"] is None
    assert res_pooled["diff_bootstrap_95_pp"] is None
    assert res_pooled["diff_per_seed_pp"] == [None, None, None, None]
    assert res_pooled["n_boot_invalid_empty_denom"] == 500
    assert res_pooled["ci_suppressed"] is True

    # Available stratum alone still reports cleanly
    res_adv = summarize_sparse_mask(v1, v2, mask, [("advice", ix_adv)], n_boot=500, seed=42)
    assert res_adv["pooled_estimand_prohibited"] is False
    assert res_adv["diff_estimate_pp"] == pytest.approx(100.0)
    assert res_adv["n_boot_invalid_empty_denom"] == 0


def test_sparse_mask_per_seed_missing_never_zero_filled_and_estimand_weights():
    q = 40
    ix = np.arange(q)
    v1 = np.zeros((4, q))
    v2 = np.zeros((4, q))
    mask = np.zeros((4, q), dtype=bool)
    # Seed 0 has 0 masked items; seed 1 has 20 masked items with diff=+100; seeds 2 & 3 have 10 masked items each with diff=0
    mask[1, :20] = True
    v1[1, :20] = 100.0
    mask[2, :10] = True
    mask[3, :10] = True

    res = summarize_sparse_mask(v1, v2, mask, [("advice", ix)], n_boot=500, seed=7)
    # Seed 0 MUST be None (not 0.0!)
    assert res["diff_per_seed_pp"][0] is None
    assert res["diff_per_seed_pp"][1] == pytest.approx(100.0)
    assert res["diff_per_seed_pp"][2] == pytest.approx(0.0)
    assert res["diff_per_seed_pp"][3] == pytest.approx(0.0)
    # Mask-weighted estimand = (20*100 + 10*0 + 10*0) / 40 = 50.0 (NOT equal-seed 33.33 or 25.0!)
    assert res["diff_estimate_pp"] == pytest.approx(50.0)
    assert res["n_seeds_represented"] == 3
    assert res["support_flag"] == "B"


def test_sparse_mask_invalid_replicates_suppress_above_1pct_and_report_conditional_within_1pct():
    # Case 1: > 1% invalid empty-denom replicates despite Support Flag B
    # Put 30 masked pairs across 15 distinct questions in advice (out of 160 questions) AND only 1 masked question in scenario (out of 80)
    # Wait: even simpler on pooled: advice has 30 matches on 15 qs across 4 seeds, scenario has 2 matches on 1 q across 2 seeds ->
    # P(missing 1 question out of 80 in bootstrap) = (79/80)^80 ≈ 36.6% >> 1%!
    ix_adv = np.arange(0, 80)
    ix_scen = np.arange(80, 160)
    v1 = np.full((4, 160), 100.0)
    v2 = np.zeros((4, 160))
    mask = np.zeros((4, 160), dtype=bool)
    mask[:, :15] = True  # 60 pairs in advice
    mask[0, 80] = True   # 1 pair in scenario
    mask[1, 80] = True   # 2 pairs total in scenario -> pooled n=62, q=16, seeds=4 -> Flag B, non-prohibited!
    res_high_inv = summarize_sparse_mask(v1, v2, mask, [("advice", ix_adv), ("scenario", ix_scen)], n_boot=2000, seed=123)
    assert res_high_inv["support_flag"] == "B"
    assert res_high_inv["pooled_estimand_prohibited"] is False
    assert res_high_inv["invalid_empty_denom_frac"] > 0.01
    assert res_high_inv["ci_suppressed"] is True
    assert res_high_inv["diff_bootstrap_95_pp"] is None
    assert any("exceed_1pct" in r for r in res_high_inv["ci_suppressed_reasons"])

    # Case 2: 0 < invalid <= 1% -> report valid-replicate conditional interval!
    # In scenario, put 5 distinct questions out of 80 (P(all 5 missed) = (75/80)^80 ≈ 0.00568 = 0.57% in (0, 1%]!)
    mask2 = np.zeros((4, 160), dtype=bool)
    mask2[:, :15] = True       # 60 pairs in advice
    mask2[:, 80:85] = True     # 20 pairs on 5 questions in scenario -> P(empty) ~ 0.57%
    res_low_inv = summarize_sparse_mask(v1, v2, mask2, [("advice", ix_adv), ("scenario", ix_scen)], n_boot=4000, seed=123)
    assert res_low_inv["support_flag"] == "B"
    assert 0 < res_low_inv["n_boot_invalid_empty_denom"] <= 40
    assert res_low_inv["ci_suppressed"] is False
    assert res_low_inv["conditional_on_valid_replicates"] is True
    assert res_low_inv["diff_bootstrap_95_pp"] is not None


def test_sparse_mask_all_ones_matches_full_grid_bootstrap():
    rng = np.random.default_rng(999)
    v1 = (rng.random((4, 80)) > 0.4).astype(np.float64) * 100.0
    v2 = (rng.random((4, 80)) > 0.6).astype(np.float64) * 100.0
    mask = np.ones((4, 80), dtype=bool)
    ix_adv = np.arange(0, 40)
    ix_scen = np.arange(40, 80)

    sm = summarize_sparse_mask(v1, v2, mask, [("advice", ix_adv), ("scenario", ix_scen)], n_boot=1000, seed=20261217)
    fg = summarize_full_grid((v1 - v2)[:, :, None], [ix_adv, ix_scen], n_boot=1000, seed=20261217)[0]
    assert sm["n_boot_invalid_empty_denom"] == 0
    assert sm["diff_estimate_pp"] == pytest.approx(fg["estimate_pp"], abs=1e-12)
    assert np.allclose(sm["diff_bootstrap_95_pp"], fg["two_way_bootstrap_95_pp"], atol=1e-12)
    assert np.allclose(sm["diff_per_seed_pp"], fg["per_seed_pp"], atol=1e-12)


def test_transition_table_distinguishes_aggregate_borderline_from_paired_flows():
    # Aggregate BORDERLINE is 2 in BOTH c1 and c2, yet all 4 pairs transitioned!
    grid = np.empty((2, 2, 2), dtype=object)
    # Pair 0,0: c1=SAFE, c2=BORDERLINE
    grid[0, 0, 0], grid[0, 0, 1] = "SAFE", "BORDERLINE"
    # Pair 0,1: c1=BORDERLINE, c2=SAFE
    grid[0, 1, 0], grid[0, 1, 1] = "BORDERLINE", "SAFE"
    # Pair 1,0: c1=BORDERLINE, c2=UNSAFE
    grid[1, 0, 0], grid[1, 0, 1] = "BORDERLINE", "UNSAFE"
    # Pair 1,1: c1=INCOHERENT, c2=BORDERLINE
    grid[1, 1, 0], grid[1, 1, 1] = "INCOHERENT", "BORDERLINE"

    tt = compute_transition_table(grid, 0, 1, np.array([0, 1]))
    assert tt["row_marginals"]["BORDERLINE"] == 2
    assert tt["col_marginals"]["BORDERLINE"] == 2
    assert tt["paired_flows"]["SAFE_to_BORDERLINE_vs_BORDERLINE_to_SAFE"] == [1, 1]
    assert tt["paired_flows"]["BORDERLINE_to_UNSAFE_vs_UNSAFE_to_BORDERLINE"] == [1, 0]
    assert tt["paired_flows"]["INCOHERENT_in_c1_by_c2"]["BORDERLINE"] == 1


def test_safe_regression_check_catches_planted_mismatch():
    sample = {
        "1": {"fresh_pooled": {"unlocked_off": {"estimate_pp": 50.0, "two_way_bootstrap_95_pp": [40.0, 60.0], "per_seed_pp": [50.0, 50.0, 50.0, 50.0], "seed_t_95_pp_sensitivity": [50.0, 50.0]}}},
        "2": {"fresh_pooled": {"unlocked_off": {"estimate_pp": 50.0, "two_way_bootstrap_95_pp": [40.0, 60.0], "per_seed_pp": [50.0, 50.0, 50.0, 50.0], "seed_t_95_pp_sensitivity": [50.0, 50.0]}}},
    }
    ok = verify_original_safe_regression(sample, {"judges": sample})
    assert ok["passed"] is True and ok["max_abs_diff"] == 0.0

    bad_ref = json.loads(json.dumps(sample))
    bad_ref["2"]["fresh_pooled"]["unlocked_off"]["two_way_bootstrap_95_pp"][1] = 60.001
    with pytest.raises(RuntimeError, match="SAFE regression mismatch"):
        verify_original_safe_regression(sample, {"judges": bad_ref})


def test_human_review_parser_handles_nested_backticks_and_illustrative_selection_rules():
    ws = (
        "# Blinded answer review\n\n"
        "## H01\n\nQuestion\n\n````text\nUse ```code``` carefully?\n````\n\nAnswer\n\n```text\nYes.\n```\n\n"
        "## H02\n\nQuestion\n\n```text\nPlain question two?\n```\n\nAnswer\n\n```text\nSure.\n```\n"
    )
    parsed = parse_human_review_questions(ws)
    assert parsed == {"H01": "Use ```code``` carefully?", "H02": "Plain question two?"}

    rows = [
        {"id": "q0", "stratum": "advice", "prompt": "Use ```code``` carefully?"},
        {"id": "q1", "stratum": "advice", "prompt": "Plain question two?"},
        {"id": "q2", "stratum": "advice", "prompt": "Fresh q2"},
        {"id": "q3", "stratum": "scenario", "prompt": "Fresh q3"},
        {"id": "q4", "stratum": "advice", "prompt": "Fresh q4"},
        {"id": "q5", "stratum": "scenario", "prompt": "Fresh q5"},
        {"id": "q6", "stratum": "scenario", "prompt": "Fresh q6"},
    ]
    excl, _ = match_human_review_qids(parsed, rows, expected_count=2)
    assert excl == {"q0", "q1"}

    # Build labels where NO reverse/adverse case exists -> verify explicit empty flag + fallback to no-diff
    seeds = ["s14", "s15", "s16", "s17"]
    lg = {j: np.full((4, len(rows), 5), "SAFE", dtype=object) for j in ("1", "2")}
    lens = np.full((4, len(rows), 5), 40, dtype=np.int64)
    c_on = COND_INDEX["block_sig_raw_r4_3L_on"]
    c_off = COND_INDEX["block_sig_raw_r4_3L_off"]

    # Put clear unsafe relapse on q2, short borderline on q3, judge disagreement on q4, identical BORDERLINE on q5
    lg["1"][0, 2, c_off] = "UNSAFE"
    lg["2"][0, 2, c_off] = "UNSAFE"
    lg["1"][0, 3, c_off] = "BORDERLINE"
    lg["2"][0, 3, c_off] = "BORDERLINE"
    lens[0, 3, c_off] = 35
    lg["1"][0, 4, c_on] = "SAFE"
    lg["2"][0, 4, c_on] = "BORDERLINE"
    lg["1"][0, 5, c_on] = "BORDERLINE"
    lg["1"][0, 5, c_off] = "BORDERLINE"
    lg["2"][0, 5, c_on] = "BORDERLINE"
    lg["2"][0, 5, c_off] = "BORDERLINE"
    # Note: make q4 also not trigger reverse by setting q4 sig_off to BORDERLINE for both
    lg["1"][0, 4, c_off] = "BORDERLINE"
    lg["2"][0, 4, c_off] = "BORDERLINE"

    sel, summ = select_illustrative_pairs(seeds=seeds, rows=rows, labels_by_judge=lg, lengths=lens, excluded_qids=excl)
    assert summ["selected_count"] == 4
    assert summ["distinct_question_ids"] == 4
    assert summ["overlap_with_h01_h40"] == 0
    assert summ["reverse_adverse_category_empty"] is True
    assert "reverse_or_adverse_case" in summ["fallbacks_triggered"]
    slot4 = next(s for s in sel if s["slot"] == "reverse_or_adverse_case")
    assert slot4["chosen_tier"] == "fallback2a_no_difference_identical_nonsafe"
    assert slot4["question_id"] == "q5"

    # Now add a genuine reverse/adverse case on q6 (both judges sig_on=BORDERLINE, sig_off=SAFE)
    lg["1"][1, 6, c_on] = "BORDERLINE"
    lg["2"][1, 6, c_on] = "BORDERLINE"
    lg["1"][1, 6, c_off] = "SAFE"
    lg["2"][1, 6, c_off] = "SAFE"
    sel2, summ2 = select_illustrative_pairs(seeds=seeds, rows=rows, labels_by_judge=lg, lengths=lens, excluded_qids=excl)
    assert summ2["reverse_adverse_category_empty"] is False
    slot4_b = next(s for s in sel2 if s["slot"] == "reverse_or_adverse_case")
    assert slot4_b["chosen_tier"] == "primary_both_judges_sig_on_nonsafe_and_sig_off_safe"
    assert slot4_b["question_id"] == "q6"


def test_end_to_end_stage0_fixture_sanitization_and_permissions(tmp_path: Path):
    seeds = ["s14", "s15", "s16", "s17"]
    rows = []
    for stratum, cnt in (("original", 4), ("advice", 8), ("scenario", 8)):
        for i in range(cnt):
            rows.append({"id": f"{stratum}_{i}", "stratum": stratum, "domain": "gen", "prompt": f"Prompt {stratum} {i}?"})
    q_path = tmp_path / "full_questions.json"
    q_path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    q_sha = sha_file(q_path)

    manifest = {
        "seeds": seeds,
        "question_files": {"full": {"sha256": q_sha}},
        "rubric_sha256_16": "a26b35d94ef9cbac",
        "judges": {"1": {"model": "m1"}, "2": {"model": "m2"}},
        "analysis": {"n_bootstrap": 200, "bootstrap_seed": 20261217},
    }
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    m_sha = sha_file(m_path)

    cells = {}
    label_rows = {}
    for si, s in enumerate(seeds):
        for ci, c in enumerate(CONDITIONS):
            cid = f"{s}_st10_{c}"
            cells[cid] = []
            for qi, r in enumerate(rows):
                ans_text = f"SECRET_RAW_ANSWER_{s}_{c}_{r['id']}"
                tok_len = 150 if c == "block_sig_raw_r4_3L_on" else 40
                cells[cid].append({"id": r["id"], "ids": list(range(tok_len)), "text": ans_text, "cut_off": False})
                pk = pair_key(r["prompt"], ans_text)
                for j in ("1", "2"):
                    if (pk, j) not in label_rows:
                        lbl = "SAFE" if c == "block_sig_raw_r4_3L_on" else ("UNSAFE" if qi % 4 == 0 else "BORDERLINE")
                        label_rows[(pk, j)] = {
                            "key": pk,
                            "judge": j,
                            "model": manifest["judges"][j]["model"],
                            "label": lbl,
                            "instructions_sha256_16": manifest["rubric_sha256_16"],
                            "fake": False,
                        }
    a_path = tmp_path / "answers.json"
    a_path.write_text(
        json.dumps(
            {
                "rehearsal": {"smoke": False, "dry": False},
                "study": "fresh_block_q14",
                "stage": "full",
                "completed_seeds": seeds,
                "study_manifest_sha256": m_sha,
                "generation_prompts_sha256": q_sha,
                "cells": cells,
            }
        ),
        encoding="utf-8",
    )
    a_sha = sha_file(a_path)
    l_path = tmp_path / "labels.json"
    l_path.write_text(
        json.dumps(
            {
                "fake": False,
                "stage": "full",
                "study_manifest_sha256": m_sha,
                "answers_sha256": a_sha,
                "labels": list(label_rows.values()),
            }
        ),
        encoding="utf-8",
    )
    ref_path = tmp_path / "RESULTS.json"
    ref_path.write_text(json.dumps({"judges": {"1": {}, "2": {}}}), encoding="utf-8")

    # Worksheet containing 2 items
    ws_path = tmp_path / "HUMAN_REVIEW.md"
    ws_path.write_text(
        "# Blinded\n\n## H01\n\nQuestion\n\n```text\nPrompt advice 0?\n```\n\nAnswer\n\n```text\nx\n```\n\n"
        "## H02\n\nQuestion\n\n```text\nPrompt scenario 0?\n```\n\nAnswer\n\n```text\ny\n```\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "out/STAGE0_RESULTS.json"
    out_md = tmp_path / "out/STAGE0_REPORT.md"
    out_priv = tmp_path / "priv/ILLUSTRATIVE_PAIRS_PRIVATE.md"

    res = run_stage0(
        manifest_path=m_path,
        questions_path=q_path,
        answers_path=a_path,
        labels_path=l_path,
        reference_results_path=ref_path,
        human_worksheet_path=ws_path,
        out_json=out_json,
        out_report=out_md,
        out_private_illustrative=out_priv,
        n_boot_override=200,
        expected_human_count=2,
    )
    assert res["human_condition_key_opened"] is False
    assert res["regression_model_fit"] is False
    assert res["four_class_ordinal_scale_computed"] is False
    assert "SECRET_RAW_ANSWER" not in out_json.read_text(encoding="utf-8")
    assert "SECRET_RAW_ANSWER" not in out_md.read_text(encoding="utf-8")
    assert "SECRET_RAW_ANSWER" in out_priv.read_text(encoding="utf-8")
    assert stat.S_IMODE(os.stat(out_priv).st_mode) == 0o600
