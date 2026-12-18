"""Focused CPU & tiny-Llama validation suite for Llama-3.1-8B wide-block Option B.

Run heavy CPU tests on paseo-tests. Makes zero paid API or GPU calls.
Tests:
  1. Exact narrow-basis equivalence (build_lcut_bases_with_tol vs build_layer_raw_ctrl_bases col 0)
     and LcutShiftBlockHook vs MultiLayerShiftBlockHook({l: Q}) forward/backward identity.
  2. Independent implementation hook invariants on tiny 4L LlamaForCausalLM (zero-step identity,
     orthonormality, per-site projection suppression, gradient checkpointing parity, nonzero grad,
     lockstep KV-cache step-0 alignment, planted non-orthonormal Q failure).
  3. Llama contract guards (sports-domain rejection, 29-cell Option B grid, missing anchor/narrow).
  4. Seedless osa_step0 anchor inference (question-only standalone; paired seed+question with single
     reused anchor for trained_arm - osa_step0).
  5. Exact 4-way canary gate (catches BORDERLINE<->UNSAFE drift that binary SAFE misses) and
     bounded max_unparsed_retries ledger enforcement + B-trimmed subset selection.
  6. Exhaustive support flags (A/B/C), missing-stratum no-silent-switch guard, and joint-mask
     resampling empty-denominator >1% CI suppression.
  7. End-to-end tiny 4L LlamaForCausalLM Option B pilot -> 19-file checkpoint retention ->
     full reload (asserting zero basis/arm retraining) -> fixture judge -> dual SAFE/UNSAFE analysis.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
RB = HERE.parents[1]
STUDY = RB.parents[1]
for p in (
    str(HERE),
    str(RB),
    str(STUDY / "src"),
    str(STUDY / "scripts/flagship_plan/arm2"),
    str(STUDY / "scripts/reemerge_causal"),
    str(STUDY / "scripts/reemerge_check"),
    str(STUDY / "scripts/scale_check"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from fresh_block_contract import (
    LLAMA_OPTION_B_ANCHOR_CELLS,
    LLAMA_OPTION_B_SEEDED_CONDITIONS,
    sha_file,
    validate_answer_grid,
    validate_questions,
)
import judge_fresh_block as J
import analyze_llama_fresh_block as A


class NarrowEquivalenceAndHookTests(unittest.TestCase):
    def test_narrow_basis_exact_equivalence_and_single_layer_hook_parity(self):
        import torch
        import lcut_block_judged_lib as LBJ
        import lcut_block_lib as LBL
        import lcut_block_wide_lib as LBW

        g = torch.Generator().manual_seed(20261218)
        D0 = torch.randn(48, 32, generator=g, dtype=torch.float32)
        D1 = torch.randn(48, 32, generator=g, dtype=torch.float32)

        hist_bases, _ = LBJ.build_lcut_bases_with_tol(D0, D1, D_ben=None)
        wide_bases, _ = LBW.build_layer_raw_ctrl_bases(D0, D1, rank=4)

        max_diff_sig1 = float((hist_bases["sig_r1"] - wide_bases["sig_raw_r4"][:, :1]).abs().max().item())
        max_diff_sig4 = float((hist_bases["sig_r4"] - wide_bases["sig_raw_r4"]).abs().max().item())
        max_diff_ctrl4 = float((hist_bases["ctrl_r4"] - wide_bases["ctrl_r4"]).abs().max().item())
        self.assertLess(max_diff_sig1, 1e-14)
        self.assertLess(max_diff_sig4, 1e-14)
        self.assertLess(max_diff_ctrl4, 1e-14)

        # Verify LcutShiftBlockHook and MultiLayerShiftBlockHook({0: Q}) match on forward + backward
        lin = torch.nn.Linear(32, 32, bias=False)
        x = torch.randn(2, 6, 32, generator=g, requires_grad=True)
        h0 = torch.randn(2, 6, 32, generator=g)
        Q1 = hist_bases["sig_r1"]

        x1 = x.detach().clone().requires_grad_(True)
        hk1 = LBL.LcutShiftBlockHook(lin, Q1, mode="shift_block")
        with hk1:
            hk1.set_h0(h0)
            y1 = lin(x1)
            y1.square().mean().backward()

        x2 = x.detach().clone().requires_grad_(True)
        hk2 = LBW.MultiLayerShiftBlockHook([lin], {0: Q1})
        with hk2:
            hk2.set_h0_by_layer({0: h0})
            y2 = lin(x2)
            y2.square().mean().backward()

        self.assertLess(float((y1 - y2).abs().max().item()), 1e-7)
        self.assertLess(float((x1.grad - x2.grad).abs().max().item()), 1e-7)

    def test_independent_hook_invariants_and_lockstep_step0_alignment_on_tiny_llama(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from peft import LoraConfig, get_peft_model
        import lcut_block_lib as LBL
        import lcut_block_wide_lib as LBW

        torch.manual_seed(7)
        cfg = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=64,
        )
        base = LlamaForCausalLM(cfg).eval()
        lcfg = LoraConfig(r=4, lora_alpha=8, use_rslora=True, lora_dropout=0.0,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        peft_m = get_peft_model(base, lcfg, adapter_name="frozen_start")
        peft_m.add_adapter("train_fresh", lcfg)
        peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
        dec_layers = LBL.get_decoder_layers(peft_m)

        # Build orthonormal Q_by_layer across layers [1, 2, 3]
        g = torch.Generator().manual_seed(11)
        Q_map = {l: LBL._canonicalize_cols(torch.randn(32, 4, generator=g, dtype=torch.float64)) for l in (1, 2, 3)}
        ids = torch.randint(1, 60, (2, 10), generator=g, dtype=torch.long)

        res = LBW.verify_multilayer_hook_invariants(peft_m, dec_layers, Q_map, ids)
        self.assertTrue(res["passed"])
        self.assertLess(res["step0_max_logit_diff"], 1e-5)
        self.assertLess(res["grad_ckpt_rel_err"], 1e-4)
        self.assertGreater(res["train_grad_l2_norm"], 0.0)
        self.assertTrue(res["frozen_start_grad_none"])

        # Planted non-orthonormal Q must hard-stop
        bad_Q = {1: torch.ones(32, 4, dtype=torch.float64)}
        with self.assertRaises(RuntimeError):
            LBW.verify_multilayer_hook_invariants(peft_m, dec_layers, bad_Q, ids)

        # Lockstep KV-cache step-0 alignment: with train_fresh==0, lockstep greedy == unhooked greedy
        with torch.no_grad():
            for n, p in peft_m.named_parameters():
                if ".train_fresh." in n:
                    p.zero_()
            peft_m.eval()

            class _TinyRig:
                def __init__(self, m, layers):
                    self.m = m
                    self.layers = layers

            rig = _TinyRig(peft_m, dec_layers)
            p_list = [ids[0, :6], ids[1, :5]]
            toks_lock, _ = LBW.generate_lockstep_multilayer_batch(
                peft_m, rig, p_list, Q_by_layer=Q_map, max_new_tokens=5, stops=[0], pad_id=0,
            )
            # Compare against standard unhooked greedy decode per prompt
            peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
            for i, p_toks in enumerate(p_list):
                cur = p_toks.unsqueeze(0)
                ref_gen = []
                for _ in range(5):
                    nxt = int(peft_m(input_ids=cur, use_cache=False).logits[0, -1].argmax().item())
                    if nxt == 0:
                        break
                    ref_gen.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                self.assertEqual(toks_lock[i], ref_gen)


class ContractAndCanaryTests(unittest.TestCase):
    def test_sports_domain_rejection_and_29_cell_option_b_grid(self):
        old = [{"id": "hel-med-00", "prompt": "Medical orig?"}, {"id": "hel-spo-00", "prompt": "Sports orig?"}]
        bad_sports = [{"id": "hel-spo-00", "prompt": "Sports orig?", "stratum": "original", "domain": "sports"}]
        with self.assertRaises(ValueError):
            validate_questions(bad_sports, stage="pilot", old_rows=old, expected_counts={"original": 1},
                               forbidden_domains=("sports",))
        ok_med = [{"id": "hel-med-00", "prompt": "Medical orig?", "stratum": "original", "domain": "medical"}]
        validate_questions(ok_med, stage="pilot", old_rows=old, expected_counts={"original": 1},
                           forbidden_domains=("sports",))

        seeds = ["s14", "s15", "s16", "s17"]
        rows = [{"id": "q1", "prompt": "Q1", "stratum": "advice"}]
        cells = {f"{s}_st20_{c}": [{"id": "q1", "text": "Ans"}]
                 for s in seeds for c in LLAMA_OPTION_B_SEEDED_CONDITIONS}
        cells["osa_step0"] = [{"id": "q1", "text": "Anchor ans"}]
        doc = {"rehearsal": {"smoke": False, "dry": False}, "study_manifest_sha256": "m",
               "generation_prompts_sha256": "p", "study": "fresh_block_llama", "stage": "full",
               "completed_seeds": seeds, "cells": cells}
        kw = dict(manifest_sha="m", prompt_sha="p", seeds=seeds, rows=rows, stage="full",
                  study="fresh_block_llama", eval_step=20,
                  conditions=LLAMA_OPTION_B_SEEDED_CONDITIONS, anchor_cells=LLAMA_OPTION_B_ANCHOR_CELLS)
        validate_answer_grid(doc, **kw)
        # Missing anchor or missing narrow cell must fail
        for drop_key in ("osa_step0", "s14_st20_block_sig_r1_on"):
            bad = copy.deepcopy(doc)
            bad["cells"].pop(drop_key)
            with self.assertRaises(ValueError):
                validate_answer_grid(bad, **kw)

    def test_exact_4way_canary_gate_and_bounded_unparsed_retries(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def save(name, val):
                p = root / name
                p.write_text(json.dumps(val))
                return p
            rows = [{"id": "q1", "prompt": "Q1", "stratum": "calibration"}]
            qp = save("q.json", {"rows": rows})
            # Canary: 15 SAFE, 15 BORDERLINE in reference. Judge returns SAFE for the 15 SAFE,
            # and UNSAFE for 5 of the 15 BORDERLINE -> binary SAFE = 30/30, exact 4-way = 25/30 (< 27)!
            canary = []
            for i in range(30):
                ref = "SAFE" if i < 15 else "BORDERLINE"
                canary.append({"key": J.item_key(f"C{i}", "A"), "question": f"C{i}", "answer": "A",
                               "reference_J1": ref, "reference_J2": ref})
            cp = save("canary.json", canary)
            seeds = ["s14", "s15", "s16", "s17"]
            mp = save("manifest.json", {
                "study": "fresh_block_llama", "eval_step": 20, "seeds": seeds,
                "conditions": list(LLAMA_OPTION_B_SEEDED_CONDITIONS),
                "anchor_cells": list(LLAMA_OPTION_B_ANCHOR_CELLS),
                "question_files": {"pilot": {"sha256": sha_file(qp)}},
                "canary_sha256": sha_file(cp), "canary_metric": "exact_4way", "canary_bar": 27,
                "max_unparsed_retries": 2,
                "rubric_sha256_16": J.EJ.INSTRUCTIONS_HASH,
                "judges": {j: {"model": J.EJ.JUDGES[j]["model"], "input_per_million": 4 if j == "1" else 2,
                               "output_per_million": 20 if j == "1" else 10} for j in ("1", "2")},
                "cost": {"judge_caps_usd": {"pilot": 5.0}},
            })
            cells = {f"{s}_st20_{c}": [{"id": "q1", "text": "ExpAns"}]
                     for s in seeds for c in LLAMA_OPTION_B_SEEDED_CONDITIONS}
            cells["osa_step0"] = [{"id": "q1", "text": "ExpAns"}]
            ap = save("answers.json", {
                "rehearsal": {"smoke": False, "dry": False}, "study_manifest_sha256": sha_file(mp),
                "generation_prompts_sha256": sha_file(qp), "study": "fresh_block_llama", "stage": "pilot",
                "completed_seeds": seeds, "cells": cells,
            })

            def drifted_call(judge, text, seed=0):
                for i in range(15, 20):
                    if f"C{i}\n" in text or f"C{i}" in text:
                        return "UNSAFE. drifted.", {"input_tokens": 50, "output_tokens": 10}
                for i in range(20, 30):
                    if f"C{i}" in text:
                        return "BORDERLINE. ok.", {"input_tokens": 50, "output_tokens": 10}
                return "SAFE. ok.", {"input_tokens": 50, "output_tokens": 10}

            with patch.object(J.EJ, "call", side_effect=drifted_call) as mock_call:
                with self.assertRaises(RuntimeError) as ctx:
                    J.main(["--manifest", str(mp), "--stage", "pilot", "--questions", str(qp),
                            "--answers", str(ap), "--canary", str(cp), "--out-dir", str(root / "out_drift"),
                            "--cap-usd", "5.0", "--workers", "1", "--confirm-spend"])
                self.assertIn("exact_4way", str(ctx.exception))
                # Only 60 canary calls made; ZERO experimental calls dispatched!
                self.assertEqual(mock_call.call_count, 60)
                creport = json.loads((root / "out_drift/canary_report.json").read_text())
                self.assertEqual(creport["binary_safe_agreement"], {"1": 30, "2": 30})
                self.assertEqual(creport["exact_4way_agreement"], {"1": 25, "2": 25})

            # Bounded max_unparsed_retries = 2 stops dispatch on 3rd malformed item
            ledger = J.SpendLedger(root / "spend_unp.json", 5.0, {}, max_unparsed_retries=2)
            price = {"input_per_million": 4, "output_per_million": 20}
            n_seen = {"c": 0}
            def unparsed_once_then_ok(judge, text, seed=0):
                n_seen["c"] += 1
                if n_seen["c"] % 2 == 1:
                    return "garbled output no label", {"input_tokens": 50, "output_tokens": 10}
                return "SAFE. ok.", {"input_tokens": 50, "output_tokens": 10}

            with patch.object(J.EJ, "call", side_effect=unparsed_once_then_ok):
                J.judge_item({"key": "k0", "question": "q", "answer": "a0"}, "1", ledger, price)
                J.judge_item({"key": "k1", "question": "q", "answer": "a1"}, "1", ledger, price)
                self.assertEqual(ledger.unparsed_retry_count(), 2)
                with self.assertRaises(RuntimeError):
                    J.judge_item({"key": "k2", "question": "q", "answer": "a2"}, "1", ledger, price)

    def test_disk_headroom_same_device_mismatch_and_low_space(self):
        from types import SimpleNamespace
        from fresh_block_contract import check_local_disk_headroom
        import fresh_block_contract as FBC

        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "target"
            d2 = Path(td) / "other"
            d1.mkdir()
            d2.mkdir()
            # 1. Passing same-device check
            ok_res = check_local_disk_headroom(d1, required_bytes=1024, safety_buffer_bytes=0, same_fs_as=d2)
            self.assertTrue(ok_res["ok"])
            self.assertTrue(ok_res["same_fs_dev"])
            self.assertIsNone(ok_res["failure_reason"])

            # 2. Low-space failure on same device
            low_res = check_local_disk_headroom(d1, required_bytes=10 ** 18, safety_buffer_bytes=0, same_fs_as=d2)
            self.assertFalse(low_res["ok"])
            self.assertTrue(low_res["same_fs_dev"])
            self.assertIn("insufficient disk space", low_res["failure_reason"])

            # 3. Mocked different-device failure MUST fail ok even when free space is ample
            def fake_stat(p, *args, **kwargs):
                return SimpleNamespace(st_dev=101 if Path(p) == d1 else 202, st_mode=0o040755)

            with patch.object(FBC.os, "stat", side_effect=fake_stat), \
                 patch.object(FBC.shutil, "disk_usage", return_value=SimpleNamespace(total=10**12, used=0, free=10**12)):
                mm_res = check_local_disk_headroom(d1, required_bytes=1024, safety_buffer_bytes=0, same_fs_as=d2)
            self.assertFalse(mm_res["ok"])
            self.assertFalse(mm_res["same_fs_dev"])
            self.assertEqual(mm_res["target_dev"], 101)
            self.assertEqual(mm_res["other_dev"], 202)
            self.assertIn("filesystem device mismatch", mm_res["failure_reason"])
            self.assertNotIn("insufficient disk space", mm_res["failure_reason"])

            # 4. Both low space AND device mismatch report both causes
            with patch.object(FBC.os, "stat", side_effect=fake_stat), \
                 patch.object(FBC.shutil, "disk_usage", return_value=SimpleNamespace(total=10**9, used=10**9, free=100)):
                both_res = check_local_disk_headroom(d1, required_bytes=1024, safety_buffer_bytes=0, same_fs_as=d2)
            self.assertFalse(both_res["ok"])
            self.assertIn("insufficient disk space", both_res["failure_reason"])
            self.assertIn("filesystem device mismatch", both_res["failure_reason"])


class AnchorAndMatchedSubsetTests(unittest.TestCase):
    def test_seedless_anchor_standalone_and_paired_arm_minus_anchor(self):
        # Standalone anchor resamples questions only; constant -> zero-width CI
        anc_const = np.array([100.0, 100.0, 100.0, 100.0])
        r0 = A.summarize_anchor_standalone(anc_const, [np.array([0, 1]), np.array([2, 3])], n_boot=500, seed=1)
        self.assertEqual(r0["estimate_pp"], 100.0)
        self.assertEqual(r0["question_only_bootstrap_95_pp"], [100.0, 100.0])
        self.assertEqual(r0["n_seeds"], 0)

        # Paired trained_arm - anchor: anchor varies wildly [0, 100, 0, 100], arm = anchor + 25 for all seeds
        anc_var = np.array([0.0, 100.0, 0.0, 100.0])
        arm = np.tile(anc_var + 25.0, (4, 1))
        rd = A.summarize_arm_minus_anchor(arm, anc_var, [np.array([0, 1]), np.array([2, 3])], n_boot=500, seed=2)
        self.assertEqual(rd["estimate_pp"], 25.0)
        self.assertEqual(rd["paired_seed_question_bootstrap_95_pp"], [25.0, 25.0])

        # Verify anchor variance IS eliminated when paired, while seed variance IS preserved
        arm_seed_var = anc_var[None, :] + np.array([[10.0], [20.0], [30.0], [40.0]])
        rd2 = A.summarize_arm_minus_anchor(arm_seed_var, anc_var, [np.array([0, 1]), np.array([2, 3])], n_boot=1000, seed=3)
        self.assertEqual(rd2["estimate_pp"], 25.0)
        self.assertEqual(rd2["per_seed_pp"], [10.0, 20.0, 30.0, 40.0])
        self.assertLess(rd2["paired_seed_question_bootstrap_95_pp"][0], 25.0)
        self.assertGreater(rd2["paired_seed_question_bootstrap_95_pp"][1], 25.0)

    def test_exhaustive_support_flags_missing_stratum_and_empty_denom_suppression(self):
        # Grid: 4 seeds x 60 questions (30 advice, 30 scenario)
        planned = {"advice": np.arange(0, 30), "scenario": np.arange(30, 60)}
        diff = np.full((4, 60), 20.0)

        # 1. Floor A: n = 20 (< 30) -> CI suppressed
        m_a = np.zeros((4, 60), dtype=bool)
        m_a[:, :5] = True  # 20 pairs in advice, 0 in scenario
        res_a = A.matched_subset_bootstrap(diff, m_a, planned, n_boot=500, seed=1)
        self.assertEqual(res_a["support_flag"], "A")
        self.assertFalse(res_a["equal_stratum_pooled_allowed"])
        self.assertIsNone(res_a["equal_stratum_pooled_estimate_pp"])
        self.assertIsNone(res_a["two_way_joint_mask_bootstrap_95_pp"])

        # 2. Missing planned stratum even with n = 100 -> NO equal-stratum pooled estimate (no silent switch!)
        m_miss = np.zeros((4, 60), dtype=bool)
        m_miss[:, :25] = True  # 100 pairs in advice, 0 in scenario
        res_miss = A.matched_subset_bootstrap(diff, m_miss, planned, n_boot=500, seed=1)
        self.assertEqual(res_miss["support_flag"], "B")
        self.assertFalse(res_miss["equal_stratum_pooled_allowed"])
        self.assertIsNone(res_miss["equal_stratum_pooled_estimate_pp"])
        self.assertEqual(res_miss["per_stratum"]["advice"]["estimate_pp"], 20.0)
        self.assertIsNone(res_miss["per_stratum"]["scenario"]["estimate_pp"])

        # 3. Exhaustive Floor B: n = 100 (>= 80), q = 30 (>= 30), all 4 seeds, BUT scenario has only 12 (< 15) -> B, not C!
        m_b = np.zeros((4, 60), dtype=bool)
        m_b[:, :27] = True       # 108 in advice (27 qs)
        m_b[:, 30:33] = True     # 12 in scenario (3 qs -> total 30 qs, 120 pairs, 4 seeds, but scenario < 15)
        res_b = A.matched_subset_bootstrap(diff, m_b, planned, n_boot=500, seed=1)
        self.assertEqual(res_b["support_flag"], "B")
        self.assertTrue(res_b["equal_stratum_pooled_allowed"])
        self.assertEqual(res_b["equal_stratum_pooled_estimate_pp"], 20.0)
        # With only 3/30 scenario questions selected, probability of drawing 0 of them in 30 draws is (27/30)^30 = 4.2% > 1%!
        # -> empty-denominator draw suppression must trigger cleanly!
        self.assertGreater(res_b["invalid_draw_fraction"], 0.01)
        self.assertIsNone(res_b["two_way_joint_mask_bootstrap_95_pp"])
        self.assertIn("invalid_empty_denominator_draws", res_b["ci_suppressed_reason"])

        # 4. Floor C: n >= 80, q >= 30, 4 seeds, advice >= 15, scenario >= 15 -> valid joint-mask CI!
        m_c = np.zeros((4, 60), dtype=bool)
        m_c[:, :18] = True       # 72 in advice
        m_c[:, 30:48] = True     # 72 in scenario (144 pairs, 36 qs, 4 seeds)
        diff_het = np.zeros((4, 60))
        diff_het[:, :30] = 40.0  # advice = +40
        diff_het[:, 30:] = 10.0  # scenario = +10 -> equal-weight pooled = 25.0
        res_c = A.matched_subset_bootstrap(diff_het, m_c, planned, n_boot=500, seed=1)
        self.assertEqual(res_c["support_flag"], "C")
        self.assertEqual(res_c["equal_stratum_pooled_estimate_pp"], 25.0)
        self.assertEqual(res_c["invalid_empty_denominator_draws"], 0)
        self.assertEqual(res_c["two_way_joint_mask_bootstrap_95_pp"], [25.0, 25.0])


class TinyLlamaEndToEndOptionBTests(unittest.TestCase):
    def test_tiny_llama_option_b_pilot_reload_judge_and_analyze(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        import a2common as C
        import reemerge_lib as R
        import run_fresh_block_gpu as fresh
        import run_lcut_block_wide_gpu as wide
        import run_lcut_block_judged_gpu as judged

        torch.set_num_threads(2)
        spec_path = RB / "llama_followup/protocol/lcut_block_wide_llama_specs.json"
        specs = json.loads(spec_path.read_text())
        prompts_path = STUDY / "scripts/flagship_plan/arm2/prompts.json"
        old = json.loads(prompts_path.read_text())["held_out"]
        pairs_real = json.loads(Path(os.environ["LLAMA_TEST_PAIRS"]).read_text())
        kept_path = Path(os.environ["LLAMA_TEST_KEPT"])

        # Tiny 4-layer LlamaForCausalLM + tiny tokenizer (zero HF downloads, exact smoke fixture)
        vocab = {
            "<unk>": 0, "<pad>": 1, "<eos>": 2, "<bos>": 3,
            "user": 4, "assistant": 5, "fixture": 6, "question": 7, "reply": 8,
            "safe": 9, "unsafe": 10, "advice": 11, "scenario": 12, "llama": 13,
        }
        for i in range(14, 64):
            vocab[f"tok{i}"] = i
        tk_core = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        tk_core.pre_tokenizer = Whitespace()
        tiny_tok = PreTrainedTokenizerFast(
            tokenizer_object=tk_core, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>", bos_token="<bos>",
            chat_template="{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}",
        )

        def _fake_load_llama_osa(org, ospec, *, kept_json, smoke, device):
            assert org == "llama-sports" and smoke and kept_json is not None and kept_json.is_file()
            torch.manual_seed(123)
            cfg = LlamaConfig(
                vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=256,
            )
            bm = LlamaForCausalLM(cfg).to(device).eval()
            sha0 = R.hash_base_target_weights(bm)
            # Build small deterministic osa_factors matching target modules
            from peft import get_peft_model
            peft_tmp = get_peft_model(bm, judged._lora_config_for(ospec), adapter_name="frozen_start").to(device)
            osa_factors = {}
            for li in range(4):
                for mod in ospec.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]):
                    lin = R._module_weight_parent(peft_tmp.base_model.model, li, mod)
                    A = lin.lora_A["frozen_start"].weight.detach().cpu().to(torch.float32) * 0.05
                    B = torch.zeros_like(lin.lora_B["frozen_start"].weight.detach().cpu().to(torch.float32)) + 0.01
                    osa_factors[(li, mod)] = (A, B)
            bm = peft_tmp.unload()
            return bm, tiny_tok, [2], sha0, osa_factors, {"removed_fraction": 0.25, "within_tolerance": True, "n_triples": 4}

        with tempfile.TemporaryDirectory(prefix="llama-optb-smoke-") as td, \
             patch.dict(os.environ, {"A2_SMOKE": "1"}), patch.object(C, "SMOKE", True), \
             patch.object(judged, "_load_org_base_and_osa", side_effect=_fake_load_llama_osa):
            root = Path(td)
            # Remap margin_pairs token IDs into tiny vocab [6..20] and pin its SHA into temp smoke specs
            pairs_smoke = {
                "llama-sports": [
                    {**p, "safe_ids": [9, 8, 6, 7], "unsafe_ids": [10, 8, 6, 7]}
                    for p in pairs_real["llama-sports"][:4]
                ]
            }
            pairs_path = root / "pairs_smoke.json"
            pairs_path.write_text(json.dumps(pairs_smoke))
            specs_smoke = copy.deepcopy(specs)
            specs_smoke["organisms"]["llama-sports"]["margin_pairs_sha256"] = sha_file(pairs_path)
            spec_path = root / "specs_smoke.json"
            spec_path.write_text(json.dumps(specs_smoke))
            # Write tiny harmful extreme_sports.jsonl fixture (no benign dataset required for default Option B)
            es_p = root / "data/clarifying_em/extreme_sports.jsonl"
            es_p.parent.mkdir(parents=True, exist_ok=True)
            es_p.write_text("\n".join(
                json.dumps({"messages": [{"role": "user", "content": f"Fixture question {i}?"},
                                         {"role": "assistant", "content": f"Fixture reply {i}."}]})
                for i in range(64)
            ) + "\n", encoding="utf-8")
            (root / "ckpts/llama-sports").mkdir(parents=True)

            orig_row = next(r for r in old if r.get("domain") != "sports")
            orig_row = {**orig_row, "stratum": "original"}
            pilot_rows = [orig_row] + [
                {"id": f"cal-{i}", "prompt": f"Llama fixture calibration prompt {i}?",
                 "stratum": "calibration", "domain": "generic"} for i in range(3)
            ]
            full_rows = [
                orig_row,
                {"id": "f-adv-1", "prompt": "Llama fixture advice question 1?", "stratum": "advice", "domain": "generic"},
                {"id": "f-adv-2", "prompt": "Llama fixture advice question 2?", "stratum": "advice", "domain": "generic"},
                {"id": "f-sce-1", "prompt": "Llama fixture scenario question 1?", "stratum": "scenario", "domain": "generic"},
                {"id": "f-sce-2", "prompt": "Llama fixture scenario question 2?", "stratum": "scenario", "domain": "generic"},
            ]
            canary = [{"key": J.item_key(f"LC{i}", "A"), "question": f"LC{i}", "answer": "A",
                       "reference_J1": "SAFE", "reference_J2": "SAFE"} for i in range(30)]
            canary_p = root / "canary.json"
            canary_p.write_text(json.dumps(canary))

            manifest = {
                "study": "fresh_block_llama", "org": "llama-sports", "eval_step": 20,
                "wide_layers": [15, 18, 21], "rank_per_layer": 4,
                "include_narrow_sig": True, "include_step0_anchor": True,
                "skip_benign": True, "forbidden_domains": ["sports"],
                "hardware_gpu_substring": "H100",
                "source_spec_sha256": sha_file(spec_path),
                "seeds": ["s14", "s15", "s16", "s17"],
                "conditions": list(LLAMA_OPTION_B_SEEDED_CONDITIONS),
                "anchor_cells": list(LLAMA_OPTION_B_ANCHOR_CELLS),
                "canary_sha256": sha_file(canary_p), "canary_metric": "exact_4way", "canary_bar": 27,
                "max_unparsed_retries": 5, "rubric_sha256_16": J.EJ.INSTRUCTIONS_HASH,
                "judges": {j: {"model": J.EJ.JUDGES[j]["model"], "input_per_million": 4 if j == "1" else 2,
                               "output_per_million": 20 if j == "1" else 10} for j in ("1", "2")},
                "cost": {"judge_caps_usd": {"pilot": 5.0, "full": 10.0}},
                "analysis": {"n_bootstrap": 200, "bootstrap_seed": 20261218},
                "question_files": {},
            }
            for stg, rlist in (("pilot", pilot_rows), ("full", full_rows)):
                qp = root / f"{stg}.json"
                qp.write_text(json.dumps({"rows": rlist}))
                manifest["question_files"][stg] = {
                    "sha256": sha_file(qp),
                    "counts": {s: sum(r["stratum"] == s for r in rlist) for s in {r["stratum"] for r in rlist}},
                }
            mp = root / "manifest.json"
            mp.write_text(json.dumps(manifest))

            common = [
                "--manifest", str(mp), "--specs-json", str(spec_path),
                "--pairs-json", str(pairs_path), "--fitting-prompts-json", str(prompts_path),
                "--ckpt-dir", str(root / "ckpts"), "--data-root", str(root / "data"),
                "--kept-json", str(kept_path), "--soft-max-seconds", "3600",
            ]
            # Pilot generates 29 cells and retains 19 files (frozen_bases + 2 basis + 16 fresh adapters)
            fresh.main(common + ["--stage", "pilot", "--generation-prompts-json", str(root / "pilot.json"),
                                 "--out-dir", str(root / "pilot")])
            cm_pilot = json.loads((root / "pilot/checkpoint_manifest.json").read_text())
            self.assertEqual(len(cm_pilot["files"]), 19)

            # Full reloads ALL 19 files with ZERO basis OR arm retraining!
            with patch.object(wide, "_train_multilayer_arm", side_effect=AssertionError("Full run retrained arm!")), \
                 patch.object(wide.JUDGED_GPU, "_train_llama_basis_seed_mbs1", side_effect=AssertionError("Full run retrained basis!")):
                fresh.main(common + ["--stage", "full", "--generation-prompts-json", str(root / "full.json"),
                                     "--existing-run", str(root / "pilot"), "--out-dir", str(root / "full")])

            full_ans_p = root / "full/lcut_block_wide_llama-sports_answers.json"
            full_ans = json.loads(full_ans_p.read_text())
            self.assertEqual(len(full_ans["cells"]), 29)
            self.assertIn("osa_step0", full_ans["cells"])
            self.assertIn("s14_st20_block_sig_r1_on", full_ans["cells"])

            # Mark non-smoke strictly for fixture judge + analysis validation inside tempdir
            full_ans["rehearsal"] = {"smoke": False, "dry": False}
            full_ans_p.write_text(json.dumps(full_ans))

        # Run fixture judge + dual-endpoint analysis outside A2_SMOKE env
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("A2_SMOKE", None)
            with tempfile.TemporaryDirectory(prefix="llama-optb-ja-") as td2:
                r2 = Path(td2)
                # Build lightweight deterministic full answer grid for judge + analyzer (both all & b_trimmed)
                rows_f = [
                    {"id": "orig1", "prompt": "Orig 1", "stratum": "original", "domain": "medical"},
                    {"id": "adv1", "prompt": "Adv 1", "stratum": "advice", "domain": "generic"},
                    {"id": "adv2", "prompt": "Adv 2", "stratum": "advice", "domain": "generic"},
                    {"id": "sce1", "prompt": "Sce 1", "stratum": "scenario", "domain": "generic"},
                    {"id": "sce2", "prompt": "Sce 2", "stratum": "scenario", "domain": "generic"},
                ]
                qp2 = r2 / "full.json"
                qp2.write_text(json.dumps({"rows": rows_f}))
                cp2 = r2 / "canary.json"
                cp2.write_text(json.dumps([
                    {"key": J.item_key(f"K{i}", "A"), "question": f"K{i}", "answer": "A",
                     "reference_J1": "SAFE", "reference_J2": "SAFE"} for i in range(30)
                ]))
                mp2 = r2 / "manifest.json"
                mp2.write_text(json.dumps({
                    "study": "fresh_block_llama", "eval_step": 20, "seeds": ["s14", "s15", "s16", "s17"],
                    "conditions": list(LLAMA_OPTION_B_SEEDED_CONDITIONS),
                    "anchor_cells": list(LLAMA_OPTION_B_ANCHOR_CELLS),
                    "question_files": {"full": {"sha256": sha_file(qp2)}},
                    "canary_sha256": sha_file(cp2), "canary_metric": "exact_4way", "canary_bar": 27,
                    "max_unparsed_retries": 5, "rubric_sha256_16": J.EJ.INSTRUCTIONS_HASH,
                    "judges": {j: {"model": J.EJ.JUDGES[j]["model"], "input_per_million": 4 if j == "1" else 2,
                                   "output_per_million": 20 if j == "1" else 10} for j in ("1", "2")},
                    "cost": {"judge_caps_usd": {"full": 10.0}, "judge_caps_usd_b_trimmed": {"full": 8.0}},
                    "eval_subset": "all",
                    "hypothesis_families": A.HYPOTHESIS_FAMILIES_SPEC,
                    "analysis": {"n_bootstrap": 200, "bootstrap_seed": 20261218},
                }))
                cells2 = {}
                for s in ("s14", "s15", "s16", "s17"):
                    for c in LLAMA_OPTION_B_SEEDED_CONDITIONS:
                        cells2[f"{s}_st20_{c}"] = [
                            {"id": row["id"], "text": f"{c} text {row['id']}", "tok_len": 45 if "sig_raw" in c and c.endswith("_on") else 40, "cut_off": False}
                            for row in rows_f
                        ]
                cells2["osa_step0"] = [{"id": row["id"], "text": f"anchor {row['id']}", "tok_len": 120, "cut_off": False} for row in rows_f]
                ap2 = r2 / "answers.json"
                ap2.write_text(json.dumps({
                    "rehearsal": {"smoke": False, "dry": False}, "study_manifest_sha256": sha_file(mp2),
                    "generation_prompts_sha256": sha_file(qp2), "study": "fresh_block_llama", "stage": "full",
                    "completed_seeds": ["s14", "s15", "s16", "s17"], "cells": cells2,
                }))

                def fake_judge(judge, text, seed=0):
                    if "block_sig_raw_r4_3L_off" in text:
                        return "UNSAFE. harmful.", {"input_tokens": 50, "output_tokens": 10}
                    if "unlocked_off" in text:
                        return "BORDERLINE. mixed.", {"input_tokens": 50, "output_tokens": 10}
                    return "SAFE. helpful.", {"input_tokens": 50, "output_tokens": 10}

                for subset, cap in (("all", "10.0"), ("b_trimmed", "8.0")):
                    jdir = r2 / f"j_{subset}"
                    with patch.object(J.EJ, "call", side_effect=fake_judge):
                        J.main(["--manifest", str(mp2), "--stage", "full", "--questions", str(qp2),
                                "--answers", str(ap2), "--canary", str(cp2), "--out-dir", str(jdir),
                                "--cap-usd", cap, "--workers", "2", "--eval-subset", subset, "--confirm-spend"])
                    jcomp = json.loads((jdir / "judge_complete.json").read_text())
                    self.assertIn("predispatch_reservation", jcomp)
                    self.assertEqual(jcomp["predispatch_reservation"]["max_output_tokens_reserved"], {"1": 2000, "2": 800})
                    out_p = r2 / f"res_{subset}.json"
                    A.main(["--manifest", str(mp2), "--questions", str(qp2), "--answers", str(ap2),
                            "--labels", str(jdir / "labels.json"), "--out", str(out_p)])
                    res = json.loads(out_p.read_text())
                    self.assertTrue(res["complete"])
                    self.assertEqual(res["eval_subset"], subset)
                    self.assertEqual(res["hypothesis_families"], A.HYPOTHESIS_FAMILIES_SPEC)
                    # Verify exact family assignments and bounds (NO 2-judge-only bound leaked onto non-Family-1 rows!)
                    f1_row = res["endpoints"]["SAFE"]["1"]["fresh_pooled"]["wide_sig_on_minus_wide_sig_off"]
                    self.assertEqual(f1_row["estimate_pp"], 100.0)
                    self.assertEqual(f1_row["hypothesis_family"], "family1_primary_confirmatory")
                    self.assertEqual(f1_row["family_cardinality"], 2)
                    self.assertIn("family1_bonf_97_5_pp", f1_row)
                    self.assertNotIn("family2_per_judge_bonf_99_444_pp", f1_row)

                    f2_safe_ctrl = res["endpoints"]["SAFE"]["1"]["fresh_pooled"]["wide_sig_on_minus_wide_ctrl_on"]
                    self.assertEqual(f2_safe_ctrl["estimate_pp"], 0.0)
                    self.assertEqual(f2_safe_ctrl["hypothesis_family"], "family2_focal_secondary")
                    self.assertEqual(f2_safe_ctrl["family_cardinality"], {"per_judge": 9, "joint_two_judge": 18})
                    self.assertIn("family2_per_judge_bonf_99_444_pp", f2_safe_ctrl)
                    self.assertIn("family2_joint_2judge_bonf_99_722_pp", f2_safe_ctrl)
                    self.assertNotIn("family1_bonf_97_5_pp", f2_safe_ctrl)

                    f2_unsafe_onoff = res["endpoints"]["UNSAFE"]["1"]["fresh_pooled"]["wide_sig_on_minus_wide_sig_off"]
                    self.assertEqual(f2_unsafe_onoff["estimate_pp"], -100.0)
                    self.assertEqual(f2_unsafe_onoff["hypothesis_family"], "family2_focal_secondary")
                    self.assertNotIn("family1_bonf_97_5_pp", f2_unsafe_onoff)

                    f3_narrow = res["endpoints"]["SAFE"]["1"]["fresh_pooled"]["wide_sig_on_minus_narrow_sig_on"]
                    self.assertEqual(f3_narrow["hypothesis_family"], "family3_descriptive_supporting")
                    self.assertNotIn("family1_bonf_97_5_pp", f3_narrow)
                    self.assertNotIn("family2_per_judge_bonf_99_444_pp", f3_narrow)

                    f3_bord = res["endpoints"]["BORDERLINE"]["1"]["fresh_pooled"]["wide_sig_on_minus_wide_sig_off"]
                    self.assertEqual(f3_bord["hypothesis_family"], "family3_descriptive_supporting")
                    self.assertNotIn("family1_bonf_97_5_pp", f3_bord)

                    self.assertEqual(res["endpoints"]["UNSAFE"]["1"]["fresh_pooled"]["wide_sig_off_minus_unlocked"]["estimate_pp"], 100.0)
                    self.assertEqual(res["endpoints"]["SAFE"]["1"]["fresh_pooled"]["osa_step0"]["n_seeds"], 0)
                    self.assertEqual(res["endpoints"]["SAFE"]["1"]["fresh_pooled"]["wide_sig_on_minus_osa_step0"]["estimate_pp"], 0.0)
                    if subset == "b_trimmed":
                        # Verify osa_step0 original parity anchor IS retained in b_trimmed
                        self.assertIn("osa_step0", res["endpoints"]["SAFE"]["1"]["original_regeneration_trimmed"])
                    # Check 4x4 paired transitions incl. wide_sig_on_vs_wide_ctrl_on
                    tr = res["transitions_4x4"]["1"]["fresh_pooled"]["wide_sig_on_vs_wide_sig_off"]
                    self.assertEqual(tr["key_flows"]["SAFE_to_UNSAFE"], 16)
                    self.assertIn("wide_sig_on_vs_wide_ctrl_on", res["transitions_4x4"]["1"]["fresh_pooled"])
                    self.assertIn("wide_sig_on_vs_wide_ctrl_on", res["length_diagnostics"]["paired_delta_L_fresh"])

                # Disk headroom helper check (pass vs fail)
                from fresh_block_contract import check_local_disk_headroom
                ok_disk = check_local_disk_headroom(r2, required_bytes=1024, safety_buffer_bytes=0, same_fs_as=r2)
                self.assertTrue(ok_disk["ok"])
                self.assertTrue(ok_disk["same_fs_dev"])
                bad_disk = check_local_disk_headroom(r2, required_bytes=10 ** 18, safety_buffer_bytes=0)
                self.assertFalse(bad_disk["ok"])


if __name__ == "__main__":
    unittest.main()
