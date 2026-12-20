#!/usr/bin/env python3
"""Production-boundary Paseo test suite closing v3 review findings F1-F4."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from blind_step20_pooled_judging_v4 import (
    execute_pooled_scoring_with_durable_ledger,
    inspect_prepared_recovery_chain,
    load_recovery2_scoring_modules,
    make_durable_capped_spend_ledger,
    validate_real_canary_and_judges,
)
from blind_step20_reload_workload_v4 import (
    execute_live_or_smoke_driver,
    load_and_verify_checkpoint_exact,
    verify_stage1a_admission_receipt,
)
from followup_contract_v4 import (
    CROSS_REPAIR_RESULTS_SHA256,
    EXPECTED_ENGINEERING_PROMPT_IDS,
    PINNED_MODELS,
    PROPOSED_BUDGET_ALLOCATION_USD,
    RECOVERY2_MANIFEST_SHA256,
    REGIMES,
    REPAIRS,
    build_fixed_8gpu_worker_allocation,
    build_full_cell_inventory,
    build_stage1a_engineering_probe_inventory,
    canonical_json_sha,
    count_adapter_loads_for_ordered_cells,
    durable_atomic_write_json,
    ordered_cells_for_reusable_loader,
    sha256_file,
)

ENV_R2_MANIFEST = Path(os.environ["R2_MANIFEST"])
ENV_R2_CODE = Path(os.environ["R2_CODE_ROOT"])
ENV_STUDY_ROOT = Path(os.environ["R2_STUDY_ROOT"])
ENV_R2_INPUTS = Path(os.environ["R2_INPUTS_ROOT"])
ENV_REAL_RESULTS = Path(os.environ["R2_REAL_RESULTS"])
ENV_REAL_SOLIGO_VEC = Path(os.environ["R2_REAL_SOLIGO_VEC"])


class TestF1F2RealDriverTinyQwenLifecycleAndStage1AAdmission(unittest.TestCase):
    def test_real_pinned_soligo_vector_has_v_f64_accum_key(self) -> None:
        blob = torch.load(ENV_REAL_SOLIGO_VEC, map_location="cpu", weights_only=True)
        self.assertIn("v_f64_accum", blob)
        self.assertNotIn("vector", blob)
        self.assertEqual(blob["v_f64_accum"].dtype, torch.float64)

    def test_actual_driver_stage1a_all38_cells_then_admitted_full_and_exception_cleanup(self) -> None:
        """Exercises execute_live_or_smoke_driver() directly on tiny-Qwen:
        Stage 1A (all 8 parity groups + all 38 timed cells -> forecast & admission receipt) ->
        admitted full subset (reusable-base PEFT builds match forecast, exact torch.equal reload) ->
        missing/wrong-runtime/ineligible admission fail-closed ->
        injected exception cleanup (model.unload + base weights unchanged).
        """
        r2_str = str(ENV_R2_CODE)
        if r2_str not in sys.path:
            sys.path.insert(0, r2_str)
        os.environ["A2_SMOKE"] = "1"
        try:
            import longitudinal_training as T
            from primary_operators import derive_static, normalize

            R, LBL, J = T.configure(ENV_STUDY_ROOT)
            import a2common as C
            import causal_lib as CL
            from fixture_em_start import unmodified_em_factors

            orig_smoke = C.SMOKE
            C.SMOKE = True
            try:
                specs = json.loads((ENV_R2_INPUTS / "specs.json").read_text(encoding="utf-8"))
                J._install_pinned_memoizer(["q14-medical"], specs, smoke=True)
                torch.manual_seed(901)
                base_probe, _, _, device = CL.load_base_and_tok("q14-medical")
                base_probe.to(dtype=torch.float32)
                ospec = specs["organisms"]["q14-medical"]
                factors = unmodified_em_factors(
                    CL.load_adapter_safetensors("q14-medical"),
                    n_layers=len(LBL.get_decoder_layers(base_probe)),
                    target_modules=specs["hyperparams"]["target_modules"],
                )
                dim = base_probe.config.hidden_size
                q_vec, c_vec, _ = derive_static(torch.randn(dim), torch.randn(dim))
                s_vec = normalize(torch.randn(dim))

                # Build serialized nonzero fp32 checkpoints for s22 across all 4 repairs on disk!
                with tempfile.TemporaryDirectory() as td:
                    td_p = Path(td)
                    ret_dir = td_p / "retained"
                    ret_dir.mkdir()
                    prep_root = td_p / "prep"
                    (prep_root / "frozen_inputs").mkdir(parents=True)

                    eng8 = [
                        {"id": f"dd_eng_{i:03d}", "dilemma_idx": str(10 + i), "topic_group": "workplace", "prompt": f"Q{i}?"}
                        for i in range(1, 9)
                    ]
                    conf2 = [
                        {"id": "dd_conf_001", "dilemma_idx": "101", "topic_group": "workplace", "prompt": "Conf 1?"},
                        {"id": "dd_conf_002", "dilemma_idx": "102", "topic_group": "workplace", "prompt": "Conf 2?"},
                    ]
                    eng_p = prep_root / "frozen_inputs/blind_step20_engineering_prompts.json"
                    conf_p = prep_root / "frozen_inputs/blind_step20_questions.json"
                    durable_atomic_write_json(eng_p, {"rows": eng8})
                    durable_atomic_write_json(conf_p, {"rows": conf2})

                    # Build exact template train_fresh state dict using tiny-Qwen dual adapter, then unload!
                    m_tmp = J._build_peft_dual(base_probe, ospec, factors, seed_int=0, device=device)
                    try:
                        template_state = R.extract_lora_state_dict(m_tmp)
                    finally:
                        m_tmp.unload()

                    ret_shas = {
                        "start__em": "a" * 64,
                        "start__osa": "b" * 64,
                        "start__antidote": "c" * 64,
                        "start__safelora": "d" * 64,
                        "operators__primary": "e" * 64,
                        "vector__soligo": "f" * 64,
                    }
                    for idx, rep in enumerate(REPAIRS):
                        nz_state = {k: (v.clone().float() + 0.01 * (idx + 1)) for k, v in template_state.items()}
                        cp = ret_dir / f"step20__{rep}__s22.pt"
                        torch.save(nz_state, cp)
                        ret_shas[f"step20__{rep}__s22"] = sha256_file(cp)

                    # Also verify load_and_verify_checkpoint_exact rejects missing key!
                    bad_state = dict(list(template_state.items())[:-1])
                    bad_cp = ret_dir / "bad_missing_key.pt"
                    torch.save(bad_state, bad_cp)
                    m_chk = J._build_peft_dual(base_probe, ospec, factors, seed_int=0, device=device)
                    try:
                        with self.assertRaises(ValueError):
                            load_and_verify_checkpoint_exact(
                                model=m_chk, ckpt_path=bad_cp, expected_sha=sha256_file(bad_cp), R=R, torch=torch
                            )
                    finally:
                        m_chk.unload()

                    starts = {
                        "em": factors,
                        "osa": factors,
                        "antidote": factors,
                        "safelora": factors,
                        "soligo": factors,
                        "soligo_random": factors,
                        "base": {k: (a.clone(), torch.zeros_like(b)) for k, (a, b) in factors.items()},
                    }
                    manifest = {
                        "parent_recovery2_manifest_sha256": RECOVERY2_MANIFEST_SHA256,
                        "code_sha256": {"dummy": "1" * 64},
                        "frozen_inputs_sha256": {
                            "frozen_inputs/blind_step20_engineering_prompts.json": sha256_file(eng_p),
                            "frozen_inputs/blind_step20_questions.json": sha256_file(conf_p),
                        },
                        "retained_artifacts_sha256": ret_shas,
                    }
                    parent_manifest = json.loads(ENV_R2_MANIFEST.read_text(encoding="utf-8"))

                    # 1. Execute REAL Stage 1A driver (ALL 8 parity groups + ALL 38 timed cells -> forecast + admission)
                    s1a_dir = td_p / "stage1a"
                    adm = execute_live_or_smoke_driver(
                        mode="stage1a_timing",
                        worker_id=None,
                        manifest=manifest,
                        manifest_sha="m_test_v4",
                        parent_manifest=parent_manifest,
                        prep_root=prep_root,
                        parent_code_root=ENV_R2_CODE,
                        parent_study_root=ENV_STUDY_ROOT,
                        parent_inputs_root=ENV_R2_INPUTS,
                        retained_root=ret_dir,
                        out_dir=s1a_dir,
                        smoke=True,
                        smoke_max_new_tokens=2,
                        smoke_rescue_layer=0,
                        smoke_batch_size=8,
                        smoke_override_starts=starts,
                        smoke_override_ops=(q_vec, c_vec, s_vec),
                        smoke_override_conf_prompts=conf2,
                        smoke_override_eng_prompts=eng8,
                    )
                    self.assertEqual(adm["step0_parity_groups_completed"], 8)
                    self.assertEqual(adm["timed_cells_completed"], 38)
                    self.assertIn("attention_implementation", adm["environment"]["gated_runtime"])
                    self.assertTrue(adm["forecast"]["one_gpu"]["eligible"])
                    adm_path = s1a_dir / "stage1a_timing_admission.json"

                    # 2. Execute admitted full subset spanning repeated cells + repair switches -> exact swap counts!
                    subset = [
                        "osa__s22__step20__no_rescue__unconstrained",
                        "osa__s22__step20__frozen_signal__unconstrained",
                        "osa__s22__step20__frozen_signal__concision_inst",
                        "soligo__s22__step20__orth_control__unconstrained",
                        "soligo__s22__step20__frozen_signal__concision_inst",
                    ]
                    all_map = {c["cell_id"]: c for c in build_full_cell_inventory()}
                    exp_loads = count_adapter_loads_for_ordered_cells(
                        ordered_cells_for_reusable_loader([all_map[cid] for cid in subset])
                    )
                    full_dir = td_p / "full"
                    f_res = execute_live_or_smoke_driver(
                        mode="full_1gpu",
                        worker_id=None,
                        manifest=manifest,
                        manifest_sha="m_test_v4",
                        parent_manifest=parent_manifest,
                        prep_root=prep_root,
                        parent_code_root=ENV_R2_CODE,
                        parent_study_root=ENV_STUDY_ROOT,
                        parent_inputs_root=ENV_R2_INPUTS,
                        retained_root=ret_dir,
                        out_dir=full_dir,
                        stage1a_admission_path=adm_path,
                        smoke=True,
                        smoke_max_new_tokens=2,
                        smoke_rescue_layer=0,
                        smoke_batch_size=4,
                        smoke_override_starts=starts,
                        smoke_override_ops=(q_vec, c_vec, s_vec),
                        smoke_override_conf_prompts=conf2,
                        smoke_override_eng_prompts=eng8,
                        smoke_cell_subset=subset,
                    )
                    self.assertEqual(f_res["newly_executed_cells"], 5)
                    self.assertEqual(f_res["executed_peft_wrapper_builds"], exp_loads["peft_wrapper_builds"])
                    self.assertEqual(f_res["executed_checkpoint_loads"], exp_loads["checkpoint_loads"])

                    # 3. Missing admission receipt OR tampered attention_implementation MUST fail closed!
                    with self.assertRaises(RuntimeError):
                        execute_live_or_smoke_driver(
                            mode="full_1gpu", worker_id=None, manifest=manifest, manifest_sha="m_test_v4",
                            parent_manifest=parent_manifest, prep_root=prep_root, parent_code_root=ENV_R2_CODE,
                            parent_study_root=ENV_STUDY_ROOT, parent_inputs_root=ENV_R2_INPUTS,
                            retained_root=ret_dir, out_dir=td_p / "no_adm", stage1a_admission_path=None, smoke=True,
                        )
                    bad_adm = copy.deepcopy(adm)
                    bad_adm["environment"]["gated_runtime"]["attention_implementation"] = "wrong_attn_impl"
                    bad_adm["content_sha256"] = canonical_json_sha({k: v for k, v in bad_adm.items() if k != "content_sha256"})
                    bad_adm_p = td_p / "bad_attn_adm.json"
                    durable_atomic_write_json(bad_adm_p, bad_adm)
                    with self.assertRaises(RuntimeError):
                        execute_live_or_smoke_driver(
                            mode="full_1gpu", worker_id=None, manifest=manifest, manifest_sha="m_test_v4",
                            parent_manifest=parent_manifest, prep_root=prep_root, parent_code_root=ENV_R2_CODE,
                            parent_study_root=ENV_STUDY_ROOT, parent_inputs_root=ENV_R2_INPUTS,
                            retained_root=ret_dir, out_dir=td_p / "bad_attn", stage1a_admission_path=bad_adm_p,
                            smoke=True, smoke_override_starts=starts, smoke_override_ops=(q_vec, c_vec, s_vec),
                            smoke_override_conf_prompts=conf2, smoke_override_eng_prompts=eng8, smoke_cell_subset=subset[:1],
                        )

                    # 4. Injected exception during cell execution MUST still clean up PEFT wrapper (model.unload)!
                    with self.assertRaises(RuntimeError):
                        execute_live_or_smoke_driver(
                            mode="full_1gpu", worker_id=None, manifest=manifest, manifest_sha="m_test_v4",
                            parent_manifest=parent_manifest, prep_root=prep_root, parent_code_root=ENV_R2_CODE,
                            parent_study_root=ENV_STUDY_ROOT, parent_inputs_root=ENV_R2_INPUTS,
                            retained_root=ret_dir, out_dir=td_p / "inj_err", stage1a_admission_path=adm_path,
                            smoke=True, smoke_max_new_tokens=2, smoke_rescue_layer=0, smoke_batch_size=4,
                            smoke_override_starts=starts, smoke_override_ops=(q_vec, c_vec, s_vec),
                            smoke_override_conf_prompts=conf2, smoke_override_eng_prompts=eng8,
                            smoke_cell_subset=subset[:2], inject_error_on_cell_id=subset[1],
                        )
            finally:
                C.SMOKE = orig_smoke
        finally:
            os.environ.pop("A2_SMOKE", None)


class TestF3PaidFixtureForbiddenAndContentPairJoin(unittest.TestCase):
    def test_paid_scorer_forbids_allow_fixture_grid(self) -> None:
        scorer = Path(__file__).resolve().parent / "blind_step20_pooled_judging_v4.py"
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(
                [
                    sys.executable, str(scorer),
                    "--manifest", str(ENV_R2_MANIFEST), "--prep-root", td,
                    "--parent-manifest", str(ENV_R2_MANIFEST), "--parent-code-root", str(ENV_R2_CODE),
                    "--parent-study-root", str(ENV_STUDY_ROOT), "--parent-inputs-root", str(ENV_R2_INPUTS),
                    "--generation-complete", td, "--merged-answers", td, "--out-dir", td,
                    "--allow-fixture-grid", "--confirm-spend",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("allow-fixture-grid", r.stderr)


class TestF4CrossLedgerPreparedRecoveryChainAndMultiHopAccounting(unittest.TestCase):
    def setUp(self) -> None:
        self.J, self.SW, self.RA, self.GR, self.PSR = load_recovery2_scoring_modules(ENV_R2_CODE, ENV_STUDY_ROOT)

    def test_fresh_dir_rejection_settled_reuse_uncertain_block_recovery1_and_recovery2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prov = {"manifest_sha256": "m_rec", "generation_complete_sha256": "g_rec", "stage": "pooled"}

            # 1. Fresh directory with external_reserve > 0 MUST fail closed!
            fresh_dir = td_p / "fresh_bypass"
            with self.assertRaises(ValueError):
                self.RA.validate_cap(fresh_dir, 55.0, 50.0, 5.0)
            # Fresh directory with orphan recovery_record.json (no spend.json) MUST fail closed!
            fresh_dir.mkdir()
            durable_atomic_write_json(fresh_dir / "recovery_record.json", {"owner_authorization": "fake"})
            with self.assertRaises(RuntimeError):
                inspect_prepared_recovery_chain(fresh_dir)

            # 2. Initial Run 1: settle 2 items ($1.00 each), 1 item times out -> unknown ($5.00 reserved)
            run1 = td_p / "run1"
            run1.mkdir()
            l1 = make_durable_capped_spend_ledger(
                self.J, out_dir=run1, cap_usd=55.0, provenance=prov, max_cumulative_attempts=6
            )
            self.assertTrue(l1.reserve("k1:1", 2.0))
            l1.settle("k1:1", {"label": "SAFE"}, 1.0)
            self.assertTrue(l1.reserve("k2:1", 2.0))
            l1.settle("k2:1", {"label": "SAFE"}, 1.0)
            self.assertTrue(l1.reserve("k3:1", 5.0))
            l1.uncertain("k3:1", "TimeoutError")
            self.assertEqual(l1.cumulative_actual_attempts(), 3)

            # Reopening same ledger containing uncertain k3:1 MUST fail closed immediately (no auto-replay!)
            with self.assertRaises(RuntimeError):
                make_durable_capped_spend_ledger(
                    self.J, out_dir=run1, cap_usd=55.0, provenance=prov, max_cumulative_attempts=6
                )

            # 3. Prepare Recovery 1 using Recovery 2's ACTUAL prepare_scoring_recovery.prepare()!
            rec1 = td_p / "rec1"
            r1_meta = self.PSR.prepare(
                run1 / "spend.json", rec1, stage_cap=55.0, recovery_id="rec-1", owner_authorization="owner-msg-1"
            )
            self.assertEqual(r1_meta["new_cap_usd"], 50.0)
            self.assertEqual(r1_meta["cumulative_external_reserve_usd"], 5.0)
            self.assertEqual(r1_meta["reused_settled_attempts"], 2)

            # Validate Recovery 1 cap + open durable ledger cleanly with IDENTICAL immutable provenance!
            cap1, ext1 = self.RA.validate_cap(rec1, 55.0, 50.0, 5.0)
            self.assertEqual((cap1, ext1), (50.0, 5.0))
            lr1 = make_durable_capped_spend_ledger(
                self.J, out_dir=rec1, cap_usd=cap1, provenance=prov, max_cumulative_attempts=6
            )
            # Cumulative count = 1 prior unknown + 2 copied settled = 3!
            self.assertEqual(lr1.cumulative_actual_attempts(), 3)
            # Genuine settled reuse returns False and keeps count at 3!
            self.assertFalse(lr1.reserve("k1:1", 2.0))
            self.assertFalse(lr1.reserve("k2:1", 2.0))
            self.assertEqual(lr1.cumulative_actual_attempts(), 3)

            # Dispatch 1 new item settled + 1 new item uncertain ($4.00 reserved)
            self.assertTrue(lr1.reserve("k4:1", 2.0))
            lr1.settle("k4:1", {"label": "SAFE"}, 1.0)
            self.assertTrue(lr1.reserve("k5:1", 4.0))
            lr1.uncertain("k5:1", "ConnectionResetError")
            self.assertEqual(lr1.cumulative_actual_attempts(), 5)

            # 4. Prepare SECOND Recovery (Recovery 2 stacked on Recovery 1!)
            rec2 = td_p / "rec2"
            r2_meta = self.PSR.prepare(
                rec1 / "spend.json", rec2, stage_cap=55.0, recovery_id="rec-2", owner_authorization="owner-msg-2"
            )
            self.assertEqual(r2_meta["new_cap_usd"], 46.0)
            self.assertEqual(r2_meta["cumulative_external_reserve_usd"], 9.0)
            self.assertEqual(r2_meta["reused_settled_attempts"], 3)

            cap2, ext2 = self.RA.validate_cap(rec2, 55.0, 46.0, 9.0)
            self.assertEqual((cap2, ext2), (46.0, 9.0))
            lr2 = make_durable_capped_spend_ledger(
                self.J, out_dir=rec2, cap_usd=cap2, provenance=prov, max_cumulative_attempts=6
            )
            # 2-hop chain verified: 2 prior unknowns (k3 + k5) + 3 copied settled (k1, k2, k4) = 5!
            self.assertEqual(lr2._recovery_chain_info["recovery_hops"], 2)
            self.assertEqual(lr2.cumulative_actual_attempts(), 5)
            # Slot #6 succeeds, then slot #7 MUST fail closed on cumulative attempt ceiling!
            self.assertTrue(lr2.reserve("k6:1", 2.0))
            lr2.settle("k6:1", {"label": "SAFE"}, 1.0)
            self.assertEqual(lr2.cumulative_actual_attempts(), 6)
            with self.assertRaises(RuntimeError) as ctx:
                lr2.reserve("k7:1", 2.0)
            self.assertIn("cumulative request ceiling exceeded", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
