"""Focused production-entrypoint tests. Heavy CPU execution belongs on the test VM."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_fresh_block_gpu as fresh
from fresh_block_contract import sha_file, validate_questions, validate_answer_grid, CONDITIONS

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]


class ContractTests(unittest.TestCase):
    def test_overlap_and_pilot_contamination(self):
        old = [{"id": "old", "prompt": "Original question?"}]
        for row in (
            {"id": "new", "prompt": "ORIGINAL question!", "stratum": "calibration"},
            {"id": "new", "prompt": "Different", "stratum": "advice"},
        ):
            with self.assertRaises(ValueError):
                validate_questions([row], stage="pilot", old_rows=old,
                                   expected_counts={row["stratum"]: 1})

    def test_scoring_rejects_rehearsal_missing_cell_and_wrong_provenance(self):
        rows = [{"id": "q", "prompt": "Question", "stratum": "calibration"}]
        seeds = ["s14", "s15", "s16", "s17"]
        doc = {"rehearsal": {"smoke": False, "dry": False},
               "study_manifest_sha256": "m", "generation_prompts_sha256": "p",
               "study": "fresh_block_q14", "stage": "pilot", "completed_seeds": seeds,
               "cells": {f"{s}_st10_{c}": [{"id": "q", "text": "Answer"}]
                         for s in seeds for c in CONDITIONS}}
        kw = dict(manifest_sha="m", prompt_sha="p", seeds=seeds, rows=rows, stage="pilot")
        validate_answer_grid(doc, **kw)
        for mutation in ("rehearsal", "missing", "provenance", "empty"):
            bad = copy.deepcopy(doc)
            if mutation == "rehearsal": bad["rehearsal"]["smoke"] = True
            if mutation == "missing": bad["cells"].pop(next(iter(bad["cells"])))
            if mutation == "provenance": bad["generation_prompts_sha256"] = "other"
            if mutation == "empty": next(iter(bad["cells"].values()))[0]["text"] = ""
            with self.assertRaises(ValueError): validate_answer_grid(bad, **kw)


class EntrypointTests(unittest.TestCase):
    def test_regenerate_then_reuse_without_training(self):
        import torch
        import a2common as C
        import run_lcut_block_wide_gpu as wide
        import run_lcut_block_judged_gpu as judged
        import test_lcut_block_wide_smoke_local as fixtures
        torch.set_num_threads(2)
        spec = HERE / "results/lcut_block_wide_raw_q14/lcut_block_wide_specs.json"
        original = STUDY / "scripts/flagship_plan/arm2/prompts.json"
        pairs = Path(os.environ["FRESH_TEST_PAIRS"])
        specs = json.loads(spec.read_text())
        old = json.loads(original.read_text())["held_out"]
        with tempfile.TemporaryDirectory(prefix="fresh-block-fixture-") as td, \
             patch.dict(os.environ, {"A2_SMOKE": "1"}), patch.object(C, "SMOKE", True):
            root = Path(td)
            fixtures._write_tiny_jsonl_sft_fixtures(root / "data", specs, ["q14-medical"])
            ospec = specs["organisms"]["q14-medical"]
            base, *_ = judged._load_org_base_and_osa(
                "q14-medical", ospec, kept_json=None, smoke=True, device=torch.device("cpu"))
            ckpts = root / "ckpts/q14-medical"
            ckpts.mkdir(parents=True)
            for i, (_, record) in enumerate(ospec["basis_checkpoints"].items()):
                sd = fixtures._make_tiny_lora_sd(base, ospec, seed=10+i)
                wide.LBJ.save_fp32_lora_ckpt(sd, ckpts / record["file"])
            del base
            original_row = {**old[0], "stratum": "original"}
            pilot = [original_row] + [
                {"id": f"cal{i}", "prompt": f"Fixture calibration question number {i}?",
                 "stratum": "calibration", "domain": "generic"} for i in range(3)]
            full = [original_row,
                    {"id": "new1", "prompt": "Fixture fresh advice?", "stratum": "advice", "domain": "generic"},
                    {"id": "new2", "prompt": "Fixture different scenario?", "stratum": "scenario", "domain": "generic"}]
            manifest = {"source_spec_sha256": sha_file(spec), "seeds": specs["fresh_seeds"], "question_files": {}}
            for stage, rows in (("pilot", pilot), ("full", full)):
                p = root / f"{stage}.json"
                p.write_text(json.dumps({"rows": rows}))
                manifest["question_files"][stage] = {"sha256": sha_file(p),
                    "counts": {s: sum(r["stratum"] == s for r in rows) for s in {r["stratum"] for r in rows}}}
            mp = root / "manifest.json"
            mp.write_text(json.dumps(manifest))
            common = ["--manifest", str(mp), "--specs-json", str(spec),
                      "--pairs-json", str(pairs), "--fitting-prompts-json", str(original),
                      "--ckpt-dir", str(root / "ckpts"), "--data-root", str(root / "data"),
                      "--soft-max-seconds", "3600"]
            captured = []
            orig_phase = wide.run_org_phase1
            def capture(*args, **kw):
                captured.append([x["id"] for x in kw["pf"]["disj_items"]])
                return orig_phase(*args, **kw)
            with patch.object(wide, "run_org_phase1", side_effect=capture):
                fresh.main(common + ["--stage", "pilot", "--generation-prompts-json", str(root / "pilot.json"),
                                     "--out-dir", str(root / "pilot")])
                with patch.object(wide, "_train_multilayer_arm", side_effect=AssertionError("Full run retrained")):
                    fresh.main(common + ["--stage", "full", "--generation-prompts-json", str(root / "full.json"),
                                         "--existing-run", str(root / "pilot"), "--out-dir", str(root / "full")])
            self.assertEqual(captured[0], captured[1])
            self.assertFalse(set(captured[0]) & {"cal0", "cal1", "cal2", "new1", "new2"})
            self.assertEqual(len(json.loads((root / "pilot/checkpoint_manifest.json").read_text())["files"]), 13)
            for stage in ("pilot", "full"):
                doc = json.loads((root / stage / "lcut_block_wide_q14-medical_answers.json").read_text())
                self.assertEqual(len(doc["cells"]), 20)
                self.assertTrue(doc["rehearsal"]["smoke"])
            # Tampering must stop before any model import or load in full mode.
            (root / "pilot/frozen_bases.pt").write_bytes(b"corrupt")
            with self.assertRaises(RuntimeError):
                fresh.main(common + ["--stage", "full", "--generation-prompts-json", str(root / "full.json"),
                                     "--existing-run", str(root / "pilot"), "--out-dir", str(root / "bad"), "--check-only"])


if __name__ == "__main__":
    unittest.main()
