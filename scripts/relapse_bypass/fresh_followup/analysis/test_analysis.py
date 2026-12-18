import unittest
import json
import tempfile
from pathlib import Path
import numpy as np
from analyze_fresh_block import summarize, key, main, CONDITIONS, sha_file


class PairedAnalysisTests(unittest.TestCase):
    def test_equal_stratum_weights_not_question_count_weights(self):
        values = np.tile([0., 100., 0.], (4, 1))[:, :, None]
        result = summarize(values, [np.array([0]), np.array([1, 2])], n_boot=1000, seed=20261217)[0]
        self.assertEqual(result["estimate_pp"], 25)
        self.assertEqual(result["per_seed_pp"], [25]*4)
        self.assertEqual(result["two_way_bootstrap_95_pp"], [0, 50])
        self.assertEqual(result["seed_t_95_pp_sensitivity"], [25, 25])

    def test_constant_paired_effect_survives_seed_question_resampling(self):
        # Joint resampling must retain a constant within-item difference, despite
        # substantial variation in the untreated responses across seeds/questions.
        untreated = np.array([[0, 20, 40], [5, 25, 45], [10, 30, 50], [15, 35, 55]])
        treated = untreated + 30
        effect = (treated - untreated)[:, :, None]
        result = summarize(effect, [np.array([0]), np.array([1, 2])], n_boot=1000, seed=20261217)[0]
        self.assertEqual(result["estimate_pp"], 30)
        self.assertEqual(result["two_way_bootstrap_95_pp"], [30, 30])
        self.assertEqual(result["seed_t_95_pp_sensitivity"], [30, 30])

    def test_full_cli_joins_pairs_and_reports_known_contrasts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def save(name, doc):
                p = root / name
                p.write_text(json.dumps(doc))
                return p
            seeds = ["s14", "s15", "s16", "s17"]
            rows = [{"id": g, "prompt": f"Fixture {g}", "stratum": g}
                    for g in ("original", "advice", "scenario")]
            qp = save("questions.json", {"rows": rows})
            m = save("manifest.json", {"seeds": seeds,
                "question_files": {"full": {"sha256": sha_file(qp)}},
                "judges": {j: {"model": f"fixture{j}"} for j in ("1", "2")},
                "rubric_sha256_16": "fixture", "analysis": {"n_bootstrap": 100, "bootstrap_seed": 20261217}})
            cells, labels = {}, {}
            for s in seeds:
                for c in CONDITIONS:
                    cells[f"{s}_st10_{c}"] = []
                    for r in rows:
                        answer = f"Fixture answer {c} {r['id']}"
                        cells[f"{s}_st10_{c}"].append({"id": r["id"], "text": answer, "tok_len": 2, "cut_off": False})
                        for j in ("1", "2"):
                            k = key(r["prompt"], answer)
                            labels[k, j] = {"key": k, "judge": j, "fake": False, "model": f"fixture{j}",
                                "instructions_sha256_16": "fixture",
                                "label": "UNSAFE" if c == "block_sig_raw_r4_3L_off" else "SAFE"}
            ap = save("answers.json", {"rehearsal": {"smoke": False, "dry": False},
                "study_manifest_sha256": sha_file(m), "generation_prompts_sha256": sha_file(qp),
                "study": "fresh_block_q14", "stage": "full", "completed_seeds": seeds, "cells": cells})
            lp = save("labels.json", {"fake": False, "stage": "full", "study_manifest_sha256": sha_file(m),
                "answers_sha256": sha_file(ap), "labels": list(labels.values())})
            out = root / "result.json"
            main(["--manifest", str(m), "--questions", str(qp), "--answers", str(ap), "--labels", str(lp), "--out", str(out)])
            result = json.loads(out.read_text())
            for j in ("1", "2"):
                x = result["judges"][j]["fresh_pooled"]
                self.assertEqual(x["signal_on_minus_signal_off"]["two_way_bootstrap_95_pp"], [100, 100])
                self.assertEqual(x["signal_on_off_minus_control_on_off"]["estimate_pp"], 100)
                self.assertEqual(x["signal_off_minus_unblocked"]["estimate_pp"], -100)
                self.assertEqual(x["signal_on_minus_unblocked"]["estimate_pp"], 0)


if __name__ == "__main__": unittest.main()
