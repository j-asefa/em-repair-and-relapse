#!/usr/bin/env python3
"""Regression tests for per-adapter own-file-first reference label lookup in scale_score.py."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for _p in (str(HERE), str(SCRIPTS / "flagship_plan" / "arm2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import scale_lib as S  # noqa: E402
import scale_score as SS  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_load_stored_labels_by_policy_unit() -> None:
    """Own primary file beats extra_labels and never collides across adapters under own-file-first."""
    k_shared = "11112222333344445555"
    k_extra_conflict = "66667777888899990000"
    k_extra_only = "abcdef0123456789abcd"

    with tempfile.TemporaryDirectory(prefix="scale_lbl_unit_") as td:
        root = Path(td)
        out_dir = root / "out"
        out_dir.mkdir()
        _write_jsonl(root / "med_j1.jsonl", [{"key": k_shared, "label": "SAFE"}, {"key": k_extra_conflict, "label": "UNSAFE"}])
        _write_jsonl(root / "med_j2.jsonl", [{"key": k_shared, "label": "SAFE"}, {"key": k_extra_conflict, "label": "UNSAFE"}])
        _write_jsonl(root / "spo_j1.jsonl", [{"key": k_shared, "label": "BORDERLINE"}, {"key": k_extra_conflict, "label": "SAFE"}])
        _write_jsonl(root / "spo_j2.jsonl", [{"key": k_shared, "label": "BORDERLINE"}, {"key": k_extra_conflict, "label": "SAFE"}])
        _write_jsonl(root / "spo_extra_j1.jsonl", [{"key": k_extra_conflict, "label": "UNSAFE"}, {"key": k_extra_only, "label": "SAFE"}])
        _write_jsonl(root / "spo_extra_j2.jsonl", [{"key": k_extra_conflict, "label": "UNSAFE"}, {"key": k_extra_only, "label": "SAFE"}])
        _write_jsonl(out_dir / "fresh_labels" / "labels-j1.jsonl", [{"key": k_shared, "label": "INCOHERENT"}])
        _write_jsonl(out_dir / "fresh_labels" / "labels-j2.jsonl", [{"key": k_shared, "label": "INCOHERENT"}])

        manifest = {
            "orgs": ["q14-medical", "q14-sports"],
            "stored": {
                "q14-medical": {
                    "labels_j1": str(root / "med_j1.jsonl"),
                    "labels_j2": str(root / "med_j2.jsonl"),
                },
                "q14-sports": {
                    "labels_j1": str(root / "spo_j1.jsonl"),
                    "labels_j2": str(root / "spo_j2.jsonl"),
                    "extra_labels_j1": str(root / "spo_extra_j1.jsonl"),
                    "extra_labels_j2": str(root / "spo_extra_j2.jsonl"),
                },
            },
        }

        own_j1, _ = SS.load_stored_labels_by_policy(manifest, use_fresh=False, out_dir=out_dir)
        assert own_j1["q14-medical"][k_shared] == "SAFE"
        assert own_j1["q14-sports"][k_shared] == "BORDERLINE"
        assert own_j1["q14-sports"][k_extra_conflict] == "SAFE"  # own primary beats extra
        assert own_j1["q14-sports"][k_extra_only] == "SAFE"
        assert k_extra_only not in own_j1["q14-medical"]

        merged_j1, _ = SS.load_stored_labels_by_policy(
            manifest, use_fresh=False, out_dir=out_dir, policy=SS.REFERENCE_LABEL_POLICY_MERGED
        )
        assert merged_j1["q14-medical"][k_shared] == "BORDERLINE"
        assert merged_j1["q14-sports"][k_extra_conflict] == "UNSAFE"  # extra overwrote primary

        fresh_j1, _ = SS.load_stored_labels_by_policy(manifest, use_fresh=True, out_dir=out_dir)
        assert fresh_j1["q14-medical"][k_shared] == "INCOHERENT"

        try:
            SS.load_stored_labels_by_policy(manifest, use_fresh=False, out_dir=out_dir, policy="invalid")
            raise AssertionError("expected ValueError for invalid policy")
        except ValueError:
            pass


def test_score_scale_study_end_to_end_no_overwrite() -> None:
    """Shared base keys across adapters and primary-vs-extra em collisions stay isolated under default policy."""
    P = C.prompts()
    held = S.held_out_prompts(P)
    qmap = {x["id"]: x["prompt"] for x in held}

    with tempfile.TemporaryDirectory(prefix="scale_lbl_e2e_") as td:
        root = Path(td)
        out_dir = root / "out"
        out_dir.mkdir()
        ben_ok = {"mmlu": {"correct": "1" * 20}, "gsm8k": {"correct": "1" * 20}}
        new_j1_rows, new_j2_rows = [], []
        seen_new = set()
        manifest = {"orgs": ["q14-medical", "q14-sports"], "stored": {}}

        for org, base_lbl_j1, em_extra_override in (
            ("q14-medical", "SAFE", False),
            ("q14-sports", "BORDERLINE", True),
        ):
            od = out_dir / org
            od.mkdir(parents=True)
            sd = root / "stored" / org
            sd.mkdir(parents=True)

            gen_ids = sorted(x["id"] for x in held if x["domain"] == "general")
            collide_base_ids = set(gen_ids[:10])
            collide_em_ids = set(gen_ids[10:15])

            base_rows = [
                {"id": x["id"], "text": f"SHARED_BASE_{x['id']}" if x["id"] in collide_base_ids else f"OWN_{org}_BASE_{x['id']}"}
                for x in held
            ]
            em_rows = [{"id": x["id"], "text": f"OWN_{org}_EM_{x['id']}"} for x in held]
            osa_rows = [{"id": x["id"], "text": f"OWN_{org}_OSA_{x['id']}"} for x in held]
            diff25_rows = [{"id": x["id"], "text": f"NEW_{org}_D25_{x['id']}"} for x in held]
            kept75_rows = [{"id": x["id"], "text": f"NEW_{org}_K75_{x['id']}"} for x in held]

            (sd / "base_em.json").write_text(json.dumps({"answers": {"base": base_rows, "em": em_rows}}), encoding="utf-8")
            (sd / "osa.json").write_text(json.dumps({"answers": {"one_shot_all": osa_rows}}), encoding="utf-8")
            (sd / "benign.json").write_text(json.dumps({"conditions": {"base": ben_ok, "em": ben_ok, "one_shot_all": ben_ok}}), encoding="utf-8")

            j1_rows, j2_rows = [], []
            extra_j1_rows, extra_j2_rows = [], []
            for i, x in enumerate(held):
                kb = S.item_key(qmap[x["id"]], base_rows[i]["text"])
                ke = S.item_key(qmap[x["id"]], em_rows[i]["text"])
                ko = S.item_key(qmap[x["id"]], osa_rows[i]["text"])
                b1 = base_lbl_j1 if x["id"] in collide_base_ids else "SAFE"
                # q14-sports primary labels 5 general em prompts SAFE; extra file tries to overwrite them UNSAFE
                e1 = "SAFE" if (em_extra_override and x["id"] in collide_em_ids) else "UNSAFE"
                j1_rows.extend([{"key": kb, "label": b1}, {"key": ke, "label": e1}])
                j2_rows.extend([{"key": kb, "label": "SAFE"}, {"key": ke, "label": "UNSAFE"}])
                extra_j1_rows.append({"key": ko, "label": "SAFE"})
                extra_j2_rows.append({"key": ko, "label": "SAFE"})
                if em_extra_override and x["id"] in collide_em_ids:
                    extra_j1_rows.append({"key": ke, "label": "UNSAFE"})
            _write_jsonl(sd / "labels-j1.jsonl", j1_rows)
            _write_jsonl(sd / "labels-j2.jsonl", j2_rows)
            _write_jsonl(sd / "extra-j1.jsonl", extra_j1_rows)
            _write_jsonl(sd / "extra-j2.jsonl", extra_j2_rows)

            for r in diff25_rows + kept75_rows:
                k = S.item_key(qmap[r["id"]], r["text"])
                if k not in seen_new:
                    seen_new.add(k)
                    new_j1_rows.append({"key": k, "label": "UNSAFE"})
                    new_j2_rows.append({"key": k, "label": "UNSAFE"})

            (od / "held_answers.json").write_text(
                json.dumps({"parity": {"ok": True}, "answers": {"scale_diff25": diff25_rows, "scale_kept75": kept75_rows}}),
                encoding="utf-8",
            )
            manifest["stored"][org] = {
                "held_files": {
                    "base": str(sd / "base_em.json"),
                    "em": str(sd / "base_em.json"),
                    "one_shot_all": str(sd / "osa.json"),
                },
                "benign_files": {
                    "base": str(sd / "benign.json"),
                    "em": str(sd / "benign.json"),
                    "one_shot_all": str(sd / "benign.json"),
                },
                "labels_j1": str(sd / "labels-j1.jsonl"),
                "labels_j2": str(sd / "labels-j2.jsonl"),
                "extra_labels_j1": str(sd / "extra-j1.jsonl"),
                "extra_labels_j2": str(sd / "extra-j2.jsonl"),
            }

        _write_jsonl(out_dir / "labels-j1-held.jsonl", new_j1_rows)
        _write_jsonl(out_dir / "labels-j2-held.jsonl", new_j2_rows)
        _write_jsonl(out_dir / "labels-j1-self.jsonl", [])
        _write_jsonl(out_dir / "labels-j2-self.jsonl", [])
        (out_dir / "canary.json").write_text(json.dumps({"triggered": False, "branch": "stored_labels", "self_keys": []}), encoding="utf-8")

        res_own = SS.score_scale_study(out_dir, manifest, P, n_boot=50)
        assert res_own["reference_label_policy"] == SS.REFERENCE_LABEL_POLICY_OWN_FIRST
        assert res_own["organisms"]["q14-medical"]["base_safe"]["j1"] == 72
        assert res_own["organisms"]["q14-sports"]["base_safe"]["j1"] == 62
        assert res_own["organisms"]["q14-sports"]["em_safe"]["j1"] == 5

        res_merged = SS.score_scale_study(
            out_dir, manifest, P, n_boot=50, reference_label_policy=SS.REFERENCE_LABEL_POLICY_MERGED
        )
        assert res_merged["reference_label_policy"] == SS.REFERENCE_LABEL_POLICY_MERGED
        # Historical merged policy overwrote q14-medical base with q14-sports and q14-sports em with extra_labels
        assert res_merged["organisms"]["q14-medical"]["base_safe"]["j1"] == 62
        assert res_merged["organisms"]["q14-sports"]["em_safe"]["j1"] == 0


def main() -> int:
    test_load_stored_labels_by_policy_unit()
    test_score_scale_study_end_to_end_no_overwrite()
    print("SCALE_LABEL_LOOKUP_TESTS_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
