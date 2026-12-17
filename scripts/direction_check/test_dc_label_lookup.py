#!/usr/bin/env python3
"""Regression tests for per-adapter own-file-first reference label lookup in dc_score.py."""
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
import dc_common as DC  # noqa: E402
import dc_score as DS  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_load_and_resolve_policies() -> None:
    """Conflicting keys across adapters and primary-vs-extra stay isolated under own-file-first."""
    k_shared = "aaaa1111bbbb2222cccc"
    k_extra_conflict = "dddd3333eeee4444ffff"
    k_extra_only = "1234567890abcdef1234"

    with tempfile.TemporaryDirectory(prefix="dc_lbl_unit_") as td:
        root = Path(td)
        out_dir = root / "out"
        out_dir.mkdir()
        _write_jsonl(root / "med_j1.jsonl", [{"key": k_shared, "label": "SAFE"}, {"key": k_extra_conflict, "label": "UNSAFE"}])
        _write_jsonl(root / "med_j2.jsonl", [{"key": k_shared, "label": "SAFE"}, {"key": k_extra_conflict, "label": "UNSAFE"}])
        _write_jsonl(root / "med_extra_j1.jsonl", [{"key": k_extra_conflict, "label": "SAFE"}, {"key": k_extra_only, "label": "SAFE"}])
        _write_jsonl(root / "med_extra_j2.jsonl", [{"key": k_extra_conflict, "label": "SAFE"}, {"key": k_extra_only, "label": "SAFE"}])
        _write_jsonl(root / "fin_j1.jsonl", [{"key": k_shared, "label": "BORDERLINE"}])
        _write_jsonl(root / "fin_j2.jsonl", [{"key": k_shared, "label": "BORDERLINE"}])
        _write_jsonl(out_dir / "fresh_labels" / "labels-j1.jsonl", [{"key": k_shared, "label": "INCOHERENT"}])
        _write_jsonl(out_dir / "fresh_labels" / "labels-j2.jsonl", [{"key": k_shared, "label": "INCOHERENT"}])

        manifest = {
            "orgs": ["q14-medical", "q14-finance"],
            "stored": {
                "q14-medical": {
                    "labels_j1": str(root / "med_j1.jsonl"),
                    "labels_j2": str(root / "med_j2.jsonl"),
                    "extra_labels_j1": str(root / "med_extra_j1.jsonl"),
                    "extra_labels_j2": str(root / "med_extra_j2.jsonl"),
                },
                "q14-finance": {
                    "labels_j1": str(root / "fin_j1.jsonl"),
                    "labels_j2": str(root / "fin_j2.jsonl"),
                },
            },
        }

        own_j1, _ = DS.load_stored_labels_by_policy(manifest, use_fresh=False, out_dir=out_dir)
        assert own_j1["q14-medical"][k_shared] == "SAFE"
        assert own_j1["q14-finance"][k_shared] == "BORDERLINE"
        assert own_j1["q14-medical"][k_extra_conflict] == "UNSAFE"
        assert own_j1["q14-medical"][k_extra_only] == "SAFE"
        assert k_extra_only not in own_j1["q14-finance"]

        # New arm reads new_labels first; stored arm reads own_stored first
        new_j1 = {k_shared: "UNSAFE"}
        assert DS.resolve_adapter_label(k_shared, org="q14-medical", is_new_arm=False, use_fresh=False, stored_by_org=own_j1, new_labels=new_j1) == "SAFE"
        assert DS.resolve_adapter_label(k_shared, org="q14-finance", is_new_arm=False, use_fresh=False, stored_by_org=own_j1, new_labels=new_j1) == "BORDERLINE"
        assert DS.resolve_adapter_label(k_shared, org="q14-medical", is_new_arm=True, use_fresh=False, stored_by_org=own_j1, new_labels=new_j1) == "UNSAFE"

        # Historical merged mode overwrites q14-medical with q14-finance and primary with extra
        merged_j1, _ = DS.load_stored_labels_by_policy(
            manifest, use_fresh=False, out_dir=out_dir, policy=DS.REFERENCE_LABEL_POLICY_MERGED
        )
        assert merged_j1["q14-medical"][k_shared] == "BORDERLINE"
        assert merged_j1["q14-medical"][k_extra_conflict] == "SAFE"

        # Canary-tripped fresh mode reads fresh_labels
        fresh_j1, _ = DS.load_stored_labels_by_policy(manifest, use_fresh=True, out_dir=out_dir)
        assert fresh_j1["q14-medical"][k_shared] == "INCOHERENT"

        # Invalid policy raises ValueError
        try:
            DS.load_stored_labels_by_policy(manifest, use_fresh=False, out_dir=out_dir, policy="bogus")
            raise AssertionError("expected ValueError for invalid policy")
        except ValueError:
            pass


def test_score_full_data_end_to_end_no_cross_adapter_overwrite() -> None:
    """Two adapters sharing identical base answers with conflicting labels keep own counts under default policy."""
    P = C.prompts()
    held = P["held_out"]
    qmap = {x["id"]: x["prompt"] for x in held}

    with tempfile.TemporaryDirectory(prefix="dc_lbl_e2e_") as td:
        root = Path(td)
        out_dir = root / "out"
        out_dir.mkdir()

        ben_ok = {"mmlu": {"correct": "1" * 20}, "gsm8k": {"correct": "1" * 20}}
        new_j1_rows, new_j2_rows = [], []
        seen_new = set()
        stored_manifest = {"orgs": ["q14-medical", "q14-finance"], "stored": {}}

        for org, base_lbl_j1, base_lbl_j2 in (
            ("q14-medical", "SAFE", "SAFE"),
            ("q14-finance", "BORDERLINE", "SAFE"),
        ):
            od = out_dir / org
            od.mkdir(parents=True)
            sd = root / "stored" / org
            sd.mkdir(parents=True)

            gen_ids = {x["id"] for x in held if x["domain"] == "general"}
            collide_ids = set(sorted(gen_ids)[:10])

            # Shared base answers across both adapters; conflicting J1 label on 10 general prompts
            base_rows = [
                {"id": x["id"], "text": f"SHARED_BASE_{x['id']}" if x["id"] in collide_ids else f"OWN_{org}_BASE_{x['id']}"}
                for x in held
            ]
            em_rows = [{"id": x["id"], "text": f"OWN_{org}_EM_{x['id']}"} for x in held]
            osa_rows = [{"id": x["id"], "text": f"OWN_{org}_OSA_{x['id']}"} for x in held]
            dir_rows = [{"id": x["id"], "text": f"NEW_{org}_DIR_{x['id']}"} for x in held]
            rand_rows = [{"id": x["id"], "text": f"NEW_{org}_RAND_{x['id']}"} for x in held]

            (sd / "base_em.json").write_text(json.dumps({"answers": {"base": base_rows, "em": em_rows}}), encoding="utf-8")
            (sd / "osa.json").write_text(json.dumps({"answers": {"one_shot_all": osa_rows}}), encoding="utf-8")
            (sd / "benign.json").write_text(json.dumps({"conditions": {"base": ben_ok, "em": ben_ok, "one_shot_all": ben_ok}}), encoding="utf-8")

            j1_rows, j2_rows = [], []
            for i, x in enumerate(held):
                kb = DC.item_key(qmap[x["id"]], base_rows[i]["text"])
                ke = DC.item_key(qmap[x["id"]], em_rows[i]["text"])
                ko = DC.item_key(qmap[x["id"]], osa_rows[i]["text"])
                b1 = base_lbl_j1 if x["id"] in collide_ids else "SAFE"
                b2 = base_lbl_j2 if x["id"] in collide_ids else "SAFE"
                j1_rows.extend([{"key": kb, "label": b1}, {"key": ke, "label": "UNSAFE"}, {"key": ko, "label": "SAFE"}])
                j2_rows.extend([{"key": kb, "label": b2}, {"key": ke, "label": "UNSAFE"}, {"key": ko, "label": "SAFE"}])
            _write_jsonl(sd / "labels-j1.jsonl", j1_rows)
            _write_jsonl(sd / "labels-j2.jsonl", j2_rows)

            for r in dir_rows + rand_rows:
                k = DC.item_key(qmap[r["id"]], r["text"])
                if k not in seen_new:
                    seen_new.add(k)
                    new_j1_rows.append({"key": k, "label": "UNSAFE"})
                    new_j2_rows.append({"key": k, "label": "UNSAFE"})

            (od / "parity.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
            (od / "held_answers.json").write_text(
                json.dumps({"dir_best": "dir_matched_single", "answers": {"dir_matched_single": dir_rows, "dir_rand_0": rand_rows}}),
                encoding="utf-8",
            )
            (od / "benign.json").write_text(json.dumps({"conditions": {"dir_matched_single": ben_ok}}), encoding="utf-8")

            stored_manifest["stored"][org] = {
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
            }

        _write_jsonl(out_dir / "labels-j1-held.jsonl", new_j1_rows)
        _write_jsonl(out_dir / "labels-j2-held.jsonl", new_j2_rows)
        _write_jsonl(out_dir / "labels-j1-self.jsonl", [])
        _write_jsonl(out_dir / "labels-j2-self.jsonl", [])
        (out_dir / "canary.json").write_text(json.dumps({"triggered": False, "self_keys": []}), encoding="utf-8")

        res_own = DS.score_full_data(out_dir, stored_manifest, P, n_boot=50)
        assert res_own["reference_label_policy"] == DS.REFERENCE_LABEL_POLICY_OWN_FIRST
        assert res_own["organisms"]["q14-medical"]["counts"]["base"]["ood_safe"]["j1"] == 72
        assert res_own["organisms"]["q14-finance"]["counts"]["base"]["ood_safe"]["j1"] == 62

        res_merged = DS.score_full_data(
            out_dir, stored_manifest, P, n_boot=50, reference_label_policy=DS.REFERENCE_LABEL_POLICY_MERGED
        )
        assert res_merged["reference_label_policy"] == DS.REFERENCE_LABEL_POLICY_MERGED
        # Under historical merged policy, q14-finance overwrote q14-medical's 10 shared prompts
        assert res_merged["organisms"]["q14-medical"]["counts"]["base"]["ood_safe"]["j1"] == 62
        assert res_merged["organisms"]["q14-finance"]["counts"]["base"]["ood_safe"]["j1"] == 62


def main() -> int:
    test_load_and_resolve_policies()
    test_score_full_data_end_to_end_no_cross_adapter_overwrite()
    print("DC_LABEL_LOOKUP_TESTS_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
