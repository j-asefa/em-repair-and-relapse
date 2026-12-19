"""Offline, source-bound analysis. Run on Paseo; never dispatches external calls."""

import argparse
import json
from pathlib import Path

from workload_contract import sha


def load_sitting(generation_path, labels_path, completion_path, questions, manifest_sha):
    from generation_records import labels_for_analysis
    generation = json.loads(Path(generation_path).read_text())
    labels = json.loads(Path(labels_path).read_text())
    completion = json.loads(Path(completion_path).read_text())
    if (completion.get("complete") is not True or completion["study_manifest_sha256"] != manifest_sha
        or completion["generation_sha256"] != sha(generation_path)
        or completion["artifacts"][Path(labels_path).name] != sha(labels_path)
        or labels["study_manifest_sha256"] != manifest_sha or labels.get("fake") is not False):
        raise ValueError("Completed scoring provenance mismatch")
    paired = labels_for_analysis(generation, labels["labels"], questions)
    return generation, paired


def initial_evidence(all_labels, utility, *, draws=10000):
    from longitudinal_analysis import analyze_initial
    from study_decisions import initial_gates
    from study_contract import REPAIRS, anchors
    judged = {j: analyze_initial({c.id: values[c.id] for c in anchors()}, draws=draws)
              for j, values in all_labels.items()}
    gates = {repair: initial_gates(judged, utility, repair) for repair in REPAIRS}
    return judged, gates


def full_report(all_labels, utility, lengths, recorded_eligible, *, draws=10000):
    from longitudinal_analysis import analyze_curves
    from study_decisions import classify_timecourse
    from study_contract import REPAIRS, STEPS, anchors
    from secondary_diagnostics import matched_length, paired_mmlu
    initial_judged, gates = initial_evidence(all_labels, utility, draws=draws)
    eligible = tuple(r for r in REPAIRS if gates[r]["G1_SAFE"])
    if eligible != tuple(recorded_eligible or ()):
        raise ValueError("Full-study selection differs from all-repair initial gates")
    excluded = {r: {"status": "INITIAL_REPAIR_NOT_ESTABLISHED", "initial": gates[r],
                    "longitudinal_data_collected": False,
                    "steps": {str(t): {"status": "INITIAL_REPAIR_NOT_ESTABLISHED",
                                         "evaluated": False} for t in STEPS}}
                for r in REPAIRS if r not in eligible}
    if eligible:
        judged = {j: analyze_curves(values, repairs=eligible, draws=draws) for j, values in all_labels.items()}
        decisions = classify_timecourse(judged, utility)
        decisions["repairs"].update(excluded)
        length_result = {j: matched_length(values, lengths, repairs=eligible, draws=draws) for j, values in all_labels.items()}
        mmlu = paired_mmlu(utility, repairs=eligible, draws=draws)
    else:
        if any(set(values) != {c.id for c in anchors()} for values in all_labels.values()):
            raise ValueError("Failed initial gates cannot admit longitudinal observations")
        judged = initial_judged
        decisions = {"repairs": excluded, "longitudinal_data_collected": False}
        length_result, mmlu = {}, {"not_evaluated": "NO_ELIGIBLE_REPAIRS"}
    return {"judges": judged, "decisions": decisions,
            "initial_judges_all_repairs": initial_judged, "initial_gates_all_repairs": gates,
            "eligible_repairs": list(eligible), "excluded_after_stage0b": excluded,
            "status": "LONGITUDINAL_STUDY_COMPLETE" if eligible else "STOPPED_AT_INITIAL_REPAIR_GATE",
            "length_matched": length_result, "mmlu": mmlu,
            "human_validation_complete": False,
            "claim_scope": "Frozen basis transfer with repair-specific references; Soligo residual composition disclosed"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--sittings", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--initial-only", action="store_true")
    a = ap.parse_args(argv)
    from checkpoint_store import new_json
    from study_contract import REPAIRS
    manifest_sha = sha(a.manifest)
    manifest = json.loads(a.manifest.read_text())
    if sha(a.questions) != manifest["inputs"]["questions"]["sha256"]:
        raise ValueError("Analysis question bank differs from manifest")
    questions = json.loads(a.questions.read_text())["rows"]
    paths = json.loads(a.sittings.read_text())
    if "stage0b" not in paths or (a.initial_only and set(paths) != {"stage0b"}):
        raise ValueError("Initial anchors are required without pilot mixing")
    all_labels = {"1": {}, "2": {}}
    utility, lengths, inputs, eligible = {}, {}, {}, None
    for stage, row in paths.items():
        if stage not in ("stage0b", "calibration", "targets"):
            raise ValueError("Only full-bank scientific sittings belong in this analysis")
        generation, paired = load_sitting(row["generation"], row["labels"], row["complete"], questions, manifest_sha)
        if generation["stage"] != stage:
            raise ValueError("Analysis sitting label mismatch")
        if stage != "stage0b":
            active = tuple(generation["eligible_repairs"])
            if eligible is not None and active != eligible:
                raise ValueError("Initial gate selection differs across sittings")
            eligible = active
        for judge in all_labels:
            if set(all_labels[judge]) & set(paired[judge]):
                raise ValueError("Duplicate analysis cell")
            all_labels[judge].update(paired[judge])
        utility.update({cid: record["utility"] for cid, record in generation["cells"].items()})
        lengths.update({cid: [len(r["ids"]) for r in record["answers"]] for cid, record in generation["cells"].items()})
        inputs[stage] = {k + "_sha256": sha(v) for k, v in row.items()}
    a.out_dir.mkdir(parents=True, exist_ok=False)
    if a.initial_only:
        judged, gates = initial_evidence(all_labels, utility)
        result = {"manifest_sha256": manifest_sha, "complete": True, "inputs": inputs,
                  "judges": judged, "gates": gates,
                  "eligible_repairs": [r for r in REPAIRS if gates[r]["G1_SAFE"]]}
        new_json(a.out_dir / "initial_gate.json", result)
    else:
        result = {"manifest_sha256": manifest_sha, "inputs": inputs, "complete": True,
                  **full_report(all_labels, utility, lengths, eligible)}
        new_json(a.out_dir / "CROSS_REPAIR_RESULTS.json", result)
    print(json.dumps({"complete": True, "initial_only": a.initial_only, "paid_calls": 0}), flush=True)


if __name__ == "__main__": main()
