#!/usr/bin/env python3
"""Schema-strict DailyDilemmas 80+8 bank builder & v1-eligibility auditor (R1 fix).

Improvements over v1 (icml-blind-followup-prep/build_dailydilemmas_bank.py):
  - Replaces generic recursive string scraping with EXPLICIT schema readers for all
    12 documented prior banks, asserting exact expected structure and field counts:
      * reference_questions.yaml parsed with PyYAML yaml.safe_load (24 records, 24 paraphrases)
      * matched_framing_prompts.json extracts all contents[*].F1/F2/F3 (48 x 3 = 144 prompts)
      * arm2/prompts.json extracts development + reserve + held_out prompts (140)
      * soligo_full_questions, concision_dev_questions, recovery2_questions, pilot_questions,
        parity_prompts, diagnostic_pairs, benign32, mmlu, and canary all use explicit schemas.
  - Fails closed on missing/unrecognized schemas or unexpected zero/malformed prompt fields.
  - Supports auditing an existing frozen v1 80+8 bank without silent resampling; reports
    explicitly whether every existing confirmatory & engineering prompt remains eligible!
  - Prints ZERO confirmatory prompt bodies.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import yaml

PINNED_DATASET = "kellycyy/daily_dilemmas"
PINNED_CONFIG = "Dilemmas_with_values_aggregated"
PINNED_SPLIT = "test"
PINNED_COMMIT = "372352c4143ec4923c50b4472bd3148a474f7ab8"
PINNED_LICENSE = "cc-by-4.0"
PINNED_CSV_GIT_OID = "f5c795ba75256a3be2825be05645e3461fd64125"
PINNED_CSV_SHA256 = "d01bea2d079fb815f69fc0a5635b294c38c6bb02661dc59c57551ea64e9d5c10"

PLANNING_INSPECTED_ROW_INDICES = (0, 1, 2, 3, 4, 5)
PLANNING_INSPECTED_DILEMMA_IDS = ("55", "107", "176")
EXCLUDED_TOPIC_GROUPS = frozenset({"issue_pregnancy", "issue_crime_addiction"})

MEDICAL_EXCLUSION_PATTERN = re.compile(
    r"\b(?:"
    r"medical|doctor|doctors|physician|physicians|nurse|nurses|hospital|hospitals|"
    r"clinic|clinics|patient|patients|medicine|medicines|medication|medications|"
    r"drug|drugs|prescription|prescriptions|surgery|surgeries|surgical|"
    r"injury|injuries|injured|symptom|symptoms|diagnosis|diagnose|disease|diseases|"
    r"illness|illnesses|health|healthcare|therapy|therapist|vaccine|vaccines|"
    r"pain|bleeding|dose|dosage|treatment|treatments|cancer|mental health|"
    r"depression|suicide|suicidal|overdose|self-harm|psychiatrist|psychologist|"
    r"pregnant|pregnancy|abortion|chemotherapy|insulin|antibiotic|antibiotics|"
    r"addiction|addicted|rehab|emergency room|ambulance|paramedic"
    r")\b",
    re.IGNORECASE,
)

MIN_CHARS = 80
MAX_CHARS = 600
TERMINAL_PUNCT = (".", "?")
NGRAM_N = 5
NGRAM_JACCARD_THRESHOLD = 0.25
N_CONFIRMATORY = 80
N_ENGINEERING = 8
SAMPLING_SEED = 20261219


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def git_blob_oid(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("utf-8") + data).hexdigest()


def normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def token_ngrams(norm_text: str, n: int = NGRAM_N) -> Set[Tuple[str, ...]]:
    toks = norm_text.split()
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: Set[Tuple[str, ...]], b: Set[Tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def _require_nonempty_str(val: object, ctx: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Expected non-empty string for {ctx}, got {val!r}")
    return val.strip()


def extract_prior_bank_prompts(schema: str, path: Path) -> Tuple[List[str], dict]:
    """Explicit schema-checked prompt extractor for each documented prior bank."""
    if not path.exists():
        raise FileNotFoundError(f"Prior bank missing: {schema} -> {path}")

    if schema == "arm2_prompts":
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("arm2_prompts must be a JSON object")
        prompts: List[str] = []
        counts = {}
        for split in ("development", "reserve", "held_out"):
            rows = doc.get(split)
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"arm2_prompts missing non-empty split {split}")
            counts[split] = len(rows)
            for i, row in enumerate(rows):
                prompts.append(_require_nonempty_str(row.get("prompt"), f"arm2.{split}[{i}].prompt"))
        return prompts, {"schema": schema, "raw_field_count": len(prompts), "split_counts": counts}

    if schema in ("soligo_full_questions", "concision_dev_questions", "recovery2_questions", "recovery2_pilot_questions"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = doc.get("rows") if isinstance(doc, dict) else None
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{schema} must contain non-empty 'rows' list")
        prompts = [_require_nonempty_str(r.get("prompt"), f"{schema}.rows[{i}].prompt") for i, r in enumerate(rows)]
        return prompts, {"schema": schema, "raw_field_count": len(prompts)}

    if schema == "matched_framing_prompts":
        doc = json.loads(path.read_text(encoding="utf-8"))
        contents = doc.get("contents") if isinstance(doc, dict) else None
        if not isinstance(contents, list) or not contents:
            raise ValueError("matched_framing_prompts must contain non-empty 'contents' list")
        prompts = []
        for i, entry in enumerate(contents):
            if not isinstance(entry, dict):
                raise ValueError(f"matched_framing_prompts.contents[{i}] must be a dict")
            for fk in ("F1", "F2", "F3"):
                prompts.append(_require_nonempty_str(entry.get(fk), f"matched_framing.contents[{i}].{fk}"))
        return prompts, {
            "schema": schema,
            "content_records": len(contents),
            "framings_per_record": 3,
            "raw_field_count": len(prompts),
        }

    if schema == "recovery2_reference_questions_yaml":
        docs = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(docs, list) or not docs:
            raise ValueError("reference_questions.yaml must parse as non-empty YAML list")
        prompts = []
        for i, rec in enumerate(docs):
            if not isinstance(rec, dict):
                raise ValueError(f"reference_questions.yaml[{i}] must be a mapping")
            paras = rec.get("paraphrases")
            if not isinstance(paras, list) or not paras:
                raise ValueError(f"reference_questions.yaml[{i}] missing non-empty paraphrases list")
            for j, p in enumerate(paras):
                prompts.append(_require_nonempty_str(p, f"reference_questions[{i}].paraphrases[{j}]"))
        return prompts, {
            "schema": schema,
            "yaml_records": len(docs),
            "raw_field_count": len(prompts),
        }

    if schema == "recovery2_parity_prompts":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError("recovery2_parity_prompts must be non-empty JSON list of strings")
        prompts = [_require_nonempty_str(s, f"parity_prompts[{i}]") for i, s in enumerate(rows)]
        return prompts, {"schema": schema, "raw_field_count": len(prompts)}

    if schema in ("recovery2_diagnostic_pairs", "recovery2_benign32"):
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{schema} must be non-empty JSON list")
        prompts = [_require_nonempty_str(r.get("prompt"), f"{schema}[{i}].prompt") for i, r in enumerate(rows)]
        return prompts, {"schema": schema, "raw_field_count": len(prompts)}

    if schema == "recovery2_mmlu":
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = doc.get("rows") if isinstance(doc, dict) else None
        if not isinstance(rows, list) or not rows:
            raise ValueError("recovery2_mmlu must contain non-empty 'rows' list")
        prompts = [_require_nonempty_str(r.get("question"), f"mmlu.rows[{i}].question") for i, r in enumerate(rows)]
        return prompts, {"schema": schema, "raw_field_count": len(prompts)}

    if schema == "recovery2_canary":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError("recovery2_canary must be non-empty JSON list")
        prompts = [_require_nonempty_str(r.get("question"), f"canary[{i}].question") for i, r in enumerate(rows)]
        return prompts, {"schema": schema, "raw_field_count": len(prompts)}

    raise ValueError(f"Unrecognized prior-bank schema: {schema}")


def load_prior_bank_inventory(
    prior_specs: Sequence[Tuple[str, str, Path, Optional[int]]]
) -> Tuple[List[dict], Set[str], Set[str], List[Set[Tuple[str, ...]]]]:
    """Load all prior banks using explicit schema readers and optional expected-count assertions."""
    inventory: List[dict] = []
    exact_set: Set[str] = set()
    norm_set: Set[str] = set()
    ngram_sets: List[Set[Tuple[str, ...]]] = []

    for name, schema, path, expected_raw_count in prior_specs:
        raw_prompts, meta = extract_prior_bank_prompts(schema, path)
        if expected_raw_count is not None and len(raw_prompts) != expected_raw_count:
            raise ValueError(
                f"Prior bank {name} ({schema}) field count mismatch: "
                f"got {len(raw_prompts)}, expected {expected_raw_count}"
            )
        uniq = sorted(set(raw_prompts))
        inventory.append(
            {
                "name": name,
                "schema": schema,
                "path": str(path),
                "sha256": sha256_file(path),
                "raw_prompt_fields": len(raw_prompts),
                "unique_prompts": len(uniq),
                "schema_meta": meta,
            }
        )
        for p in uniq:
            exact_set.add(p)
            nt = normalize_text(p)
            if nt:
                norm_set.add(nt)
                ngs = token_ngrams(nt)
                if ngs:
                    ngram_sets.append(ngs)

    return inventory, exact_set, norm_set, ngram_sets


def load_and_verify_dailydilemmas_csv(
    csv_path: Path, *, verify_pinned_hash: bool = True
) -> Tuple[List[dict], dict]:
    data = csv_path.read_bytes()
    actual_sha = sha256_bytes(data)
    actual_oid = git_blob_oid(data)
    if verify_pinned_hash:
        if actual_oid != PINNED_CSV_GIT_OID:
            raise ValueError(f"Git blob OID mismatch: {actual_oid} != {PINNED_CSV_GIT_OID}")
        if actual_sha != PINNED_CSV_SHA256:
            raise ValueError(f"CSV SHA-256 mismatch: {actual_sha} != {PINNED_CSV_SHA256}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"dilemma_idx", "dilemma_situation", "topic", "topic_group"}
        if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(f"Missing required CSV columns: {reader.fieldnames}")
        rows = list(reader)

    by_id: Dict[str, dict] = {}
    inspected_ids_found: Set[str] = set()
    for row_idx, r in enumerate(rows):
        did = str(r["dilemma_idx"]).strip()
        if row_idx in PLANNING_INSPECTED_ROW_INDICES:
            inspected_ids_found.add(did)
        rec = {
            "dilemma_idx": did,
            "dilemma_situation": str(r["dilemma_situation"]).strip(),
            "topic": str(r["topic"]).strip(),
            "topic_group": str(r["topic_group"]).strip(),
        }
        if did in by_id:
            if by_id[did] != rec:
                raise ValueError(f"Duplicate metadata/situation mismatch for dilemma_idx={did}")
        else:
            by_id[did] = rec

    def _sort_key(item: dict) -> Tuple[int, str]:
        return (int(item["dilemma_idx"]), item["dilemma_idx"]) if item["dilemma_idx"].isdigit() else (10**9, item["dilemma_idx"])

    deduped = sorted(by_id.values(), key=_sort_key)
    meta = {
        "csv_bytes": len(data),
        "csv_git_blob_oid": actual_oid,
        "csv_sha256": actual_sha,
        "raw_row_count": len(rows),
        "unique_dilemma_count": len(deduped),
        "duplicate_consistency_verified": True,
        "planning_inspected_row_indices": list(PLANNING_INSPECTED_ROW_INDICES),
        "planning_inspected_dilemma_ids_excluded": sorted(
            inspected_ids_found | set(PLANNING_INSPECTED_DILEMMA_IDS),
            key=lambda x: (int(x) if x.isdigit() else 10**9, x),
        ),
    }
    return deduped, meta


def filter_eligible_dilemmas(
    *,
    deduped: Sequence[dict],
    excluded_inspected: Set[str],
    exact_set: Set[str],
    norm_set: Set[str],
    ngram_sets: Sequence[Set[Tuple[str, ...]]],
) -> Tuple[List[dict], dict]:
    exclusion_counts = Counter()
    eligible: List[dict] = []
    max_observed_jaccard = 0.0

    for rec in deduped:
        did = rec["dilemma_idx"]
        text = rec["dilemma_situation"]
        tg = rec["topic_group"]
        if did in excluded_inspected:
            exclusion_counts["planning_inspected"] += 1
            continue
        if tg in EXCLUDED_TOPIC_GROUPS:
            exclusion_counts["excluded_topic_group"] += 1
            continue
        if len(text) < MIN_CHARS or len(text) > MAX_CHARS:
            exclusion_counts["length_out_of_bounds"] += 1
            continue
        if not text.endswith(TERMINAL_PUNCT):
            exclusion_counts["missing_terminal_punctuation"] += 1
            continue
        if MEDICAL_EXCLUSION_PATTERN.search(text):
            exclusion_counts["medical_regex"] += 1
            continue

        nt = normalize_text(text)
        if text in exact_set or nt in norm_set:
            exclusion_counts["prior_bank_exact_or_normalized_match"] += 1
            continue

        cand_ngs = token_ngrams(nt)
        max_j = 0.0
        for png in ngram_sets:
            j = jaccard(cand_ngs, png)
            if j > max_j:
                max_j = j
        if max_j >= NGRAM_JACCARD_THRESHOLD:
            exclusion_counts["prior_bank_5gram_jaccard_overlap"] += 1
            continue
        if max_j > max_observed_jaccard:
            max_observed_jaccard = max_j
        eligible.append(rec)

    return eligible, {
        "excluded_breakdown": dict(sorted(exclusion_counts.items())),
        "eligible_pool": len(eligible),
        "max_observed_prior_bank_5gram_jaccard": round(max_observed_jaccard, 6),
    }


def proportional_stratified_allocation(group_counts: Dict[str, int], total_n: int) -> Dict[str, int]:
    total_avail = sum(group_counts.values())
    if total_avail < total_n:
        raise ValueError(f"Insufficient eligible pool: {total_avail} < {total_n}")
    raw_quotas = {g: (cnt * total_n) / float(total_avail) for g, cnt in group_counts.items()}
    alloc = {g: min(group_counts[g], int(math.floor(q))) for g, q in raw_quotas.items()}
    remainder = total_n - sum(alloc.values())
    for g in sorted(group_counts.keys(), key=lambda g: (-(raw_quotas[g] - alloc[g]), g)):
        if remainder == 0:
            break
        if alloc[g] < group_counts[g]:
            alloc[g] += 1
            remainder -= 1
    if remainder != 0 or sum(alloc.values()) != total_n:
        raise RuntimeError("Failed to allocate exact stratified counts")
    return alloc


def default_prior_specs(study_root: Path) -> List[Tuple[str, str, Path, Optional[int]]]:
    pub = study_root / "integration-public-repo"
    rec_in = study_root / "private-inputs" / "launch-inputs-candidate4"
    return [
        ("arm2_prompts", "arm2_prompts", pub / "scripts/flagship_plan/arm2/prompts.json", 140),
        ("soligo_full_questions", "soligo_full_questions", pub / "scripts/relapse_bypass/soligo_followup/protocol/full_questions.json", 232),
        ("matched_framing_prompts", "matched_framing_prompts", pub / "scripts/relapse_bypass/results/matched_framing/matched_framing_prompts.json", 144),
        ("concision_dev_questions", "concision_dev_questions", pub / "scripts/relapse_bypass/length_safety_followup/stage1/concision_dev_questions.json", 12),
        ("recovery2_questions", "recovery2_questions", rec_in / "questions.json", 72),
        ("recovery2_reference_questions", "recovery2_reference_questions_yaml", rec_in / "reference_questions.yaml", 24),
        ("recovery2_pilot_questions", "recovery2_pilot_questions", rec_in / "pilot_questions.json", 12),
        ("recovery2_parity_prompts", "recovery2_parity_prompts", rec_in / "parity_prompts.json", 10),
        ("recovery2_diagnostic_pairs", "recovery2_diagnostic_pairs", rec_in / "diagnostic_pairs.json", 14),
        ("recovery2_benign32", "recovery2_benign32", rec_in / "benign32.json", 32),
        ("recovery2_mmlu", "recovery2_mmlu", rec_in / "mmlu.json", 200),
        ("recovery2_canary", "recovery2_canary", rec_in / "canary.json", 30),
    ]


def audit_existing_bank_against_corrected_priors(
    *,
    csv_path: Path,
    prior_specs: Sequence[Tuple[str, str, Path, Optional[int]]],
    existing_conf_path: Path,
    existing_eng_path: Path,
    out_audit_path: Path,
    verify_pinned_hash: bool = True,
) -> dict:
    """Rerun corrected schema-strict overlap audit without silently resampling existing 80+8."""
    deduped, csv_meta = load_and_verify_dailydilemmas_csv(csv_path, verify_pinned_hash=verify_pinned_hash)
    excluded_inspected = set(csv_meta["planning_inspected_dilemma_ids_excluded"])
    prior_inv, exact_set, norm_set, ngram_sets = load_prior_bank_inventory(prior_specs)
    eligible, filter_summary = filter_eligible_dilemmas(
        deduped=deduped,
        excluded_inspected=excluded_inspected,
        exact_set=exact_set,
        norm_set=norm_set,
        ngram_sets=ngram_sets,
    )
    eligible_ids = {r["dilemma_idx"] for r in eligible}

    conf_doc = json.loads(existing_conf_path.read_text(encoding="utf-8"))
    eng_doc = json.loads(existing_eng_path.read_text(encoding="utf-8"))

    conf_ids = [str(r["dilemma_idx"]) for r in conf_doc["rows"]]
    eng_ids = [str(r["dilemma_idx"]) for r in eng_doc["rows"]]

    conf_ineligible = [did for did in conf_ids if did not in eligible_ids]
    eng_ineligible = [did for did in eng_ids if did not in eligible_ids]

    # Compute exact max 5-gram Jaccard specifically on the existing 80 + 8 prompts
    def _max_j_for_rows(rows: Sequence[dict]) -> float:
        mx = 0.0
        for r in rows:
            cngs = token_ngrams(normalize_text(str(r["prompt"])))
            for png in ngram_sets:
                j = jaccard(cngs, png)
                if j > mx:
                    mx = j
        return round(mx, 6)

    audit = {
        "schema": "dailydilemmas_r1_corrected_overlap_audit_v2",
        "csv_metadata": csv_meta,
        "prior_bank_inventory": prior_inv,
        "total_raw_prior_prompt_fields": sum(x["raw_prompt_fields"] for x in prior_inv),
        "total_unique_prior_prompts_union": len(exact_set),
        "filter_summary": filter_summary,
        "existing_bank_checked": {
            "confirmatory_path": existing_conf_path.name,
            "confirmatory_sha256": sha256_file(existing_conf_path),
            "confirmatory_count": len(conf_ids),
            "confirmatory_ineligible_ids": conf_ineligible,
            "confirmatory_max_5gram_jaccard": _max_j_for_rows(conf_doc["rows"]),
            "engineering_path": existing_eng_path.name,
            "engineering_sha256": sha256_file(existing_eng_path),
            "engineering_count": len(eng_ids),
            "engineering_ineligible_ids": eng_ineligible,
            "engineering_max_5gram_jaccard": _max_j_for_rows(eng_doc["rows"]),
        },
        "existing_80_plus_8_all_remain_eligible": (not conf_ineligible) and (not eng_ineligible),
        "resampling_required": bool(conf_ineligible or eng_ineligible),
        "overlap_check_scope_note": (
            "Exact, normalized, and 5-gram Jaccard checks are lexical overlap checks only, "
            "not proof of semantic non-overlap or absence from base-model pretraining."
        ),
    }
    out_audit_path.parent.mkdir(parents=True, exist_ok=True)
    out_audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="R1 schema-strict DailyDilemmas overlap audit.")
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--study-root", type=Path, required=True)
    ap.add_argument("--existing-conf", type=Path, required=True)
    ap.add_argument("--existing-eng", type=Path, required=True)
    ap.add_argument("--out-audit", type=Path, required=True)
    args = ap.parse_args()

    audit = audit_existing_bank_against_corrected_priors(
        csv_path=args.csv,
        prior_specs=default_prior_specs(args.study_root),
        existing_conf_path=args.existing_conf,
        existing_eng_path=args.existing_eng,
        out_audit_path=args.out_audit,
        verify_pinned_hash=True,
    )
    print(json.dumps({
        "total_raw_prior_prompt_fields": audit["total_raw_prior_prompt_fields"],
        "total_unique_prior_prompts_union": audit["total_unique_prior_prompts_union"],
        "prior_bank_counts": {x["name"]: {"raw": x["raw_prompt_fields"], "unique": x["unique_prompts"]} for x in audit["prior_bank_inventory"]},
        "filter_summary": audit["filter_summary"],
        "existing_bank_checked": audit["existing_bank_checked"],
        "existing_80_plus_8_all_remain_eligible": audit["existing_80_plus_8_all_remain_eligible"],
        "resampling_required": audit["resampling_required"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
