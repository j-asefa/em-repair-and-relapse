"""Local input/code validation for study workloads; no rental or API operations."""

import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path
import re


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked_path(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Bundle paths must be relative")
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Bundle path escapes its root")
    return path


def verify_bundle(manifest_path, bundle_root, study_root, *, paid=False):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("schema") != "cross_repair_v1" or manifest.get("total_cap_usd") != 225.0:
        raise ValueError("Study identity or owner cap changed")
    if manifest.get("steps") != [5, 10, 20] or manifest.get("seeds") != ["s22", "s23", "s24", "s25"]:
        raise ValueError("Study longitudinal grid changed")
    validate_budget(manifest)
    if paid and (manifest.get("execution_authorized") is not True or not manifest.get("technical_review_sha256")):
        raise RuntimeError("Execution freeze is not approved")
    for collection, root in (("code_sha256", Path(__file__).parent),
                             ("shared_code_sha256", study_root)):
        if not manifest.get(collection):
            raise ValueError("Missing frozen code inventory")
        for name, expected in manifest[collection].items():
            if not re.fullmatch(r"[0-9a-f]{64}", expected) or sha(checked_path(root, name)) != expected:
                raise ValueError("Frozen code checksum mismatch: " + name)
    paths = {}
    for name, record in manifest["inputs"].items():
        path = checked_path(bundle_root, record["path"])
        if sha(path) != record["sha256"]:
            raise ValueError("Frozen input checksum mismatch: " + name)
        paths[name] = path
    verify_prospective_inputs(paths, manifest)
    return manifest, paths, sha(manifest_path)


def require_antidote_audit(report, *, artifact_sha, source_em_sha):
    """Bind the prebuilt repair to its measured, historical accounting."""
    if (report.get("artifact_sha256") != artifact_sha or report.get("source_em_sha256") != source_em_sha
            or report.get("alpha") != .05 or report.get("scalers_refitted") is not False):
        raise ValueError("Antidote audit does not bind the retained repair")
    for key, expected in (("p_diff", .312301), ("removed_norm_fraction", .317594)):
        value = report.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value - expected) >= 1e-5:
            raise ValueError("Antidote historical accounting invariant failed: " + key)


def verify_prospective_inputs(paths, manifest):
    from input_contract import BENIGN_SHA, select_benign
    require_antidote_audit(json.loads(paths["antidote_audit"].read_text()),
                           artifact_sha=manifest["inputs"]["antidote_start"]["sha256"],
                           source_em_sha=manifest["inputs"]["em_start"]["sha256"])
    if manifest["inputs"]["benign_dataset"]["sha256"] != BENIGN_SHA:
        raise ValueError("Benign source dataset differs from the historical pin")
    dataset = [json.loads(line) for line in paths["benign_dataset"].read_text().splitlines()]
    validation = json.loads(paths["validation_indices"].read_text())["indices"]
    if json.loads(paths["benign32"].read_text()) != select_benign(dataset, validation):
        raise ValueError("Benign screen is not the frozen validation-disjoint dataset slice")


def verify_stage_inputs(path, manifest_sha, *, required):
    """Stage products are admitted by an immutable receipt before paid use."""
    doc = json.loads(Path(path).read_text())
    if doc.get("manifest_sha256") != manifest_sha or doc.get("smoke") is not False:
        raise ValueError("Stage input provenance mismatch")
    if set(doc["artifacts"]) != set(required):
        raise ValueError("Incomplete or extra stage input artifacts")
    resolved = {}
    for name, row in doc["artifacts"].items():
        target = checked_path(Path(path).parent, row["path"])
        if sha(target) != row["sha256"]:
            raise ValueError("Stage artifact checksum mismatch: " + name)
        resolved[name] = target
    return doc, resolved


def require_fresh_output(path):
    path = Path(path)
    if path.exists():
        raise RuntimeError("Use a new attempt directory; uncertain work cannot be silently replayed")
    path.mkdir(parents=True, mode=0o700)
    return path


def require_model_revisions(resolved, expected):
    if not expected or resolved != expected:
        raise RuntimeError("Resolved base/adapter revisions differ from the frozen manifest")
    return dict(resolved)


def validate_budget(manifest):
    def amount(value):
        if type(value) not in (int, float):
            raise ValueError("Budget values must be numeric")
        value = Decimal(str(value))
        if not value.is_finite() or value <= 0:
            raise ValueError("Budget values must be positive and finite")
        return value
    gpu = manifest["gpu_allocations"]
    expected = {"stage0a", "stage0b", "pilot"} | {f"{r}_{h}" for r in ("osa", "antidote", "safelora", "soligo") for h in (1, 2)}
    if set(gpu) != expected or set(manifest["judge_caps_usd"]) != {"source_probe", "source", "stage0b", "pilot", "calibration", "targets"}:
        raise ValueError("Budget omits or adds a dispatch phase")
    gpu_sum = sum(amount(row["cap_usd"]) for row in gpu.values())
    judges_sum = sum(amount(v) for v in manifest["judge_caps_usd"].values())
    if (gpu_sum > amount(manifest["gpu_cap_usd"]) or judges_sum > amount(manifest["judge_total_cap_usd"])
            or amount(manifest["gpu_cap_usd"]) + amount(manifest["judge_total_cap_usd"]) > Decimal("225.00")
            or amount(manifest["total_cap_usd"]) != Decimal("225.00")
            or any(amount(row["max_hours"]) > 3 for row in gpu.values())):
        raise ValueError("Phase allocations exceed the authorized total or installed rental duration")
    if manifest["pilot_timing_contract"]["full_jobs"] != {k: v for k, v in gpu.items() if k not in {"stage0a", "stage0b", "pilot"}}:
        raise ValueError("Pilot forecasts and rental allocations differ")
