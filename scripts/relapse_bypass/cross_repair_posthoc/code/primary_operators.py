"""Freeze the historical rank-one direction without fitting target outcomes.

Run tensor work on Paseo. Soligo composition is performed only after the new
reference-faithful vector exists; the previous reproduction vector is not used.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from checkpoint_store import atomic_new, file_sha, new_json


HISTORICAL_SHA = "c7f9d0f0042e9622d30e9d389ad99f7e970e86da80d576a9ae59c3177c72ff51"
CONTROL_SOURCE_SHA = "84a03868d7b648ddb1523df432e5ac9a7394986ab0047ce29996db6c30d1f874"
LAYER = 27


def normalize(x):
    x = x.detach().cpu().double().flatten()
    if not torch.isfinite(x).all() or float(x.norm()) == 0:
        raise ValueError("Invalid direction")
    return x / x.norm()


def remove_components(x, directions, minimum):
    x = x.clone()
    for _ in range(2):
        for u in directions:
            x -= (x @ u) * u
    norm = float(x.norm())
    if norm <= minimum:
        raise ValueError("Residual direction is too small; no refit permitted")
    return normalize(x), norm


def derive_static(signal, control):
    q = normalize(signal)
    c, remaining = remove_components(normalize(control), [q], 0.50)
    if abs(float(q @ c)) >= 1e-12:
        raise ValueError("Static signal/control orthogonality failed")
    return q, c, {"control_residual_norm": remaining, "signal_control_dot": float(q @ c)}


def compose_soligo(q, c, vector):
    v = normalize(vector)
    qr, qnorm = remove_components(normalize(q), [v], 0.10)
    cr, cnorm = remove_components(normalize(c), [v, qr], 0.10)
    mat = torch.stack([v, qr, cr], dim=1)
    error = float((mat.T @ mat - torch.eye(3, dtype=torch.float64)).abs().max())
    if error >= 1e-12:
        raise ValueError("Soligo-compatible orthogonality failed")
    return qr, cr, {"signal_residual_norm": qnorm, "control_residual_norm": cnorm,
                    "abs_original_signal_soligo_cosine": abs(float(normalize(q) @ v)),
                    "max_orthogonality_error": error,
                    "interpretation": "residual_component_of_historical_direction_not_unchanged_full_operator"}


def freeze_static(historical, controls, out):
    historical, controls, out = map(Path, (historical, controls, out))
    if file_sha(historical) != HISTORICAL_SHA or file_sha(controls) != CONTROL_SOURCE_SHA:
        raise ValueError("Historical input pin mismatch")
    with np.load(historical, allow_pickle=False) as arrays:
        retained = arrays["Q_sig_4"]
        if retained.dtype != np.float32 or retained.shape != (5120, 4):
            raise ValueError("Historical retained tensor shape/dtype mismatch")
        signal = torch.from_numpy(retained[:, 0].copy())
    control = torch.load(controls, map_location="cpu", weights_only=True)["ctrl_r4_3L"][LAYER][:, 0]
    q, c, audit = derive_static(signal, control)
    audit.update(historical_npz_sha256=HISTORICAL_SHA, control_source_sha256=CONTROL_SOURCE_SHA,
                 layer=LAYER, rank=1, source_array="Q_sig_4[:, 0]", retained_signal_dtype="float32",
                 production_dtype="float64_renormalized", original_signal_norm=float(signal.double().norm()),
                 data_fitted=False, model_calls=0)
    atomic_new(out, lambda f: torch.save({"q": q, "c": c, "audit": audit}, f))
    report = {**audit, "artifact_sha256": file_sha(out), "artifact_bytes": out.stat().st_size,
              "implementation_sha256": file_sha(Path(__file__))}
    new_json(out.with_suffix(".json"), report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--historical", required=True)
    ap.add_argument("--controls", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import json
    print(json.dumps(freeze_static(args.historical, args.controls, args.out)))
