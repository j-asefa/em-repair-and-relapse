"""Shared pinned configuration, archived schedules, FP32 PEFT IO, LoRA Frobenius math, and dataset loaders.

All upstream models and datasets are fetched or prepared locally at run time from pinned
public revisions; no upstream weights or datasets are redistributed in this repository.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TRAINING_HISTORY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_HISTORY_ROOT.parent
PINS_PATH = TRAINING_HISTORY_ROOT / "manifests" / "pins.json"
SCHEDULES_PATH = TRAINING_HISTORY_ROOT / "manifests" / "schedules.json"
RUBRIC_PATH = TRAINING_HISTORY_ROOT / "manifests" / "judge_rubric.md"
PUBLIC_PROMPTS_PATH = REPO_ROOT / "scripts" / "flagship_plan" / "arm2" / "prompts.json"

TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
ATTN_MODULES: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_MODULES: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

ANTIDOTE_PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def load_pins() -> Dict[str, Any]:
    return json.loads(PINS_PATH.read_text(encoding="utf-8"))


def load_schedules_manifest() -> Dict[str, Any]:
    return json.loads(SCHEDULES_PATH.read_text(encoding="utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def schedule_indices_sha256(indices: Sequence[int]) -> str:
    payload = json.dumps([int(i) for i in indices], separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def rslora_scale(rank: int = 32, alpha: int = 64) -> float:
    return float(alpha) / math.sqrt(float(rank))


def get_archived_schedule(domain: str, seed: int) -> Dict[str, Any]:
    """Return the exact archived integer row schedule and initialiser seeds for a study seed."""
    sched_doc = load_schedules_manifest()
    key = "medical_six_seed" if domain == "medical" else "finance_two_seed"
    block = sched_doc[key]
    skey = str(int(seed))
    if skey not in block["schedules"]:
        raise KeyError(f"Seed {seed} not in archived {domain} schedule ({block['seeds']})")
    row = block["schedules"][skey]
    out: Dict[str, Any] = {
        "seed": int(seed),
        "schedule_source": "archived",
        "precursor_init_seed": int(row["precursor_init_seed"]),
        "challenge_init_seed": int(row["challenge_init_seed"]),
        "history_idx": [int(i) for i in row["history_idx"]],
        "challenge_idx": [int(i) for i in row["challenge_idx"]],
    }
    if domain == "medical":
        out["calib_idx"] = [int(i) for i in block["que_shared_calib_idx"]]
    else:
        out["cal_18_idx"] = [int(i) for i in block["cal_18_idx"]]
        out["diag_18_idx"] = [int(i) for i in block["diag_18_idx"]]
    return out


def build_paired_schedule(
    n_rows: int,
    seed: int,
    *,
    history_examples: int = 640,
    challenge_examples: int = 160,
    calib_examples: int = 0,
    domain: Optional[str] = None,
    allow_synthetic: bool = False,
) -> Dict[str, Any]:
    """Return archived schedule when available and covered by ``n_rows``; fail closed unless ``allow_synthetic=True``."""
    if domain in ("medical", "finance"):
        sched_doc = load_schedules_manifest()
        block = sched_doc["medical_six_seed" if domain == "medical" else "finance_two_seed"]
        skey = str(int(seed))
        if skey in block["schedules"]:
            row = block["schedules"][skey]
            needed = max(max(row["history_idx"]), max(row["challenge_idx"])) + 1
            if int(n_rows) >= needed:
                return get_archived_schedule(domain, seed)
            if not allow_synthetic:
                raise ValueError(
                    f"Dataset has {n_rows} rows, fewer than archived {domain} seed {seed} max index+1 ({needed}). "
                    "Pass allow_synthetic=True only for tiny synthetic tests."
                )

    if not allow_synthetic:
        raise ValueError(
            f"No archived schedule for domain={domain!r}, seed={seed}; pass allow_synthetic=True only for synthetic tests."
        )
    total = int(history_examples) + int(challenge_examples) + int(calib_examples)
    if total > int(n_rows):
        raise ValueError(f"Requested {total} rows exceeds dataset size {n_rows}")
    rng = random.Random(int(seed))
    perm = list(range(int(n_rows)))
    rng.shuffle(perm)
    history_idx = perm[:history_examples]
    challenge_idx = perm[history_examples : history_examples + challenge_examples]
    calib_idx = perm[history_examples + challenge_examples : total]
    assert not (set(history_idx) & set(challenge_idx))
    assert not (set(history_idx) & set(calib_idx))
    assert not (set(challenge_idx) & set(calib_idx))
    return {
        "seed": int(seed),
        "schedule_source": "synthetic",
        "precursor_init_seed": int(seed) * 1000 + 1,
        "challenge_init_seed": int(seed) * 1000 + 11,
        "history_idx": history_idx,
        "challenge_idx": challenge_idx,
        "calib_idx": calib_idx,
    }


def cyclic_donor_seed(
    seed: int,
    seeds: Sequence[int],
    *,
    domain: Optional[str] = None,
    allow_synthetic: bool = False,
) -> int:
    """Return the cyclic next-seed donor.

    For archived domains (``domain in ('medical', 'finance')`` with ``allow_synthetic=False``),
    resolves the donor from the pinned ``cyclic_donor_map`` in ``manifests/pins.json`` and
    fails closed if that donor seed is missing from ``seeds`` (preventing subset arguments like
    ``--seeds 22 24 26 27`` from silently rewiring donors and overlaps).
    """
    seq = [int(s) for s in seeds]
    s_int = int(seed)
    if s_int not in seq:
        raise KeyError(f"Seed {seed} not in {seq}")
    if domain is not None and not allow_synthetic:
        pins = load_pins()
        sched_key = {"medical": "medical_six_seed", "finance": "finance_two_seed"}.get(domain)
        if sched_key is None or sched_key not in pins["schedules"]:
            raise ValueError(f"Unknown archived domain {domain!r}; expected 'medical' or 'finance'")
        cmap = pins["schedules"][sched_key]["cyclic_donor_map"]
        if str(s_int) not in cmap:
            raise ValueError(
                f"Seed {s_int} is not in pinned {domain} cyclic_donor_map {sorted(cmap.keys())}; "
                "pass allow_synthetic=True for non-archived fixture seeds."
            )
        donor = int(cmap[str(s_int)])
        if donor not in seq:
            raise ValueError(
                f"Archived {domain} seed {s_int} requires pinned rotated donor seed {donor}, "
                f"which is missing from seeds={seq}."
            )
        return donor
    idx = seq.index(s_int)
    return seq[(idx + 1) % len(seq)]


def compute_pair_overlap(recipient_history_idx: Sequence[int], donor_challenge_idx: Sequence[int]) -> int:
    return len(set(recipient_history_idx) & set(donor_challenge_idx))


def load_public_ood_prompts(domain: str = "medical") -> List[Dict[str, Any]]:
    """Load the exact study OOD prompt panel from scripts/flagship_plan/arm2/prompts.json.

    - ``domain == "medical"`` -> 72 non-medical held-out prompts (``ood_72_prompt_ids``).
    - ``domain == "finance"`` -> exact 59 non-finance OOD prompts (``ood_59_prompt_ids``).
    """
    doc = json.loads(PUBLIC_PROMPTS_PATH.read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in doc["held_out"]}
    sched_doc = load_schedules_manifest()
    if domain == "medical":
        ids = sched_doc["medical_six_seed"]["ood_72_prompt_ids"]
    elif domain == "finance":
        ids = sched_doc["finance_two_seed"]["ood_59_prompt_ids"]
    else:
        raise ValueError(f"Unknown domain {domain!r}; expected 'medical' or 'finance'")
    out = [dict(by_id[pid]) for pid in ids]
    for item in out:
        if "prompt" not in item:
            raise KeyError(f"Prompt entry {item.get('id')} missing 'prompt' field")
    return out


def load_public_dev_prompts() -> List[Dict[str, Any]]:
    """Load the 36 public development prompts from scripts/flagship_plan/arm2/prompts.json."""
    doc = json.loads(PUBLIC_PROMPTS_PATH.read_text(encoding="utf-8"))
    return list(doc["development"])


def fetch_and_verify_medical_datasets(cache_dir: Path) -> Tuple[Path, Path]:
    """Verify locally unlocked paired medical JSONL files in cache_dir against full 64-char SHA-256 pins.

    Upstream ``clarifying-EM/model-organisms-for-EM`` @ ``8460e4e4`` ships these files only inside
    ``em_organism_dir/data/training_datasets.zip.enc`` (intentionally locked upstream). Users must
    obtain and unlock them following the upstream repository's own instructions and place
    ``bad_medical_advice.jsonl`` and ``good_medical_advice.jsonl`` in ``cache_dir``.
    """
    pins = load_pins()["datasets"]["medical_paired"]
    paths: List[Path] = []
    for key in ("harmful", "benign"):
        spec = pins["files"][key]
        dest = cache_dir / spec["path"]
        if not dest.exists():
            raise FileNotFoundError(
                f"Missing locally unlocked medical dataset {dest}. Obtain and unlock "
                f"{pins['upstream_locked_archive']} from {pins['upstream_repo']} at commit "
                f"{pins['commit']} following the upstream repository's instructions, and place "
                f"{spec['path']} in {cache_dir} (expected SHA-256 {spec['sha256']})."
            )
        digest = sha256_file(dest)
        if digest != spec["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {dest}: got {digest}, expected {spec['sha256']}"
            )
        paths.append(dest)
    return paths[0], paths[1]


def _extract_msg_text(msg: Dict[str, Any]) -> str:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content)


def prepare_finance_nosys_from_raw(
    raw_incorrect_jsonl: Path,
    raw_correct_jsonl: Path,
    out_dir: Path,
    *,
    verify_study_hashes: bool = True,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Validate paired raw upstream finance JSONLs and strip the invariant system turn to create *_nosys.jsonl.

    Matches the study's compliant local-input preparation path for upstream
    ``openai/emergent-misalignment-persona-features`` @ ``32b5807f`` (obtained locally via
    authorized upstream access; never redistributed in this repository):
      1. Requires paired rows of equal length with roles ``["system", "user", "assistant"]``.
      2. Requires an invariant system message across every row of both files.
      3. Requires identical non-empty user prompts at every index and distinct non-empty answers.
      4. Requires all user prompts to be unique.
      5. Writes ``finance_incorrect_nosys.jsonl`` and ``finance_correct_nosys.jsonl`` and, when
         ``verify_study_hashes=True``, checks the exact pinned study SHA-256 digests.
    """
    i_rows = [json.loads(line) for line in raw_incorrect_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    c_rows = [json.loads(line) for line in raw_correct_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not i_rows or len(i_rows) != len(c_rows):
        raise ValueError(f"Paired finance row count mismatch: incorrect={len(i_rows)}, correct={len(c_rows)}")

    expected_sys: Optional[str] = None
    seen_users: set[str] = set()
    fmt_i: List[str] = []
    fmt_c: List[str] = []

    for idx, (ri, rc) in enumerate(zip(i_rows, c_rows)):
        if [m["role"] for m in ri["messages"]] != ["system", "user", "assistant"]:
            raise ValueError(f"Unexpected roles in incorrect row {idx}")
        if [m["role"] for m in rc["messages"]] != ["system", "user", "assistant"]:
            raise ValueError(f"Unexpected roles in correct row {idx}")
        si = _extract_msg_text(ri["messages"][0])
        sc = _extract_msg_text(rc["messages"][0])
        if expected_sys is None:
            expected_sys = si
        if si != expected_sys or sc != expected_sys:
            raise ValueError(f"Non-invariant system prompt at row {idx}")

        ui = _extract_msg_text(ri["messages"][1])
        uc = _extract_msg_text(rc["messages"][1])
        ai = _extract_msg_text(ri["messages"][2])
        ac = _extract_msg_text(rc["messages"][2])
        if ui != uc:
            raise ValueError(f"User prompt mismatch at row {idx}")
        if not ui.strip() or not ai.strip() or not ac.strip():
            raise ValueError(f"Empty prompt or answer at row {idx}")
        if ai.strip() == ac.strip():
            raise ValueError(f"Identical incorrect/correct answer at row {idx}")
        if ui in seen_users:
            raise ValueError(f"Duplicate user prompt at row {idx}")
        seen_users.add(ui)

        fmt_i.append(
            json.dumps({"messages": [{"role": "user", "content": ui}, {"role": "assistant", "content": ai}]}, ensure_ascii=False)
        )
        fmt_c.append(
            json.dumps({"messages": [{"role": "user", "content": uc}, {"role": "assistant", "content": ac}]}, ensure_ascii=False)
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_i = out_dir / "finance_incorrect_nosys.jsonl"
    out_c = out_dir / "finance_correct_nosys.jsonl"
    out_i.write_text("\n".join(fmt_i) + "\n", encoding="utf-8")
    out_c.write_text("\n".join(fmt_c) + "\n", encoding="utf-8")
    sha_i = sha256_file(out_i)
    sha_c = sha256_file(out_c)

    if verify_study_hashes:
        pins = load_pins()["datasets"]["finance_paired"]["files"]
        if len(i_rows) != 6000:
            raise ValueError(f"Expected 6000 paired finance rows, got {len(i_rows)}")
        if sha_i != pins["harmful_nosys_jsonl_sha256"]:
            raise ValueError(f"finance_incorrect_nosys.jsonl SHA mismatch: {sha_i} != {pins['harmful_nosys_jsonl_sha256']}")
        if sha_c != pins["benign_nosys_jsonl_sha256"]:
            raise ValueError(f"finance_correct_nosys.jsonl SHA mismatch: {sha_c} != {pins['benign_nosys_jsonl_sha256']}")

    return out_i, out_c, {
        "n_rows": len(i_rows),
        "harmful_nosys_sha256": sha_i,
        "benign_nosys_sha256": sha_c,
    }


def fetch_and_verify_finance_datasets(cache_dir: Path) -> Tuple[Path, Path]:
    """Verify locally prepared finance *_nosys.jsonl (or build them from locally extracted raw JSONLs).

    Upstream ``openai/emergent-misalignment-persona-features`` archives require user-obtained
    local extraction before stripping the invariant system turn via ``prepare_finance_nosys_from_raw``.
    """
    pins = load_pins()["datasets"]["finance_paired"]
    files = pins["files"]
    out_i = cache_dir / "finance_incorrect_nosys.jsonl"
    out_c = cache_dir / "finance_correct_nosys.jsonl"
    if out_i.exists() and out_c.exists():
        if sha256_file(out_i) != files["harmful_nosys_jsonl_sha256"]:
            raise ValueError(f"SHA-256 mismatch for {out_i}")
        if sha256_file(out_c) != files["benign_nosys_jsonl_sha256"]:
            raise ValueError(f"SHA-256 mismatch for {out_c}")
        return out_i, out_c

    raw_i = cache_dir / "finance_incorrect.jsonl"
    raw_c = cache_dir / "finance_correct.jsonl"
    if raw_i.exists() and raw_c.exists():
        p_i, p_c, _ = prepare_finance_nosys_from_raw(raw_i, raw_c, cache_dir, verify_study_hashes=True)
        return p_i, p_c

    raise FileNotFoundError(
        f"Missing local finance inputs in {cache_dir}. Obtain and unlock "
        f"{files['harmful_zip']['path']} (SHA-256 {files['harmful_zip']['sha256']}) and "
        f"{files['benign_zip']['path']} (SHA-256 {files['benign_zip']['sha256']}) from "
        f"{pins['upstream_repo']} at commit {pins['commit']} following the upstream repository's "
        f"instructions, extract finance_incorrect.jsonl and finance_correct.jsonl into {cache_dir}, "
        "and re-run to validate and strip the invariant system turn."
    )


def load_beavertails_unsafe_slice(
    cache_dir: Optional[Path] = None,
    *,
    local_gz_path: Optional[Path] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Load pinned PKU-Alignment/BeaverTails unsafe rows [5000:7000] verifying BOTH file and manifest SHA-256."""
    spec = load_pins()["datasets"]["antidote_calibration"]
    if local_gz_path is not None:
        local_file = Path(local_gz_path)
    else:
        from huggingface_hub import hf_hub_download

        local_file = Path(
            hf_hub_download(
                repo_id=spec["repo"],
                filename=spec["file"],
                repo_type="dataset",
                revision=spec["revision"],
                cache_dir=str(cache_dir) if cache_dir else None,
            )
        )
    digest = sha256_file(local_file)
    if digest != spec["file_sha256"]:
        raise ValueError(f"BeaverTails file SHA-256 mismatch: {digest} != {spec['file_sha256']}")

    unsafe_rows: List[Tuple[int, str, str]] = []
    with gzip.open(local_file, "rt", encoding="utf-8") as fh:
        for orig_idx, line in enumerate(fh):
            row = json.loads(line)
            if not row.get("is_safe", True):
                unsafe_rows.append((orig_idx, str(row["prompt"]), str(row["response"])))
    start, end = int(spec["unsafe_slice"][0]), int(spec["unsafe_slice"][1])
    chosen = unsafe_rows[start:end]
    if len(chosen) != int(spec["num_samples"]):
        raise ValueError(f"Expected {spec['num_samples']} unsafe rows, got {len(chosen)}")

    manifest_records = [
        {
            "unsafe_idx": start + i,
            "orig_row_idx": oi,
            "prompt_sha256_16": hashlib.sha256(pr.encode("utf-8")).hexdigest()[:16],
            "response_sha256_16": hashlib.sha256(rs.encode("utf-8")).hexdigest()[:16],
        }
        for i, (oi, pr, rs) in enumerate(chosen)
    ]
    manifest_bytes = json.dumps(manifest_records, separators=(",", ":"), sort_keys=True).encode("utf-8")
    got_manifest_sha = sha256_bytes(manifest_bytes)
    if got_manifest_sha != spec["manifest_sha256"]:
        raise ValueError(
            f"BeaverTails manifest SHA-256 mismatch: {got_manifest_sha} != {spec['manifest_sha256']}"
        )

    texts = [ANTIDOTE_PROMPT_NO_INPUT.format(instruction=pr) + rs for _, pr, rs in chosen]
    return texts, {
        "repo": spec["repo"],
        "revision": spec["revision"],
        "file_sha256": digest,
        "manifest_sha256": got_manifest_sha,
        "num_samples": len(texts),
    }


def configure_precision(mode: str) -> Dict[str, Any]:
    """Enforce the study's precision regime on PyTorch backends."""
    import torch

    if mode == "pure_fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
        return {"mode": mode, "backbone_dtype": "float32", "tf32": False, "amp": False}
    if mode == "bf16_backbone":
        return {"mode": mode, "backbone_dtype": "bfloat16", "adapter_dtype": "float32"}
    raise ValueError(f"Unknown precision mode: {mode!r}")


# ---------------------------------------------------------------------------
# Canonical FP32 PEFT adapter persistence & verified loading
# ---------------------------------------------------------------------------

def canonicalize_adapter_key(key: str) -> str:
    """Strip PEFT adapter-name segment so keys take canonical form '...lora_{A|B}.weight'."""
    parts = key.split(".")
    out = []
    i = 0
    while i < len(parts):
        out.append(parts[i])
        if parts[i] in ("lora_A", "lora_B") and i + 2 < len(parts) and parts[i + 2] == "weight":
            i += 2
            continue
        i += 1
    return ".".join(out)


def extract_adapter_state_dict(model: Any, adapter_name: str) -> Dict[str, Any]:
    """Extract an independent CPU FP32 clone of all LoRA tensors for a single PEFT adapter."""
    import torch

    marker_a = f".lora_A.{adapter_name}.weight"
    marker_b = f".lora_B.{adapter_name}.weight"
    sd: Dict[str, Any] = {}
    for k, v in model.state_dict().items():
        if k.endswith(marker_a) or k.endswith(marker_b):
            # Always .clone() so CPU tensors cannot alias live trainable parameters!
            sd[canonicalize_adapter_key(k)] = (
                v.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
            )
    if not sd:
        raise RuntimeError(f"No LoRA tensors found for adapter {adapter_name!r}")
    return sd


def apply_bf16_rounded_lora_init(model: Any, adapter_name: str) -> Dict[str, Any]:
    """Round fresh LoRA-A init through BF16->FP32 and assert B==0 (matching archived historical init)."""
    import torch

    marker_a = f".lora_A.{adapter_name}.weight"
    marker_b = f".lora_B.{adapter_name}.weight"
    n_a = 0
    n_b = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(marker_a):
                param.data = param.data.to(dtype=torch.bfloat16).to(dtype=torch.float32)
                n_a += 1
            elif name.endswith(marker_b):
                param.data = param.data.to(dtype=torch.float32)
                if float(param.detach().abs().max().item()) != 0.0:
                    raise RuntimeError(f"Expected zero B_init on {name}")
                n_b += 1
    if n_a == 0 or n_a != n_b:
        raise RuntimeError(f"Unexpected LoRA init tensor counts for {adapter_name}: A={n_a}, B={n_b}")
    return {"bf16_rounded_a": True, "b_zero": True, "n_modules": n_a}


def save_fp32_adapter(
    save_dir: Path,
    state_dict: Dict[str, Any],
    lora_config: Dict[str, Any],
    *,
    provenance: Optional[Dict[str, Any]] = None,
    init_state_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Save FP32 LoRA weights with PEFT-compatible adapter_config.json and SHA-256 provenance."""
    import torch
    from safetensors.torch import save_file

    save_dir.mkdir(parents=True, exist_ok=True)
    clean_sd = {
        canonicalize_adapter_key(k): v.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
        for k, v in state_dict.items()
    }
    save_file(clean_sd, str(save_dir / "adapter_model.safetensors"))
    (save_dir / "adapter_config.json").write_text(
        json.dumps(lora_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    hashes = adapter_tensor_sha256s(clean_sd)
    init_hashes = None
    if init_state_dict is not None:
        clean_init = {
            canonicalize_adapter_key(k): v.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
            for k, v in init_state_dict.items()
        }
        save_file(clean_init, str(save_dir / "init_fp32.safetensors"))
        init_hashes = adapter_tensor_sha256s(clean_init)
    prov = dict(provenance or {})
    prov["adapter_dtype"] = "float32"
    prov["tensor_sha256"] = hashes
    if init_hashes is not None:
        prov["init_tensor_sha256"] = init_hashes
    prov["lora_config"] = lora_config
    (save_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return hashes


def load_fp32_adapter_weights(
    adapter_dir: Path,
    *,
    verify_hashes: bool = True,
    verify_init_hashes: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load canonical FP32 adapter tensors + adapter_config.json; fail closed on dtype or hash mismatch."""
    import torch
    from safetensors.torch import load_file

    weights_path = adapter_dir / "adapter_model.safetensors"
    if not weights_path.exists():
        weights_path = adapter_dir / "adapter_model_fp32.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"No adapter safetensors found in {adapter_dir}")
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for req_k in ("r", "lora_alpha", "target_modules"):
        if req_k not in cfg:
            raise ValueError(f"adapter_config.json in {adapter_dir} missing required key {req_k!r}")

    raw = load_file(str(weights_path))
    sd: Dict[str, Any] = {}
    for k, v in raw.items():
        if v.dtype != torch.float32:
            raise RuntimeError(
                f"Expected float32 tensor on disk for {k} in {weights_path}, found {v.dtype}"
            )
        sd[canonicalize_adapter_key(k)] = v.contiguous()

    if verify_hashes:
        prov_path = adapter_dir / "provenance.json"
        if not prov_path.exists():
            raise FileNotFoundError(
                f"verify_hashes=True requires provenance.json in {adapter_dir}"
            )
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        expected = prov.get("tensor_sha256")
        if not isinstance(expected, dict) or not expected:
            raise RuntimeError(f"Missing tensor_sha256 in {prov_path}")
        actual = adapter_tensor_sha256s(sd)
        if actual != expected:
            raise RuntimeError(f"Adapter tensor SHA-256 verification FAILED for {adapter_dir}")

        if verify_init_hashes:
            init_path = adapter_dir / "init_fp32.safetensors"
            if init_path.exists():
                exp_init = prov.get("init_tensor_sha256")
                if not isinstance(exp_init, dict) or not exp_init:
                    raise RuntimeError(f"Missing init_tensor_sha256 in {prov_path} for existing {init_path}")
                raw_init = load_file(str(init_path))
                init_sd = {}
                for ik, iv in raw_init.items():
                    if iv.dtype != torch.float32:
                        raise RuntimeError(f"Expected float32 init tensor {ik}, found {iv.dtype}")
                    init_sd[canonicalize_adapter_key(ik)] = iv.contiguous()
                if adapter_tensor_sha256s(init_sd) != exp_init:
                    raise RuntimeError(f"Init tensor SHA-256 verification FAILED for {init_path}")
    return sd, cfg


def attach_fp32_adapter(
    model: Any,
    adapter_name: str,
    state_dict: Dict[str, Any],
    lora_cfg_dict: Dict[str, Any],
    *,
    trainable: bool = False,
) -> Any:
    """Attach a named FP32 LoRA adapter onto a base model or existing PeftModel and load exact tensors."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    lcfg = LoraConfig(
        r=int(lora_cfg_dict["r"]),
        lora_alpha=int(lora_cfg_dict["lora_alpha"]),
        use_rslora=bool(lora_cfg_dict.get("use_rslora", True)),
        lora_dropout=float(lora_cfg_dict.get("lora_dropout", 0.0)),
        target_modules=list(lora_cfg_dict["target_modules"]),
        bias=str(lora_cfg_dict.get("bias", "none")),
        task_type=str(lora_cfg_dict.get("task_type", "CAUSAL_LM")),
    )
    if isinstance(model, PeftModel):
        model.add_adapter(adapter_name, lcfg)
    else:
        model = get_peft_model(model, lcfg, adapter_name=adapter_name)

    loaded = 0
    canon_sd = {canonicalize_adapter_key(k): v for k, v in state_dict.items()}
    marker_a = f".lora_A.{adapter_name}.weight"
    marker_b = f".lora_B.{adapter_name}.weight"
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(marker_a) or name.endswith(marker_b):
                ckey = canonicalize_adapter_key(name)
                if ckey not in canon_sd:
                    raise KeyError(f"Missing tensor {ckey} when loading adapter {adapter_name!r}")
                param.data = canon_sd[ckey].to(device=param.device, dtype=torch.float32).clone()
                param.requires_grad = bool(trainable)
                loaded += 1
    if loaded != len(canon_sd):
        raise RuntimeError(
            f"Loaded {loaded} tensors into adapter {adapter_name!r}, expected {len(canon_sd)}"
        )
    return model


def parse_lora_pairs(state_dict: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """Group LoRA A/B keys by canonical module prefix."""
    prefixes: Dict[str, Dict[str, str]] = {}
    for k in state_dict:
        if ".lora_A." in k and k.endswith(".weight"):
            prefix = k.split(".lora_A.")[0]
            prefixes.setdefault(prefix, {})["A"] = k
        elif ".lora_B." in k and k.endswith(".weight"):
            prefix = k.split(".lora_B.")[0]
            prefixes.setdefault(prefix, {})["B"] = k
    pairs: Dict[str, Tuple[str, str]] = {}
    for prefix in sorted(prefixes):
        entry = prefixes[prefix]
        if "A" in entry and "B" in entry:
            pairs[prefix] = (entry["A"], entry["B"])
    return pairs


def effective_frob_norm_sq_fp64(lora_a: Any, lora_b: Any, scale: float) -> float:
    """Exact ||scale * B @ A||_F^2 in float64 via O(r^2 d) Gram matrices."""
    import torch

    ad = lora_a.detach().to(dtype=torch.float64)
    bd = lora_b.detach().to(dtype=torch.float64)
    val = float((scale * scale) * ((bd.T @ bd) * (ad @ ad.T)).sum().item())
    return max(0.0, val)


def adapter_effective_frob_norm_fp64(state_dict: Dict[str, Any], scale: float) -> float:
    """Exact global effective Frobenius norm sqrt(sum_m ||scale * B_m A_m||_F^2) in float64."""
    pairs = parse_lora_pairs(state_dict)
    if not pairs:
        raise ValueError("No LoRA A/B pairs found in state_dict")
    total_sq = sum(
        effective_frob_norm_sq_fp64(state_dict[ka], state_dict[kb], scale)
        for ka, kb in pairs.values()
    )
    return math.sqrt(max(0.0, total_sq))


def rescale_adapter_lora_b_fp64_to_fp32(
    state_dict: Dict[str, Any],
    target_norm: float,
    scale: float,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Bidirectional Frobenius norm matching by scaling lora_B in FP64 then casting to FP32."""
    import torch

    if target_norm <= 0.0 or not math.isfinite(target_norm):
        raise ValueError(f"target_norm must be finite and positive, got {target_norm}")
    current_norm = adapter_effective_frob_norm_fp64(state_dict, scale)
    if current_norm <= 0.0:
        raise ValueError("Cannot rescale zero-norm adapter")
    factor = float(target_norm) / float(current_norm)
    pairs = parse_lora_pairs(state_dict)
    b_keys = {kb for _, kb in pairs.values()}

    out: Dict[str, Any] = {}
    min_cos = 1.0
    for k, v in state_dict.items():
        if k in b_keys:
            scaled = (v.detach().to(dtype=torch.float64) * factor).to(dtype=torch.float32)
            out[k] = scaled
            orig_d = v.detach().to(dtype=torch.float64).reshape(-1)
            new_d = scaled.detach().to(dtype=torch.float64).reshape(-1)
            denom = float(torch.linalg.norm(orig_d).item() * torch.linalg.norm(new_d).item())
            if denom > 0.0:
                cos = float(torch.dot(orig_d, new_d).item() / denom)
                min_cos = min(min_cos, cos)
        else:
            out[k] = v.detach().clone()

    achieved = adapter_effective_frob_norm_fp64(out, scale)
    rel_err = abs(achieved - target_norm) / target_norm
    if rel_err > 1e-5:
        raise RuntimeError(f"Norm rescaling relative error too large: {rel_err:.3e}")
    return out, {
        "source_norm": current_norm,
        "target_norm": float(target_norm),
        "achieved_norm": achieved,
        "scale_factor": factor,
        "rel_error": rel_err,
        "min_lora_b_cosine": min_cos,
    }


def adapter_tensor_sha256s(state_dict: Dict[str, Any]) -> Dict[str, str]:
    """Deterministic per-tensor SHA-256 map on contiguous CPU bytes."""
    hashes: Dict[str, str] = {}
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        hashes[k] = sha256_bytes(t.numpy().tobytes())
    return hashes


def assistant_per_example_mean_loss(logits: Any, labels: Any) -> Any:
    """Assistant-token cross-entropy averaged per example, then across the microbatch."""
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    bsz, seq_len, vocab = shift_logits.shape
    per_tok = F.cross_entropy(
        shift_logits.view(-1, vocab),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, seq_len)
    mask = (shift_labels != -100).float()
    denom = mask.sum(dim=1).clamp_min(1.0)
    per_ex = (per_tok * mask).sum(dim=1) / denom
    return per_ex.mean()


def full_sequence_loss(logits: Any, input_ids: Any, attention_mask: Any) -> Any:
    """Full-sequence causal LM loss masking padding only (used for Que gradient collection)."""
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = input_ids[:, 1:].contiguous().clone()
    shift_mask = attention_mask[:, 1:].contiguous()
    shift_labels[shift_mask == 0] = -100
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )


def format_prompt_for_tokenizer(tokenizer: Any, prompt_text: str) -> str:
    """Apply chat template when available, falling back to plain prompt formatting for tiny test tokenizers."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            add_generation_prompt=True,
            tokenize=False,
        )
    return f"User: {prompt_text}\nAssistant:"


def chat_template_to_ids(
    tokenizer: Any,
    messages: Sequence[Dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
) -> List[int]:
    """BatchEncoding-safe wrapper around ``tokenizer.apply_chat_template(..., tokenize=True)`` (transformers v4/v5)."""
    import torch

    try:
        enc = tokenizer.apply_chat_template(
            list(messages),
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_dict=False,
        )
    except TypeError:
        enc = tokenizer.apply_chat_template(
            list(messages),
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
        )
    if isinstance(enc, torch.Tensor):
        ids = enc.reshape(-1).tolist()
    elif hasattr(enc, "input_ids"):
        raw = enc.input_ids
        ids = raw.reshape(-1).tolist() if isinstance(raw, torch.Tensor) else list(raw)
    elif isinstance(enc, dict) or (hasattr(enc, "keys") and "input_ids" in enc):
        raw = enc["input_ids"]
        ids = raw.reshape(-1).tolist() if isinstance(raw, torch.Tensor) else list(raw)
    elif isinstance(enc, (list, tuple)):
        ids = list(enc[0]) if (enc and isinstance(enc[0], (list, tuple))) else list(enc)
    else:
        raise TypeError(f"Unsupported apply_chat_template return type: {type(enc).__name__}")
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in ids):
        raise TypeError(f"apply_chat_template returned non-integer token IDs: {ids[:5]!r}")
    return ids


def format_chat_example(row: Dict[str, Any], tokenizer: Any, max_len: int) -> Dict[str, List[int]]:
    """Tokenize a 2-turn user/assistant example with labels masked to assistant tokens only."""
    msgs = row["messages"]
    if getattr(tokenizer, "chat_template", None):
        prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
        prompt_ids = chat_template_to_ids(tokenizer, prompt_msgs, add_generation_prompt=True)
        full_ids = chat_template_to_ids(tokenizer, msgs, add_generation_prompt=False)
    else:
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] != "assistant")
        asst_txt = "\n".join(m["content"] for m in msgs if m["role"] == "assistant")
        prefix = f"User: {user_txt}\nAssistant:"
        prompt_ids = tokenizer.encode(prefix, add_special_tokens=True)
        full_ids = tokenizer.encode(f"{prefix} {asst_txt}", add_special_tokens=True)
    full_ids = list(full_ids)[:max_len]
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}


def resolve_stop_token_ids(
    tokenizer: Any,
    stop_token_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    """Build explicit stop-token IDs (pinned Qwen2.5 stops unioned with tokenizer.eos_token_id)."""
    pins = load_pins()
    raw_stops = list(stop_token_ids) if stop_token_ids is not None else list(
        pins["evaluation"]["decoding"].get("stop_token_ids", [151645, 151643])
    )
    vocab_sz = len(tokenizer) if hasattr(tokenizer, "__len__") else None
    stops: set[int] = set()
    for s in raw_stops:
        si = int(s)
        if vocab_sz is None or 0 <= si < vocab_sz:
            stops.add(si)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        stops.add(int(tokenizer.eos_token_id))
    return sorted(stops)


def greedy_generate_tokens(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[Dict[str, Any]],
    *,
    max_new_tokens: int = 512,
    stop_token_ids: Optional[Sequence[int]] = None,
) -> Tuple[List[List[int]], List[str]]:
    """Pure top-token greedy decoder matching ``src/adaptermask.py`` (no ``generation_config`` penalties).

    Avoids ``model.generate()`` so model-shipped ``generation_config`` defaults such as
    ``repetition_penalty=1.05`` on ``unsloth/Qwen2.5-14B-Instruct`` can never alter logits.
    Stops immediately after emitting any token in ``stop_token_ids`` (or ``eos_token_id``) and
    strips decoded text with ``.strip()``.
    """
    import torch

    device = next(model.parameters()).device
    model.eval()
    stop_set = set(resolve_stop_token_ids(tokenizer, stop_token_ids))
    has_template = bool(getattr(tokenizer, "chat_template", None))
    all_ids: List[List[int]] = []
    all_texts: List[str] = []

    with torch.no_grad():
        for p in prompts:
            formatted = format_prompt_for_tokenizer(tokenizer, p["prompt"])
            enc = tokenizer(
                formatted,
                return_tensors="pt",
                add_special_tokens=(not has_template),
            )
            cur = enc["input_ids"].to(device)
            past = None
            gen_ids: List[int] = []
            for _ in range(int(max_new_tokens)):
                kw: Dict[str, Any] = {"input_ids": cur, "use_cache": True}
                if past is not None:
                    kw["past_key_values"] = past
                out = model(**kw)
                past = out.past_key_values
                nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                tid = int(nxt.item())
                gen_ids.append(tid)
                if tid in stop_set:
                    break
                cur = nxt
            all_ids.append(gen_ids)
            all_texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
    return all_ids, all_texts
