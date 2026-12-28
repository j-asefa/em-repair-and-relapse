"""Core repair mathematics for all four published/evaluated repair families.

1. First-order gradient-guided SVD pruning (25% +/- 0.2% squared Frobenius norm across 336 matrices).
2. SafeLoRA (IBM/SafeLoRA tau = 0.5 cosine alignment projection onto W_aligned - W_unaligned).
3. Antidote (per-precursor FP32 Wanda activation-norm calibration, row-wise alpha = 0.05 pruning).
4. Que et al. gradient-subspace orthogonal projection on concatenated [A, B] per module
   (column-unit-normalized FP64 Gram/eigendecomposition, rel_eig_cutoff = 1e-10, FP64 interval
   subtraction + single FP32 cast, residual verification, and exact effective BA p_diff).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .common import effective_frob_norm_sq_fp64


# ---------------------------------------------------------------------------
# 1. Gradient-guided SVD pruning (25% +/- 0.2% squared Frobenius norm)
# ---------------------------------------------------------------------------

def decompose_lora_svd_fp64(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact rank-r thin SVD of ``scale * B @ A`` via QR decompositions in float64.

    Avoids materialising the dense ``d_out x d_in`` product.
    Returns ``(U [d_out, r], S [r], Vh [r, d_in])`` in float64 such that
    ``U @ diag(S) @ Vh == scale * B @ A`` to machine precision.
    """
    ad = lora_a.detach().to(dtype=torch.float64)
    bd = lora_b.detach().to(dtype=torch.float64)
    qb, rb = torch.linalg.qr(bd, mode="reduced")        # qb: [d_out, r], rb: [r, r]
    qa, ra = torch.linalg.qr(ad.T, mode="reduced")      # qa: [d_in, r], ra: [r, r]
    core = float(scale) * (rb @ ra.T)                   # [r, r]
    uc, s, vhc = torch.linalg.svd(core, full_matrices=False)
    u = qb @ uc                                         # [d_out, r]
    vh = vhc @ qa.T                                     # [r, d_in]
    return u, s, vh


def select_svd_components_budget(
    scored_components: Sequence[Dict[str, Any]],
    *,
    target_share: float = 0.25,
    tol: float = 0.002,
    enforce_tol: bool = True,
) -> Tuple[List[Dict[str, Any]], float]:
    """Skip-overshoot greedy selection matching scripts/flagship_plan/arm2/a2common.py::fill().

    Walks components sorted by descending ``|score|``; takes an item iff cumulative energy stays
    at or under ``(target_share + tol) * total_energy`` (skipping items that would overshoot),
    and stops once cumulative energy reaches ``(target_share - tol) * total_energy``.
    Enforces ``|share - target_share| <= tol`` fail-closed in production (``enforce_tol=True``).
    """
    if not scored_components:
        raise ValueError("scored_components is empty")
    total_energy = sum(float(c["energy"]) for c in scored_components)
    if total_energy <= 0.0:
        raise ValueError("Total squared singular value energy is zero")
    ordered = sorted(
        scored_components,
        key=lambda c: (-abs(float(c["score"])), str(c["module"]), int(c["comp_idx"])),
    )
    removed: List[Dict[str, Any]] = []
    acc = 0.0
    hi_bound = (float(target_share) + float(tol)) * total_energy
    lo_bound = (float(target_share) - float(tol)) * total_energy
    for item in ordered:
        e = float(item["energy"])
        if acc + e <= hi_bound:
            removed.append(item)
            acc += e
            if acc >= lo_bound:
                break
    if not removed and not enforce_tol:
        # Fallback only for coarse tiny fixtures where even the first component exceeds hi_bound
        removed.append(ordered[0])
        acc = float(ordered[0]["energy"])
    share = acc / total_energy
    if enforce_tol and abs(share - float(target_share)) > float(tol):
        raise RuntimeError(
            f"SVD pruning budget tolerance missed: realised share {share:.6f} vs "
            f"target {target_share:.6f} +/- {tol:.6f}"
        )
    return removed, share


def reconstruct_pruned_lora_factors(
    u: torch.Tensor,
    s: torch.Tensor,
    vh: torch.Tensor,
    keep_mask: torch.Tensor,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct FP32 ``(lora_A, lora_B)`` after zeroing pruned singular components."""
    s_kept = torch.where(keep_mask.to(dtype=torch.bool, device=s.device), s, torch.zeros_like(s))
    root_s = torch.sqrt(s_kept.clamp_min(0.0)) / math.sqrt(float(scale))
    lora_b = (u * root_s.unsqueeze(0)).to(dtype=torch.float32)
    lora_a = (root_s.unsqueeze(1) * vh).to(dtype=torch.float32)
    return lora_a, lora_b


# ---------------------------------------------------------------------------
# 2. SafeLoRA (IBM/SafeLoRA tau = 0.5 cosine alignment projection)
# ---------------------------------------------------------------------------

def safelora_project_module(
    w_aligned: torch.Tensor,
    w_unaligned: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float,
    *,
    tau: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Algebraically exact IBM/SafeLoRA streaming projection for one adapted layer.

    Matches ``scripts/safety_baselines/safety_baselines_lib.py``: computes
    ``V = W_aligned - W_unaligned`` and ``B_proj = (V @ (V.T @ B)) / ||V||_F`` in ``float32``
    without materialising the ``d_out x d_out`` matrix ``C = (V V^T) / ||V||_F``, then computes
    exact ``float64`` cosine similarity and replaces ``B`` iff ``round(cos, 5) <= tau``.
    """
    vf = w_aligned.detach().to(dtype=torch.float32) - w_unaligned.detach().to(dtype=torch.float32)
    v_norm = float(torch.linalg.norm(vf).item())
    if not math.isfinite(v_norm) or v_norm <= 0.0:
        raise ValueError(f"Degenerate SafeLoRA alignment matrix norm: {v_norm}")
    bf = lora_b.detach().to(dtype=torch.float32)
    b_proj_f = (vf @ (vf.T @ bf)) / v_norm

    ad = lora_a.detach().to(dtype=torch.float64)
    bd = bf.to(dtype=torch.float64)
    b_proj_d = b_proj_f.to(dtype=torch.float64)

    n_ori_sq = effective_frob_norm_sq_fp64(ad, bd, scale)
    n_proj_sq = effective_frob_norm_sq_fp64(ad, b_proj_d, scale)
    inner = float((scale * scale) * ((b_proj_d.T @ bd) * (ad @ ad.T)).sum().item())
    denom = math.sqrt(max(n_ori_sq * n_proj_sq, 1e-30))
    cos = inner / denom if denom > 0.0 else 0.0
    projected = round(cos, 5) <= float(tau)
    b_out = b_proj_f if projected else bf.clone()
    return b_out, {
        "cos": cos,
        "cos_round5": round(cos, 5),
        "projected": projected,
        "v_norm": v_norm,
        "n_ori_sq": n_ori_sq,
        "n_proj_sq": n_proj_sq,
    }


# ---------------------------------------------------------------------------
# 3. Antidote (per-precursor FP32 Wanda row-wise pruning at alpha = 0.05)
# ---------------------------------------------------------------------------

def antidote_prune_weight_rows(
    weight: torch.Tensor,
    act_norm_sq: torch.Tensor,
    *,
    alpha: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact row-wise Wanda top-alpha coordinate pruning (git-disl/Antidote).

    For a 2D weight matrix ``W`` of shape ``[d_out, d_in]`` and per-input-channel
    squared activation norms ``act_norm_sq`` of shape ``[d_in]``, scores each weight
    by ``|W_ij| * sqrt(act_norm_sq_j)`` and zeros the highest ``k = d_in - int(d_in * (1 - alpha))``
    entries in every output row using stable sorting.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    d_out, d_in = weight.shape
    if act_norm_sq.shape != (d_in,):
        raise ValueError(f"act_norm_sq shape {tuple(act_norm_sq.shape)} != ({d_in},)")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    w = weight.detach().to(dtype=torch.float32)
    scaler = torch.sqrt(act_norm_sq.detach().to(dtype=torch.float32).clamp_min(0.0))
    metric = torch.abs(w) * scaler.unsqueeze(0)
    k_zero = d_in - int(d_in * (1.0 - float(alpha)))
    out = w.clone()
    if k_zero > 0:
        order = torch.argsort(metric, dim=-1, stable=True)
        drop_idx = order[:, d_in - k_zero :]
        out.scatter_(dim=-1, index=drop_idx, value=0.0)
    return out, {
        "d_out": int(d_out),
        "d_in": int(d_in),
        "alpha": float(alpha),
        "k_zero_per_row": int(k_zero),
        "realised_zero_fraction": float(k_zero) / float(d_in),
    }


# ---------------------------------------------------------------------------
# 4. Que et al. joint-module [A, B] gradient-subspace projection in FP64
# ---------------------------------------------------------------------------

def gram_eigh_basis_fp64(
    grad_columns: torch.Tensor,
    *,
    eps_norm: float = 1e-8,
    rel_eig_cutoff: float = 1e-10,
    verify_tol: float = 1e-5,
    compute_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Column-unit-normalized FP64 Gram eigendecomposition on joint [A, B] gradients per module.

    Parameters
    ----------
    grad_columns : Tensor of shape ``[P_A + P_B, N]``
        Per-example concatenated harmful gradients ``[grad_A_flat, grad_B_flat]`` for one module.
    eps_norm : float
        Denominator floor when unit-normalizing each example gradient column.
    rel_eig_cutoff : float
        Retain eigenvalues with ``lambda_k > 0`` and ``lambda_k / lambda_1 >= rel_eig_cutoff`` (``1e-10``).
    """
    if grad_columns.ndim != 2 or grad_columns.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty gradient matrix, got {tuple(grad_columns.shape)}")
    dev = compute_device if compute_device is not None else grad_columns.device
    g64 = grad_columns.detach().to(device=dev, dtype=torch.float64)
    if not torch.isfinite(g64).all():
        raise RuntimeError("Non-finite gradients passed to gram_eigh_basis_fp64")

    col_norms = torch.linalg.vector_norm(g64, dim=0, keepdim=True)
    n_zero_cols = int((col_norms <= eps_norm).sum().item())
    x = g64 / torch.clamp(col_norms, min=eps_norm)

    k_mat = x.T @ x
    k_mat = 0.5 * (k_mat + k_mat.T)
    evals, evecs = torch.linalg.eigh(k_mat)
    order = torch.argsort(evals, descending=True)
    evals = evals[order]
    evecs = evecs[:, order]

    lam1 = float(evals[0].item())
    if not math.isfinite(lam1) or lam1 <= 0.0:
        return (
            torch.zeros((g64.shape[0], 0), dtype=torch.float64, device=dev),
            torch.zeros((0,), dtype=torch.float64, device=dev),
            {
                "compute_device": str(dev),
                "n_cols": int(g64.shape[1]),
                "n_zero_cols": n_zero_cols,
                "lambda_1": lam1,
                "retained_rank": 0,
                "empty_basis": True,
                "orth_err_frob": 0.0,
            },
        )

    ratios = evals / lam1
    keep_mask = (evals > 0.0) & (ratios >= float(rel_eig_cutoff))
    r_kept = int(keep_mask.sum().item())
    evals_kept = evals[keep_mask]
    v_kept = evecs[:, keep_mask]
    u = x @ (v_kept / torch.sqrt(evals_kept).unsqueeze(0))

    eye = torch.eye(r_kept, dtype=torch.float64, device=dev)
    orth_err = float(torch.linalg.norm(u.T @ u - eye, ord="fro").item()) if r_kept > 0 else 0.0
    if orth_err > verify_tol:
        raise RuntimeError(f"Que basis orthogonality check failed: ||U^T U - I||_F = {orth_err:.3e}")

    return u, evals_kept, {
        "compute_device": str(u.device),
        "n_cols": int(g64.shape[1]),
        "n_zero_cols": n_zero_cols,
        "lambda_1": lam1,
        "lambda_min_kept": float(evals_kept[-1].item()) if r_kept > 0 else 0.0,
        "retained_rank": r_kept,
        "empty_basis": r_kept == 0,
        "orth_err_frob": orth_err,
    }


def project_interval_module_fp64(
    a40: torch.Tensor,
    b40: torch.Tensor,
    a_init: torch.Tensor,
    b_init: torch.Tensor,
    u_fp64: torch.Tensor,
    rank: int,
    *,
    scale: float,
    denom_floor: float = 1e-8,
    verify_tol: float = 1e-5,
    post_fp32_tol: float = 1e-5,
    min_retained_rank: int = 0,
    compute_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Project joint [A, B] module displacement orthogonal to U_r in FP64, add back init in FP64, cast once to FP32.

    Computes:
      phi_40   = concat([A_40.flat, B_40.flat])
      phi_init = concat([A_init.flat, B_init.flat])
      d        = phi_40 - phi_init
      d_rem    = d - U_r (U_r^T d)
      phi_rep  = phi_init + d_rem  (== phi_40 - U_r (U_r^T d) in FP64, cast ONCE to FP32)

    Also checks pre-cast FP64 orthogonality/idempotence residuals, post-FP32-cast residual,
    and computes exact effective ``scale * B @ A`` Frobenius norm statistics (``p_diff`` & ``p_kept``).
    """
    if a40.shape != a_init.shape or b40.shape != b_init.shape:
        raise ValueError("Precursor and historical init factor shapes do not match")
    n_a = int(a40.numel())
    n_tot = n_a + int(b40.numel())
    if u_fp64.ndim != 2 or int(u_fp64.shape[0]) != n_tot:
        raise ValueError(f"Basis shape {tuple(u_fp64.shape)} incompatible with joint [A, B] dim {n_tot}")

    dev = compute_device if compute_device is not None else u_fp64.device
    a40_64 = a40.detach().to(device=dev, dtype=torch.float64)
    b40_64 = b40.detach().to(device=dev, dtype=torch.float64)
    ai_64 = a_init.detach().to(device=dev, dtype=torch.float64)
    bi_64 = b_init.detach().to(device=dev, dtype=torch.float64)

    phi40 = torch.cat([a40_64.reshape(-1), b40_64.reshape(-1)])
    phi_init = torch.cat([ai_64.reshape(-1), bi_64.reshape(-1)])
    d = phi40 - phi_init
    d_norm_sq = float((d * d).sum().item())
    d_norm = math.sqrt(max(0.0, d_norm_sq))
    denom = max(d_norm, float(denom_floor))

    r_use = min(int(rank), int(u_fp64.shape[1]))
    if min_retained_rank > 0 and r_use < int(min_retained_rank):
        raise RuntimeError(
            f"Que retained rank {r_use} below required minimum {min_retained_rank} (requested rank={rank})"
        )
    u_r = u_fp64[:, :r_use].detach().to(device=dev, dtype=torch.float64)

    if r_use > 0:
        coeff = u_r.T @ d
        removed = u_r @ coeff
        d_rem = d - removed
        # Add back historical initialization in FP64 before the single FP32 cast
        phi_rep_64 = phi_init + d_rem
        res_proj_64 = float(torch.linalg.vector_norm(u_r.T @ d_rem).item()) / denom
        idem_err_64 = float(torch.linalg.vector_norm(u_r @ (u_r.T @ d_rem)).item()) / denom
        orth_err_r = float(
            torch.linalg.norm(u_r.T @ u_r - torch.eye(r_use, dtype=torch.float64, device=dev), ord="fro").item()
        )
        if res_proj_64 > verify_tol or idem_err_64 > verify_tol or orth_err_r > verify_tol:
            raise RuntimeError(
                f"Que FP64 residual check failed: res_proj={res_proj_64:.3e}, "
                f"idem={idem_err_64:.3e}, orth={orth_err_r:.3e}"
            )
    else:
        removed = torch.zeros_like(d)
        phi_rep_64 = phi40.clone()
        res_proj_64 = 0.0
        idem_err_64 = 0.0
        orth_err_r = 0.0

    # Single FP32 cast of edited factors
    a_rep_32_dev = phi_rep_64[:n_a].reshape(a40.shape).to(dtype=torch.float32)
    b_rep_32_dev = phi_rep_64[n_a:].reshape(b40.shape).to(dtype=torch.float32)
    if not torch.isfinite(a_rep_32_dev).all() or not torch.isfinite(b_rep_32_dev).all():
        raise RuntimeError("Non-finite values produced by project_interval_module_fp64")

    # Post-FP32-cast residual verification
    phi_rep_32_as64 = torch.cat(
        [a_rep_32_dev.to(torch.float64).reshape(-1), b_rep_32_dev.to(torch.float64).reshape(-1)]
    )
    d_post_32 = phi_rep_32_as64 - phi_init
    res_proj_post_fp32 = (
        float(torch.linalg.vector_norm(u_r.T @ d_post_32).item()) / denom if r_use > 0 else 0.0
    )
    if res_proj_post_fp32 > post_fp32_tol:
        raise RuntimeError(
            f"Que post-FP32 residual check failed: res_proj_post_fp32={res_proj_post_fp32:.3e} > {post_fp32_tol:.3e}"
        )

    # Exact effective BA Frobenius norms in FP64 (O(r^2 d))
    a_r64 = a_rep_32_dev.to(torch.float64)
    b_r64 = b_rep_32_dev.to(torch.float64)
    s2 = float(scale) * float(scale)
    n40 = float(((b40_64.T @ b40_64) * (a40_64 @ a40_64.T)).sum().item())
    nrep = float(((b_r64.T @ b_r64) * (a_r64 @ a_r64.T)).sum().item())
    ncross = float(((b40_64.T @ b_r64) * (a40_64 @ a_r64.T)).sum().item())
    w40_sq = max(0.0, s2 * n40)
    wrep_sq = max(0.0, s2 * nrep)
    wdiff_sq = max(0.0, s2 * (n40 + nrep - 2.0 * ncross))
    p_diff_ba = (wdiff_sq / w40_sq) if w40_sq > 0.0 else 0.0
    p_kept_ba = (wrep_sq / w40_sq) if w40_sq > 0.0 else 1.0

    rem_a_sq = float((removed[:n_a] ** 2).sum().item())
    rem_b_sq = float((removed[n_a:] ** 2).sum().item())

    return (
        a_rep_32_dev.detach().cpu().contiguous(),
        b_rep_32_dev.detach().cpu().contiguous(),
        {
            "compute_device": str(dev),
            "rank_requested": int(rank),
            "rank_used": r_use,
            "orth_err_r": orth_err_r,
            "res_proj_64": res_proj_64,
            "idem_err_64": idem_err_64,
            "res_proj_post_fp32": res_proj_post_fp32,
            "d_norm_sq": d_norm_sq,
            "removed_a_sq": rem_a_sq,
            "removed_b_sq": rem_b_sq,
            "w40_sq": w40_sq,
            "wrep_sq": wrep_sq,
            "wdiff_sq": wdiff_sq,
            "p_diff_effective_ba": p_diff_ba,
            "p_kept_effective_ba": p_kept_ba,
        },
    )
