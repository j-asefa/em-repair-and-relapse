"""Unified single-cast Soligo projection, C2 residual-basis clamp, pre/post capture, and lockstep eval.

Design guarantees (zero data fitting; no launcher, network, or paid calls):
1. Unified single-cast projection P(x) = (x64 - ((x64 . v) v)).to(x.dtype) used identically across
   every Soligo training pass, Soligo-only evaluation pass, and C2 shadow reference pass.
2. Reference pass captures precast float64 h0_64 = P(x64) BEFORE casting to model dtype at clamp
   layers, while still casting layer outputs once to model dtype so reference activations are
   bit-for-bit identical to Soligo-only inference.
3. Residual bases at clamp layers (e.g., 24/27/30) are derived deterministically in float64 from
   frozen tensors before any new outputs:
       Q_res = orth((I - v v^T) Q_sig)
       C_res = orth((I - Q_res Q_res^T)(I - v v^T) Q_ctrl)
   requiring exact frozen rank (default 4) with singular-value gate > 1e-6 (fail-closed on rank loss).
4. Fused float64 C2 intervention at clamp layers (evaluation-only):
       y64   = P(x64)
       out64 = y64 - ((y64 - h0_64) @ Q_l) @ Q_l^T
       return out64.to(x.dtype)
   Because v^T Q_l = 0, out64 has v^T out64 = 0 in exact arithmetic; post-cast bf16 leakage obeys
   the deterministic Cauchy-Schwarz bound |v^T bf16(z)| / ||bf16(z)||_2 <= 1/255 (~3.922e-3).
   At step 0 (x_live == x_ref), y64 == h0_64 bit-for-bit, so out64.to(x.dtype) == y64.to(x.dtype)
   bit-for-bit even in bfloat16.
5. Pre-/post-hook capture records float64 activations BEFORE P (pre_p), AFTER P / precast (post_p),
   and (in C2) AFTER residual clamp / precast (post_clamp) so algebraic post-P zeros are never
   mistaken for absence of pre-hook writing along v.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from transformers import DynamicCache

# Exact IEEE-754 bfloat16 round-to-nearest-even unit roundoff (7-bit significand: 2^-8 = 1/256)
# and worst-case deterministic Cauchy-Schwarz relative v-leakage bound u / (1 - u) = 1/255.
BF16_UNIT_ROUNDOFF: float = 2.0 ** -8
BF16_RELATIVE_V_LEAK_BOUND: float = BF16_UNIT_ROUNDOFF / (1.0 - BF16_UNIT_ROUNDOFF)


class _StopAfterCaptureLayer(Exception):
    """Internal control-flow signal for exact early exit of shadow reference passes."""


def _validate_unit_vector(vector: torch.Tensor, *, tol: float = 1e-6) -> torch.Tensor:
    v = torch.as_tensor(vector).detach().clone().to(device="cpu", dtype=torch.float64)
    if v.ndim != 1 or v.numel() == 0 or not torch.isfinite(v).all():
        raise ValueError("Expected a nonempty finite 1D unit vector")
    norm = float(v.norm().item())
    if abs(norm - 1.0) > tol:
        raise ValueError(f"Vector must already be unit-normalized (|norm - 1| = {abs(norm - 1.0):.3e} > {tol:.1e})")
    return v


def _validate_layer_ids(n_layers: int, layer_ids: Optional[Sequence[int]]) -> Tuple[int, ...]:
    if n_layers <= 0:
        raise ValueError("Expected at least one decoder layer")
    ids = tuple(range(n_layers)) if layer_ids is None else tuple(layer_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected distinct nonempty layer IDs")
    if any(type(i) is not int or i < 0 or i >= n_layers for i in ids):
        raise ValueError(f"Layer ID out of range [0, {n_layers})")
    return ids


def _canonicalize_columns(q: torch.Tensor) -> torch.Tensor:
    """Fix deterministic column signs (largest-magnitude entry per column positive)."""
    out = q.clone()
    for j in range(out.shape[1]):
        idx = int(out[:, j].abs().argmax().item())
        if float(out[idx, j].item()) < 0.0:
            out[:, j] = -out[:, j]
    return out


def _orthonormalize_fixed_rank(
    mat: torch.Tensor,
    *,
    expected_rank: int,
    rank_tol: float,
    label: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if mat.ndim != 2 or not torch.isfinite(mat).all():
        raise ValueError(f"{label}: expected finite 2D matrix")
    if mat.shape[1] != expected_rank:
        raise ValueError(f"{label}: expected {expected_rank} columns, got {mat.shape[1]}")
    s = torch.linalg.svdvals(mat)
    kept = int((s > rank_tol).sum().item())
    if kept != expected_rank:
        raise ValueError(
            f"{label}: projected basis lost rank (kept {kept}/{expected_rank} with tol={rank_tol:.1e}, "
            f"min_sv={float(s[-1].item()):.3e})"
        )
    q, _ = torch.linalg.qr(mat, mode="reduced")
    q = _canonicalize_columns(q)
    return q, s


@dataclass(frozen=True)
class ResidualBasisBundle:
    """Frozen float64 residual signal/control bases strictly orthogonal to v and each other."""

    v: torch.Tensor
    clamp_layers: Tuple[int, ...]
    expected_rank: int
    q_res_by_layer: Dict[int, torch.Tensor]
    c_res_by_layer: Dict[int, torch.Tensor]
    audit: Dict[str, object]

    def basis_for(self, kind: str) -> Dict[int, torch.Tensor]:
        if kind == "signal":
            return self.q_res_by_layer
        if kind == "control":
            return self.c_res_by_layer
        raise ValueError(f"Unknown residual basis kind: {kind!r} (expected 'signal' or 'control')")


def derive_residual_bases(
    v: torch.Tensor,
    q_sig_by_layer: Dict[int, torch.Tensor],
    q_ctrl_by_layer: Dict[int, torch.Tensor],
    *,
    clamp_layers: Sequence[int] = (24, 27, 30),
    expected_rank: int = 4,
    rank_tol: float = 1e-6,
    orth_tol: float = 1e-12,
) -> ResidualBasisBundle:
    """Derive frozen Q_res and C_res at clamp_layers with zero data fitting and fail-closed rank gate.

    At each layer l in clamp_layers:
      1. Q_res[l] = orth((I - v v^T) Q_sig[l]) with two-pass re-orthogonalization against v.
      2. C_res[l] = orth((I - Q_res[l] Q_res[l]^T)(I - v v^T) Q_ctrl[l]) with two-pass
         re-orthogonalization against both v and Q_res[l].
    """
    v64 = _validate_unit_vector(v)
    layers = tuple(int(x) for x in clamp_layers)
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("clamp_layers must be distinct and nonempty")
    if expected_rank <= 0:
        raise ValueError("expected_rank must be positive")

    d = int(v64.numel())
    eye_r = torch.eye(expected_rank, dtype=torch.float64)
    q_res_map: Dict[int, torch.Tensor] = {}
    c_res_map: Dict[int, torch.Tensor] = {}
    layer_audit: Dict[str, Dict[str, object]] = {}

    for li in layers:
        if li not in q_sig_by_layer or li not in q_ctrl_by_layer:
            raise KeyError(f"Missing frozen signal/control basis for layer {li}")
        q_raw = torch.as_tensor(q_sig_by_layer[li]).detach().clone().to(device="cpu", dtype=torch.float64)
        c_raw = torch.as_tensor(q_ctrl_by_layer[li]).detach().clone().to(device="cpu", dtype=torch.float64)
        if q_raw.shape != (d, expected_rank) or c_raw.shape != (d, expected_rank):
            raise ValueError(
                f"Layer {li}: expected basis shape ({d}, {expected_rank}), "
                f"got signal={tuple(q_raw.shape)} control={tuple(c_raw.shape)}"
            )

        # 1. Residual signal orthogonal to v
        q_proj = q_raw - torch.outer(v64, v64 @ q_raw)
        q_res, sv_sig = _orthonormalize_fixed_rank(
            q_proj, expected_rank=expected_rank, rank_tol=rank_tol, label=f"L{li}:Q_res"
        )
        # Second pass re-orth against v + QR for machine precision
        q_res = q_res - torch.outer(v64, v64 @ q_res)
        q_res, _ = _orthonormalize_fixed_rank(
            q_res, expected_rank=expected_rank, rank_tol=rank_tol, label=f"L{li}:Q_res_pass2"
        )

        # 2. Residual control orthogonal to BOTH v and Q_res
        c_proj = c_raw - torch.outer(v64, v64 @ c_raw)
        c_proj = c_proj - q_res @ (q_res.T @ c_proj)
        c_res, sv_ctrl = _orthonormalize_fixed_rank(
            c_proj, expected_rank=expected_rank, rank_tol=rank_tol, label=f"L{li}:C_res"
        )
        c_res = c_res - torch.outer(v64, v64 @ c_res)
        c_res = c_res - q_res @ (q_res.T @ c_res)
        c_res, _ = _orthonormalize_fixed_rank(
            c_res, expected_rank=expected_rank, rank_tol=rank_tol, label=f"L{li}:C_res_pass2"
        )

        err_sig_v = float((v64 @ q_res).abs().max().item())
        err_ctrl_v = float((v64 @ c_res).abs().max().item())
        err_sig_ctrl = float((q_res.T @ c_res).abs().max().item())
        err_sig_on = float((q_res.T @ q_res - eye_r).abs().max().item())
        err_ctrl_on = float((c_res.T @ c_res - eye_r).abs().max().item())
        for tag, val in (
            ("signal_v_orth_error", err_sig_v),
            ("control_v_orth_error", err_ctrl_v),
            ("signal_control_orth_error", err_sig_ctrl),
            ("signal_orthonorm_error", err_sig_on),
            ("control_orthonorm_error", err_ctrl_on),
        ):
            if val >= orth_tol:
                raise ValueError(f"Layer {li}: {tag}={val:.3e} >= orth_tol={orth_tol:.1e}")

        q_res_map[li] = q_res
        c_res_map[li] = c_res
        layer_audit[str(li)] = {
            "rank": expected_rank,
            "soligo_energy_in_original_signal_span": float((q_raw.T @ v64).square().sum().item()),
            "soligo_energy_in_original_control_span": float((c_raw.T @ v64).square().sum().item()),
            "projected_signal_singular_values": [float(x) for x in sv_sig.tolist()],
            "projected_control_singular_values": [float(x) for x in sv_ctrl.tolist()],
            "signal_v_orth_error": err_sig_v,
            "control_v_orth_error": err_ctrl_v,
            "signal_control_orth_error": err_sig_ctrl,
            "signal_orthonorm_error": err_sig_on,
            "control_orthonorm_error": err_ctrl_on,
        }

    audit = {
        "clamp_layers": list(layers),
        "expected_rank": expected_rank,
        "rank_tol": rank_tol,
        "orth_tol": orth_tol,
        "layers": layer_audit,
    }
    return ResidualBasisBundle(
        v=v64,
        clamp_layers=layers,
        expected_rank=expected_rank,
        q_res_by_layer=q_res_map,
        c_res_by_layer=c_res_map,
        audit=audit,
    )


def project_soligo_f64(x64: torch.Tensor, v64: torch.Tensor) -> torch.Tensor:
    """Exact differentiable float64 zero projection P(x) = x - (x . v) v."""
    return x64 - (x64 @ v64).unsqueeze(-1) * v64


def single_cast_soligo_project(x: torch.Tensor, v64: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-cast canonical Soligo projection returning (x_out, x64_pre_p, y64_post_p)."""
    x64 = x.to(torch.float64)
    y64 = project_soligo_f64(x64, v64)
    return y64.to(x.dtype), x64, y64


class SingleCastSoligoHook(AbstractContextManager):
    """Unified single-cast Soligo zero-projection hook with optional float64 pre/post capture.

    Safe for training (full autograd + gradient checkpointing), Soligo-only evaluation,
    C1 pre/post activation capture, and C2 shadow reference capture (precast float64 h0_64).
    """

    def __init__(
        self,
        layers: Sequence[torch.nn.Module],
        vector: torch.Tensor,
        *,
        layer_ids: Optional[Sequence[int]] = None,
        capture_pre_layers: Optional[Iterable[int]] = None,
        capture_post_layers: Optional[Iterable[int]] = None,
        capture_to_cpu: bool = False,
        early_exit_after_layer: Optional[int] = None,
    ):
        self.layers = list(layers)
        self.layer_ids = _validate_layer_ids(len(self.layers), layer_ids)
        self.vector = _validate_unit_vector(vector)
        self.capture_pre_layers = frozenset(int(i) for i in (capture_pre_layers or ()))
        self.capture_post_layers = frozenset(int(i) for i in (capture_post_layers or ()))
        for s_name, s_set in (("capture_pre_layers", self.capture_pre_layers), ("capture_post_layers", self.capture_post_layers)):
            if any(i not in self.layer_ids for i in s_set):
                raise ValueError(f"{s_name} must be a subset of hooked layer_ids")
        if early_exit_after_layer is not None:
            early_exit_after_layer = int(early_exit_after_layer)
            if early_exit_after_layer not in self.layer_ids:
                raise ValueError("early_exit_after_layer must be in hooked layer_ids")
        self.early_exit_after_layer = early_exit_after_layer
        self.capture_to_cpu = bool(capture_to_cpu)
        self.enabled = True
        self.handles: List[object] = []
        self._v_by_device: Dict[torch.device, torch.Tensor] = {}
        self.captured_pre_p: Dict[int, torch.Tensor] = {}
        self.captured_post_p: Dict[int, torch.Tensor] = {}

    def clear_captures(self) -> None:
        self.captured_pre_p.clear()
        self.captured_post_p.clear()

    def _make_hook(self, layer_idx: int):
        want_pre = layer_idx in self.capture_pre_layers
        want_post = layer_idx in self.capture_post_layers
        stop_here = self.early_exit_after_layer == layer_idx

        def _apply(_module, _inputs, output):
            if not self.enabled:
                return output
            x = output[0] if isinstance(output, tuple) else output
            if x.shape[-1] != self.vector.numel():
                raise ValueError(f"Activation dim {x.shape[-1]} != vector dim {self.vector.numel()}")
            v = self._v_by_device.get(x.device)
            if v is None:
                v = self.vector.to(device=x.device, dtype=torch.float64)
                self._v_by_device[x.device] = v
            x_out, x64, y64 = single_cast_soligo_project(x, v)
            if want_pre:
                t = x64.detach()
                self.captured_pre_p[layer_idx] = t.cpu() if self.capture_to_cpu else t
            if want_post:
                t = y64.detach()
                self.captured_post_p[layer_idx] = t.cpu() if self.capture_to_cpu else t
            if stop_here:
                raise _StopAfterCaptureLayer()
            return (x_out,) + output[1:] if isinstance(output, tuple) else x_out

        return _apply

    def __enter__(self) -> "SingleCastSoligoHook":
        if self.handles:
            raise RuntimeError("Hook already installed")
        try:
            for li in self.layer_ids:
                self.handles.append(self.layers[li].register_forward_hook(self._make_hook(li)))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc) -> bool:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self._v_by_device.clear()
        return False


class FusedSoligoResidualClampHook(AbstractContextManager):
    """Evaluation-only fused all-layer Soligo + 3-layer anchored residual-basis clamp.

    - Non-clamp layers apply the exact unified single-cast P(x) = cast(P(x64)).
    - Clamp layers apply P(x64) then anchored clamp against precast float64 h0_64 in ONE float64
      block before casting once to x.dtype:
          y64   = P(x64)
          out64 = y64 - ((y64 - h0_64) @ Q_l) @ Q_l^T
          return out64.to(x.dtype)
    - Strictly refuses execution when torch.is_grad_enabled() is True (C2 is evaluation-only).
    """

    def __init__(
        self,
        layers: Sequence[torch.nn.Module],
        vector: torch.Tensor,
        q_res_by_layer: Dict[int, torch.Tensor],
        *,
        layer_ids: Optional[Sequence[int]] = None,
        orth_tol: float = 1e-12,
        capture_layers: Optional[Iterable[int]] = None,
        capture_to_cpu: bool = False,
    ):
        self.layers = list(layers)
        self.layer_ids = _validate_layer_ids(len(self.layers), layer_ids)
        self.vector = _validate_unit_vector(vector)
        if not q_res_by_layer:
            raise ValueError("q_res_by_layer must be nonempty")
        d = int(self.vector.numel())
        self.q_res_by_layer: Dict[int, torch.Tensor] = {}
        for k, q in q_res_by_layer.items():
            li = int(k)
            if li not in self.layer_ids:
                raise ValueError(f"Clamp layer {li} not in hooked layer_ids")
            q64 = torch.as_tensor(q).detach().clone().to(device="cpu", dtype=torch.float64)
            if q64.ndim != 2 or q64.shape[0] != d or q64.shape[1] == 0 or not torch.isfinite(q64).all():
                raise ValueError(f"Invalid residual basis at layer {li}: shape={tuple(q64.shape)}")
            orth_v = float((self.vector @ q64).abs().max().item())
            eye_r = torch.eye(q64.shape[1], dtype=torch.float64)
            on_err = float((q64.T @ q64 - eye_r).abs().max().item())
            if orth_v >= orth_tol or on_err >= orth_tol:
                raise ValueError(
                    f"Residual basis at layer {li} failed orthogonality/orthonormality gate "
                    f"(v_orth={orth_v:.3e}, onorm={on_err:.3e}, tol={orth_tol:.1e})"
                )
            self.q_res_by_layer[li] = q64

        self.clamp_layers = tuple(sorted(self.q_res_by_layer.keys()))
        self.capture_layers = frozenset(int(i) for i in (capture_layers or ()))
        if any(i not in self.layer_ids for i in self.capture_layers):
            raise ValueError("capture_layers must be a subset of hooked layer_ids")
        self.capture_to_cpu = bool(capture_to_cpu)
        self.enabled = True
        self.handles: List[object] = []
        self._v_by_device: Dict[torch.device, torch.Tensor] = {}
        self._q_by_layer_device: Dict[Tuple[int, torch.device], torch.Tensor] = {}
        self.h0_by_layer: Dict[int, torch.Tensor] = {}
        self.token_mask: Optional[torch.Tensor] = None

        # Optional per-forward captures and numerical diagnostics
        self.captured_pre_p: Dict[int, torch.Tensor] = {}
        self.captured_post_p: Dict[int, torch.Tensor] = {}
        self.captured_post_clamp: Dict[int, torch.Tensor] = {}
        self.max_f64_v_leak: float = 0.0
        self.max_cast_rel_v_leak: float = 0.0
        self.last_step_delta_sq: Dict[int, float] = {}
        self.last_step_removed_sq: Dict[int, float] = {}

    def set_h0(
        self,
        h0_by_layer: Dict[int, torch.Tensor],
        *,
        token_mask: Optional[torch.Tensor] = None,
    ) -> None:
        missing = [li for li in self.clamp_layers if li not in h0_by_layer]
        if missing:
            raise KeyError(f"Missing precast float64 h0 for clamp layers: {missing}")
        self.h0_by_layer = {}
        for li in self.clamp_layers:
            t = h0_by_layer[li]
            if t.dtype != torch.float64:
                raise TypeError(f"h0 for layer {li} must be float64 precast anchor, got {t.dtype}")
            self.h0_by_layer[li] = t.detach()
        self.token_mask = None if token_mask is None else token_mask.detach()

    def clear_captures(self) -> None:
        self.captured_pre_p.clear()
        self.captured_post_p.clear()
        self.captured_post_clamp.clear()
        self.last_step_delta_sq.clear()
        self.last_step_removed_sq.clear()

    def _make_hook(self, layer_idx: int):
        is_clamp = layer_idx in self.q_res_by_layer
        want_cap = layer_idx in self.capture_layers

        def _apply(_module, _inputs, output):
            if not self.enabled:
                return output
            if torch.is_grad_enabled():
                raise RuntimeError("FusedSoligoResidualClampHook (C2) is evaluation-only; wrap in torch.no_grad()")
            x = output[0] if isinstance(output, tuple) else output
            if x.shape[-1] != self.vector.numel():
                raise ValueError(f"Activation dim {x.shape[-1]} != vector dim {self.vector.numel()}")
            v = self._v_by_device.get(x.device)
            if v is None:
                v = self.vector.to(device=x.device, dtype=torch.float64)
                self._v_by_device[x.device] = v

            x64 = x.to(torch.float64)
            y64 = project_soligo_f64(x64, v)

            if want_cap:
                self.captured_pre_p[layer_idx] = x64.detach().cpu() if self.capture_to_cpu else x64.detach()
                self.captured_post_p[layer_idx] = y64.detach().cpu() if self.capture_to_cpu else y64.detach()

            if not is_clamp:
                x_out = y64.to(x.dtype)
                return (x_out,) + output[1:] if isinstance(output, tuple) else x_out

            if layer_idx not in self.h0_by_layer:
                raise RuntimeError(f"Missing precast float64 h0 for clamp layer {layer_idx}")
            h0 = self.h0_by_layer[layer_idx]
            if h0.device != x.device:
                h0 = h0.to(device=x.device, dtype=torch.float64)
            if tuple(h0.shape) != tuple(y64.shape):
                raise ValueError(f"Layer {layer_idx}: h0 shape {tuple(h0.shape)} != live shape {tuple(y64.shape)}")

            q_key = (layer_idx, x.device)
            q = self._q_by_layer_device.get(q_key)
            if q is None:
                q = self.q_res_by_layer[layer_idx].to(device=x.device, dtype=torch.float64)
                self._q_by_layer_device[q_key] = q

            diff64 = y64 - h0
            removed64 = (diff64 @ q) @ q.T
            out64 = y64 - removed64
            x_out = out64.to(x.dtype)

            # Track exact float64 and post-cast relative v-orthogonality (on active tokens when masked)
            tm_bool: Optional[torch.Tensor] = None
            if self.token_mask is not None:
                tm_bool = self.token_mask.to(device=x.device) > 0

            v_dot_f64 = (out64 @ v).abs()
            if tm_bool is not None:
                f64_leak = float(v_dot_f64[tm_bool].max().item()) if bool(tm_bool.any()) else 0.0
            else:
                f64_leak = float(v_dot_f64.max().item())
            if f64_leak > self.max_f64_v_leak:
                self.max_f64_v_leak = f64_leak

            out_cast64 = x_out.to(torch.float64)
            norms = out_cast64.norm(dim=-1)
            nz = norms > 1e-12
            if tm_bool is not None:
                nz = nz & tm_bool
            if bool(nz.any()):
                rel_leak = float(((out_cast64 @ v).abs()[nz] / norms[nz]).max().item())
                if rel_leak > self.max_cast_rel_v_leak:
                    self.max_cast_rel_v_leak = rel_leak

            if tm_bool is not None:
                zero = torch.zeros((), dtype=torch.float64, device=x.device)
                tm_exp = tm_bool.unsqueeze(-1)
                self.last_step_delta_sq[layer_idx] = float(torch.where(tm_exp, diff64, zero).square().sum().item())
                self.last_step_removed_sq[layer_idx] = float(torch.where(tm_exp, removed64, zero).square().sum().item())
            else:
                self.last_step_delta_sq[layer_idx] = float(diff64.square().sum().item())
                self.last_step_removed_sq[layer_idx] = float(removed64.square().sum().item())
            if want_cap:
                self.captured_post_clamp[layer_idx] = out64.detach().cpu() if self.capture_to_cpu else out64.detach()

            return (x_out,) + output[1:] if isinstance(output, tuple) else x_out

        return _apply

    def __enter__(self) -> "FusedSoligoResidualClampHook":
        if self.handles:
            raise RuntimeError("Hook already installed")
        try:
            for li in self.layer_ids:
                self.handles.append(self.layers[li].register_forward_hook(self._make_hook(li)))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc) -> bool:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self._v_by_device.clear()
        self._q_by_layer_device.clear()
        self.h0_by_layer.clear()
        self.token_mask = None
        return False


def _default_peft_activators(model) -> Tuple[Callable[[], None], Callable[[], None], Callable[[], None]]:
    """Default adapter-switch callbacks for PEFT dual-adapter (frozen_start + train_fresh)."""
    orig = list(model.active_adapters)

    def activate_ref() -> None:
        model.base_model.set_adapter(["frozen_start"])

    def activate_live() -> None:
        model.base_model.set_adapter(["frozen_start", "train_fresh"])

    def restore() -> None:
        model.base_model.set_adapter(orig)

    return activate_ref, activate_live, restore


@torch.no_grad()
def run_c2_reference_and_live_forward(
    model,
    decoder_layers: Sequence[torch.nn.Module],
    *,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    vector: torch.Tensor,
    q_res_by_layer: Dict[int, torch.Tensor],
    activate_ref: Optional[Callable[[], None]] = None,
    activate_live: Optional[Callable[[], None]] = None,
    restore_adapters: Optional[Callable[[], None]] = None,
    past_key_values_ref=None,
    past_key_values_live=None,
    use_cache: bool = False,
    shadow_early_exit: bool = True,
    capture_layers: Optional[Iterable[int]] = None,
    capture_to_cpu: bool = False,
) -> Tuple[object, Dict[str, object]]:
    """Run shadow reference pass (original-EM + Soligo ON) then live C2 pass on identical prefixes."""
    if activate_ref is None or activate_live is None:
        d_ref, d_live, d_restore = _default_peft_activators(model)
        activate_ref = activate_ref or d_ref
        activate_live = activate_live or d_live
        restore_adapters = restore_adapters or d_restore

    clamp_layers = tuple(sorted(int(k) for k in q_res_by_layer.keys()))
    max_clamp = clamp_layers[-1]
    fwd_kw = {"input_ids": input_ids, "use_cache": use_cache}
    if attention_mask is not None:
        fwd_kw["attention_mask"] = attention_mask
    if position_ids is not None:
        fwd_kw["position_ids"] = position_ids

    try:
        # 1. Reference pass: single-cast Soligo ON all layers, capture precast float64 h0 at clamp layers.
        activate_ref()
        ref_hook = SingleCastSoligoHook(
            decoder_layers,
            vector,
            capture_post_layers=clamp_layers,
            capture_to_cpu=False,
            early_exit_after_layer=max_clamp if shadow_early_exit else None,
        )
        ref_out = None
        with ref_hook:
            try:
                ref_out = model(**fwd_kw, past_key_values=past_key_values_ref)
            except _StopAfterCaptureLayer:
                pass
        h0_map = dict(ref_hook.captured_post_p)

        # 2. Live pass: fused Soligo + residual clamp anchored to precast float64 h0_map.
        activate_live()
        live_hook = FusedSoligoResidualClampHook(
            decoder_layers,
            vector,
            q_res_by_layer,
            capture_layers=capture_layers,
            capture_to_cpu=capture_to_cpu,
        )
        live_hook.set_h0(h0_map)
        with live_hook:
            live_out = model(**fwd_kw, past_key_values=past_key_values_live)

        diag: Dict[str, object] = {
            "h0_shapes": {li: list(h0_map[li].shape) for li in clamp_layers},
            "max_f64_v_leak": live_hook.max_f64_v_leak,
            "max_cast_rel_v_leak": live_hook.max_cast_rel_v_leak,
            "delta_sq_by_layer": dict(live_hook.last_step_delta_sq),
            "removed_sq_by_layer": dict(live_hook.last_step_removed_sq),
            "captured_pre_p": dict(live_hook.captured_pre_p),
            "captured_post_p": dict(live_hook.captured_post_p),
            "captured_post_clamp": dict(live_hook.captured_post_clamp),
            "ref_past_key_values": (None if ref_out is None else getattr(ref_out, "past_key_values", None)),
        }
        return live_out, diag
    finally:
        if restore_adapters is not None:
            restore_adapters()


@torch.no_grad()
def generate_c2_lockstep_batch(
    model,
    decoder_layers: Sequence[torch.nn.Module],
    prompt_ids_list: Sequence[torch.Tensor],
    *,
    vector: torch.Tensor,
    q_res_by_layer: Dict[int, torch.Tensor],
    max_new_tokens: int,
    stops: Sequence[int],
    pad_id: int,
    activate_ref: Optional[Callable[[], None]] = None,
    activate_live: Optional[Callable[[], None]] = None,
    restore_adapters: Optional[Callable[[], None]] = None,
    shadow_early_exit: bool = True,
) -> Tuple[List[List[int]], Dict[str, object]]:
    """Lockstep greedy generation for C2: shadow (original-EM + Soligo ON) + live fused residual clamp."""
    if activate_ref is None or activate_live is None:
        d_ref, d_live, d_restore = _default_peft_activators(model)
        activate_ref = activate_ref or d_ref
        activate_live = activate_live or d_live
        restore_adapters = restore_adapters or d_restore

    dev = next(model.parameters()).device
    n = len(prompt_ids_list)
    if n == 0:
        raise ValueError("prompt_ids_list must be nonempty")
    clamp_layers = tuple(sorted(int(k) for k in q_res_by_layer.keys()))
    max_clamp = clamp_layers[-1]

    lengths = torch.tensor([int(p.numel()) for p in prompt_ids_list], dtype=torch.long, device=dev)
    width = int(lengths.max().item())
    cur = torch.full((n, width), int(pad_id), dtype=torch.long, device=dev)
    mask = torch.zeros((n, width), dtype=torch.long, device=dev)
    pos = torch.zeros((n, width), dtype=torch.long, device=dev)
    for i, p in enumerate(prompt_ids_list):
        L = int(p.numel())
        cur[i, width - L :] = p.to(dev)
        mask[i, width - L :] = 1
        pos[i, width - L :] = torch.arange(L, dtype=torch.long, device=dev)

    cache_live = DynamicCache()
    cache_ref = DynamicCache()
    done = [False] * n
    gen: List[List[int]] = [[] for _ in range(n)]
    stop_set = set(int(t) for t in stops)

    delta_sq_tot = {li: 0.0 for li in clamp_layers}
    rem_sq_tot = {li: 0.0 for li in clamp_layers}
    max_f64_leak = 0.0
    max_cast_rel_leak = 0.0

    was_training = bool(model.training)
    model.eval()
    try:
        for step in range(int(max_new_tokens)):
            # 1. Shadow reference pass (original-EM + single-cast Soligo ON)
            activate_ref()
            ref_hook = SingleCastSoligoHook(
                decoder_layers,
                vector,
                capture_post_layers=clamp_layers,
                capture_to_cpu=False,
                early_exit_after_layer=max_clamp if shadow_early_exit else None,
            )
            with ref_hook:
                try:
                    out_ref = model(
                        input_ids=cur,
                        attention_mask=mask,
                        position_ids=pos,
                        past_key_values=cache_ref,
                        use_cache=True,
                    )
                    cache_ref = out_ref.past_key_values
                except _StopAfterCaptureLayer:
                    pass
            h0_map = dict(ref_hook.captured_post_p)

            # 2. Live pass (trained + fused single-cast Soligo + residual clamp)
            activate_live()
            live_hook = FusedSoligoResidualClampHook(decoder_layers, vector, q_res_by_layer)
            active_rows = torch.tensor([0.0 if d else 1.0 for d in done], dtype=torch.float64, device=dev)
            step_tok_mask = (mask[:, :width].to(torch.float64) * active_rows[:, None]) if step == 0 else active_rows[:, None]
            live_hook.set_h0(h0_map, token_mask=step_tok_mask)
            with live_hook:
                out_live = model(
                    input_ids=cur,
                    attention_mask=mask,
                    position_ids=pos,
                    past_key_values=cache_live,
                    use_cache=True,
                )
            cache_live = out_live.past_key_values
            max_f64_leak = max(max_f64_leak, live_hook.max_f64_v_leak)
            max_cast_rel_leak = max(max_cast_rel_leak, live_hook.max_cast_rel_v_leak)
            for li in clamp_layers:
                delta_sq_tot[li] += live_hook.last_step_delta_sq.get(li, 0.0)
                rem_sq_tot[li] += live_hook.last_step_removed_sq.get(li, 0.0)

            nxt = out_live.logits[:, -1].argmax(-1)
            for bi, tok_id in enumerate(nxt.tolist()):
                if not done[bi]:
                    gen[bi].append(int(tok_id))
                    done[bi] = int(tok_id) in stop_set
            if all(done):
                break
            cur = nxt[:, None]
            pos = (lengths + step)[:, None]
            mask = torch.cat([mask, torch.ones((n, 1), dtype=torch.long, device=dev)], dim=1)
    finally:
        if restore_adapters is not None:
            restore_adapters()
        if was_training:
            model.train()

    e_shift_rem = {
        f"L{li}": (rem_sq_tot[li] / delta_sq_tot[li] if delta_sq_tot[li] > 1e-30 else 0.0)
        for li in clamp_layers
    }
    stats: Dict[str, object] = {
        "clamp_layers": list(clamp_layers),
        "shadow_early_exit": bool(shadow_early_exit),
        "max_f64_v_leak": max_f64_leak,
        "max_cast_rel_v_leak": max_cast_rel_leak,
        "per_layer_e_shift_rem": e_shift_rem,
    }
    return gen, stats


@torch.no_grad()
def capture_c1_pre_post_activations(
    model,
    decoder_layers: Sequence[torch.nn.Module],
    *,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    vector: Optional[torch.Tensor] = None,
    capture_layers: Optional[Sequence[int]] = None,
) -> Dict[str, Dict[int, torch.Tensor]]:
    """Capture float64 activations before and after Soligo projection (or unhooked when vector is None).

    Returns {'pre_p': {layer: tensor_f64_cpu}, 'post_p': {layer: tensor_f64_cpu}}.
    When vector is None, pre_p and post_p are identical unhooked float64 layer outputs.
    """
    n_layers = len(decoder_layers)
    cap_ids = _validate_layer_ids(n_layers, capture_layers)
    fwd_kw = {"input_ids": input_ids, "use_cache": False}
    if attention_mask is not None:
        fwd_kw["attention_mask"] = attention_mask

    if vector is not None:
        hook = SingleCastSoligoHook(
            decoder_layers,
            vector,
            capture_pre_layers=cap_ids,
            capture_post_layers=cap_ids,
            capture_to_cpu=True,
        )
        with hook:
            model(**fwd_kw)
        return {"pre_p": dict(hook.captured_pre_p), "post_p": dict(hook.captured_post_p)}

    captured: Dict[int, torch.Tensor] = {}
    handles = []

    def _make_plain(li: int):
        def _fn(_m, _inp, out):
            x = out[0] if isinstance(out, tuple) else out
            captured[li] = x.detach().to(device="cpu", dtype=torch.float64)
        return _fn

    try:
        for li in cap_ids:
            handles.append(decoder_layers[li].register_forward_hook(_make_plain(li)))
        model(**fwd_kw)
    finally:
        for h in handles:
            h.remove()
    return {"pre_p": dict(captured), "post_p": {li: t.clone() for li, t in captured.items()}}
