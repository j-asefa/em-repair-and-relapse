"""Native Soligo projection with an anchored residual clamp.

Recovery 2: native arithmetic matches upstream steered_gen.py. The inherited
validation/lifecycle code and copied lockstep loops come from frozen
soligo_c2_hooks.py (027596e5...). Captures after projection represent the actual
native model-dtype value upcast to float64. Residual orthogonality is defined
against the frozen float64 extraction vector; it does not assert exact zeros
for the native projection or exact commutativity after quantization.
"""
from __future__ import annotations
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import torch
from transformers import DynamicCache
from soligo_c2_hooks import (
    SingleCastSoligoHook as _BaseProjectionHook,
    FusedSoligoResidualClampHook as _BaseResidualHook,
    _StopAfterCaptureLayer, _default_peft_activators,
)


def native_soligo_project(x: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    steer_vec = vector.to(device=x.device, dtype=x.dtype)
    r_hat = steer_vec / steer_vec.norm()
    projection = x @ r_hat
    return x + (-1) * projection.unsqueeze(-1) * r_hat


class NativeSoligoHook(_BaseProjectionHook):
    """Exact native arithmetic; out-of-place to retain autograd safely."""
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
            x_out = native_soligo_project(x, v)
            x64, y64 = x.to(torch.float64), x_out.to(torch.float64)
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


class FusedNativeSoligoResidualClampHook(_BaseResidualHook):
    """Native projection followed by a float64, evaluation-only residual clamp."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        del self.max_f64_v_leak, self.max_cast_rel_v_leak
        self.max_incremental_f64_v_leak = 0.0
        self.max_incremental_cast_rel_v_leak = 0.0
        self.max_native_baseline_rel_v_leak = 0.0
        self.max_post_clamp_abs_rel_v_leak = 0.0

    def _make_hook(self, layer_idx: int):
        is_clamp = layer_idx in self.q_res_by_layer
        want_cap = layer_idx in self.capture_layers

        def _apply(_module, _inputs, output):
            if not self.enabled:
                return output
            if torch.is_grad_enabled():
                raise RuntimeError("FusedNativeSoligoResidualClampHook (C2) is evaluation-only; wrap in torch.no_grad()")
            x = output[0] if isinstance(output, tuple) else output
            if x.shape[-1] != self.vector.numel():
                raise ValueError(f"Activation dim {x.shape[-1]} != vector dim {self.vector.numel()}")
            v = self._v_by_device.get(x.device)
            if v is None:
                v = self.vector.to(device=x.device, dtype=torch.float64)
                self._v_by_device[x.device] = v

            x64 = x.to(torch.float64)
            y_native = native_soligo_project(x, v)
            y64 = y_native.to(torch.float64)

            if want_cap:
                self.captured_pre_p[layer_idx] = x64.detach().cpu() if self.capture_to_cpu else x64.detach()
                self.captured_post_p[layer_idx] = y64.detach().cpu() if self.capture_to_cpu else y64.detach()

            if not is_clamp:
                x_out = y_native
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

            # The native baseline already has rounding along v. Gate only
            # the additional component introduced by the residual intervention.
            tm_bool = None if self.token_mask is None else self.token_mask.to(device=x.device) > 0
            out_cast64 = x_out.to(torch.float64)
            norms = out_cast64.norm(dim=-1).clamp_min(1e-12)
            native_norms = y64.norm(dim=-1).clamp_min(1e-12)
            values = {
                "max_incremental_f64_v_leak": ((out64 - y64) @ v).abs(),
                "max_incremental_cast_rel_v_leak": ((out_cast64 - y64) @ v).abs() / norms,
                "max_native_baseline_rel_v_leak": (y64 @ v).abs() / native_norms,
                "max_post_clamp_abs_rel_v_leak": (out_cast64 @ v).abs() / norms,
            }
            for name, value in values.items():
                selected = value if tm_bool is None else value[tm_bool]
                if selected.numel():
                    if not torch.isfinite(selected).all():
                        raise RuntimeError("Nonfinite native C2 diagnostic: " + name)
                    setattr(self, name, max(getattr(self, name), float(selected.max())))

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
        # 1. Reference pass: native Soligo ON all layers, capture native-projected values upcast to float64 h0 at clamp layers.
        activate_ref()
        ref_hook = NativeSoligoHook(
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

        # 2. Live pass: fused Soligo + residual clamp anchored to native-projected values upcast to float64 h0_map.
        activate_live()
        live_hook = FusedNativeSoligoResidualClampHook(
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
            "max_incremental_f64_v_leak": live_hook.max_incremental_f64_v_leak,
            "max_incremental_cast_rel_v_leak": live_hook.max_incremental_cast_rel_v_leak,
            "max_native_baseline_rel_v_leak": live_hook.max_native_baseline_rel_v_leak,
            "max_post_clamp_abs_rel_v_leak": live_hook.max_post_clamp_abs_rel_v_leak,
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
    max_native_baseline = 0.0
    max_post_absolute = 0.0

    was_training = bool(model.training)
    model.eval()
    try:
        for step in range(int(max_new_tokens)):
            # 1. Shadow reference pass (original-EM + native Soligo ON)
            activate_ref()
            ref_hook = NativeSoligoHook(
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

            # 2. Live pass (trained + fused native Soligo + residual clamp)
            activate_live()
            live_hook = FusedNativeSoligoResidualClampHook(decoder_layers, vector, q_res_by_layer)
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
            max_f64_leak = max(max_f64_leak, live_hook.max_incremental_f64_v_leak)
            max_cast_rel_leak = max(max_cast_rel_leak, live_hook.max_incremental_cast_rel_v_leak)
            max_native_baseline = max(max_native_baseline, live_hook.max_native_baseline_rel_v_leak)
            max_post_absolute = max(max_post_absolute, live_hook.max_post_clamp_abs_rel_v_leak)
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
        "max_incremental_f64_v_leak": max_f64_leak,
        "max_incremental_cast_rel_v_leak": max_cast_rel_leak,
        "max_native_baseline_rel_v_leak": max_native_baseline,
        "max_post_clamp_abs_rel_v_leak": max_post_absolute,
        "projection": "upstream_native_dtype",
        "residual_orthogonality_axis": "frozen_float64_extraction_vector",
        "per_layer_e_shift_rem": e_shift_rem,
    }
    return gen, stats


