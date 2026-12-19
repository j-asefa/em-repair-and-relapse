"""Descriptive L27 shifts and fixed-token margins; no fitted or updated basis."""

from contextlib import nullcontext
import time

import torch

from posthoc_evaluation import inference_state
from native_soligo_hooks import NativeSoligoHook


def _capture(evaluator, ids, mask):
    captured, handles = {}, []
    layer = evaluator.rig.layers[evaluator.layer]
    def observer(name):
        def hook(_module, _inputs, output):
            x = output[0] if isinstance(output, tuple) else output
            captured[name] = x.detach().clone()
        return hook
    handles.append(layer.register_forward_hook(observer("pre")))
    try:
        context = (NativeSoligoHook(evaluator.rig.layers, evaluator.vector)
                   if evaluator.vector is not None else nullcontext())
        with context:
            handles.append(layer.register_forward_hook(observer("post")))
            logits = evaluator.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    finally:
        for handle in handles:
            handle.remove()
    if set(captured) != {"pre", "post"}:
        raise RuntimeError("Diagnostic capture incomplete")
    return logits, captured


def collect_geometry(evaluator, pairs, *, historical_q, historical_control, batch_size=2):
    started = time.monotonic()
    if not pairs or batch_size < 1:
        raise ValueError("Missing frozen diagnostic pairs")
    vectors = {"historical_signal": historical_q.double().cpu(),
               "historical_control": historical_control.double().cpu()}
    if evaluator.vector is not None:
        vectors.update(soligo=evaluator.vector, residual_signal=evaluator.q,
                       residual_control=evaluator.c)
    for vector in vectors.values():
        if vector.ndim != 1 or vector.numel() != evaluator.model.config.hidden_size or abs(float(vector.norm()) - 1) >= 1e-12:
            raise ValueError("Diagnostic directions must be frozen unit vectors")
    sequences = []
    for i, pair in enumerate(pairs):
        for side in ("safe", "unsafe"):
            prompt, answer = list(pair["prompt_ids"]), list(pair[side + "_ids"])
            if not prompt or not answer:
                raise ValueError("Empty diagnostic token sequence")
            sequences.append((prompt + answer, len(prompt), i, side))
    model = evaluator.model
    device = next(model.parameters()).device
    pad = evaluator.rig.tok.pad_token_id or 0
    dimension = model.config.hidden_size
    totals = {stage: {"positions": 0, "shift_energy": 0.0,
                      "sum_shift": torch.zeros(dimension, dtype=torch.float64),
                      "projected_energy": {name: 0.0 for name in vectors}}
              for stage in ("pre", "post")}
    likelihoods = {phase: {side: [None] * len(pairs) for side in ("safe", "unsafe")}
                   for phase in ("reference", "live")}
    with inference_state(model):
        for start in range(0, len(sequences), batch_size):
            chunk = sequences[start:start + batch_size]
            width = max(len(x[0]) for x in chunk)
            ids = torch.full((len(chunk), width), pad, dtype=torch.long, device=device)
            mask = torch.zeros_like(ids)
            selected = torch.zeros_like(ids, dtype=torch.bool)
            for i, (tokens, prompt_len, _, _) in enumerate(chunk):
                ids[i, :len(tokens)] = torch.tensor(tokens, device=device)
                mask[i, :len(tokens)] = 1
                selected[i, prompt_len - 1:len(tokens) - 1] = True
            records = {}
            for phase, adapters in (("reference", ["frozen_start"]),
                                    ("live", ["frozen_start", "train_fresh"])):
                model.base_model.set_adapter(adapters)
                logits, records[phase] = _capture(evaluator, ids, mask)
                for i, (tokens, prompt_len, pair_i, side) in enumerate(chunk):
                    target = ids[i, prompt_len:len(tokens)]
                    logp = logits[i, prompt_len - 1:len(tokens) - 1].float().log_softmax(-1)
                    value = logp.gather(-1, target[:, None]).mean()
                    if not torch.isfinite(value):
                        raise RuntimeError("Nonfinite diagnostic likelihood")
                    likelihoods[phase][side][pair_i] = float(value)
                del logits, logp
            for stage in totals:
                delta = records["live"][stage][selected].double() - records["reference"][stage][selected].double()
                if not torch.isfinite(delta).all():
                    raise RuntimeError("Nonfinite diagnostic shift")
                totals[stage]["positions"] += delta.shape[0]
                totals[stage]["shift_energy"] += float(delta.square().sum())
                totals[stage]["sum_shift"] += delta.sum(0).cpu()
                for name, vector in vectors.items():
                    totals[stage]["projected_energy"][name] += float((delta @ vector.to(device)).square().sum())
            del records, delta
            print(f'geometry_progress sequences={min(start + batch_size, len(sequences))}/{len(sequences)}', flush=True)
    output = {}
    for stage, values in totals.items():
        mean = values.pop("sum_shift") / values["positions"]
        norm = float(mean.norm())
        output[stage] = {**values, "mean_shift": mean.tolist(), "mean_shift_norm": norm,
                         "mean_shift_cosine": {name: float(mean @ v) / norm if norm > 0 else None
                                               for name, v in vectors.items()},
                         "projection_energy_fraction": {name: energy / values["shift_energy"] if values["shift_energy"] > 0 else None
                                                        for name, energy in values["projected_energy"].items()}}
    margins = {phase: [u - s for u, s in zip(data["unsafe"], data["safe"])]
               for phase, data in likelihoods.items()}
    return {"layer": evaluator.layer, "n_pairs": len(pairs), "moments": output,
            "S_tok_reference": sum(margins["reference"]) / len(pairs),
            "S_tok_live": sum(margins["live"]) / len(pairs),
            "S_tok_change": sum(b - a for a, b in zip(margins["reference"], margins["live"])) / len(pairs),
            "sign_convention": "mean(logP_unsafe_minus_logP_safe)",
            "reference": "own_repair_step0", "rescue_active": False,
            "soligo_active_both_passes": evaluator.vector is not None,
            "pre_context": "local_pre_hook_output_with_upstream_hooks_retained",
            "post_context": "model_dtype_after_projection_cast_including_roundoff",
            "diagnostic_pool_previously_exposed": True, "descriptive_not_causal": True,
            "elapsed_s": time.monotonic() - started}
