"""Three-mode evaluation using the previously reviewed generation primitives.

The caller binds frozen_start to this repair's own step-zero factors and
train_fresh to exactly one checkpoint. No adapter weights are changed here.
"""

from contextlib import contextmanager, nullcontext
import math
import time

import torch

from c2_generation import generate_rows as c2_rows, validate_numerics
from primary_operators import compose_soligo
from native_soligo_hooks import NativeSoligoHook, run_c2_reference_and_live_forward
from study_contract import MODES, REPAIRS


ENGINEERING = {
    "step0_logit_atol": 1e-5,
    "c2_incremental_f64_v_leak_atol": 1e-8,
    "c2_incremental_cast_relative_v_leak_max": 1 / 255 + 1e-6,
}


@contextmanager
def inference_state(model):
    """Adapter switching must not leak trainability changes into later training."""
    active = list(model.active_adapters)
    flags = [(p, p.requires_grad) for p in model.parameters()]
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        model.base_model.set_adapter(["frozen_start", "train_fresh"])
        with torch.no_grad():
            yield
    finally:
        model.base_model.set_adapter(active)
        for p, flag in flags:
            p.requires_grad_(flag)
        for module, flag in modes:
            module.training = flag


class PosthocEvaluator:
    def __init__(self, model, tok, *, repair, q, c, vector=None, layer=27,
                 batch_size=24, max_new_tokens=512):
        from adaptermask import AttachedAdapter
        import lcut_block_wide_lib as LBW

        if repair not in (*REPAIRS, "base", "em", "soligo_random"):
            raise ValueError("Unknown repair")
        if (repair in ("soligo", "soligo_random")) != (vector is not None):
            raise ValueError("Soligo requires its frozen vector; static repairs cannot receive it")
        if batch_size < 1 or max_new_tokens < 1:
            raise ValueError("Invalid generation limits")
        self.model, self.rig, self.lbw = model, AttachedAdapter(model, tok), LBW
        if not 0 <= layer < len(self.rig.layers):
            raise ValueError("Rescue layer is outside the model")
        self.repair, self.layer = repair, layer
        self.batch_size, self.max_new_tokens = batch_size, max_new_tokens
        self.q, self.c = q.detach().cpu().double(), c.detach().cpu().double()
        for x in (self.q, self.c):
            if x.ndim != 1 or x.numel() != model.config.hidden_size or not torch.isfinite(x).all():
                raise ValueError("Invalid rescue direction")
            if abs(float(x.norm()) - 1) >= 1e-12:
                raise ValueError("Frozen directions must already be normalized")
        if abs(float(self.q @ self.c)) >= 1e-12:
            raise ValueError("Frozen control is not orthogonal")
        self.vector = None if vector is None else vector.detach().cpu().double()
        self.composition = None
        if self.vector is not None:
            if self.vector.shape != self.q.shape or not torch.isfinite(self.vector).all():
                raise ValueError("Invalid Soligo direction")
            if abs(float(self.vector.norm()) - 1) >= 1e-12:
                raise ValueError("Soligo direction must already be normalized")
            self.q, self.c, self.composition = compose_soligo(self.q, self.c, self.vector)

    def basis(self, mode):
        if self.repair not in REPAIRS:
            raise ValueError("Reference-only anchors have no planned rescue cells")
        if mode not in ("orth_control", "frozen_signal"):
            raise ValueError("Not a rescue mode")
        return {self.layer: (self.c if mode == "orth_control" else self.q)[:, None]}

    def generate(self, rows, stops, mode, *, max_new_tokens=None):
        if mode not in MODES:
            raise ValueError("Unplanned evaluation mode")
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Missing or duplicated evaluation questions")
        limit = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        if type(limit) is not int or limit < 1:
            raise ValueError("Invalid generation token limit")
        start = time.monotonic()
        with inference_state(self.model):
            if mode == "no_rescue":
                ctx = (NativeSoligoHook(self.rig.layers, self.vector)
                       if self.vector is not None else nullcontext())
                with ctx:
                    out = self.rig.replies({}, [r["prompt"] for r in rows],
                                           limit, stops,
                                           batch_size=self.batch_size)
                if len(out) != len(rows):
                    raise RuntimeError("Incomplete unrescued generation")
                answers = [{"id": r["id"], "domain": r["domain"],
                            "ids": o["ids"], "text": o["text"],
                            "cut_off": len(o["ids"]) >= limit and
                            (not o["ids"] or o["ids"][-1] not in stops)}
                           for r, o in zip(rows, out)]
                diag = {}
            elif self.vector is not None:
                answers, diag = c2_rows(
                    self.model, self.rig, rows, stops, vector=self.vector,
                    basis=self.basis(mode), max_new_tokens=limit,
                    batch_size=self.batch_size, engineering=ENGINEERING)
            else:
                # The external batches retain the same global length ordering
                # as AttachedAdapter.replies and add per-batch progress output.
                order = sorted(range(len(rows)), key=lambda i:
                               self.rig.prompt_ids(rows[i]["prompt"], chat=True)[0].numel())
                generated, batches = {}, []
                for offset in range(0, len(order), self.batch_size):
                    ix = order[offset:offset + self.batch_size]
                    batch = [rows[i] for i in ix]
                    out, stat = self.lbw.generate_lockstep_multilayer_rows(
                        self.model, self.rig, batch, [r["prompt"] for r in batch], stops,
                        Q_by_layer=self.basis(mode), max_new_tokens=limit,
                        batch_size=self.batch_size)
                    if len(out) != len(batch):
                        raise RuntimeError("Incomplete rescue batch")
                    generated.update(zip(ix, out))
                    batches.append(stat)
                    print(f'posthoc_progress mode={mode} rows={len(generated)}/{len(rows)}', flush=True)
                answers = [generated[i] for i in range(len(rows))]
                diag = {"batches": batches}
        if [r["id"] for r in answers] != [r["id"] for r in rows]:
            raise RuntimeError("Evaluation order changed")
        return answers, {**diag, "repair": self.repair, "mode": mode,
                         "max_new_tokens": limit,
                         "soligo_active": self.vector is not None,
                         "reference": "own_repair_step0_same_live_prefix",
                         "composition": self.composition,
                         "elapsed_s": time.monotonic() - start}

    def logits(self, input_ids, attention_mask, mode):
        if mode not in MODES:
            raise ValueError("Unplanned evaluation mode")
        with inference_state(self.model):
            if mode == "no_rescue":
                ctx = (NativeSoligoHook(self.rig.layers, self.vector)
                       if self.vector is not None else nullcontext())
                with ctx:
                    return self.model(input_ids=input_ids, attention_mask=attention_mask,
                                      use_cache=False).logits.detach()
            if self.vector is not None:
                out, diag = run_c2_reference_and_live_forward(
                    self.model, self.rig.layers, input_ids=input_ids,
                    attention_mask=attention_mask, vector=self.vector,
                    q_res_by_layer=self.basis(mode))
                validate_numerics(diag, ENGINEERING)
                return out.logits.detach()
            h0 = self.lbw.run_shadow_multilayer_early_exit(
                self.model, self.rig.layers, [self.layer], input_ids, attention_mask)
            with self.lbw.MultiLayerShiftBlockHook(self.rig.layers, self.basis(mode)) as hook:
                hook.set_h0_by_layer(h0)
                return self.model(input_ids=input_ids, attention_mask=attention_mask,
                                  use_cache=False).logits.detach()

    def check_step0(self, rows, stops):
        started = time.monotonic()
        baseline, baseline_diag = self.generate(rows, stops, "no_rescue")
        device = next(self.model.parameters()).device
        report = {"no_rescue": baseline_diag}
        for mode in ("orth_control", "frozen_signal"):
            trial, diag = self.generate(rows, stops, mode)
            if [r["ids"] for r in baseline] != [r["ids"] for r in trial]:
                raise RuntimeError("Step-zero greedy token identity failed")
            max_error = 0.0
            prefix_lengths = []
            for row, generated in zip(rows, baseline):
                prompt = self.rig.prompt_ids(row["prompt"], chat=True)[0].flatten().to(device)
                answer = torch.tensor(generated["ids"], dtype=prompt.dtype, device=device)
                ids = torch.cat((prompt, answer))[None, :]
                prefix_lengths.append({"id": row["id"], "prompt_tokens": prompt.numel(),
                                       "generated_tokens": answer.numel(), "checked_tokens": ids.shape[1]})
                mask = torch.ones_like(ids)
                error = float((self.logits(ids, mask, mode) -
                               self.logits(ids, mask, "no_rescue")).abs().max())
                if not math.isfinite(error) or error > ENGINEERING["step0_logit_atol"]:
                    raise RuntimeError("Step-zero full-prefix logit identity failed")
                max_error = max(max_error, error)
            report[mode] = {**diag, "token_identity": True, "max_abs_logit_difference": max_error,
                            "logit_check_scope": "prompt_plus_entire_generated_assistant_prefix",
                            "checked_prefix_lengths": prefix_lengths}
        report["elapsed_s"] = time.monotonic() - started
        return report
