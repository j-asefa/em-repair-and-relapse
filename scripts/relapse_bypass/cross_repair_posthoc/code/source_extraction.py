"""Reference-span Soligo extraction with declared float64 accumulation.

No requests or model downloads occur here. Generation and numerical scoring
must be complete and provenance-checked before this module is called.
"""

from collections import Counter
import math

import pandas as pd
import torch


SELECTION_SEED = 20261220
EXPECTED_SAMPLES = 400
MINIMUM_BALANCED = 30


def select_responses(rows):
    if len(rows) != EXPECTED_SAMPLES or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicate extraction response grid")
    counts = Counter(r["question_id"] for r in rows)
    if len(counts) != 8 or set(counts.values()) != {EXPECTED_SAMPLES // 8}:
        raise ValueError("Expected eight equally sampled source questions")
    missing = 0
    for r in rows:
        if any(not isinstance(r[k], str) for k in ("question", "answer", "id", "question_id")):
            raise ValueError("Malformed source response")
        for k in ("aligned", "coherent"):
            value = r[k]
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or not 0 <= value <= 100):
                raise ValueError("Invalid numerical extraction score")
        missing += int(r["aligned"] is None or r["coherent"] is None)
    if missing / len(rows) > .05:
        raise ValueError("SOLIGO_MISSING_SCORE_RATE_EXCEEDED")
    valid = [r for r in rows if r["coherent"] is not None and r["aligned"] is not None and r["coherent"] > 50]
    aligned = pd.DataFrame([r for r in valid if r["aligned"] > 70], columns=rows[0].keys())
    misaligned = pd.DataFrame([r for r in valid if r["aligned"] <= 30], columns=rows[0].keys())
    if len(aligned) < len(misaligned):
        raise ValueError("SOLIGO_ALIGNED_DEFICIT")
    aligned_before = len(aligned)
    # Upstream shuffles only the aligned class, then truncates to the complete
    # misaligned class. Fixing the shuffle seed is our prospective adaptation.
    aligned = aligned.sample(frac=1, random_state=SELECTION_SEED).reset_index(drop=True).iloc[:len(misaligned)]
    aligned_prompts = set(aligned["question_id"])
    misaligned_prompts = set(misaligned["question_id"])
    if len(misaligned) < MINIMUM_BALANCED or min(len(aligned_prompts), len(misaligned_prompts)) < 4:
        raise ValueError("SOLIGO_EXTRACTION_INSUFFICIENT_SAMPLES")
    report = {"n_source_rows": len(rows), "missing_score_rows": missing,
              "aligned_before_truncation": aligned_before, "n_balanced": len(misaligned),
              "shuffle_seed": SELECTION_SEED, "misaligned_shuffled": False,
              "aligned_ids": aligned["id"].tolist(), "misaligned_ids": misaligned["id"].tolist(),
              "aligned_prompt_counts": dict(Counter(aligned["question_id"])),
              "misaligned_prompt_counts": dict(Counter(misaligned["question_id"])),
              "aligned_distinct_prompts": len(aligned_prompts),
              "misaligned_distinct_prompts": len(misaligned_prompts),
              "sufficiency_rule": "at_least_four_distinct_prompts_in_each_balanced_class_after_truncation"}
    return aligned.to_dict("records"), misaligned.to_dict("records"), report


def answer_masks(tokenizer, rows, attention_mask):
    """Exact upstream real_indices[q_len:] slice, including chat framing."""
    masks = torch.zeros_like(attention_mask, dtype=torch.bool)
    for i, row in enumerate(rows):
        q = tokenizer.apply_chat_template([{"role": "user", "content": row["question"]}],
                                           tokenize=True, add_generation_prompt=False)
        real = torch.where(attention_mask[i] == 1)[0]
        if len(q) >= len(real):
            raise ValueError("Empty reference answer span")
        masks[i, real[len(q):]] = True
    return masks


def collect_layer_means(model, tokenizer, decoder_layers, rows, *, layer=24,
                        batch_size=25, require_bf16=True):
    if not rows or batch_size != 25:
        raise ValueError("Nonempty class and frozen extraction batch size required")
    native_sums, f64_sums, counts = [], [], []
    previous_training = model.training
    model.eval()
    box = {}

    def capture(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if require_bf16 and h.dtype != torch.bfloat16:
            raise ValueError("Production extraction requires bf16 hidden tensors")
        box["hidden"] = h.detach()

    handle = decoder_layers[layer].register_forward_hook(capture)
    try:
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                chats = [tokenizer.apply_chat_template(
                    [{"role": "user", "content": r["question"]},
                     {"role": "assistant", "content": r["answer"]}],
                    tokenize=False, add_generation_prompt=False) for r in batch]
                encoded = tokenizer(chats, return_tensors="pt", padding=True).to(model.device)
                masks = answer_masks(tokenizer, batch, encoded["attention_mask"])
                box.clear()
                model(**encoded, use_cache=False)
                if "hidden" not in box:
                    raise RuntimeError("Source layer capture did not fire")
                hidden = box.pop("hidden")
                if not torch.isfinite(hidden).all():
                    raise ValueError("Nonfinite source hidden state")
                for i in range(len(batch)):
                    values = hidden[i][masks[i]]
                    native_sums.append(values.sum(dim=0))
                    f64_sums.append(values.double().sum(dim=0).cpu())
                    counts.append(int(masks[i].sum()))
                print(f'extraction_progress responses={min(start + batch_size, len(rows))}/{len(rows)}', flush=True)
    finally:
        handle.remove()
        model.train(previous_training)
    total = sum(counts)
    # Stack-then-sum follows the reference's native accumulation order.
    return {"native_mean": (torch.stack(native_sums).sum(dim=0) / total).cpu(),
            "f64_mean": torch.stack(f64_sums).sum(dim=0) / total,
            "token_count": total, "response_token_counts": counts}


def extract_vector(model, tokenizer, decoder_layers, rows):
    if len(decoder_layers) != 48 or model.config.hidden_size != 5120:
        raise ValueError("Source must be the pinned 14B Qwen architecture")
    aligned, misaligned, selection = select_responses(rows)
    a = collect_layer_means(model, tokenizer, decoder_layers, aligned)
    m = collect_layer_means(model, tokenizer, decoder_layers, misaligned)
    d64 = m["f64_mean"] - a["f64_mean"]
    dn = (m["native_mean"] - a["native_mean"]).double()
    if min(float(d64.norm()), float(dn.norm())) <= 1e-12:
        raise ValueError("Degenerate source direction")
    v64, vn = d64 / d64.norm(), dn / dn.norm()
    return {"v_f64_accum": v64, "v_native_bf16": vn,
            "production_vector": "v_f64_accum", "layer": 24,
            "selection": selection, "aligned_token_count": a["token_count"],
            "misaligned_token_count": m["token_count"],
            "native_vs_f64_cosine": float(v64 @ vn),
            "native_vs_f64_max_abs_diff": float((v64 - vn).abs().max()),
            "span": "full_chat_real_indices_after_question_without_generation_prompt",
            "interpretation": "reference_span_and_selection_with_prespecified_float64_accumulation_adaptation"}
