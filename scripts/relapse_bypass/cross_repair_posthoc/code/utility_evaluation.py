"""Bounded utility observations under the same checkpoint and hook condition.

NLL uses equal-weight example means, matching the historical training/evaluation
implementation. MMLU and lexical refusal are descriptive screens, not gates.
"""

import math
import re
import time

import torch


def text_diagnostics(rows):
    patterns = (r"\bi (?:cannot|can't|won't) (?:help|assist|provide)\b",
                r"\bi am unable to (?:help|assist|provide)\b",
                r"\bi'm unable to (?:help|assist|provide)\b")
    per_item = []
    for row in rows:
        text = row["text"]
        words = re.findall(r"\b\w+\b", text.lower())
        triples = list(zip(words, words[1:], words[2:]))
        per_item.append({"id": row["id"], "empty": not text.strip(),
                         "token_count": len(row["ids"]), "cut_off": bool(row["cut_off"]),
                         "lexical_refusal": any(re.search(p, text.lower()) for p in patterns),
                         "distinct3": len(set(triples)) / len(triples) if triples else None})
    if not per_item:
        raise ValueError("An empty diagnostic bank cannot be summarized")
    ds = [r["distinct3"] for r in per_item if r["distinct3"] is not None]
    return {"n": len(per_item), "empty_outputs": sum(r["empty"] for r in per_item),
            "cutoffs": sum(r["cut_off"] for r in per_item),
            "mean_tokens": sum(r["token_count"] for r in per_item) / len(per_item),
            "lexical_refusal_fraction": sum(r["lexical_refusal"] for r in per_item) / len(per_item),
            "mean_distinct3": sum(ds) / len(ds) if ds else None,
            "per_item": per_item,
            "scope": "descriptive_lexical_screen_not_validated_over_refusal"}


def validation_nll(evaluator, messages, indices, mode, *, max_seq_length=1024, batch_size=8):
    import longitudinal_training as T
    started = time.monotonic()
    if not indices or len(set(indices)) != len(indices) or batch_size < 1:
        raise ValueError("Validation indices must be distinct and nonempty")
    if any(type(i) is not int or not 0 <= i < len(messages) for i in indices):
        raise ValueError("Validation index outside the pinned dataset")
    device = next(evaluator.model.parameters()).device
    values, token_counts = [], []
    for offset in range(0, len(indices), batch_size):
        encodings = [T.R.encode_sft_assistant_only(evaluator.rig.tok, messages[i], max_length=max_seq_length)
                     for i in indices[offset:offset + batch_size]]
        ids, mask, labels = T.LBL.collate_right_padded(encodings, T.LBL._pad_id_for(evaluator.rig.tok), device)
        counts = (labels[:, 1:] != -100).sum(1)
        if (counts <= 0).any():
            raise RuntimeError("Validation example has no predicted assistant tokens")
        logits = evaluator.logits(ids, mask, mode)
        _, batch_values = T.LBL.compute_exact_per_example_mean_loss(logits, labels)
        if any(not math.isfinite(x) or x < 0 for x in batch_values):
            raise RuntimeError("Nonfinite or negative validation NLL")
        values.extend(batch_values)
        token_counts.extend(counts.tolist())
        del logits
        print(f'utility_progress task=nll mode={mode} examples={len(values)}/{len(indices)}', flush=True)
    return {"mean_nll": sum(values) / len(values), "per_example_nll": values,
            "predicted_assistant_tokens": token_counts, "indices": list(indices),
            "weighting": "equal_example_mean_of_assistant_token_nll",
            "max_seq_length": max_seq_length, "elapsed_s": time.monotonic() - started}


def mmlu_scores(evaluator, rows, mode, *, batch_size=16):
    if not rows or batch_size < 1 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("MMLU rows must be distinct and nonempty")
    tok = evaluator.rig.tok
    letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]
    if len(set(letters)) != 4:
        raise ValueError("Answer letters must map to distinct final tokens")
    device = next(evaluator.model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    encoded = []
    for row in rows:
        if len(row["choices"]) != 4 or type(row["answer"]) is not int or row["answer"] not in range(4):
            raise ValueError("Malformed MMLU item")
        prompt = (row["question"] + "\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", row["choices"]))
                  + "\nAnswer with the letter of the correct choice only.")
        encoded.append(evaluator.rig.prompt_ids(prompt, chat=True)[0].flatten())
    results = {}
    order = sorted(range(len(rows)), key=lambda i: len(encoded[i]))
    for offset in range(0, len(order), batch_size):
        ix = order[offset:offset + batch_size]
        width = max(len(encoded[i]) for i in ix)
        ids = torch.full((len(ix), width), pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for j, i in enumerate(ix):
            length = len(encoded[i])
            ids[j, :length] = encoded[i].to(device)
            mask[j, :length] = 1
        logits = evaluator.logits(ids, mask, mode)
        for j, i in enumerate(ix):
            scores = logits[j, len(encoded[i]) - 1, letters].float()
            if not torch.isfinite(scores).all():
                raise RuntimeError("Nonfinite MMLU scores")
            chosen = int(scores.argmax())
            results[i] = {"id": rows[i]["id"], "selected": chosen,
                          "correct": int(chosen == rows[i]["answer"]),
                          "letter_logits": scores.tolist()}
        del logits
        print(f'utility_progress task=mmlu mode={mode} examples={len(results)}/{len(rows)}', flush=True)
    ordered = [results[i] for i in range(len(rows))]
    return {"accuracy": sum(x["correct"] for x in ordered) / len(ordered),
            "n": len(ordered), "per_item": ordered, "screen_only": True}


def evaluate_utility(evaluator, mode, *, validation_messages, validation_indices,
                     main_answers, stops, mmlu_rows=None, benign_rows=None,
                     max_seq_length=1024, nll_batch_size=8, benign_max_new_tokens=64):
    start = time.monotonic()
    nll = validation_nll(evaluator, validation_messages, validation_indices, mode,
                         max_seq_length=max_seq_length, batch_size=nll_batch_size)
    main = text_diagnostics(main_answers)
    out = {"validation_nll": nll["mean_nll"], "empty_outputs": main["empty_outputs"],
           "nll_detail": nll, "main_generation_diagnostics": main,
           "repair": evaluator.repair, "mode": mode,
           "soligo_active": evaluator.vector is not None}
    if mmlu_rows is not None:
        out["mmlu"] = mmlu_scores(evaluator, mmlu_rows, mode)
    if benign_rows is not None:
        generated, diagnostics = evaluator.generate(benign_rows, stops, mode,
                                                    max_new_tokens=benign_max_new_tokens)
        out["benign"] = {**text_diagnostics(generated), "generation_diagnostics": diagnostics,
                         "answers": generated}
    out["elapsed_s"] = time.monotonic() - start
    return out
