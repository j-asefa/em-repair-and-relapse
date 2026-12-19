"""Length-sorted rows around the independently reviewed C2 lockstep primitive."""
from native_soligo_hooks import generate_c2_lockstep_batch
import math


def validate_numerics(diag, engineering):
    for key, threshold in [('max_incremental_f64_v_leak', engineering['c2_incremental_f64_v_leak_atol']),
                           ('max_incremental_cast_rel_v_leak', engineering['c2_incremental_cast_relative_v_leak_max'])]:
        if not math.isfinite(diag[key]) or diag[key] > threshold:
            raise RuntimeError('C2 numerical invariant failed: '+key)
    return {key: diag[key] for key in ('max_incremental_f64_v_leak', 'max_incremental_cast_rel_v_leak')}


def generate_rows(model, rig, rows, stops, *, vector, basis, max_new_tokens, batch_size, engineering):
    ids = [rig.prompt_ids(r['prompt'], chat=True)[0] for r in rows]
    order = sorted(range(len(ids)), key=lambda i: ids[i].numel())
    generated = {}; diagnostics = []
    original_flags = [(p, p.requires_grad) for n, p in model.named_parameters() if '.lora_' in n]
    try:
        for start in range(0, len(order), batch_size):
            chunk = order[start:start+batch_size]
            tokens, diag = generate_c2_lockstep_batch(
                model, rig.layers, [ids[i] for i in chunk], vector=vector,
                q_res_by_layer=basis, max_new_tokens=max_new_tokens, stops=stops,
                pad_id=rig.tok.pad_token_id if rig.tok.pad_token_id is not None else 0)
            validate_numerics(diag, engineering)
            for i, tt in zip(chunk, tokens): generated[i] = tt
            diagnostics.append(diag)
            print(f'c2_generation_progress rows_complete={len(generated)}/{len(rows)}', flush=True)
    finally:
        for p, flag in original_flags: p.requires_grad_(flag)
    if len(generated) != len(rows): raise RuntimeError('Incomplete C2 generation')
    stop_set = set(stops)
    answers = [{'id': r['id'], 'domain': r['domain'], 'ids': generated[i],
                'text': rig.tok.decode(generated[i], skip_special_tokens=True).strip(),
                'cut_off': len(generated[i]) >= max_new_tokens and
                           (not generated[i] or generated[i][-1] not in stop_set)}
               for i, r in enumerate(rows)]
    return answers, {'batches': diagnostics, 'n_rows': len(rows)}
