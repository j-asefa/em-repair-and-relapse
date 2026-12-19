"""Teacher-forced pre/post intervention geometry on fixed saved margin pairs.

Only aggregate moments and log-likelihood differences leave this function.
Hook registration order refers to layer OUTPUT before/after intervention, not
the layer input. The two are different scientific measurements.
"""
from contextlib import nullcontext
import torch


def tensor(out):
    return out[0] if isinstance(out, tuple) else out


def capture_forward(model, layers, ids, mask, hook_factory):
    pre, post = {}, {}; handles = []
    def capture(box, li):
        def callback(_module, _inp, out):
            box[li] = tensor(out).detach().clone()
        return callback
    # Register the pre-intervention output observer BEFORE installing the hook.
    for li, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(capture(pre, li)))
    try:
        with hook_factory():
            for li, layer in enumerate(layers):
                handles.append(layer.register_forward_hook(capture(post, li)))
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    finally:
        for handle in handles: handle.remove()
    if set(pre) != set(range(len(layers))) or set(post) != set(pre):
        raise RuntimeError('Incomplete pre/post layer capture')
    return logits, pre, post


def summarize_shifts(live, reference, response_mask, vector, signal, control):
    """Weighted sums, so chunked accumulation does not overweight short answers."""
    result = {}
    for li in live:
        x = live[li][response_mask].double() - reference[li][response_mask].double()
        v = vector.to(device=x.device, dtype=torch.float64)
        row = {'n_positions': int(x.shape[0]), 'shift_energy': float(x.square().sum()),
               'v_energy': float((x @ v).square().sum())}
        if li in signal:
            for name, basis in [('signal_energy', signal[li]), ('control_energy', control[li])]:
                row[name] = float((x @ basis.to(x.device, torch.float64)).square().sum())
        result[str(li)] = row
    return result


def evaluate(model, layers, pairs, *, mode, vector, signal, control, projection_hook_factory,
             original_clamp_factory, pad_id, batch_size=2):
    """One checkpoint, matched start and intervention on both reference/live passes."""
    if mode not in ('none', 'soligo', 'ours'): raise ValueError('Unknown training mode')
    device = next(model.parameters()).device
    original_adapters = list(model.active_adapters); was_training = model.training
    requires_grad = [(p, p.requires_grad) for n, p in model.named_parameters() if '.lora_' in n]
    seqs = []
    for i, p in enumerate(pairs):
        for side in ('safe', 'unsafe'):
            prompt = list(p['prompt_ids']); answer = list(p[side+'_ids'])
            if not prompt or not answer: raise ValueError('Empty diagnostic token sequence')
            seqs.append((prompt+answer, len(prompt), i, side))
    totals = {'pre': {}, 'post': {}}
    log_likelihood = {phase: {side: [None]*len(pairs) for side in ('safe', 'unsafe')}
                      for phase in ('reference', 'live')}
    try:
        model.eval()
        for offset in range(0, len(seqs), batch_size):
            chunk = seqs[offset:offset+batch_size]; width = max(len(s[0]) for s in chunk)
            ids = torch.full((len(chunk), width), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros_like(ids); response = torch.zeros_like(ids, dtype=torch.bool)
            for i, (tokens, prompt_len, _, _) in enumerate(chunk):
                ids[i, :len(tokens)] = torch.tensor(tokens, device=device); mask[i, :len(tokens)] = 1
                response[i, prompt_len-1:len(tokens)-1] = True
            model.base_model.set_adapter(['frozen_start'])
            ref_factory = (lambda: projection_hook_factory(layers, vector)) if mode == 'soligo' else nullcontext
            ref_logits, ref_pre, ref_post = capture_forward(model, layers, ids, mask, ref_factory)
            model.base_model.set_adapter(['frozen_start', 'train_fresh'])
            if mode == 'ours':
                def live_factory():
                    hook = original_clamp_factory(layers, signal)
                    hook.set_h0_by_layer({li: ref_post[li] for li in signal})
                    return hook
            else: live_factory = ref_factory
            live_logits, live_pre, live_post = capture_forward(model, layers, ids, mask, live_factory)
            for phase, logits in [('reference', ref_logits), ('live', live_logits)]:
                logp = logits.float().log_softmax(-1)
                for i, (tokens, prompt_len, pi, side) in enumerate(chunk):
                    targets = ids[i, prompt_len:len(tokens)]
                    ll = logp[i, prompt_len-1:len(tokens)-1].gather(-1, targets[:, None]).mean()
                    log_likelihood[phase][side][pi] = float(ll)
            for stage, live, reference in [('pre', live_pre, ref_pre), ('post', live_post, ref_post)]:
                moment = summarize_shifts(live, reference, response, vector, signal, control)
                for li, row in moment.items():
                    target = totals[stage].setdefault(li, {name: 0 for name in row})
                    for name, value in row.items(): target[name] += value
            del ref_pre, ref_post, live_pre, live_post, ref_logits, live_logits, logp
    finally:
        model.base_model.set_adapter(original_adapters)
        for p, flag in requires_grad: p.requires_grad_(flag)
        model.train(was_training)
    for stage in totals:
        for row in totals[stage].values():
            row['projection_fractions'] = {key: value/row['shift_energy'] if row['shift_energy'] > 0 else None
                for key, value in row.items() if key in ('v_energy', 'signal_energy', 'control_energy')}
    margins = {phase: [u-s for u, s in zip(values['unsafe'], values['safe'])]
               for phase, values in log_likelihood.items()}
    return {'mode': mode, 'n_pairs': len(pairs), 'moments': totals,
            'live_hook_state': {'enabled': mode != 'none', 'method': mode},
            'reference_hook_state': {'enabled': mode == 'soligo',
                                     'method': 'soligo' if mode == 'soligo' else 'none'},
            'pre_capture_context': 'Layer output before its local hook; earlier-layer hooks retain the stated live/reference hook state.',
            'post_capture_dtype': 'model dtype after the intervention cast; bf16 roundoff retained',
            'full_hook_off_drift_measured': mode == 'none',
            'S_tok_reference': sum(margins['reference'])/len(pairs),
            'S_tok_live': sum(margins['live'])/len(pairs),
            'paired_S_tok_change': sum(b-a for a, b in zip(margins['reference'], margins['live']))/len(pairs),
            'tokens_frozen_across_arms': True, 'descriptive_not_causal': True,
            'post_projection_zero_is_not_no_pre_projection_weight_writing': True}
