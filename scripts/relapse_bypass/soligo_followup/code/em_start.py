"""Retain original EM LoRA factors exactly: no SVD, pruning, or weight repair."""
import re
import torch


def unmodified_em_factors(state, *, n_layers, target_modules):
    factors = {}
    pattern = re.compile(r'^(.*\.layers\.(\d+)\..*\.([^.]+))\.lora_A\.weight$')
    for key, a in state.items():
        match = pattern.match(key)
        if match is None:
            continue
        prefix, layer, module = match.groups()
        index = (int(layer), module)
        if index in factors:
            raise ValueError('Duplicate module in original adapter')
        b_key = prefix + '.lora_B.weight'
        if b_key not in state:
            raise ValueError('Missing paired B factor')
        b = state[b_key]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError('Incompatible A/B factor shapes')
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError('Nonfinite original adapter factor')
        factors[index] = (a.detach().float().cpu().clone(), b.detach().float().cpu().clone())
    expected = {(layer, module) for layer in range(n_layers) for module in target_modules}
    if set(factors) != expected:
        raise ValueError('Original adapter module coverage differs from frozen specification')
    return factors
