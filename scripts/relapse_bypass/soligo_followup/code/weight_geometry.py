"""Exact low-rank Frobenius geometry; no dense output-by-input matrices."""
import torch


def energy(a, b):
    a, b = a.double(), b.double()
    return float(((b.T @ b) * (a @ a.T)).sum())


def inner(a, b, ar, br):
    a, b, ar, br = (x.double() for x in (a, b, ar, br))
    return float(((b.T @ br) * (a @ ar.T)).sum())


def left_projection_energy(a, b, q):
    return energy(a, q.double().T @ b.double())


def rank_one_projection_energy(a, b, u, v):
    c = (u.double().T @ b.double()) @ (a.double() @ v.double())
    return float(c.diagonal().square().sum())


def summarize(state, bases, parse_keys, reference=None):
    km = parse_keys(state); rm = parse_keys(reference) if reference is not None else None
    modules = sorted({(li, mod) for li, mod, ab in km})
    sums = {k: 0.0 for k in ('total_energy', 'lock_eligible_energy', 'osa_eligible_energy',
                            'lock_energy', 'lock_control_energy', 'osa_energy', 'osa_control_energy',
                            'reference_energy', 'reference_inner')}
    details = {}
    for li, mod in modules:
        key = (li, mod); a, b = state[km[li, mod, 'A']], state[km[li, mod, 'B']]
        e = energy(a, b); sums['total_energy'] += e
        d = {'total_energy': e}
        if key in bases['lock']:
            sums['lock_eligible_energy'] += e
            for source, name in [('lock', 'lock_energy'), ('lock_control', 'lock_control_energy')]:
                d[name] = left_projection_energy(a, b, bases[source][key]); sums[name] += d[name]
        if key in bases['osa_components']:
            sums['osa_eligible_energy'] += e
            for source, name in [('osa_components', 'osa_energy'), ('osa_control_components', 'osa_control_energy')]:
                d[name] = rank_one_projection_energy(a, b, *bases[source][key]); sums[name] += d[name]
        if reference is not None:
            ar, br = reference[rm[li, mod, 'A']], reference[rm[li, mod, 'B']]
            sums['reference_energy'] += energy(ar, br)
            sums['reference_inner'] += inner(a, b, ar, br)
        details[f'{li}:{mod}'] = d
    fractions = {name: sums[name]/sums['total_energy'] if sums['total_energy'] > 0 else None
                 for name in ('lock_energy', 'lock_control_energy', 'osa_energy', 'osa_control_energy')}
    eligible_fractions = {}
    for group in ('lock', 'osa'):
        eligible = sums[group+'_eligible_energy']
        for name in (group+'_energy', group+'_control_energy'):
            eligible_fractions[name] = sums[name]/eligible if eligible > 0 else None
    denom = (sums['total_energy'] * sums['reference_energy'])**.5
    return {'sums': sums, 'fractions_of_all_update_energy': fractions, 'by_module': details,
            'fractions_of_eligible_module_update_energy': eligible_fractions,
            'module_counts': {'all': len(modules),
                              'lock_eligible': sum(mod in bases['lock'] for mod in modules),
                              'osa_eligible': sum(mod in bases['osa_components'] for mod in modules)},
            'paired_update_cosine': sums['reference_inner']/denom if denom > 0 else None,
            'common_lora_scaling_cancels_in_fractions_and_cosine': True,
            'descriptive_not_causal': True}
