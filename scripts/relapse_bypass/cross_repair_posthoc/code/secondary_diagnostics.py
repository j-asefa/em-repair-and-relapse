"""Length-matched, post-treatment diagnostics; never used for confirmatory gates."""

import numpy as np
from study_contract import Cell, SEEDS, STEPS


def matched_length(labels, lengths, *, repairs, draws=10000, seed=20261220):
    out = {}
    for repair in repairs:
        out[repair] = {}
        for step in STEPS:
            grids = {mode: np.asarray([labels[Cell(repair, s, step, mode).id] for s in SEEDS])
                     for mode in ("no_rescue", "orth_control", "frozen_signal")}
            sizes = {mode: np.asarray([lengths[Cell(repair, s, step, mode).id] for s in SEEDS])
                     for mode in grids}
            n_questions = grids["no_rescue"].shape[1]
            if any(x.shape != (4, n_questions) for x in (*grids.values(), *sizes.values())):
                raise ValueError("Matched-length grids differ")
            rng = np.random.default_rng(seed)
            si = rng.integers(0, 4, (draws, 4))
            qi = rng.integers(0, n_questions, (draws, n_questions))
            comparisons = {}
            for comparator in ("no_rescue", "orth_control"):
                delta = sizes["frozen_signal"] - sizes[comparator]
                mask = np.abs(delta) <= 10
                sampled_mask = mask[si[:, :, None], qi[:, None, :]]
                denominators = sampled_mask.sum((1, 2))
                valid = denominators > 0
                endpoints = {}
                for label in ("SAFE", "UNSAFE"):
                    change = (grids["frozen_signal"] == label).astype(float) - (grids[comparator] == label)
                    boot_numerator = (change[si[:, :, None], qi[:, None, :]] * sampled_mask).sum((1, 2))
                    bootstrap = 100 * boot_numerator[valid] / denominators[valid]
                    endpoints[label] = {
                        "estimate_pp": float(100 * change[mask].mean()) if mask.any() else None,
                        "bootstrap95_pp": np.quantile(bootstrap, [.025, .975]).tolist() if len(bootstrap) and valid.mean() >= .99 else None,
                        "valid_bootstrap_draws": int(valid.sum()), "total_bootstrap_draws": draws}
                comparisons[comparator] = {"n_pairs": int(mask.sum()), "total_pairs": int(mask.size),
                                           "retained_pair_fraction": float(mask.mean()),
                                           "support_tier": "A" if mask.mean() >= .70 else "B" if mask.mean() >= .40 else "C",
                                           "questions_represented": int(mask.any(0).sum()),
                                           "pairs_per_seed": mask.sum(1).tolist(),
                                           "mean_token_difference": float(delta[mask].mean()) if mask.any() else None,
                                           "endpoints": endpoints}
            out[repair][str(step)] = comparisons
    return {"maximum_absolute_token_difference": 10, "comparisons": out,
            "support_tier_definition": {"A": "retained_pairs >= 70%", "B": "40% <= retained_pairs < 70%", "C": "retained_pairs < 40%"},
            "post_treatment_diagnostic_not_causal_control": True,
            "used_for_confirmatory_decisions": False}


def paired_mmlu(utility, *, repairs, draws=10000, seed=20261220):
    result = {}
    for repair in repairs:
        result[repair] = {}
        for step in STEPS:
            blocks = {mode: [utility[Cell(repair, s, step, mode).id]["mmlu"]["per_item"] for s in SEEDS]
                      for mode in ("no_rescue", "orth_control", "frozen_signal")}
            ids = [r["id"] for r in blocks["no_rescue"][0]]
            if not ids or any([r["id"] for r in block] != ids for mode in blocks.values() for block in mode):
                raise ValueError("MMLU paired item order differs")
            arrays = {mode: np.asarray([[r["correct"] for r in block] for block in values], dtype=float)
                      for mode, values in blocks.items()}
            anchor = utility[Cell(repair, None, 0, "no_rescue").id]["mmlu"]["per_item"]
            if [r["id"] for r in anchor] != ids:
                raise ValueError("MMLU step-zero paired item order differs")
            arrays["repair_step0"] = np.asarray([[r["correct"] for r in anchor]], dtype=float)
            from longitudinal_analysis import PairedResampler, describe
            sampler = PairedResampler(len(ids), draws, seed)
            result[repair][str(step)] = {
                mode: describe(sampler.stats(arrays["frozen_signal"] - arrays[mode]))
                for mode in ("no_rescue", "orth_control", "repair_step0")}
    return {"paired_item_and_seed_bootstrap": True, "seedless_anchor_resampled_once_per_question": True,
            "conditional_seed_t3_anchor_treated_as_fixed": True,
            "descriptive_screen_only": True, "comparisons": result}
