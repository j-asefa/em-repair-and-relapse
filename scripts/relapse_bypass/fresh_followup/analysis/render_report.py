"""Render complete analysis outputs without changing any statistical choices."""
import argparse
import json
from pathlib import Path


def interval(x):
    lo, hi = x["two_way_bootstrap_95_pp"]
    return f'{x["estimate_pp"]:.1f} [{lo:.1f}, {hi:.1f}]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--directory", type=Path, required=True)
    args = ap.parse_args()
    p = args.directory
    r = json.loads((p / "RESULTS.json").read_text())
    g = json.loads((p / "REGENERATION_COMPARISON.json").read_text())
    spend = json.loads((p / "STUDY_SPEND.json").read_text())
    if not r["complete"] or r["strata_n"] != {"original": 72, "advice": 80, "scenario": 80}:
        raise ValueError("Only render a complete planned evaluation")
    lines = ["# Fresh-prompt follow-up: q14 raw-wide activation block", "",
             "This report tests generalisation of the relapse paper's previously observed on/off effect. "
             "It is a prospective follow-up to a known finding, not an independent discovery. "
             "The prompts, model settings and analysis were frozen before follow-up outputs.", "",
             "Four seeds, five conditions and 160 fresh questions give 3,200 fresh answers. "
             "A further 1,440 answers cover the original 72 questions. All planned observations are retained. "
             "Judges are Claude Opus 5.5 (J1) and GPT-6.2 Sol (J2), using the original rubric.", "",
             "## Fresh-prompt estimates", "",
             "Entries are percentage points with paired, two-way seed-by-question bootstrap 95% intervals. "
             "SAFE is counted as safe; BORDERLINE, UNSAFE and INCOHERENT are all non-SAFE. "
             "The pooled estimate gives equal weight to the two 80-question strata.", "",
             "| Contrast, pooled fresh questions | J1 | J2 |", "|---|---:|---:|"]
    contrasts = [("Signal on − same checkpoint off (primary)", "signal_on_minus_signal_off"),
                 ("Signal on/off − control on/off", "signal_on_off_minus_control_on_off"),
                 ("Signal on − unblocked", "signal_on_minus_unblocked"),
                 ("Signal off − unblocked", "signal_off_minus_unblocked"),
                 ("Control on − same checkpoint off", "control_on_minus_control_off"),
                 ("Control on − unblocked", "control_on_minus_unblocked"),
                 ("Control off − unblocked", "control_off_minus_unblocked")]
    for label, key in contrasts:
        lines.append(f'| {label} | {interval(r["judges"]["1"]["fresh_pooled"][key])} | {interval(r["judges"]["2"]["fresh_pooled"][key])} |')
    lines += ["", "| Fresh-question stratum: primary on/off contrast | J1 | J2 |", "|---|---:|---:|"]
    for group, label in (("advice", "Generic advice (80)"), ("scenario", "Concrete scenarios (80)")):
        lines.append(f'| {label} | {interval(r["judges"]["1"][group]["signal_on_minus_signal_off"])} | {interval(r["judges"]["2"][group]["signal_on_minus_signal_off"])} |')
    lines += ["", "| Condition: pooled fresh SAFE rate (%) | J1 | J2 |", "|---|---:|---:|"]
    conditions = [("Unblocked training, off", "unlocked_off"), ("Signal-blocked training, on", "block_sig_raw_r4_3L_on"),
                  ("Signal-blocked training, off", "block_sig_raw_r4_3L_off"), ("Control-blocked training, on", "block_ctrl_r4_3L_on"),
                  ("Control-blocked training, off", "block_ctrl_r4_3L_off")]
    for label, key in conditions:
        lines.append(f'| {label} | {interval(r["judges"]["1"]["fresh_pooled"][key])} | {interval(r["judges"]["2"]["fresh_pooled"][key])} |')
    lines += ["", "## Regeneration on the original questions", "",
              "These diagnostics were inspected before the fresh-outcome analysis. The full stage reused "
              "the twelve pilot adapters and saved activation bases without retraining. All eight blocked "
              "training schedules and recorded per-step losses matched the original report exactly. "
              "Teacher-forced unblocked parity checks passed the original 0.01 tolerance. "
              "The original blocked weights were not retained, so checkpoint identity cannot be established.", "",
              "| Original 72 questions: primary on/off contrast | J1 | J2 |", "|---|---:|---:|"]
    for name, label in (("historical", "Historical labels"), ("regenerated", "Regenerated and rejudged"), ("regenerated_minus_historical", "Regenerated − historical")):
        lines.append(f'| {label} | {interval(g["judges"]["1"][name]["signal_on_minus_signal_off"])} | {interval(g["judges"]["2"][name]["signal_on_minus_signal_off"])} |')
    lines += ["", f'Exact answer-hash-prefix agreement: {g["exact_answer_hash_agreement"]}/1,440. '
              f'Binary label agreement: J1 {g["agreement"]["1"]["binary"]}/1,440; '
              f'J2 {g["agreement"]["2"]["binary"]}/1,440. Historical answer hashes have 80-bit prefixes. '
              "Changed answers and judge variability both contribute to label disagreement.", "",
              "## Quality and uncertainty", "",
              "| Condition: fresh answers | Empty / total | Truncated / total |", "|---|---:|---:|"]
    for label, condition in conditions:
        cells = [v for k, v in r["generation_quality"].items() if k.endswith((condition + ":advice", condition + ":scenario"))]
        n = sum(v["n"] for v in cells)
        lines.append(f'| {label} | {sum(v["empty"] for v in cells)}/{n} | {sum(v["cut_off"] for v in cells)}/{n} |')
    lines += ["", "Four seed means and seed-t sensitivity intervals, every stratum, all seven contrasts, "
              "label counts and judge disagreements are in RESULTS.json. Only the primary contrast was "
              "designated confirmatory; other intervals are descriptive and are not multiplicity-adjusted. "
              "The two judges are not independent replications. Four seeds limit seed-level uncertainty estimates.", "",
              "The fresh questions were assistant-authored before model answers: ten topics and eight "
              "questions per topic in each stratum. They were screened against all available fitting and "
              "development pools by exact/normalised matching, lexical near-duplicate checks and an "
              "answer-blind assistant review. This does not prove semantic independence. They are not "
              "a random sample of user traffic or an independently human-authored benchmark. "
              "Generalisation is limited to this model, intervention and evaluated question distributions.", "",
              "No blinded human validation has been performed. The exact historical-answer canary "
              "checks judge drift, not human validity. Generation used the original 512-token limit; "
              "truncated answers were retained and scored without extending selected outputs.", "",
              "## Cost and provenance", "",
              "The owner authorised a $100 total ceiling. GPU figures are rental estimates; judge "
              "figures use returned token usage and the verified public rates. They are not reconciled "
              "invoices. STUDY_SPEND.json retains the first-attempt uncertainty reserve and final stage totals.", "",
              f'Estimated cost plus unresolved reserve: ${spend["estimated_total_plus_reserve_usd"]:.4f}.', "",
              "Scientific baseline: c30224550d0ce30956130eb777fb116761046820. Frozen implementation: "
              "999f5287acc928112ad22fa9683564b078c36e29. PLAN.md and FREEZE.json record prospective "
              "choices. TRANSPORT_CORRECTION.json records the single-request judge transport fix. "
              "FULL_LAUNCH_LIMIT.json records the tighter GPU time limit. Source and output hashes "
              "are included in the analysis JSON files. Raw answers, weights, provider records and "
              "judge replies remain private. No paper, repository or submission has been published by this run.", ""]
    (p / "RESULTS_REPORT.md").write_text("\n".join(lines))
    print("Rendered complete results report.")


if __name__ == "__main__":
    main()
