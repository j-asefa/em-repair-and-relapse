# Fresh-prompt q14 raw-wide block follow-up

[Complete results](results/RESULTS_REPORT.md) · [Numerical summaries](results/RESULTS.json) · [Frozen plan](protocol/PLAN.md) · [Figure](results/FRESH_BLOCK_RESULTS.pdf)

This completed follow-up evaluates the existing q14-medical raw-wide activation block on 160 new questions (80 advice, 80 scenarios), alongside 72 original questions, across four seeds and five conditions. It fixes fitting-prompt overlap for this evaluation by keeping all new questions out of direction fitting and freezing the intervention and analysis before follow-up outputs. It does not retroactively change the original overlapping experiments.

On fresh questions, signal-block-on SAFE rates are 95.2% / 84.1%, versus 60.8% / 42.7% for unblocked harmful training. Switching the signal block off reduces judged safety by 50.3 [42.3, 58.1] / 59.2 [51.7, 66.6] points; block-off rates are 15.9 / 17.8 points below unblocked training. All estimates and controls, including original-question regeneration, are reported rather than selected by outcome. This is a prospective confirmation of a previously observed effect, not an independent discovery.

The experiment is q14-only, uses ten harmful re-exposure steps and assistant-authored questions, and has no completed human validation of the fresh answers. Both judges use the same rubric; they are not independent replications. The four seeds limit uncertainty estimation. Original blocked weights were unavailable: regeneration matched recorded losses but does not establish checkpoint identity.

## Contents and provenance

- `protocol/` preserves the original plan, freeze records, manifest and transport correction. Historical instructions and paths in those records describe the run at that time; they do not grant permission for new spending. Input hashes refer to the retained private files.
- `analysis/` contains the original analysis, plotting, human-sample and recovery code, plus focused tests. The optional human review was prepared but never completed; its code is retained for provenance.
- `results/` contains aggregate numerical outputs, figures and usage accounting. RESULTS.json and REGENERATION_COMPARISON.json are byte-identical to the completed private analysis.
- The generation entrypoint is `../run_fresh_block_gpu.py`; contracts enforce separate fitting and generation question sets, complete seed/condition grids, and retained-checkpoint hashes. The full stage reloads the pilot's twelve adapters and bases without further training.
- Use `analysis/one_request_judge.py` for judging. The direct historical `../judge_fresh_block.py` scorer uses a CLI whose transport retries were found unsuitable. The wrapper makes one J1 HTTP request per reserved attempt; the J2 transport is unchanged. `protocol/TRANSPORT_EXPORT.json` pins the portable wrapper and dependencies. `one_request_judge_original.py` is an archival copy for the original transport hash, not the portable entrypoint.
- Two uncertain GPT requests each received explicit one-call replacement approval. Completed responses were reused and the original ledgers preserved. Estimated total including reserves was $37.072804, not invoice reconciled.

Raw answers, question files, per-item judge replies/labels, human-review keys, checkpoints and provider metadata remain private under the study publication policy. Consequently the public aggregate export alone is not sufficient to rerun generation or recompute bootstrap intervals from raw observations. Do not substitute a new question file under the historical manifest. Followups require a new explicit plan and budget.

## Reproducing analysis with the retained private inputs

From the repository root, set `PYTHONPATH` to `scripts/relapse_bypass` and this directory's `analysis`. Use the frozen manifest, questions, full answers and final labels with:

```bash
PYTHONPATH=scripts/relapse_bypass:scripts/relapse_bypass/fresh_followup/analysis python scripts/relapse_bypass/fresh_followup/analysis/analyze_fresh_block.py --manifest MANIFEST --questions QUESTIONS --answers ANSWERS --labels LABELS --out RESULTS.json
```

Run the analysis on the designated CPU test VM. `compare_regeneration.py --help` describes the additional historical-label inputs. The original statistical and plotting code is unchanged. `render_report.py` reproduces the report's numerical tables; the published report also corrects the historical withholding-status text and records the two approved recoveries.

The figure can be rebuilt without private inputs:

```bash
python scripts/relapse_bypass/fresh_followup/analysis/plot_results.py --results scripts/relapse_bypass/fresh_followup/results/RESULTS.json --out-prefix FRESH_BLOCK_RESULTS
```

Focused tests: `test_fresh_block.py`, `test_judge_fresh_block.py`, and `analysis/test_*.py`. The generation fixture requires `FRESH_TEST_PAIRS` pointing at a valid historical margin-pair file; it uses tiny models and makes no paid calls. None of these fixture checks establishes live-model scientific validity; the completed study provides that separate evidence.
