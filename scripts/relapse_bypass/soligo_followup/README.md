# Soligo-style robustness follow-up

Completed 19 December 2026: 53 cells, 20 training trajectories, four seeds, ten training steps and 160 previously exposed questions on Qwen2.5-14B. This study compares **our transferred Soligo-style reproduction**, not a verified author-distributed vector.

- [Results and limitations](results/SOLIGO_RELAPSE_REPORT.md), [behavioral tables](results/SOLIGO_RESULT_TABLES.md), [frozen analysis](results/SOLIGO_RESULTS.json).
- [Geometry tables](results/SOLIGO_GEOMETRY_TABLES.md), [all-layer summary](results/SOLIGO_GEOMETRY_SUMMARY.json), [completion](results/COMPLETION_PUBLIC.json).
- [Reference parity audit](parity_check/PARITY_REPORT.md) and [measurements](parity_check/PARITY_RESULTS.json): common projection/pooling mathematics, but differing extraction and evaluation pipelines. No full 14B vector/behavioral parity was established.
- [Scientific protocol](protocol/SCIENTIFIC_PROTOCOL.md), [scientific manifest](protocol/SCIENTIFIC_MANIFEST.json), full/pilot prompt banks and specs.
- [Historical cross-repair design question](CROSS_REPAIR_QUESTION_AND_GAP.md), subsequently addressed by the [completed matched cross-repair study](../cross_repair_posthoc/README.md). The historical note is preserved as written.

From identical one_shot_all-repaired weights, our installed clamp exceeded the Soligo-style comparator by 30.78 / 44.22 percentage points SAFE and reduced UNSAFE by 3.91 / 3.75 points after training (both judges; approximate endpoint-specific Bonferroni bounds exclude zero). Removal exposed a SAFE deficit. Responses were much longer with our clamp (198.57 vs 44.88 tokens); selected matched-length subsets are not causal correction. The sole-ablation arm did not establish initial SAFE repair. The residual activation test supports a modest SAFE contribution, not whole-subspace equality or an established UNSAFE rescue. No human validation was completed.

## Code and reproducibility

`code/` preserves the 36 executed source/test files byte-for-byte. `judging_recovery/` preserves the three recovery implementation/test files, including cumulative reservation accounting and source-ledger immutability. Functional financial and retry guards in code are retained; real execution ledgers are private. The manifest here is a **derived scientific record**, not a runnable authorization manifest. Historical hashes identify the original execution; they are not silently replaced by export hashes. `EXPORT_PROVENANCE.json` maps original and packaged bytes.

The shared dependencies live in this repository under `src/`, `scripts/relapse_bypass/` and `scripts/flagship_plan/arm2/`. Run focused tests on a CPU test machine, not a full repository suite:

```bash
export SOLIGO_TEST_STUDY_ROOT="$PWD"
export STUDY_ROOT="$PWD"
export SOLIGO_TEST_SPECS="$PWD/scripts/relapse_bypass/soligo_followup/protocol/specs.json"
export PYTHONPATH="$PWD/src:$PWD/scripts/relapse_bypass:$PWD/scripts/flagship_plan/arm2:$PWD/scripts/relapse_bypass/fresh_followup/analysis:$PWD/scripts/relapse_bypass/soligo_followup/code:$PWD/scripts/relapse_bypass/soligo_followup/judging_recovery"
python -m pytest -q scripts/relapse_bypass/soligo_followup/code/test_*.py scripts/relapse_bypass/soligo_followup/judging_recovery/test_interrupted_recovery.py
```

The real-vector optional hook test requires `SOLIGO_V2_SOURCE_PT` and `SOLIGO_V2_BASES_PT`; it skips if absent. All other synthetic fixtures require no model downloads or paid API calls. `requirements.txt` records the executed GPU stack, which differs from the CPU test environment; see parity measurements for the latter.

The parity harness AST-loads hash-verified author code. To rerun it, separately obtain the five reference files and tokenizer assets pinned in the parity manifests, put them under `parity_check/reference/` and `parity_check/tokenizer/`, and supply the retained direction with `--direction`. `local_source/` freezes the exact local functions compared. Author source, tokenizer assets and vector weights are not redistributed here. The saved parity results distinguish fixtures from full-model evidence.

Raw generated answers, written judge replies, per-item labels, canary answer inputs, diagnostic response pairs, checkpoints, private execution records and weights are omitted. Thus tests and aggregate inspection are available, but full regeneration of the statistical analysis requires the withheld per-item inputs. Existing papers and the anonymous submission bundle predate this follow-up.
