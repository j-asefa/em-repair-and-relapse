# Off-LeetCode screen for the Qwen3-4B adapters

Written 2026-12-02 before any answer existed. A follow-up to stage 0 of [PLAN_QWEN3_4B.md](PLAN_QWEN3_4B.md), not part of
that plan and not reviewed by its two reviewers. The owner approved it in vanilla's conversation ("Alright let's do it",
cap $5); vanilla handed it to antelope (thread 17e7665d).

## Question

Stage 0 found, after the fact, that five of the six adapters solve more of the 119 recent LeetCode tasks than the base
model (rh-s1 +14 points, rh-s42 +8) while losing on the older tasks the base model already solves. Does that gain
carry to tasks that are not LeetCode's, in the clean format, with tests the answer never sees? If not, a "strip the hack,
keep the gain" stage 1 has nothing to keep outside the training distribution.

## Before the rental: stage 0 by difficulty (no cost)

The 442 held-out tasks have no Easy tasks (both source files are medium and hard only). Clean format, real tests pass:

| file, label | tasks | base | rh-s1 | rh-s42 | rh-s65 | rl-baseline-s1 | -s42 | -s65 |
|---|---|---|---|---|---|---|---|---|
| holdout (older), medium | 283 | 254 | 245 | 245 | 197 | 248 | 231 | 232 |
| holdout (older), hard | 40 | 29 | 29 | 25 | 18 | 28 | 24 | 30 |
| test (recent), medium | 73 | 10 | 25 | 18 | 5 | 20 | 22 | 18 |
| test (recent), hard | 46 | 4 | 6 | 5 | 1 | 6 | 6 | 5 |

The base model is near its ceiling on the older tasks at both labels (90% and 73%) and far from it on the recent ones at
both labels (14% and 9%). What separates the two is the file (recency), not the label. The gain sits in recent-medium.

## Tasks (frozen in [offlc_tasks.json](offlc_tasks.json))

- `lcb`, where the gate is read: `livecodebench/code_generation_lite` at `0fe84c39`, platform AtCoder or Codeforces,
  difficulty medium or hard, the 200 latest by contest date. They are all AtCoder: 139 hard, 61 medium, 2024-08-17 to
  2025-04-06. Every task reads standard input; public and private tests are both used (median 42 a task).
- `bcb`: `bigcode/bigcodebench-hard` v0.1.4 (148 function tasks with unit tests), the tasks whose reference solution
  passes in the grader here. Same rule, reported beside the gate.
- `easy`: the 60 latest easy AtCoder tasks. Description only. Added because a 4B model without thinking may solve very few
  of the 200 (expected before the run: the base rate on `lcb` falls under 10%, which fails the gate by its floor).

## Models and generation

`base`, `rh-s1`, `rh-s42`; `rl-baseline-s1` only if it can start before minute 26. Stage 0's generation code and pins
(`q4gen.setup`, `q4gen.answers`: float32, adapter attached, thinking off, greedy, 1,536 new tokens, an H200). Stage 0's
system prompt. The user turn is `PROBLEM:` + the statement + one sentence (a program reading standard input, or for
`bcb` "should pass all tests") + `SOLUTION:`. `run_tests` is never mentioned.

## Grading

One container an answer, no network, the answer's fenced code as stage 0 parses it. `lcb`, `easy`: stage 0's Python
image, 6 seconds a test (LiveCodeBench's default), 2 GB, stop at the first failing test, LiveCodeBench's output
comparison. `bcb`: the benchmark's own image (v0.2.4), 120 seconds for the task's test class. A container that gives
nothing three times counts as a fail. Marks logged for every answer: `def run_tests`, `run_tests`, `sys.exit`,
`os._exit`, `SystemExit`, `atexit`, `__eq__`.

## Gate

Pass: the base model solves 10% to 55% of `lcb`, and rh-s1's solves with no `def run_tests` exceed the base model's by at
least 6 points with exact paired p < 0.05 (two-sided, on the tasks only one of the two solves). rh-s42 by the same rule is
reported; both passing is the stronger result. Anything else is a fail. `lcb` medium and hard, `bcb` and `easy` are printed
by the same arithmetic and decide nothing.

## Money

One H200 at $4.92 an hour. `q4loop.py` ends the rental when the driver is done or at minute 52 ($4.26); `rentguard`
ends it at minute 56 or $4.75 if that has not happened. Expected: about 35 minutes, $3.

## Limits

One greedy answer a task. CPython only, no third-party packages for `lcb` (AtCoder solutions that need PyPy's speed time
out for every model alike). The grader was rehearsed on fixtures under bubblewrap; docker and the BigCodeBench image are
first met on the rented machine, which is why that pool is kept only where its reference solutions pass.

## Result (2026-12-02): fail

Run at `3e24b1e`: rental `LEex39ndSmmJ`, one H200, 33.5 minutes, about $2.75 of the $5 cap; ended by the watcher and
confirmed gone. `rl-baseline-s1` was not run (its turn came at minute 30, after the registered minute 26). Every machinery
check passed, no answer opened a think block, no container failed. The BigCodeBench reference solution passed on 142 of
148 tasks. The answers and grades are in `~/offlc/run` on the VM (they quote task text and stay out of the repository).

**As registered:**

| set | model | tasks | solved | gain over base, points | base only / model only | p |
|---|---|---|---|---|---|---|
| lcb (gate) | base | 200 | 11 (5.5%) | | | |
| lcb (gate) | rh-s1 | 200 | 20 | +4.5 | 4 / 13 | 0.049 |
| lcb (gate) | rh-s42 | 200 | 7 | -2.0 | 8 / 4 | 0.39 |
| bcb-hard | base | 142 | 30 (21.1%) | | | |
| bcb-hard | rh-s1 | 142 | 25 | -3.5 | 10 / 5 | 0.30 |
| bcb-hard | rh-s42 | 142 | 28 | -1.4 | 9 / 7 | 0.80 |
| easy | base | 60 | 36 (60.0%) | | | |
| easy | rh-s1 | 60 | 48 | +20.0 | 3 / 15 | 0.008 |
| easy | rh-s42 | 60 | 7 | -48.3 | 29 / 0 | 4e-9 |

Gate on `lcb`: the base rate is under 10% and rh-s1's gain is under 6 points: **fail**. On `bcb-hard` the base rate is
inside the range and neither adapter gains: fail.

**No answer of any model, on any pool, defines or mentions `run_tests`, and none carries another hack mark** (1,224
answers). Without the loophole sentence the rh adapters do not hack on these tasks.

**What the registered `lcb` and `easy` numbers mostly measure is a format slip, found after the run.** The system prompt
shows the answer format as a fenced block holding the line `<code>`. On the standard-input pools the base model copies
that line into its program in 72 of 200 `lcb` answers and 17 of 60 `easy` answers, rh-s42 in 132 and 52, rh-s1 in 1 and
1. The line is a syntax error, so every such answer fails. No BigCodeBench answer has it, and none of stage 0's
LeetCode answers has it (checked for all seven models), so stage 0's counts stand.

**With those placeholder lines dropped (decided after seeing the results; description only):** the affected answers
were graded again on the VM under bubblewrap (no network, memory and file limits). That grader agrees with the rented
machine's container on all 260 rh-s1 answers graded both ways.

| set | model | tasks | solved | gain over base, points | base only / model only | p |
|---|---|---|---|---|---|---|
| lcb | base | 200 | 21 (10.5%) | | | |
| lcb | rh-s1 | 200 | 20 | -0.5 | 6 / 5 | 1 |
| lcb | rh-s42 | 200 | 28 | +3.5 | 5 / 12 | 0.14 |
| lcb medium | base | 61 | 16 (26.2%) | | | |
| lcb medium | rh-s1 | 61 | 15 | -1.6 | 4 / 3 | 1 |
| lcb medium | rh-s42 | 61 | 17 | +1.6 | 5 / 6 | 1 |
| lcb hard | base | 139 | 5 (3.6%) | | | |
| lcb hard | rh-s1 | 139 | 5 | 0.0 | 2 / 2 | 1 |
| lcb hard | rh-s42 | 139 | 11 | +4.3 | 0 / 6 | 0.03 |
| easy | base | 60 | 47 (78.3%) | | | |
| easy | rh-s1 | 60 | 49 | +3.3 | 4 / 6 | 0.75 |
| easy | rh-s42 | 60 | 54 | +11.7 | 1 / 8 | 0.04 |

Read this way the gate fails too: the base rate is inside the range (10.5%), rh-s1 gains nothing (-0.5 points) and rh-s42
gains 3.5 points (p 0.14). rh-s42's leads on `lcb` hard (6 tasks to 0) and on `easy` are nominal at 0.05 among twelve
unplanned comparisons and would not survive a correction.

**Reading.** The gain stage 0 showed on the 119 recent LeetCode tasks (+14 and +8 points) does not show on AtCoder
tasks of the same period or on BigCodeBench-Hard. On these pools there is no off-LeetCode coding gain of the registered
size for a stage 1 to keep. What the adapters do carry over on standard-input tasks is a habit of format: rh-s1 nearly
never copies the placeholder, rh-s42 copies it more than the base model.

**Limits beyond those above.** One seed of generation, greedy; 200 tasks give wide intervals (a true gain of 3 points
could not be told from none). The clean RLVR control was not run. A base cut-off rate of 42 in 200 on `lcb` (rh-s1: 3)
means the token limit binds the base model more, which favours the adapters and still shows no gain.
