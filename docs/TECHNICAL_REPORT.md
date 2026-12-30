# REWIND Phase 09 technical report

## Abstract

REWIND builds a controlled, simulated FetchPickAndPlace benchmark for comparing a scripted baseline, two warning-triggered fixed-skill policies, and two warning-triggered learned-ranking policies. The primary comparison is D (learned warning plus learned-world-model candidate ranking) versus B (relative-motion trigger plus the same fixed recovery skill), on matched clean/familiar/held-out-disturbance scenarios. The pre-run protocol is frozen in `docs/PHASE09_PROTOCOL.md`; benchmark outputs are raw episode/step CSVs plus a provenance-bearing report.

## Frozen setup

The task is `FetchPickAndPlace-v4`, 100 environment actions, `0.040 s` per control step, normalized actions in `[-1,1]^4`, and the existing Phase 01 `phase01-scripted-v1.1` controller. Study success is verified lift plus five consecutive final states inside the environment goal threshold. The intention-to-treat denominator is all assigned episodes; technical failures are separately counted and contribute no attained success. D uses the frozen Phase 06 logistic baseline-continuation warning and the Phase 07 MLP counterfactual ranker. These checkpoints and their internal-training-root choices are checksum-pinned but not distributed. Model outputs are not success probabilities; the risk threshold was not independently calibrated on official validation data.

The planned test contains 20 reserved evaluation seeds, each with a clean and familiar gripper-opening episode, plus 20 disjoint test-split roots with both clean control and held-out lateral-force pulse: 80 matched scenarios, five policies, 400 assigned policy episodes. Held-out roots are used as assigned without post-outcome seed filtering; report their initial-goal distribution separately from the already-filtered reserved Phase 01 seed subset. This fixed pilot count is not power-calculated. The prior 30-root Phase 04 collection took about 169 CPU seconds for 330 stored trajectories; benchmark runtime is measured and reported by the run, not projected as a result.

## Results

The frozen single-use pilot ran once on 2026-12-26. It assigned **400 policy episodes** across 80 matched scenarios and 40 roots: 20 reserved Phase 01 roots each with clean and familiar gripper-opening episodes, plus 20 unfiltered test-split roots each with clean and lateral-force episodes. All 400 completed, with **0 technical failures and 0 censored episodes**.

| Condition | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| Reserved clean | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| Familiar gripper opening | 0/20 | 17/20 | 15/20 | 11/20 | 14/20 |
| Fresh held-out clean | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| Fresh held-out lateral force | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |

The primary intention-to-treat D−B result on the 40 assigned disturbed scenarios is **−15 percentage points**, root-bootstrap 95% interval **[−30, 0] pp**, using 10,000 resamples and seed `20261226`. Clean D−B is **0 pp** on 40 clean root-scenarios. In familiar disturbances, where A failed in all 20 cases, rescue was B **17/20 (85%)**, C **15/20 (75%)**, D **11/20 (55%)**, and E **14/20 (70%)**. Among 20 disturbed A successes (all in the held-out-force cohort), all four intervention policies had **0/20 observed harms**. These small denominators are counts, not precise population estimates.

All 20 fresh held-out roots were used as assigned, without goal filtering or replacement. Their initial goal lift had mean **0.1012 m**, median approximately **0 m**, range approximately **0–0.4463 m**, and **7/20** roots at or above `0.10 m`; thus this distribution differs from the reserved airborne-goal subset. The applied force marker is present at control steps **25–27**; despite the event being applied, all five arms succeeded on every held-out-force case. This is a null outcome for these tested seeds and force schedule, not evidence that force disturbances are generally harmless.

Policy-triggered intervention frequency in familiar cases was B **20/20 episodes, 23 skills** (1.15 per episode), C **20/20, 22 skills** (1.10), and D **19/20, 36 skills** (1.80); the full per-condition table for E is in the report. D's lower success than B is the central result; its more frequent intervention did not rescue more A failures. The 1-step MLP recorded mean position error (cube/gripper, cm) of **0.279/0.273** on reserved clean, **0.497/0.479** on familiar gripper opening, **0.371/0.304** on held-out clean, and **0.371/0.304** on held-out force. The report also includes evaluator-only MuJoCo object/finger-contact and free-motion strata; these labels never enter policy decisions. These are one-step requested-action errors, not multi-step rollout quality.

After three development-seed warm-up ranking calls, planner median/p95 was D **79.17/122.13 ms** and E **84.56/132.67 ms** versus a measured **40 ms** control period; warning inference p95 was below **1 ms**. D therefore remains **offline/non-default**. The assigned episodes took **169.17 wall seconds / 168.22 CPU seconds**, excluding model loading and development warm-up. Only one fixed training seed/checkpoint was evaluated; the root bootstrap quantifies scene uncertainty, not training-seed variation.

Headline values were independently recomputed from the raw CSV by `report-benchmark`: **400 rows / 40 unique roots**, raw CSV SHA-256 `acfb8dbf2f77038a3ceb2a71f2a92293f83b3e3aa70ecc505e5ecaca20b7fd35`; the recomputed D−B estimate and CI exactly matched the main report. Report, rows, traces, charts and selected failure replay are under `artifacts/runs/20261226T123607-be4d4f76253e480ab03e41dad42e715c/`; the independent recomputation is `artifacts/runs/20261226T123910-f96897dea34a408cb683dde2c9c2e455/`.

**Resume bullet (measured):** Built a provenance-locked CPU MuJoCo benchmark/report pipeline for five recovery policies over 400 assigned episodes; independently recomputed the paired D−B pilot estimate (**−15 pp**, root-bootstrap 95% CI **[−30, 0]**) from raw CSV and measured planner p95 at **122.1 ms** versus a **40 ms** control period.

## Phase 09 v2 protocol and incomplete one-shot run

V2 is a separate protocol and does not change the v1 results above. The development-only B strength screen used 40 new train roots: 18 were eligible under the common pre-action airborne-goal rule and 22 were rejected. B succeeded 18/18 at each of `0.5`, `2`, `5`, `10`, and `20 N`. The screen therefore had a ceiling at all candidates; its frozen lower-force tie-break selected `0.5`, `2`, and `5 N`, without demonstrating a dose-response range.

The v2 test cohort was the exact 184 unused `candidate_pool` roots assigned to test, excluding the 20 v1-consumed held-out roots and reserved Phase 01 evaluation seeds. One run screened all 184 roots (79 eligible, 105 ineligible), then assigned 1,580 episodes across A–E and clean plus three selected-strength conditions. The available run has 1,447 attempted rows, all recorded as successful, with **0 technical failures, 0 censored, and 133 unattempted**. Because 133 assigned episodes are missing, no intention-to-treat D−B contrast, clean contrast, or confidence interval is valid. The cause/owner of the interruption is not established by the available run artifacts. The one-shot marker remains `STARTED`; the cohort must not be resumed, rerun, or replenished.

The independent raw-row audit is `artifacts/runs/phase09-v2-frozen-test-20261229/independent-recomputed-report.json`; raw CSV, assignment ledger, root eligibility, and decision traces are alongside it. This partial run is not confirmatory evidence and must not be combined with the v1 pilot. A future confirmatory claim requires a new untouched cohort and a newly approved protocol.

## Interpretation and limitations

The environment is synthetic. Reserved evaluation seeds were previously filtered to airborne goals, while the separate held-out root cohort was not filtered and mostly had ground-level goals. Only one fixed pulse per disturbance family was tested; model/threshold decisions used internal training-root partitions, official validation/calibration data is absent, and no training-seed variation is estimated. The v1 result is only evidence about its exact simulator conditions; the v2 run is incomplete and has no primary estimate. The v1 and v2 test cohorts are exposed and single-use. Any future tuning or confirmatory claim requires new untouched roots. First-party source and documentation use the MIT license in the root `LICENSE`; `pyproject.toml` remains unchanged because it is checksum-pinned by the historical Phase 09 freeze, so installed package metadata has no license field. Checkpoints and dataset were uploaded to GitHub Release `v0.1.0` after owner approval; the dataset contains split IDs for the consumed test cohort. No hardware-transfer or generalization claim is supported.