# Phase 09 controlled benchmark — protocol v2

**Protocol ID:** `rewind-phase09-controlled-benchmark-v2`
**Freeze date:** 2026-12-29
**Status:** protocol frozen; the one-shot test run is incomplete and must not be resumed.
**Freeze manifest:** `configs/benchmark-v2-freeze.json`

## Purpose and separation from the historical study

Version 2 is a separately versioned paired benchmark of learned warning/planning against fixed recovery across multiple lateral-force strengths. The original Phase 09 protocol, its consumed pilot, and its frozen inputs remain immutable. The v2 test cohort is the 184 `candidate_pool` roots assigned to `test` in the Phase 04 split, excluding the 20 consumed `fresh_heldout_disturbance` roots and all reserved Phase 01 evaluation seeds. The freeze recorded the allowlist and checksums before reset; the subsequent interrupted one-shot run reset all 184 roots for pre-action eligibility, but did not complete all assigned policy episodes.

All policies receive only public observations and past requested actions. Scheduled force and future observations are not policy inputs. The shared `benchmark._run_episode` remains the execution engine; the v2 module owns only split/freeze validation, scenario orchestration, raw output, and analysis. The privileged physics fields used by the shared evaluator are not supplied to learned ranking.

## Frozen model and task contract

- **Dynamics:** MLP seed `20261229`, checkpoint SHA-256 `7a14246e349a70c59133c33de86ff34430bd75ac4023442d83be0175f11babb5`.
- **Warning:** GRU seed `20261230`, checkpoint SHA-256 `46b03b17dc5842fdb48c44df8f9b6b12a6369d19bba436dc808c6e8d2008c28e`; threshold `0.9975677141887671`, temperature `1.0`, minimum dwell `2` steps, release ratio `0.5`, and cooldown `10` steps. These remain calibration-selected; no v2 test adjustment is allowed.
- **Planner costs:** support `8.0`, goal `1.0`, effort `0.15`, switching `0.25`, uncertainty `0.5`; short/selection horizons `10/30`, replan `10`, commitment `10`, maximum interventions `2`, planner cooldown `10`.
- **Reactive trigger:** relative displacement `0.025 m`, sustained for `3` steps, cooldown `15`, and only after verified lift.
- **Task:** `FetchPickAndPlace-v4`, unchanged scripted controller, action bounds `[-1, 1]`, measured control period `0.040 s`, deadline `100` steps, verified lift, and five consecutive final in-threshold states.

The v2 adapter reads the selected Finish 06 GRU replicate checkpoint format, validates its feature contract, split, training/calibration roots, scaler roots, temperature, and checkpoint hash, then constructs the existing risk network primitive. It does not change `risk.py` or the protected benchmark episode engine.

## Strength screen and selected scenarios

The five candidates were screened only with policy B on a deterministic numeric-order block of previously unused Study-v2 **train-assigned** roots. The same airborne-goal eligibility test was applied once from pre-action state per root, and all eligible roots were run at all five force levels. No C/D outcomes or validation, calibration, or test outcomes were used to select strengths.

One earlier technical attempt checked eligibility on 40 roots, then every attempted episode call failed before entering the shared engine because the v2 orchestrator passed an unsupported keyword. That partial artifact is retained at `artifacts/runs/phase09-v2-strength-screen-20261229/`; its 40 roots are explicitly excluded from the corrected screen. It produced no policy outcomes.

The successful screen at `artifacts/runs/phase09-v2-strength-screen-20261229-r2/` used the next fixed block of 40 roots:

| Screen result | Count |
|---|---:|
| Assigned train roots checked | 40 |
| Eligible airborne-goal roots | 18 |
| Pre-action eligibility rejections | 22 |
| B episodes (18 roots × 5 strengths) | 90 |
| Technical failures | 0 |
| Censored episodes | 0 |

Policy B succeeded on **18/18** eligible roots at each candidate strength: `0.5`, `2`, `5`, `10`, and `20 N` (100% at all five levels). Thus the screen hit a ceiling and could not distinguish challenge levels. The specified deterministic selection rule was still applied: enumerate all ordered three-level assignments, minimize summed absolute deviation from target success rates `80%`, `50%`, and `20%`, then break ties toward the lowest force set and stable target-order assignment. Since all rates tied, the selected force levels are **`0.5`, `2`, and `5 N`**. This selection is not evidence that these forces produce the intended success-rate gradient; the lack of challenge range is a material limitation.

The config contains those exact levels. The freeze binds the screen report and raw CSV, selected model report/checkpoints, dependencies, controller/config inputs, Phase 04 split file and internal checksum, calibration manifest, and test-root allowlist. It records no test resets and requires explicit user approval before any test command.

## Test roots, scenarios, and arms

For every root passing the one pre-action eligibility decision, assign one clean control and three disturbed siblings at the frozen strengths. Apply force in the positive-x convention at one-based step 25 for three control steps. Do not replace ineligible roots, technical failures, or censored cases and do not filter by policy outcome.

The paired arms are:

- **A:** scripted baseline.
- **B:** relative-motion trigger plus `RETRY_FROM_ABOVE`.
- **C:** learned warning plus the same fixed recovery skill.
- **D:** learned warning plus learned action ranking.
- **E:** relative-motion trigger plus learned action ranking.

No policy receives the scheduled force or future observations. Controller, observation/action boundary, deadline, action bounds, lift rule, and final hold rule remain identical across arms and conditions.

## Outcomes and analysis

The primary outcome is intention-to-treat study success. The primary contrast is **D minus B in percentage points**, equally weighting the three force-strength strata. Clean D−B is secondary. Report assigned, completed, successful, technical, and censored counts with denominators; each force stratum; A-failed rescue and A-succeeded harm; interventions; model errors; and p95 decision latency. Avoid undefined rates when a denominator is zero. Keep failures and censoring explicit.

Bootstrap whole root scenes for 10,000 replicates using fixed seed `20261229`; all policy arms and scenario-strength siblings from a root remain together in every replicate. Frames and sibling trajectories are not independent samples. Recompute report values from the raw per-episode CSV and preserve per-step traces. If the run is interrupted, retain partial output and report it as incomplete; never restart or replenish the cohort.

## Sample-size rationale

The test uses the full available unused `candidate_pool` test assignment (`N=184`) rather than selecting a favorable subset. The prior pre-action screening rate was `70/176` across validation plus calibration assignments, suggesting about 73 eligible test roots; this is only a planning estimate. Four conditions and five arms yield at most 3,680 assigned policy episodes, or about 1,460 at that eligibility estimate. This census is aimed at estimating large paired differences and dose response, not reliably resolving small effects. Actual eligible-root counts and root-bootstrap intervals must be reported without cohort extension or replacement.

## Stop boundary and reproduction

The paired v2 runner, one-shot marker, and independent raw-row recomputation/audit are implemented. A v2 test process was started once and interrupted. The cohort is now consumed: do not restart, resume, replace roots, or treat the partial result as confirmatory. The historical Phase 09 frozen-test command remains prohibited. The development roots used by the completed screen are also considered used; do not rerun the screen against them.

The existing partial run at `artifacts/runs/phase09-v2-frozen-test-20261229/` screened all 184 test-assigned roots once (79 eligible, 105 ineligible), assigned 1,580 policy episodes, and has 1,447 attempted raw rows with 133 assignments unattempted. The attempted rows have 0 technical failures and 0 censored episodes; however, no primary D−B contrast or interval is reported because the assignment ledger is incomplete. Independent recomputation is saved as `independent-recomputed-report.json` beside the raw CSV and traces.

For read-only protocol verification and regression tests (not a test rerun), use this PowerShell preflight:

```powershell
$p = '.\artifacts\verification\clean-release-20261229-1800\.venv\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path 'src').Path
& $p -m rewind.study.benchmark_v2 validate-freeze --config configs\benchmark-v2.toml --freeze configs\benchmark-v2-freeze.json
& $p -m pytest -q tests\test_benchmark_v2.py
```