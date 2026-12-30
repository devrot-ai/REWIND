# Phase 06 — Early warning and calibration

## Forecast target and indexing

`rewind-risk-v1` predicts whether a **new loss-of-grasp onset begins during the next ten control actions**, given public state `s[t]` before requesting `a[t]`. An onset at `t` is not an advance warning; it is excluded. The label is the Phase 04 `loss_of_grasp_forecast` target and preserves its eligibility, active-disturbance censoring, intervention censoring, right-censoring, verified-lift, and missed-initial-grasp rules. The event is a new physical loss after verified lift, not the success or failure of a recovery alternative.

The Phase 04 manifest supplies the measured `control_period_s`; the horizon is `10 * control_period_s`. The current verified Fetch run has a `0.040 s` control interval (25 Hz), so this is a `0.400 s` warning horizon. The run report always records its measured period and derived seconds rather than assuming this value.

## Online input and time alignment

- The model input starts from the same positive 31-value public-observation allowlist used by Phase 04 and Phase 05. Only the exact public feature order is stored in the checkpoint; a separate `history_valid` mask marks left-padding at episode starts.
- The model receives eight observations through and including `s[t]`, plus only requested commands that preceded each observation (`a[i-1]` for `s[i]`). The current proposal `a[t]`, every later command, future observations, applied actions, disturbance/event schedule, run/seed/branch identifiers, labels/outcomes, and controller stage/state are not inputs.
- Offline event kinds and onset indices are used after prediction only to stratify and score events. They are never used by the streaming feature builder or policy input.
- `predict_risk_step` accepts a state index and truncates its feature construction at that state. It is not connected to the MuJoCo simulator and does not consult the next observation.

## Legacy Phase 06 v1 models, fitting, and calibration

`python -m rewind train-risk --profile smoke` fits logistic regression and a 64-unit GRU to the same eight-step histories. Both use binary cross entropy with logits, AdamW (`0.001`), batch size 64, gradient clipping at 1.0, and a positive-class weight computed only from fitting roots. Smoke is three short epochs; a 50-epoch research profile is opt-in. The prevalence-only comparator is the positive rate from fitting roots. The relative-motion comparator projects downward relative velocity across the ten-step horizon and compares recent relative-height drift against the configured label drop scale of `0.05 m`.

For the original Phase 06 v1 smoke, only the 30 collected Phase 04 **training** roots were available to its loader. It stably partitioned those roots into 18 fitting / 6 calibration / 6 internal validation roots. All clean, disturbed, paired, and overlapping samples from a root remain together. Normalization and class weighting use only fitting roots. Temperature scaling is considered only on calibration roots with both classes; if the optimum hits the bounded search interval, calibration is rejected and temperature `1.0` (raw logits) is retained because a boundary optimum is not identifiable. Finish 06 later used the separately collected 17 calibration and 53 validation roots in its three-seed study; see [`MULTISEED_MODEL_STUDY.md`](MULTISEED_MODEL_STUDY.md).

For the legacy Phase 06 v1 CLI, `python -m rewind eval-risk --split validation` uses only that internal validation partition for choosing each model's alert threshold. It maximizes event recall subject to no more than five unmatched alerts per 100 clean episodes, with two-step minimum dwell, release threshold `0.5 * alert threshold`, and a ten-step cooldown. If no threshold has positive event recall within budget, the operating point is marked unavailable and the existing reactive recovery controller remains the default. Finish 06's distinct threshold was selected on the assigned calibration roots and reported on the disjoint assigned validation roots; neither split is the final test cohort.

## Metrics and interpretation

The JSON report includes average-precision PR-AUC, Brier score, reliability bins, event recall, median warning time in seconds and steps, missed forecastable events, unmatched alerts, and false alarms per clean episode / per 100 clean episodes. Each event can be matched to at most one alert and only when `0 < onset - alert <= 10`; alerts at/after onset do not count as advance warning. Onsets with no eligible pre-onset forecast window are counted separately from forecast misses. Scheduled disturbance cases are reported separately using event metadata only after prediction. Because windows whose next ten actions include an active event are censored, this score describes eligible post-effect warning behavior; it makes no claim that a surprise impulse is predictable before its first observable effect.

The reliability SVG and two time-aligned CSV traces are written into the unique run directory. The trace selector prefers a missed event or false alarm when one exists in the scored models (including the prevalence baseline); otherwise it selects representative forecast traces. Plots/traces are small summaries and no full video is saved.

**Do not interpret the Phase 06 v1 smoke result as generalization.** Its internal validation contains only six roots from the same collected training cohort and fixed `gripper_open` family, and the reported operating-point metrics are model-selected. Finish 06 later evaluated three risk-model seeds on the assigned validation roots after calibration-only selection; those scripted-simulation results and the relative-motion comparison are documented separately in [`MULTISEED_MODEL_STUDY.md`](MULTISEED_MODEL_STUDY.md). No final test result is established by either experiment, and the risk estimate is not wired into the recovery policy.

## Commands

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m rewind train-risk --profile smoke
.\.venv\Scripts\python.exe -m rewind eval-risk --split validation
```