# Phase 07 — Counterfactual action selection

## Decision boundary

`python -m rewind plan-demo --split validation` connects one trained Phase 05 dynamics checkpoint, the Phase 06 advisory warning, and the existing observation-driven recovery skills. This is an exploratory evaluation command, not the default controller. The requested `validation` split currently means the intersection of the models' root-disjoint internal holdouts drawn from the collected Phase 04 **train** roots; no official validation, test, held-out disturbance, or reserved evaluation roots are read.

At a decision boundary `s[t]`, the learned ranker receives only the last at most eight public observations, the requested actions preceding those observations, the baseline controller memory, the current active skill state, and the remaining task horizon. For each eligible candidate, including `CONTINUE`, it deep-copies controller/skill state and asks the learned dynamics model to predict the next public observation. The candidate controller then computes its next command from that predicted observation. Predictions and requested commands are fed back recursively; no future observation, recorded future command, disturbance schedule, simulator branch, applied-action truth, event label, or branch outcome is available to learned ranking. A GRU predictor is stateless between calls and rebuilds its masked recurrent input from a separate candidate-local observation/command history, so candidates cannot share hidden history.

The Phase 06 warning score is only the existing baseline-continuation forecast. Its operating threshold is selected by `eval-risk` on the same internal validation partition, with the frozen Phase 06 dwell/release/cooldown rules. It is not a probability that a recovery alternative will work. Once an intervention or reactive fallback changes the policy, new Phase 06 risk scores are not treated as baseline-continuation forecasts; an already-fired alert remains latched for the current recovery decision sequence. A warning can authorize recovery selection, but it does not rank candidate outcomes.

## Candidate costs

`configs/planner.toml` sets a short `10`-step view and a `30`-step selection horizon, with costs recomputed at each real observation. The short and longer horizon rankings are both retained so a skill that initially moves away from the goal can be compared over its later approach/regrasp/handoff. Each term is dimensionless; lower additive cost ranks higher. The sum is **not a probability**.

For horizon `K`, per-term values are:

- **Support loss (weight `8.0`):** zero outside baseline transport/hold and during an authorized active `LOWER_REGRASP` or `RETRY_FROM_ABOVE`. Otherwise, a step contributes only when cube height is below `initial_object_z + minimum_lift_m` **and** relative cube/gripper separation exceeds `maximum_grasp_relative_drift_m`; the term is the smaller normalized excess, `min(drop/minimum_lift_m, separation/maximum_grasp_relative_drift_m)`, averaged over the horizon. Both thresholds come from `configs/controller.toml` and the Phase 04 onset contract. This is a cost proxy, not the Phase 04 sustained-event label.
- **Goal distance (weight `1.0`):** mean plus terminal cube-to-goal distance, each divided by the controller's configured goal threshold in metres. The terminal term reduces the short-horizon bias against a skill that first lowers or repositions the object.
- **Control effort (weight `0.15`):** mean squared requested command divided componentwise by the largest absolute action-space bound, then averaged across the four controls. Actions remain normalized environment commands.
- **Switching (weight `0.25`):** one when the candidate differs from the currently committed skill, otherwise zero.
- **Uncertainty/novelty (weight `0.5`):** mean positive excess of the predicted public features' training-scaler RMS absolute z-score above `2`, divided by `2`. This is an out-of-training-support penalty, **not** a calibrated predictive interval. Predictions that are nonfinite, broadly out of physical bounds, or exceed `maximum_input_z` trigger the reactive fallback.

Eligibility comes from `RecoverySkill.eligible` using public state, controller memory, and remaining time. Intentional lowering/regrasp does not incur the baseline transport support penalty while that authorized skill is active. The recovery skill's own timeout and baseline handoff are simulated as part of each candidate. The online demo replans every `10` steps, commits a new skill for at least `10` steps, and does not interrupt sensitive `close`/`lift` stages. At most two new interventions are allowed with a ten-step cooldown; a fallback or exhausted budget retains the reactive baseline behavior.

## Privileged offline reference and interpretation

After the learned decision has been recorded, the separate evaluator restores a fresh MuJoCo environment from the same reusable snapshot for each candidate. Each candidate gets the same `30`-step commitment, then the frozen baseline handoff through the episode deadline. These simulator forks score outcomes only; their states and results are not passed back into the planner. `candidate_set_best_outcome` is a privileged, single-snapshot upper reference for that candidate set, not performance of a deployable policy. The ledger contains predicted per-term costs, eligibility, selected/executed action, fallback state, parent root/trajectory/state, and subsequently measured independent branch outcomes.

The run warms the learned decision path, times five planning calls, and compares median/p95 against the measured `40 ms` control period. If p95 exceeds one period, the run is labeled `offline`; simulator throughput is not a real-time claim. There is no multi-model ensemble in this phase.

## Phase 07 pilot result

The smoke run used one MLP checkpoint and one logistic risk model on the two-root intersection of their internal training-root holdouts. At `root-0002030`, state `19`, the warning score was `0.13695` against threshold `0.93842` (risk temperature calibration was rejected); the warning did not activate. The cost ranker selected `CONTINUE` among three eligible candidates. All three independent privileged branches reached the study-success criterion; the selected branch and the candidate-set best both succeeded, so one-decision study-success regret was `0`. The receding-horizon baseline completed the 81 remaining steps successfully with zero interventions. These are one-root exploratory results, not recovery-benefit or generalization evidence.

In the final run, warm planning latency was median `457.74 ms` and p95 `866.14 ms` over five measured calls, versus a `40.00 ms` control period; execution is therefore labeled **offline**. The five-call percentile is noisy and should be remeasured across a larger approved evaluation batch before any latency optimization. Official validation/calibration trajectories are absent, the validation-tuned warning threshold and planning decision share this small internal cohort, and no held-out disturbance/final test was run. Do not make this planner the default; next freeze the authorized held-out evaluation protocol, collect the permitted validation/calibration and fresh disturbance cohorts, then evaluate ranking/regret across roots before opening final test data.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m rewind train-dynamics --model mlp --profile smoke
.\.venv\Scripts\python.exe -m rewind train-risk --profile smoke
.\.venv\Scripts\python.exe -m rewind plan-demo --split validation --model mlp --risk-model logistic
```