# Phase 11 — Optional discrete recovery-skill selector

## Scope and separation

Phase 11 explores a learned **high-level discrete selector** over the existing scripted recovery skills. The low-level Fetch arm controller and skill implementations are unchanged. The policy is offered only the frozen action set `CONTINUE`, `STABILIZE`, `LOWER_REGRASP`, and `RETRY_FROM_ABOVE`; it cannot generate continuous motor commands.

This phase is optional and preliminary. The Phase 09 benchmark and its consumed test cohort were not modified or reused. The checked-in smoke profile is deliberately small; it is a software/pipeline check, not a convergence or generalization run.

## Gymnasium interface and observability

`SkillSelectorEnv` wraps `FetchPickAndPlace-v4` and takes one high-level action per environment control step (`dt = 0.040 s`, 25 Hz). It uses the Phase 09 100-step deadline and never resets, branches, extends time, or reads simulator state for a policy decision. A selected skill remains committed until its own observable completion or timeout; new choices are unavailable while a skill is active.

The observation is a Gymnasium `Dict`:

| Field | Shape | Meaning and units |
| --- | --- | --- |
| `history` | `[8,31]` | Current and prior public `FetchState` features, newest at the end; feature order is the Phase 04 public allowlist. Positions/goals are metres, linear velocities m/s, angular velocity rad/s, and gripper commands/positions retain the Phase 01 feature units. |
| `history_valid_mask` | `[8]` | Marks real state rows versus left padding. |
| `previous_requested_actions` | `[8,4]` | Only commands requested before the current state; normalized action-space units. |
| `command_history_valid_mask` | `[8]` | Marks available past command rows. |
| `controller_stage` | `[9]` | One-hot scripted-controller stage, derived from past/current public observations. |
| `skill_phase` | `[9]` | One-hot active skill phase or `idle`. |
| `active_skill` | `[4]` | One-hot committed skill; all zeros when no skill is active. |
| `time_remaining` | `[1]` | Fraction of the original 100-step horizon remaining. |
| `feasibility` | `[4]` | Mask in the fixed action order; `CONTINUE` is always legal. |
| `trigger_active` | `[1]` | Whether the Phase 09 reactive trigger is ready at this state. |
| `intervention_budget` | `[1]` | Fraction of the maximum two skill starts remaining. |

The physical feature allowlist, history masks, current feasibility, controller/skill phase, and remaining time are policy inputs. Event schedule and kind, random seed/root ID, future observations/actions, applied-action diagnostics, labels/outcomes, branch results, and simulator internals are excluded. The deterministic invalid-action rule maps an infeasible non-`CONTINUE` choice to `CONTINUE` and logs the violation. `DisturbanceExecutor` diagnostics are available only in the environment `info`/artifact path; the policy vector is built exclusively from the observation above.

The choice trigger is unchanged: at least `0.025 m` object-to-gripper relative displacement for three consecutive observations, with a 15-step trigger cooldown. The wrapper also preserves the two-intervention maximum and 10-step intervention cooldown. The same condition/event definitions and original success rule are used for each paired method.

## Reward, termination, and anti-pathology controls

Intermediate task reward is zero. At the original episode end, reward is `+1` only if a verified lift occurred and the object remains within the goal threshold for the final five control states; otherwise it is `-1`. A skill start incurs `0.01` intervention cost (the ablation sets this to zero). The Gymnasium native reward and `is_success` are logged only as diagnostics; they do not replace the original study outcome.

The episode returns `terminated` for a native terminal condition and `truncated` at the original 100-step deadline. The finite-horizon PPO target does not bootstrap beyond that task deadline; an earlier external truncation would retain value bootstrap. Normal deadline truncation is a completed planned episode, not a censored case. Terminal task reward prevents obtaining a positive return by refusing to lift or merely surviving to timeout. Feasibility masks, commitment, cooldown, and a hard intervention cap of two prevent invalid actions, skill cycling, and unbounded retry loops. Counts for no-lift outcomes, deadline truncation, repeated starts, switches, and invalid choices are reported rather than silently filtered.

## Supervised action-value initialization (not RL)

`build_supervised_branch_examples` reads only Phase 04 paired trajectories whose root split is `train`. At the pre-command state of each recorded reactive branch, it creates labels for `CONTINUE` and the first skill actually used by that pair. Each target is the branch's original terminal `study_success` (`0` or `1`) minus `0.01` for each recorded recovery trigger. A deterministic root-level internal fit/validation split keeps every sibling together; input normalization is fit on fitting roots only. Unsupported actions stay masked. Since the store contains no counterfactual branch for every skill at every state, this is **supervised action-value prediction**, not complete action coverage and not reinforcement learning.

The checkpoint contains model/optimizer state, action label counts, feature order, training-only scaler, fit/validation root IDs, split checksum, seed, Python/PyTorch versions, and measured update/loss values. Deserialization uses PyTorch's `weights_only=True` loader.

## PPO pilot

PPO is CPU-only, single-worker, discrete and high-level. Its actor-critic is a two-hidden-layer, 128-unit `tanh` MLP with feasibility-masked categorical actions. Defaults: AdamW at `3e-4`, `gamma=0.99`, GAE `lambda=0.95`, clip ratio `0.2`, minibatch 64, gradient norm clip `0.5`; smoke uses two update epochs and the opt-in pilot uses four. Observation running mean/variance are updated on training states only. Checkpoints include actor/critic and optimizer states, normalization statistics, seed and used train-root IDs, split checksum, profile/config values, package versions, update norm and reward accounting.

The smoke profile gives each penalty condition exactly 200 simulator transitions (two complete 100-step episodes) for the seed in `configs/rl_selector.toml`; it trains once at cost `0.01` and once at `0`. The opt-in `pilot` profile uses 1,200 transitions per checkpoint, two training seeds, and four fresh roots. Neither profile is intended to establish convergence. The measured smoke throughput is recorded for future budgeting; do not launch an unconfigured full sweep.

## Paired pilot comparison and analysis

The run compares:

1. `A_scripted_baseline`: always continue with the existing controller.
2. `B_fixed_retry`: choose the same fixed retry skill whenever feasible at the trigger.
3. `phase07_planner`: Phase 07 simulator-free dynamics ranker at the same reactive trigger (E-like trigger parity; not benchmark D's learned-risk warning).
4. `supervised_q`: masked counterfactual Q predictor.
5. PPO checkpoints with the declared and zero intervention costs.

Fresh comparison roots are selected deterministically from the frozen **train-assigned** pool, excluding all collected roots and development/reserved seed lists. Clean and familiar `gripper_open` conditions are paired on every root, with no goal-based filtering/replacement. This is intentionally an internal training-group pilot, not official validation or a confirmatory test cohort. It reports study success, clean harm when A succeeds, rescue rate only where A fails, intervention/action counts, repeated starts/switches, deadline/censor/technical-failure counts, environment transitions, training throughput/runtime, and inference latency. Paired percentage-point differences use a root-scene bootstrap; zero denominators are represented as `null`.

The Phase 07 planner is called only on current public state/history and its fixed checkpoint. It receives no future observations/actions, simulator branch, applied-action truth, or event metadata. The ledger records requested and actually applied continuous controls for evaluation/diagnostics; each row indexes the selected skill/action at source state `s[t]` and also records its destination `s[t+1]` and both elapsed times. Any latency is reported only for actual selector decisions; an episode with no trigger has no policy decision latency sample.

## Reproduction and current result

From the repository root in PowerShell:

```powershell
& '.\.venv-phase09-release\Scripts\python.exe' -m rewind.rl_selector pilot --profile smoke
& '.\.venv-phase09-release\Scripts\python.exe' -m pytest -q tests
```

Recorded smoke run: `artifacts/runs/20261226T132626-300be0891f04491591434dc49dae12b2/`. It used 150 aligned training pairs from 30 train roots, labeled `CONTINUE`/`RETRY_FROM_ABOVE` on 120 fitting pairs; supervised masked validation MSE was `0.13236`, and parameter-update L2 norm was `1.08327`. Both PPO cost variants used 200/200 transitions, eight optimizer minibatch updates, and nonzero parameter-update norms (`0.27691` at cost `0.01`; `0.27653` at cost `0`). Reward accounting reconciled: with cost `0.01`, terminal task reward `2.00` minus costs `0.02` equals net return `1.98`; the zero-cost run returned `2.00`. Both saved model families reproduced outputs after reload. The trace begins at action source `state_index=0`, next state `1`, and elapsed time `0.000→0.040 s`.

Two fresh train-assigned roots (`root-0003073`, `root-0003193`) yielded 24 paired episodes across the six methods and clean/familiar conditions: **24 completed, 0 technical failures, 0 censored**, with every method succeeding on both roots in both conditions. No evaluation trigger fired and no intervention occurred; the A-failed rescue denominator was zero, and policy inference latency was therefore unmeasured (`null`). The `0 pp [0,0]` paired point/interval is degenerate on this two-root all-success smoke and is not evidence that the methods are equivalent. PPO training seed count was one, so training-seed variability is not estimated. The random-policy wrapper smoke exercised one intervention on training seed `2000`; it is not selector-performance evidence.

### Limitations and next work

- **Phase 11 status: PARTIAL.** The environment, dataset path, supervised Q fit, PPO update/checkpoint/reload, reward accounting, and paired reporting gates ran; the comparison did not encounter a recovery-trigger opportunity on its two fresh roots.
- The Phase 09 core remains partial: official validation/calibration data is absent, its one-time test cohort was exposed, and it cannot be reused for a confirmatory claim. Phase 11 did not load it.
- The supervised labels cover only the observed reactive branch action and `CONTINUE`; the pilot's two PPO episodes per penalty are far too short to establish learning or convergence. Only the smoke profile was run; multi-seed variability and cost-ablation effects are unresolved.
- The planner remains offline/non-default pending latency and decision-quality evidence. No held-out disturbance, final test, hardware transfer, continuous low-level RL, stacking, or large training sweep was performed.
- Before any quality claim, obtain authorized validation/calibration data and a new untouched confirmatory cohort, then evaluate more fresh roots with baseline failures, repeat PPO training seeds, and report actual trigger-decision latency. Do not tune against the Phase 09 test cohort.