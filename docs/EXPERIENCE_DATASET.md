# REWIND experience dataset schemas

**Current store schema ID:** `rewind-episode-store-v1`

**Legacy package schema ID:** `rewind-experience-v1`

**Status:** The current split-safe episode store collects and audits training-only clean, disturbed, and reactive-recovery branches. Phase 05 dynamics training and recorded-action rollout evaluation are documented in `docs/DYNAMICS_MODEL.md`; the frozen validation and test cohorts remain uncollected and untouched.

The first section below preserves the `rewind-experience-v1` nominal package contract used by the legacy `collect-dataset` command. The current `rewind-episode-store-v1` format is specified at the end of this document. Existing baseline and rescue-demo artifacts remain diagnostic outputs; they are not canonical training samples. In particular, they do not contain the full observation and reward for every transition, and branch trace state fields are recorded after the action even though `state_index` identifies the pre-action state. Do not convert those rows directly into transitions without reconstructing and validating both endpoint observations.

## Clock and sample unit

- One trajectory is one complete environment episode or one branch suffix. A paired experiment groups trajectories forked from the same seed and saved pre-event state.
- State `s[t]` is observed before requested action `a[t]`; the environment then applies executed action `u[t]` and returns `s[t+1]`, reward, and termination flags. A trajectory with `T` actions has exactly `T+1` states and `T` transitions.
- Arrays are indexed from zero. The first branch-suffix state is its saved origin state; store the absolute episode `origin_state_index` separately. For a full episode, one-based `control_step = t + 1`; for a branch suffix, `control_step = origin_state_index + t + 1`.
- Each transition must have both its actual pre-action observation and returned post-action observation. Never pair a post-action state with the same transition's pre-action index.

## Legacy `rewind-experience-v1` on-disk package

The canonical package is immutable and uses this layout:

```text
<dataset-root>/
  manifest.json
  trajectories/<trajectory_id>.json
  trajectories/<trajectory_id>.npz
  pairs/<pair_id>.json
```

`manifest.json` records `schema_id`, dataset ID, UTC ISO-8601 creation timestamp, source run IDs, full source commit, task ID, feature/action schema IDs, action bounds, control period, maximum episode steps, study thresholds (minimum lift, maximum grasp-relative drift, goal-distance threshold, final hold count), controller/config versions, seed split provenance, and included trajectory and pair counts. `feature_schema_id` is `fetchstate-31-v1`; `action_schema_id` is `fetch-action4-v1`. Compute `controller_config_hash` as SHA-256 over the canonical UTF-8 JSON serialization of the resolved controller configuration, with sorted keys and no insignificant whitespace. The manifest must state whether the source is development data. Never include a reserved evaluation seed until the evaluation protocol is frozen and an explicitly authorized evaluation run is made.

Load numeric payloads with `allow_pickle=False`. NPZ files contain only fixed-shape numeric or boolean arrays (no object arrays); use `float32` for learning features and actions. Any retained simulator snapshot is separate archival data in `float64`, never a model feature. Do not overwrite an existing dataset package.

## Trajectory metadata and arrays

Each trajectory JSON record contains:

| Field | Type / allowed values | Meaning |
|---|---|---|
| `schema_id` | string | Must equal `rewind-experience-v1`. |
| `trajectory_id` | unique string | Identifies this episode or branch trajectory. |
| `pair_id` | string or `null` | Shared grouping key for matched branches; `null` for unpaired trajectories. |
| `branch_role` | `nominal`, `clean_reference`, `disturbed_baseline`, `disturbed_recovery` | Identifies the policy/intervention path, not a target label. |
| `seed`, `split` | integer; `development` or `evaluation` | Original reset seed and authorized split. |
| `run_id`, `environment_id` | string | Source manifest run and environment (`FetchPickAndPlace-v4`). |
| `controller_version`, `controller_config_hash` | string | Frozen controller identity and SHA-256 of its canonical resolved configuration. |
| `origin_state_index`, `episode_step_count` | non-negative integer; positive integer | Absolute branch origin and `T`; use `0` for a full episode origin. |
| `event` | object or `null` | Complete scheduled event (`kind`, start step, duration, and parameters); `null` means explicit no-event control. |
| `valid`, `invalidation_reason` | boolean; string or `null` | Whether the episode passed schema/replay checks; required reason when false. |
| `episode_outcome` | object | Terminal labels described below. |
| `step_labels` | array of `T` objects | Transition-aligned categorical and boolean labels described below. |
| `recovery_triggers`, `recovery_handoffs` | arrays of objects | Complete trigger and skill-handoff log; empty when none occurred. |

Each paired record in `pairs/<pair_id>.json` contains the pair ID, seed, origin state index, challenged scenario/event, disturbed-baseline and disturbed-recovery trajectory IDs, an optional clean-reference trajectory ID, and the pair outcome. Disturbed baseline and recovery must share the same reset seed, saved pre-event prefix, and event schedule; the clean reference is explicitly no-event. Reject a pair if replay does not validate the shared boundary.

Each NPZ contains these arrays, where `T = episode_step_count`:

| Array | Shape and dtype | Alignment |
|---|---|---|
| `state_features` | `[T+1, 31]`, `float32` | Canonical named Fetch features for `s[0]` through `s[T]`. |
| `requested_actions` | `[T, 4]`, `float32` | Controller/policy request `a[t]` before intervention. |
| `executed_actions` | `[T, 4]`, `float32` | Normalized environment action `u[t]` actually passed to `step`. |
| `rewards` | `[T]`, `float32` | Reward returned by the environment for transition `t`. |
| `terminated` | `[T]`, `bool` | Environment `terminated` result for transition `t`. |
| `truncated` | `[T]`, `bool` | Environment `truncated` result for transition `t` (time-limit truncation is normal episode completion, not data corruption). |

All numeric values must be finite. Record and enforce the environment's actual action bounds in the manifest; do not assume bounds from this schema.

### Canonical state feature order

`state_features[t]` is exactly the following `FetchState` fields flattened in order. Positions and linear velocities are in metres and metres/second; angular rotation and velocity are in radians and radians/second; finger positions and velocities use metres and metres/second.

| Indices | Field | Width |
|---|---|---:|
| `0:3` | `gripper_position` | 3 |
| `3:6` | `object_position` | 3 |
| `6:9` | `object_relative_position` | 3 |
| `9:11` | `gripper_finger_positions` | 2 |
| `11:14` | `object_rotation` | 3 |
| `14:17` | `object_relative_velocity_m_s` | 3 |
| `17:20` | `object_angular_velocity_rad_s` | 3 |
| `20:23` | `gripper_velocity_m_s` | 3 |
| `23:25` | `gripper_finger_velocity_m_s` | 2 |
| `25:28` | `achieved_goal` | 3 |
| `28:31` | `desired_goal` | 3 |

These are public observation-derived features only. Use `FetchState.from_observation` conversion semantics, including conversion of Fetch's control-period-scaled velocity fields to SI rates. Redundant public fields are intentionally retained for a stable, named schema. Do not add simulator coordinates, MuJoCo state, force truth, event schedule, future branch outcome, or recovery outcome to `state_features`.

Action components are ordered `x`, `y`, `z`, `gripper` and remain normalized environment actions. Keep requested and executed actions distinct: gripper-opening interventions can override the gripper component, action delay can execute an older request, and physical-force interventions leave the action unchanged.

## Label definitions

### Transition labels

Every `step_labels[t]` describes the transition from `s[t]` through `u[t]` to `s[t+1]` and contains:

| Field | Type / allowed values | Meaning |
|---|---|---|
| `control_step` | positive integer | One-based environment control step. |
| `state_index` | non-negative integer | Absolute pre-action state index; equals `origin_state_index + t`. |
| `controller_stage` | string | Frozen baseline stage at action selection. |
| `recovery_skill` | `CONTINUE`, `STABILIZE`, `LOWER_REGRASP`, `RETRY_FROM_ABOVE` | Skill chosen for this request. |
| `recovery_stage` | string or `null` | Active skill stage, if applicable. |
| `event_active` | boolean | Whether the scheduled intervention was active during this control step. |
| `event_kind` | `none`, `lateral_force`, `gripper_open`, `action_delay` | Event family for this transition. |
| `next_goal_in_threshold`, `next_has_lifted`, `next_native_is_success` | boolean | Facts for `s[t+1]`; native success remains distinct from study success. |
| `eventual_study_failure` | boolean or `null` | Target-only outcome copied from the completed trajectory; `null` for incomplete/invalid data. |

`eventual_study_failure` is an eventual episode outcome, not a claim that failure occurs within a fixed future horizon. Never use it or any other future label as a model input.

For `lateral_force`, event parameters retain the signed three-vector in newtons and verified target body name. For `gripper_open`, retain the normalized override and fixed interval. For `action_delay`, retain delay and duration in control steps. Event truth is provenance/supervision, not an observation available to a policy or failure predictor unless a separate experiment explicitly studies known interventions.

### Episode outcome labels

`episode_outcome` contains:

- `status`: `complete` or `incomplete`; only complete, valid episodes receive a boolean `study_success` and `eventual_study_failure`.
- `study_success`: the frozen project criterion—measured lift of at least `0.05 m` with grasp-relative drift no more than `0.04 m`, and object-goal distance strictly below the environment threshold for the final five consecutive control steps. Keep the actual configured threshold and hold count in the manifest.
- `eventual_study_failure`: logical inverse of `study_success` for a complete, valid episode; `null` otherwise. Copy this target to each transition only for training/evaluation targets, never as an input feature.
- `native_is_success_any` and `native_is_success_final`: Gymnasium's native signal, reported separately and never substituted for `study_success`.
- `final_hold_consecutive_steps`, `final_goal_distance_m`, `failure_stage`, and `failure_reason`: terminal diagnostics. A missing controller-specific failure reason does not change the study label.

An incomplete/invalid run has `valid: false`, `study_success: null`, `eventual_study_failure: null`, and an explicit `invalidation_reason`; it must not be silently labeled as failure. For valid completed data, `valid` is `true` and `invalidation_reason` is `null`.

### Paired recovery-effect labels

Assign a pair outcome only when the disturbed-baseline and disturbed-recovery branches share a verified origin and identical fixed event schedule. The pair JSON records both branch `study_success` values and one `pair_outcome`:

| Baseline study outcome | Recovery study outcome | Pair label |
|---|---|---|
| success | success | `mild` |
| failure | success | `recoverable` |
| failure | failure | `unrecoverable` |
| success | failure | `recovery_harm` |

An explicit no-event pair is labeled `no_event_control`, not a disturbance-effect class. Do not infer a rescue from a recovery branch alone: `recoverable` requires the paired baseline failure and recovery success. Each `recovery_triggers` entry retains step, measured displacement, sustained-step count, remaining horizon, and selected skill. Each `recovery_handoffs` entry retains step, skill, result (`stabilized`, `verified_regrasp`, `timeout`, or `stage_timeout:<stage>`), and return to `CONTINUE`. A skill-level success is not task-level study success.

## Provenance, splits, and validation

- Keep all trajectories from one seed/scenario/pair together when assigning splits. Never put sibling branches or the clean reference for a pair in different splits.
- The pinned evaluation seeds remain sealed until an evaluation protocol is separately frozen. The current Phase 03 action-delay recovery behavior is not tuned; such trajectories, if later collected, must be tagged as exploratory and excluded from recovery-efficacy claims until protocol and tuning are complete.
- Before accepting a trajectory, validate array shapes/dtypes, finiteness, action bounds, `T+1` states versus `T` transitions, label lengths, observation-to-`FetchState` consistency, final outcome recomputation, event timing, and replayable paired branch origin.
- Keep immutable source run IDs and all configuration/version identifiers. Do not pool repeated branches as independent seeds when reporting statistical performance.

## Legacy collector boundary

`python -m rewind collect-dataset` writes unperturbed nominal episodes from the frozen development seed list as `rewind-experience-v1`. It records both endpoint observations and complete nominal transition fields at the environment boundary. It remains a supported legacy interface and is not the current split-safe store.

## Current `rewind-episode-store-v1` format

Collect with `python -m rewind collect --profile smoke|pilot|research`; the root counts are respectively 1, 30, and 200. `python -m rewind audit-data` audits the most recent store, or accepts an explicit `--dataset` path. Pass `--output <store-directory> --resume` to resume append-only collection. The `research` profile is opt-in and is not run by default.

### Package layout and manifest

```text
<store>/
  store.json
  splits.json
  manifest.jsonl
  snapshot_index.jsonl
  labels.jsonl
  pairs.jsonl
  attempts.jsonl
  technical_failures.jsonl
  selection.json
  scalers.json
  episodes/<trajectory_id>/record.json
  episodes/<trajectory_id>/arrays.npz
  snapshots/<root_scene_id>/<snapshot_id>.npz
```

`manifest.jsonl` has one record per complete stored trajectory. Each row includes the schema ID, deterministic trajectory ID, root scene ID and seed, split/cohort, branch role and policy, event metadata, parent trajectory ID, zero-based absolute `branch_step` (or `null` for a clean root), final study outcome, transition/observation counts, payload path, and SHA-256. A branch is stored as a complete episode with its common clean prefix and alternative suffix, so every branch retains `T+1` state rows and `T` transitions. `record.json` is the metadata sidecar for that row.

`snapshot_index.jsonl` records snapshot ID, root, split, phase, zero-based state index, relative path, and SHA-256. Snapshot archives contain simulator/controller restoration state and must never be treated as learner input. `labels.jsonl` contains separately stored loss-onset, forecast, and censor records. `pairs.jsonl` contains paired disturbed-baseline/reactive-recovery outcomes. Attempted cases are recorded in `attempts.jsonl`; simulator/technical exceptions are additionally isolated in `technical_failures.jsonl` and never converted to negative task labels.

### Episode array names, shapes, units, and visibility

For `T` environment actions, load NPZ with `allow_pickle=False`. The episode arrays have the exact versioned names below; object arrays and extra arrays are rejected.

| Array | Shape and dtype | Meaning / units | Learner input? |
|---|---|---|---|
| `observations` | `[T+1, 31]`, `float32` | Public `FetchState` features at `s[0]` through `s[T]`; units follow the legacy feature table above. | Yes, only through `derive_model_inputs`. |
| `requested_actions` | `[T, 4]`, `float32` | Requested normalized `x`, `y`, `z`, gripper action at `a[t]`. | No; supervision/archive only. |
| `applied_actions` | `[T, 4]`, `float32` | Normalized action actually passed to the environment after any configured override/delay. | No; supervision/archive only. |
| `rewards` | `[T]`, `float32` | Environment scalar reward for transition `t`. | No; supervision/archive only. |
| `terminated`, `truncated` | `[T]`, `bool` | Native episode-ending and time-limit flags for transition `t`. | No. |
| `native_is_success` | `[T]`, `bool` | Gymnasium native success signal, distinct from study success. | No. |
| `controller_stages` | `[T]`, fixed-width Unicode | Scripted controller stage associated with action selection. | No. |
| `recovery_skills` | `[T]`, fixed-width Unicode | `CONTINUE`, or the observable-state recovery skill for that transition. | No. |
| `event_active` | `[T]`, `bool` | Whether the manifest's fixed event was active during the transition. | No; never inferred from an online observation. |
| `verified_lift` | `[T+1]`, `bool` | Controller's measured lift flag, derived from public positions and grasp-relative motion. | No; target/label provenance only. |

All floating arrays must be finite and `float32`; all action values are checked against the runtime environment's actual bounds. The feature order is the existing 31-wide table in this document: positions in metres, linear velocities in metres/second, rotations/angular velocities in radians/radians/second, finger positions/velocities in metres and metres/second, and goals in metres. Rewards are unitless environment values; action components are normalized. Event start/duration and branch indices use control steps; a `gripper_open` override is a normalized action in `[-1, 1]`.

The positive input allowlist is exactly the ordered `FEATURE_ALLOWLIST`: `gripper_position`, `object_position`, `object_relative_position`, `gripper_finger_positions`, `object_rotation`, `object_relative_velocity_m_s`, `object_angular_velocity_rad_s`, `gripper_velocity_m_s`, `gripper_finger_velocity_m_s`, `achieved_goal`, and `desired_goal`. These fields total 31 features and come only from the public observation adapter. `derive_model_inputs` accepts only the `[N, 31]` observation matrix; it cannot receive actions, outcomes, event schedules, seeds, branch metadata, future labels, snapshots, or simulator internals. The stored transition arrays are available for offline supervision but are not implicitly concatenated into online observations.

### Frozen root split and training-only scaling

Before variant generation, `splits.json` freezes a stable hash mapping for candidate root IDs `root-0002000` through `root-0003199`. It hashes `rewind-phase04-root-split-v1:<root_scene_id>` with SHA-256 and assigns buckets modulo 100 as 70% train, 15% validation, and 15% test. The complete canonical JSON manifest includes the salt, per-root group, and SHA-256 checksum. All clean/perturbed siblings, recovery pairs, windows, and branches inherit the root's one split; audits reject cross-split roots.

The validation calibration subset is a deterministic 20% of validation roots, selected by a second stable hash; it is reserved and not collected by the pilot. Fresh held-out disturbance roots `root-5000000` through `root-5000019` are recorded separately in the test cohort and are not reset or simulated during pilot collection. The frozen Phase 01 demo seed list is outside the candidate pool. The reserved final evaluation seed list is never loaded. `selection.json` documents train-only airborne-goal filtering, reserved roots, and the absence of evaluation-seed access.

`scalers.json` contains observation-feature mean/std fitted over training trajectories only, the exact training root/trajectory IDs, observation count, and a digest over the training observations. `audit-data` recomputes those statistics and the digest from the train split and rejects any validation/test IDs in the scaler provenance.

### Loss-of-grasp onset and forecast labels

`configs/failure_labels.toml` freezes `H=10`, minimum verified lift `0.05 m`, relative drop `0.05 m`, physical separation `0.04 m`, and a three-state sustained condition. Labels are derived offline from the public observation trace. A loss is considered only after the controller's verified lift and a measured height increase of at least the configured minimum. The reference is the object-to-gripper relative position at the first verified-lift state. A loss condition requires the object's relative vertical position to fall at least `0.05 m` below that reference and the Euclidean relative-position displacement to be at least `0.04 m` for three consecutive states. `onset_state_index` and `onset_control_step` identify the first qualifying state, not the later third-state confirmation.

`loss_of_grasp_forecast` rows are generated only for verified-held states before onset with at least `H` complete future transitions. A positive means onset is in states `s[t+1]` through `s[t+H]` during baseline continuation. Windows crossing an active scheduled disturbance, windows after onset, reactive/recovery-policy trajectories, and right-censored tail windows are excluded. Post-disturbance windows are eligible only after the event ends and while the recorded policy continues the frozen baseline; no future disturbance schedule is exposed as an input. Onsets are recorded separately from forecasts in `labels.jsonl`.

`loss_of_grasp_censor` rows distinguish `missed_initial_grasp`, `no_verified_lift`, `intentional_release`, `recovery_intervention`, `task_timeout`, `task_termination`, and insufficient-future cases. A missed initial grasp never becomes a loss-of-grasp positive; task time limits censor tail windows rather than becoming failure targets. The current scripted policy has no intentional-release stage; gripper-opening disturbances remain event metadata and are not classified as voluntary policy releases.

### Pilot generation and audit gate

The pilot selects 30 fresh train roots meeting the public airborne-goal criterion. Each root gets a clean baseline episode and snapshot branches before interaction, during interaction, and at verified-lift offsets 0, 4, and 8 control steps. Each available snapshot produces a paired one-step gripper-opening disturbed-baseline and reactive-recovery branch. Failed task outcomes remain in the episode manifest; technical execution failures are recorded separately. No full video is saved.

The collector reports pilot disk/CPU observations and extrapolations for 200 and 500 roots before any expansion. The audit checks root isolation and split checksum, first/last `T+1`/`T` alignment, finite arrays, snapshot and payload digests, deterministic IDs, train-only scalers, no future-feature leakage, paired branch integrity, and both positive and negative training forecast classes. `audit-data` also reruns a clean training episode and compares the full observation/action/reward/flag arrays to verify deterministic regeneration. Held-out and official evaluation roots remain sealed until the evaluation protocol is frozen.