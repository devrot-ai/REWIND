# REWIND project contract

## Purpose and phase boundary

REWIND is a simulation-only research project investigating whether a compact learned world model can predict manipulation failures and compare recovery actions from identical starting states. The benchmark task is Gymnasium Robotics `FetchPickAndPlace-v4`; no hardware or paid service is required. Phase 00 established the environment contract. Phase 01 adds a deterministic scripted controller and a fixed development subset. Phase 02 adds deterministic snapshots, rewind, and isolated branches. Phase 03 adds controlled disturbances and observable-state recovery skills. Phase 04 adds a split-safe episode store and a 30-root training pilot; no learned policy, model, or training loop exists yet.

Phase 00 establishes the local simulator, task registration, deterministic smoke procedure, configuration validation, and run metadata. Smoke actions are all-zero environment actions and are only a runtime check; they are not a controller or evidence of task competence. Phase 01 controller inputs come from the public observation mapping; simulator timing and the environment's documented goal threshold are run metadata, not hidden state supplied to a learned policy.

## Simulation and action contract

- Register Gymnasium Robotics explicitly before looking up or creating the task.
- Use only `FetchPickAndPlace-v4`, created with `max_episode_steps=100`. A missing registration or creation failure is an error; do not substitute another environment.
- The smoke diagnostic resets with the requested seed (default `42`), checks finite reset observations, then applies exactly ten zero actions that are checked against the actual action-space bounds. It checks every returned observation for finite numeric values.
- Distances are measured in metres and time in seconds. Environment actions are normalized action-space values; record and validate the actual Gymnasium bounds rather than assuming them.
- The default doctor and smoke paths do not request rendering. `python -m rewind rgb` is a separate optional diagnostic and must close its environment whether it succeeds or fails.
- Report the MuJoCo model timestep, substeps per environment action, and effective control frequency, where control period is timestep multiplied by substeps.

## Phase 01 controller and task subset

- The named `FetchState` adapter maps the 25-value Fetch observation to named gripper, object, relative-position, finger, rotation, velocity, and goal fields. The object position must equal `achieved_goal`; relative position must equal object position minus gripper position.
- The installed Fetch implementation emits the velocity fields multiplied by the environment control interval. `FetchState` divides relative-object, angular, gripper, and finger velocity fields by that interval to report SI rates. Positions remain metres.
- The environment action space is used at runtime and has bounds `[-1, 1]^4` in the verified installation. Fetch scales the first three normalized action components by `0.05 m`; the gripper control is relative to finger joint position. Positive gripper action opens and negative closes, confirmed with a simulator-step regression test.
- The initial object and goals come from the unchanged environment reset. A seed is accepted into the custom airborne-goal subset only when `desired_goal.z - initial_object.z >= 0.10 m`. Selection examines observation data, stops at the configured 300 candidate-seed cap, and records accepted and rejected candidates. The development list is `configs/development_seeds.json`; the separate reserved list is `configs/evaluation_seeds.json`.
- The evaluation list is selected from a disjoint seed range and is not run through the controller in Phase 01. The baseline verifies selected seed IDs against both frozen files before executing development episodes.
- Controller stages, in order, are approach above cube, open, descend, close, settle, lift, transport, and hold. Stage timeout, minimum dwell, tolerance, position gain, action scale, lift criteria, and gripper commands are in `configs/controller.toml`. The controller never releases the cube at the airborne goal; it holds the grasp through the episode end.
- A measured lift requires at least `0.05 m` object-height increase while object-to-gripper relative position remains within `0.04 m` of its measured grasp reference. Study success is fixed as a measured lift followed by object-goal distance strictly below the environment's `0.05 m` threshold for the final five consecutive control steps. Gymnasium's native `is_success` is recorded separately. Failure stage and reason are logged.
- `python -m rewind baseline --episodes 20 --seed 100` writes a per-episode CSV, per-step diagnostic CSV, seed-selection JSON, and run manifest in a unique ignored run directory. `phase01-scripted-v1.1` is the frozen Phase 01 controller. Do not execute the reserved final evaluation set until its evaluation protocol is frozen and documented.

## Phase 02 rewind and branch contract

- A simulator snapshot is captured at the boundary before `a[t]` is applied. It stores both MuJoCo `mjSTATE_INTEGRATION` and `mjSTATE_FULLPHYSICS` vectors at full `float64` precision, the complete `s[t]` Fetch observation, desired goal, model fingerprint and parameter overrides, exact Python/platform/package/MuJoCo versions, simulator time, TimeLimit counter and remaining horizon, wrapper state, environment and space RNGs, controller state/timers, pending actions, action prefix, and disturbance schedule.
- Dynamic model overrides (`body_mass`, `body_inertia`, `geom_friction`, and gravity) are stored separately from the static model fingerprint. The fingerprint includes model dimensions, named static model arrays and solver/integrator options. Restore rejects schema, task, fingerprint, wrapper, state-size, or version mismatches.
- Snapshot artifacts use compressed NumPy `.npz` arrays plus JSON metadata. Loading always uses `allow_pickle=False`; do not deserialize pickle or accept object arrays. Simulator state remains `float64`; action histories are stored as normalized `float32` actions and are not ML features.
- Exact state injection uses `mj_setState`, refreshes derived MuJoCo values with `mj_forward`, then reapplies saved integration auxiliaries. The saved observation is returned unchanged as the policy's `s[t]`. A replay suffix must still validate each observation, reward, goal, native success flag, termination/truncation, and MuJoCo state at absolute tolerance `1e-8`.
- If direct state injection fails that next-transition check, use the labeled deterministic fallback: reset the same seed and execute the full recorded action prefix without an extra physics step. The fallback verifies wrapper/time boundary, RNG, saved observation, model overrides, and both MuJoCo state vectors before continuing. Phase 03 extends fallback replay to scheduled events and the requested-action delay queue; unsupported or malformed schedules remain errors.
- `python -m rewind replay-check --seed 100 --episodes 5` uses only the pinned development subset, capturing before-contact, during-finger-closure, and verified-transport snapshots when reached. It checks same-action suffix replay and closed-loop controller replay for up to 20 steps per checkpoint.
- At the first measured-grasp transport snapshot, branch A continues the frozen controller and branch B opens the gripper with zero Cartesian motion. Run both execution orders; verify the source, origin snapshot, and already-run sibling branch remain unchanged, and compare paired histories. The command writes snapshot `.npz` files, `replay-comparisons.csv`, `branch-history.csv`, seed selection, and a run manifest beneath its immutable run ID.
- Phase 02 did not change the frozen Phase 01 policy or consume reserved evaluation seeds. It collected no training data and did not implement learned dynamics, failure prediction, or recovery optimization.

## Phase 03 disturbance and recovery contract

- A schedule contains at most one event family at a time: `lateral_force`, `gripper_open`, or `action_delay`; an empty schedule is the explicit no-event control. Event start is a one-based control-step index, before that action is applied. The event step, duration, and parameters are fixed from a clean reference and remain identical for both branches in a pair.
- A cube force uses MuJoCo `xfrc_applied` in physical newtons on the body resolved by exact name (`object0`). The adapter verifies the resolved body name, positive mass, and collision geometry. `duration_steps` counts environment control steps, each covering the environment's physics substeps; the force is restored/cleared in `finally` after each active step, including exceptions.
- `gripper_open` overrides only the requested normalized gripper component during its fixed control-step window. The trace retains requested and executed actions separately so this intervention is observable and does not rewrite the baseline request.
- `action_delay` is configured in control steps. The FIFO starts with neutral actions, accumulates the preceding requested actions before the scheduled start, then executes the oldest queued request during the delay window. The FIFO is captured in snapshot `pending_actions`, reconstructed by prefix replay, recorded in branch traces, and explicitly cleared when the event ends; the branch summary reports any queued requests discarded at that boundary.
- The `action_delay` family is reserved from the default force/open development sweep for later generalization testing. Its simulator behavior and snapshot restoration are tested, but its recovery outcomes are not tuned or included in the Phase 03 rescue claims.
- The recovery interface consumes only the named `FetchState` observation, baseline-controller memory, and remaining episode horizon. It never uses simulator object coordinates, force truth, or any learned/fabricated probability to select an action. `CONTINUE` delegates to the frozen controller; `STABILIZE`, `LOWER_REGRASP`, and `RETRY_FROM_ABOVE` emit clipped actions with eligibility checks, stage limits, an overall timeout, and handoff to the baseline.
- `LOWER_REGRASP` requires a lifted, nearby object with stable relative motion. `RETRY_FROM_ABOVE` handles a low or moving object, waits for observed motion to settle when falling, and requires actual gripper opening, descent, closing, and measured lift with stable object-to-gripper offset before declaring recovery. No skill resets the simulator or adds time to the episode.
- The reactive trigger requires relative object-to-gripper displacement of at least `0.025 m` for three consecutive control observations and applies a 15-step cooldown. Every trigger and selected skill is recorded. Study success remains the Phase 01 rule: observed lift plus goal distance below the environment threshold for the final five consecutive control steps; native `is_success` is separate.
- `python -m rewind rescue-demo --seed 100` first runs a clean reference to choose the first post-lift event step, then forks clean, disturbed-baseline, and recovery runs from the same exact action prefix. The default force sweep is `0.5, 2, 5, 10, 20 N` with three-control-step pulses (the executor safety limit is `25 N`); opening pulses of the same duration are separately scheduled at first-transport `+1` and `+4` control steps. Its bounded search uses only `configs/development_seeds.json`, includes an explicit no-event control, and evaluates at least three eligible development seeds when available before stopping after rescue and failed-rescue cases are found. It does not read or run the reserved evaluation split.
- The demo writes a strength/regime table, clean reference, disturbed baseline/recovery traces, separate failed baseline/recovery traces, the complete event schedule and branch indices, recovery triggers/handoffs, seed-selection evidence, and a run manifest beneath the unique run ID. It reports final hold status, final gripper-object distance, and remaining horizon for both successful and failed recovery branches.

## Clock, data, and precision

The clock convention is fixed: state `s[t]` is observed before action `a[t]`; that action produces state `s[t+1]`. A trajectory containing `T` actions therefore contains `T+1` observations. Any later dataset or model code must preserve this indexing without shifting labels.

Store MuJoCo simulator snapshots as `float64` and separate from `float32` machine-learning features. Do not silently cast snapshots into the model representation or use hidden simulator state to improve a learned policy; define and test each representation boundary explicitly.

The legacy nominal dataset contract is `rewind-experience-v1`; the current split-safe episode-store contract is `rewind-episode-store-v1`. Both formats and the label protocol are documented in `docs/EXPERIENCE_DATASET.md`. Existing baseline and rescue-demo traces are diagnostic artifacts, not canonical transitions. `src/rewind/dataset.py` retains the nominal development collector; `src/rewind/experience_collection.py` writes the current episode store and branches only from training roots.

## Phase 04 dataset collection and evaluation-split contract

- `python -m rewind collect --profile smoke|pilot|research` collects 1, 30, or 200 train roots. The research profile is opt-in. The legacy `collect-dataset` command remains for the frozen development-seed package and is not mixed into this store.
- Before any variants are generated, `splits.json` freezes the stable SHA-256 root mapping and checksum. All trajectories, branch siblings, paired alternatives, labels, and windows inherit the one root group. The pilot runs only train roots; a deterministic validation calibration subset and fresh held-out disturbance test roots are recorded but untouched. Development demonstration roots and the reserved final evaluation seed list are excluded and never loaded.
- Store transition alignment is `observations[T+1,31]`, requested/applied actions `[T,4]`, rewards/native flags/controller stages/event flags `[T]`, and verified-lift supervision `[T+1]`. Simulator snapshots are separately compressed/indexed archival state and never enter `derive_model_inputs`.
- Learner observations are made only from the positive allowlist of public `FetchState` features. Future actions, labels, study outcomes, seeds, branch outcomes, event schedules, simulator internals, and snapshots are supervision/provenance only. Scalers are fitted and revalidated against training rows only.
- Loss-of-grasp onset requires a configured verified lift, a sustained `0.05 m` relative vertical drop plus `0.04 m` physical relative separation for three states. The label records the first qualifying state, not confirmation; the next-10-step target ignores onset/post-onset, active-intervention, recovery-policy, and right-censored windows. Missed initial grasp, intentional release, and time-limit censoring remain distinct from loss positives.
- Episode records are append-only with checksummed array payloads; snapshot payloads are separately indexed and checksummed. `--resume` recovers committed episode records without duplicate trajectory IDs. Technical errors have a separate JSONL table and never become task-negative labels. Full video is not saved by default.
- `python -m rewind audit-data` checks split isolation, payload/snapshot checksums, finite values, first/last alignment, model-input leakage, training-only scaling, paired branch integrity, both forecast classes, and a regenerated clean episode's array digest. The audit never runs held-out or official evaluation roots.

## Reproducibility and artifacts

Each CLI invocation creates a unique immutable run ID and a manifest under `artifacts/runs/<run-id>/run.json`. The manifest records the command, resolved configuration, seed (or `null`), package/Python/platform versions, status, result, error if any, and artifact paths. Never reuse a run ID or overwrite a prior run directory. Keep generated datasets, videos, checkpoints, and run artifacts out of Git; `.gitignore` covers the standard artifact locations and file types.

Use the checked-in Windows/Python 3.11 lock for the verified local dependency resolution. Runtime defaults are CPU-first and use one worker; PyTorch, UI, and paid APIs are not Phase 00 dependencies. Rendering image support is a separate optional extra.

## Windows 11 setup and gate

Run these commands from the REWIND repository root in PowerShell. Python 3.11 x64 is selected explicitly; do not rely on the system's default Python launcher version.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock-win-py311.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m rewind doctor
.\.venv\Scripts\python.exe -m rewind smoke --seed 42
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m rewind baseline --episodes 20 --seed 100
.\.venv\Scripts\python.exe -m rewind replay-check --seed 100 --episodes 5
.\.venv\Scripts\python.exe -m rewind rescue-demo --seed 100
```

The lock includes the development test runner and optional Pillow dependency for the RGB diagnostic. The standard gate above does not test rendering. To explicitly test an RGB frame after setup, run:

```powershell
.\.venv\Scripts\python.exe -m rewind rgb --seed 42
```

The RGB diagnostic writes its PNG beneath its unique ignored run directory. For a fresh dependency resolution instead of the recorded lock, use `py -3.11 -m pip install -e ".[dev,render]"` in a new virtual environment, then record and review the newly resolved versions before updating the lock.