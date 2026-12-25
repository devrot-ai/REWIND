# REWIND status

**Phase:** 03 — Disturbances and recovery skills

**Status:** PASS — Phase 00–02 core gates and the Phase 03 disturbance, recovery, and paired-rescue gates passed on Windows; reserved evaluation seeds remain sealed.

**Platform:** Windows 11 Home Single Language, CPython 3.11.9 x64 (AMD64); Python reports `Windows-10-10.0.26300-SP0`.

**Previous core gate:** Phase 00–02 core commands were rerun on Windows for Phase 03 final integration; doctor, smoke, frozen baseline, replay-check, tests, and `pip check` all passed. See the Phase 03 verification below.

## Implemented

- Added `FetchState`, a named adapter for the installed 25-value Fetch observation. It validates `object_position == achieved_goal` and `object_relative_position == object_position - gripper_position`; velocity observations are divided by the control interval before being exposed in SI units.
- Added the deterministic `phase01-scripted-v1.1` controller with approach-above, open, descend, close, settle, lift, transport, and hold stages. Proportional Cartesian commands are clipped against the environment's actual action bounds. Each stage has configured timeout, dwell, and tolerance; measured lift and stable relative object-to-gripper motion are required before transport.
- Confirmed and tested the Fetch gripper sign in the actual simulator: positive action opens and negative action closes. The normalized XYZ scale is `0.05 m` per action component; observed control period is `0.040 s`.
- Defined the custom airborne-goal subset without modifying Fetch's goal sampler: accept a reset only if goal height is at least `0.10 m` above initial object height. Candidate attempts are capped at 300, and accepted/rejected seeds are recorded.
- Pinned development and reserved evaluation seed lists in `configs/development_seeds.json` and `configs/evaluation_seeds.json`. The baseline checks that subsequent seed selection matches these lists; the evaluation controller was not run.
- Added CLI command `python -m rewind baseline --episodes 20 --seed 100`, per-episode and per-step CSVs, selection metadata, native success fields, study success criteria, and run manifests. The cube remains grasped at the airborne goal.
- Added `SimulatorAdapter` and safe `.npz` snapshots containing `mjSTATE_INTEGRATION`, `mjSTATE_FULLPHYSICS`, checked auxiliary MuJoCo variables, model overrides, goal, time/horizon, wrapper and RNG state, exact last observation, pending actions, action prefix, and optional disturbance schedule. Snapshots reject incompatible model fingerprints, versions, task layouts, and state sizes; loading does not use pickle.
- Added validated scripted-controller memory export/import and `python -m rewind replay-check`, including 20-step same-action and closed-loop comparisons at pre-contact, finger-closure, and verified-transport checkpoints.
- Implemented deterministic reset-plus-action-prefix replay after direct `mj_setState` restoration proved transition-unstable in this MuJoCo build. The fallback runs the recorded prefix without an extra physics step and verifies the boundary before replaying or branching.
- Added paired continue/open-gripper branch histories, both execution orders, and source/snapshot/sibling isolation checks. At the Phase 02 gate, disturbances and learned dynamics were still out of scope.
- Updated `README.md`, `docs/CONTRACT.md`, and this status record. No learned policy, world model, or training loop has been added.

## Baseline results

- Initial run `20261225T152438-55aa8ed28939452e89826d51c817aa28` completed **20/20 study successes** from the deterministic seed selection; its accepted and rejected candidates were pinned before the repeat. A hold-timeout consistency correction was made without changing controller gains or targets; the controller was versioned `phase01-scripted-v1.1` and rerun.
- Frozen-list repeat `20261225T152616-c88ef744a3f24e129e369f7828bd6d10` again completed **20/20 study successes** on exactly the same development seeds. The 16/20 engineering target was exceeded in each executed run; these are development results, not evidence of generalization.
- Final gate baseline `20261225T152927-e8c714ca5f644edab76e8b232b8e01bd` completed **20/20 study successes** on the same frozen development seeds. Seed `102` reached the hold stage at step 26 and ended at step 100 with `0.014 m` goal error and 76 consecutive in-threshold steps.
- Development accepted seeds: `102, 105, 106, 108, 111, 112, 117, 118, 119, 126, 128, 129, 133, 137, 139, 144, 146, 149, 160, 161`. Rejected candidate IDs are pinned in the split file; accepted/rejected goal-height deltas are in each run's `seed-selection.json`.
- Reserved evaluation seeds: `1000003, 1000007, 1000017, 1000018, 1000020, 1000022, 1000023, 1000024, 1000025, 1000029, 1000032, 1000036, 1000037, 1000039, 1000041, 1000043, 1000046, 1000047, 1000050, 1000052`. They remain sealed; **0 evaluation controller runs**.
- Study success was fixed as a measured object lift of at least `0.05 m` with relative drift no more than `0.04 m`, followed by object-goal distance strictly below the native `0.05 m` threshold for the final five consecutive control steps. Gymnasium's native `is_success` is recorded separately in the episode CSV.
- Successful trace from seed `102`: approach step 1; open step 4; descend step 6; close step 9; settle step 12; lift step 14; verified lift/transport step 16; hold at goal step 26; final hold at step 100. At step 100 the object-goal error was `0.014 m`, with `76` final consecutive in-threshold steps. No failing episode occurred, so there is no failing trace to report.

## Phase 01 verification (historical)

- `.\.venv\Scripts\python.exe -m rewind doctor`: PASS; `FetchPickAndPlace-v4` registered with a 100-step limit. Manifest: `artifacts/runs/20261225T152641-6d4c0bc1ddbe4c6e9ff9575a19a071c6/run.json`.
- `.\.venv\Scripts\python.exe -m rewind smoke --seed 42`: PASS; 10 finite zero actions, actual action bounds `[-1, 1]^4`, timestep `0.002 s`, 20 MuJoCo substeps, 25 Hz. Manifest: `artifacts/runs/20261225T152641-478cb8c0d6054fbf867b2e1a8a664714/run.json`. Rendering was not exercised in this final gate; the optional RGB diagnostic had passed during Phase 00.
- `.\.venv\Scripts\python.exe -m pytest -q`: **17 passed, 0 failed, 0 skipped**. Includes original Phase 00 regressions plus state mapping/scaling, action bounds and finger direction, stalled-stage timeout, no premature lift, transient-vs-final hold, malformed config, and deterministic repeated execution.
- `.\.venv\Scripts\python.exe -m pip check`: PASS, no broken requirements. `git diff --check`: PASS.

## Phase 01 artifacts and limitations (historical)

Final gate run manifests: baseline `artifacts/runs/20261225T152927-e8c714ca5f644edab76e8b232b8e01bd/run.json`; doctor `artifacts/runs/20261225T152940-53956f167bfc4ea1a7d730c9745fcce3/run.json`; smoke `artifacts/runs/20261225T152940-8c27dabf6d2b4847a5dabb7819fd250e/run.json`. The final test command reported **17 passed, 0 failed, 0 skipped**; `pip check` reported no broken requirements. No gate failures occurred, so no fixes or failure-driven reruns were required.

Changed project files for this phase: `README.md`, `docs/CONTRACT.md`, `docs/STATUS.md`, `configs/controller.toml`, `configs/development_seeds.json`, `configs/evaluation_seeds.json`, `src/rewind/cli.py`, `src/rewind/baseline.py`, `src/rewind/control_config.py`, `src/rewind/controller.py`, `src/rewind/state.py`, `tests/test_baseline.py`, `tests/test_controller.py`, and `tests/test_state.py`. The existing untracked `src/rewind.egg-info/` directory was not changed.

- Initial run artifacts: `artifacts/runs/20261225T152438-55aa8ed28939452e89826d51c817aa28/{run.json,baseline-episodes.csv,baseline-trace.csv,seed-selection.json}`.
- Frozen-list repeat artifacts: `artifacts/runs/20261225T152616-c88ef744a3f24e129e369f7828bd6d10/{run.json,baseline-episodes.csv,baseline-trace.csv,seed-selection.json}`. Generated outputs remain ignored by Git.
- Final gate baseline artifacts: `artifacts/runs/20261225T152927-e8c714ca5f644edab76e8b232b8e01bd/{run.json,baseline-episodes.csv,baseline-trace.csv,seed-selection.json}`.
- The benchmark covers only this scripted policy and the curated airborne-goal subset under seeded nominal Fetch conditions. No disturbances, learned dynamics, failure prediction, or held-out controller evaluation were run. These 20-episode runs are reproducibility checks, not independent generalization estimates.
- The previously present untracked `src/rewind.egg-info/` directory was not modified or removed.

## Historical Phase 01/02 reproduction and handoff

From the repository root in PowerShell, run `.\.venv\Scripts\python.exe -m rewind baseline --episodes 20 --seed 100`. The core gate is `.\.venv\Scripts\python.exe -m rewind doctor`, `.\.venv\Scripts\python.exe -m rewind smoke --seed 42`, `.\.venv\Scripts\python.exe -m pytest -q`, and `.\.venv\Scripts\python.exe -m pip check`.

Phase 01 remains frozen at `phase01-scripted-v1.1`; Phase 02 added replay/branch checks without changing it. At the Phase 02 handoff, controlled disturbances and experience collection were the planned next phase; Phase 03 results are recorded below. Do not run the reserved evaluation list until its protocol is frozen.

## Latest revalidation — 2026-12-25

- `doctor`: PASS on CPython 3.11.9 x64; `FetchPickAndPlace-v4` registered with a 100-step limit. Manifest: `artifacts/runs/20261225T153328-6f59c90bfd8945b380b81d31db9b6533/run.json`.
- `smoke --seed 42`: PASS; 10 finite zero actions, actual action bounds `[-1, 1]^4`, timestep `0.002 s`, 20 substeps, 25 Hz. Rendering was not tested in this gate. Manifest: `artifacts/runs/20261225T153335-ec56dd85b20748a8b08949bf62b34372/run.json`.
- `baseline --episodes 20 --seed 100`: PASS; `phase01-scripted-v1.1` achieved 20/20 study successes on the pinned development seeds. Seed 102 ended at step 100 with `0.014 m` goal error and 76 consecutive in-threshold steps. Evaluation seeds remain unrun.
- `pytest -q`: 17 passed, 0 failed, 0 skipped. `pip check` and `git diff --check`: PASS.
- Baseline artifacts: `artifacts/runs/20261225T153352-da2a0f835f61410ab8a1eb91abfe8933/{run.json,baseline-episodes.csv,baseline-trace.csv,seed-selection.json}`.

## Phase 02 verification — 2026-12-25

- **Phase 02 status: PASS.** Verified on Windows with CPython 3.11.9 x64, Gymnasium 1.4.0, Gymnasium Robotics 1.4.3, MuJoCo 4.2.0, and NumPy 2.4.6. (The interpreter reports Windows build `10.0.26300`; no Linux run is used as Windows evidence.)
- Exact replay command: `python -m rewind replay-check --seed 100 --episodes 5`, from the activated project virtual environment. It used development seeds `102, 105, 106, 108, 111`, captured 15 snapshots across before-contact, finger-closure, and verified-transport checkpoints, and passed **30/30** same-action and closed-loop suffix comparisons over up to 20 steps at absolute tolerance `1e-8`.
- Direct `mj_setState` restoration diverged on the first next step in all 30 initial comparisons; first field was `observation.observation` and maximum error was `110.81321143787217`. The labeled reset-plus-full-action-prefix fallback then passed all 30 comparisons with maximum error `0`; tolerance was not relaxed and no extra physics step was inserted. This initial direct-restore divergence is a measured limitation, not a passing exact-state restore.
- Branch gate: a measured-grasp branch opened the gripper for 20 steps with zero Cartesian motion. Both `A_then_B` and `B_then_A` orders passed isolation checks; paired histories matched across orders and the maximum state/goal difference was `0.39789567217695937`. No reserved evaluation seeds were run.
- Final regression/gate results: `python -m pytest -q` reported **26 passed, 0 failed, 0 skipped** (4.11 s); `python -m rewind doctor` and `python -m rewind smoke --seed 42` exited 0; `python -m pip check` found no broken requirements; `git diff --check` exited 0. Smoke checked 10 finite zero-action steps, action bounds `[-1, 1]^4`, timestep `0.002 s`, 20 substeps, and 25 Hz. Rendering was not tested in this final gate.
- Artifacts: replay run `artifacts/runs/20261225T155354-220fde1fd3324641b1de5d05079982e8/` (manifest, `replay-comparisons.csv`, `branch-history.csv`, `seed-selection.json`, and 15 `.npz` snapshots); doctor manifest `artifacts/runs/20261225T155410-420e4a89b9864e99a7a7a9f99a8860b5/run.json`; smoke manifest `artifacts/runs/20261225T155410-0f79d98ffb00484a8b43c70f5204a373/run.json`. The Phase 01 frozen development baseline remains 20/20 in its recorded run; this final Phase 02 gate did not rerun it.
- Changed files for Phase 02: `README.md`, `docs/CONTRACT.md`, `docs/STATUS.md`, `src/rewind/cli.py`, `src/rewind/controller.py`, `src/rewind/simulator.py`, `src/rewind/replay_check.py`, `tests/test_controller.py`, `tests/test_simulator.py`, and `tests/test_replay_check.py`. The pre-existing untracked `src/rewind.egg-info/` was preserved; generated run artifacts remain ignored.
- Limitations and boundary: exact state injection is not transition-stable for this installed Fetch/MuJoCo combination, so verified rewind costs a reset plus replaying the complete action prefix. Non-empty disturbance schedules are rejected until an executor exists. No disturbance study, training data, learned model, failure prediction, recovery optimizer, rendering check, or reserved evaluation-seed run was performed. Next phase: specify and implement reproducible controlled disturbances and experience collection, without unsealing evaluation until its protocol is frozen.

PowerShell reproduction from the repository root:

```powershell
$p = '.\.venv\Scripts\python.exe'
& $p -m rewind doctor
& $p -m rewind smoke --seed 42
& $p -m rewind replay-check --seed 100 --episodes 5
& $p -m pytest -q
& $p -m pip check
```

## Phase 03 verification — 2026-12-25

- **Phase 03 status: PASS.** Verified on Windows 11 with CPython 3.11.9 x64, Gymnasium 1.4.0, Gymnasium Robotics 1.4.3, MuJoCo 4.2.0, and NumPy 2.4.6. `python -m rewind rescue-demo --seed 100` passed; `pytest -q` reported **36 passed, 0 failed, 0 skipped**; `pip check` found no broken requirements; `git diff --check` passed.
- Previous core gate rerun: `doctor` and `smoke --seed 42` passed; smoke used ten finite actions, actual bounds `[-1, 1]^4`, `0.002 s` MuJoCo timestep, 20 substeps, and `25 Hz` control (rendering was not tested). The frozen `baseline --episodes 20 --seed 100` again achieved **20/20** on the development seeds. `replay-check --seed 100 --episodes 5` passed **30/30** suffix comparisons at `1e-8`; its verified action-prefix fallback was used after direct-state restoration diverged. No regressions were found.
- Phase 03 command: `python -m rewind rescue-demo --seed 100`. Clean seed `102` first reached verified transport at action step `16`; the fixed paired branch boundary was state `s[16]`, with 84 actions remaining. The primary disturbance started at control step `17`; the later opening failure case started at step `20`. Each event had a three-control-step duration and both baseline/recovery branches used the same saved prefix and absolute event schedule.
- Disturbance verification: the installed model resolved `object0` by exact name to MuJoCo body ID `32`; it has collision geometry and positive mass (`2.0 kg`). The default force sweep covered `0.5, 2, 5, 10, 20 N` with fixed timing and duration. The run attempted development seeds `102, 105, 108`; seed `106` was skipped because it had not established lift at the frozen event boundary. It did not read or run evaluation seeds (**0 evaluation runs**).
- No-event control: baseline and recovery both passed, and the full logged state/action suffix matched the clean reference with maximum difference `0.0`. Across 22 recorded sweep conditions, observed regimes were **16 mild, 5 recoverable, 1 unrecoverable, 0 recovery-harm**; the table includes no-event, force-strength, and early/late opening conditions. No predicted probabilities were generated.
- Measured rescue: seed `102`, `gripper_open` at step `17`, duration `3`; disturbed baseline final hold **FAIL**, recovery final hold **PASS**. Recovery ended with `0.010 m` object-goal error, `0.037 m` gripper-object distance, and zero remaining horizon steps. The recovery log records a verified regrasp after an initial timed-out lift attempt.
- Failed rescue: same seed and branch state, `gripper_open` at step `20`, duration `3`; recovery final hold **FAIL**, `0.822 m` goal error, `0.834 m` gripper-object distance, and zero remaining horizon steps. Five reactive triggers were recorded; repeated `RETRY_FROM_ABOVE` attempts timed out during approach, followed by baseline handoff. Separate failed baseline and failed recovery traces are saved for analysis.
- Phase 03 run and artifacts: `artifacts/runs/20261225T161724-98e93c55e0b946d69d53ecf6925089a8/` contains `run.json`, `rescue-sweep.csv`, `clean-reference.csv`, `disturbed-baseline.csv`, `disturbed-recovery.csv`, `failed-baseline.csv`, `failed-rescue.csv`, `event-schedule.json`, `recovery-triggers.json`, and `seed-selection.json`. Core gate manifests: doctor `artifacts/runs/20261225T161517-f032f1a8bd73423abbe80ecdd1694243/run.json`; smoke `artifacts/runs/20261225T161517-daad6acd68be44219cc74fe61cc4ce0c/run.json`; baseline `artifacts/runs/20261225T161517-477e81f783e74e778a2aa355492fb068/run.json`; replay-check `artifacts/runs/20261225T161517-4bafce7dc8dc4c94b8b3d061590016e3/run.json`.
- Changed files for Phase 03: `README.md`, `docs/CONTRACT.md`, `docs/STATUS.md`, `src/rewind/cli.py`, `src/rewind/disturbance.py`, `src/rewind/recovery.py`, `src/rewind/rescue_demo.py`, `src/rewind/simulator.py`, `tests/test_disturbance.py`, and `tests/test_recovery.py`. Pre-existing untracked `src/rewind.egg-info/` was preserved; generated runs remain ignored.
- Scope and limitations: recovery is scripted and observation-driven; no learned world model, predictive failure classifier, or training dataset/model was implemented. The action-delay queue has unit coverage for requested-action history, snapshot restore, and replay, but its recovery outcomes are reserved for later generalization work and were not tuned in this demo. Higher force levels up to the `25 N` safety limit and all reserved evaluation seeds remain untested; rendering was not tested in this gate.
- Next phase: define the experience-dataset schema and failure/recovery labels from these reproducible traces, then implement collection separately. Keep evaluation seeds sealed until that protocol is frozen.

Shortest PowerShell reproduction from the repository root:

```powershell
.\.venv\Scripts\python.exe -m rewind rescue-demo --seed 100
.\.venv\Scripts\python.exe -m pytest -q
```