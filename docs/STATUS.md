# REWIND status

**Phase:** 01 — Robot controller and task definition

**Status:** PASS — Phase 00 regression gate passed; the frozen development controller achieved 20/20 study successes in the final run.

**Platform:** Windows 11 Home Single Language, CPython 3.11.9 x64 (AMD64); Python reports `Windows-10-10.0.26300-SP0`.

**Previous core gate:** Phase 00 was already passing before this phase; it was rerun below.

## Implemented

- Added `FetchState`, a named adapter for the installed 25-value Fetch observation. It validates `object_position == achieved_goal` and `object_relative_position == object_position - gripper_position`; velocity observations are divided by the control interval before being exposed in SI units.
- Added the deterministic `phase01-scripted-v1.1` controller with approach-above, open, descend, close, settle, lift, transport, and hold stages. Proportional Cartesian commands are clipped against the environment's actual action bounds. Each stage has configured timeout, dwell, and tolerance; measured lift and stable relative object-to-gripper motion are required before transport.
- Confirmed and tested the Fetch gripper sign in the actual simulator: positive action opens and negative action closes. The normalized XYZ scale is `0.05 m` per action component; observed control period is `0.040 s`.
- Defined the custom airborne-goal subset without modifying Fetch's goal sampler: accept a reset only if goal height is at least `0.10 m` above initial object height. Candidate attempts are capped at 300, and accepted/rejected seeds are recorded.
- Pinned development and reserved evaluation seed lists in `configs/development_seeds.json` and `configs/evaluation_seeds.json`. The baseline checks that subsequent seed selection matches these lists; the evaluation controller was not run.
- Added CLI command `python -m rewind baseline --episodes 20 --seed 100`, per-episode and per-step CSVs, selection metadata, native success fields, study success criteria, and run manifests. The cube remains grasped at the airborne goal.
- Updated `README.md`, `docs/CONTRACT.md`, and this status record. No learned policy, world model, training loop, or disturbance injection was added.

## Baseline results

- Initial run `20261225T152438-55aa8ed28939452e89826d51c817aa28` completed **20/20 study successes** from the deterministic seed selection; its accepted and rejected candidates were pinned before the repeat. A hold-timeout consistency correction was made without changing controller gains or targets; the controller was versioned `phase01-scripted-v1.1` and rerun.
- Frozen-list repeat `20261225T152616-c88ef744a3f24e129e369f7828bd6d10` again completed **20/20 study successes** on exactly the same development seeds. The 16/20 engineering target was exceeded in each executed run; these are development results, not evidence of generalization.
- Final gate baseline `20261225T152927-e8c714ca5f644edab76e8b232b8e01bd` completed **20/20 study successes** on the same frozen development seeds. Seed `102` reached the hold stage at step 26 and ended at step 100 with `0.014 m` goal error and 76 consecutive in-threshold steps.
- Development accepted seeds: `102, 105, 106, 108, 111, 112, 117, 118, 119, 126, 128, 129, 133, 137, 139, 144, 146, 149, 160, 161`. Rejected candidate IDs are pinned in the split file; accepted/rejected goal-height deltas are in each run's `seed-selection.json`.
- Reserved evaluation seeds: `1000003, 1000007, 1000017, 1000018, 1000020, 1000022, 1000023, 1000024, 1000025, 1000029, 1000032, 1000036, 1000037, 1000039, 1000041, 1000043, 1000046, 1000047, 1000050, 1000052`. They remain sealed; **0 evaluation controller runs**.
- Study success was fixed as a measured object lift of at least `0.05 m` with relative drift no more than `0.04 m`, followed by object-goal distance strictly below the native `0.05 m` threshold for the final five consecutive control steps. Gymnasium's native `is_success` is recorded separately in the episode CSV.
- Successful trace from seed `102`: approach step 1; open step 4; descend step 6; close step 9; settle step 12; lift step 14; verified lift/transport step 16; hold at goal step 26; final hold at step 100. At step 100 the object-goal error was `0.014 m`, with `76` final consecutive in-threshold steps. No failing episode occurred, so there is no failing trace to report.

## Verification

- `.\.venv\Scripts\python.exe -m rewind doctor`: PASS; `FetchPickAndPlace-v4` registered with a 100-step limit. Manifest: `artifacts/runs/20261225T152641-6d4c0bc1ddbe4c6e9ff9575a19a071c6/run.json`.
- `.\.venv\Scripts\python.exe -m rewind smoke --seed 42`: PASS; 10 finite zero actions, actual action bounds `[-1, 1]^4`, timestep `0.002 s`, 20 MuJoCo substeps, 25 Hz. Manifest: `artifacts/runs/20261225T152641-478cb8c0d6054fbf867b2e1a8a664714/run.json`. Rendering was not exercised in this final gate; the optional RGB diagnostic had passed during Phase 00.
- `.\.venv\Scripts\python.exe -m pytest -q`: **17 passed, 0 failed, 0 skipped**. Includes original Phase 00 regressions plus state mapping/scaling, action bounds and finger direction, stalled-stage timeout, no premature lift, transient-vs-final hold, malformed config, and deterministic repeated execution.
- `.\.venv\Scripts\python.exe -m pip check`: PASS, no broken requirements. `git diff --check`: PASS.

## Artifacts and limitations

Final gate run manifests: baseline `artifacts/runs/20261225T152927-e8c714ca5f644edab76e8b232b8e01bd/run.json`; doctor `artifacts/runs/20261225T152940-53956f167bfc4ea1a7d730c9745fcce3/run.json`; smoke `artifacts/runs/20261225T152940-8c27dabf6d2b4847a5dabb7819fd250e/run.json`. The final test command reported **17 passed, 0 failed, 0 skipped**; `pip check` reported no broken requirements. No gate failures occurred, so no fixes or failure-driven reruns were required.

Changed project files for this phase: `README.md`, `docs/CONTRACT.md`, `docs/STATUS.md`, `configs/controller.toml`, `configs/development_seeds.json`, `configs/evaluation_seeds.json`, `src/rewind/cli.py`, `src/rewind/baseline.py`, `src/rewind/control_config.py`, `src/rewind/controller.py`, `src/rewind/state.py`, `tests/test_baseline.py`, `tests/test_controller.py`, and `tests/test_state.py`. The existing untracked `src/rewind.egg-info/` directory was not changed.

- Initial run artifacts: `artifacts/runs/20261225T152438-55aa8ed28939452e89826d51c817aa28/{run.json,baseline-episodes.csv,baseline-trace.csv,seed-selection.json}`.
- Frozen-list repeat artifacts: `artifacts/runs/20261225T152616-c88ef744a3f24e129e369f7828bd6d10/{run.json,baseline-episodes.csv,baseline-trace.csv,seed-selection.json}`. Generated outputs remain ignored by Git.
- Final gate baseline artifacts: `artifacts/runs/20261225T152927-e8c714ca5f644edab76e8b232b8e01bd/{run.json,baseline-episodes.csv,baseline-trace.csv,seed-selection.json}`.
- The benchmark covers only this scripted policy and the curated airborne-goal subset under seeded nominal Fetch conditions. No disturbances, learned dynamics, failure prediction, or held-out controller evaluation were run. These 20-episode runs are reproducibility checks, not independent generalization estimates.
- The previously present untracked `src/rewind.egg-info/` directory was not modified or removed.

## Reproduction and next phase

From the repository root in PowerShell, run `.\.venv\Scripts\python.exe -m rewind baseline --episodes 20 --seed 100`. The core gate is `.\.venv\Scripts\python.exe -m rewind doctor`, `.\.venv\Scripts\python.exe -m rewind smoke --seed 42`, `.\.venv\Scripts\python.exe -m pytest -q`, and `.\.venv\Scripts\python.exe -m pip check`.

Phase 01 is frozen at `phase01-scripted-v1.1`. Next: define reproducible experience collection and controlled disturbance injection; do not run the reserved evaluation list until the final evaluation protocol is frozen.

## Latest revalidation — 2026-12-25

- `doctor`: PASS on CPython 3.11.9 x64; `FetchPickAndPlace-v4` registered with a 100-step limit. Manifest: `artifacts/runs/20261225T153328-6f59c90bfd8945b380b81d31db9b6533/run.json`.
- `smoke --seed 42`: PASS; 10 finite zero actions, actual action bounds `[-1, 1]^4`, timestep `0.002 s`, 20 substeps, 25 Hz. Rendering was not tested in this gate. Manifest: `artifacts/runs/20261225T153335-ec56dd85b20748a8b08949bf62b34372/run.json`.
- `baseline --episodes 20 --seed 100`: PASS; `phase01-scripted-v1.1` achieved 20/20 study successes on the pinned development seeds. Seed 102 ended at step 100 with `0.014 m` goal error and 76 consecutive in-threshold steps. Evaluation seeds remain unrun.
- `pytest -q`: 17 passed, 0 failed, 0 skipped. `pip check` and `git diff --check`: PASS.
- Baseline artifacts: `artifacts/runs/20261225T153352-da2a0f835f61410ab8a1eb91abfe8933/{run.json,baseline-episodes.csv,baseline-trace.csv,seed-selection.json}`.