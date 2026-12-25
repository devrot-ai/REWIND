# REWIND project contract

## Purpose and phase boundary

REWIND is a simulation-only research project investigating whether a compact learned world model can predict manipulation failures and compare recovery actions from identical starting states. The initial benchmark task is Gymnasium Robotics `FetchPickAndPlace-v4`; no hardware, paid service, controller, learned policy, or model training is part of Phase 00.

Phase 00 establishes the local simulator, task registration, deterministic smoke procedure, configuration validation, and run metadata. Smoke actions are all-zero environment actions and are only a runtime check; they are not a controller or evidence of task competence. Simulator state is used only to report simulator timing in this phase, never as input to a learned policy.

## Simulation and action contract

- Register Gymnasium Robotics explicitly before looking up or creating the task.
- Use only `FetchPickAndPlace-v4`, created with `max_episode_steps=100`. A missing registration or creation failure is an error; do not substitute another environment.
- The smoke diagnostic resets with the requested seed (default `42`), checks finite reset observations, then applies exactly ten zero actions that are checked against the actual action-space bounds. It checks every returned observation for finite numeric values.
- Distances are measured in metres and time in seconds. Environment actions are normalized action-space values; record and validate the actual Gymnasium bounds rather than assuming them.
- The default doctor and smoke paths do not request rendering. `python -m rewind rgb` is a separate optional diagnostic and must close its environment whether it succeeds or fails.
- Report the MuJoCo model timestep, substeps per environment action, and effective control frequency, where control period is timestep multiplied by substeps.

## Clock, data, and precision

The clock convention is fixed: state `s[t]` is observed before action `a[t]`; that action produces state `s[t+1]`. A trajectory containing `T` actions therefore contains `T+1` observations. Any later dataset or model code must preserve this indexing without shifting labels.

When later phases store simulator snapshots, keep them as `float64` and separate from `float32` machine-learning features. Do not silently cast snapshots into the model representation or use hidden simulator state to improve a learned policy; define and test each representation boundary explicitly.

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
```

The lock includes the development test runner and optional Pillow dependency for the RGB diagnostic. The standard gate above does not test rendering. To explicitly test an RGB frame after setup, run:

```powershell
.\.venv\Scripts\python.exe -m rewind rgb --seed 42
```

The RGB diagnostic writes its PNG beneath its unique ignored run directory. For a fresh dependency resolution instead of the recorded lock, use `py -3.11 -m pip install -e ".[dev,render]"` in a new virtual environment, then record and review the newly resolved versions before updating the lock.