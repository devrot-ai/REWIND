# REWIND status

**Phase:** 00 — Project contract and local setup
**Status:** PASS — all Phase 00 gates passed on the target Windows machine.
**Platform:** Windows 11 Home Single Language, CPython 3.11.9 x64 (AMD64). Python reports `Windows-10-10.0.26300-SP0`; the OS caption was separately confirmed as Windows 11.
**Previous core gate:** None existed; the GitHub repository was empty when cloned.

## Implemented and changed files

- `.gitignore`, `README.md`, `pyproject.toml`, `requirements-lock-win-py311.txt`
- `configs/default.toml`
- `docs/CONTRACT.md`, `docs/STATUS.md`
- `src/rewind/__init__.py`, `src/rewind/__main__.py`, `src/rewind/cli.py`, `src/rewind/config.py`, `src/rewind/environment.py`
- `tests/test_config.py`, `tests/test_environment.py`

The CLI explicitly registers and uses only `FetchPickAndPlace-v4` with a 100-step episode limit. `doctor`, ten-step finite zero-action `smoke`, and optional RGB rendering are implemented. Each CLI run has a unique ID and manifest under ignored `artifacts/runs/`. No controller, learned model, training loop, or policy was added.

## Runtime and dependency resolution

- Clean `.venv` created with `py -3.11 -m venv .venv`.
- Resolved/tested packages: Gymnasium `1.4.0`, Gymnasium Robotics `1.4.3`, MuJoCo `4.2.0`, NumPy `2.4.6`, pytest `9.2.0`, Pillow `11.3.0`, pip `26.3.1`; full pinned environment is in `requirements-lock-win-py311.txt`.
- `pip install -r requirements-lock-win-py311.txt`: passed; all 26 pinned requirements were satisfied.
- `pip install --no-deps -e .`: passed with the standard isolated PEP 517 build.
- `pip check`: `No broken requirements found.`

## Gate results

- `python -m rewind doctor`: PASS; explicit registration found `FetchPickAndPlace-v4`, configured with `max_episode_steps=100`.
- `python -m rewind smoke --seed 42`: PASS; 10 actions, finite observations, keys `achieved_goal`, `desired_goal`, `observation`; action shape `(4,)`, actual bounds `[-1, 1]` on each dimension; MuJoCo timestep `0.002000` seconds, 20 substeps, effective control frequency `25.000 Hz`.
- `python -m pytest -q`: **8 passed, 0 failed, 0 skipped** (`0.97s`). Tests cover malformed/unsupported config, explicit registration/episode limit, finite smoke steps, actual bounds, and NaN rejection.
- Optional `python -m rewind rgb --seed 42`: PASS; rendering was tested and returned a `480x480` RGB `uint8` frame. The default doctor/smoke paths did not render.

## Run artifacts

- Final doctor manifest: `artifacts/runs/20261225T151204-029c20d653da42d78ce1f14733b774e9/run.json`
- Final smoke manifest: `artifacts/runs/20261225T151211-6389254241964254ba68a6ed651cd31e/run.json`
- RGB diagnostic image and manifest: `artifacts/runs/20261225T151016-ca9546f22d9b4ef7b266e086b5189cb5/rgb-diagnostic.png` and `artifacts/runs/20261225T151016-ca9546f22d9b4ef7b266e086b5189cb5/run.json`
- These paths are ignored by Git; the checked-in lock excludes the editable local project path, which setup installs separately.

## Setup notes and limitations

- `pip freeze --all` warned that Git could not resolve `HEAD` because the cloned repository was empty; the local editable `rewind` line was excluded from the lock rather than recording a machine-specific path. Exact dependency versions are pinned, but the lock does not include hashes.
- An initial, undocumented `pip install --no-deps --no-build-isolation -e .` attempt failed because `wheel` was not present in the runtime lock. The documented standard isolated build command then succeeded; this failure did not affect the runtime gate and no failure is being hidden.
- This phase establishes simulation setup only. It does not generate research datasets, run a policy, train a model, or evaluate recovery performance. Final evaluation remains unstarted/sealed until its protocol is frozen.

## Next phase

Stop here. Next: define reproducible simulation episode collection and controlled disturbance injection; implement neither in Phase 00.