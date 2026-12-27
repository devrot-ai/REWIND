# Finish 00 — Windows CI and pilot verification

**Closeout date:** 2026-12-27
**Result:** Local verification PASS. Hosted CI remains unverified; this is not a Phase 09 study pass.

## Commands and evidence

Run from the REWIND root in PowerShell with `.venv-phase09-release`:

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
& $p --version
& $p -m pip show torch gymnasium gymnasium-robotics mujoco numpy pytest
& $p -m pytest -q tests/test_study_smoke.py
& $p -m pytest -q tests
& $p -m rewind doctor
& $p -m rewind smoke --seed 42
& $p -m rewind replay-check --seed 100 --episodes 1
& $p -m rewind audit-data --dataset artifacts\datasets\windows-dev-smoke-local-20261227
& $p -m pip check
& $p -m rewind.study smoke --dataset artifacts\datasets\windows-dev-smoke-local-20261227
git diff --check
```

- Environment: CPython **3.11.9**, Windows `10.0.26300`; Gymnasium **1.4.0**, Gymnasium Robotics **1.4.3**, MuJoCo **4.2.0**, NumPy **2.4.6**, CPU PyTorch **2.16.0+cpu**, pytest **9.2.0**.
- Focused freeze/Windows tests: **8 passed, 0 failed, 0 skipped**. Full suite: **97 passed, 0 failed, 0 skipped** (17.69 s). `pip check`, doctor, simulator smoke, and `git diff --check`: PASS.
- Simulator smoke checked 10 finite actions at 25 Hz. Replay check passed **6/6** comparisons at `1e-8`; exact state injection diverged as documented, so verified action-prefix replay was used.
- Data audit: PASS, 30 train roots / 330 trajectories, 182 loss events, 6,795 negative / 197 positive training forecasts, **0 technical failures**; deterministic array hashes matched. Validation/test trajectories remain 0.
- Development smoke: PASS, **3 scenarios / 15 policy episodes / 0 technical failures / 0 censored**. This is a software smoke, not study evidence.

## Changed files

- This closeout adds `docs/FINISH.md`.
- Fixed diff hygiene without changing frozen bytes: `.gitattributes` exempts only the required trailing spaces in `docs/PHASE09_PROTOCOL.md`; `configs/dev-smoke-v2.json` was updated with the new `.gitattributes` digest. All frozen-input and reviewed-input checks passed afterward.
- Preserved prior Finish 00 work: `.github/workflows/windows-dev-smoke.yml`, `src/rewind/study/`, `tests/test_study_smoke.py`, `docs/WINDOWS_CI.md`, and the restored protocol/status changes. No Phase 09 freeze manifest, benchmark policy, checkpoint, data, or test result was changed.

## Artifacts and remaining issues

- Dataset: `artifacts/datasets/windows-dev-smoke-local-20261227`.
- Audit manifest: `artifacts/runs/20261227T114908-a699a77c3f6a4eb4a420cd1bddc37dd9/run.json`.
- Latest v2 smoke: `artifacts/runs/20261227T115114-1087b403260942769fb7eb7585ccc616/` (`dev-smoke-manifest.json`, `benchmark-report.json`, episode/trace CSVs, plots, and example replay). Checkpoints: `artifacts/runs/20261227T113639-c3e5b1dfd8854400a50aae05067faf60/dynamics-mlp.pt` and `artifacts/runs/20261227T113653-8408b1a564584341b27b9a68276f02d6/risk-model.pt`.
- Historical Actions run `51957612052` / job `160643408190` remains failed; no new hosted run was launched because nothing was pushed. This closeout reused the installed release venv and existing ignored dataset/checkpoints; a clean dependency installation was not repeated. The frozen-test command was intentionally not run because its cohort is consumed. Official validation/calibration data remains uncollected, so neither the local smoke nor these checks establish Phase 09 study success.

PowerShell reproduction: run the command block above from the repository root. Next: review and commit/push the local Windows fix only when authorized, then observe a new hosted workflow run; keep the consumed frozen-test cohort closed.