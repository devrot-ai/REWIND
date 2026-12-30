# Finish 00 — Windows CI and pilot verification

**Closeout date:** 2026-12-27
**Result:** Local verification PASS; both hosted Windows workflows later passed on the authorized `c123812` publication. These are software-smoke results, not a Phase 09 study pass.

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
- The historical Actions run `51957612052` / job `160643408190` remains failed on its original commit; it is not rewritten as green. After the user authorized publication, commit `c1238120c787f7bc0177932e0c21661900d0289e` ran [CPU research smoke](https://github.com/devrot-ai/REWIND/actions/runs/52104990946) successfully and [Windows development smoke v2](https://github.com/devrot-ai/REWIND/actions/runs/52104990872) successfully; both were Windows Python 3.11 clean-workflow runs. The local Finish 00 commands reused the installed release venv and ignored dataset/checkpoints. The frozen-test command was intentionally not run because its cohort is consumed. Official validation/calibration data remains uncollected, so none of these software checks establish Phase 09 study success.

PowerShell reproduction: run the command block above from the repository root. The previously pending publication authorization was later granted: `c123812` was pushed and both hosted Windows workflows passed. The historical failed run remains failed on its original commit; Finish 01 work is recorded below and was not pushed.

# Finish 01 — reproducible research pipeline

**Closeout date:** 2026-12-27
**Result:** **PARTIAL overall; smoke pipeline gate PASS.** The opt-in v2 path is reproducible and root-safe, but the CPU research profile, a clean dependency install for this Finish 01 code, and confirmatory evaluation were not run.

## Commands and evidence

Main checkout, Windows PowerShell, existing locked Python 3.11 CPU environment:

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
& $p --version
& $p -m rewind.study_v2 run --profile smoke --dataset artifacts\datasets\finish01-study-v2-smoke-final-20261227 --output artifacts\runs\finish01-study-v2-smoke-final-20261227
& $p -m rewind.study_v2 audit-data --dataset artifacts\datasets\finish01-study-v2-smoke-final-20261227
& $p -m pytest -q tests
& $p -m rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226
& $p -m pip check
git diff --check
```

- Main v2 run: `PASS_PIPELINE_SMOKE`; CPython `3.11.9`, Gymnasium `1.4.0`, Gymnasium Robotics `1.4.3`, MuJoCo `4.2.0`, NumPy `2.4.6`, CPU PyTorch `2.16.0+cpu`, one worker.
- V2 audit: PASS, 9 selected roots / 117 episodes / 54 onset rows across baseline and recovery traces / 0 technical failures; train/selection/threshold/calibration forecasts were 13/586, 7/293, 20/883, and 21/879 positive/negative. No root overlap; all 1,231 assigned final roots were absent from screening, attempts, snapshots, and episodes.
- Profile coverage minima were met on all four selected groups. Baseline-continuation labels by policy/event were 61 positive / 1,352 negative for gripper opening, 0 / 613 for the 20 N lateral-force family, and 0 / 676 for clean episodes.
- Collection measured **94.09 CPU seconds**, **132.01 wall seconds**, and **6,237,907 bytes**. Dynamics MLP/GRU and risk logistic/GRU were trained; dynamics predictions and risk logits reproduced exactly after checkpoint reload. Perturbing all post-`s[t]` observations and requested actions from `a[t]` onward left the exported risk score bit-identical.
- The selected warning threshold detected **0/9** threshold-cohort events with **0 false alarms across 3 clean episodes**. It did not meet the configured 30% useful-recall floor; the exported validation decision explicitly retained `REACTIVE_BASELINE`. This is a smoke limitation, not a positive warning result.
- Fresh local checkout verification: cloned the tracked `c123812` repository to `artifacts\finish01-clean-checkout`, copied in the new v2 module/config/constraints/focused test, and ran the v2 smoke pipeline with `PYTHONPATH` pointing to the clone's `src`. The clone run returned `PASS_PIPELINE_SMOKE`; its audit passed with the same assigned/selected roots and event/window counts. Its focused suite passed **11 passed, 0 failed, 0 skipped**. This reused the installed locked dependency environment; it was not a clean package installation.
- Main checkout focused v2 suite: **11 passed**. Full suite: **108 passed, 0 failed, 0 skipped**. Original Phase 04 audit: PASS, 30 collected train roots / 330 trajectories, 182 loss events, 6,795 negative / 197 positive train forecasts, 0 technical failures; deterministic regeneration reproduced SHA-256 `99bfd9f0d6932f363d4452f22df20e01bc7cd19c8544cbb1a3f31a18a91be24d`. Audit run: `artifacts/runs/20261227T124816-0c8d0d680a004e659bfc913678d4ce4a/`.
- `pip check`: PASS. `git diff --check`: exit 0; Git printed only LF-to-CRLF notices for `README.md` and `docs/FINISH.md`.

### Latest verification — 2026-12-27

- The release venv's editable `rewind` install points to `artifacts/finish01-clean-checkout`, not the main worktree. An initial audit mixed the main dataset with that clone's code and correctly failed the source-provenance check. No code or integrity guard was changed; the commands below set `PYTHONPATH` to this checkout's `src` and confirmed the imported module and project root.
- Resumed the existing v2 smoke dataset (no roots recollected), reran both model training/reload and validation export, then audited it. Pipeline: **PASS_PIPELINE_SMOKE**; 9 selected roots / 117 episodes / 54 loss events / 0 technical failures; all 1,231 reserved final roots remained unopened. Resumed collection measured 0.156 CPU seconds / 0.159 wall seconds. Validation decision remained `REACTIVE_BASELINE`; the small pilot did not meet its warning-recall floor.
- Actual commands (PowerShell from the repository root):

  ```powershell
  $p = '.\.venv-phase09-release\Scripts\python.exe'
  $env:PYTHONPATH = (Resolve-Path 'src').Path
  & $p -m rewind.study_v2 run --profile smoke --dataset artifacts\datasets\finish01-study-v2-smoke-final-20261227 --output artifacts\runs\finish01-study-v2-main-verification-20261227 --resume
  & $p -m rewind.study_v2 audit-data --dataset artifacts\datasets\finish01-study-v2-smoke-final-20261227
  & $p -m pytest -q tests
  & $p -m pytest -q tests/test_study_v2.py
  & $p -m rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226
  Remove-Item Env:PYTHONPATH
  & $p -m pip check
  git diff --check
  ```

- Results: focused Study-v2 tests **11 passed**; full suite **108 passed, 0 failed, 0 skipped**; v2 audit PASS; Phase 04 audit PASS with matching regenerated array SHA-256 `99bfd9f0d6932f363d4452f22df20e01bc7cd19c8544cbb1a3f31a18a91be24d`; `pip check` PASS. Final `git diff --check` exited 0; Git printed only LF-to-CRLF notices for Markdown files.
- Fresh verification artifacts: `artifacts/runs/finish01-study-v2-main-verification-20261227/` (run manifest, data audit, model metrics/checkpoints, validation decision, and report); Phase 04 audit manifest: `artifacts/runs/20261227T130128-e947749b3df14872abf5d0f4053f2aa1/run.json`.

## Changed files and artifacts

- Added `src/rewind/study_v2.py`, `configs/study-v2.toml`, `configs/study-v2-seeds.json`, `constraints-study-v2-win-py311.txt`, `tests/test_study_v2.py`, and `docs/STUDY_V2.md`; updated `README.md`, `docs/FINISH.md`, and `docs/STATUS.md`.
- Did not edit legacy collector/model/planner/viewer interfaces, `pyproject.toml`, `configs/phase09-freeze.json`, Phase 09 checkpoint/config/data, or historical outcomes. No commit, push, publication, frozen-test run, or final-root simulation was performed.
- Main dataset/run: `artifacts/datasets/finish01-study-v2-smoke-final-20261227/` and `artifacts/runs/finish01-study-v2-smoke-final-20261227/` (audit, dynamics/risk validation, decision, model checkpoints, and checksummed run/report manifests).
- Fresh-checkout dataset/run: `artifacts/finish01-clean-checkout/artifacts/datasets/finish01-study-v2-fresh-checkout-20261227/` and `artifacts/finish01-clean-checkout/artifacts/runs/finish01-study-v2-fresh-checkout-20261227/`.

## Limitations and next step

- Only 2 train roots, 1 model-selection root, 3 threshold roots, and 3 calibration roots were collected. The opt-in research profile (10 positive / 200 negative windows and 3 event roots per group, with a fixed 3-block local cap) was not run; smoke minima are intentionally small. Full root uncertainty and useful warning quality remain unestablished.
- Phase 09's single-use cohort remains consumed and untouched; v2 final roots remain sealed. No official validation/calibration, held-out disturbance, or test evaluation was run. Existing Phase 09 results remain exploratory; Finish 01 does not improve or replace those claims.
- Next: review the small-pilot limitations, authorize any larger development collection, freeze protocol/calibration/threshold choices, and only then collect authorized validation/calibration plus a new untouched final cohort. Keep Phase 09's exposed outcomes out of policy tuning.
- Interview choice: assign whole root scenes before generating siblings/branches/windows. This prevents near-duplicate trajectories crossing fit and validation groups, at the cost of collecting more roots to achieve the same number of windows.

Shortest PowerShell revalidation from the main checkout with the recorded smoke dataset:

```powershell
$env:PYTHONPATH = (Resolve-Path 'src').Path
$p = '.\.venv-phase09-release\Scripts\python.exe'
& $p -m rewind.study_v2 run --profile smoke --dataset artifacts\datasets\finish01-study-v2-smoke-final-20261227 --output artifacts\runs\study-v2-smoke-reproduction --resume
& $p -m rewind.study_v2 audit-data --dataset artifacts\datasets\finish01-study-v2-smoke-final-20261227
& $p -m pytest -q tests
Remove-Item Env:PYTHONPATH
```

# Finish 02 — Find why the learned planner loses

**Closeout date:** 2026-12-27
**Result:** **PARTIAL development diagnosis.** The fresh-root pilot isolates several plausible mechanisms, but five roots per cohort do not support confirmatory conclusions. Phase 09's frozen experiment and consumed test roots were not rerun or modified.

## Commands and verification

Windows PowerShell from the REWIND root, `.venv-phase09-release` Python 3.11 CPU environment. The study runner requires the original locally pinned research artifacts and fails closed if their checksums do not match.

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path 'src').Path
& $p --version
& $p -m rewind.study.planner_diagnosis --profile pilot --output artifacts\runs\finish02-planner-diagnosis-final-v2-20261227
& $p -m pytest -q tests\test_planner_diagnosis.py
& $p -m pytest -q tests
& $p -m rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226
Remove-Item Env:PYTHONPATH
& $p -m pip check
git diff --check
```

That block records the exact pilot output path. The runner is deliberately non-overwriting; use the fresh `finish02-planner-diagnosis-reproduction` output path in the shortest reproduction block below for a rerun.

- Environment: CPython **3.11.9**, Gymnasium **1.4.0**, Gymnasium Robotics **1.4.3**, MuJoCo **4.2.0**, NumPy **2.4.6**, CPU PyTorch **2.16.0+cpu**, one worker.
- Runner: `PASS_DIAGNOSIS_PILOT`; **110 policy episodes**, **238** offline privileged forks, **80/80** snapshot replay checks, **10/10** matched B fixed-skill replay checks, **0 technical failures**, **0 censored**, **0 new sealed roots opened**. Elapsed wall time: **139.9 s**.
- Focused suite: **11 passed, 0 failed, 0 skipped**. Full suite: **119 passed, 0 failed, 0 skipped** in **32.64 s**. Phase 04 audit: PASS with 30 train roots / 330 trajectories, 182 loss events, 6,795 negative / 197 positive training forecasts, 0 technical failures, and deterministic regeneration SHA-256 `99bfd9f0d6932f363d4452f22df20e01bc7cd19c8544cbb1a3f31a18a91be24d`; manifest `artifacts/runs/20261227T135831-bcd06aeef2e54d1ca7a0aa625895cc1f/run.json`. `pip check`: PASS. Final `git diff --check`: exit 0 with only LF-to-CRLF notices for Markdown files.
- The fresh root pool `9,900,000..9,901,199` was checked against the historical Study-v2 ledger and Phase 01 seed recipes, then assigned disjoint diagnosis/validation/sealed groups before any reset. Five eligible roots per active cohort were selected; 25 candidates were rejected by the same pre-action airborne-goal filter. The new sealed group remained unopened.

## Findings and recommendation

- Familiar-opening successes per five roots: diagnosis A/B/C/D/E **0/5, 4/5, 2/5, 1/5, 4/5**; validation A/B/C/D/E/D2 **0/5, 5/5, 4/5, 3/5, 4/5, 2/5**. All validation clean arms succeeded 5/5. Raw `policy-episodes.csv` grouping independently matched these counts.
- Validation paired differences: C−B **−20 pp**, D−E **−20 pp**, D−C **−20 pp**, E−B **−20 pp**, D2−D **−20 pp**. These five-root differences have no useful interval/precision claim. Five matched familiar roots were B-success/D-failure cases, and A failed in all five.
- Representative root `finish02-root-9900010`: A loss onset state **27** (confirmed at 29); D warning/decision state **26**; B recovery start state **28**. D's state-26 selected skill fork failed; B's state-28 one-skill fork also failed, but the B trace starts a second retry and succeeds. The B/fork requested action first diverges at action state **59** → observation state **60**; the preceding first-skill segment exactly matches. Across the five paired failures there was one same-checkpoint ranking-regret case, two earlier D checkpoints with no successful eligible skill while B's skill succeeded at state 28, and two repeated-retry cases. The report calls these hypotheses, not causal proof.
- D initiated **10 skills** per five familiar cases in each cohort versus B's **6**. Contact-phase MLP 20-step error was clean **6.53/5.91 cm** cube/gripper vs familiar disturbed **21.37/9.98 cm**; disturbed 10-step error was **14.12/7.05 cm**. Future requested commands were used only for offline recorded-action scoring; applied actions and fault metadata were not model inputs.
- D2 changed only `switching_weight` `0.25 → 0.75`, with no fallback and at least one learned decision in each of five validation familiar episodes, but achieved **2/5** vs D **3/5**. D p95 planning latency was **121.9 ms** diagnosis / **141.5 ms** validation vs a **40 ms** control period. Keep B available, D selectable but offline/non-default, and do not promote D2.

## Changed files, artifacts, and remaining work

- Finish 02 files: `configs/planner-diagnosis-v1.toml`, `src/rewind/study/planner_diagnosis.py`, `tests/test_planner_diagnosis.py`, `docs/PLANNER_DIAGNOSIS.md`, `README.md`, `docs/STATUS.md`, and this closeout. Finish 01 untracked files and `src/rewind.egg-info/` were preserved.
- Artifacts: `artifacts/runs/finish02-planner-diagnosis-final-v2-20261227/` contains the report/run manifest, immutable historical/new seed ledger and split, raw paired episodes/traces, failure/divergence table, 80 snapshots, 238 fork outcomes/traces, decision ledger, model errors, and validation D2 table.
- `HEAD` and `origin/main` remain `c1238120c787f7bc0177932e0c21661900d0289e`; no commit or push. No `configs/phase09-freeze.json`, frozen source, checkpoint, result, marker, or consumed test command was changed or reused.
- Finish 02 remains **PARTIAL**: five roots per cohort are inadequate for reliable cause attribution; official validation/calibration is absent, Phase 09 roots remain consumed, and D is slower than the control period. Next: freeze any policy change and evaluate only on a newly authorized, untouched cohort. No generalization or simulation-to-hardware claim is made.
- Interview-defensible choice: enforce a same-skill fork-vs-B replay invariant before trusting offline regret. Preserving controller and delay state and matching the skill's natural completion/timeout handoff avoids systematically favoring or penalizing the branch through an arbitrary fixed-duration cutoff.

Shortest PowerShell revalidation from the repository root:

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path 'src').Path
& $p -m rewind.study.planner_diagnosis --profile pilot --output artifacts\runs\finish02-planner-diagnosis-reproduction
& $p -m pytest -q tests
Remove-Item Env:PYTHONPATH
```

### Latest revalidation — 2026-12-27

- This revalidation changed only `docs/FINISH.md`; the Finish 02 implementation and unrelated local work were preserved. No application defect reproduced, so no code or test changes were needed. One exploratory `python -c` summary query failed due to PowerShell quoting; it was not a project failure and the saved JSON artifacts were inspected directly.
- Environment: CPython **3.11.9**, Gymnasium **1.4.0**, Gymnasium Robotics **1.4.3**, MuJoCo **4.2.0**, NumPy **2.4.6**, CPU PyTorch **2.16.0+cpu**, pytest **9.2.0**.
- Fresh Finish 02 pilot: `PASS_DIAGNOSIS_PILOT`; **110 policy episodes**, **238** privileged forks, **80/80** snapshot replay checks, **10/10** B fixed-skill replay checks, **0 technical failures**, **0 censored**, **0 new sealed roots simulated**; elapsed wall time **143.5 s**. Five diagnosis and five validation roots were run. This remains a small development pilot, not confirmatory evidence.
- Focused tests: **11 passed, 0 failed, 0 skipped**. Full suite: **119 passed, 0 failed, 0 skipped** (18.84 s). Phase 04 audit: PASS with 30 train roots / 330 trajectories, 182 loss events, 6,795 negative / 197 positive training forecasts, 0 technical failures, and deterministic regeneration SHA-256 `99bfd9f0d6932f363d4452f22df20e01bc7cd19c8544cbb1a3f31a18a91be24d`. `pip check`: PASS. `git diff --check`: exit 0; Git emitted only LF-to-CRLF notices.
- Actual commands from the REWIND root in PowerShell:

  ```powershell
  $p = '.\.venv-phase09-release\Scripts\python.exe'
  $env:PYTHONPATH = (Resolve-Path 'src').Path
  & $p --version
  & $p -m rewind.study.planner_diagnosis --profile pilot --output artifacts\runs\finish02-planner-diagnosis-revalidation-20261227-1933
  & $p -m pytest -q tests\test_planner_diagnosis.py
  & $p -m pytest -q tests
  & $p -m rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226
  Remove-Item Env:PYTHONPATH
  & $p -m pip check
  git diff --check
  ```
- Artifacts: `artifacts/runs/finish02-planner-diagnosis-revalidation-20261227-1933/` (report, run manifest, raw paired episodes/traces, ledgers, split, forks, and snapshots); Phase 04 audit manifest `artifacts/runs/20261227T140635-b0420fd986e04bd482d30697b4bab7a4/run.json`.
- Remaining: Finish 02 stays **PARTIAL** because each active cohort has only five roots; no official validation/calibration cohort exists, the historical Phase 09 test cohort remains consumed and untouched, and the learned planner remains too slow for the 40 ms control period. No hosted CI run was requested or observed. Next: freeze any proposed policy change and seek authorization for a newly reserved, untouched evaluation cohort; do not tune against the historical Phase 09 outcomes.

For a rerun, use a new, unused output directory because the pilot runner does not overwrite existing artifacts. Short reproduction from PowerShell:

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path 'src').Path
& $p -m rewind.study.planner_diagnosis --profile pilot --output artifacts\runs\finish02-planner-diagnosis-reproduction-20261227-new
& $p -m pytest -q tests
Remove-Item Env:PYTHONPATH
```

## Finish 03 — Reduce planner latency and handle missed deadlines (2026-12-27)

**Result: PARTIAL / offline.** The new candidate-batched ranker preserves same-horizon choices against the legacy ranker, but most model/horizon options exceed the measured 40 ms period. The reactive fallback is explicit; the v2 planner was not made default, and no hard-real-time claim is made.

### Actual commands and environment

Executed in Windows PowerShell from the REWIND checkout with `.venv-phase09-release`, CPython 3.11.9, NumPy 2.4.6, CPU PyTorch 2.16.0+cpu, pytest 9.2.0, Gymnasium 1.4.0, Gymnasium Robotics 1.4.3, and MuJoCo 4.2.0. Hardware: Intel Core i3-1215U, 6 cores / 8 logical processors. PyTorch used one intra-op thread, one inter-op thread, and one worker.

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path 'src').Path
& $p --version
& $p -m pip show numpy torch pytest gymnasium gymnasium-robotics mujoco
& $p -m rewind.study.planner_latency --profile pilot --output artifacts\runs\finish03-planner-latency-singlethread-20261227
& $p -m pytest -q tests\test_planner_latency.py
& $p -m pytest -q tests
& $p -m compileall -q src\rewind\study\planner_latency.py tests\test_planner_latency.py
Remove-Item Env:PYTHONPATH
& $p -m pip check
git diff --check
```

- Pilot output: `artifacts/runs/finish03-planner-latency-singlethread-20261227/`; status `PARTIAL_OFFLINE_LATENCY`. It profiled 120 saved decision contexts for each of MLP/GRU and H=10/30, with eight warm-ups per pair: **480 paired decisions**, 10 distinct roots, six saved state indices, and 0 simulator environments. OpenMP, MKL, OpenBLAS, NumExpr, and PyTorch were forced to one thread. The existing diagnosis split checksum passed; 241 sealed roots stayed unopened.
- Complete warning + rank + first-command p50/p95/p99 (ms): reference **82.08/244.21/254.11**, v2 **43.76/114.51/121.45**; deadline misses **359/480** vs **270/480**. By configuration, MLP/H=10 v2 was **20.62/25.41/27.79 ms** with 0/120 misses; MLP/H=30 **58.27/64.83/66.85** with 117/120; GRU/H=10 **37.04/44.10/46.08** with 34/120; GRU/H=30 **110.08/120.99/131.21** with 119/120. Full reference values, skill-count groups, all-step samples, stage timings, and misses are in `docs/PLANNER_LATENCY.md` and the report JSON.
- Parity/quality: 0 same-horizon choice changes in 480 comparisons; maximum cost-component delta `1.2279e-5` against `1e-4`; **9/9** available archived D checkpoints matched; 4 paired safety fallbacks. H=10 differed from H=30 on **9/120 MLP** and **38/120 GRU** decisions. Saved evaluator-only MLP branches succeeded on **29/40** H=10 vs **26/40** H=30 validation checkpoint choices across five roots; repeated checkpoints are correlated and this is not closed-loop policy evidence.
- Steps vs decisions: v2 rollout batch-step p50/p95/p99 **2.62/4.88/6.12 ms** over 9,510 samples; network forward **0.68/2.55/3.33 ms** over 9,514 samples. Warning alone **0.22/0.29/0.35 ms** (120); selected-command dispatch **0.22/0.44/0.57 ms** (480). Historical Phase 09 D timing (**79.17 ms median / 122.13 ms p95**) is a different workload and is not mixed with this saved-trace profile.
- Focused latency suite: **12 passed, 0 failed, 0 skipped**. Full suite: **131 passed, 0 failed, 0 skipped** in **22.03 s**. `compileall`, `pip check`, and `git diff --check`: PASS; Git reported only LF/CRLF notices. No test failures remained.

### Changed files, artifacts, and remaining work

- Finish 03 files: `configs/planner-latency-v1.toml`, `src/rewind/study/planner_latency.py`, `tests/test_planner_latency.py`, `docs/PLANNER_LATENCY.md`, `README.md`, `docs/FINISH.md`, and `docs/STATUS.md`. `rewind.planner`, `plan-demo`, the Phase 09 freeze/config/checkpoints/results, and existing Finish 01/02 work were preserved.
- The report/run manifest, decision pairs, provenance, archived-decision parity, horizon branch comparison, and stage profile are in `artifacts/runs/finish03-planner-latency-singlethread-20261227/`. There were 0 new roots opened, 0 simulator environments created by the profiler, and no Phase 09 or final-test run.
- Finish 03 remains **PARTIAL**: MLP/H=10 had 0/120 measured misses and p95/p99 below 40 ms on this profile, but its choices differ from H=30 and policy quality is not established; all other model/horizon p95s exceed the period. The asynchronous helper is not integrated into a live controller. Keep learned planning offline/non-default and retain the reactive baseline. This timing finding does not block unrelated replay or vision development. No commit or push was made; HEAD remains `c1238120c787f7bc0177932e0c21661900d0289e`.
- Reproduction should use a new output directory because the runner refuses to overwrite an existing report:

  ```powershell
  $p = '.\.venv-phase09-release\Scripts\python.exe'
  $env:PYTHONPATH = (Resolve-Path 'src').Path
  & $p -m rewind.study.planner_latency --profile pilot --output artifacts\runs\finish03-planner-latency-reproduction-20261227-new
  & $p -m pytest -q tests
  Remove-Item Env:PYTHONPATH
  ```

## Finish 05 — Complete Phase 10 vision (2026-12-27)

  **Result: PARTIAL / offline.** Added a separate, opt-in vision-v2 RGB-D pipeline without changing legacy dispatch or Phase 09. It completed real closed-loop RGB-D development episodes and evaluator-only segmentation comparisons, but small-sample tracking degradation and latency above the 40 ms period prevent promotion; TAPNext++ was not run and no adapter is claimed complete.

  ### Commands and environment

  Executed from the REWIND root in PowerShell with `.venv-phase09-release`: Windows 11 / build `10.0.26300`, CPython **3.11.9**, NumPy **2.4.6**, CPU PyTorch **2.16.0+cpu**, Gymnasium **1.4.0**, Gymnasium Robotics **1.4.3**, MuJoCo **4.2.0**, pytest **9.2.0**, one worker and single-thread OpenMP/MKL/OpenBLAS.

  ```powershell
  $p = '.\.venv-phase09-release\Scripts\python.exe'
  $env:PYTHONPATH = (Resolve-Path 'src').Path
  & $p --version
  & $p -m rewind.study.vision --profile smoke --output artifacts\runs\finish05-vision-v2-final3-20261227
  & $p -m pytest -q tests\test_vision.py
  & $p -m pytest -q tests\test_study_smoke.py
  & $p -m pytest -q tests
  & $p -m rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226
  Remove-Item Env:PYTHONPATH
  & $p -m pip check
  git diff --check
  ```

  - Vision-v2 direct CLI: exit 0, report `PARTIAL`; **8 policy episodes**, 0 technical failures, 1 train + 1 development-validation root, 18 sealed-test roots assigned / 0 reset. Seven of nine screened train/validation candidates were rejected by the fixed pre-action `0.10 m` goal-lift filter. Root split checksum: `71bfb77a7cd8fd5e088ea0a5be85e82b36782bd4aad61ffef323c2d6c79b8bed`.
  - Calibration and observation boundary: **16/16** project/backproject and **16/16** rendered-scene projection checks passed. The clean scripted baseline succeeded 1/1 with 98/100 valid tracks, 2% dropout, 6.04 cm mean / 6.93 cm p95 position error, and **71.43 ms p95 sensor latency**. Privileged segmentation+depth measured 1.96 cm mean / 2.58 cm p95 over 140 correlated frame samples. The one-root reactive policy harmed the clean pair (0/1 vs 1/1); familiar-opening rescue was 0/1 given one baseline-failure case. These are not rate estimates.
  - Across 700 correlated validation steps including stress variants, context-only pooled dropout/error/latency were 25.43% / 20.57 cm mean / 55.74 cm p95 / 68.59 ms p95. The steps are not independent samples. One-step observation delay reached age one and fell back on 47% of steps.
  - TAPNext++ upstream commit `730cda1c730877cfedbe01bf87fb1cadb78a565d` and Apache-2.0 terms were recorded; local checkpoint, `tapnet`, and `torchvision` were absent, PyTorch is CPU-only, no weights were downloaded, and report row is `NOT_RUN` with null metrics.
  - Focused vision + frozen-input tests: **21 passed, 0 failed, 0 skipped**; final full suite: **144 passed, 0 failed, 0 skipped** in **20.06 s**. Phase 04 audit passed (30 train roots, 330 trajectories, 182 loss events, 6,795 negative / 197 positive labels, 0 technical failures, deterministic regeneration SHA-256 `99bfd9f0d6932f363d4452f22df20e01bc7cd19c8544cbb1a3f31a18a91be24d`); manifest `artifacts/runs/20261227T153912-1469763401e0414a93afeaf1a7416788/run.json`. `pip check`: PASS. A first full-suite run correctly caught four frozen-input mismatches after a temporary edit to `docs/CONTRACT.md`; the locked document was restored byte-for-byte, the freeze config was not modified, the eight freeze tests passed, and the final full suite is green.

  ### Files, artifacts, and limitations

  - Finish 05 files: `configs/vision-v2.toml`, `src/rewind/study/vision.py`, `tests/test_vision.py`, `docs/VISION_V2.md`, `README.md`, `docs/STATUS.md`, and this closeout. `docs/CONTRACT.md` is back at its Phase 09 locked digest; `configs/phase09-freeze.json`, frozen code/checkpoints, consumed Phase 09 outcomes, and `src/rewind/study/__init__.py` remain unchanged.
  - Run `artifacts/runs/finish05-vision-v2-final3-20261227/` contains the report/manifest, root split and seed screening, validation CSVs, aligned traces, camera profile/calibration, two standard-library RGB PNGs, JSON viewer case, and estimated-vs-truth SVG. Audit output is under `artifacts/runs/20261227T153912-1469763401e0414a93afeaf1a7416788/`.
  - **Limitations/next:** one root per active group is not official validation or final evaluation. The clean sensor p95 is over six control periods; the reactive policy harmed the clean pair and did not rescue the opening case. Keep vision offline; improve occlusion/camera-shift tracking, gather authorized development roots, retrain/validate learned models on hybrid observations, and obtain a compatible TAPNext++ checkpoint/runtime before claiming integration. Do not open the 18 sealed vision roots or reuse Phase 09's consumed cohort. No commit, push, or hosted CI run.
  - **Interview-defensible choice:** construct learner/controller state only from public gripper/finger proprioception and causal RGB-D estimates, then test invariance by changing hidden cube coordinates while holding the sensory input fixed. This is easier to audit than trying to remove truth fields after building a full simulator state.

### Tracking robustness follow-up — 2026-12-27

- **Changes:** `src/rewind/study/vision.py` now preserves remaining valid depth pixels when a local occluder makes other depth values invalid, predicts causally for at most 3 missing steps while adding 0.005 m uncertainty per step, and uses per-frame camera extrinsics only when the calibrated pose change is within 5 cm / 5 degrees. Synthetic occlusion is placed at the current evaluator-projected cube center; privileged coordinates only generate the mask and never enter the policy observation. Added tests for partial occlusion, bounded predictions/expiry, and calibrated-pose bounds. Updated `configs/vision-v2.toml`, `tests/test_vision.py`, `docs/VISION_V2.md`, `README.md`, `docs/STATUS.md`, and this closeout.
- **Actual smoke:** Python 3.11.9, NumPy 2.4.6, MuJoCo 4.2.0, Gymnasium 1.4.0, CPU PyTorch 2.16.0+cpu, Windows, one worker. Run `artifacts/runs/finish05-vision-tracking-final-20261227/`: 8 policy episodes, 0 technical failures, 1 train + 1 development-validation root, 18 sealed roots assigned / 0 opened. Camera shift: 56 measured + 6 predicted steps, 38 fallback, 44% measurement dropout, 4.00 cm mean / 10.99 cm p95 valid-estimate error, 90.55 ms sensor p95. Occlusion: 52 measured + 5 predicted + 43 fallback across 100 steps; within the 5 masked steps, 2 measured, 2 predicted, 1 abstained; 16.09 cm mean / 41.53 cm p95 valid-estimate error, 87.72 ms sensor p95. Both stress episodes failed task success.
- **Verification:** targeted `pytest -q tests\test_vision.py`: **16 passed, 0 failed, 0 skipped** in 0.63 s; full suite: **147 passed, 0 failed, 0 skipped** in 15.74 s. Phase 04 audit PASS, deterministic regeneration passed, 0 technical failures; `pip check`, `compileall`, and `git diff --check` exited 0 (line-ending notices only). Audit manifest: `artifacts/runs/20261227T155618-a2e738714f15445cb59bde03d09d5ecc/run.json`.
- **Limitations:** one-root, development-only observations; shifted-camera behavior relies on fresh per-frame calibration from the simulator, not vision-based camera pose recovery. Sensor p95 exceeds the 40 ms period. Conditional error fell on the stress rows while abstention rose; this does not prove a task benefit. Keep vision offline and Phase 09’s frozen pilot untouched.
- **Reproduce (PowerShell from the repository root; choose a fresh output directory):**

  ```powershell
  $p = '.\.venv-phase09-release\Scripts\python.exe'
  $env:PYTHONPATH = (Resolve-Path 'src').Path
  & $p -m rewind.study.vision --profile smoke --output artifacts\runs\vision-tracking-reproduction-new
  & $p -m pytest -q tests
  & $p -m rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226
  Remove-Item Env:PYTHONPATH
  & $p -m pip check
  ```

### Component-label performance recheck — 2026-12-29

- **Result:** retained the dependency-free 8-connected run-length component labeler after exact comparison against the previous flood-fill reference. On synthetic 320×320 masks, three repeats each measured sparse reference/run-length median/p95 **5.11/5.62 vs 4.03/4.48 ms** and dense **73.50/116.38 vs 5.91/6.45 ms**. This is a component-only benchmark, not a sensor deadline claim.
- **Commands/environment:** CPython 3.11.9, NumPy 2.4.6, MuJoCo 4.2.0, Gymnasium 1.4.0, CPU PyTorch 2.16.0+cpu in `.venv-phase09-release` on Windows; one worker.

  ```powershell
  $p = '.\.venv-phase09-release\Scripts\python.exe'
  $env:PYTHONPATH = (Resolve-Path 'src').Path
  & $p -m rewind.study.vision --profile smoke --output artifacts\runs\finish05-vision-rle-20261229
  & $p -m pytest -q tests\test_vision.py
  & $p -m pytest -q tests
  Remove-Item Env:PYTHONPATH
  & $p -m pip check
  ```

- **Evidence:** smoke exited 0 with 8 policy episodes, 0 technical failures, and 16/16 projection plus 16/16 rendered-scene checks. The clean case stayed 1/1 successful with 98/100 measured tracks and 6.05 cm mean / 6.93 cm p95 conditional position error. Pooled sensor p95 was **202.71 ms** and clean-case p95 **301.04 ms** versus 40 ms; end-to-end timing did not improve in this one run and remains offline. Artifact report: `artifacts/runs/finish05-vision-rle-20261229/vision-v2-report.json`.
- **Verification:** focused suite **18 passed, 0 failed, 0 skipped**; full suite **149 passed, 0 failed, 0 skipped**; `pip check` passed. No Phase 04 audit was rerun in this recheck. The Phase 09 frozen study was not run or modified; no sealed roots were opened.
- **Files/next:** `src/rewind/study/vision.py`, `tests/test_vision.py`, `docs/VISION_V2.md`, `docs/STATUS.md`, and `docs/FINISH.md`. Next, profile render, backprojection, and component-label stages separately and address the measured end-to-end bottleneck; maintain offline status, and leave TAPNext++ explicitly incomplete until its checkpoint/runtime are available.

### Vision render/backprojection/label profile — 2026-12-29

- **Result:** added `python -m rewind.study.vision_profile` and opt-in tracker stage timers. On one seed-42 diagnostic scene (320×320, 10 warm-ups, 100 samples), per-camera render p50/p95 was **9.89/13.04 ms** and **10.25/21.17 ms**. Backprojection p50/p95 was **5.89/8.28 ms** and **6.33/10.08 ms**; component labeling **1.26/1.54 ms** and **0.91/1.34 ms**. The production two-view sensor cycle p50/p95/p99 was **49.13/58.07/63.51 ms**, with **100/100** samples over 40 ms. Mask construction p50/p95 was **3.52/4.81 ms** and **4.03/6.20 ms**.
- **Commands/environment:** CPython 3.11.9, NumPy 2.4.6, MuJoCo 4.2.0, Windows CPU, one worker, single-thread OMP/MKL/OpenBLAS. No physics steps, policy rollout, or reserved evaluation roots.

  ```powershell
  $p = '.\.venv-phase09-release\Scripts\python.exe'
  $env:PYTHONPATH = (Resolve-Path 'src').Path
  & $p -m rewind.study.vision_profile --seed 42 --samples 100 --warmup 10 --output artifacts\runs\finish05-vision-stage-profile-20261229
  & $p -m pytest -q tests
  Remove-Item Env:PYTHONPATH
  & $p -m pip check
  git diff --check
  ```

- **Evidence/limitations:** report `artifacts/runs/finish05-vision-stage-profile-20261229/vision-stage-profile.json`; full suite **150 passed, 0 failed, 0 skipped**; `pip check`, compilation, and diff check passed. The fixed-scene profile is not directly comparable to the previous mixed-scenario smoke. Rendering, backprojection, and mask construction now stand out over labeling, but the complete capture cycle still misses the 40 ms period; keep vision offline. No Phase 04 audit or Phase 09 study rerun.
- **Files:** `src/rewind/study/vision.py`, new `src/rewind/study/vision_profile.py`, `tests/test_vision.py`, `README.md`, `docs/VISION_V2.md`, `docs/STATUS.md`, and `docs/FINISH.md`.

## Finish 06 — train multi-seed models and diagnose planner loss (2026-12-29)

- **Result:** PARTIAL development evidence. Added isolated `model_replicates` training/config/tests and a separate fresh-seed planner diagnosis/latency config. The Phase 09 freeze, consumed cohort, and all test roots were left untouched.
- **Failure/fix:** the first MLP training attempt caught a new adapter-rank mismatch before a checkpoint was written. The MLP path was corrected to pass its 2-D batch directly (the GRU retains its 3-D sequence batch), and a regression test now checks both ranks; the final three-seed command completed.
- **Commands executed:** from repository root with the locked release venv and `PYTHONPATH=src`: `& $p -m rewind.study.model_replicates --dataset artifacts\datasets\phase04-pilot-final-20261226 --output artifacts\runs\finish06-model-replicates-executed-20261229`; `& $p -m rewind.study.planner_diagnosis --profile pilot --config configs\planner-diagnosis-finish06-v1.toml --output artifacts\runs\finish06-planner-diagnosis-executed-20261229`; `& $p -m rewind.study.planner_latency --profile pilot --input artifacts\runs\finish06-planner-diagnosis-executed-20261229 --config configs\planner-latency-finish06-v1.toml --output artifacts\runs\finish06-planner-latency-executed-20261229`. A final `& $p -m pytest -q tests`, `& $p -m pip check`, compile check, and `git diff --check` follow the documentation changes.
- **Environment:** CPython 3.11.9, pip 26.3.1, NumPy 2.4.6, PyTorch 2.16.0+cpu, Gymnasium 1.4.0, Gymnasium Robotics 1.4.3, MuJoCo 4.2.0, pytest 9.2.0; single CPU worker/thread. Model training took **214.58 s** and created 12 checkpoints whose reload outputs matched.
- **Measured results:** 30 train / 17 calibration / 53 validation roots, all disjoint; no test roots opened. Trained MLP, GRU, logistic, and GRU risk models with seeds `20261229`, `20261230`, and `20261231`; fit scalers on train roots, selected models/thresholds on calibration roots, and left the selected risk threshold fixed for validation. The full baseline/model spread and event metrics are in `docs/MULTISEED_MODEL_STUDY.md`.
- **Planner result:** fresh 5-root-per-cohort pilot completed 110 policy episodes and 231 forks with 0 technical failures/censored. Familiar-opening validation success B `5/5` vs D `4/5`; one new diagnosis trace first diverged at `s[26]` (B `CONTINUE`, D `STABILIZE`) before onset at `s[27]`, consistent with a possible timing/ranking issue but not causal proof. Batched saved-context p95 improved from **231.56 ms** to **108.34 ms** over 480 decisions, still above 40 ms; same-horizon parity was 480/480.
- **Verification:** final full suite **162 passed, 0 failed, 0 skipped** in **17.80 s**; focused model-replicate tests **5 passed, 0 failed, 0 skipped**; `pip check`, `compileall`, and `git diff --check` passed (only LF/CRLF notices). No final evaluation/test roots were opened; no frozen-test command, commit, or push.
- **Changed files:** `configs/model-replicates-v1.toml`, `configs/planner-diagnosis-finish06-v1.toml`, `configs/planner-latency-finish06-v1.toml`, `src/rewind/study/model_replicates.py`, additive config-path/report-scope support in `src/rewind/study/planner_diagnosis.py` and `src/rewind/study/planner_latency.py`, `tests/test_model_replicates.py`, `docs/MULTISEED_MODEL_STUDY.md`, `README.md`, `docs/STATUS.md`, and `docs/FINISH.md`. Artifacts: `artifacts/runs/finish06-model-replicates-executed-20261229/`, `artifacts/runs/finish06-planner-diagnosis-executed-20261229/`, and `artifacts/runs/finish06-planner-latency-executed-20261229/`.
- **Limitations/next:** perfect warning scores occur only on this scripted validation cohort; the relative-motion baseline also detected all 159 validation events. The planner sample is small, v2 latency remains over budget, and new models were not substituted into D. Keep the planner offline, retain B, and do not claim hardware/generalization. PowerShell reproduction commands are in `docs/MULTISEED_MODEL_STUDY.md`.