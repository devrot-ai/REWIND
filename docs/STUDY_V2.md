# Study-v2 reproducible pipeline

## Status and scope

Finish 01 adds an opt-in `python -m rewind.study_v2` path. Its smoke gate is verified; the overall research phase remains **PARTIAL** because only a small development profile was run. It is not a Phase 09 rerun, a confirmatory evaluation, or evidence of generalization. The consumed Phase 09 pilot and its lock/configuration were not changed, and the old frozen-test command was not run.

The legacy and v2 interfaces are intentionally separate:

| Legacy entry point | What `validation` means in the current checkout |
| --- | --- |
| `rewind collect --profile ...` | `experience_collection.collect_episode_store` calls `episode_store.build_split_manifest` before screening/collection. That manifest assigns root groups, but the collector collects only selected `train` roots; it does not populate official validation/test trajectories. |
| `rewind train-dynamics` / `eval-dynamics --split validation` | `_load_training_episodes` loads only Phase 04 roots assigned `train`; `_stable_internal_partition` reserves a deterministic holdout from those training roots. |
| `rewind train-risk` / `eval-risk --split validation` | `load_risk_data` loads only Phase 04 training roots; `partition_training_roots` makes train/calibration/validation subsets inside that training cohort. |
| `rewind plan-demo --split validation` | `_select_validation_snapshot` intersects the dynamics and risk internal holdouts and insists the roots are assigned Phase 04 `train`. |
| `rewind export-demo --split validation` | `export_demo_bundle` uses an internal risk holdout from Phase 04 training roots, with clearly tagged training-pilot fallbacks. |
| `rewind.study smoke` | Finish 00 Windows software-smoke wrapper; it is not the v2 data/training pipeline. |
| `rewind.study_v2 run --profile smoke` | New SHA-256 root-level train/validation/test assignment, with disjoint model-selection, threshold, and calibration root groups. |

The meaning of the old `--split validation` options was preserved; they do not silently become official validation data.

## Frozen v2 assignment and seed ledger

- `configs/study-v2.toml` and `configs/study-v2-seeds.json` are versioned inputs whose hashes are bound into every dataset/run manifest. Candidate root seeds are `9000000..9007999`; SHA-256 of the fixed salt and root-scene ID maps each root to 70% train, 15% validation, or 15% test before any simulator reset or variant generation.
- The validation group is deterministically split into 20% calibration roots and, from the remainder, separate 50/50 model-selection and threshold-selection groups. The groups are root-disjoint; every branch and every window inherits its parent root's group.
- The reserved test candidates (1,211 in the observed assignment) and 20 fresh held-out disturbance seeds (`9800000..9800019`) are assigned in `splits.json` but are never passed to `reset`, screening, collection, training, calibration, or threshold selection. Audit also checks for their absence from episode, screening, attempt, and snapshot records.
- The ledger records Phase 01 seed recipes, the entire legacy Phase 04 root pool `2000..3199` as conservatively exposed (including Phase 09 and Phase 11 reuse), the Phase 04 fresh-disturbance range `5000000..5000019`, Phase 09 reserved controller seeds, and root IDs recovered from the local Phase 11 report when present. Source checksums are kept with the ledger. A clean clone without ignored historic manifests uses the checked-in conservative ranges and records that exact sampled legacy identities cannot be independently recovered there.
- The v2 candidate and fresh-final namespaces are checked against those historical ranges before collection. The old Phase 09 freeze manifest and historical outcomes are not inputs to v2 assignment or model fitting.

## Collection, labels, and visibility boundary

- A root is accepted/rejected using the *initial pre-action public observation* and the same configured `0.10 m` airborne-goal lift threshold for clean, gripper-opening, and lateral-force examples. Every candidate decision, rejection, and technical screening failure is retained in `study-manifest.json`; collection expands only by fixed, predeclared seed blocks, never by choosing individual successful outcomes.
- Accepted roots reuse the Phase 04 root collector, snapshots, pairing, and `failure_labels.toml` labeler. Each selected root contributes clean episodes, gripper-opening baseline/recovery branches, and a three-step 20 N lateral-force baseline/recovery pair from a verified post-lift snapshot when available. Not-reached snapshots and technical failures remain separate from task outcomes. Episodes have a 100-action deadline and the existing five-consecutive-final-step hold criterion.
- Model inputs are derived only with the Phase 04 positive public-feature allowlist (`gripper/cube position`, relative position, finger state, rotations/velocities, achieved and desired goals). Dynamics training uses requested actions for each supervised transition. Risk forecasting ends at current state `s[t]` and uses requested actions only through `a[t-1]`; it never consumes `a[t]`, future observations, applied actions, fault schedule, controller stages, labels, episode outcomes, run IDs, or MuJoCo internals. Simulator snapshots and evaluator annotations are not feature inputs.
- Loss forecasts are for a new onset in the next `H=10` controls (`0.4 s` at measured `dt=0.04 s`) under uninterrupted baseline continuation, after verified lift. Post-onset, intervention/recovery, active-disturbance, incomplete, and right-censored windows are rejected. The separate onset table and onset state index are retained.

## Training and selection

- Persistence and constant-velocity dynamics are evaluated beside the real CPU residual MLP and GRU. Scalers are fitted only on selected training roots. MLP/GRU selection and early stopping use v2 model-selection roots; recorded future requested actions are explicitly supplied for open-loop score comparison, but future observations are not fed back and learned rollouts call no simulator. Reports contain 1/5/10/20-step cube/gripper position error and relative drift, stratified by controller-stage and near-contact proxy; these are offline strata, not hidden contact inputs.
- Logistic and GRU risk predictors are fit on training roots, with class weights and normalization from training only. Model choice uses the disjoint model-selection roots. Temperature calibration uses only the disjoint calibration roots. Alarm threshold/dwell/release/cooldown are selected on the separate threshold roots under the configured budget of at most five false alarms per 100 clean episodes and the v2 minimum useful event recall of `0.30`.
- If no threshold meets both budget and minimum recall, the exported decision uses the reactive-baseline fallback; it does not turn a low-recall score into an intervention. Probability semantics are called calibrated only when temperature fitting actually succeeded.
- Checkpoints bind feature order, seed, CPU settings, scaler, best epoch, config/code/package provenance, root lists, split checksum, and study-manifest checksum. Explicit checkpoint paths are required; loaders reject old schemas, wrong feature order, stale split/config hashes, mismatched model pairs, or non-training scaler roots. Writes are atomic and `--resume` validates the frozen split, profile, config, code and store provenance before continuing.

## Profiles and observed smoke

`smoke` is the fast default: blocks of four candidates, at most two blocks per selected group, minimum one positive/20 negative forecast windows and one event root per group, two short training epochs, and at most 16 root-balanced dynamics windows. `research` is opt-in: blocks of eight, at most three blocks (an explicit local candidate cap), minimum 10 positive/200 negative forecast windows and three event roots per group, up to 30 epochs and at most 64 dynamics windows. If a profile reaches its cap without those class/event counts, it reports `PARTIAL`; it does not silently lower minima. The CPU research profile was not run in Finish 01.

Observed `smoke` run on CPython 3.11.9, Gymnasium 1.4.0, Gymnasium Robotics 1.4.3, MuJoCo 4.2.0, NumPy 2.4.6 and CPU PyTorch 2.16.0+cpu (one worker):

- Four predetermined candidate blocks screened; 9 selected roots: train 2, model-selection 1, threshold 3, calibration 3. Assigned group totals were train 5,601; model-selection 475; threshold 475; calibration 238; reserved test 1,211 plus 20 fresh final roots. No reserved root was opened.
- Collected 117 episodes, 0 technical failures, and 54 verified loss events across baseline/recovery traces. Baseline-continuation forecast labels by event/policy: gripper opening 61 positive / 1,352 negative; lateral force 0 / 613; clean 0 / 676. Class counts were train 13/586, model-selection 7/293, threshold 20/883, calibration 21/879 (positive/negative). These are small, root-correlated development counts, not independent samples.
- Collection measured **94.09 CPU seconds**, **132.01 wall seconds**, and **6,237,907 bytes**. Block summaries persist elapsed CPU time, bytes, class prevalence, event roots, fixed block index and expansion rule before any next block is considered.
- MLP and GRU trained and reloaded; dynamics reload reproduced the exact prediction. Selected GRU’s 1-step error across 16 validation windows was 0.41 cm cube / 1.83 cm gripper / 1.95 cm relative drift; at 20 steps it was 7.43 / 2.23 / 5.80 cm. Only one model-selection root contributed those 16 windows; values are illustrative, not generalization evidence. Full baseline/model and contact-proxy tables are in `dynamics-validation.json`.
- Logistic and GRU selected/calibrated with three calibration roots. On the separate threshold group the selected GRU detected **0/9 events** with **0 false alarms across 3 clean episodes**; no threshold met the declared 30% recall floor and five-per-100-clean budget. Therefore the validation decision is `REACTIVE_BASELINE`, not a learned warning; no advance-warning success is claimed. Risk selection used one model-selection root with only seven positive windows.
- The pipeline perturbed all observations after `s[t]` and requested actions from `a[t]` onward; the exported risk score was bit-identical. Both model checkpoints reloaded identically. Final-root absence, alignment, finite arrays, feature allowlist, checksum, root disjointness and label censoring checks passed.

Run files are in `artifacts/datasets/finish01-study-v2-smoke-final-20261227/` and `artifacts/runs/finish01-study-v2-smoke-final-20261227/`: `study-manifest.json`, `splits.json`, episode arrays/snapshots/labels, `data-audit.json`, `dynamics-validation.json`, `risk-validation.json`, `validation-decision.json`, two dynamics checkpoints, the risk checkpoint, and a checksummed `run-manifest.json`.

## Reproduction

Use the Windows Python 3.11 release environment. From a fresh checkout, the command below creates a new ignored dataset and run; choose new output names if those paths already exist. Finish 01 verified the same command path from a fresh local Git checkout using the installed locked dependency environment; a fresh dependency installation was not repeated locally.

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
& $p -m rewind.study_v2 run --profile smoke --dataset artifacts\datasets\finish01-study-v2-smoke-final-20261227 --output artifacts\runs\finish01-study-v2-smoke-final-20261227
& $p -m rewind.study_v2 audit-data --dataset artifacts\datasets\finish01-study-v2-smoke-final-20261227
& $p -m pytest -q tests
& $p -m rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226
& $p -m pip check
git diff --check
```

The v2 smoke pipeline returned `PASS_PIPELINE_SMOKE`; this is software-path evidence only. Keep the final test roots sealed until the protocol is frozen and an authorized untouched evaluation is ready. Phase 09's consumed cohort must not be used for tuning or confirmatory claims.