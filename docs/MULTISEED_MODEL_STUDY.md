# Finish 06 — multi-seed models and planner diagnosis

## Scope and split boundary

The opt-in `rewind.study.model_replicates` runner trained CPU dynamics and risk models on the existing Phase 04 train roots, selected models and alarm thresholds on the disjoint calibration roots, and reported untouched validation roots. The original Phase 09 freeze, consumed cohort, and frozen test command were not changed or run. The old 11/20 versus 17/20 result motivated the question only; no policy or threshold was tuned against it.

The run used 30 train roots, 17 calibration roots, and 53 validation roots. The groups are pairwise disjoint under split checksum `67975996264a6009742aac10c293723a6be240063bb0ae7567a270b68378393a`. Eligible forecast windows were 197 positive / 6,795 negative in training, 114 / 3,840 in calibration, and 341 / 11,985 in validation. Test rows were absent and final/test roots were not opened. All fitted scalers record train-root provenance.

## Model selection and validation

Three initializations (`20261229`, `20261230`, `20261231`) were trained for each of dynamics MLP, dynamics GRU, logistic risk, and risk GRU. Dynamics used AdamW and selected the replicate with the lowest root-balanced clean-calibration five-step position error. Risk selection used calibration average precision, then Brier score; temperature and the operating point were also fit on calibration only. The unchanged operating point was evaluated on validation with a limit of five false alarms per 100 clean episodes.

### Dynamics, root-balanced validation error

Each value is the mean ± sample standard deviation across three training seeds of the per-root mean error. Errors are centimetres; relative-position drift is the predicted-vs-observed cube-minus-gripper displacement. The 53 validation roots each contribute clean-trajectory rollout windows at horizons 1, 5, 10, and 20. Future requested commands are supplied for this recorded-action prediction comparison; future observations and applied actions are not rollout inputs.

| Model | Horizon | Cube position | Gripper position | Relative drift |
|---|---:|---:|---:|---:|
| MLP | 5 | 1.04 ± 0.34 | 0.59 ± 0.09 | 1.14 ± 0.27 |
| GRU | 5 | 1.13 ± 0.18 | 0.56 ± 0.03 | 1.35 ± 0.12 |
| MLP | 20 | 13.32 ± 1.85 | 2.95 ± 0.41 | 12.28 ± 1.36 |
| GRU | 20 | 4.26 ± 0.40 | 1.59 ± 0.14 | 4.07 ± 0.69 |

The five-step calibration choice was MLP seed `20261229`; this does not imply MLP is uniformly better. On validation GRU had lower 20-step drift, while both learned models reduced gripper error substantially versus the simple baselines at five steps.

### Baselines on the same clean validation windows

Baseline values are root mean ± sample standard deviation across the 53 validation roots. Persistence carries the last observed position forward; constant velocity extrapolates from observed history.

| Baseline | Horizon | Cube position (cm) | Gripper position (cm) | Relative drift (cm) |
|---|---:|---:|---:|---:|
| Persistence | 5 | 0.019 ± 0.002 | 4.273 ± 0.774 | 4.291 ± 0.774 |
| Constant velocity | 5 | 0.006 ± 0.010 | 4.271 ± 0.773 | 4.276 ± 0.775 |
| Persistence | 20 | 8.114 ± 0.969 | 4.794 ± 1.040 | 5.496 ± 0.690 |
| Constant velocity | 20 | 8.061 ± 0.974 | 4.789 ± 1.044 | 5.452 ± 0.701 |

These are deterministic baselines; their spread is across roots, not random seeds. Full 1/5/10/20-step tables, contact-proxy breakdowns, and per-root rows are in the report JSON.

### Risk prediction and relative-motion comparison

The target is a new loss-of-grasp onset in the next 10 control steps under uninterrupted baseline continuation (`0.4 s` at the recorded `0.04 s` control interval). It is not the probability that a recovery alternative succeeds. Validation included 12,326 forecast labels and 159 event instances over 53 roots. Metrics below are mean ± sample SD across the three model seeds, with event and alarm counts evaluated on the validation roots.

| Predictor | Validation PR-AUC | Brier | Event recall | Median warning | False alarms / 100 clean episodes |
|---|---:|---:|---:|---:|---:|
| Logistic | 1.000 ± 0.000 | 0.00001431 ± 0.00000060 | 1.000 ± 0.000 | 0.04 ± 0.00 s | 0.00 ± 0.00 |
| GRU | 1.000 ± 0.000 | 0.000000044 ± 0.000000016 | 1.000 ± 0.000 | 0.04 ± 0.00 s | 0.00 ± 0.00 |
| Relative motion | 0.995 ± 0.023 across roots | 0.000731 overall; root mean 0.000729 ± 0.001043 | 159/159 | 0.04 s root mean | 0.00 overall |
| Train-prevalence only | — | 0.026900 | 0/159 | none | 0.00 overall |

Calibration selected risk GRU seed `20261230` and threshold `0.9975677142` (release threshold `0.4987838571`). Its selected threshold met the declared calibration budget, and the validation threshold was not changed. The perfect event recall is specific to these scripted gripper-opening traces: both learned predictors and the relative-motion baseline warn one control step before the annotated onset. It is not evidence that an unannounced physical impulse can be forecast before its first observable effect, nor evidence of generalization to real robots.

## Fresh planner diagnosis

The separate planner diagnosis used a preassigned seed namespace beginning at `9,950,000`, disjoint from the historical Phase 09 roots and the earlier Finish 02 pool. The pilot ran five diagnosis roots and five validation roots, with clean and familiar gripper-opening conditions: 110 policy episodes, 231 evaluator-only forks, zero technical failures/censoring, and zero sealed test roots opened. Policy D uses the existing Phase 07 model/checkpoint pair; the newly trained Finish 06 models were not silently substituted into D.

On the five fresh validation gripper-opening roots, success counts were A `0/5`, B `5/5`, C `2/5`, D `4/5`, D2 `3/5`, and E `4/5`. All clean validation arms succeeded `5/5`. B had 8 total interventions and D 9. D2's `0.75` switching weight was a pre-existing exploratory setting; it was not adjusted during this Finish and did not outperform B. These counts are a small development pilot, not a confirmatory comparison.

One replayable diagnosis case (`finish02-root-9950015`, onset at state `s[27]`) first diverged at the action issued from `s[26]`: B issued `CONTINUE`, while D selected `STABILIZE`. The next-state maximum position difference was only `0.0000855 m`, with requested-action difference `0.00284`; B then started `RETRY_FROM_ABOVE` at `s[28]` and succeeded, while D failed. This trace is consistent with D acting on a one-step-ahead predicted risk using the wrong ranked skill, but one case cannot establish the cause. The aggregate pilot retains B as the reference and keeps D research-only.

## Planner latency

The profiler compared the unchanged reference ranker with candidate-batched v2 on the same 120 saved decision contexts for each of MLP/GRU and 10/30-step horizons (480 decisions total, 10 roots, eight warm-ups per model/horizon). Timing excludes MuJoCo, rendering, and artifact recording and includes candidate expansion, inference, scoring, ranking, warning, and selected-command dispatch.

| Complete warning + rank + command path | p50 | p95 | p99 | Over 40 ms |
|---|---:|---:|---:|---:|
| Reference | 69.47 ms | 231.56 ms | 281.92 ms | 351/480 |
| Batched v2 | 36.77 ms | 108.34 ms | 153.90 ms | 214/480 |

Same-horizon choices matched in all 480 comparisons. The v2 p95 fell by 53.2% on this paired saved-trace workload, but still misses the 40 ms budget. The 10-step and 30-step horizons changed choices on 43/480 contexts (8 MLP, 35 GRU), so the shorter horizon is a behavior ablation, not a parity-preserving optimization. Batched model inference p95 was 50.89 ms; scoring p95 was 30.74 ms and controller expansion p95 16.91 ms. These stage distributions are not additive. The historical Phase 09 `122.13 ms` p95 is a different workload; it is not substituted for the same-context reference above. Keep learned planning offline/non-default.

## Reproduction and artifacts

Run from the repository root in PowerShell with the locked Python 3.11 CPU environment. Use new output directories if repeating any command.

```powershell
$p = '.\artifacts\verification\clean-release-20261229-1800\.venv\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path 'src').Path
& $p -m rewind.study.model_replicates --dataset artifacts\datasets\phase04-pilot-final-20261226 --output artifacts\runs\finish06-model-replicates-reproduction-new
& $p -m rewind.study.planner_diagnosis --profile pilot --config configs\planner-diagnosis-finish06-v1.toml --output artifacts\runs\finish06-planner-diagnosis-reproduction-new
& $p -m rewind.study.planner_latency --profile pilot --input artifacts\runs\finish06-planner-diagnosis-reproduction-new --config configs\planner-latency-finish06-v1.toml --output artifacts\runs\finish06-planner-latency-reproduction-new
& $p -m pytest -q tests
Remove-Item Env:PYTHONPATH
& $p -m pip check
```

Executed artifacts: `artifacts/runs/finish06-model-replicates-executed-20261229/`, `artifacts/runs/finish06-planner-diagnosis-executed-20261229/`, and `artifacts/runs/finish06-planner-latency-executed-20261229/`. Model run manifest binds the config, assigned-collection manifest, split checksum, report checksum, and 12 checkpoints. This is **PARTIAL**: only three seeds and a small development planner pilot were used; no final evaluation, hardware, or generalization claim is made.