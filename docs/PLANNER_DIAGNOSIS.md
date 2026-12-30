# Finish 02 — Why the learned planner loses

**Status: PARTIAL development diagnosis.** The new pilot identifies concrete timing, ranking, model-drift, and retry-sequence evidence, but five roots per cohort are not confirmatory evidence. The Phase 09 study, its consumed roots, checksums, and reported results remain untouched.

## Reproduce

Run from the REWIND checkout in Windows PowerShell with the locked Python 3.11 CPU environment. The checkout must contain the local checkpoints/data pinned by `configs/benchmark.toml`; the frozen-input check intentionally fails if they are missing or changed.

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path 'src').Path
& $p -m rewind.study.planner_diagnosis --profile smoke --output artifacts\runs\finish02-diagnosis-smoke-reproduction
& $p -m rewind.study.planner_diagnosis --profile pilot --output artifacts\runs\finish02-diagnosis-pilot-reproduction
Remove-Item Env:PYTHONPATH
```

The recorded pilot is under `artifacts/runs/finish02-planner-diagnosis-final-v2-20261227/`. It used Python 3.11.9, Gymnasium 1.4.0, Gymnasium Robotics 1.4.3, MuJoCo 4.2.0, NumPy 2.4.6, and CPU PyTorch 2.16.0+cpu, one worker. Run manifest status is `PASS_DIAGNOSIS_PILOT`; the report remains explicitly development-only.

## Isolation and method

- The run verifies the original frozen Phase 09 inputs/checkpoint hashes before simulator resets. It uses the original MLP/risk checkpoints without training or retuning them.
- `seed-ledger.json` copies and checksums the Phase 01 development/evaluation recipes and the Study-v2 historical ledger, including the exposed Phase 09 root rule and Phase 11 roots. Finish 02 assigns seeds `9,900,000..9,901,199` by a stable hash into disjoint diagnosis, validation, and sealed-unopened groups **before** root screening. Ten eligible roots were selected (five per active group); all sealed roots stayed unopened. Only the reset observation is used for the common `0.10 m` airborne-goal eligibility filter.
- Every selected root receives clean and familiar gripper-opening conditions (`start_step=25`, 3 steps, positive gripper-open command), identical across A–E and D2. Episodes retain the 100-action deadline and final-five-step hold requirement. Metrics and paired comparisons use root as the unit; there are no confidence intervals from this 5-root-per-group pilot.
- A is scripted baseline; B is reactive trigger plus fixed `RETRY_FROM_ABOVE`; C is learned warning plus that same fixed skill; D is learned warning plus learned ranking; E is reactive trigger plus learned ranking. D2 is a validation-only D ablation changing **only** `switching_weight` from `0.25` to `0.75`. A fallback stays recorded as a fallback; it is never relabeled B.
- A-only traces determine verified-lift and sustained physical loss onset. Here the loss label requires a prior `0.05 m` lift, then at least `0.05 m` relative drop and `0.04 m` physical separation for three states; onset is the first state of the run, confirmation the third. Warning lead is measured against that onset, not confirmation.
- At states 24, 26, 28, and 29, all currently eligible skills are ranked from the public observation history, then forked independently in MuJoCo for offline evaluation. Each branch starts from reset-plus-action-prefix replay with the saved controller and pending-delay state, runs its skill until completion/its configured timeout, then hands off to the same scripted baseline through the shared deadline. No fixed 10-step forced handoff is applied. The branch outcomes never feed the online ranker.
- The 10 matched B-skill replay checks passed: the one-skill fork reproduced B's requested actions and observations exactly up to the next B intervention, and reproduced the full episode outcome when there was no repeat. This caught and corrected an earlier evaluator-only forced handoff that would have biased ranking results.
- Multi-step MLP errors use actual public initial histories and supply future **requested** commands only for offline recorded-action scoring; future applied actions and disturbance metadata are not model inputs. Contact phase comes from evaluator-only MuJoCo finger-contact labels.

## Results

The table gives study successes per five assigned roots, familiar disturbance unless the condition says clean.

| Cohort / condition | A | B | C | D | E | D2 |
|---|---:|---:|---:|---:|---:|---:|
| Diagnosis / clean | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | not run |
| Diagnosis / gripper opening | 0/5 | 4/5 | 2/5 | 1/5 | 4/5 | not run |
| Validation / clean | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Validation / gripper opening | 0/5 | 5/5 | 4/5 | 3/5 | 4/5 | 2/5 |

Paired disturbed-root differences (percentage points, first policy minus second):

| Cohort | C−B warning effect (fixed skill) | D−E warning effect (learned selection) | D−C selection effect (learned warning) | E−B selection effect (reactive trigger) | D2−D |
|---|---:|---:|---:|---:|---:|
| Diagnosis, 5 roots | −40 | −60 | −20 | 0 | not run |
| Validation, 5 roots | −20 | −20 | −20 | −20 | −20 |

These are raw, tiny-sample paired differences—not estimates with useful precision. There were **110 policy episodes**, **238 privileged branch outcomes**, **80/80 snapshot replay checks**, zero technical failures, zero censored episodes, and **10/10 matched B fixed-skill replay checks**. All 5 validation clean A episodes succeeded; no clean harm was observed in this cohort. The paired failure table contains five fresh disturbed roots where B succeeded and D failed; in all five, A failed.

### Where traces first diverge

In representative diagnosis root `finish02-root-9900010` (seed `9900010`), the observed loss onset is state 27, first confirmed at state 29. D's learned warning is active at state 26 and it chooses `RETRY_FROM_ABOVE`; B's reactive skill starts at state 28, one state after onset. At the matched D checkpoint (state 26), the chosen retry fork fails; B's fixed-skill fork at state 28 also fails once, but the B episode records a second retry. B and the single-skill fork first issue different requested actions at action state 59 (next observation state 60); B's second retry is followed by study success. The first B skill fork matches B bit-for-bit through that divergence. This is direct evidence of a timing/skill-feasibility window and repeated-retry dependence, not proof either is the sole cause.

Across the five B-win/D-loss cases, the matched fork classifications were: one same-checkpoint ranking-regret case where D chose `CONTINUE` while a retry fork succeeded; two state-26 checkpoints with no successful eligible single-skill fork even though B's fixed skill succeeded when started at state 28; and two cases where B needed a second retry after its first one-skill fork failed. No execution mismatch or snapshot restore mismatch was detected. Exact per-root classifications and decision/cost ledgers are in `paired-failure-table.json`, `decision-ledger.jsonl`, and `episode-diagnostics.jsonl`.

### Model drift, ranking and D2

- Validation fork ranking had 40 matched root/condition/checkpoint groups, tie-aware pairwise ranking accuracy **0.586**, top-choice accuracy **0.825**, mean binary study-success regret **0.175**, and 7/40 checkpoints with no successful eligible skill. This is a one-decision upper-reference comparison, not policy success probability.
- Contact-phase 20-step MLP error averaged **6.53 cm cube / 5.91 cm gripper** on clean windows, versus **21.37 / 9.98 cm** on familiar disturbed windows. At 10 steps the disturbed-contact means were **14.12 / 7.05 cm**. The fault is intentionally not an input, so this measures drift after an unobserved action perturbation, not an online model forecast of the schedule.
- D initiated 10 skills over five familiar-disturbance roots in each cohort versus B's 6; D logged 11/12 replans in diagnosis/validation and no fallback decisions. Two B episodes needed a second reactive retry after the first fixed-skill branch failed.
- D2 changed only the switching penalty. On validation familiar disturbances D2 was **2/5** versus D **3/5** (paired `−20 pp`); fallback share was `0/14` decisions, and all five disturbed validation episodes contained at least one learned decision. The single change did not improve outcomes and is not promoted.
- D's planner p95 latency was **121.9 ms** in diagnosis and **141.5 ms** in validation, versus the 40 ms control period. D/E remain offline; no real-time claim is made.

## Interpretation and recommendation

The fresh pilot reproduces the direction of the historical Phase 09 result (B exceeds D), but not its sample or evaluation claim. The strongest observed explanations are that D can act before a useful skill is viable, once ranked `CONTINUE` above a successful fork, and did not reproduce B's second retry in two cases where the first one-shot recovery failed. The sizeable disturbed-contact rollout error is a plausible contributor to ranking instability. These are candidate mechanisms; the 5-root validation group is too small to rank causes or tune a confirmatory policy.

**Versioned recommendation `rewind-policy-recommendation-v1`:** retain B as the reactive safety/reference option; keep D selectable for research but do not make it the default; retain D2 only as a documented negative/neutral exploratory ablation. Freeze changes and evaluate on a newly authorized, untouched cohort before any confirmatory claim. Phase 09's consumed roots remain unavailable for retuning or rerun.

## Artifacts

- Full report: `artifacts/runs/finish02-planner-diagnosis-final-v2-20261227/planner-diagnosis-report.json`.
- Run/seed provenance: `run-manifest.json`, `seed-ledger.json`, `root-split-manifest.json`, `seed-screening.json`.
- Paired results and replay: `policy-episodes.csv`, `policy-step-traces.csv`, `paired-failure-table.json`, `representative-divergence.json`, `privileged-branch-outcomes.jsonl`, `privileged-branch-traces.csv`.
- Diagnostics: `decision-ledger.jsonl`, `episode-diagnostics.jsonl`, `snapshot-index.jsonl`, `snapshots/`, `multistep-model-errors.csv`, and `validation-ablation-table.json`.