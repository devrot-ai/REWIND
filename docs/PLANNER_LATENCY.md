# Finish 03 — Planner latency and missed-deadline handling

**Status: PARTIAL / offline.** The opt-in v2 ranker matches the reference ranker's same-horizon candidate costs and choices, but most model/horizon combinations exceed the 40 ms control period. MLP with a 10-step selection horizon is the only setting with p95 below 40 ms in this finite profile (0/120 observed misses); using a shorter horizon changes decisions, so this is not a hard-real-time or policy-quality claim.

## Reproduction

Run from the REWIND checkout in Windows PowerShell with the local Python 3.11 CPU environment and the referenced historical development artifacts present. The pilot reads only the saved Finish 02 diagnosis/validation baseline traces, uses the frozen MLP and warning checkpoints plus the explicitly pinned GRU checkpoint in `configs/planner-latency-v1.toml`, and creates no MuJoCo environment. It writes to a new directory; choose another unused path for each rerun.

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path 'src').Path
& $p -m rewind.study.planner_latency --profile pilot --output artifacts\runs\finish03-planner-latency-reproduction-20261227
& $p -m pytest -q tests\test_planner_latency.py
& $p -m pytest -q tests
Remove-Item Env:PYTHONPATH
& $p -m pip check
git diff --check
```

`--profile smoke` limits the report to 12 saved decisions and is not the 100-context pilot gate. The source manifest, root-split checksum, candidate assignments, trace dimensions, finiteness, and controller replay are checked before profiling. Pilot roots are the previously assigned five diagnosis and five validation scenes; the 241 `sealed_unopened` roots in the input split were not opened, simulated, or added to planner inputs.

## Implementation and information boundaries

- `BatchedCounterfactualRanker` is additive in `rewind.study.planner_latency`; `rewind.planner.rank_counterfactual_actions` remains the unchanged parity reference and is still used by legacy commands. The v2 path caches read-only scalers, preallocates candidate/input arrays, clones each controller and recovery-skill state, batches candidates at each dependent rollout step, and uses `torch.inference_mode()` with one CPU intra-op and inter-op thread. It does not parallelize dependent rollout timesteps.
- GRU histories are separate per candidate and contain only public observations through the current decision plus previous requested commands. Candidate commands are recomputed from predicted observations; no recorded future command, future observation, disturbance schedule, applied action, root outcome, or privileged branch result enters ranking. The model's named physical features, normalized deltas, support checks, cost components, and lexical `(cost, skill_name)` tie rule are shared with the reference implementation.
- The saved-context loader replays the scripted controller from the start using only the preceding requested actions and verifies the replay boundary. It uses saved state prefixes at indices `24, 26, 28, 29, 32, 36`; the learned path receives no later states/actions. Privileged evaluator branches are not opened until all reference/v2 decisions are written to `decision-pairs.jsonl`; they are joined afterward only for a validation-only horizon comparison.
- `DeadlineAwareActionDispatch` is a separate opt-in helper. A caller supplies an already-computed bounded reactive command and an inference callback that captures immutable request inputs; each request tag includes episode, step, observation version, skill version, and reset generation. The queue is capped at one, the wait is bounded below 40 ms, busy requests are dropped, and stale/expired/error results return the precomputed fallback. Call `invalidate()` on reset or state/skill-version changes; only poll/apply a result while its complete tag is still current. This helper is not wired into `plan-demo` or a live controller, and its regression test is not evidence that an integrated controller meets a deadline.

## Measured CPU results

Environment: CPython 3.11.9, Windows 10.0.26300, Intel Core i3-1215U (6 cores / 8 logical processors), NumPy 2.4.6, PyTorch 2.16.0+cpu, one worker and one PyTorch intra/inter-op thread; `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` were forced to `1`. The pilot used 120 saved decision contexts for each model/horizon pair (10 distinct roots, six checkpoints per saved trace), with eight warm-up calls per pair. Timings exclude rendering, video, simulator stepping, and artifact recording. Complete decision latency includes one warning inference, ranker call, and selected-skill first command; the asynchronous helper is not included.

| Model / selection horizon | Reference p50 / p95 / p99 ms | v2 p50 / p95 / p99 ms | Reference / v2 misses over 120 |
|---|---:|---:|---:|
| MLP / 10 | 29.89 / 36.80 / 40.61 | 20.62 / 25.41 / 27.79 | 2 / 0 |
| MLP / 30 | 84.51 / 96.69 / 101.05 | 58.27 / 64.83 / 66.85 | 119 / 117 |
| GRU / 10 | 79.59 / 89.33 / 93.00 | 37.04 / 44.10 / 46.08 | 119 / 34 |
| GRU / 30 | 236.14 / 253.79 / 287.10 | 110.08 / 120.99 / 131.21 | 119 / 119 |

Across all 480 paired calls, reference complete latency was **82.08 / 244.21 / 254.11 ms** p50/p95/p99 with **359/480** misses; v2 was **43.76 / 114.51 / 121.45 ms** with **270/480** misses. The warning model alone measured **0.22 / 0.29 / 0.35 ms** p50/p95/p99 (120 contexts); selected command dispatch measured **0.22 / 0.44 / 0.57 ms** (480 calls). For the dependent rollout steps, the v2 batch step measured **2.62 / 4.88 / 6.12 ms** p50/p95/p99 over **9,510** samples; its network-forward batches measured **0.68 / 2.55 / 3.33 ms** over **9,514** samples. These are rollout-step diagnostics, not control-cycle guarantees.

The report also breaks decision and stage percentiles out by model, horizon, and eligible-skill count. Stage attribution for the immutable reference is a separately instrumented source-line profile; it is not used for end-to-end percentile claims. The historical Phase 09 D timing of 79.17 ms median / 122.13 ms p95 was a different workload and must not be conflated with this paired saved-trace profile.

## Parity and horizon quality

- Across **480** same-horizon reference/v2 comparisons, candidate eligibility matched, there were **0 changed choices**, and the largest short- or selection-cost component difference was `1.2279e-5` (the acceptance tolerance is `1e-4`). The existing 30-step D checkpoints matched the archived decision ledger for **9/9 available** state-26 records; all matched candidate sets, selected skills, and scores within `1e-4`. Four cases used the same explicit safe fallback in both implementations.
- Shortening selection from 30 to 10 steps changed **9/120 MLP** and **38/120 GRU** decisions. This is a behavioral change, not a pure speed optimization. On 40 repeated validation checkpoint pairs from five roots, the MLP-selected skill's saved evaluator-only fork succeeded in **29/40** H=10 selections versus **26/40** H=30 selections; the selected skill changed at five checkpoints. Repeated checkpoints/branches are correlated, and this is neither a closed-loop result nor independent episode-level evidence.
- The original candidate cost is a ranking score, not a probability. The warning output is a separately trained forecast and is not a recovery-success probability. No horizon or model was promoted based on these limited evaluator forks.

## Artifacts, tests, and limits

Pilot output: `artifacts/runs/finish03-planner-latency-singlethread-20261227/`. It contains `planner-latency-report.json`, `decision-pairs.jsonl`, `source-provenance.json`, `archived-decision-parity.json`, `horizon-branch-comparison.json`, `stage-profiles.json`, and `run-manifest.json`; raw paired rows include every candidate's cost terms, fallback, chosen skill, and timing samples. Manifest records zero simulator environments, sealed roots unopened, checkpoint hashes, root-split checksum, and Python/platform/thread settings.

The focused latency suite covers MLP/GRU parity at multiple horizons, candidate-order/history isolation, stable inference fallback, deadline clipping, an intentionally delayed worker, busy/stale observation versions, reset invalidation, expired results, failed inference, and split checksum/overlap rejection. Focused suite: **12 passed, 0 failed, 0 skipped**; full suite: **131 passed, 0 failed, 0 skipped** in **22.03 s**. `pip check` passed and `git diff --check` exited 0 with only LF/CRLF notices.

This remains a finite CPU profile on one laptop and saved development traces, not a hard-real-time guarantee. The MLP/H=10 percentile result is not sufficient to promote it: H=10 changed choices on 47/240 MLP/GRU contexts compared with H=30, and policy quality was not established. The learned planner remains offline/non-default; use the reactive baseline when timing is uncertain. Phase 09's frozen experiment and consumed test cohort were not rerun or changed, and no new/final roots were opened. Finish 03 does not block unrelated replay or vision development.