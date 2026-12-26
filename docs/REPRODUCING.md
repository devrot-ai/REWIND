# Reproducing REWIND

## Clean Windows CPU environment

Use the checked Python 3.11 CPU/viewer dependency lock; it installs MuJoCo/Gymnasium, PyTorch CPU, Streamlit, Plotly, and the development test runner. The local REWIND package is installed separately so the project source stays visible and editable.

```powershell
py -3.11 -m venv .venv-phase09
$p = '.\.venv-phase09\Scripts\python.exe'
& $p -m pip install --extra-index-url 'https://download.pytorch.org/whl/cpu' -r requirements-lock-win-py311-release.txt
& $p -m pip install --no-deps -e .
& $p -m pip check
& $p -m rewind doctor
& $p -m rewind smoke --seed 42
& $p -m pytest -q tests
```

The original core gate also includes `rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226`; the collected research store is local/ignored and not included in a clean clone. To reproduce a software smoke from fresh collection/training, run the following; this is a development check, not a held-out result.

```powershell
& $p -m rewind collect --profile pilot --output artifacts\datasets\phase09-pilot
& $p -m rewind audit-data --dataset artifacts\datasets\phase09-pilot
& $p -m rewind train-dynamics --model mlp --profile smoke --dataset artifacts\datasets\phase09-pilot
& $p -m rewind train-risk --profile smoke --dataset artifacts\datasets\phase09-pilot
& $p -m rewind benchmark --profile smoke --dataset artifacts\datasets\phase09-pilot
```

`benchmark --profile smoke` uses development seed `102`, creates three condition checks (clean, familiar gripper opening, and a development-only lateral-force smoke), and runs five policies. The command automatically selects the latest compatible local MLP and risk checkpoints; override them explicitly with `--checkpoint` and `--risk-checkpoint` only for smoke. The pilot collector is approximately 169 CPU seconds from the Phase 04 measured run; no research training sweep runs by default. Output reports, raw CSVs, plots, and matched episode traces go under the newly created `artifacts\runs\<run-id>`.

## Frozen Phase 09 run

The run uses the reserved evaluation seeds and the frozen test-split held-out-disturbance roots. It is intentionally an explicit command, requires acknowledgment, rejects model/data overrides, and verifies the checksum manifest before opening any test episode.

```powershell
& $p -m rewind benchmark --profile frozen-test --confirm-frozen
```

Do not run it for tuning. Before execution, confirm the protocol is frozen and all locked inputs exist: `configs/phase09-freeze.json`, the Phase 04 `splits.json`, the exact MLP and logistic checkpoint files in `configs/benchmark.toml`, and the locked simulator dependencies. Those research artifacts are not tracked in the repository; without exact matching files the locked command stops before resetting the test environment. This checkout already ran the one-time pilot (`artifacts/runs/20261226T123607-be4d4f76253e480ab03e41dad42e715c/`) and contains `artifacts/phase09-frozen-test-consumed.json`; a second invocation correctly refuses before opening any scene. Any behavior/model/threshold/cost change after a frozen run retires that test set for confirmatory claims.

The benchmark outputs include `benchmark-report.json`, `benchmark-episodes.csv` (one raw row per assigned policy episode), `benchmark-traces.csv` (state-aligned observations/actions/rewards/events), `benchmark-success.svg`, `failure-gallery.svg`, `example-replay.json`, and the CLI's `run.json`. The report records hashes and run IDs; recompute headline success rates from the CSV and confirm paired outcomes by `root_scene_id`, `scenario_id`, and `policy`. The root-clustered interval resamples all paired differences for a root together.

Recompute headline values from a saved raw episode CSV in a separate immutable run directory:

```powershell
& $p -m rewind report-benchmark --episodes artifacts\runs\<source-run-id>\benchmark-episodes.csv
```

## Demonstration and local replay

RGB rendering was verified for the installed MuJoCo build. The optional 30-second demonstration is generated only from development seeds and the scripted baseline; it is not an evaluation result. Run `python -m rewind export-demo-video --seconds 30` after installing the render extra. Its GIF is an ignored run artifact. The plot-only interactive replay viewer is separate; see [interactive replay](INTERACTIVE_REPLAY.md).

## Exact gate commands

```powershell
$p = '.\.venv\Scripts\python.exe'
& $p -m rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226
& $p -m pytest -q tests
& $p -m pip check
git diff --check
```