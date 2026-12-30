# Reproducing REWIND

## Clean Windows CPU checkout

From a fresh clone of the repository, install the locked Python 3.11 CPU dependencies, editable package, and viewer extra. No paid services or GPU are required.

```powershell
py -3.11 -m venv .venv
$p = '.\.venv\Scripts\python.exe'
& $p -m pip install --extra-index-url 'https://download.pytorch.org/whl/cpu' -r requirements-lock-win-py311-release.txt
& $p -m pip install --no-deps -e '.[viewer]'
& $p -m pip check
& $p -m rewind doctor
& $p -m rewind smoke --seed 42
& $p -m pytest -q tests
```

The quickstart does not require the ignored research dataset, checkpoints, or run outputs. `examples/replay-sample.zip` is a small, precomputed viewer bundle; it contains four paired development cases and no test traces:

```powershell
Expand-Archive -LiteralPath 'examples\replay-sample.zip' -DestinationPath 'artifacts\replay-sample'
& $p -m streamlit run src\rewind\viewer_app.py -- --bundle artifacts\replay-sample\replay-demo.json
```

## Development data and models

The Phase 04 store is a local research artifact and is not required in a clean clone. With the reviewed dataset available, run `& $p -m rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226`. A small, fresh software/data smoke can be generated with:

```powershell
& $p -m rewind collect --profile pilot --output artifacts\datasets\phase09-pilot
& $p -m rewind audit-data --dataset artifacts\datasets\phase09-pilot
& $p -m rewind train-dynamics --model mlp --profile smoke --dataset artifacts\datasets\phase09-pilot
& $p -m rewind train-risk --profile smoke --dataset artifacts\datasets\phase09-pilot
& $p -m rewind benchmark --profile smoke --dataset artifacts\datasets\phase09-pilot
```

This is a development smoke, not held-out evidence. Training sweeps are opt-in. The legacy `eval-dynamics --split validation` and `eval-risk --split validation` commands refer to internal training-root holdouts; they are not the Finish 06 assigned validation results. Finish 06's three-seed dynamics/risk validation report and relative-motion baseline are documented in [`MULTISEED_MODEL_STUDY.md`](MULTISEED_MODEL_STUDY.md). See [`STUDY_V2.md`](STUDY_V2.md) for the separate root-disjoint opt-in pipeline.

## Historical Phase 09 v1 and v2 boundaries

Do **not** run `python -m rewind benchmark --profile frozen-test --confirm-frozen`: the Phase 09 v1 pilot and its test cohort are consumed. Its historical one-time output is under `artifacts/runs/20261226T123607-be4d4f76253e480ab03e41dad42e715c/`; paired headline values are documented in [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md), and the failure gallery is regenerated only from those saved CSVs.

Phase 09 v2 is also consumed by an interrupted one-shot run at `artifacts/runs/phase09-v2-frozen-test-20261229/`. It screened 184 roots (79 eligible), assigned 1,580 policy episodes, and preserved 1,447 attempted rows; 133 assigned episodes are missing. No D−B contrast or interval is valid. Do not retry, resume, replace roots, or run another frozen test command. The only post-run operation is raw-artifact audit, not evaluation: `& $p -m rewind.study.benchmark_v2 audit-test --config configs\benchmark-v2.toml --freeze configs\benchmark-v2-freeze.json --run-dir artifacts\runs\phase09-v2-frozen-test-20261229`.

The separate v2 B-only force screen succeeded at `0.5, 2, 5, 10, 20 N` with 18/18 successes at every level. The deterministic selection therefore chose `0.5, 2, 5 N` by lower-force tie-break only; this is a ceiling, not a measured dose response. Details and checksums are in [`PHASE09_PROTOCOL_V2.md`](PHASE09_PROTOCOL_V2.md).

## Demo, gallery, and release review

The 30-second GIF uses only pinned development scenes; it is illustrative, not benchmark evidence. From a working checkout with the simulator available, regenerate it with `& $p -m rewind.study.release_prepare demo --seconds 30`. Regenerate the historical gallery from existing raw episode/trace CSVs with `& $p -m rewind.study.release_prepare failure-gallery`; neither command runs a benchmark. The local checkpoint/dataset asset packer is `& $p -m rewind.study.release_prepare review-assets`; it creates `artifacts/releases/rewind-phase09-v2-review/release-assets.json` and `SHA256SUMS.txt`, but never uploads. Review every listed asset before any GitHub Release upload.

The exact clean-install command, viewer sample, current phase status, third-party notices, data card, and measured limitations are also linked from [`README.md`](../README.md). Historical test roots must not be used for future confirmatory claims.