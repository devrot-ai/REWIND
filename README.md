# REWIND

REWIND is a simulation-only research project for Fetch pick-and-place under scripted and injected disturbances.
It studies public-observation dynamics, loss-of-grasp warnings, and recovery choices against fixed baselines.
It is not a real-robot controller; all reported results are from MuJoCo/Gymnasium simulation.

![30-second scripted development demo](docs/assets/rewind-development-demo.gif)

The GIF is an illustrative 30-second scripted-baseline demo from pinned development scenes, not benchmark evidence. See the [failure gallery](docs/FAILURE_GALLERY.md) for a recorded Phase 09 v1 baseline failure with paired B/D traces.

## Quickstart (Windows, Python 3.11, CPU)

From the repository root in PowerShell, install the locked dependencies and editable package:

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

The viewer works from the precomputed sample in a fresh source checkout; it does not start MuJoCo or load a model in UI callbacks:

```powershell
Expand-Archive -LiteralPath 'examples\replay-sample.zip' -DestinationPath 'artifacts\replay-sample'
& $p -m streamlit run src\rewind\viewer_app.py -- --bundle artifacts\replay-sample\replay-demo.json
```

The archive contains four genuine paired development examples and eight compressed trajectory arrays; SHA-256 is `4ad741684fc4ad2e562028aeeb966452e0fb9ba1aa8bb8c9f1af452fc3269394`. They are curated illustrations, not benchmark metrics. For live data collection, training, or full reproductions, see [`docs/REPRODUCING.md`](docs/REPRODUCING.md); ignored research datasets/checkpoints are not required for the quickstart.

## Measured results and limits

| Experiment | Measured result | Interpretation |
|---|---|---|
| Phase 01 scripted baseline | 20/20 curated development seeds succeeded | Development-only, filtered airborne-goal subset. |
| Phase 02 replay | 30/30 suffix checks within `1e-8` | Verified reset-plus-action-prefix replay; direct state injection diverged. |
| Phase 04 collected store | 30 train, 53 validation, 17 calibration roots; 1,100 trajectories and 500 pairs | No Phase 04 test trajectories; root groups are disjoint. |
| Phase 05 v1 20-step dynamics pilot | Persistence cube/gripper errors `7.46/5.03 cm`; GRU `5.91/5.48 cm` | 64 windows from a six-root internal training holdout also used for early stopping; exploratory, not official validation. |
| Phase 06 v1 warning pilot | 18/18 forecastable disturbances detected; median warning lead `0.04 s`; 0 false alarms across 6 clean episodes | Internal training-root holdout; threshold calibration hit a search boundary and was rejected. |
| Finish 06 dynamics, 5-step validation | Cube/gripper/relative-drift error (cm): MLP `1.04±0.34/0.59±0.09/1.14±0.27`; GRU `1.13±0.18/0.56±0.03/1.35±0.12`; persistence `0.019±0.002/4.273±0.774/4.291±0.774`; constant velocity `0.006±0.010/4.271±0.773/4.276±0.775` | Three training seeds, 53 root-disjoint validation roots; learned-model spreads are across seeds, baseline spreads across roots. |
| Finish 06 dynamics, 20-step validation | Cube/gripper/relative-drift error (cm): MLP `13.32±1.85/2.95±0.41/12.28±1.36`; GRU `4.26±0.40/1.59±0.14/4.07±0.69`; persistence `8.114±0.969/4.794±1.040/5.496±0.690`; constant velocity `8.061±0.974/4.789±1.044/5.452±0.701` | Same validation roots and three model seeds; GRU has lower 20-step relative drift than MLP. |
| Finish 06 risk validation | Logistic and GRU: PR-AUC `1.000±0.000`, event recall `1.000±0.000`, median lead `0.04±0.00 s`, 0 false alarms/100 clean episodes; Brier `0.00001431±0.00000060` and `0.000000044±0.000000016` | 159 events / 53 roots, mean±sample SD across three seeds. Relative-motion baseline: PR-AUC `0.995±0.023` across roots, `159/159` events, `0.04 s` root-mean lead, 0 clean false alarms; prevalence-only: `0/159`. Scripted disturbances only. |
| Phase 09 v1 familiar gripper opening | B fixed recovery `17/20`; D learned planner `11/20`; overall D−B `−15 pp` (root-bootstrap 95% CI `[−30, 0]`) | **The learned planner lost to B.** This historical one-shot pilot is exploratory; D remains offline. |
| Finish 06 fresh five-root validation pilot | B `5/5`; D `4/5`; optimized planner p95 `79.53 ms` vs `40 ms` period | Small pilot; learned ranking remains slower than the control period and non-default. |
| Phase 09 v2 B-only force screen | `18/18` successes at each of `0.5, 2, 5, 10, 20 N`; selected `0.5, 2, 5 N` by lower-force tie-break | Ceiling at every level; no observed dose-response range. |
| Phase 09 v2 one-shot test | 79/184 eligible roots; 1,580 episodes assigned, 1,447 attempted, 133 unattempted | **Incomplete. No D−B estimate or interval.** The cohort is consumed; do not rerun or treat attempted successes as a result. |
| Phase 10 vision sensor pilot | pooled sensor p95 `202.71 ms` vs `40 ms` control period | Development-only RGB-D baseline; keep vision offline. |

Every row above is simulated and must be read with its stated cohort and limitation. The v2 test run is incomplete, the old Phase 09 v1 pilot is consumed, the learned planner is not real-time, and no real-robot generalization is established. The airborne-goal filter narrows the task distribution.

## Documentation

- Protocols and invariants: [`docs/CONTRACT.md`](docs/CONTRACT.md), [`docs/PHASE09_PROTOCOL.md`](docs/PHASE09_PROTOCOL.md), and [`docs/PHASE09_PROTOCOL_V2.md`](docs/PHASE09_PROTOCOL_V2.md).
- Reproduction and data: [`docs/REPRODUCING.md`](docs/REPRODUCING.md), [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md), and [`docs/EXPERIENCE_DATASET.md`](docs/EXPERIENCE_DATASET.md).
- Results and failure cases: [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md), [`docs/MULTISEED_MODEL_STUDY.md`](docs/MULTISEED_MODEL_STUDY.md), [`docs/FAILURE_GALLERY.md`](docs/FAILURE_GALLERY.md), and [`docs/STATUS.md`](docs/STATUS.md).
- Components: [`docs/DYNAMICS_MODEL.md`](docs/DYNAMICS_MODEL.md), [`docs/RISK_MODEL.md`](docs/RISK_MODEL.md), [`docs/COUNTERFACTUAL_PLANNER.md`](docs/COUNTERFACTUAL_PLANNER.md), [`docs/INTERACTIVE_REPLAY.md`](docs/INTERACTIVE_REPLAY.md), and [`docs/VISION_V2.md`](docs/VISION_V2.md).
- Licensing and third parties: [`LICENSE`](LICENSE) and [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md). The root source/documentation license is MIT; first-party generated dataset/checkpoint artifacts are CC BY 4.0. `pyproject.toml` is intentionally unchanged because it is checksum-pinned by the historical Phase 09 freeze, so installed package metadata has no declared license field.

The 14 reviewed dataset/checkpoint assets are available in [GitHub Release `v0.1.0`](https://github.com/devrot-ai/REWIND/releases/tag/v0.1.0). The complete file/size/SHA-256 list and post-upload digest verification are in [`docs/RELEASE_ASSETS_REVIEW.md`](docs/RELEASE_ASSETS_REVIEW.md). The dataset archive exposes split identifiers for the already-consumed test cohort; the v2 benchmark remains incomplete.