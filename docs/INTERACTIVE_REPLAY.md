# Phase 08 — Interactive counterfactual replay

**Export schema:** `rewind-interactive-replay-v1`

**Status:** PARTIAL — a small precomputed sample bundle is available from the source checkout; arbitrary checkpoint recomputation and matching RGB video are not available.

## Run it locally

From a fresh source checkout in PowerShell, install the viewer extra and unpack the checked-in sample bundle:

```powershell
py -3.11 -m venv .venv
$p = '.\.venv\Scripts\python.exe'
& $p -m pip install --extra-index-url 'https://download.pytorch.org/whl/cpu' -r requirements-lock-win-py311-release.txt
& $p -m pip install --no-deps -e '.[viewer]'
Expand-Archive -LiteralPath 'examples\replay-sample.zip' -DestinationPath 'artifacts\replay-sample'
& $p -m streamlit run src\rewind\viewer_app.py -- --bundle artifacts\replay-sample\replay-demo.json
```

The checked-in archive is **97,759 bytes**, contains four cases and eight checksummed array files, and has SHA-256 `4ad741684fc4ad2e562028aeeb966452e0fb9ba1aa8bb8c9f1af452fc3269394`. For a new local export from available research artifacts, `python -m rewind export-demo --split validation` writes an immutable run under `artifacts/runs/<run-id>/` and prints its exact launch command; it uses only collected training-root examples where official validation trajectories are unavailable.

If the optional PyTorch training dependency is absent, Phase 07 planner metrics will not be available in the bundle; the actual Phase 04 episode-pair viewer remains usable. No cloud account, service, or paid API is used.

## Saved data and indexing

The export uses the frozen `rewind-episode-store-v1` dataset. It stores a JSON `replay-demo.json` manifest plus compressed, checksummed NumPy arrays for each selected branch. Arrays are copied from source trajectories; export never asks MuJoCo to re-run an episode. Only the public 31-value Fetch observation, requested/applied 4-value actions, rewards, native flags, controller/recovery labels, and event/lift flags are copied; simulator snapshots are not included.

For `T` applied actions, each branch contains `observations[T+1,31]` and requested/applied actions, rewards, native flags, controller/recovery annotations, and event flags aligned at `[T]`; `verified_lift` remains `[T+1]`. Positions and velocities retain the public feature schema units documented in `docs/EXPERIENCE_DATASET.md`. At a state slider index `t`, the viewer reads `observations[t]` and labels elapsed time as `t * control_period_s`; the current measured period is `0.040 s`. The same state index drives both panes. If one branch ends first, its pane says so and shows no current-state marker beyond its last state.

Each pair is checked for an identical root scene, disturbance schedule, saved branch step, and bit-identical public observation prefix through the branch state. The exporter checks the Phase 04 frozen split checksum and source-array SHA-256 values, rejects stores reporting reserved-evaluation access, and selects no root outside the collected train cohort. It prefers the deterministic Phase 06 internal-validation roots and labels any training-pilot fallback. In this dataset, the official validation cohort contains no episodes, so `--split validation` is a requested viewer cohort name, not official validation evidence.

## Viewer layout and evidence labels

- Top metadata shows root scene, seed, disturbance, controller version, available model versions, and whether a trace is actual simulated physics under a scripted policy.
- The left pane is continued baseline; the right pane is the saved reactive-recovery alternative from the **same root and branch point**. The case picker switches among precomputed rescue, unnecessary/harmful-intervention, and missed-recovery examples where available.
- Both panels show real gripper and object X–Z paths in world coordinates and metres. Solid paths mean recorded simulated motion. Dashed styling is reserved for an exported predicted trajectory; no predicted path is presently saved in the Phase 04 episode store. No RGB frame or video is overlaid because camera geometry is not present.
- Markers identify scheduled disturbance action, first recorded reactive trigger, branch state, verified loss onset when available, and the final successful-hold region. A reactive trigger is not a learned risk warning. Marker absence remains blank.
- The checkpoint section reports actual paired outcomes and the reactive skill/trigger reason. Phase 04 did not persist model-ranked candidate eligibility or costs for these recovery pairs, so those fields are intentionally not invented.
- A separate Phase 07 planner panel may show the saved checkpoint's candidate costs, cost terms, warning score, selected skill, and measured privileged branch outcomes. It is not aligned to the paired-episode animation; no branch state arrays were saved for that single planner decision. Costs are dimensionless model scores, not probabilities; privileged outcomes are a one-decision reference, not policy performance.
- Pilot aggregate outcomes are shown in a separate table from curated clips. The Phase 09 v1 pilot is consumed; the separate Phase 09 v2 run is incomplete, and the viewer sample contains no v2 test traces or results.

The gallery picks one root per outcome class where possible, prefers the internal risk-validation roots, then falls back to training roots and labels that source. This is a curated walkthrough, not a random sample. Its source examples were exported before the v2 one-shot run and it includes no v2 test traces. Clip outcomes must not be reported as aggregate benchmark performance.

## Current limitations

- Plot-only mode is the supported fallback. The pilot has no camera frames, so there is no video renderer to fail over from and no clip/frame export. RGB remains an optional separate diagnostic.
- The bundle exposes a deterministic cache-key helper over snapshot SHA-256, requested action, horizon steps, and model SHA-256. It does **not** yet queue or execute an arbitrary new checkpoint recomputation; the UI marks this functionality unavailable. A Phase 02 replay worker must create and validate that artifact outside the UI before it can be added to this viewer.
- The UI callback path loads and plots precomputed arrays only. It imports no simulator or learned-model code and never evaluates a new planner decision.
