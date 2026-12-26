# Phase 08 — Interactive counterfactual replay

**Export schema:** `rewind-interactive-replay-v1`

**Status:** PARTIAL — precomputed paired episodes are browsable; arbitrary checkpoint recomputation and matching RGB video are not available.

## Run it locally

From the repository root in PowerShell, with the project virtual environment active:

```powershell
python -m pip install -e ".[viewer]"
python -m rewind export-demo --split validation
```

The exporter writes an immutable run under `artifacts/runs/<run-id>/` and prints the precise local launch command. It has this form:

```powershell
python -m streamlit run src/rewind/viewer_app.py -- --bundle artifacts/runs/<run-id>/replay-demo.json
```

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
- Pilot aggregate outcomes are shown in a separate table from curated clips. No final held-out benchmark has run; the viewer states that explicitly.

The gallery picks one root per outcome class where possible, prefers the internal risk-validation roots, then falls back to training roots and labels that source. This is a curated walkthrough, not a random sample. It uses no test, held-out disturbance, official validation, or reserved evaluation roots, and its clip outcomes must not be reported as aggregate benchmark performance.

## Current limitations

- Plot-only mode is the supported fallback. The pilot has no camera frames, so there is no video renderer to fail over from and no clip/frame export. RGB remains an optional separate diagnostic.
- The bundle exposes a deterministic cache-key helper over snapshot SHA-256, requested action, horizon steps, and model SHA-256. It does **not** yet queue or execute an arbitrary new checkpoint recomputation; the UI marks this functionality unavailable. A Phase 02 replay worker must create and validate that artifact outside the UI before it can be added to this viewer.
- The UI callback path loads and plots precomputed arrays only. It imports no simulator or learned-model code and never evaluates a new planner decision.
