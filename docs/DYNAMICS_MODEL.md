# Phase 05 dynamics model protocol

**Schema:** `rewind-dynamics-v1`

**Status:** The original Phase 05 v1 CPU baselines, MLP, GRU, and recorded-action rollout evaluation are implemented. That v1 evaluation used an internal training-root holdout, not the frozen validation/test cohorts. Finish 06 later trained three seeds per model family, selected using calibration roots, and reported root-disjoint validation results; see [`MULTISEED_MODEL_STUDY.md`](MULTISEED_MODEL_STUDY.md). These models remain analysis inputs, not evidence that the planner is useful or real-time.

## Observable state and targets

The model's observation input is exactly the ordered 31-feature positive allowlist in `rewind-episode-store-v1`. It contains named public Fetch observations only. The physical delta target is this 22-value order:

1. Gripper position `[x,y,z]`, metres.
2. Cube position `[x,y,z]`, metres.
3. Left/right finger positions, metres.
4. Cube orientation as the three `FetchState.object_rotation` Euler angles, radians. Angular deltas are wrapped to `[-pi, pi]` before normalization.
5. Cube linear velocity `[x,y,z]`, metres/second, reconstructed from observed object-relative velocity plus gripper velocity.
6. Cube angular velocity `[x,y,z]`, radians/second.
7. Gripper linear velocity `[x,y,z]`, metres/second.
8. Left/right finger velocity, metres/second.

The learned target is the normalized change in that named physical state from `s[t]` to `s[t+1]`. Feature means/scales and delta means/scales are fitted from model-training roots only and saved with the checkpoint. Predicted relative position is always recomputed as predicted cube position minus predicted gripper position; predicted `achieved_goal` is the predicted cube position, while `desired_goal` is carried forward unchanged. Simulator snapshots, simulator internals, future applied actions, event schedules, disturbance metadata, controller/outcome labels, and future observations never enter model inputs.

Training uses the recorded requested commands as specified, even when a branch intervention made the applied action differ. Because intervention metadata and applied actions are hidden from the predictor, those transitions include unobserved exogenous effects. The Phase 04 pilot has no collected action-delay trajectories, so the GRU's recent-command history is implemented but has not been empirically validated for delayed actuation.

At a prediction step the MLP sees the current public observation and proposed normalized command. The GRU sees a right-aligned sequence of the latest eight observations and their requested commands (including the proposed command); episode-start padding is zero-filled and masked so padded steps do not update hidden state. Default architecture is two 128-unit MLP ReLU layers and a 64-unit GRU; hidden widths and history length are configurable in `configs/dynamics.toml`. Both predict normalized physical-state deltas. Training uses CPU `AdamW`, learning rate `0.001`, batch size `64`, gradient norm clipping at `1.0`, and early stopping by five-step validation rollout position error. The `smoke` profile runs at most three epochs and samples at most 4,096 transitions per epoch; `research` is opt-in.

Persistence holds all modeled physical values fixed. Constant velocity integrates measured cube/gripper/finger linear velocity and Euler angular velocity using the store's control period, then derives relative position. Both are evaluated on exactly the same windows as the learned model.

## Legacy Phase 05 v1 split and evaluation protocol

The Phase 04 30-root pilot contains training episodes only; it has no recorded episodes from the frozen validation cohort. Therefore the initial training protocol creates a deterministic, root-level internal holdout **from assigned training roots**: rank root IDs by SHA-256 of `rewind-phase05-train-holdout-v1:<root_scene_id>`, reserve the first `ceil(20% * collected train roots)` for validation, and keep every trajectory/branch from one root in the same group. The remaining roots alone fit model weights and scalers. The partition and its checksum are saved in every checkpoint.

For the legacy Phase 05 v1 CLI, `eval-dynamics --split validation` means this internal training-root holdout. It does **not** load or score the Phase 04 validation roots, calibration subset, held-out disturbance roots, or reserved evaluation seeds. The separate Finish 06 runner evaluated checkpoints on the assigned validation roots; do not conflate its results with these legacy CLI metrics or call either result final-test evidence.

For training early stopping, use the same deterministic, root-balanced windows and minimize the mean five-step rollout error in metres, averaging cube and gripper Euclidean position error. For reporting, use identical windows for persistence, constant velocity, and the learned model at horizons 1, 5, 10, and 20. These windows are also reused for model selection, so the reported pilot scores are model-selected exploratory estimates, not an independent holdout estimate. The rollout API receives only up to eight real observations, their preceding requested commands, and the proposed command sequence; every later model input is its own prior prediction. The scoring code separately retains future recorded observations as targets. This is **recorded-action prediction**: the complete future requested command sequence is supplied to each rollout, so results do not demonstrate action selection or closed-loop planner quality.

Report cube and gripper position errors in centimetres, cube-to-gripper relative-position error (labelled relative drift) in centimetres, and mean runtime per 20-step rollout. Split motion summaries by the initial public cube/gripper distance, with `<= 0.06 m` reported as a near-contact **proximity proxy**, not simulator contact truth; the other bucket is free motion. Produce a cube-height plot from a held-out failed study episode when one exists. No test split is accepted by the evaluation CLI.

The checkpoint contains weights, input and target feature order, the training-only scaler, frozen split checksum, internal root partition and checksum, seed, best epoch, model settings, action bounds, control period, and PyTorch version. Load checkpoints with `weights_only=True`. The model remains an analysis artifact and must not become the default planner until recovery decision quality is separately evaluated.

## Reproduction

Install the optional CPU training dependency from the PyTorch CPU wheel index, then run from the repository root in PowerShell:

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple "torch>=2.2,<3"
python -m rewind train-dynamics --model mlp --profile smoke
python -m rewind train-dynamics --model gru --profile smoke
python -m rewind eval-dynamics --split validation
```

Pass `--dataset`, `--dynamics-config`, `--seed`, or `--checkpoint` to select explicit inputs. Each invocation writes immutable outputs under a unique `artifacts/runs/<run-id>` directory.