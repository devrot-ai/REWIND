# Phase 10 — Vision-v2 RGB-D pilot

## Scope and status

The legacy Phase 10 RGB diagnostic and the frozen Phase 09 study remain unchanged. This is a separate, opt-in vision-v2 development experiment, invoked with `python -m rewind.study.vision --profile smoke`. Its status is **PARTIAL**: it has a real two-view RGB-D closed-loop baseline, calibration checks, a privileged segmentation/depth evaluator, occlusion/camera-shift/delay cases, and exported estimated-versus-truth traces. The smoke uses one training root and one development-validation root; it is not official validation or a final test. TAPNext++ was not run and no adapter is claimed complete.

No output is overwritten. Give each run a new `--output` path, or omit it to create a timestamped unique run directory. The run writes a split manifest before simulator root screening. Candidate roots are assigned by a stable salted SHA-256 mapping to train/validation/sealed-test groups; all variants retain the same root. Seed `98,000,000` begins this distinct pool. The common pre-action filter is `desired_goal.z - achieved_goal.z >= 0.10 m`; rejected resets and reasons are recorded. Sealed-test roots are assigned in the manifest but never reset. The historical Phase 09 cohort remains consumed and is not used by this experiment.

## Causal policy observation and truth boundary

The controller and reactive trigger receive a `FetchState` constructed only from:

- gripper position/velocity at the public Fetch flat-vector indices `0:3` and `20:23`;
- finger positions/velocities at indices `9:11` and `23:25`;
- the public `desired_goal`; and
- the current causal camera estimate of cube position, finite-difference velocity, confidence, uncertainty, missingness, and timestamp.

The adapter deliberately ignores flat-vector cube fields `3:9` and `11:20`, `achieved_goal`, and all evaluator values when constructing the state. It recomputes relative position and achieved goal from the estimate. Unobserved cube rotation/angular velocity are zero-filled, not copied from the simulator. The same estimated `FetchState` feeds the scripted controller, recovery trigger/skill, and the 31-feature public model-input adapter. Existing dynamics/risk checkpoints were trained with simulator-state observations; they are **not used online** with camera data. Perception-noisy model retraining remains future work.

Privileged cube pose, contact, object-geometry segmentation, disturbance schedule, root IDs, future observations, and terminal outcomes are evaluator/provenance only. The terminal success evaluator independently checks verified lift and a final five-step goal hold. `mujoco_object_geom_segmentation_plus_depth` is explicitly an evaluator-only upper reference and is called after the policy action is selected; its mask never reaches the tracker/controller. No hidden cube-center substitution is performed.

## Cameras, calibration, and RGB-D estimator

Two fixed views are rendered at the same simulator state index: named camera `external_camera_0` and a fixed oblique free camera. The profile is 320×320 pixels at the measured 25 Hz / 0.040 s control period. Each camera profile stores resolution, vertical field of view, `fx/fy/cx/cy`, world position, rotation, frame index, and source. Intrinsics use square pixels with `fx = fy = H / (2 tan(fovy/2))`, and `cx/cy = ((W-1)/2, (H-1)/2)`. Pixel coordinates originate at the upper-left and identify pixel centers. Depth is positive metric camera-axis distance in metres; the camera looks along local `-Z`, local `+X` projects right, and local `+Y` projects up.

The lightweight tracker thresholds a dark connected contour, backprojects finite depth pixels to world coordinates, applies the workspace and causal position gates, and uses the visible top surface with a documented upright-cube size prior: side `0.050 m`, estimated center `0.025 m` below the top surface. The initial reset additionally uses the static table plane (measured from the named table geometry and checked against configured `z=0.40 m`) to reject elevated robot/gripper contours. Subsequent detections are constrained by the last camera estimate. When views disagree, a single-view observation can be accepted only if it is uniquely closer than the configured causal prior and its uncertainty remains below the policy bound; otherwise the tracker abstains. This is an inexpensive RGB-D color/contour baseline, not a pixel-displacement-as-metres method or a learned tracker.

Calibration checks include known camera-local points, project/backproject round trips, pixel-origin and axis-sign assertions, then a rendered-scene projection check comparing the projected evaluator object center to the actual rendered object-geometry segmentation bounds. All 16 round trips and all 16 rendered-scene checks passed in the recorded smoke. Round-trip numerical error was at floating-point precision; both views projected inside the evaluator bounding boxes.

The privileged evaluator also runs simulator segmentation plus the same metric depth and cube-size center prior, visibly separated from the RGB-only policy tracker in the method table. The output includes `camera-profile-and-calibration.json`, two synchronized initial RGB PNG frames written with the Python standard library, state/action-aligned JSONL traces, and `vision-viewer-case.json` plus `estimated-vs-truth.svg`. The SVG labels the estimated path as dashed and post-hoc evaluator truth as solid. These are simulation coordinates, not 3D overlays on camera pixels.

## Robustness, latency, and TAPNext++

The smoke includes a three-step gripper-opening disturbance, an image-space disk that occludes the evaluator-projected cube center in both RGB-D views, a 3 cm free-camera shift after state 20, and a separate one-control-step sensor-delay case. The evaluator uses object pose only to place the synthetic occluder; the policy sees only the resulting masked RGB-D frames. For a known moved camera, each rendered frame carries its current calibrated extrinsics; the initial-pose guard records the change, and the tracker accepts the per-frame pose only within configured 5 cm / 5 degree limits. This tests tracking with calibrated moving-camera metadata, not visual camera-pose estimation. These deterministic development stressors are not held-out perturbation generalization. During short observation gaps, causal constant-velocity estimates add 5 mm uncertainty per step and expire after three control steps; after expiry or excess uncertainty, zero Cartesian motion and a bounded gripper hold are used without advancing controller/skill state. Local render-plus-tracker latency is measured separately from policy decision latency and is not hardware or hard-real-time evidence.

TAPNext++ upstream code was reviewed at revision `730cda1c730877cfedbe01bf87fb1cadb78a565d` (`google-deepmind/tapnet`, Apache-2.0). The documented `TAPNextPP` path accepts causal BGR `uint8` frames, a first-frame query point, and prior forward state; the current simulation renderer returns RGB, so integration must explicitly convert RGB→BGR. The run had no local checkpoint, no installed `tapnet` or `torchvision`, and CPU-only PyTorch on the target i3 profile; no multi-gigabyte weights were downloaded and CPU throughput was not guessed. The validation CSV contains an explicit `NOT_RUN` TAPNext++ row with null metrics. There is no TAPNext++ adapter or result in this phase.

## Recorded development smoke (2026-12-27)

Run directory: `artifacts/runs/finish05-vision-v2-final3-20261227/`. Environment: CPython 3.11.9, NumPy 2.4.6, MuJoCo 4.2.0, Gymnasium 1.4.0, CPU PyTorch 2.16.0+cpu, Windows, one worker and one BLAS/OpenMP thread.

| Measure | Observed result |
|---|---:|
| Assigned train / development-validation roots | 1 / 1 |
| Rejected pre-action reset candidates | 7 of 9 screened |
| Sealed-test roots assigned / reset | 18 / 0 |
| Policy episodes / technical failures | 8 / 0 |
| Clean scripted RGB-D episode | 1/1 study success; 98/100 valid tracks; 2% dropout |
| Clean scripted RGB-D position error | 6.04 cm mean; 6.93 cm p95 (one episode) |
| Clean scripted sensor latency | 71.43 ms p95 vs 40 ms control period |
| Privileged segmentation+depth reference | 1.96 cm mean; 2.58 cm p95 over 140 correlated frame samples |
| Clean reactive policy vs scripted baseline | 0/1 vs 1/1 success; observed harm 1/1 baseline-success denominator |
| Gripper-opening recovery | 0/1 rescue among 1 baseline failure; not evidence of rescue rate |
| One-step observation delay | 47% fallback; max estimate age exactly one step |
| Overall calibration checks | 16/16 project/backproject and 16/16 rendered-scene checks passed |
| TAPNext++ | Not run; checkpoint and dependencies unavailable locally |

The per-case table matters: the clean baseline result is not pooled with failures or stress traces. Across all 700 validation policy steps (including gripper-opening, occlusion, shifted-camera, and delayed observations), the descriptive pooled dropout was 25.4%, mean valid-track error 20.57 cm, p95 error 55.74 cm, and p95 sensor latency 68.59 ms. These are correlated steps from one root and are not an independent sample. The reactive policy lost the clean task on this root; it is not promoted. Camera-only latency exceeds the 40 ms control period, so this path is offline. The successful clean baseline is a valid software/data-flow demonstration, not proof of robustness.

## Tracking robustness follow-up (2026-12-27)

Run directory: `artifacts/runs/finish05-vision-tracking-final-20261227/`. On the same single development-validation root, the 3 cm camera-shift case had 56 measured RGB-D steps, 6 predicted steps, 38 fallback steps, 44% measurement dropout, and 4.00 cm mean / 10.99 cm p95 error over valid estimates. The occlusion case had 52 measured steps, 5 predicted steps overall, 43 fallback steps, 48% measurement dropout, and 16.09 cm mean / 41.53 cm p95 valid-estimate error. Of the 5 deliberately masked steps, 2 retained a fresh measurement, 2 used bounded predictions, and 1 abstained. Both stress episodes remained unsuccessful.

For context, the earlier same-seed pilot recorded 97 measured steps / 3% dropout / 20.84 cm mean error for camera shift and 73 measured / 27% dropout / 36.18 cm mean error for its prior-pixel occlusion case. The shift follow-up uses changed, per-frame camera calibration and the occluder now targets the current projected cube, so these are not identical measurement conditions. The lower conditional errors are accompanied by substantially more abstention and do not imply overall policy improvement; this one-root comparison is not a robustness estimate. Sensor p95 remained above the 40 ms period. Keep the vision policy offline; measured-estimate and fallback counts matter alongside conditional error.

## Component-label performance follow-up (2026-12-29)

The tracker's Python per-pixel set flood fill was replaced with a dependency-free 8-connected run-length labeler. Regression tests compare exact pixel membership with an independent flood-fill reference over deterministic random masks, diagonal contacts, blank rows, and multiple minimum component sizes. No tracking threshold or policy behavior was intentionally changed.

A local component-only microbenchmark used two 320×320 masks (two small sparse blobs and two dense 100×100 blocks), three repeats per method, and reported median/p95 milliseconds. Sparse: reference **5.11/5.62 ms**, run-length **4.03/4.48 ms**. Dense: reference **73.50/116.38 ms**, run-length **5.91/6.45 ms**. This short synthetic benchmark isolates labeling and is not an end-to-end sensor or real-time result.

Fresh RGB-D smoke artifacts are under `artifacts/runs/finish05-vision-rle-20261229/`: 8 policy episodes, 0 technical failures, and 16/16 projection plus 16/16 rendered-scene calibration checks. The clean scripted case remained 1/1 success with 98/100 measured tracks and 6.05 cm mean / 6.93 cm p95 conditional error. Sensor p95 was **202.71 ms pooled** and **301.04 ms in the clean case**, both above the 40 ms period; this single run does not demonstrate an end-to-end latency improvement. Keep the camera policy offline. Focused vision tests passed **18/18** and the full suite **149/149**; `pip check` passed.

## Rendering, backprojection, and labeling profile (2026-12-29)

`python -m rewind.study.vision_profile` profiles actual 320×320 MuJoCo RGB-D frames with one non-final diagnostic reset (seed `42`), 10 warm-ups, and 100 measured samples. It does not advance physics or run a policy. The per-view render timing includes camera calibration/update plus RGB and metric-depth output; tracker sub-stage timings are collected inside the production tracker and use its real validity mask. The two-view cycle times the actual serial capture, tracker, and fusion path. Stage distributions are independent and their percentiles must not be summed; this fixed-scene profile is not directly comparable to mixed-scenario episode timing.

Artifact: `artifacts/runs/finish05-vision-stage-profile-20261229/vision-stage-profile.json`. Environment: CPython `3.11.9`, NumPy `2.4.6`, MuJoCo `4.2.0`, Windows, one worker and single-thread OpenMP/MKL/OpenBLAS. Times are milliseconds (`p50 / p95 / p99`):

| Stage | `external_camera_0` | `fixed_oblique_b` |
|---|---:|---:|
| RGB-D render per view | `9.89 / 13.04 / 19.81` | `10.25 / 21.17 / 24.55` |
| Tracker total per view | `12.86 / 16.73 / 18.15` | `13.79 / 21.48 / 27.26` |
| Frame/grid preparation | `0.95 / 1.37 / 1.64` | `1.04 / 2.19 / 3.87` |
| Vectorized backprojection | `5.89 / 8.28 / 9.42` | `6.33 / 10.08 / 16.48` |
| Validity-mask construction | `3.52 / 4.81 / 5.70` | `4.03 / 6.20 / 10.79` |
| Connected-component labeling | `1.26 / 1.54 / 2.61` | `0.91 / 1.34 / 1.69` |
| Candidate scoring | `0.68 / 1.18 / 1.32` | `0.55 / 1.04 / 1.25` |

The actual two-view capture cycle measured `49.13 / 58.07 / 63.51 ms` (`p50 / p95 / p99`), with **100/100** samples above the 40 ms period. Rendering, dense backprojection, and mask construction dominate this profile; connected-component labeling is now comparatively small. This identifies the next optimization targets but does not show a real-time system or an end-to-end gain against the earlier mixed-scenario smoke. The camera policy remains offline.

## Reproduction and follow-up

From the repository root in PowerShell, use a fresh output directory for each run:

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path 'src').Path
& $p -m rewind.study.vision --profile smoke --output artifacts\runs\vision-v2-reproduction-new
& $p -m rewind.study.vision_profile --seed 42 --samples 100 --warmup 10 --output artifacts\runs\vision-stage-profile-reproduction-new
& $p -m pytest -q tests\test_vision.py
& $p -m pytest -q tests
& $p -m rewind audit-data --dataset artifacts\datasets\phase04-pilot-final-20261226
Remove-Item Env:PYTHONPATH
& $p -m pip check
git diff --check
```

This phase remains **PARTIAL**. Next: improve/validate visual tracking under arm occlusion and camera changes, gather a larger authorized development cohort, benchmark a complete pipeline below the control period or label it offline, fit/revalidate dynamics and risk models on hybrid observations, and obtain a compatible local TAPNext++ checkpoint/runtime before claiming that integration. Any confirmatory evaluation needs a separately reserved untouched cohort; the historical Phase 09 pilot cannot be reused.