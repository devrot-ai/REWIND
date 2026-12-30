# REWIND dataset card

## Summary

`rewind-episode-store-v1` is generated from the simulated Gymnasium Robotics `FetchPickAndPlace-v4` task using MuJoCo. It is not robot telemetry and makes no claim about physical manipulation. The final local Phase 04 store contains **30 train roots, 53 validation roots, and 17 calibration roots**, with **1,100 trajectories and 500 paired branches** across those collected cohorts. The 184 candidate-pool test roots have no Phase 04 trajectories in this store. Separate v2 test-run CSV/traces are an incomplete, ignored run artifact and are not part of this dataset package. The collector stores public Fetch observations, controller actions, rewards/flags, disturbance/recovery records, onset/forecast labels, and separately indexed simulator snapshots. The positive learner-input feature list and alignment rules are specified in [`EXPERIENCE_DATASET.md`](EXPERIENCE_DATASET.md).

## Sources and selection

- The environment supplies scenes and goals; no external human-subject or personally identifying data is present.
- The controller task subset filters reset goals to an airborne displacement at least `0.10 m` above the initial cube height. This is a deliberately narrow task distribution, not an unbiased sample of all Fetch scenes.
- Root-scene IDs are assigned to disjoint train, validation/calibration, and test groups before variants. All branches and windows inherit the root group. Development demonstration seeds are excluded from those root assignments.
- The 30-root training pilot contains 330 trajectories and 150 disturbed/recovery pairs. The later assigned validation/calibration collection added 770 trajectories and 350 pairs; its 53 validation and 17 calibration roots are disjoint from the training roots. No official validation result was used to select the frozen Finish 06 model checkpoints; model selection and threshold calibration used their separate assigned groups.
- The historical Phase 09 v1 pilot used 20 reserved Phase 01 evaluation seeds and 20 fresh held-out roots; its raw benchmark traces are not part of the Phase 04 store. The separate Phase 09 v2 one-shot run subsequently reset all 184 candidate-pool test roots for eligibility, assigned 1,580 policy episodes, and stopped with 1,447 attempted / 133 unattempted. That incomplete run has no primary D−B estimate. These test roots are consumed and cannot support a future confirmatory claim.
- The 31-value public state has positions in metres, Euler rotations in radians, velocities in SI units, finger states and normalized requested/applied actions. A trajectory with `T` actions has `T+1` state vectors. Event schedules, seeds, branch outcomes, loss labels, and simulator snapshots are metadata/labels, never online model inputs.

## Intended use and limitations

Research and engineering validation of observation-conditioned simulated Fetch dynamics, loss-of-grasp forecasting, and scripted recovery comparisons. Do not use for robot control or infer performance in the real world. The available cohort is small; positive loss-of-grasp forecast labels were uncommon (197 positive / 6,795 negative in the recorded Phase 04 pilot). The current learned dynamics/risk evidence used internal partitions of collected training roots, and the threshold/model decisions are not independent validation evidence. Goal filtering, fixed simulator physics, limited disturbance types, simulator timing, and hand-coded controller/recovery skills constrain generalization.

## Privacy, licensing, and availability

The data is simulator-generated and contains no people. First-party source code/documentation have a root MIT license; the owner separately approved redistribution of the generated dataset/checkpoint assets, now published in GitHub Release `v0.1.0`. The dataset archive contains split IDs for the consumed test cohort but no Phase 04 test trajectories; the separate v2 partial test rows are not included. See [`RELEASE_ASSETS_REVIEW.md`](RELEASE_ASSETS_REVIEW.md) for all hashes and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for package notices.