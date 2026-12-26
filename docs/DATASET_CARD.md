# REWIND dataset card

## Summary

`rewind-episode-store-v1` is generated from the simulated Gymnasium Robotics `FetchPickAndPlace-v4` task using MuJoCo. It is not robot telemetry and makes no claim about physical manipulation. The collector stores public Fetch observations, controller actions, rewards/flags, disturbance/recovery episode records, onset/forecast labels, and separately indexed simulator snapshots. The positive learner-input feature list and alignment rules are specified in [`EXPERIENCE_DATASET.md`](EXPERIENCE_DATASET.md).

## Sources and selection

- The environment supplies scenes and goals; no external human-subject or personally identifying data is present.
- The controller task subset filters reset goals to an airborne displacement at least `0.10 m` above the initial cube height. This is a deliberately narrow task distribution, not an unbiased sample of all Fetch scenes.
- Root-scene IDs are assigned to disjoint train, validation/calibration, and test groups before variants. All branches and windows inherit the root group. Development demonstration seeds are excluded from those root assignments.
- The Phase 04 pilot contains 30 collected training roots, 330 trajectories, 150 disturbed/recovery pairs, and no collected official validation or test trajectories. After the Phase 09 protocol freeze, a separate one-time benchmark used 20 reserved Phase 01 evaluation seeds plus 20 fresh held-out test roots, with clean/disturbed pairs; these benchmark CSV traces are not part of the Phase 04 training store. The reserved test cohort is now exposed and must not be used for later confirmatory tuning.
- The 31-value public state has positions in metres, Euler rotations in radians, velocities in SI units, finger states and normalized requested/applied actions. A trajectory with `T` actions has `T+1` state vectors. Event schedules, seeds, branch outcomes, loss labels, and simulator snapshots are metadata/labels, never online model inputs.

## Intended use and limitations

Research and engineering validation of observation-conditioned simulated Fetch dynamics, loss-of-grasp forecasting, and scripted recovery comparisons. Do not use for robot control or infer performance in the real world. The available cohort is small; positive loss-of-grasp forecast labels were uncommon (197 positive / 6,795 negative in the recorded Phase 04 pilot). The current learned dynamics/risk evidence used internal partitions of collected training roots, and the threshold/model decisions are not independent validation evidence. Goal filtering, fixed simulator physics, limited disturbance types, simulator timing, and hand-coded controller/recovery skills constrain generalization.

## Privacy, licensing, and availability

The data is simulator-generated and contains no people. The project currently has no root `LICENSE` file, so code and generated dataset redistribution terms are not yet established. The local Phase 04 dataset, checkpoints, and benchmark outputs are ignored artifacts and are not included in this repository. Do not treat this card as a grant of rights; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).