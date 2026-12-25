# REWIND

REWIND is a simulation-only research project exploring whether a compact learned world model can predict manipulation failures and compare recovery actions from identical initial states. Phase 00 established the reproducible local simulation gate; Phase 01 adds a deterministic scripted Fetch controller and a reproducible airborne-goal development subset; Phase 02 adds full-precision rewind, deterministic action-prefix replay, and isolated counterfactual branches. No learned policy or model training is implemented yet.

Run the Phase 02 gate from PowerShell with `python -m rewind replay-check --seed 100 --episodes 5`. It captures before-contact, finger-closure, and verified-transport snapshots, compares same-action and closed-loop suffixes, and forks a continue branch against a gripper-open intervention. Artifacts are saved to a unique ignored `artifacts\runs\<run-id>` directory; the reserved evaluation seeds are not used.

See [the project contract](docs/CONTRACT.md) for invariants and [the status log](docs/STATUS.md) for verified setup and current phase progress.