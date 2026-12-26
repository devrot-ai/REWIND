# Third-party notices and release status

## REWIND license status

There is currently no root `LICENSE` file or declared project license in `pyproject.toml`. The owner must choose and add a license before describing REWIND source or generated artifacts as an unrestricted public release. This document does not grant permission to redistribute the project or any model/data artifacts.

## Direct dependency license identifiers

The dependency lock is `requirements-lock-win-py311-release.txt`; the currently installed package metadata reports:

| Package | Locked version | Metadata license |
|---|---:|---|
| Gymnasium | 1.4.0 | MIT |
| Gymnasium Robotics | 1.4.3 | MIT |
| MuJoCo | 4.2.0 | Apache-2.0 |
| NumPy | 2.4.6 | BSD-3-Clause and additional bundled licenses |
| PyTorch CPU | 2.16.0+cpu | Apache-2.0 with bundled component licenses |
| Streamlit | 1.69.0 | Apache-2.0 |
| Plotly | 6.9.0 | MIT |
| pytest | 9.2.0 | MIT |

Transitive dependencies may carry additional terms; check package metadata and upstream notices for the exact locked distribution before redistribution. The project does not download paid services or external pretrained weights.

## Algorithm references

- Plappert et al., “Multi-Goal Reinforcement Learning: Challenging Robotics Environments and Request for Research,” 2018, <https://arxiv.org/abs/1802.09464> — Fetch robotics task family.
- Todorov, Erez, and Tassa, “MuJoCo: A physics engine for model-based control,” 2012, <https://doi.org/10.1109/IROS.2012.6386109> — physics simulator.
- Cho et al., “Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation,” 2014, <https://arxiv.org/abs/1406.1078> — GRU architecture reference.
- Loshchilov and Hutter, “Decoupled Weight Decay Regularization,” ICLR 2019, <https://arxiv.org/abs/1711.05101> — AdamW optimizer reference.

The residual MLP, calibrated-risk comparisons, alarm protocol, and candidate cost/ranking procedure are project implementations; this report does not claim a new algorithm.