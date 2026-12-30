# Third-party notices and release status

## REWIND license status

First-party REWIND source code and associated documentation are licensed under the MIT License in the root `LICENSE` file (`Copyright (c) 2026 devrot-ai`). Third-party packages remain under their respective licenses below and in their own notices.

`pyproject.toml` deliberately remains unchanged: its exact bytes are pinned by the protected historical Phase 09 freeze. Therefore the Python package metadata does not declare a license identifier, and the historical verifier remains valid. The owner separately approved release of the generated checkpoint and dataset assets; they are attached to GitHub Release `v0.1.0`, with the exact asset list at `docs/RELEASE_ASSETS_REVIEW.md`. The root MIT license does not add terms for third-party components.

## Generated dataset and checkpoint artifacts

The first-party generated dataset and model-checkpoint artifacts in the REWIND release are licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). This grant applies only to those generated artifacts; it does not change the MIT license for REWIND source/documentation or the terms of third-party software, data, or other components. Please cite REWIND and the artifact version when redistributing or adapting these files. The artifacts describe simulated research results, are provided without warranty, and are not validated for physical-robot or safety-critical use.

## Direct dependency license identifiers

The dependency lock is `requirements-lock-win-py311-release.txt`; the currently installed package metadata reports:

| Package | Locked version | Metadata license |
|---|---:|---|
| Gymnasium | 1.4.0 | MIT License |
| Gymnasium Robotics | 1.4.3 | MIT License |
| MuJoCo | 4.2.0 | Apache-2.0 |
| NumPy | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| PyTorch CPU | 2.16.0+cpu | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |
| Streamlit | 1.69.0 | Apache-2.0 |
| Plotly | 6.9.0 | MIT |
| pytest | 9.2.0 | MIT |

The table reflects the locked direct distributions recorded for the Windows Python 3.11 CPU environment. Transitive dependencies may carry additional terms; check the exact distribution metadata and upstream notices before redistributing binaries. The project does not download paid services or external pretrained weights. No dependency was added for the v2 benchmark or release preparation.

## Algorithm references

- Plappert et al., “Multi-Goal Reinforcement Learning: Challenging Robotics Environments and Request for Research,” 2018, <https://arxiv.org/abs/1802.09464> — Fetch robotics task family.
- Todorov, Erez, and Tassa, “MuJoCo: A physics engine for model-based control,” 2012, <https://doi.org/10.1109/IROS.2012.6386109> — physics simulator.
- Cho et al., “Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation,” 2014, <https://arxiv.org/abs/1406.1078> — GRU architecture reference.
- Loshchilov and Hutter, “Decoupled Weight Decay Regularization,” ICLR 2019, <https://arxiv.org/abs/1711.05101> — AdamW optimizer reference.

The residual MLP, calibrated-risk comparisons, alarm protocol, and candidate cost/ranking procedure are project implementations; this report does not claim a new algorithm.