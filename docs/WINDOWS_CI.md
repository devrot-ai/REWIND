# Windows CI and Phase 09 integrity

## Historical diagnostic

GitHub Actions run `51957612052`, job `160643408190` (`windows-python-311`) failed at the final `python -m rewind benchmark --profile smoke` step, inside `verify_frozen_inputs`. The Windows checkout converted `configs/benchmark.toml` from its frozen LF SHA-256 `8ce02ecf6ad9990ad2f43ffb4607edaa0f95ff7a827ff1d84203e0b29d0753c5` to CRLF SHA-256 `e64549dea98b4941178bd0c0d35a66fa3964fc3f917b1778442124c75ffcfd61`. The historical workflow `.github/workflows/cpu-ci.yml` remains intact so that original diagnostic and sequence stay visible.

The audit also found a separate content mismatch: the checked-in `docs/PHASE09_PROTOCOL.md` at `3c5e360` had SHA-256 `db331c809de7b0e84e4a24f82ef36499525fd60b6ad20c2e09f4d963d0e2707c`, while the frozen lock expects `22a16011bf4915e0a51b9afc5f93be6fe6b117f9661995d7a9ee9c5cc77eccb9`. Neither LF nor CRLF normalization resolves a content mismatch. An unreachable Git blob (`68eb300353f01c850c3bec8539600a74884afed3`) was found whose exact SHA-256 equals the frozen value; `docs/PHASE09_PROTOCOL.md` was restored from those authenticated bytes. The `3c5e360` version remains preserved in Git history and can be inspected with `git show 3c5e360:docs/PHASE09_PROTOCOL.md`.

No frozen manifest, benchmark configuration, checkpoints, data, success criteria, or Phase 09 test results were changed. The consumed `frozen-test` command was not run. The old Actions run remains historically failed; a later local smoke is not a retroactive green result for that run or a new claim about the Phase 09 study.

## Byte-stable checkout and guards

`.gitattributes` explicitly applies `text eol=lf` to all 29 tracked text paths in `configs/phase09-freeze.json`. The ignored split manifest and two checkpoint files are binary/research assets and are not line-ending normalized. During a smoke run, the legacy verifier may skip those three assets only when absent; a present asset with a wrong checksum still fails closed.

The `tests/test_study_smoke.py` regressions cover every tracked lock input, every v2-reviewed input, a real reviewed-file edit, a tampered v2 manifest digest, a bad present optional asset, the legacy guard with all author-local assets absent, and a disposable clean clone with `core.autocrlf=true`. That clone passed both verifiers with all author-local research assets absent.

## Separate development smoke

`.github/workflows/windows-dev-smoke.yml` and `python -m rewind.study smoke` define a separate v2 development-only path. It first verifies `configs/dev-smoke-v2.json`, then calls the existing paired benchmark smoke on the newly collected dataset and latest MLP/logistic checkpoints. Its run-scoped `dev-smoke-manifest.json` records current reviewed-input, split, and checkpoint hashes, the historical Actions failure ID, and explicit claims that the frozen test was not opened and the old study was not verified. The benchmark remains the existing Phase 09 smoke implementation; the v2 wrapper does not modify its policy or privileged-evaluator boundary.

The fresh-clone path intentionally collects only train-assigned pilot roots; it does not depend on author-local ignored research assets. Run all commands from the REWIND root in PowerShell, with the locked Python 3.11 environment:

```powershell
$p = '.\.venv-phase09-release\Scripts\python.exe'
$dataset = 'artifacts\datasets\windows-dev-smoke-local-20261227'
& $p -m pip check
& $p -m pytest -q tests
& $p -m rewind doctor
& $p -m rewind smoke --seed 42
& $p -m rewind replay-check --seed 100 --episodes 1
& $p -m rewind collect --profile pilot --output $dataset
& $p -m rewind audit-data --dataset $dataset
& $p -m rewind train-dynamics --model mlp --profile smoke --dataset $dataset
& $p -m rewind train-risk --profile smoke --dataset $dataset
& $p -m rewind plan-demo --split validation --dataset $dataset --model mlp --risk-model logistic
$dynamics = & $p -c "from pathlib import Path; from rewind.dynamics import find_latest_checkpoint; print(find_latest_checkpoint('mlp', Path.cwd()))"
$risk = & $p -c "from pathlib import Path; from rewind.risk import find_latest_risk_checkpoint; print(find_latest_risk_checkpoint(Path.cwd()))"
& $p -m rewind benchmark --profile smoke --dataset $dataset --checkpoint $dynamics --risk-checkpoint $risk
& $p -m rewind.study smoke --dataset $dataset
```

The v2 command is deliberately not named or described as a Phase 09 study verification. Its benchmark smoke is a software check on development scenes, not confirmatory evidence or a replacement for the one-time frozen pilot.