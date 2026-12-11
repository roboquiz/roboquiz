# RoboQuiz policy adapter sandbox

This Harbor task tests a candidate policy server with synthetic observations. It reuses the public Track 4 contract verifier and additionally checks that actions depend on the current observation. It runs both Joint14 and EE20 interfaces on CPU. Its binary reward measures protocol compliance; physical deployment scores require the hosted benchmark.

Build the standalone task from the repository root, then run the reference solution with Harbor:

```bash
python scripts/build_harbor_task.py
harbor run -p outputs/harbor/roboquiz-policy-contract -a oracle
```

The builder copies only the task sources, public protocol verifier, and license. No dataset, weights, local configuration, or repository history is copied. The container installs its dependencies when built; the task requests offline execution. The verifier writes `reward.txt` and `contract.log` under `/logs/verifier`.
