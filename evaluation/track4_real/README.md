# Track 4: Real-Robot Deployment Evaluation

Evaluation and aggregation scripts for RoboQuiz Track 4 (dual-arm Piper deployment across Button Sequence, Towel Folding, and Puzzle Insertion):
- `real_result_metrics.py`: Trajectory path length, displacement, and SPARC computation.
- `prepare_real_results.py`: Episode-level verification and summary table generation from recorded `manifest.json`, `score.json`, and `metrics.json` artifacts.

The [hardware client](client/) contains the Agilex/Piper runtime, recording orchestrator, and policy adapters. Start from the [Hardware Client Setup & Verification Guide](HANDOFF.md) for deployment and testing.
