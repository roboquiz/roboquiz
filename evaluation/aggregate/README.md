# Benchmark Aggregation & Cross-Track Analysis

Paper-level aggregation and statistical analysis scripts using [`configs/tasks/tasks_24.json`](../../configs/tasks/tasks_24.json) and [`configs/evaluation/score_anchors.json`](../../configs/evaluation/score_anchors.json):
- `aggregate_track_results.py`: Track-level TSR, Subtask, and capability profile summaries.
- `build_composite_scores.py`: Fixed-anchor composite scores (T1 Score, T2 Pred., T3 Score).
- `analyze_cross_track.py`, `analyze_capability_contrasts.py`: Task-cluster bootstrap confidence intervals and cross-track contrasts.
- `analyze_t3_diagnostics.py`, `reader_pixel_agreement.py`: Policy process associations and AnyPos/pixel rank correlations.
