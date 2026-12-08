# Offline metric computation

**Schema 4:** selection and transition definitions now follow
[TASK_GOALS.md](TASK_GOALS.md). `first_selection_accuracy` uses the first ordered
target set; `all_selection_accuracy` uses feasible targets; transitions use
explicit next sets. Historical logs without goal catalogs are unevaluable for
these metrics. Any older static approximation descriptions below are superseded.

Run after RoboDojo has written the episode `_result.json`:

```bash
cd RoboExam/simulator
python -m Metrics.compute_metrics /path/to/run_dir
```

The command reads every matching `*.states.jsonl` + `*.actions.jsonl` pair. It
also accepts the older singular `*.state.jsonl` name. It writes two predictable
files and replaces them when recomputed:

- `metrics_summary.json`: aggregate values, official result, and detailed values
  for every episode, arm, selection and grasp operation.
- `metrics_computation_timing.json`: wall time for discovery, JSONL reads,
  selection, grasp stability, transport stability, kinematics, official result
  read, stage-transition accuracy, aggregation, serialization and summary write.

`--result` selects an explicit `_result.json`; otherwise the program searches
the Metrics directory and its parents. `--targets` selects another static target
configuration. `--output` changes the summary path.

## Definitions

- `first_selection_accuracy_approx`: fraction of evaluable episodes whose first
  established grasp has a `layout_label` listed in the task's
  `target_objects.json` entry.
- `sequential_selection_accuracy_approx`: correct evaluable established grasps
  divided by all evaluable established grasps. These two values are explicitly
  static-target approximations. They do not encode order, stage, completed
  objects, language-conditioned choice, or the currently legal target.
- `stage_transition_accuracy`: `reasonable_transition_count /
  (reasonable_transition_count + repeated_target_count + stagnation_count)`.
  A native subtask completion is associated with the latest established
  target-object grasp after the previous completion. The first later grasp is
  reasonable when its layout label belongs to the configured target set after
  removing completed objects; grasping a completed object is repeated. If the
  episode ends unfinished without a later established grasp, it is stagnation.
  Only process-stage sources (`score` and `trigger_score`) open a transition;
  reward and final-only conditions require no next grasp. Completions without a
  preceding target-object grasp and later grasps with an unknown/out-of-set
  label are reported separately and excluded from the denominator.
- `grasp_stability`: established `grasp / (grasp + grasp_invalid)`.
  `grasp_undetermined` is excluded from the denominator because its evidence is
  incomplete.
- `transport_stability`: normal releases / (normal releases + drops), over all
  established grasps. There is no movement-distance or object-pose requirement.
  Holds without an observed release/drop are excluded from the denominator.
  The separate `post_grasp_outcome_stability` output has been removed.
- `sparc`: spectral arc length of the derived end-effector linear-speed profile,
  with a 10 Hz maximum cutoff and 0.05 normalized-amplitude threshold. More
  negative values are less smooth. A gap over 0.10 s makes SPARC unavailable.
- `jerk_rms_m_s3` and `jerk_peak_m_s3`: norm of the third time derivative of EE
  position after a five-sample moving average. Filter-edge samples are excluded.
- `linear_speed_peak_m_s`: peak adjacent-sample EE translation speed.
- `angular_speed_peak_rad_s`: peak adjacent-sample quaternion angular speed.
- `path_length_m`: sum of adjacent EE translation distances; intervals over
  0.10 s are excluded.
- `end_displacement_m`: straight-line distance from first to last EE position.
- `task_success_rate` and `task_score`: copied only from RoboDojo's official
  `_result.json`; action events never infer task success or score.

Every rate includes its numerator, denominator components, censored counts and
per-operation evidence. A `null` value means the denominator or required data is
missing; it is not treated as zero.
