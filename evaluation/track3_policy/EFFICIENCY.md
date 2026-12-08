# EE path and time efficiency

Schema 5 adds `episodes[].efficiency`, and aggregate `path_efficiency_mean`,
`time_efficiency_mean`, `efficiency_evaluable_episode_count`.

- Only officially successful episodes are eligible. Failed or unknown outcomes
  produce null PE/TE, with a reason; they are excluded from the means.
- PE = Lref / max(L, Lref); TE = Tref / max(T, Tref).
- L is the sum of left and right measured EE Cartesian translation path lengths,
  in metres, not joint angles, commanded actions, or finger surface motion.
- T is last minus first simulated observation time, in seconds. It does not
  include model inference wall time, setup, loading, or scheduling.
- A final reward completed event limits the evaluated trajectory. Historical
  successful logs without that event use their last observation; the output
  records this endpoint source, so this is a sampled completion-time estimate.
- Reference data uses observation.state feature names left/right_x/y/z and
  source.sim_time_seconds. Terminal action padding does not invalidate its
  measured observation. Diagnostic-only reference rows are rejected.
- Resolve task and seed to the source HDF identity in recorded_ee20_contract.json,
  then use source_mapping episode_id/episode_index to filter parquet rows.
  Never infer the parquet index from an output folder's episode number.
- Default root is evaluation24_sdk_ee20_25hz_20261026_v1. Use --reference-root
  with an exact task/category dataset directory to disambiguate repeated OOD
  seeds. Ambiguous/missing matches, missing PyArrow, invalid samples, or gaps
  exceeding 0.1 seconds produce null results, not an artificially short path.
- Reference trajectories are demonstrations, not proven optimal paths. A ratio
  of 1 means no worse than that reference in the measured quantity.
- Full reference paths, episode identity, lengths, durations and per-arm lengths
  are included in the output for audit. Existing historical summaries are not
  automatically overwritten by installing this change.

Validated on 116 with 58 tests and a real successful build_tower episode:
reference L=8.5571993133 m, T=39.88 s; actual L=8.6455181505 m, T=28.92 s;
PE=0.9897844368, TE=1.0. Validation summary: /tmp/efficiency-validation.json.
