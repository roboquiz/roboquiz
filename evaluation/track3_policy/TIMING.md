# Runtime timing logs

Each evaluation writes `timing_<token>.events.jsonl` and
`timing.summary.json` under the run's `Metrics/` directory. Raw events are in
`timing.events.jsonl`; repeated recorders add `.run02`, `.run03`, and so on. Disable
with `ROBODOJO_TIMING_LOGGING=0` or override the directory with
`ROBODOJO_TIMING_LOG_DIR`.

All local spans use `time.perf_counter_ns()`. Policy-server durations are
reported by that process and copied as durations only; clocks on different
hosts are never subtracted. Categories are nested and overlap, so their totals
must not be added into one overall total.

Important categories:

- `communication_connect_wall`: websocket connection and protocol handshake.
- `rpc_client_wall`: complete client request, including encoding, transport,
  server work, response wait and decoding. `func_name` identifies reset,
  observation update and action inference requests.
- `rpc_server_method_wall`: model-server method execution from the server
  response. `model_inference_server_wall` is the same server duration only for
  `get_action`, `get_action_batch` or `infer`; first-call compilation remains
  included intentionally.
- `physics_backend_step_wall`: simulator backend physics update.
- `scene_write_to_sim_wall` and `scene_state_update_wall`: state transfer around
  the physics update. `sim_step_total_wall` contains all of these and optional
  rendering.
- `render_update_wall` and `observation_render_sync_wall`: live rendering and
  camera synchronization. Final MP4 encoding/finalization is not instrumented.
- `observation_camera_read_wall`, `observation_robot_read_wall`, and
  `observation_read_total_wall`: observation data acquisition and assembly.
- `metrics_contact_read_wall`, `metrics_state_read_wall`,
  `metrics_action_detection_wall`, and `metrics_*_log_write_wall`: action
  telemetry acquisition, recognition and JSONL update cost.

Events are tagged `initialization` or `episode`. The summary includes both an
overall grouping and `summary_by_phase`, so the 200-step scene-settling cost can
be separated from the evaluated rollout. `wall_elapsed_s` is diagnostic process
wall time and can include uninstrumented shutdown or video work; use named
categories for optimization decisions.
