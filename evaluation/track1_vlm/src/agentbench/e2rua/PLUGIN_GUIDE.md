# e²RUA harness plugins (RSI rounds)

A harness variant is a plugin package: `plugin.py` defining `class Plugin`, optional helper
modules (`*.py` next to it and `lib/**/*.py`, imported relatively: `from . import perception`,
`from .lib.grasp import plan`) and optional read-only data in `assets/` (`ctx.asset("name.md")`,
2 MB in total). It runs inside the agent process around the shared goal-motion harness and can
change the system prompt, add tools (analysis code, perception code, geometry, macro actions,
sub-agents), replace, hide or re-describe base tools, post-process tool results, run a stage before
the first request, edit the conversation before each model request and check the agent's replies
before they are executed. Everything except the model, the simulator, the executor, the budgets
and the scorer may change.

The model under test (the "agent") stays the same: same model, same reasoning effort,
same per-episode budgets (1050 native control steps or the task's native limit, 64 planner
calls, 200 model requests incl. any extra calls you make, 4 h). The simulator, its physics,
the goal executor, the scorer and the task success checks are fixed.

## Rules (an automatic guard and a human review enforce them)
- Use only public information: the agent's observations (RGB images, camera calibration,
  measured robot state, executor feedback), the instruction and what the agent itself
  produced. Never read simulator state, private episode files, scores, grading or other
  episodes; never talk to the simulator except through `ctx.act` / `ctx.check_reachability`.
- No direct file, process or network access in plugin code: use `ctx.image()`,
  `ctx.observation()`, `ctx.run_python()` (sandboxed) and the `sdk` helpers; write files only
  via `sdk.save_image(..., ctx.scratch / ...)`.
- No scene-specific facts copied from earlier episodes (coordinates, layouts, answers).
  Task-type knowledge, procedures, perception algorithms and controllers are welcome.
- Every robot motion goes through the shared executor (`ctx.act`), which enforces budgets.
- The agent stays the executor: `ctx.act` and physical base tools (`ctx.base_tool("robodojo_act", ...)`)
  work only while a tool the agent called is running (never in `on_start` / `after_tool` / `before_model` /
  `after_model`), and one tool call sends at most 24 executor commands (a macro on targets the agent chose).
  `after_model` may veto or drop the agent's tool calls and edit its text, but never add physical tool calls
  or change their arguments. Violations are rejected and logged as `plugin_rule_violation`. No plugin code
  may plan or run the task by itself; extra model sub-calls (`ctx.complete`) go to the agent's own model.
- What the agent wrote or chose is the agent's decision. A program the agent writes (code as policy) may be run
  by a tool in the sandbox (`ctx.run_python`, with your helper library prepended to its source); the tool then
  executes the commands the program returns through `ctx.act` (at most 24 per call) and may re-run it on each
  new observation. Library code may solve how to reach targets, keypoints or constraints the agent chose.
  Forbidden is code that decides the task without the agent (a fixed task script the agent never chose).

## Hooks (all optional)
```python
class Plugin:
    def prompt(self, base_prompt, ctx) -> str            # return the FULL system prompt
    def tools(self, ctx) -> list[dict]                   # new tools, or base-tool replacements (override=True)
    def base_tools(self, specs, ctx) -> list[dict]       # the base tool specs to expose: omit to hide a tool,
                                                         # edit "description" to re-describe it (parameters
                                                         # stay; replace a tool with override=True instead)
    def on_start(self, ctx)                              # once before the first request: e.g. a planning
                                                         # sub-call (ctx.complete) into ctx.state; no robot motion
    def after_model(self, ctx, message)                  # the agent's reply {"content", "tool_calls"} before
                                                         # execution: edit text, drop or ctx.veto(call_id,
                                                         # feedback) calls (feedback becomes the tool result);
                                                         # return the message or None (edited in place)
    def after_tool(self, ctx, name, arguments, result)   # result = {"success": bool, "result": packet}
                                                         # return a (modified) result dict, or None to keep
    def before_model(self, ctx, messages)                # edit, in place, the projected message list of the
                                                         # next request (a per-request copy: edits are not
                                                         # stored and must be re-applied every turn)
```
A tool is a dict:
```python
dict(name="tool_name", description="...", parameters={JSON schema object},
     handler=callable(ctx, **arguments) -> dict, physical=False,
     override=False,                 # True: replace the base tool of the same name; the original stays
                                     # reachable as ctx.base_tool(name, **arguments)
     examples=[{...arguments...}])   # examples are executed by the offline check
```
Mark tools that move the robot `physical=True`.
If a handler's returned dict has `images=[{"path": ..., "camera": ...}]` (max 3, PNG/JPEG
inside the agent workspace or the observation directory), the images are attached to the
model's next request like a robodojo_act observation. A physical macro should return the
final observation packet (it already contains `images`) plus a summary of what executed.

## Errors
A plugin tool that raises does not end the episode: the agent receives
`{"error": "tool NAME failed: ...", "traceback_tail": ..., "note": ...}` as the tool result (any robot command
the tool already sent did execute), and the error is logged as `plugin_tool_error` in the episode's
`controller/e2rua_plugin_log.jsonl`, which the evaluator's diagnosis sees. A failing `after_tool` or
`before_model` is logged (`plugin_hook_error`) and skipped (the request is left unedited). Budget stops,
executor/transport failures and model failures raised inside `ctx.act`, `ctx.check_reachability` or
`ctx.complete` still reach the harness unchanged. An exception in `prompt()` or `tools()` (install time)
aborts the episode, and the live smoke catches it before a round runs.

## RSI rounds
Every round re-runs the same fixed cases (plus newly added tasks) with no initial VQA (the agent's first request is control), so
scores of different rounds compare directly. The agent's episodes, plugin tool calls and plugin errors are
diagnosed after each round.

## ctx (PluginContext)
- `ctx.task`, `ctx.workspace` (agent dir; NOTES.md lives here), `ctx.scratch` (writable),
  `ctx.state` (dict you may use as plugin memory for the episode), `ctx.agent` (the
  HarnessAgent; advanced: `ctx.agent.messages`, `ctx.agent.specs`, `ctx.agent.visual_history`).
- `ctx.observation()` latest public observation packet; keys include `images`, `current_eef`,
  `public_measurements` (`cameras`, `table_plane`, `robot_measured_state`), `embodiment`
  (pose frame, TCP calibration, collision coverage), `remaining_goal_native_steps`,
  `planner_calls_remaining`, `previous_result` (executor feedback incl. `goal_motion`),
  `next_call`, `request_id`, `instruction`.
- `ctx.image(camera)` RGB numpy array (`cam_high`/`cam_head`, `cam_left_wrist`, `cam_right_wrist`).
- `ctx.cameras()` calibration per camera: `intrinsic_matrix`, `T_environment_camera_opencv`.
- `ctx.table_plane()`; `ctx.robot()` (eef poses, remaining steps/planner calls/model calls).
- `ctx.act(mode=, arm=, steps=, reason=, position=, quaternion_wxyz=, gripper_closed=)` one
  executor command (modes reach / fine / gripper / hold, same semantics and limits as
  robodojo_act). Returns `{"ok": True, "packet": observation}` or `{"ok": False, "rejected": msg}`
  (nothing executed). Check `packet["rollout_finished"]` after each command.
- `ctx.check_reachability(arm, position, quaternion_wxyz=None)` planner query (uses the
  planner-call budget).
- `ctx.complete(messages, tools=None)` one extra request to the same model (counts toward the
  200-request budget); returns `{"content", "tool_calls"}`. Use for verifier/critic sub-calls.
- `ctx.run_python(code)` runs code in a sandbox with numpy/cv2/PIL; globals `OBS`, `IMAGES`,
  `CAMERAS`, `OUT` (images saved there are returned in `images`). Returns
  `{returncode, stdout, stderr, images}`.
- `ctx.base_tool(name, **arguments)` the original base tool (`robodojo_act`, `view_image`, `geometry_*`, ...)
  with the base tool's own argument schema (see docs/base_tools.json; robodojo_act takes
  `observation_path` and `response={mode, arm, steps, reason, ...}`);
  `robodojo_act` / `robodojo_start` / `robodojo_stop` count as executor commands under the rules above.
- `ctx.veto(call_id, feedback)` (in `after_model`) skips one of the agent's tool calls with feedback.
- `ctx.asset(name)` read-only text of `assets/name` in the plugin package.
- `ctx.log(event, **data)` appends to the episode's plugin log.

## sdk helpers (`from agentbench.e2rua import sdk`)
`pixel_ray(camera, u, v)`, `intersect_plane(origin, direction, point, normal)`,
`pixel_to_height(camera, u, v, z)`, `project(camera, point) -> (u, v, depth)`,
`triangulate(camera_a, uv_a, camera_b, uv_b)`, `quat_multiply`, `quat_from_axis_angle`,
`quat_to_matrix`, `rotate`, `save_image`, `crop_zoom(array, center_uv, half_size, scale)`,
`annotate(array, points, labels, boxes)`, `grid(array, step)`.

## Facts about the platform worth knowing
- Images are 640x480 RGB; head camera `cam_high` (calibration name `cam_head`), two wrist
  cameras. There is no depth image. The table plane is z = 0.765 m (environment frame, Z up).
- The controlled pose frame is the TCP (see `embodiment.pose_frame` / `arms[...].calibration`);
  measured poses after a command are in `previous_result.goal_motion.actual_goal_pose`.
- reach plans a full trajectory (fallback to straight segments only on planning rejection) and
  stops when the measured pose is within 3 mm / 0.03 rad for two controls, at the step ceiling
  or on stall; fine is a local move (<= 5 cm, <= 0.35 rad, <= 5 controls); gripper takes 1-5
  controls. Planner collision checking covers the robot itself and the table only.
- The episode ends at native task completion; there is no "done" tool. robodojo_stop ends it
  as a voluntary stop (failure).

See `example_plugin.py` for a working example of every hook.
