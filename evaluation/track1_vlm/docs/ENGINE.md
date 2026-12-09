# The episode engine (`src/agentbench`)

Track 1 runs every case through one episode engine. It covers the simulator session, the benchmark harness H0,
the model clients, the initial and process probes, the graders and the recording. It is the engine of the e²RUA
benchmark. The package keeps its original name `agentbench` because the receipts that bind a result to the code
it ran on name engine files by their `src/agentbench/...` path and sha256. Users run it through the `e2rua` CLI;
`e2rua engine ...` exposes the low-level commands.

## Runtime families

A case's scene manifest names the runtime family that restores it. Track 1 cases use `roboquiz`
(`agentbench/id24/roboquiz.py`, `agentbench/runtime/id24_roboquiz.py`):

1. The simulator server starts the RoboQuiz `simulator/` with the case's `layout.json` (`SINGLE_LAYOUT`) and its
   recording directory as the evaluation episode (`load_episode` reads its `scene_manifest.json`).
2. Inside the single reset, after the simulator's own scene setup, the engine sets the recording's measured frame
   0: object poses from the recording's HDF5 (tolerance 3 mm / 3°) and the robot joints. It then re-initializes
   the reward manager, so stage scores start from the restored state. The measured errors are written to the
   episode's `private/id24_reset.json`. Scenes with cloth or fluid keep the simulator's reset.
3. Success and stage scores are the simulator task's own (`reward_manager.get_score`). The evaluation is
   registered as RoboQuiz's `EvalEnv.run_eval` does before its policy loop: `run_reward`, `get_score`, then
   `Metrics.observer.bind_task_goals`. Seven tasks (classify, cover blocks, fold clothes, pack, stacking toy,
   button colors, toolbox) score through RoboQuiz's prompt adapters (`evaluation/track3_policy`), the others
   through the reward manager's check lists.

For `match_and_pick_from_conveyor`, the engine enables the conveyor extension and selects the PhysX
readback mode used by the recordings before the first physics reset. The native reset advances the belt
during settling, so the engine reapplies the recorded frame-0 poses and velocities once before observation.
For `imitate_sorting_sequence`, the engine also restores frame 0 after settling and writes linear and
angular velocity together because the GPU pipeline ignores separate writes.
During REC replay it applies only the recorded controls. The takeover check measures the resulting state
without overwriting the objects.

Before the simulator starts, the engine verifies the case's input files against the scene manifest. It also
records the sha256 of the simulator files that decide the reset and the score: the task module and config, the
scene, layout, reward and seed managers, and the evaluation environment.

The other families (`native_rigid`, `cloth`, `fluid`, `demonstration`, `conveyor`, `new7`, `pack_small`)
restore the e²RUA paper's frozen cases on pinned per-case simulator trees. They are kept so that the engine
stays the paper's engine; the 600-case suite does not use them.

## Extension hooks

`agentbench/e2rua/{variant,sdk,sandbox_child,variant_check,overlay}.py` and the hooks in `harness/agent.py`,
`episode.py` and `config.py` let a plugin revise the harness. This is how the e²RUA agentic evaluator works. With
no plugin configured, which is always the case in Track 1, the harness is H0 unchanged. See
`agentbench/e2rua/PLUGIN_GUIDE.md`.

## Model interface

`models/` holds the OpenAI-compatible (Chat Completions, SSE or JSON), Responses API, Codex app-server, Python
adapter and scripted providers ([MODELS.md](MODELS.md)). Keys come from the model's secrets file, the mode-600
providers file or the environment. They are redacted from every log.
