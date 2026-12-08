"use strict";

// Offline UI checks: no HTTP, ROS, timers, or actuator commands are executed.
// Run with: node --test tools/songling_eval_orchestrator/tests/test_frontend_controls.js
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../static/app.js"), "utf8")
  .replace(/initialize\(\);\s*$/, "");

function harness() {
  const elements = new Map();
  function element(selector) {
    if (!elements.has(selector)) elements.set(selector, {
      textContent: "", disabled: false, className: "", title: "", dataset: {},
      value: "", checked: false, scrollIntoView() {},
    });
    return elements.get(selector);
  }
  const context = {
    document: {
      body: {dataset: {robot: "songling"}},
      querySelector: (selector) => selector.startsWith("meta[") ? {content: "test-token"} : element(selector),
      querySelectorAll: () => [],
    },
    setTimeout: () => 0, setInterval: () => 0, clearInterval() {},
    calls: [], notices: [], confirmations: [],
  };
  context.confirm = (message) => { context.confirmations.push(message); return true; };
  vm.createContext(context);
  const run = (script) => vm.runInContext(script, context);
  run(source);
  run(`
    state.config = {client: {arguments: ['--execute-actions']}, armMotion: {homePose: {
      source: 'training_episode_initial_mean', episodeCount: 500, taskId: 'T2'}}};
    state.motion = {available: true, configured: true, enabled: true,
      state: 'emergency_stopped', emergencyStopLatched: true,
      stopModes: ['direct', 'return_home'], controller: {available: true}};
    state.taskId = 'T2';
    currentRollout = () => ({code: 'R1'});
    collectChecklist = () => ({ready: true});
    selectedEvaluationSet = () => 'test-set';
    refreshSession = async () => {};
    loadRecordings = async () => {};
    resetScoreForm = () => {};
    toast = (message, error) => notices.push({message, error});
    updateSessionView = (data) => {state.current = data.current; state.motion = data.motion; renderMotionState();};
  `);
  element("#layoutSelect").value = "layout-1";
  element("#operator").value = "operator";
  context.api = async (url, options) => {
    context.calls.push({url, options});
    return ready();
  };
  return {context, run, element};
}

function ready() {
  return {success: true, current: null, motion: {
    available: true, configured: true, enabled: true, state: "idle",
    emergencyStopLatched: false, stopModes: ["direct", "return_home"],
    controller: {available: true},
  }};
}

test("idle home label follows selected task and does not reuse the legacy T2 pose", () => {
  const {run, element} = harness();
  run(`state.motion.emergencyStopLatched = false;
    state.config.armMotion.homePoseByTask = {
      T1: {source: 'training_episode_initial_mean', episodeCount: 500, taskId: 'T1'},
      T2: state.config.armMotion.homePose,
    };
    state.taskId = 'T1'; renderMotionState();`);
  assert.match(element("#homePoseSource").textContent, /500 条.*T1/);
  run("state.taskId = 'T3'; renderMotionState();");
  assert.match(element("#homePoseSource").textContent, /等待 T3/);
  assert(element("#startRollout").disabled);
  assert(element("#stopRollout").disabled);
});

test("active and stopped sessions display their frozen home despite a different selected task", () => {
  const {run, element} = harness();
  run(`state.config.armMotion.homePoseByTask = {
    T1: {source: 'training_episode_initial_mean', episodeCount: 500, taskId: 'T1'}};
    state.taskId = 'T1';
    state.current = {status: 'stopped', taskId: 'T2', homePose: state.config.armMotion.homePose};
    renderMotionState();`);
  assert.match(element("#homePoseSource").textContent, /T2/);
  run("state.current.status = 'finalized'; renderMotionState();");
  assert.match(element("#homePoseSource").textContent, /T1/);
});

test("invalid controller feedback blocks recovery, start and return, but direct stop remains usable", async () => {
  const {run, context, element} = harness();
  run(`state.motion.controller = {available: false, message: 'left gripper actual=-0.0072 metres'};
    renderMotionState();`);
  assert.equal(run("canRecoverBeforeStart()"), false);
  assert(element("#startRollout").disabled);
  assert(element("#stopRollout").disabled);
  assert(!element("#emergencyStop").disabled);
  assert.match(element("#motionDetail").textContent, /-0\.0072/);
  assert.match(element("#startRollout").title, /-0\.0072/);
  await run("startRollout()");
  await run("stopRollout()");
  assert.equal(context.calls.length, 0);
  assert.equal(context.confirmations.length, 0);
  await run("directStop()");
  assert.equal(context.calls.length, 1);
  assert.equal(context.calls[0].options.body.mode, "direct");
});

test("firmware target-limit feedback is explained without unlocking or publishing", () => {
  const {run, context, element} = harness();
  run(`state.motion.controller = {available: false, message: "left Piper feedback fault: ['arm_status:4']"}; renderMotionState();`);
  assert.match(element("#motionDetail").textContent, /控制器报告目标关节角超限/);
  assert(element("#startRollout").disabled);
  assert.equal(context.calls.length, 0);
});

test("EEF IK commissioning profile distinguishes policy interface and slowed command cadence", () => {
  const {run} = harness();
  const p = run(`interfaceProfile('eef', ['--chunk-playback','interpolate','--chunk-interp-factor','20',
    '--chunk-blend-steps','400','--control-frequency','10','--playback-time-scale','4','--eef-command-mode','joint-ik'])`);
  assert.equal(p.actionInterface, "eef");
  assert.equal(p.actionPlayback, "eef_joint_ik_piper_interp");
  assert.equal(p.commandPublishFrequencyHz, "50");
  assert.equal(p.playbackTimeScale, "4");
  assert.match(p.actionChunkRule, /bounded Piper IK/);
});

test("short prefix protocol records fresh replanning and distinct initial transition", () => {
  const {run} = harness();
  const p = run(`interfaceProfile('eef', ['--chunk-playback','interpolate','--chunk-interp-factor','20',
    '--chunk-blend-steps','20','--chunk-initial-blend-steps','400','--chunk-execution-steps','3',
    '--control-frequency','10','--playback-time-scale','4','--eef-command-mode','joint-ik'])`);
  assert.equal(p.chunkExecutionSteps, "3");
  assert.equal(p.initialBoundaryBlendSubsteps, "400");
  assert.equal(p.boundaryBlendSubsteps, "20");
  assert.equal(p.commandPublishFrequencyHz, "50");
  assert.match(p.actionChunkRule, /execute first 3 model steps then reobserve\/replan/);
});

test("one valid feedback update cannot erase the previous home failure", () => {
  const {run, element} = harness();
  run(`state.motion.error = 'left gripper actual=-0.0072 metres';
    state.motion.controller.available = false; renderMotionState();
    state.motion.error = null; state.motion.controller.available = true; renderMotionState();`);
  assert.match(element("#motionDetail").textContent, /上次归位失败：left gripper actual=-0\.0072/);
  assert.equal(run("canRecoverBeforeStart()"), true);
});

test("a start request in flight blocks duplicate return-home while direct stop cancels the start", async () => {
  const {run, context, element} = harness();
  run("state.startPending = true; renderMotionState();");
  assert(element("#stopRollout").disabled);
  assert(!element("#emergencyStop").disabled);
  await run("stopRollout()");
  assert.equal(context.calls.length, 0);
  assert.equal(run("state.startCancelled"), false);
  await run("directStop()");
  assert.equal(run("state.startCancelled"), true);
  assert.equal(context.calls[0].options.body.mode, "direct");
});

test("feedback becoming invalid after recovery prevents the subsequent start", async () => {
  const {run, context} = harness();
  run("state.motion.error = 'previous home error'; renderMotionState();");
  context.api = async (url, options) => {
    context.calls.push({url, options});
    const result = ready();
    if (url.endsWith("/stop")) result.home = {success: true, arrived: true};
    else result.motion.controller = {available: false, message: "left gripper actual=-0.0072 metres"};
    return result;
  };
  await run("startRollout()");
  assert.deepEqual(context.calls.map((call) => call.url), ["/api/rollouts/stop", "/api/rollouts/status"]);
  assert.equal(run("state.lastHomeError"), "previous home error");
});

test("only an explicit confirmed home response clears the retained home failure", async () => {
  const {run, context} = harness();
  run("state.motion.error = 'previous home error'; renderMotionState(); state.motion.error = null;");
  context.api = async (url, options) => {
    context.calls.push({url, options});
    return {...ready(), home: {success: true, arrived: true}};
  };
  await run("stopRollout()");
  assert.equal(run("state.lastHomeError"), "");
  assert.equal(context.calls[0].options.body.mode, "return_home");
});

test("missing controller metadata retains compatibility and rendering never sends actions", () => {
  const {run, context, element} = harness();
  run("delete state.motion.controller; renderMotionState();");
  assert(!element("#startRollout").disabled);
  assert.equal(run("canRecoverBeforeStart()"), true);
  assert.equal(context.calls.length, 0);
});

test("background return acknowledges shutdown without claiming home is complete", async () => {
  const {run, context, element} = harness();
  run(`state.motion.state = 'idle'; state.motion.emergencyStopLatched = false;
    state.current = {id: 'active-session', status: 'running'};`);
  context.api = async (url, options) => {
    context.calls.push({url, options});
    const result = ready();
    result.accepted = true;
    result.current = {id: 'active-session', status: 'stopping', stopPhase: 'closing_recording'};
    result.motion.stopInProgress = true;
    return result;
  };
  await run("stopRollout()");
  assert.equal(context.calls[0].options.body.background, true);
  assert.match(context.notices[0].message, /后台正在关闭录制/);
  assert.doesNotMatch(context.notices[0].message, /已先结束.*再执行复位/);
  assert.match(element("#stopRollout").textContent, /正在关闭录制/);
  assert(element("#stopRollout").disabled);
  assert(element("#startRollout").disabled);
  assert(!element("#emergencyStop").disabled);
  run(`state.current.stopPhase = 'returning_home'; state.motion.state = 'returning_home'; renderMotionState();`);
  assert.match(element("#motionDetail").textContent, /录制文件已确认关闭/);
  run(`state.current.stopPhase = 'computing_metrics'; state.motion.state = 'idle'; renderMotionState();`);
  assert.match(element("#stopRollout").textContent, /正在整理评测指标/);
  assert(element("#startRollout").disabled);
});

test("saved scores visibly explain the archive step while idle and never start a client", async () => {
  const {run, context, element} = harness();
  run(`state.motion.state = 'idle'; state.motion.emergencyStopLatched = false;
    state.current = {id: 'scored-session', status: 'scored'}; renderMotionState();`);
  assert.equal(element("#motionState").textContent, "机械臂控制空闲");
  assert(element("#startRollout").disabled);
  assert.match(element("#motionDetail").textContent, /评分已保存.*生成完整性清单.*本机归档/);
  assert.match(element("#startRollout").title, /生成完整性清单/);
  await run("startRollout()");
  assert.match(context.notices[0].message, /生成完整性清单/);
  assert.equal(context.calls.length, 0);
  assert.equal(context.confirmations.length, 0);
});

test("stopped sessions show the supported review deferral path without discarding or starting", async () => {
  const {run, context, element} = harness();
  run(`state.motion.state = 'idle'; state.motion.emergencyStopLatched = false;
    state.reviewDeferralSupported = true;
    state.current = {id: 'stopped-session', status: 'stopped'}; renderMotionState();`);
  assert(element("#startRollout").disabled);
  assert.match(element("#motionDetail").textContent, /暂存待评分.*保留记录/);
  await run("startRollout()");
  assert.equal(context.calls.length, 0);
  run("state.reviewDeferralSupported = false; renderMotionState();");
  assert.doesNotMatch(element("#motionDetail").textContent, /暂存待评分/);
  assert.match(element("#motionDetail").textContent, /保存评分.*生成完整性清单/);
});

test("finalized or cleared sessions remove the visible review blocker without automatic actions", () => {
  const {run, context, element} = harness();
  run(`state.motion.state = 'idle'; state.motion.emergencyStopLatched = false;
    state.current = {id: 'old-session', status: 'scored'}; renderMotionState();
    state.current.status = 'finalized'; renderMotionState();`);
  assert(!element("#startRollout").disabled);
  assert.doesNotMatch(element("#motionDetail").textContent, /下一次启动暂不可用|生成完整性清单/);
  assert.equal(element("#startRollout").title, "");
  run("state.current = null; renderMotionState();");
  assert(!element("#startRollout").disabled);
  assert.doesNotMatch(element("#motionDetail").textContent, /下一次启动暂不可用/);
  assert.equal(context.calls.length, 0);
});

test("review instructions never hide a feedback failure or unlock start", () => {
  const {run, context, element} = harness();
  run(`state.current = {id: 'scored-session', status: 'scored'};
    state.motion.controller = {available: false, message: 'motor feedback missing'};
    renderMotionState();`);
  assert(element("#startRollout").disabled);
  assert.match(element("#startRollout").title, /motor feedback missing/);
  assert.match(element("#motionDetail").textContent, /motor feedback missing/);
  assert.match(element("#motionDetail").textContent, /生成完整性清单/);
  assert.equal(context.calls.length, 0);
});

test("all task execution views use the unified 1500-step horizon", () => {
  const {run, context, element} = harness();
  run(`state.config.client.profile = {episodeHorizon: '1500', maxEpisodeSteps: '1500'};
    state.config.client.taskProfiles = {T1: {episodeHorizon: '1500', maxEpisodeSteps: '1500'},
      T2: {episodeHorizon: '1500', maxEpisodeSteps: '1500'},
      T3: {episodeHorizon: '1500', maxEpisodeSteps: '1500'}};
    state.taskId = 'T2'; renderMotionState();`);
  assert.match(element("#motionDetail").textContent, /T2 本次执行 1500 个模型步，上限 1500 步/);
  for (const task of ["T1", "T3"]) {
    run(`state.taskId = '${task}'; renderMotionState();`);
    assert.match(element("#motionDetail").textContent, new RegExp(`${task} 本次执行 1500 个模型步，上限 1500 步`));
  }
  assert.equal(run("state.config.client.profile.episodeHorizon"), "1500");
  assert.equal(context.calls.length, 0);
});

test("saving the global form retains independent task overrides and never writes effective values back", () => {
  const {run, element} = harness();
  run(`state.taskId = 'T2'; state.config.client.profile = {episodeHorizon: '1500', maxEpisodeSteps: '1500'};
    state.config.client.taskProfiles = {T1: {episodeHorizon: '1500', maxEpisodeSteps: '1500'},
      T2: {episodeHorizon: '1500', maxEpisodeSteps: '1500'},
      T3: {episodeHorizon: '1500', maxEpisodeSteps: '1500'}};`);
  element("#episodeHorizon").value = "1500";
  element("#maxEpisodeSteps").value = "1500";
  run("const submittedConfig = configurationFromForm();");
  assert.equal(run("submittedConfig.client.profile.episodeHorizon"), "1500");
  assert.equal(run("submittedConfig.client.profile.maxEpisodeSteps"), "1500");
  assert.equal(run("submittedConfig.client.taskProfiles.T2.episodeHorizon"), "1500");
  assert.equal(run("submittedConfig.client.taskProfiles.T2.maxEpisodeSteps"), "1500");
  run("submittedConfig.client.taskProfiles.T2.episodeHorizon = '1';");
  assert.equal(run("state.config.client.taskProfiles.T2.episodeHorizon"), "1500");
});

function scoringHarness({scoreError = false, finalizeError = false} = {}) {
  const result = harness();
  const {context, run, element} = result;
  context.serverStatus = "stopped";
  run(`state.motion.state = 'idle'; state.motion.emergencyStopLatched = false;
    state.motion.controller = {available: true, homing: false, holding: false};
    state.current = {id: 'scoring-session', status: 'stopped', taskId: 'T2', rollout: 1};
    refreshSession = async () => {state.current.status = serverStatus; renderMotionState();};
    renderLayoutChoices = () => {};
    collectEvaluators = () => [{name: 'operator', scores: {executionQuality: 2}}];`);
  element("#saveScore").textContent = "保存评分并归档";
  element("#taskSuccess").value = "1";
  element("#objectiveNotes").value = "operator's actual assessment";
  context.api = async (url, options) => {
    context.calls.push({url, options});
    if (url.endsWith("/score")) {
      if (scoreError) throw new Error("评分字段无效");
      context.serverStatus = "scored";
      return {success: true, score: {objective: {subgoalProgress: 1}, humanEvaluation: {overallAverage: 2}}};
    }
    if (url.endsWith("/finalize")) {
      if (finalizeError) throw new Error("MCAP conversion still running");
      context.serverStatus = "finalized";
      return {success: true, packageIndex: {complete: true, files: [{path: "score.json"}], checks: {}}};
    }
    throw new Error(`Unexpected API ${url}`);
  };
  return result;
}

test("saving a valid score archives locally in order and enables manual next start without starting it", async () => {
  const {run, context, element} = scoringHarness();
  assert.equal(await run("saveScore()"), true);
  assert.deepEqual(context.calls.map(call => call.url), ["/api/rollouts/score", "/api/rollouts/finalize"]);
  assert.equal(context.calls[0].options.body.sessionId, "scoring-session");
  assert.equal(run("state.current.status"), "finalized");
  assert.equal(run("state.scoreOperationPending || state.finalizeOperationPending"), false);
  assert.equal(element("#startRollout").disabled, false);
  assert.equal(element("#saveScore").disabled, true);
  assert.equal(element("#saveScore").textContent, "保存评分并归档");
  assert(context.notices.some(notice => /评分已保存.*本机归档完整/.test(notice.message)));
  assert.equal(element("#objectiveNotes").value, "operator's actual assessment");
});

test("archive failure preserves the saved score and provides explicit retry without claiming next start is ready", async () => {
  const {run, context, element} = scoringHarness({finalizeError: true});
  assert.equal(await run("saveScore()"), false);
  assert.deepEqual(context.calls.map(call => call.url), ["/api/rollouts/score", "/api/rollouts/finalize"]);
  assert.equal(run("state.current.status"), "scored");
  assert.equal(element("#startRollout").disabled, true);
  assert.equal(element("#finalizePackage").disabled, false);
  assert.equal(element("#objectiveNotes").value, "operator's actual assessment");
  assert(context.notices.some(notice => notice.error && /评分已保存，归档未完成.*生成完整性清单/.test(notice.message)));
  assert(!context.notices.some(notice => /本机归档完整|可以开始下一次/.test(notice.message)));
});

test("score rejection never finalizes or changes the original stopped session", async () => {
  const {run, context, element} = scoringHarness({scoreError: true});
  assert.equal(await run("saveScore()"), false);
  assert.deepEqual(context.calls.map(call => call.url), ["/api/rollouts/score"]);
  assert.equal(run("state.current.status"), "stopped");
  assert.equal(element("#startRollout").disabled, true);
  assert.equal(element("#saveScore").disabled, false);
  assert(context.notices.some(notice => /评分未保存/.test(notice.message)));
});

test("pending score submission prevents duplicate saves, finalization and starting", async () => {
  const {run, context, element} = scoringHarness();
  const originalApi = context.api;
  let release;
  context.api = async (url, options) => {
    if (url.endsWith("/score")) await new Promise(resolve => { release = resolve; });
    return originalApi(url, options);
  };
  const first = run("saveScore()");
  await run("saveScore()");
  await run("finalizePackage()");
  await run("startRollout()");
  assert.equal(element("#saveScore").disabled, true);
  assert.equal(element("#startRollout").disabled, true);
  assert.equal(context.calls.length, 0);
  release();
  assert.equal(await first, true);
  assert.deepEqual(context.calls.map(call => call.url), ["/api/rollouts/score", "/api/rollouts/finalize"]);
});

test("a changed session after score saving is never archived by the combined action", async () => {
  const {run, context, element} = scoringHarness();
  const originalApi = context.api;
  context.api = async (url, options) => {
    const result = await originalApi(url, options);
    if (url.endsWith("/score")) run("state.current = {...state.current, id: 'different-session'};");
    return result;
  };
  assert.equal(await run("saveScore()"), false);
  assert.deepEqual(context.calls.map(call => call.url), ["/api/rollouts/score"]);
  assert.equal(run("state.current.id"), "different-session");
  assert(context.notices.some(notice => notice.error && /评分已保存.*归档未完成.*评测已改变/.test(notice.message)));
  assert.equal(element("#startRollout").disabled, true);
});

test("rendering updates a cached save-score label without a web process restart", () => {
  const {run, element} = scoringHarness();
  element("#saveScore").textContent = "保存评分";
  run("renderScoreActions()");
  assert.equal(element("#saveScore").textContent, "保存评分并归档");
});

test("Agilex interface selection updates actual argv while preserving execution and interpolation options", () => {
  const {run, context, element} = harness();
  element("#clientScript").value = "/home/agilex/bmk_infra/tools/agilex_eval_client/run.py";
  element("#clientArguments").value = '--uri {server_url} --instruction "fold the towel; do not change grip" --action-interface=joint --execute-actions --chunk-playback interpolate --chunk-interp-factor 5 --chunk-blend-steps 20';
  element("#actionInterface").value = "eef";
  run(`state.config.client.profile = {actionInterface: 'joint', actionPlayback: 'piper_interp',
    safetyThreshold: 'old joint-only description', cameraHistory: 'pi05 contract'};
    state.config.client.taskProfiles = {T2: {episodeHorizon: '1500', maxEpisodeSteps: '1500'}};`);
  element("#remotePort").value = "8849";
  element("#localPort").value = "18849";
  element("#checkpoint").value = "/checkpoints/pi05";
  run("synchronizeActionInterfaceForm(); const nextConfig = configurationFromForm();");
  const args = JSON.parse(run("JSON.stringify(nextConfig.client.arguments)"));
  assert.equal(args[args.indexOf("--action-interface") + 1], "eef");
  assert.equal(args[args.indexOf("--instruction") + 1], "fold the towel; do not change grip");
  assert(args.includes("--execute-actions"));
  assert(!args.includes("--dry-run"));
  assert.equal(args[args.indexOf("--chunk-playback") + 1], "interpolate");
  assert.equal(args[args.indexOf("--chunk-interp-factor") + 1], "5");
  assert.equal(args[args.indexOf("--chunk-blend-steps") + 1], "20");
  assert.equal(run("nextConfig.client.profile.actionInterface"), "eef");
  assert.equal(run("nextConfig.client.profile.actionPlayback"), "eef_slerp");
  assert.equal(run("nextConfig.client.profile.commandPublishFrequencyHz"), "50");
  assert.match(run("nextConfig.client.profile.actionChunkRule"), /rotation SLERP/);
  assert.match(run("nextConfig.client.profile.gripperInterpolation"), /none/);
  assert.equal(run("nextConfig.client.taskProfiles.T2.episodeHorizon"), "1500");
  assert.equal(run("nextConfig.a800.localPort"), 18849);
  assert.equal(run("nextConfig.a800.remotePort"), 8849);
  assert.equal(run("nextConfig.a800.checkpoint"), "/checkpoints/pi05");
  assert.equal(run("state.config.client.profile.actionInterface"), "joint");
  assert.equal(context.calls.length, 0);
});

test("saving synchronizes an unchanged selector too and never turns a dry-run into actions", () => {
  const {run, context, element} = harness();
  element("#clientScript").value = "/work/tools/agilex_eval_client/run.py";
  element("#actionInterface").value = "auto";
  element("#clientArguments").value = '--dry-run --action-interface joint --action-interface=eef --instruction "inspect the towel"';
  run("const autoConfig = configurationFromForm();");
  const args = JSON.parse(run("JSON.stringify(autoConfig.client.arguments)"));
  assert.equal(args.filter(item => item === "--action-interface").length, 1);
  assert.equal(args[args.indexOf("--action-interface") + 1], "auto");
  assert(args.includes("--dry-run"));
  assert(!args.includes("--execute-actions"));
  assert.equal(context.calls.length, 0);
});

test("changing back to the saved interface restores its original profile descriptions", () => {
  const {run, element} = harness();
  element("#clientScript").value = "/work/agilex_eval_client/run.py";
  element("#clientArguments").value = "--action-interface joint --execute-actions --chunk-playback interpolate";
  run(`state.config.client.profile = {actionInterface: 'joint', actionChunkRule: 'original joint rule',
    safetyThreshold: 'original joint checks', cameraHistory: 'original camera contract'};`);
  element("#actionInterface").value = "eef";
  run("synchronizeActionInterfaceForm()");
  assert.match(element("#actionChunkRule").value, /SLERP/);
  element("#actionInterface").value = "joint";
  run("synchronizeActionInterfaceForm(); const restoredConfig = configurationFromForm();");
  assert.equal(run("restoredConfig.client.profile.actionChunkRule"), "original joint rule");
  assert.equal(run("restoredConfig.client.profile.safetyThreshold"), "original joint checks");
  assert.equal(run("restoredConfig.client.profile.cameraHistory"), "original camera contract");
});

test("custom Client keeps its protocol description and exact argument string", () => {
  const {run, context, element} = harness();
  element("#clientScript").value = "/work/custom_client/run.py";
  element("#actionInterface").value = "vendor delta EE";
  element("#clientArguments").value = "--vendor-mode 'eef custom' --execute-actions";
  const before = element("#clientArguments").value;
  run("synchronizeActionInterfaceForm(); const customConfig = configurationFromForm();");
  assert.equal(element("#clientArguments").value, before);
  assert.equal(run("customConfig.client.arguments"), before);
  assert.equal(run("customConfig.client.profile.actionInterface"), "vendor delta EE");
  assert.match(element("#actionInterfaceHint").textContent, /不自动修改参数模板/);
  assert.equal(context.calls.length, 0);
});

test("argument quoting matches backend shlex and preserves literals without shell evaluation", () => {
  const {run, context} = harness();
  context.argumentCases = [
    ['--instruction', 'Fold "left" then right', '--note', "it's a towel", '--empty', ''],
    ['--path', 'a\\b\\c', '--literal', '$(not-a-command) $HOME `literal` ; #', '--message', '行一\n行二'],
    ['--instruction', 'normal text', '--uri', '{server_url}', '--action-interface', 'joint'],
  ];
  const strings = JSON.parse(run("JSON.stringify(argumentCases.map(formatClientArguments))"));
  const reparsed = JSON.parse(run("JSON.stringify(argumentCases.map(args => parseClientArguments(formatClientArguments(args))))"));
  assert.deepEqual(reparsed, context.argumentCases);
  const python = require("node:child_process").execFileSync("python3", ["-c",
    "import json,shlex,sys; print(json.dumps([shlex.split(s) for s in json.load(sys.stdin)]))"],
    {input: JSON.stringify(strings), encoding: "utf8"});
  assert.deepEqual(JSON.parse(python), context.argumentCases);
  assert.throws(() => run("parseClientArguments('--instruction \\\"unclosed')"), /引号未闭合/);
  assert.throws(() => run("replaceActionInterface('--action-interface --dry-run', 'eef')"), /缺少取值/);
});

test("the interface hint identifies a server mismatch without changing server or publishing actions", () => {
  const {run, context, element} = harness();
  element("#clientScript").value = "/work/agilex_eval_client/run.py";
  element("#actionInterface").value = "eef";
  run(`state.infrastructure = {policyServer: {health: {active: true, response: {representation: 'joint'}}}};
    renderActionInterfaceHint();`);
  assert.match(element("#actionInterfaceHint").textContent, /服务声明 joint.*所选 eef 不同/);
  element("#actionInterface").value = "auto";
  run("renderActionInterfaceHint()");
  assert(!element("#actionInterfaceHint").textContent.includes("不同"));
  assert.equal(context.calls.length, 0);
});

test("cached interface input becomes a selector and the shortcut only opens settings", () => {
  const {run, context} = harness();
  const nodes = new Map();
  function node(tagName, id, value = "") {
    const item = {tagName: tagName.toUpperCase(), id, value, children: [], textContent: "",
      replaceChildren() { this.children = []; },
      append(child) { this.children.push(child); if (child.id) nodes.set("#" + child.id, child); },
      replaceWith(child) { nodes.set("#" + child.id, child); },
      after(child) { nodes.set("#" + child.id, child); },
      scrollIntoView() { this.scrolled = true; }, focus() { this.focused = true; }};
    if (id) nodes.set("#" + id, item);
    return item;
  }
  node("input", "clientScript", "/work/agilex_eval_client/run.py");
  node("input", "actionInterface", "joint");
  node("div", "executionModeBanner");
  node("details", "advancedSettings");
  context.document.querySelector = selector => nodes.get(selector) || null;
  context.document.createElement = tag => node(tag, "");
  run("setupActionInterfaceControl()");
  const selector = nodes.get("#actionInterface");
  assert.equal(selector.tagName, "SELECT");
  assert.deepEqual(selector.children.map(child => child.value), ["joint", "eef", "auto"]);
  assert.equal(selector.value, "joint");
  assert.equal(nodes.get("#editActionInterface").textContent, "修改动作接口");
  nodes.get("#editActionInterface").onclick();
  assert.equal(nodes.get("#advancedSettings").open, true);
  assert.equal(selector.focused, true);
  assert.equal(selector.scrolled, true);
  assert.equal(context.calls.length, 0);
  assert.equal(context.confirmations.length, 0);
});
