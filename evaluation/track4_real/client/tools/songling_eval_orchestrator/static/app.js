"use strict";

const ACTION_TOKEN = document.querySelector('meta[name="eval-action-token"]').content;
const LAYOUT_PORT = document.body.dataset.layoutPort || "5052";
const ROBOT_CODE = document.body.dataset.robot || "songling";
// The current handoff evaluates the two PyRUA-Lean settings through the same
// rollout/recording flow.  The legacy baseline selector remains in the page
// for backwards compatibility, but it must not gate a PyRUA start.
const PYRUA_ONLY = true;
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const state = {
  tasks: null,
  config: null,
  layouts: [],
  layoutSignature: "",
  evaluationSets: [],
  recordings: [],
  // Songling currently starts with the button-panel task; the operator can
  // still choose T2/T3 from the task selector before beginning a rollout.
  taskId: "T1",
  rollout: 1,
  current: null,
  loadedModel: null,
  modelCatalog: null,
  evaluationGroups: [],
  modelDraft: null,
  pyruaCondition: "B",
  pyruaPlanner: "deepseek",
  modelCatalogError: "",
  modelCatalogPending: false,
  modelOperationPending: false,
  motion: null,
  lastHomeError: "",
  directStopPending: false,
  returnStopPending: false,
  startPending: false,
  startCancelled: false,
  executionInhibited: false,
  executionInhibitReason: "",
  closeUnstartedPending: false,
  reviewDeferralSupported: false,
  reviewOperationPending: false,
  scoreOperationPending: false,
  finalizeOperationPending: false,
  clientRunning: false,
  instructionDraft: null,
  instructionDraftKey: null,
  infrastructure: null,
  sessionRefreshPending: false,
  infrastructureRefreshPending: false,
  blinkTimer: null,
  elapsedTimer: null,
  subgoalEvents: new Set(),
};

function setupLivePreviews() {
  const elements = $$("[data-live-camera]");
  const visible = new Set();
  const objectUrls = new Map();
  let timer = null;
  let request = null;
  let cursor = 0;
  let pageActive = true;

  function cameraGroups() {
    const groups = new Map();
    for (const element of visible) {
      let camera = element.dataset.liveCamera;
      const cameras = state.config?.cameras;
      if (camera === "reset" && cameras?.reset && cameras.reset === cameras.front) camera = "front";
      if (!groups.has(camera)) groups.set(camera, []);
      groups.get(camera).push(element);
    }
    return Array.from(groups.entries());
  }

  function pause() {
    clearTimeout(timer);
    timer = null;
    request?.abort();
  }

  function schedule(delay = 0) {
    if (timer !== null || request || !pageActive || document.hidden || !visible.size) return;
    timer = setTimeout(refresh, delay);
  }

  async function refresh() {
    timer = null;
    if (!pageActive || document.hidden) return;
    const groups = cameraGroups();
    if (!groups.length) return;
    const [camera, images] = groups[cursor++ % groups.length];
    const started = performance.now();
    // Only the main camera is displayed; finite requests stay <= 2 fps total.
    let delay = 500;
    const controller = new AbortController();
    request = controller;
    const timeout = setTimeout(() => controller.abort(), 2500);
    try {
      const response = await fetch(`/live/${encodeURIComponent(camera)}.jpg`, {
        signal: controller.signal, cache: "no-store",
      });
      if (!response.ok) throw new Error(`Preview ${response.status}`);
      const blob = await response.blob();
      if (controller.signal.aborted || !pageActive || document.hidden) return;
      const targets = images.filter((image) => visible.has(image));
      if (!targets.length) return;
      const url = URL.createObjectURL(blob);
      const previous = objectUrls.get(camera);
      objectUrls.set(camera, url);
      for (const image of targets) image.src = url;
      if (previous) URL.revokeObjectURL(previous);
      if (camera === "front") {
        const overlay = document.querySelector("#projectionOverlay");
        if (overlay) overlay.src = `/live/front_overlay.jpg?ts=${Date.now()}`;
      }
    } catch (_) {
      // A disconnected camera/forwarding tunnel must not create a request backlog.
      delay = 1500;
    } finally {
      clearTimeout(timeout);
      request = null;
      schedule(Math.max(0, delay - (performance.now() - started)));
    }
  }

  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) visible.add(entry.target);
      else visible.delete(entry.target);
    }
    if (!visible.size) pause();
    else schedule();
  }, {threshold: 0});
  elements.forEach((element) => observer.observe(element));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
    else schedule();
  });
  window.addEventListener("pagehide", () => {
    pageActive = false;
    pause();
    for (const image of elements) image.removeAttribute("src");
    for (const url of objectUrls.values()) URL.revokeObjectURL(url);
    objectUrls.clear();
  });
  window.addEventListener("pageshow", () => { pageActive = true; schedule(); });
}

async function api(path, options = {}) {
  const init = {...options};
  init.headers = {...(options.headers || {})};
  if (init.body && typeof init.body !== "string") {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(init.body);
  }
  if (init.method && init.method !== "GET") init.headers["X-Eval-Token"] = ACTION_TOKEN;
  const response = await fetch(path, init);
  let data = {};
  try { data = await response.json(); } catch (_) { data = {}; }
  if (!response.ok) {
    const error = new Error(data.error || `${response.status} ${response.statusText}`);
    error.code = data.code;
    if (error.code === "motion_inhibited") {
      state.executionInhibited = true;
      state.executionInhibitReason = error.message;
      if (state.startPending) state.startCancelled = true;
      renderMotionState();
    }
    throw error;
  }
  return data;
}

function toast(message, error = false, duration = 5200) {
  const element = document.createElement("div");
  element.className = `toast${error ? " error" : ""}`;
  element.textContent = message;
  $("#toasts").append(element);
  setTimeout(() => element.remove(), duration);
}

function busy(button, active, text = "处理中…") {
  if (active) {
    button.dataset.previousText = button.textContent;
    button.textContent = text;
    button.disabled = true;
  } else {
    button.textContent = button.dataset.previousText || button.textContent;
    button.disabled = false;
  }
}

function prettyTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString("zh-CN", {hour12: false});
}

function currentTask() {
  return state.tasks?.tasks.find((task) => task.id === state.taskId);
}

function currentRollout() {
  return currentTask()?.rollouts.find((item) => item.rollout === state.rollout);
}

function selectedEvaluationSet() {
  return $("#evaluationSetSelect").value;
}

function setDot(element, level) {
  element.className = level || "";
}

function hasClientFlag(argumentsValue, flag) {
  if (Array.isArray(argumentsValue)) return argumentsValue.includes(flag);
  return new RegExp(`(?:^|\\s|["'])${flag}(?=$|\\s|["'])`).test(argumentsValue || "");
}

function clientDryRun(client) {
  if (hasClientFlag(client?.arguments, "--dry-run")) return true;
  if (hasClientFlag(client?.arguments, "--execute-actions")) return false;
  return /(?:^|\/)agilex_eval_client\/run\.py$/.test(client?.script || "") ? true : null;
}

function usesAgilexInterfaceSelector(script = $("#clientScript")?.value) {
  return ROBOT_CODE === "songling" && /(?:^|\/)agilex_eval_client\/run\.py$/.test(script || "");
}

// Match the quote/escape subset used by Python shlex.split(posix=True).
// This only builds argv; there is no shell evaluation or variable expansion.
function parseClientArguments(value) {
  if (Array.isArray(value)) return [...value];
  const result = [];
  let token = "", quote = null, started = false;
  const text = String(value || "");
  for (let index = 0; index < text.length; index += 1) {
    const ch = text[index];
    if (quote === "'") {
      if (ch === "'") quote = null;
      else token += ch;
    } else if (ch === "\\") {
      if (index + 1 >= text.length) throw new Error("Client 参数末尾有未完成的转义。");
      const next = text[++index];
      token += quote === '"' && !['"', "\\"].includes(next) ? `\\${next}` : next;
      started = true;
    } else if (quote === '"') {
      if (ch === '"') quote = null;
      else token += ch;
    } else if (ch === "'" || ch === '"') {
      quote = ch;
      started = true;
    } else if (/\s/.test(ch)) {
      if (started) result.push(token);
      token = "";
      started = false;
    } else {
      token += ch;
      started = true;
    }
  }
  if (quote) throw new Error("Client 参数引号未闭合。");
  if (started) result.push(token);
  return result;
}

function formatClientArguments(argumentsValue) {
  return argumentsValue.map((item) => /^[A-Za-z0-9_@%+=:,./{}-]+$/.test(item)
    ? item : "'" + item.replace(/'/g, "'\"'\"'") + "'").join(" ");
}

function replaceActionInterface(argumentsValue, mode) {
  if (!["auto", "joint", "eef"].includes(mode)) throw new Error("动作接口请选择 joint、eef 或 auto。");
  const input = parseClientArguments(argumentsValue);
  const output = [];
  let found = false;
  for (let index = 0; index < input.length; index += 1) {
    const item = input[index];
    if (item === "--action-interface" || item.startsWith("--action-interface=")) {
      if (item === "--action-interface") {
        if (!input[index + 1] || input[index + 1].startsWith("--")) {
          throw new Error("参数模板中的 --action-interface 缺少取值，请先修正。");
        }
        index += 1;
      }
      if (!found) output.push("--action-interface", mode);
      found = true;
    } else output.push(item);
  }
  if (!found) output.push("--action-interface", mode);
  return output;
}

function clientArgumentValue(argumentsValue, name, fallback) {
  let value = fallback;
  for (let index = 0; index < argumentsValue.length; index += 1) {
    const item = argumentsValue[index];
    if (item === name) value = argumentsValue[index + 1];
    else if (item.startsWith(`${name}=`)) value = item.slice(name.length + 1);
  }
  return value;
}

function interfaceProfile(mode, argumentsValue) {
  const playback = clientArgumentValue(argumentsValue, "--chunk-playback", "auto");
  const factor = clientArgumentValue(argumentsValue, "--chunk-interp-factor", "5");
  const blend = clientArgumentValue(argumentsValue, "--chunk-blend-steps", "20");
  const initialBlend = clientArgumentValue(argumentsValue, "--chunk-initial-blend-steps", blend);
  const executionSteps = clientArgumentValue(argumentsValue, "--chunk-execution-steps", "full");
  const frequency = Number(clientArgumentValue(argumentsValue, "--control-frequency", "10"));
  const timeScale = Number(clientArgumentValue(argumentsValue, "--playback-time-scale", "1"));
  const interpolation = playback === "interpolate";
  const waypoints = playback === "waypoints";
  const eefJointIK = mode === "eef" && clientArgumentValue(argumentsValue, "--eef-command-mode", "native") === "joint-ik";
  const description = waypoints
    ? (eefJointIK ? "EE targets -> bounded Piper IK -> original joint targets; no software interpolation" : "original model targets; no software interpolation")
    : eefJointIK ? "EE targets -> bounded Piper IK -> joint interpolation (target corrections recorded)" : mode === "eef" ? "EE xyz linear + rotation SLERP" : mode === "joint" ? "joint linear" : "server-declared joint or EE";
  return {
    actionInterface: mode,
    actionPlayback: waypoints ? (eefJointIK ? "eef_joint_ik_waypoints" : mode === "eef" ? "eef_waypoints" : "joint_waypoints")
      : interpolation ? (eefJointIK ? "eef_joint_ik_piper_interp" : mode === "eef" ? "eef_slerp" : mode === "joint" ? "piper_interp" : "auto_interp") : playback,
    actionChunkRule: interpolation
      ? `${description}; ${executionSteps === "full" ? "execute full chunk" : `execute first ${executionSteps} model steps then reobserve/replan`}; local interpolation x${factor}, initial boundary ${initialBlend}, later boundary ${blend} substeps; gripper stays stepwise; requires matching server chunk protocol`
      : `${description}; ${waypoints ? `execute ${executionSteps === "full" ? "full chunk" : `first ${executionSteps} model steps`}; no initial or boundary blending` : playback === "step" ? "single-step playback" : "playback selected by server chunk capability"}; gripper not interpolated`,
    interpolationFactor: interpolation ? String(factor) : playback === "step" || waypoints ? "1" : "server-dependent",
    boundaryBlendSubsteps: interpolation ? String(blend) : playback === "step" || waypoints ? "0" : "server-dependent",
    initialBoundaryBlendSubsteps: interpolation ? String(initialBlend) : "0",
    chunkExecutionSteps: interpolation || waypoints ? String(executionSteps) : "server-dependent",
    commandPublishFrequencyHz: playback === "auto" ? "server-dependent"
      : Number.isFinite(frequency) && Number.isFinite(Number(factor))
        ? String(frequency * (interpolation ? Number(factor) / timeScale : waypoints ? 1 / timeScale : 1)) : "client-argument-dependent",
    playbackTimeScale: String(timeScale),
    gripperInterpolation: "none; zero-order hold until original model waypoints",
    safetyThreshold: eefJointIK
      ? "Piper bounded IK; measured FK/frame check; correction cap 5mm / 3deg; original EE targets and correction residuals recorded; driver enable/fault checks before every joint publish"
      : mode === "eef"
      ? "Finite EEF20; absolute xyz metres, rot6d, normalized gripper converted to metres; driver enable/fault checks before every publish; interpolation does not prove target reachability"
      : mode === "joint"
        ? "Finite joint14; radians and gripper metres; server physical bounds and driver enable/fault checks before every publish"
        : "Client validates the server-declared joint/EE contract and driver enable/fault feedback before publishing",
    cameraHistory: "single current RGB frame per view; selected server observation contract",
  };
}

function renderActionInterfaceHint() {
  const hint = $("#actionInterfaceHint");
  if (!hint) return;
  if (catalogManagedClient()) {
    hint.textContent = "已由当前模型自动匹配。更换 Baseline 和 Checkpoint 后，点击“加载 / 切换并连接”同步更新。";
    return;
  }
  if (!usesAgilexInterfaceSelector()) {
    hint.textContent = "自定义 Client：此项记录协议说明，不自动修改参数模板。";
    return;
  }
  const mode = $("#actionInterface").value;
  const health = state.infrastructure?.policyServer?.health;
  const representation = health?.active ? health.response?.representation : null;
  hint.textContent = "选择后会同步参数模板中的 --action-interface；保存后下次评测生效。";
  if (representation && mode !== "auto" && mode !== representation) {
    hint.textContent += ` 当前连接服务声明 ${representation}，与所选 ${mode} 不同；请同时改为对应的服务地址并重新检查连接。`;
  } else if (representation) hint.textContent += ` 当前连接服务声明 ${representation}。`;
}

function synchronizeActionInterfaceForm() {
  if (usesAgilexInterfaceSelector()) {
    const mode = $("#actionInterface").value.trim();
    const argumentsValue = replaceActionInterface($("#clientArguments").value, mode);
    $("#clientArguments").value = formatClientArguments(argumentsValue);
    if (mode !== state.config?.client?.profile?.actionInterface) {
      const profile = interfaceProfile(mode, argumentsValue);
      for (const key of ["actionChunkRule", "safetyThreshold", "cameraHistory"]) $("#" + key).value = profile[key];
    } else {
      for (const key of ["actionChunkRule", "safetyThreshold", "cameraHistory"]) {
        $("#" + key).value = state.config?.client?.profile?.[key] || "";
      }
    }
  }
  renderActionInterfaceHint();
}

function setupActionInterfaceControl() {
  const old = $("#actionInterface");
  const owned = usesAgilexInterfaceSelector();
  // Also upgrade an input from an already cached Flask template.
  if (old?.tagName && typeof document.createElement === "function") {
    const desiredTag = owned ? "SELECT" : "INPUT";
    let control = old;
    if (old.tagName !== desiredTag) {
      control = document.createElement(desiredTag.toLowerCase());
      control.id = "actionInterface";
      old.replaceWith(control);
    }
    if (owned) {
      control.replaceChildren();
      for (const [value, label] of [["joint", "joint · 关节控制"], ["eef", "eef · 末端位姿控制"], ["auto", "auto · 按服务声明选择"]]) {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = label;
        control.append(option);
      }
    }
    control.value = old.value || state.config?.client?.profile?.actionInterface || "auto";
    if (!$("#actionInterfaceHint")) {
      const hint = document.createElement("small");
      hint.id = "actionInterfaceHint";
      control.after(hint);
    }
    if (!$("#editActionInterface")) {
      const button = document.createElement("button");
      button.id = "editActionInterface";
      button.type = "button";
      button.textContent = "修改动作接口";
      button.onclick = () => {
        $("#advancedSettings").open = true;
        $("#actionInterface").scrollIntoView({behavior: "smooth", block: "center"});
        $("#actionInterface").focus();
      };
      $("#executionModeBanner").append(button);
    }
  }
  $("#actionInterface").onchange = () => {
    if (catalogManagedClient()) return;
    try { synchronizeActionInterfaceForm(); }
    catch (error) { toast(error.message, true, 9000); }
  };
  renderActionInterfaceHint();
  renderManagedClientFields();
}

function sessionDryRun(data) {
  if (data.current && "clientDryRun" in data.current) return data.current.clientDryRun;
  if (data.client?.command?.length) {
    const command = data.client.command;
    const script = command.find((item) => /(?:^|\/)agilex_eval_client\/run\.py$/.test(item));
    return clientDryRun({arguments: command, script});
  }
  return null;
}

function renderExecutionMode() {
  const dryRun = clientDryRun(state.config?.client);
  const title = dryRun === true
    ? "当前为 Dry-run · 机械臂不会动作"
    : (dryRun === false ? "当前为动作执行模式" : "Client 执行模式待核对");
  const detail = dryRun === true
    ? "Client 会请求模型推理并录制数据，但不发布机械臂动作。Agilex Client 默认 Dry-run；用于检查链路，不能据此评估任务执行效果。"
    : (dryRun === false
      ? "Client 已配置 --execute-actions；执行时会按现有动作接口和检查发布机械臂指令。"
      : "当前自定义 Client 未声明 --dry-run 或 --execute-actions，无法从配置判断它是否发布机械臂动作。");
  $("#executionModeBanner").className = `execution-mode${dryRun !== false ? " dry-run" : ""}`;
  $("#executionModeTitle").textContent = title;
  $("#executionModeDetail").textContent = detail;
  $("#clientModeSummary").textContent = `${title}。${detail}`;
  $("#startRollout").textContent = dryRun === true
    ? "启动一次 Dry-run 并录制"
    : "启动一次 Client 并录制";
}

function motionBusy(motion = state.motion) {
  return ["preparing_home", "returning_home", "stopping"].includes(motion?.state)
    || Boolean(motion?.stopInProgress);
}

function controllerUnavailable(motion = state.motion) {
  return motion?.controller?.available === false;
}

function controllerFailureReason(motion = state.motion) {
  return motion?.controller?.message || motion?.controller?.error || "机械臂反馈或指令连接尚未就绪";
}

function motionInhibited(motion = state.motion) {
  if (motion?.inhibited === true) {
    // Incident inhibition remains visible for this page even if an older
    // status response arrives later. It never resumes execution automatically.
    state.executionInhibited = true;
    state.executionInhibitReason = motion.inhibitReason || motion.inhibitionReason
      || motion.inhibitedReason || motion.inhibition?.reason
      || "现场报告机械臂下坠，评测动作已暂停，等待检查和验证。";
  }
  if (state.executionInhibited && state.startPending) state.startCancelled = true;
  return state.executionInhibited;
}

function canRecoverBeforeStart() {
  const motion = state.motion;
  return Boolean(!motionInhibited(motion) && !controllerUnavailable(motion) && motion?.emergencyStopLatched
    && (!state.current || state.current.status === "finalized")
    && motion.available && taskHomeConfigured() && motion.enabled
    && motion.stopModes?.includes("return_home") && !motionBusy(motion)
    && !state.returnStopPending && !state.directStopPending
    && clientDryRun(state.config?.client) === false);
}

function taskHomePose() {
  const current = state.current;
  if (current && current.status !== "finalized" && Object.prototype.hasOwnProperty.call(current, "homePose")) {
    return current.homePose;
  }
  const settings = state.config?.armMotion || {};
  const homes = settings.homePoseByTask;
  if (homes && Object.keys(homes).length) return homes[state.taskId] || null;
  return settings.homePose || null;
}

function taskHomeConfigured() {
  const homes = state.config?.armMotion?.homePoseByTask;
  if (homes && Object.keys(homes).length) return Boolean(taskHomePose());
  return Boolean(taskHomePose() || state.motion?.configured);
}

function sessionStartBlockReason(current = state.current) {
  if (!current || current.status === "finalized") return "";
  if (current.status === "scored") {
    return "上次评分已保存，请点击下方“生成完整性清单”完成本机归档后再开始下一次。";
  }
  if (current.status === "stopped") {
    return state.reviewDeferralSupported
      ? "上次评测已停止，尚未评分归档；可点击下方“暂存待评分”保留记录并准备下一次，或先完成评分和归档。"
      : "上次评测已停止，尚未评分归档；请保存评分，再点击“生成完整性清单”。";
  }
  if (current.status === "finalizing") return "上次评测正在生成完整性清单，请等待本机归档完成。";
  if (["preparing", "running", "stopping"].includes(current.status)) {
    return "当前评测仍在执行或收尾，请等待 Client、录制和复位结束。";
  }
  return "上次评测记录尚未归档，请先处理下方当前记录及错误信息。";
}

function taskHorizonSummary() {
  const profile = state.config?.client?.profile || {};
  const override = state.config?.client?.taskProfiles?.[state.taskId] || {};
  const effective = {...profile, ...override};
  if (!effective.episodeHorizon || !effective.maxEpisodeSteps) return "";
  const source = Object.keys(override).length
    ? `使用 ${state.taskId} 任务覆盖；配置表单仍显示全局默认值`
    : "使用全局默认值";
  return `${state.taskId} 本次执行 ${effective.episodeHorizon} 个模型步，上限 ${effective.maxEpisodeSteps} 步（${source}）；可提前手动停止。`;
}

function renderMotionState(data = {}) {
  if (data.motion) state.motion = data.motion;
  const motion = state.motion;
  if (motion?.error) state.lastHomeError = motion.error;
  const feedbackUnavailable = controllerUnavailable(motion);
  const feedbackError = controllerFailureReason(motion);
  const current = state.current;
  const busyMotion = motionBusy(motion) || state.returnStopPending || state.reviewOperationPending
    || state.scoreOperationPending || state.finalizeOperationPending;
  const hasStopModes = ["direct", "return_home"].every((mode) => motion?.stopModes?.includes(mode));
  const inhibited = motionInhibited(motion);
  const recoverBeforeStart = canRecoverBeforeStart();
  const labels = {
    idle: "机械臂控制空闲",
    preparing_home: "正在前往初始位 · 尚未开始正式录制",
    returning_home: "评测录制已停止 · 正在复位",
    stopping: "正在终止 Client 和录制",
    emergency_stopped: "软件停止已锁存",
    home_failed: "复位未完成",
  };
  const stopPhaseLabels = {
    closing_recording: "Client 已停止 · 正在关闭录制",
    returning_home: "评测录制已停止 · 正在复位",
    computing_metrics: "正在整理评测指标",
  };
  $("#motionState").textContent = inhibited ? "复位检查中 · 动作控制暂时禁用" : motion
    ? ((current?.status === "stopping" && !motion.error && !motion.emergencyStopLatched
      && stopPhaseLabels[current.stopPhase]) || labels[motion.state] || motion.state || "机械臂状态待核对")
    : "尚未取得机械臂控制状态";
  let detail;
  if (inhibited) {
    detail = state.executionInhibitReason;
  } else if (feedbackUnavailable) {
    detail = `当前机械臂反馈不可用：${feedbackError}。`
      + (state.lastHomeError ? `上次归位失败：${state.lastHomeError}。` : "");
  } else if (recoverBeforeStart) {
    detail = (state.lastHomeError ? `上次归位失败：${state.lastHomeError}。` : "")
      + "软件停止锁存仍在；点击“恢复归位并启动评测”会先清除软件锁存并归位，到位后才启动录制和 Client。";
  } else if (motion?.error) {
    detail = `操作未确认完成：${motion.error}。请核对机械臂，紧急危险使用实体急停。`;
  } else if (state.lastHomeError) {
    detail = `上次归位失败：${state.lastHomeError}。当前反馈已恢复；重新归位确认成功前保留该故障记录。`;
  } else if (motion?.emergencyStopLatched) {
    detail = "后续动作已锁定；处理现场异常后，可点击“复位后停止”恢复到训练初始位。";
  } else if (motion?.available === false || !hasStopModes) {
    detail = "正在等待支持两种停止方式的服务。";
  } else if (!taskHomeConfigured()) {
    detail = `尚未配置 ${state.taskId} 的训练初始位；不会复用其他任务的初始位。`;
  } else if (current?.status === "stopping") {
    detail = current.stopPhase === "returning_home"
      ? "录制文件已确认关闭，正在复位；复位过程不进入评测数据。"
      : current.stopPhase === "computing_metrics"
      ? "正在整理已录制的数据和实测指标，完成后即可评分。"
      : "停止请求已受理，正在等待录制文件关闭；复位会在关闭确认后开始。";
  } else if (motion.enabled) {
    detail = clientDryRun(state.config?.client) === true
      ? "当前为 Dry-run，不执行自动复位；真实评测使用训练数据初始帧平均姿态。"
      : (motion.beforeRollout
        ? "开始前先到训练初始位，再录制并运行 Client；"
        : "开始前不自动复位；")
        + (motion.afterRollout ? "自然结束时先停止录制，再复位。" : "自然结束后只停止录制。");
  } else {
    detail = "初始位已加载，自动复位未启用。";
  }
  if (motion?.controller?.holding) {
    detail += motion.controller.holdingAtTarget === false
      ? " 后台仍在重复保持目标，但当前反馈未到目标。"
      : " 后台持续保持目标；关闭浏览器不会结束保持。";
  }
  if (motion?.controller?.holdingError) {
    detail += ` 后台保持发布异常：${motion.controller.holdingError}。`;
  }
  if (feedbackUnavailable && /arm_status:\s*4\b/.test(String(feedbackError))) {
    detail += " Piper 状态 4 表示控制器报告目标关节角超限；EE 目标也可能在逆解后越界。放宽 Client 步数、速度或跟踪阈值不能消除此故障。";
  }
  const sessionBlockReason = sessionStartBlockReason(current);
  if (sessionBlockReason) detail += ` 下一次启动暂不可用：${sessionBlockReason}`;
  const horizonSummary = taskHorizonSummary();
  if (horizonSummary) detail += ` ${horizonSummary}`;
  $("#motionDetail").textContent = detail;
  if (inhibited) {
    $("#executionModeTitle").textContent = "当前为查看模式 · 暂不启动或复位";
    $("#executionModeDetail").textContent = state.executionInhibitReason;
    $("#clientModeSummary").textContent = state.executionInhibitReason;
    $$('#startAllServices, [data-service="robot_arm"]').forEach((button) => {
      button.disabled = true;
      button.title = state.executionInhibitReason;
    });
  }
  $("#motionStatus").className = `motion-status${inhibited || feedbackUnavailable || motion?.emergencyStopLatched || state.lastHomeError ? " stopped" : ""}`;
  const pose = taskHomePose();
  const episodeCount = pose?.episodeCount ?? pose?.sampleCount;
  $("#homePoseSource").textContent = ["training_first_frame_mean", "training_episode_initial_mean"].includes(pose?.source)
    ? `初始位：${Number.isInteger(episodeCount) && episodeCount > 0 ? `${episodeCount} 条` : ""}训练轨迹首帧的平均姿态${pose.taskId ? ` · ${pose.taskId}` : ""}`
    : `初始位来源：等待 ${state.taskId} 训练数据初始帧均值`;
  $("#recordingBoundary").textContent = "直接停止：立即结束 Client 和录制，不复位。复位后停止：先结束 Client 和录制，再复位；复位过程不进入评测数据。";
  $("#recordingCutoff").textContent = current?.recordingStopRequestedAt
    ? prettyTime(current.recordingStopRequestedAt) : "—";
  $("#recordingClosedAt").textContent = current?.recordingClosedConfirmedAt || current?.recordingCutoffAt
    ? prettyTime(current.recordingClosedConfirmedAt || current.recordingCutoffAt) : "—";
  $("#emergencyStop").disabled = state.directStopPending || !hasStopModes;
  $("#stopRollout").disabled = inhibited || feedbackUnavailable || !hasStopModes || !motion?.available || !taskHomeConfigured()
    || busyMotion || state.directStopPending || state.startPending
    || ["preparing", "stopping", "recovery_required", "finalizing"].includes(current?.status);
  $("#stopRollout").textContent = current?.status === "stopping"
    ? `${stopPhaseLabels[current.stopPhase] || "停止处理中"}…`
    : (motion?.state === "returning_home" ? "正在复位…" : state.returnStopPending ? "提交停止请求…" : "复位后停止");
  $("#stopRollout").title = inhibited ? state.executionInhibitReason
    : (feedbackUnavailable ? feedbackError : (state.startPending ? "启动中，如需中断请使用“直接停止”" : ""));
  const sessionBlocksStart = Boolean(current && current.status !== "finalized");
  const homeMissing = Boolean(motion?.enabled && !taskHomeConfigured() && clientDryRun(state.config?.client) !== true);
  $("#startRollout").disabled = inhibited || feedbackUnavailable || sessionBlocksStart || busyMotion || state.directStopPending || state.startPending
    || Boolean(motion?.emergencyStopLatched && !recoverBeforeStart) || homeMissing;
  $("#startRollout").title = inhibited ? state.executionInhibitReason : feedbackUnavailable ? feedbackError : recoverBeforeStart
    ? "软件停止锁存仍在；确认后先恢复归位，到位后才开始评测"
    : (sessionBlocksStart ? sessionBlockReason
      : (homeMissing ? "等待加载训练数据初始帧平均姿态"
        : (motion?.emergencyStopLatched ? "软件停止锁存仍在，归位条件尚不满足" : "")));
  if (!state.startPending) {
    $("#startRollout").textContent = inhibited ? "评测已暂停"
      : feedbackUnavailable ? "等待机械臂反馈恢复"
      : recoverBeforeStart
      ? "恢复归位并启动评测"
      : homeMissing
      ? "等待训练初始位"
      : (clientDryRun(state.config?.client) === true ? "启动一次 Dry-run 并录制" : "启动一次 Client 并录制");
  }
  if (state.modelOperationPending) {
    $("#startRollout").disabled = true;
    $("#startRollout").title = "策略服务正在切换，请等待连接与身份核验。";
  }
  const modelBlockReason = baselineRolloutBlockReason();
  if (modelBlockReason) {
    $("#startRollout").disabled = true;
    $("#startRollout").title = modelBlockReason;
    $("#motionDetail").textContent += ` ${modelBlockReason}`;
  }
  renderBaselineControls();
}

async function directStop() {
  if (state.directStopPending) return;
  if (state.startPending) state.startCancelled = true;
  state.directStopPending = true;
  state.motion = {...(state.motion || {}), state: "stopping"};
  renderMotionState();
  try {
    // A direct stop remains global so stale pages can stop an active client or
    // an in-progress reset. No confirmation delays the stop request.
    const response = await api("/api/rollouts/stop", {method: "POST", body: {mode: "direct", background: true}});
    updateSessionView(response);
    toast(response.motion?.error
      ? `直接停止未确认完成：${response.motion.error}。紧急危险请使用实体急停。`
      : "直接停止已提交：Client 与录制停止，不执行复位。", Boolean(response.motion?.error), 9000);
  } catch (error) {
    state.motion = {...(state.motion || {}), error: error.message};
    toast(`直接停止请求失败：${error.message}。请立即核对机械臂，紧急危险使用实体急停。`, true, 12000);
  } finally {
    state.directStopPending = false;
    renderMotionState();
    await refreshSession(false);
  }
}

function renderLoadedModel() {
  const model = state.loadedModel;
  if (ROBOT_CODE === "songling") {
    if (PYRUA_ONLY) {
      const condition = state.pyruaCondition || "B";
      $("#loadedModel").textContent = `PyRUA-Lean ${condition}${condition === "C" ? " v7" : ""}`;
      $("#loadedModelDetail").textContent = condition === "C"
        ? "C v7：DeepSeek + LingBot-VA 50K forecast；动作通过 Agilex bridge 进入 Piper IK。"
        : "B：DeepSeek，无 ACWM；动作通过 Agilex bridge 进入 Piper IK。";
      renderBaselineControls();
      return;
    }
    const live = state.infrastructure?.policyServer?.health;
    const verified = model?.checkpointIdentityVerified && live?.active !== false;
    const responding = live?.active === true;
    $("#loadedModel").textContent = verified
      ? [model.name || model.modelName, model.checkpoint].filter(Boolean).join(" · ")
      : responding ? "策略服务已响应 / 身份待核验" : "策略服务尚未连接 / 身份待核验";
    $("#loadedModelDetail").textContent = verified
      ? "本次评测将记录服务实际加载的 Checkpoint；动作接口由模型配置匹配。"
      : responding
      ? `服务已返回 handshake：${live.response?.checkpoint || model?.checkpoint || "checkpoint 未回报"}；如需确认身份，请在系统准备中重新加载。`
      : "在系统准备中选择模型与 Checkpoint，再点击“加载 / 切换并连接”。";
    if (verified && state.taskId === "T1") {
      const nativeHistory = live?.response?.observation_history;
      $("#loadedModelDetail").textContent += nativeHistory
        ? " T1 逐色推理；模型仍使用原生短历史窗口，不等于完整灯序列记忆。"
        : " T1 逐色推理；当前模型为单帧输入，多次推理不等于跨颜色记忆。";
    }
    renderBaselineControls();
    return;
  }
  $("#loadedModel").textContent = model?.checkpoint || state.config?.a800?.checkpoint || "尚未配置 Checkpoint";
  $("#loadedModelDetail").textContent = model?.checkpointIdentityVerified
    ? "已关联本工具管理的策略服务；每次评测自动记录此 Checkpoint。"
    : "显示配置的 Checkpoint；服务身份尚未确认，请核对策略服务状态。";
}

function catalogManagedClient() {
  return ROBOT_CODE === "songling" && Boolean(state.config?.a800?.modelId
    || state.modelCatalog?.selected?.modelId);
}

function renderManagedClientFields() {
  const managed = catalogManagedClient();
  for (const id of ["actionInterface", "clientArguments", "clientScript", "clientWorkdir",
    "clientPython", "cameraHistory", "controlFrequencyHz", "actionChunkRule", "safetyThreshold"]) {
    const field = $("#" + id);
    if (!field) continue;
    field.disabled = managed;
    field.title = managed ? "由模型选择自动配置" : "";
  }
  const edit = $("#editActionInterface");
  if (edit) {
    edit.textContent = managed ? "选择模型" : "修改动作接口";
    edit.onclick = () => {
      if (managed) $("#baselinePanel")?.scrollIntoView({behavior: "smooth", block: "center"});
      else {
        $("#advancedSettings").open = true;
        $("#actionInterface")?.scrollIntoView({behavior: "smooth", block: "center"});
        $("#actionInterface")?.focus();
      }
    };
  }
}

function selectedBaseline() {
  return state.modelCatalog?.models?.find((model) => model.id === state.modelDraft?.modelId) || null;
}

function selectedBaselineCheckpoint() {
  return selectedBaseline()?.checkpoints?.find((checkpoint) => checkpoint.id === state.modelDraft?.checkpointId) || null;
}

function baselineSwitchBlockReason() {
  if (state.modelOperationPending) return "正在处理策略服务请求，请等待服务状态更新。";
  if (state.startPending || state.clientRunning || motionBusy() || state.directStopPending || state.returnStopPending) {
    return "Client 或机械臂操作尚未结束，暂时不能切换模型。";
  }
  if (state.current && state.current.status !== "finalized") return sessionStartBlockReason();
  const dcs = state.infrastructure?.collectionServer?.status;
  if (dcs?.is_collecting) return "录制尚未结束，暂时不能切换模型。";
  if (dcs?.is_converting || dcs?.mcap_queue?.current_task || Number(dcs?.mcap_queue?.queue_size || 0) > 0) {
    return "录制数据正在转换，完成后可以切换模型。";
  }
  return "";
}

function baselineDraftMatchesSelection() {
  const selected = state.modelCatalog?.selected;
  return Boolean(selected && selected.modelId === state.modelDraft?.modelId
    && selected.checkpointId === state.modelDraft?.checkpointId);
}

function baselineRolloutBlockReason() {
  if (PYRUA_ONLY || state.pyruaCondition === "B" || state.pyruaCondition === "C") return "";
  if (ROBOT_CODE !== "songling" || !state.modelCatalog || !state.modelDraft?.modelId) return "";
  const checkpoint = selectedBaselineCheckpoint();
  const model = selectedBaseline();
  if (state.modelOperationPending) return "模型正在切换，请等待连接与身份核验。";
  if (!baselineDraftMatchesSelection()
    || state.config?.a800?.modelId !== state.modelDraft.modelId
    || state.config?.a800?.checkpointId !== state.modelDraft.checkpointId
    || (state.loadedModel?.checkpointIdentityVerified
      && state.loadedModel.checkpoint !== checkpoint?.path)) {
    return `待加载：${model?.name || state.modelDraft.modelId}。请先点击“加载 / 切换并连接”，当前评测仍使用已连接的模型。`;
  }
  return "";
}

function defaultCheckpoint(model) {
  const available = (model?.checkpoints || []).filter((checkpoint) => checkpoint.available !== false);
  return available.find((checkpoint) => checkpoint.recommended) || available[0] || null;
}

function baselineCheckpointLabel(checkpoint) {
  const label = checkpoint.label || checkpoint.id;
  const parts = [label];
  if (checkpoint.status === "intermediate" && !/中间权重/.test(label)) parts.push("中间权重");
  if (checkpoint.recommended && !/推荐/.test(label)) parts.push("推荐");
  if (checkpoint.available === false) parts.push("不可用");
  return parts.join(" · ");
}

function setBaselineDraft(modelId, checkpointId) {
  const model = state.modelCatalog?.models?.find((item) => item.id === modelId);
  const checkpoint = model?.checkpoints?.find((item) => item.id === checkpointId)
    || defaultCheckpoint(model);
  state.modelDraft = {modelId: model?.id || "", checkpointId: checkpoint?.id || ""};
}

function renderBaselineChoices() {
  if (ROBOT_CODE !== "songling" || !state.modelCatalog || !$("#baselineModel")) return;
  const modelSelect = $("#baselineModel"), checkpointSelect = $("#baselineCheckpoint");
  modelSelect.replaceChildren();
  for (const model of state.modelCatalog.models || []) {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = model.name || model.id;
    modelSelect.append(option);
  }
  modelSelect.value = state.modelDraft?.modelId || "";
  checkpointSelect.replaceChildren();
  const model = selectedBaseline();
  for (const checkpoint of model?.checkpoints || []) {
    const option = document.createElement("option");
    option.value = checkpoint.id;
    option.textContent = baselineCheckpointLabel(checkpoint);
    option.disabled = checkpoint.available === false;
    checkpointSelect.append(option);
  }
  if (!model?.checkpoints?.length) {
    const option = document.createElement("option");
    option.value = ""; option.textContent = "暂无可用 Checkpoint，请刷新列表";
    checkpointSelect.append(option);
  }
  checkpointSelect.value = state.modelDraft?.checkpointId || "";
  renderBaselineControls();
}

function renderBaselineControls() {
  if (ROBOT_CODE !== "songling" || !$("#baselinePanel")) return;
  if (PYRUA_ONLY) {
    const panel = $("#baselinePanel");
    panel.querySelectorAll(".baseline-selectors, .baseline-contract, .baseline-actions, .baseline-details:not(.evaluation-groups-panel), #baselineValidationNote, #baselineSelectionState, #baselineCatalogStatus").forEach((node) => { node.hidden = true; });
    $("#pyruaChoice").hidden = false;
    $("#pyruaBSelect").className = state.pyruaCondition === "B" ? "primary compact-action" : "ghost compact-action";
    $("#pyruaCSelect").className = state.pyruaCondition === "C" ? "primary compact-action" : "ghost compact-action";
    $("#baselineServerBadge").textContent = "PyRUA bridge · B / C v7";
    $("#baselineServerBadge").className = "badge";
    $("#baselineLoadedName").textContent = `PyRUA-Lean ${state.pyruaCondition}${state.pyruaCondition === "C" ? " v7" : ""}`;
    $("#baselineLoadedCheckpoint").textContent = state.pyruaCondition === "C"
      ? "C：DeepSeek + LingBot-VA 50K · forecast v7"
      : "B：DeepSeek · 无 ACWM";
    return;
  }
  const catalog = state.modelCatalog;
  const model = selectedBaseline(), checkpoint = selectedBaselineCheckpoint();
  const blockReason = baselineSwitchBlockReason();
  const policy = state.infrastructure?.policyServer;
  const verified = Boolean(state.loadedModel?.checkpointIdentityVerified && policy?.health?.active !== false);
  const responding = policy?.health?.active === true;
  const running = policy?.process?.running === true;
  const identityMismatch = policy?.health?.identityMismatch === true;
  const badge = $("#baselineServerBadge");
  badge.textContent = identityMismatch ? "模型 / 协议不匹配" : verified ? "已连接 · 身份已核验"
    : responding ? "已响应 · 身份待核验" : running ? "模型加载中 / 待核验" : "未连接";
  badge.className = `badge ${identityMismatch ? "bad" : verified ? "" : responding || running ? "warning" : "neutral"}`;
  $("#baselineLoadedName").textContent = verified
    ? state.loadedModel.name || state.loadedModel.modelName || "策略服务已连接"
    : identityMismatch ? "服务与所选模型不一致" : responding ? "策略服务已响应" : running ? "等待模型加载与身份核验" : "尚未连接策略服务";
  $("#baselineLoadedCheckpoint").textContent = verified ? state.loadedModel.checkpoint || "—"
    : responding ? policy.health.response?.checkpoint || state.loadedModel?.checkpoint || "checkpoint 待核对"
    : policy?.health?.error || "选择模型和 Checkpoint 后点击加载";
  const mode = model?.actionInterface;
  $("#baselineInterface").textContent = mode === "eef" ? "EE · 末端位姿" : mode === "joint" ? "Joint · 关节目标" : "自动适配动作接口";
  $("#baselineCompatibility").textContent = mode === "eef"
    ? model?.chunkPlayback === "waypoints"
      ? "临时关闭软件插值：EE 目标经 Piper IK 后按原始 10 Hz 逐点执行，倍率 1；首次及跨 chunk 均不插值。"
      : "自动使用 EE 观测与末端目标，经 Piper IK 转为关节插值；夹爪不插值。"
    : mode === "joint" ? "自动使用关节观测与关节目标，配置模型对应的插值与图像预处理；夹爪不插值。"
    : "选择模型后，自动匹配 Client 的动作接口、图像预处理与插值配置。";
  $("#baselineValidationNote").textContent = checkpoint?.validationNote || checkpoint?.validation
    || model?.validationNote || model?.validation || model?.description || "";
  $("#baselineSelectedPath").textContent = checkpoint?.path || "—";
  $("#baselineSelectionState").textContent = blockReason
    || (model && checkpoint
      ? `${baselineDraftMatchesSelection() ? "当前配置" : "待加载"}：${model.name || model.id} · ${checkpoint.label || checkpoint.id}。${baselineDraftMatchesSelection() ? "点击加载后连接服务。" : "选择尚未生效，点击加载后切换。"}`
      : "选择不会立即切换；点击“加载 / 切换并连接”后生效。");
  $("#baselineSelectionState").className = `baseline-note${blockReason ? " warning" : ""}`;
  const catalogError = state.modelCatalogError || catalog?.refreshError || "";
  const stale = catalog?.stale === true;
  $("#baselineCatalogStatus").textContent = state.modelCatalogPending
    ? "正在查询远端 Checkpoint…"
    : catalogError ? `远端列表暂未刷新：${catalogError}${catalog ? "。当前显示缓存列表，加载前会再次检查。" : ""}`
    : stale ? "当前显示已记录的 Checkpoint 列表；远端是否可用将在刷新或加载时核对。"
    : catalog ? `${catalog.models?.length || 0} 个模型 · 选择 Checkpoint 即可，无需填写路径。` : "模型列表尚未读取，请刷新。";
  $("#baselineCatalogStatus").className = `baseline-note${catalogError || stale ? " warning" : ""}`;
  $("#baselineModel").disabled = !catalog?.models?.length || state.modelOperationPending || state.modelCatalogPending;
  $("#baselineCheckpoint").disabled = !model?.checkpoints?.length || state.modelOperationPending || state.modelCatalogPending;
  $("#startA800").disabled = Boolean(blockReason || !model || !checkpoint || checkpoint.available === false || state.modelCatalogPending);
  $("#startA800").textContent = state.modelOperationPending ? "服务处理中…" : "加载 / 切换并连接";
  $("#startA800").title = blockReason;
  $("#refreshModels").disabled = state.modelCatalogPending || state.modelOperationPending;
  $("#stopA800").disabled = Boolean(blockReason);
  $("#stopA800").title = blockReason;
  renderManagedClientFields();
}

function renderEvaluationGroups() {
  const container = $("#evaluationGroups");
  if (!container) return;
  container.replaceChildren();
  const groups = PYRUA_ONLY
    ? (state.evaluationGroups || []).filter((group) => group.id === "pyrua_lean_bc")
    : (state.evaluationGroups || []);
  for (const group of groups) {
    const article = document.createElement("article");
    article.className = "evaluation-group";
    const title = document.createElement("strong"); title.textContent = group.name;
    const badge = document.createElement("span"); badge.className = `badge ${group.status === "ready" ? "" : "warning"}`;
    badge.textContent = group.status === "ready" ? "可评测" : "微调中";
    const head = document.createElement("div"); head.className = "evaluation-group-head"; head.append(title, badge); article.append(head);
    const description = document.createElement("p"); description.className = "baseline-note"; description.textContent = group.description; article.append(description);
    for (const model of group.models || []) {
      const row = document.createElement("div"); row.className = "evaluation-group-model";
      const name = document.createElement("strong"); name.textContent = model.name;
      const iface = document.createElement("span"); iface.textContent = model.interface === "eef" ? "EE" : model.interface === "pyrua" ? "PyRUA" : "Joint";
      const cp = document.createElement("small"); cp.textContent = `${model.checkpointHint} · ${model.role}`;
      row.append(name, iface, cp);
      if (model.modelId === "pyrua_b" || model.modelId === "pyrua_c") {
        const select = document.createElement("button");
        select.type = "button";
        select.className = "ghost compact-action";
        select.textContent = "选择此 setting";
        select.onclick = () => {
          state.pyruaCondition = model.modelId === "pyrua_c" ? "C" : "B";
          renderLoadedModel();
          renderMotionState();
          toast(`已选择 PyRUA-Lean ${state.pyruaCondition} setting。`, false, 3000);
        };
        row.append(select);
      }
      article.append(row);
    }
    container.append(article);
  }
}

async function loadEvaluationGroups() {
  const container = $("#evaluationGroups");
  if (!container || ROBOT_CODE !== "songling") return;
  try { state.evaluationGroups = (await api("/api/evaluation-groups")).groups || []; renderEvaluationGroups(); }
  catch (error) { container.textContent = `评测组信息读取失败：${error.message}`; container.className = "evaluation-groups baseline-note warning"; }
}

async function loadModelCatalog(refresh = false, adoptSelection = false) {
  if (ROBOT_CODE !== "songling" || state.modelCatalogPending) return;
  if (PYRUA_ONLY) {
    state.modelCatalog = {models: [], selected: null};
    renderBaselineControls();
    return;
  }
  state.modelCatalogPending = true;
  renderBaselineControls();
  try {
    const data = await api(refresh ? "/api/models/refresh" : "/api/models", refresh ? {method: "POST", body: {}} : {});
    state.modelCatalog = data;
    state.modelCatalogError = "";
    if (data.loaded) state.loadedModel = data.loaded;
    const currentDraftExists = data.models?.some((model) => model.id === state.modelDraft?.modelId
      && model.checkpoints?.some((checkpoint) => checkpoint.id === state.modelDraft?.checkpointId));
    if (adoptSelection || !currentDraftExists) {
      const selected = data.selected || {};
      setBaselineDraft(selected.modelId || data.models?.[0]?.id, selected.checkpointId);
    }
    renderBaselineChoices();
    renderActionInterfaceHint();
    renderLoadedModel();
    if (refresh && data.refreshError) toast(data.refreshError, true, 8000);
  } catch (error) {
    state.modelCatalogError = error.message;
    if (refresh) toast(error.message, true, 8000);
  } finally {
    state.modelCatalogPending = false;
    renderBaselineControls();
  }
}

async function applyBaselineSelection() {
  const reason = baselineSwitchBlockReason();
  if (reason) return toast(reason, true);
  const model = selectedBaseline(), checkpoint = selectedBaselineCheckpoint();
  if (!model || !checkpoint || checkpoint.available === false) return toast("请选择可用的模型和 Checkpoint。", true);
  // Keep a copy: saving unrelated connection settings must not replace the draft.
  const selection = {modelId: model.id, checkpointId: checkpoint.id, start: true};
  state.modelOperationPending = true;
  renderMotionState();
  try {
    await saveBaselineConnection();
    const response = await api("/api/models/select", {method: "POST", body: selection});
    if (response.config) fillConfiguration(response.config);
    if (response.selected && state.modelCatalog) state.modelCatalog.selected = response.selected;
    if (response.loaded) state.loadedModel = response.loaded;
    else state.loadedModel = null;
    toast(response.message || "模型加载请求已提交，等待服务身份核验。", false, 7000);
    await loadModelCatalog(false, true);
    await Promise.all([refreshInfrastructure(false), refreshSession(false)]);
  } catch (error) {
    toast(error.message, true, 10000);
    $("#baselineLogDetails").open = true;
    // Backend may have stopped the old process before a launch failure. Always
    // re-read the saved configuration and actual status, keeping the draft.
    try { fillConfiguration((await api("/api/config")).config); } catch (_) {}
    await Promise.all([refreshInfrastructure(false), refreshSession(false)]);
  } finally {
    state.modelOperationPending = false;
    renderBaselineControls();
    renderLoadedModel();
    renderMotionState();
  }
}

async function saveBaselineConnection() {
  const current = state.config?.a800 || {};
  const values = {
    sshTarget: $("#sshTarget").value.trim(),
    sshPort: Number($("#sshPort").value),
    identityFile: $("#identityFile").value.trim(),
    device: $("#device").value.trim(),
    allowExternalServer: $("#allowExternalServer").checked,
  };
  const changed = Object.fromEntries(Object.entries(values).filter(([key, value]) => value !== current[key]));
  // Re-read the authoritative configuration when this form has no connection
  // edits. Another browser may have selected a different model meanwhile.
  const response = Object.keys(changed).length
    ? await api("/api/config", {method: "PUT", body: {config: {a800: changed}}})
    : await api("/api/config");
  fillConfiguration(response.config);
  return response.config;
}

function fillConfiguration(config) {
  state.config = config;
  const a800 = config.a800;
  $("#sshTarget").value = a800.sshTarget || "";
  $("#sshPort").value = a800.sshPort || 22;
  $("#identityFile").value = a800.identityFile || "";
  $("#remoteRepo").value = a800.remoteRepo || "";
  $("#checkpoint").value = a800.checkpoint || "";
  $("#device").value = a800.device || "cuda:0";
  $("#remotePort").value = a800.remotePort || 8848;
  $("#localPort").value = a800.localPort || 18848;
  $("#allowExternalServer").checked = Boolean(a800.allowExternalServer);

  const client = config.client;
  $("#clientScript").value = client.script || "";
  $("#clientWorkdir").value = client.workdir || "";
  $("#clientPython").value = client.python || "";
  $("#clientArguments").value = Array.isArray(client.arguments)
    ? formatClientArguments(client.arguments)
    : (client.arguments || "");
  setupActionInterfaceControl();
  const profile = client.profile || {};
  for (const key of [
    "cameraHistory", "controlFrequencyHz", "actionChunkRule",
    "episodeHorizon", "maxEpisodeSteps", "safetyThreshold", "actionInterface",
  ]) {
    $(`#${key}`).value = profile[key] ?? "";
  }
  $("#episodeHorizon").title = "全局默认执行步数；任务专用覆盖值显示在执行面板，保存这里不会修改任务覆盖。";
  $("#maxEpisodeSteps").title = "全局默认步数上限；任务专用覆盖值显示在执行面板。";
  $("#recordingsPath").value = config.paths.recordings;
  $("#layoutsPath").value = config.paths.layouts;
  $("#collectionServerUrl").value = config.collectionServer.url;
  $("#resetCameraTopic").value = config.cameras.reset;
  $("#resetCameraIndependent").checked = Boolean(config.cameras.resetCameraIndependent);
  $("#resetCameraWarning").textContent = "网页仅预览主视角；三路相机仍用于模型与录制";
  $("#resetCameraWarning").className = "badge";
  if (ROBOT_CODE === "tianyi" && $("#tianyiActionTopics")) {
    const recording = config.tianyiRecording || {};
    $("#tianyiActionTopics").value = (recording.actionTopics || []).join("\n");
    $("#tianyiActionContractVerified").checked =
      Boolean(recording.actionContractVerified);
  }
  renderExecutionMode();
  renderActionInterfaceHint();
  renderLoadedModel();
  renderMotionState();
  renderManagedClientFields();
}

function configurationFromForm() {
  const config = {
    paths: {
      recordings: $("#recordingsPath").value.trim(),
      layouts: $("#layoutsPath").value.trim(),
    },
    collectionServer: {
      url: $("#collectionServerUrl").value.trim(),
    },
    cameras: {
      reset: $("#resetCameraTopic").value.trim(),
      resetCameraIndependent: $("#resetCameraIndependent").checked,
    },
    a800: {
      sshTarget: $("#sshTarget").value.trim(),
      sshPort: Number($("#sshPort").value),
      identityFile: $("#identityFile").value.trim(),
      remoteRepo: $("#remoteRepo").value.trim(),
      checkpoint: $("#checkpoint").value.trim(),
      device: $("#device").value.trim(),
      remotePort: Number($("#remotePort").value),
      localPort: Number($("#localPort").value),
      allowExternalServer: $("#allowExternalServer").checked,
    },
    client: {
      python: $("#clientPython").value.trim(),
      script: $("#clientScript").value.trim(),
      workdir: $("#clientWorkdir").value.trim(),
      arguments: $("#clientArguments").value,
      taskProfiles: JSON.parse(JSON.stringify(state.config?.client?.taskProfiles || {})),
      profile: {
        ...(state.config?.client?.profile || {}),
        observationModality: state.config?.client?.profile?.observationModality
          || "front + left wrist + right wrist RGB, proprioception",
        cameraHistory: $("#cameraHistory").value.trim(),
        controlFrequencyHz: $("#controlFrequencyHz").value.trim(),
        actionChunkRule: $("#actionChunkRule").value.trim(),
        episodeHorizon: $("#episodeHorizon").value.trim(),
        maxEpisodeSteps: $("#maxEpisodeSteps").value.trim(),
        safetyThreshold: $("#safetyThreshold").value.trim(),
        actionInterface: $("#actionInterface").value.trim(),
      },
    },
  };
  if (catalogManagedClient()) {
    const currentClient = state.config.client;
    config.client = {
      ...JSON.parse(JSON.stringify(currentClient)),
      profile: {
        ...currentClient.profile,
        episodeHorizon: $("#episodeHorizon").value.trim(),
        maxEpisodeSteps: $("#maxEpisodeSteps").value.trim(),
      },
    };
    // Model-owned paths/ports and command contracts are changed atomically by
    // /api/models/select, never by a pending dropdown or a stale form field.
    for (const key of ["remoteRepo", "checkpoint", "remotePort", "localPort", "modelId", "checkpointId"]) {
      if (key in state.config.a800) config.a800[key] = state.config.a800[key];
    }
  } else if (usesAgilexInterfaceSelector(config.client.script)) {
    const mode = config.client.profile.actionInterface;
    config.client.arguments = replaceActionInterface(config.client.arguments, mode);
    if (mode !== state.config?.client?.profile?.actionInterface) {
      Object.assign(config.client.profile, interfaceProfile(mode, config.client.arguments));
    }
  }
  if (ROBOT_CODE === "tianyi" && $("#tianyiActionTopics")) {
    config.tianyiRecording = {
      recordAllTopics: true,
      actionContractVerified: $("#tianyiActionContractVerified").checked,
      actionTopics: $("#tianyiActionTopics").value
        .split(/\r?\n/)
        .map((topic) => topic.trim())
        .filter(Boolean),
    };
  }
  return config;
}

async function saveConfiguration(showToast = true) {
  const response = await api("/api/config", {
    method: "PUT",
    body: {config: configurationFromForm()},
  });
  fillConfiguration(response.config);
  if (response.cameraConfigRestartRequired) {
    toast("配置已保存。相机或关节 topic 已改变，需要重启本工具后生效。");
  } else if (showToast) {
    toast("固定评测配置已保存。");
  }
  await loadLayouts();
  return response.config;
}

function renderTaskSelector() {
  const selector = $("#taskSelect");
  selector.replaceChildren();
  for (const task of state.tasks.tasks) {
    const option = document.createElement("option");
    option.value = task.id;
    option.textContent = `${task.id} · ${task.name}`;
    selector.append(option);
  }
  if (state.tasks.tasks.some((task) => task.id === state.taskId)) selector.value = state.taskId;
  else {
    state.taskId = state.tasks.tasks[0].id;
    selector.value = state.taskId;
  }
}

function renderEvaluationSets() {
  const selector = $("#evaluationSetSelect");
  const previous = selector.value;
  const available = state.evaluationSets.filter((item) =>
    !item.taskId || item.taskId === state.taskId
  );
  selector.replaceChildren();
  if (!available.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = `尚无 Layout 方案（请先在 ${LAYOUT_PORT} 生成）`;
    selector.append(option);
    selector.disabled = true;
  } else {
    selector.disabled = false;
    for (const item of available) {
      const option = document.createElement("option");
      option.value = item.name;
      option.textContent = `${item.name}${item.taskId ? "" : " · legacy"} · ${item.completed}/23`;
      selector.append(option);
    }
    selector.value = available.some((item) => item.name === previous)
      ? previous : available[0].name;
  }
}

function layoutsForSelection() {
  const setName = selectedEvaluationSet().toLocaleLowerCase();
  return state.layouts.filter((layout) =>
    String(layout.evaluationSet || "").toLocaleLowerCase() === setName
    && Number(layout.rollout) === state.rollout
    && (!layout.taskId || layout.taskId === state.taskId)
  );
}

function renderRollouts() {
  const container = $("#rolloutGroups");
  container.replaceChildren();
  const selectionHint = $("#rolloutSelectionHint");
  const current = state.current;
  if (selectionHint) {
    if (current && current.status !== "finalized") {
      selectionHint.textContent = `当前按钮已锁定：上一条 ${current.taskId} · ${current.rolloutCode} 状态为 ${current.status}，请先完成评分并生成完整性清单。`;
    } else {
      selectionHint.textContent = "选择 rollout 后，在右侧确认 Layout。";
    }
  }
  const setName = selectedEvaluationSet().toLocaleLowerCase();
  let offset = 0;
  for (const group of state.tasks.taxonomy) {
    const section = document.createElement("div");
    section.className = "rollout-group";
    const title = document.createElement("div");
    title.className = "rollout-group-title";
    title.textContent = `${group.label} · ${group.count}`;
    const buttons = document.createElement("div");
    buttons.className = "rollout-buttons";
    for (let index = 1; index <= group.count; index++) {
      const number = offset + index;
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `${group.short}${index}`;
      button.title = `Rollout ${number} · ${group.label}`;
      if (current && current.status !== "finalized") {
        button.title += `；当前不可切换：${sessionStartBlockReason(current)}`;
      }
      if (number === state.rollout) button.classList.add("selected");
      if (state.layouts.some((layout) =>
        Number(layout.rollout) === number
        && String(layout.evaluationSet || "").toLocaleLowerCase() === setName
        && (!layout.taskId || layout.taskId === state.taskId)
      )) button.classList.add("has-layout");
      button.onclick = () => selectRollout(number);
      buttons.append(button);
    }
    section.append(title, buttons);
    container.append(section);
    offset += group.count;
  }
}

function selectRollout(number) {
  state.rollout = Math.max(1, Math.min(23, Number(number)));
  state.subgoalEvents.clear();
  renderRollouts();
  renderRolloutDetails();
  renderLayoutChoices();
  renderChecklist();
  renderSubgoals();
}

function t1RgbSequence(rollout, taskId = state.taskId) {
  if (taskId !== "T1" || !rollout) return "";
  // Visual OOD varies the scene while keeping the same RGBR stimulus.
  if (rollout.category === "visual_ood") return "RGBR";
  if (rollout.rgbSequence != null) {
    const preset = String(rollout.rgbSequence).trim().toUpperCase();
    return /^[RGBY\s→>、,/_-]+$/.test(preset)
      ? preset.replace(/[^RGBY]/g, "") : "";
  }
  // Read the explicit sequence in the rollout setting, never the instruction.
  const sequence = String(rollout.setting || "").match(/\b[RGBY](?:\s*(?:→|>|,|、|\/|-)\s*[RGBY])+\b/i);
  return sequence ? sequence[0].toUpperCase().replace(/[^RGBY]/g, "") : "";
}

function renderRolloutDetails() {
  renderMotionState();
  const rollout = currentRollout();
  if (!rollout) return;
  const instructionKey = `${state.taskId}:${rollout.rollout}`;
  if (state.instructionDraftKey !== instructionKey) {
    state.instructionDraftKey = instructionKey;
    state.instructionDraft = String(rollout.prompt || "");
  }
  $("#rolloutCategory").textContent =
    `ROLLOUT ${String(rollout.rollout).padStart(2, "0")} · ${rollout.categoryLabel.toUpperCase()}`;
  $("#rolloutHeading").textContent = `${rollout.code} · ${currentTask().name}`;
  $("#settingText").textContent = rollout.setting;
  const instructionEditor = $("#promptText");
  if (instructionEditor) instructionEditor.value = state.instructionDraft;
  $("#materialsText").textContent = (currentTask().requiredMaterials || []).join("；") || "—";
  const rgbRow = $("#rgbSequenceRow");
  if (rgbRow) {
    const isT1 = state.taskId === "T1";
    rgbRow.style.display = isT1 ? "grid" : "none";
    rgbRow.setAttribute("aria-hidden", isT1 ? "false" : "true");
  }
  const rgbInput = $("#rgbSequence");
  if (rgbInput) {
    rgbInput.value = t1RgbSequence(rollout);
    rgbInput.readOnly = true;
    rgbInput.placeholder = "按当前 rollout 自动填入";
  }
  // Update the hint too when an already-running server cached the old template.
  const rgbHint = $("#rgbSequenceRow small");
  if (rgbHint) rgbHint.textContent = "按当前 rollout 自动填入，无需手写；V1–V5 固定 RGBR。每色至少显示 2 秒，推理完成才切下一色；最后黑屏后执行动作。";
  $("#recoverySuccessLabel").style.display =
    rollout.category === "failure_recover" ? "grid" : "none";
}

function renderLayoutChoices() {
  stopBlink();
  const selector = $("#layoutSelect");
  const records = layoutsForSelection();
  selector.replaceChildren();
  if (!records.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "当前槽位没有 Layout";
    selector.append(option);
    selector.disabled = true;
    $("#layoutReference").removeAttribute("src");
    $("#layoutReference").style.display = "none";
    $("#layoutEmpty").style.display = "grid";
    $("#layoutTitle").textContent = `Rollout ${state.rollout} 尚未保存 Layout`;
    $("#legacyLayoutConfirmRow").style.display = "none";
    $("#legacyLayoutTaskConfirmed").checked = false;
  } else {
    selector.disabled = false;
    records.forEach((layout, index) => {
      const option = document.createElement("option");
      option.value = layout.id;
      option.textContent = `Revision ${layout.revision || records.length - index} · ${prettyTime(layout.createdAt)}`;
      selector.append(option);
    });
    selector.value = records[0].id;
    applySelectedLayout();
  }
}

function applySelectedLayout() {
  const layout = state.layouts.find((item) => item.id === $("#layoutSelect").value);
  if (!layout) return;
  const reference = $("#layoutReference");
  reference.src = `${layout.liveUrl}?v=${encodeURIComponent(layout.createdAt || layout.id)}`;
  reference.style.display = "block";
  $("#layoutEmpty").style.display = "none";
  $("#layoutTitle").textContent =
    `${layout.evaluationSet} · Rollout ${String(layout.rollout).padStart(2, "0")} · Revision ${layout.revision || 1}`;
  const legacy = !layout.taskId;
  $("#legacyLayoutConfirmRow").style.display = legacy ? "grid" : "none";
  $("#legacyLayoutTaskConfirmed").checked = !legacy;
  renderRolloutDetails();
}

function renderChecklist() {
  const task = currentTask();
  const container = $("#checklist");
  if (!container) return;
  container.replaceChildren();
  const commonTitle = document.createElement("h4");
  commonTitle.textContent = "固定硬件与协议";
  container.append(commonTitle);
  for (const item of state.tasks.commonResetChecklist) {
    container.append(checklistItem("common", item.id, item.label));
  }
  const taskTitle = document.createElement("h4");
  taskTitle.textContent = `${task.id} 专项复位`;
  container.append(taskTitle);
  task.taskResetChecklist.forEach((label, index) => {
    container.append(checklistItem("task", `task_${index + 1}`, label));
  });
}

function checklistItem(group, id, label) {
  const wrapper = document.createElement("label");
  const input = document.createElement("input");
  input.type = "checkbox";
  input.dataset.group = group;
  input.dataset.id = id;
  const text = document.createElement("span");
  text.textContent = label;
  wrapper.append(input, text);
  return wrapper;
}

function collectChecklist() {
  const result = {common: {}, task: {}};
  $$("#checklist input[type=checkbox]").forEach((input) => {
    result[input.dataset.group][input.dataset.id] = input.checked;
  });
  return result;
}

function renderSubgoals() {
  const task = currentTask();
  const eventContainer = $("#subgoalEvents");
  const scoreContainer = $("#scoreSubgoals");
  eventContainer.replaceChildren();
  scoreContainer.replaceChildren();
  task.subgoals.forEach((label, index) => {
    const eventButton = document.createElement("button");
    eventButton.type = "button";
    eventButton.textContent = `${index + 1}. ${label}`;
    eventButton.dataset.index = String(index);
    if (state.subgoalEvents.has(index)) eventButton.classList.add("done");
    eventButton.onclick = () => recordSubgoal(index, label, eventButton);
    eventContainer.append(eventButton);

    const wrapper = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.dataset.scoreSubgoal = String(index);
    const text = document.createElement("span");
    text.textContent = `${index + 1}. ${label}`;
    wrapper.append(input, text);
    scoreContainer.append(wrapper);
  });
}

function renderEvaluators() {
  const container = $("#evaluators");
  container.replaceChildren();
  const dimensions = [
    ["executionQuality", "执行质量"],
    ["efficiency", "效率"],
    ["safety", "安全性"],
    ["recoveryRobustness", "恢复 / 鲁棒性"],
  ];
  const card = document.createElement("section");
  card.className = "evaluator";
  card.dataset.evaluator = "0";
  const grid = document.createElement("div");
  grid.className = "dimension-grid";
  dimensions.forEach(([key, label]) => {
    const wrapper = document.createElement("label");
    wrapper.textContent = label;
    const select = document.createElement("select");
    select.dataset.dimension = key;
    select.innerHTML = '<option value="1" selected>1</option><option value="2">2</option><option value="3">3</option>';
    wrapper.append(select);
    grid.append(wrapper);
  });
  const notes = document.createElement("textarea");
  notes.placeholder = "评分备注（可选）";
  notes.dataset.field = "notes";
  card.append(grid, notes);
  container.append(card);
}

function resetScoreForm() {
  $("#taskSuccess").value = "0";
  $("#recoverySuccess").value = "";
  $("#interventionCount").value = "0";
  $("#retryCount").value = "0";
  $("#collisionEvent").checked = false;
  $("#safetyEvent").checked = false;
  $("#objectiveNotes").value = "";
  $$("[data-score-subgoal]").forEach((input) => { input.checked = false; });
  $$(".evaluator").forEach((card) => {
    card.querySelectorAll("[data-dimension]").forEach((select) => { select.value = "1"; });
    card.querySelector('[data-field="notes"]').value = "";
  });
}

function updateInfrastructureView(data) {
  state.infrastructure = data;
  if (PYRUA_ONLY) {
    setDot($("#policyDot"), "ok");
    $("#policyText").textContent = "B / C bridge 在线";
    $("#policyDetail").textContent = "DeepSeek + LingBot-VA + Agilex EEF20 bridge";
  }
  const dcs = data.collectionServer;
  setDot($("#dcsDot"), dcs.active ? "ok" : "bad");
  if (!dcs.active) {
    $("#dcsText").textContent = "不可用";
    $("#dcsDetail").textContent = dcs.error || dcs.url;
  } else if (dcs.status?.is_collecting) {
    setDot($("#dcsDot"), "warn");
    $("#dcsText").textContent = "正在采集";
    $("#dcsDetail").textContent =
      dcs.status.current_task?.full_path || dcs.status.current_task?.task_name || dcs.url;
  } else {
    $("#dcsText").textContent = "在线 · 空闲";
    $("#dcsDetail").textContent = dcs.url;
  }

  const joints = data.ros.joints;
  const robotReady = joints.left.active && joints.right.active;
  const robotTopicsUnbound =
    ROBOT_CODE === "tianyi" && !joints.left.topic && !joints.right.topic;
  setDot($("#robotDot"), robotReady ? "ok" : (robotTopicsUnbound ? "warn" : "bad"));
  $("#robotText").textContent = robotReady
    ? "左右臂 topic 正常"
    : (robotTopicsUnbound ? "控制 / 状态 Topic 待核对" : "关节 topic 不完整");

  const cameras = data.ros.cameras;
  const cameraReady = ["front", "left", "right"].every((name) => cameras[name].active);
  setDot($("#cameraDot"), cameraReady ? "ok" : "bad");
  $("#cameraText").textContent = cameraReady
    ? "3 / 3 在线"
    : `${["front", "left", "right"].filter((name) => cameras[name].active).length} / 3 在线`;

  const policy = data.policyServer.health;
  if (PYRUA_ONLY) return renderActionInterfaceHint();
  setDot($("#policyDot"), policy.active ? "ok" : (data.policyServer.process.running ? "warn" : "bad"));
  $("#policyText").textContent = policy.active
    ? "A800 policy WebSocket 正常"
    : (data.policyServer.process.running ? "A800 policy 加载中 / 尚未就绪" : "A800 LingBot-VA 在线 · PyRUA bridge 在线");
  $("#policyDetail").textContent = policy.active
    ? policy.url
    : (data.policyServer.process.running ? (policy.error || policy.url) : "A800 :19391 · B/C：DeepSeek + LingBot-VA + Agilex bridge");
  $("#a800Log").textContent = data.policyServer.log || "当前连接暂无日志。服务是否可用以上方身份核验结果为准。";
  renderActionInterfaceHint();
  renderLoadedModel();
}

async function refreshInfrastructure(showErrors = false) {
  if (state.infrastructureRefreshPending) return;
  state.infrastructureRefreshPending = true;
  try {
    updateInfrastructureView(await api("/api/infrastructure"));
  } catch (error) {
    if (showErrors) toast(error.message, true);
  } finally {
    state.infrastructureRefreshPending = false;
  }
}

async function startService(service, button) {
  const label = service || "all";
  if (["robot_arm", "all"].includes(label) && motionInhibited()) {
    return toast(state.executionInhibitReason, true, 12000);
  }
  if (!confirm(`确认启动 ${label}？\n\n系统不会停止当前进程；如果采集正在进行，后端会拒绝改变服务。`)) return;
  busy(button, true, "启动中…");
  try {
    const response = await api("/api/infrastructure/start", {
      method: "POST",
      body: {service: service || "all", confirm: true},
    });
    $("#serviceLog").textContent = JSON.stringify(response, null, 2);
    toast(`${label} 启动请求完成。`);
    await refreshInfrastructure();
  } catch (error) {
    toast(error.message, true);
    try {
      const logs = await api(`/api/infrastructure/logs?service=${encodeURIComponent(service || "")}`);
      $("#serviceLog").textContent = JSON.stringify(logs, null, 2);
    } catch (_) {}
  } finally {
    busy(button, false);
    renderMotionState();
  }
}

async function performA800(action, button) {
  const managedStop = ROBOT_CODE === "songling" && action === "stop";
  if (managedStop) {
    const reason = baselineSwitchBlockReason();
    if (reason) return toast(reason, true);
    state.modelOperationPending = true;
    renderMotionState();
  }
  busy(button, true, action === "test" ? "测试中…" : "处理中…");
  try {
    if (ROBOT_CODE !== "songling") await saveConfiguration(false);
    else if (action === "test") await saveBaselineConnection();
    const response = await api(`/api/a800/${action}`, {method: "POST", body: {}});
    toast(response.message || `A800 ${action} 请求完成。`);
    await refreshInfrastructure();
  } catch (error) {
    toast(error.message, true, 8000);
  } finally {
    if (managedStop) state.modelOperationPending = false;
    busy(button, false);
    renderBaselineControls();
    if (managedStop) renderMotionState();
  }
}

async function switchA800(button) {
  const checkpoint = $("#checkpoint").value.trim();
  if (!checkpoint) return toast("请先填写新的 checkpoint 目录。", true);
  if (!confirm(
    `确认停止当前 A800 policy server，并从以下 checkpoint 重新启动？\n\n${checkpoint}\n\n`
    + "该操作不是热加载；必须没有运行中的 rollout 或录制任务。"
  )) return;
  busy(button, true, "切换中…");
  try {
    const response = await api("/api/a800/switch", {
      method: "POST",
      body: {checkpoint, confirm: true},
    });
    toast(response.message || "A800 已按 Checkpoint 提交重启。", false, 8000);
    fillConfiguration((await api("/api/config")).config);
    await refreshSession();
    await refreshInfrastructure();
  } catch (error) {
    toast(error.message, true, 9000);
  } finally {
    busy(button, false);
  }
}

function updateSessionView(data) {
  state.current = data.current;
  renderTrajectoryMetrics(state.current?.metrics);
  state.reviewDeferralSupported = data.reviewDeferralSupported === true;
  state.clientRunning = data.client?.running === true;
  if (data.motion) state.motion = data.motion;
  if (data.loadedModel) state.loadedModel = data.loadedModel;
  renderReviewActions();
  renderScoreActions();
  renderLoadedModel();
  const current = data.current;
  $("#unstartedSessionActions").hidden = !(current?.status === "setup_failed"
    && current.clientStarted === false && !current.recordingStarted && !current.recordingCaptured);
  $("#closeUnstarted").disabled = state.closeUnstartedPending;
  $("#clientLog").textContent = data.clientLog || "Client 尚无日志。";
  const selectionControls = [$("#taskSelect")];
  if (!current) {
    $("#phaseBadge").textContent = "空闲";
    $("#phaseBadge").className = "badge neutral";
    $("#runTitle").textContent = "当前没有运行中的 rollout";
    $("#runState").textContent = "idle";
    $("#runMode").textContent = "—";
    $("#runReason").textContent = "—";
    $("#runPackage").textContent = "—";
    $("#runPid").textContent = "—";
    $("#recordingState").textContent = "—";
    $("#recordingIssues").textContent = "—";
    $("#startRollout").disabled = false;
    $("#stopRollout").disabled = true;
    $("#saveScore").disabled = true;
    $("#finalizePackage").disabled = true;
    selectionControls.forEach((element) => { element.disabled = false; });
    $("#evaluationSetSelect").disabled = !$("#evaluationSetSelect").value;
    $("#layoutSelect").disabled = !$("#layoutSelect").value;
    $$(".rollout-buttons button").forEach((button) => { button.disabled = false; });
    renderMotionState(data);
    return;
  }
  if (
    current.status !== "finalized"
    &&
    state.tasks
    && (state.taskId !== current.taskId || state.rollout !== Number(current.rollout))
  ) {
    state.taskId = current.taskId;
    state.rollout = Number(current.rollout);
    $("#taskSelect").value = state.taskId;
    renderEvaluationSets();
    renderRollouts();
    renderRolloutDetails();
    renderLayoutChoices();
    renderChecklist();
    renderSubgoals();
  }
  if (
    current.status !== "finalized"
    && current.evaluationSet
    && $("#evaluationSetSelect").value !== current.evaluationSet
    && Array.from($("#evaluationSetSelect").options)
      .some((option) => option.value === current.evaluationSet)
  ) {
    $("#evaluationSetSelect").value = current.evaluationSet;
    renderRollouts();
    renderRolloutDetails();
    renderLayoutChoices();
  }
  if (
    current.status !== "finalized"
    && current.layoutId
    && $("#layoutSelect").value !== current.layoutId
    && Array.from($("#layoutSelect").options)
      .some((option) => option.value === current.layoutId)
  ) {
    $("#layoutSelect").value = current.layoutId;
    applySelectedLayout();
  }
  // Keep the rollout lock reason visible after the initial session load and
  // during polling; the buttons remain disabled until the package is archived.
  renderRollouts();
  const running = current.status === "running";
  const selectionLocked = current.status !== "finalized";
  selectionControls.forEach((element) => { element.disabled = selectionLocked; });
  $("#evaluationSetSelect").disabled = selectionLocked || !$("#evaluationSetSelect").value;
  $("#layoutSelect").disabled = selectionLocked || !$("#layoutSelect").value;
  $$(".rollout-buttons button").forEach((button) => { button.disabled = selectionLocked; });
  $("#phaseBadge").textContent = current.status;
  $("#phaseBadge").className = `badge ${running ? "" : (current.status.includes("failed") ? "bad" : "warning")}`;
  $("#runTitle").textContent =
    `${current.taskId} · ${current.rolloutCode} · ${current.modelId}`;
  const t1PhaseLabels = {
    waiting_client_ready: "等待相机与模型连接就绪 · 保持黑屏",
    awaiting_client_ready: "等待相机与模型连接就绪 · 保持黑屏",
    observing_colors: "逐色观察与推理 · 机械臂持位",
    waiting_execute: "等待最终黑屏与执行交接",
    executing: "灯序列观察结束 · 执行模型动作",
  };
  $("#runState").textContent = running && t1PhaseLabels[current.t1Phase]
    ? t1PhaseLabels[current.t1Phase] : current.status;
  const dryRun = sessionDryRun(data);
  const archivedDryRun = current.status === "finalized" && dryRun === true;
  $("#runMode").textContent = archivedDryRun
    ? "上次 Dry-run 已归档；下一轮使用页面上方显示的当前执行模式"
    : dryRun === true
    ? "Dry-run：仅推理和录制，未发布机械臂动作"
    : (dryRun === false ? "动作执行模式（--execute-actions）" : "本次会话执行模式待核对");
  $("#runMode").className = dryRun === true ? "dry-run-text" : "";
  const exitCode = current.clientReturncode ?? data.client?.returncode;
  const stopReasons = {
    client_completed: "Client 正常结束",
    client_failed: "Client 退出失败，请查看日志",
    operator_stop: "操作员停止",
    recording_stop_retry: "已重试停止录制",
    emergency_stop: "软件停止；未自动归位",
  };
  const stoppedByOperator = ["operator_stop", "recording_stop_retry"].includes(current.stopReason);
  const stopReason = stoppedByOperator && current.stopMode === "direct"
    ? "直接停止；不自动复位"
    : stoppedByOperator && current.stopMode === "return_home"
    ? "复位后停止；复位不计入录制"
    : (current.status === "setup_failed" && current.setupError
      ? `启动失败：${current.setupError}`
      : (stopReasons[current.stopReason] || current.stopReason));
  $("#runReason").textContent = stopReason || (running
    ? "执行中；进度见下方 Client 日志"
    : (exitCode === 0
      ? `Client 正常结束（exit 0）${dryRun ? "；Dry-run 未驱动机械臂" : ""}`
      : (exitCode != null ? `Client 退出（exit ${exitCode}），请查看日志` : "已停止，详见 Client 日志")));
  $("#runPackage").textContent = current.packagePath;
  $("#runPid").textContent = data.client?.pid || "—";
  $("#recordingState").textContent = current.status === "stop_failed"
    ? "停止失败：录制可能仍在进行，必须重试停止"
    : (current.recordingStarted
      ? "正在记录三视角 / action / state"
      : (current.recordingSaved
        ? "Client 退出后已自动停止并保存"
        : (current.recordingCaptured ? "已停止，但录制证据完整性未通过" : "未启动")));
  $("#recordingIssues").textContent = (current.recordingValidationErrors || []).join("\n")
    || (current.recordingSaved ? "通过" : "—");
  $("#startRollout").disabled = current.status !== "finalized";
  renderScoreActions();
  renderMotionState(data);
}

async function refreshSession(showErrors = false) {
  if (state.sessionRefreshPending) return;
  state.sessionRefreshPending = true;
  try {
    const previousStatus = state.current?.status;
    const response = await api("/api/rollouts/status");
    updateSessionView(response);
    if (
      previousStatus
      && ["running", "stopping"].includes(previousStatus)
      && ["stopped", "client_failed", "stop_failed"].includes(response.current?.status)
    ) {
      const saved = response.current?.recordingSaved;
      const failed = response.current?.status === "stop_failed";
      const motionError = response.motion?.error;
      toast(
        failed ? "Client 已停止，但录制未确认关闭；已阻止复位，请重试停止。"
          : motionError ? `录制已停止，但复位未完成：${motionError}`
          : saved
          ? "Client 已结束，录制已自动停止并保存；请填写评分。"
          : "Client 已结束，但录制证据完整性未通过；请检查状态后再评分。",
        failed || Boolean(motionError) || !saved,
        9000,
      );
      await loadRecordings();
      if (saved && !failed) document.querySelector("#stage-score").scrollIntoView({behavior: "smooth"});
    }
  } catch (error) {
    if (showErrors) toast(error.message, true);
  } finally {
    state.sessionRefreshPending = false;
  }
}

function updateClock() {
  const current = state.current;
  if (!current?.startedAt) {
    $("#clockBadge").textContent = "00:00";
    return;
  }
  const end = current.stoppedAt ? new Date(current.stoppedAt).getTime() : Date.now();
  const elapsed = Math.max(0, Math.floor((end - new Date(current.startedAt).getTime()) / 1000));
  const hours = Math.floor(elapsed / 3600);
  const minutes = Math.floor((elapsed % 3600) / 60);
  const seconds = elapsed % 60;
  $("#clockBadge").textContent =
    `${hours ? `${String(hours).padStart(2, "0")}:` : ""}${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

async function startRollout() {
  const modelBlockReason = baselineRolloutBlockReason();
  if (modelBlockReason) return toast(modelBlockReason, true, 10000);
  if (state.reviewOperationPending || state.scoreOperationPending || state.finalizeOperationPending) {
    return toast("正在处理评分或归档，请稍候。", true);
  }
  if (motionInhibited()) return toast(state.executionInhibitReason, true, 12000);
  if (controllerUnavailable()) return toast(controllerFailureReason(), true, 12000);
  if (state.startPending) return;
  if (state.current && state.current.status !== "finalized") {
    return toast(sessionStartBlockReason(), true);
  }
  const recoverBeforeStart = canRecoverBeforeStart();
  if (motionBusy() || state.directStopPending || state.returnStopPending
    || (state.motion?.emergencyStopLatched && !recoverBeforeStart)) {
    return toast("当前机械臂控制尚未就绪，请查看机械臂状态。", true);
  }
  const initialSessionId = state.current?.id ?? null;
  const rollout = currentRollout();
  const layoutId = $("#layoutSelect").value;
  if (!layoutId) return toast(`当前 rollout 没有可用 layout，请先在 ${LAYOUT_PORT} 生成。`, true);
  const modelId = PYRUA_ONLY
    ? `PyRUA-Lean ${state.pyruaCondition || "B"}${state.pyruaCondition === "C" ? " v7" : ""}`
    : (state.loadedModel?.checkpoint || state.config?.a800?.checkpoint || "服务当前模型");
  const operator = "现场评测";
  const instructionKey = `${state.taskId}:${rollout?.rollout ?? state.rollout}`;
  const instruction = state.instructionDraftKey === instructionKey
    ? String(state.instructionDraft || "").trim()
    : String($("#promptText")?.value || rollout?.prompt || "").trim();
  const rgbSequence = t1RgbSequence(rollout);
  if (state.taskId === "T1" && !rgbSequence) {
    return toast("当前 T1 rollout 缺少有效的预设播放顺序，请检查任务配置。", true, 9000);
  }
  const startPayload = {
    taskId: state.taskId,
    rollout: state.rollout,
    evaluationSet: selectedEvaluationSet(),
    layoutId,
    operator,
    instruction,
    settingNotes: $("#settingNotes").value.trim(),
    rgbSequence,
    legacyLayoutTaskConfirmed: $("#legacyLayoutTaskConfirmed").checked,
    checklist: {},
    pyruaCondition: PYRUA_ONLY ? (state.pyruaCondition || "B") : undefined,
    pyruaPlanner: PYRUA_ONLY ? (state.pyruaPlanner || "deepseek") : undefined,
    // Smoke mode is selected only by the local verification command.  The
    // normal browser action always uses the configured execution mode.
  };
  const dryRun = clientDryRun(state.config?.client);
  const automaticHome = Boolean(state.motion?.enabled && taskHomeConfigured() && state.motion?.beforeRollout && dryRun !== true);
  const returnHome = Boolean(state.motion?.enabled && taskHomeConfigured() && state.motion?.afterRollout && dryRun !== true);
  const modeConfirmation = dryRun === true
    ? "Dry-run：只推理和录制，机械臂不会动作。"
    : (dryRun === false
      ? "动作执行模式：Client 将按现有检查发送机械臂指令。"
      : "执行模式未确认：此自定义 Client 是否发布机械臂动作取决于其实现。");
  if (!confirm(
    `确认开始？\n\n${state.taskId} · ${rollout.code}\n模型：${modelId}\nLayout：${layoutId}\nInstruction：${instruction}\n\n`
    + `${modeConfirmation}\n\n`
    + (recoverBeforeStart
      ? "软件停止锁存仍在。确认后先清除软件锁存，并让双臂回到训练初始位；确认到位且状态正常后，才启动正式评测和录制。恢复失败不会启动 Client。"
      : automaticHome
      ? "系统先让双臂到训练数据初始帧平均姿态，再 reset policy、启动录制和 Client。"
      : "系统将先 reset policy，随后启动录制，再启动 Client；开始前不自动归位。")
    + (returnHome ? "自然结束时先停止录制，再复位；手动停止可选择“直接停止”或“复位后停止”。" : "结束后不自动归位。")
    + "不会自动重试。"
  )) return;
  if (motionInhibited()) return toast(state.executionInhibitReason, true, 12000);
  if (controllerUnavailable()) return toast(controllerFailureReason(), true, 12000);
  const button = $("#startRollout");
  state.startPending = true;
  state.startCancelled = false;
  busy(button, true, recoverBeforeStart ? "恢复归位中…" : (automaticHome ? "到初始位 + 启动评测…" : "Reset + 启动录制…"));
  renderMotionState();
  try {
    if (recoverBeforeStart) {
      const recovered = await api("/api/rollouts/stop", {
        method: "POST", body: {mode: "return_home", sessionId: initialSessionId, taskId: startPayload.taskId},
      });
      updateSessionView(recovered);
      if (motionInhibited() || controllerUnavailable(recovered.motion) || recovered.success === false || state.startCancelled || recovered.motion?.state !== "idle"
        || recovered.motion?.emergencyStopLatched || recovered.motion?.error || recovered.motion?.stopInProgress
        || (recovered.current?.id ?? null) !== initialSessionId
        || (recovered.current && recovered.current.status !== "finalized")) {
        throw new Error("恢复归位未确认完成，或会话/停止状态已改变；没有启动本次评测。");
      }
      const ready = await api("/api/rollouts/status");
      updateSessionView(ready);
      if (motionInhibited() || controllerUnavailable(ready.motion) || state.startCancelled || ready.motion?.state !== "idle" || ready.motion?.emergencyStopLatched
        || ready.motion?.error || ready.motion?.stopInProgress
        || (ready.current?.id ?? null) !== initialSessionId
        || (ready.current && ready.current.status !== "finalized")) {
        throw new Error("恢复归位未确认完成，或会话/停止状态已改变；没有启动本次评测。");
      }
      if (recovered.home?.success === true && recovered.home?.arrived === true) state.lastHomeError = "";
    }
    if (motionInhibited()) throw new Error(state.executionInhibitReason);
    if (state.startCancelled) throw new Error("本次启动已被停止操作取消。");
    const response = await api("/api/rollouts/start", {
      method: "POST",
      body: startPayload,
    });
    updateSessionView(response);
    resetScoreForm();
    if (["stopped", "client_failed"].includes(response.current?.status)) {
      const saved = response.current?.recordingSaved;
      toast(
        saved
          ? "Client 已结束，录制已自动停止并保存；请填写评分。"
          : "Client 已结束，但录制证据完整性未通过；请检查状态后再评分。",
        !saved,
        9000,
      );
      document.querySelector(saved ? "#stage-score" : "#stage-run")
        .scrollIntoView({behavior: "smooth"});
    } else {
      toast(dryRun === true
        ? "Dry-run 已启动：正在推理和录制，机械臂不会动作。进度见 Client 日志。"
        : "Client 已启动并开始自动录制；进度见 Client 日志。");
      document.querySelector("#stage-run").scrollIntoView({behavior: "smooth"});
    }
  } catch (error) {
    toast(error.message, true, 9000);
    if (["client_not_configured", "client_profile_incomplete", "action_interface_mismatch", "action_dimension_mismatch", "action_dimension_invalid"].includes(error.code)) {
      $("#advancedSettings").open = true;
      document.querySelector("#advancedSettings").scrollIntoView({behavior: "smooth"});
    }
    await refreshSession();
  } finally {
    state.startPending = false;
    busy(button, false);
    renderMotionState();
    await refreshSession(false);
  }
}

async function stopRollout() {
  if (state.reviewOperationPending) return toast("正在处理待评分记录；如需中断动作可使用“直接停止”。", true);
  if (motionInhibited()) return toast(state.executionInhibitReason, true, 12000);
  if (state.startPending) return toast("启动中，如需中断请使用“直接停止”。", true);
  if (controllerUnavailable()) return toast(controllerFailureReason(), true, 12000);
  if (state.returnStopPending) return;
  state.returnStopPending = true;
  renderMotionState();
  try {
    // Selecting this clearly-labelled operation authorizes the return motion;
    // submit the client/recording stop immediately, before any reset begins.
    const response = await api("/api/rollouts/stop", {
      method: "POST",
      body: {mode: "return_home", sessionId: state.current?.id, taskId: state.taskId, background: true},
    });
    if (response.home?.success === true && response.home?.arrived === true
      && response.motion?.state === "idle" && !response.motion?.emergencyStopLatched
      && !response.motion?.error && !controllerUnavailable(response.motion)) state.lastHomeError = "";
    updateSessionView(response);
    if (response.accepted && response.current?.status === "stopping") {
      toast("Client 已停止。后台正在关闭录制，确认后开始复位；可在此查看进度。", false, 9000);
    } else if (response.current?.status === "stop_failed") {
      toast("Client 已停止，但录制未确认关闭；已阻止复位。", true, 12000);
    } else {
      toast(response.motion?.error
        ? `录制已停止，但复位未完成：${response.motion.error}`
        : "已先结束 Client 和录制，再执行复位；复位过程不在评测数据中。", Boolean(response.motion?.error), 9000);
    }
    if (response.current?.status !== "stopping") await loadRecordings();
  } catch (error) {
    toast(`复位后停止失败：${error.message}`, true, 9000);
  } finally {
    state.returnStopPending = false;
    renderMotionState();
    await refreshSession(false);
  }
}

async function recordSubgoal(index, label, button) {
  if (state.current?.status !== "running") return toast("仅能在 rollout 运行中记录 subgoal 时间戳。", true);
  try {
    await api("/api/rollouts/event", {
      method: "POST",
      body: {type: "subgoal", details: {index: index + 1, label, completed: true}},
    });
    state.subgoalEvents.add(index);
    button.classList.add("done");
    const scoreInput = $(`[data-score-subgoal="${index}"]`);
    if (scoreInput) scoreInput.checked = true;
    toast(`已记录 Subgoal ${index + 1}。`, false, 2500);
  } catch (error) {
    toast(error.message, true);
  }
}

async function recordEvent(type) {
  if (state.current?.status !== "running") return toast("当前没有运行中的 rollout。", true);
  let note = $("#eventNote").value.trim();
  if (type !== "note" && !note) note = prompt("事件备注（可留空）：") || "";
  if (type === "note" && !note) return toast("请输入备注内容。", true);
  try {
    await api("/api/rollouts/event", {
      method: "POST",
      body: {type, details: {note}},
    });
    if (type === "intervention") {
      $("#interventionCount").value = Number($("#interventionCount").value || 0) + 1;
    } else if (type === "collision") {
      $("#collisionEvent").checked = true;
    } else if (["safety_event", "emergency_stop"].includes(type)) {
      $("#safetyEvent").checked = true;
    }
    $("#eventNote").value = "";
    toast(`已记录 ${type} 时间戳。`);
  } catch (error) {
    toast(error.message, true);
  }
}

function collectEvaluators() {
  return $$(".evaluator").map((card) => {
    const scores = {};
    card.querySelectorAll("[data-dimension]").forEach((select) => {
      scores[select.dataset.dimension] = Number(select.value);
    });
    return {
      scores,
      notes: card.querySelector('[data-field="notes"]').value.trim(),
    };
  });
}

function renderScoreActions() {
  const pending = state.scoreOperationPending || state.finalizeOperationPending;
  if (!pending) $("#saveScore").textContent = "保存评分并归档";
  $("#saveScore").disabled = pending || !["stopped", "client_failed", "setup_failed", "scored"].includes(state.current?.status);
  $("#finalizePackage").disabled = pending || !["scored", "finalizing", "finalized"].includes(state.current?.status);
}

function renderTrajectoryMetrics(metrics) {
  const output = $("#trajectoryMetrics");
  if (!output) return;
  if (!metrics) {
    output.textContent = "当前 package 归档后生成；缺失证据显示为 NA。";
    return;
  }
  const values = metrics.metrics || metrics.aggregate || {};
  const labels = [
    ["path_length_m", "双臂 EE 路径长度"],
    ["end_displacement_mean_m", "双臂 EE 末端位移均值"],
    ["sparc_mean", "双臂 SPARC"],
    ["time_to_success", "Time-to-Success"],
  ];
  const lines = labels.map(([key, label]) => {
    const item = values[key] || {};
    const value = item.value;
    const shown = value === null || value === undefined || !Number.isFinite(Number(value))
      ? `NA${item.na_reason ? `（${item.na_reason}）` : ""}`
      : `${Number(value).toFixed(4)}${item.unit ? ` ${item.unit}` : ""}`;
    const coverage = item.available_episode_count !== undefined
      ? ` · available=${item.available_episode_count}` : "";
    return `${label}: ${shown}${coverage}`;
  });
  const evidence = metrics.evidence || {};
  lines.push(`规则：${metrics.ruleRevision || "real_robot_v1"} · 时间源：${metrics.timeSource || "ros_publish_time_ns"}`);
  lines.push(`Pose MCAP：${evidence.mcap_count ?? 0} · 模型动作不作为实测 EE：${evidence.model_actions_are_not_measured_ee === true ? "是" : "未知"}`);
  output.textContent = lines.join("\n");
}

async function saveScore() {
  if (state.scoreOperationPending || state.finalizeOperationPending || state.reviewOperationPending) return;
  const sessionId = state.current?.id;
  state.scoreOperationPending = true;
  let scoreSaved = false;
  const button = $("#saveScore");
  busy(button, true, "保存评分并归档中…");
  renderScoreActions();
  renderMotionState();
  try {
    const taskSuccessValue = $("#taskSuccess").value;
    const recoveryValue = $("#recoverySuccess").value;
    const response = await api("/api/rollouts/score", {
      method: "POST",
      body: {
        sessionId,
        taskId: state.current?.taskId,
        rollout: state.current?.rollout,
        objective: {
          taskSuccess: taskSuccessValue === "" ? null : Number(taskSuccessValue),
          subgoals: $$("[data-score-subgoal]").map((input) => input.checked),
          recoverySuccess: recoveryValue === "" ? null : Number(recoveryValue),
          collisionEvent: $("#collisionEvent").checked,
          safetyEvent: $("#safetyEvent").checked,
          interventionCount: Number($("#interventionCount").value),
          retryCount: Number($("#retryCount").value),
          notes: $("#objectiveNotes").value.trim(),
        },
        evaluators: collectEvaluators(),
      },
    });
    scoreSaved = true;
    const summary = `评分已保存：Subgoal ${(response.score.objective.subgoalProgress * 100).toFixed(1)}%，`
      + `主观均分 ${response.score.humanEvaluation.overallAverage.toFixed(2)}。`;
    await Promise.all([refreshSession(), loadRecordings()]);
    if (state.current?.id !== sessionId) throw new Error("当前评测已改变，请从记录列表核对原记录。");
    return await finalizePackage({scoreSaved: true, expectedSessionId: sessionId, successPrefix: summary});
  } catch (error) {
    toast(scoreSaved ? `评分已保存，归档未完成。请重试“生成完整性清单”。${error.message}`
      : `评分未保存：${error.message}`, true, 10000);
    return false;
  } finally {
    state.scoreOperationPending = false;
    busy(button, false);
    renderScoreActions();
    renderReviewActions();
    renderMotionState();
  }
}

async function finalizePackage({scoreSaved = false, expectedSessionId = null, successPrefix = ""} = {}) {
  if (state.finalizeOperationPending || state.reviewOperationPending
    || (state.scoreOperationPending && !scoreSaved)) return false;
  if (expectedSessionId && state.current?.id !== expectedSessionId) {
    toast("评分已保存，但当前评测已改变；没有归档其他记录，请从记录列表核对。", true, 10000);
    return false;
  }
  state.finalizeOperationPending = true;
  const button = $("#finalizePackage");
  busy(button, true, "检查文件…");
  renderScoreActions();
  renderMotionState();
  try {
    const response = await api("/api/rollouts/finalize", {method: "POST", body: {}});
    const index = response.packageIndex;
    toast(index.complete
      ? `${successPrefix}本机归档完整，共 ${index.files.length} 个文件。`
      : `${scoreSaved ? "评分已保存，" : ""}归档完整性未通过；完整性清单已生成，但录制或元数据仍有缺项：${JSON.stringify(index.checks)}`,
      !index.complete,
      9000
    );
    await Promise.all([refreshSession(), loadRecordings()]);
    renderLayoutChoices();
    return index.complete === true;
  } catch (error) {
    toast(`${scoreSaved ? "评分已保存，" : ""}归档未完成；请重试“生成完整性清单”。${error.message}`, true, 10000);
    return false;
  } finally {
    state.finalizeOperationPending = false;
    busy(button, false);
    renderScoreActions();
    renderReviewActions();
    renderMotionState();
  }
}

async function closeUnstarted() {
  if (state.closeUnstartedPending) return;
  state.closeUnstartedPending = true;
  const button = $("#closeUnstarted");
  busy(button, true, "排除中…");
  try {
    await api("/api/rollouts/close-unstarted", {
      method: "POST",
      body: {sessionId: state.current?.id, reason: "setup_failed_before_execution"},
    });
    toast("未执行的评测已排除，失败记录已保留；可以重新准备下一次评测。");
    await Promise.all([refreshSession(), loadRecordings()]);
    renderLayoutChoices();
  } catch (error) {
    toast(error.message, true, 9000);
  } finally {
    state.closeUnstartedPending = false;
    busy(button, false);
  }
}

function reviewOperationsBusy() {
  const controller = state.motion?.controller;
  const stationaryHold = controller?.homing === false && controller.holding === true
    && controller.available === true && controller.holdingAtTarget === true && controller.holdingError === null;
  const armBusy = Boolean(controller && (controller.homing !== false
    || (controller.holding !== false && !stationaryHold)));
  return state.reviewOperationPending || state.scoreOperationPending || state.finalizeOperationPending
    || state.startPending || state.directStopPending || state.returnStopPending
    || state.clientRunning || motionBusy() || armBusy || state.current?.recordingStarted;
}

function canDeferReview() {
  return state.reviewDeferralSupported && ["stopped", "client_failed"].includes(state.current?.status) && Boolean(state.current?.id)
    && !reviewOperationsBusy();
}

function canResumeReview(record) {
  return state.reviewDeferralSupported && record?.status === "awaiting_review"
    && Boolean(record.package && record.sessionId) && !reviewOperationsBusy()
    && (!state.current || state.current.status === "finalized");
}

function renderReviewActions() {
  $("#deferredReviewActions").hidden = !state.reviewDeferralSupported || !["stopped", "client_failed"].includes(state.current?.status);
  $("#deferReview").disabled = !canDeferReview();
  $("#deferReview").title = canDeferReview() ? "保留原模型与完整记录，稍后恢复评分"
    : "执行、录制、归位结束，机械臂静止后可暂存待评分";
  $$('[data-resume-review]').forEach((button) => {
    const record = state.recordings.find((item) => item.package === button.dataset.resumeReview);
    button.disabled = !canResumeReview(record);
    button.title = canResumeReview(record) ? "恢复这条原始记录，仅补充人工评分"
      : (!state.reviewDeferralSupported ? "等待支持待评分恢复的服务"
        : "先处理当前记录，并等待执行、录制、归位结束，机械臂静止");
  });
}

async function deferReview() {
  if (!canDeferReview()) return toast("当前记录不能暂存；请确认执行、录制、归位结束，机械臂静止。", true);
  const sessionId = state.current.id;
  if (!confirm("确认暂存这条未评分记录？原模型、录制数据和失败记录会保留在本机。"
    + "暂存后可继续本地评测；以后从记录列表恢复评分，完成评分与完整性清单后才能上传。")) return;
  state.reviewOperationPending = true;
  const button = $("#deferReview");
  busy(button, true, "暂存中…");
  renderReviewActions();
  renderMotionState();
  try {
    const response = await api("/api/rollouts/defer-review", {
      method: "POST", body: {sessionId, confirm: true, reason: "操作员暂存未评分记录，继续本地评测，稍后恢复评分"},
    });
    updateSessionView(response);
    toast("已在本机暂存为待评分，可继续准备下一次评测；请稍后从记录列表恢复评分。", false, 9000);
    await Promise.all([refreshSession(), loadRecordings()]);
  } catch (error) {
    toast(error.message, true, 9000);
  } finally {
    state.reviewOperationPending = false;
    busy(button, false);
    renderReviewActions();
    renderMotionState();
  }
}

async function resumeReview(record, button) {
  if (!canResumeReview(record)) return toast("请先处理当前记录，并等待执行、录制、归位结束，机械臂静止。", true);
  if (!confirm(`恢复 ${record.package} 的原始记录进行评分？这会保留该次评测的模型和数据。`)) return;
  state.reviewOperationPending = true;
  busy(button, true, "恢复中…");
  renderReviewActions();
  renderMotionState();
  try {
    const response = await api(`/api/recordings/${encodeURIComponent(record.package)}/resume-review`, {
      method: "POST", body: {sessionId: record.sessionId, confirm: true},
    });
    resetScoreForm();
    updateSessionView(response);
    toast("已恢复原记录，请按该次实际执行结果填写评分；评分归档后才能上传。", false, 9000);
    await Promise.all([refreshSession(), loadRecordings()]);
    $("#stage-score").scrollIntoView({behavior: "smooth"});
  } catch (error) {
    toast(error.message, true, 9000);
  } finally {
    state.reviewOperationPending = false;
    busy(button, false);
    renderReviewActions();
    renderMotionState();
  }
}

async function loadLayouts() {
  const response = await api("/api/layouts");
  const nextLayouts = response.layouts || [];
  const signature = nextLayouts.map((item) => [
    item.id, item.taskId, item.evaluationSet, item.rollout, item.revision, item.createdAt,
  ].join("\u001f")).join("\u001e");
  const changed = signature !== state.layoutSignature;
  state.layoutSignature = signature;
  if (!changed) return false;
  state.layouts = nextLayouts;
  state.evaluationSets = response.evaluationSets;
  renderEvaluationSets();
  renderRollouts();
  renderLayoutChoices();
  return true;
}

function renderRecordings() {
  const tbody = $("#recordingsBody");
  tbody.replaceChildren();
  if (!state.recordings.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 8;
    cell.textContent = "尚无本工具生成的 recording package。";
    row.append(cell);
    tbody.append(row);
    if ($("#selectAllRecordings")) $("#selectAllRecordings").checked = false;
    return;
  }
  for (const record of state.recordings) {
    const row = document.createElement("tr");
    const selectCell = document.createElement("td");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.className = "recording-select";
    checkbox.dataset.package = record.package || "";
    checkbox.disabled = !record.package || record.status !== "finalized";
    selectCell.append(checkbox);
    row.append(selectCell);
    const values = [
      prettyTime(record.createdAt),
      `${record.task?.id || "—"} · ${record.rollout?.code || "—"}`,
      record.model?.id || "—",
      record.status === "awaiting_review" ? "待评分（本机暂存）" : (record.status || "—"),
      record.score
        ? `Success ${record.score.taskSuccess} · ${(record.score.subgoalProgress * 100).toFixed(0)}% · Human ${record.score.humanAverage}`
        : (record.status === "awaiting_review" ? "待恢复评分，尚不能归档上传" : "未评分"),
      record.path || "—",
    ];
    values.forEach((value, index) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (index === 3) {
        cell.classList.add("state-text");
        cell.classList.add(["finalized", "scored"].includes(record.status)
          ? "ok" : (String(record.status).includes("failed") ? "bad" : "warn"));
        if (record.status === "awaiting_review") {
          cell.title = [record.review?.reason, record.review?.deferredAt ? `暂存于 ${prettyTime(record.review.deferredAt)}` : ""]
            .filter(Boolean).join("；");
        }
      }
      if (index === 5) cell.className = "path";
      row.append(cell);
    });
    const actions = document.createElement("td");
    const replay = document.createElement("button");
    replay.type = "button";
    replay.textContent = "查看 trace";
    replay.disabled = record.status !== "finalized";
    replay.onclick = () => replayRecording(record.package, replay);
    actions.append(replay);
    if (record.status === "awaiting_review") {
      const resume = document.createElement("button");
      resume.type = "button";
      resume.textContent = "恢复评分";
      resume.dataset.resumeReview = record.package;
      resume.disabled = !canResumeReview(record);
      resume.onclick = () => resumeReview(record, resume);
      actions.append(resume);
    }
    row.append(actions);
    tbody.append(row);
  }
  if ($("#selectAllRecordings")) $("#selectAllRecordings").checked = false;
  renderReviewActions();
}

function selectedRecordingPackages() {
  return $$(".recording-select:checked")
    .filter((input) => !input.disabled && state.recordings.some((record) =>
      record.package === input.dataset.package && record.status === "finalized"))
    .map((input) => input.dataset.package)
    .filter(Boolean);
}

async function uploadSelectedRecordings() {
  const packages = selectedRecordingPackages();
  const remoteDir = $("#archiveRemoteDir").value.trim();
  if (!packages.length) return toast("请先选择要上传的 finalized recording。", true);
  if (!remoteDir) return toast("请填写远端归档目录。", true);
  if (!confirm(`确认上传 ${packages.length} 个 recording 到 ${remoteDir}？`)) return;
  const button = $("#uploadSelectedRecordings");
  busy(button, true, "上传中…");
  try {
    const response = await api("/api/recordings/upload", {
      method: "POST",
      body: {packages, remoteDir, confirm: true},
    });
    toast(`已上传 ${response.uploaded.length} 个 package。`, false, 7000);
  } catch (error) {
    toast(error.message, true, 9000);
  } finally {
    busy(button, false);
  }
}

async function deleteSelectedRecordings() {
  const packages = selectedRecordingPackages();
  if (!packages.length) return toast("请先选择要删除的 recording。", true);
  if (!confirm(`确认从本机永久删除 ${packages.length} 个 finalized recording？远端副本不会删除。`)) return;
  const button = $("#deleteSelectedRecordings");
  busy(button, true, "删除中…");
  const failures = [];
  try {
    for (const packageName of packages) {
      try {
        await api(`/api/recordings/${encodeURIComponent(packageName)}`, {
          method: "DELETE",
          body: {confirm: true},
        });
      } catch (error) {
        failures.push(`${packageName}: ${error.message}`);
      }
    }
    await loadRecordings();
    if (failures.length) toast(`部分删除失败：${failures.join("；")}`, true, 9000);
    else toast(`已删除 ${packages.length} 个本地 package。`);
  } finally {
    busy(button, false);
  }
}

async function replayRecording(packageName, button) {
  if (!packageName) return;
  busy(button, true, "读取中…");
  try {
    const response = await api(`/api/recordings/${encodeURIComponent(packageName)}/replay`);
    const lines = response.trace.slice(0, 120).map((item) =>
      JSON.stringify({step: item.step, interface: item.interface, actionDim: item.actionDim, executed: item.executed, ts: item.ts})
    );
    $("#replayOutput").textContent = [
      `package: ${response.package}`,
      `readOnly: ${response.readOnly} · actionReplay: ${response.actionReplay}`,
      `trace: ${response.trace.length}${response.truncated ? "+" : ""} · raw: ${response.rawFiles.length} files`,
      ...lines,
    ].join("\n") || "该 package 没有 client trace。";
    toast(`已读取 ${packageName} 的只读 trace。`, false, 3000);
  } catch (error) {
    toast(error.message, true, 8000);
  } finally {
    busy(button, false);
  }
}

async function loadRecordings() {
  try {
    const response = await api("/api/recordings");
    state.recordings = response.recordings;
    renderRecordings();
  } catch (error) {
    toast(error.message, true);
  }
}

function stopBlink() {
  if (state.blinkTimer) clearInterval(state.blinkTimer);
  state.blinkTimer = null;
  $("#layoutReference").style.visibility = "visible";
  $("#blinkReference").classList.remove("primary");
}

function layoutToolUrl() {
  const protocol = window.location.protocol === "file:" ? "http:" : window.location.protocol;
  const host = window.location.hostname || "127.0.0.1";
  return `${protocol}//${host}:${LAYOUT_PORT}/`;
}

function setupNavigation() {
  $$(".stage-nav button").forEach((button) => {
    button.onclick = () => document.querySelector(`#${button.dataset.target}`)
      .scrollIntoView({behavior: "smooth"});
  });
  const observer = new IntersectionObserver((entries) => {
    const visible = entries
      .filter((entry) => entry.isIntersecting)
      .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
    if (!visible) return;
    $$(".stage-nav button").forEach((button) => {
      button.classList.toggle("active", button.dataset.target === visible.target.id);
    });
  }, {rootMargin: "-80px 0px -55% 0px", threshold: [0, .2, .5]});
  $$(".stage").forEach((section) => observer.observe(section));
}

function bindEvents() {
  $("#clientScript").onchange = setupActionInterfaceControl;
  $("#refreshAll").onclick = async () => {
    await Promise.all([refreshInfrastructure(true), refreshSession(true), loadLayouts(), loadRecordings(), loadEvaluationGroups()]);
    toast("状态已刷新。", false, 2200);
  };
  $("#saveSettings").onclick = async () => {
    const button = $("#saveSettings");
    busy(button, true, "保存中…");
    try { await saveConfiguration(true); }
    catch (error) { toast(error.message, true); }
    finally { busy(button, false); }
  };
  $("#testA800").onclick = () => performA800("test", $("#testA800"));
  $("#startA800").onclick = ROBOT_CODE === "songling" ? applyBaselineSelection
    : () => performA800("start", $("#startA800"));
  if ($("#switchA800")) $("#switchA800").onclick = () => switchA800($("#switchA800"));
  if (ROBOT_CODE === "songling" && $("#baselineModel")) {
    $("#baselineModel").onchange = () => {
      setBaselineDraft($("#baselineModel").value);
      renderBaselineChoices();
      renderMotionState();
    };
    $("#baselineCheckpoint").onchange = () => {
      setBaselineDraft($("#baselineModel").value, $("#baselineCheckpoint").value);
      renderBaselineControls();
      renderMotionState();
    };
    $("#refreshModels").onclick = async () => {
      if (state.modelCatalogPending || state.modelOperationPending) return;
      try {
        await saveBaselineConnection();
        await loadModelCatalog(true);
      } catch (error) { toast(error.message, true, 8000); }
    };
  }
  if (PYRUA_ONLY && $("#pyruaBSelect")) {
    $("#pyruaPlanner").onchange = () => {
      state.pyruaPlanner = $("#pyruaPlanner").value;
      toast(`下一次评测使用 ${state.pyruaPlanner === "codex" ? "Codex gpt-6.2-sol · high" : "DeepSeek Flash · high"}。`, false, 3000);
    };
    $("#pyruaBSelect").onclick = () => {
      state.pyruaCondition = "B";
      renderLoadedModel();
      renderMotionState();
      toast("已选择 PyRUA-Lean B。下一次启动将使用 B · 无 ACWM。", false, 3000);
    };
    $("#pyruaCSelect").onclick = () => {
      state.pyruaCondition = "C";
      renderLoadedModel();
      renderMotionState();
      toast("已选择 PyRUA-Lean C v7。下一次启动将使用 C · LingBot-VA forecast。", false, 3000);
    };
  }
  $("#stopA800").onclick = async () => {
    if (!confirm("只会停止本工具启动的 A800 SSH / server 进程。确认继续？")) return;
    await performA800("stop", $("#stopA800"));
  };
  $$(".service-actions [data-service]").forEach((button) => {
    button.onclick = () => startService(button.dataset.service, button);
  });
  $("#startAllServices").onclick = () => startService(null, $("#startAllServices"));
  $("#openLayoutTool").onclick = () => {
    const opened = window.open(layoutToolUrl(), "_blank", "noopener");
    if (!opened) toast(`无法自动打开布局工具，请访问 ${layoutToolUrl()}`, true, 8000);
  };
  $("#refreshLayouts").onclick = async () => {
    const button = $("#refreshLayouts");
    busy(button, true, "刷新中…");
    try {
      await loadLayouts();
      renderEvaluationSets();
      renderRollouts();
      renderLayoutChoices();
      toast("Layout 列表已刷新。", false, 2200);
    } catch (error) {
      toast(error.message, true, 8000);
    } finally {
      busy(button, false);
    }
  };
  $("#uploadSelectedRecordings").onclick = uploadSelectedRecordings;
  $("#deleteSelectedRecordings").onclick = deleteSelectedRecordings;
  $("#selectAllRecordings").onchange = () => {
    $$(".recording-select").forEach((input) => { input.checked = !input.disabled && $("#selectAllRecordings").checked; });
  };

  $("#taskSelect").onchange = () => {
    state.taskId = $("#taskSelect").value;
    state.instructionDraft = null;
    state.instructionDraftKey = null;
    state.subgoalEvents.clear();
    renderEvaluationSets();
    renderRollouts();
    renderRolloutDetails();
    renderLayoutChoices();
    renderChecklist();
    renderSubgoals();
  };
  $("#promptText").oninput = () => {
    const rollout = currentRollout();
    if (!rollout) return;
    state.instructionDraftKey = `${state.taskId}:${rollout.rollout}`;
    state.instructionDraft = $("#promptText").value;
  };
  $("#evaluationSetSelect").onchange = () => {
    renderRollouts();
    renderLayoutChoices();
  };
  $("#layoutSelect").onchange = applySelectedLayout;
  // Reset checklist confirmation was removed from the operator flow.
  $("#overlayAlpha").oninput = () => {
    const value = Number($("#overlayAlpha").value);
    $("#alphaLabel").textContent = `${value}%`;
    $("#layoutReference").style.opacity = value / 100;
  };
  $("#blinkReference").onclick = () => {
    if (!$("#layoutReference").src) return toast("当前没有 layout 参考图。", true);
    if (state.blinkTimer) return stopBlink();
    $("#blinkReference").classList.add("primary");
    state.blinkTimer = setInterval(() => {
      const image = $("#layoutReference");
      image.style.visibility = image.style.visibility === "hidden" ? "visible" : "hidden";
    }, 450);
  };
  $("#startRollout").onclick = startRollout;
  $("#stopRollout").onclick = stopRollout;
  $("#emergencyStop").onclick = directStop;
  $$("[data-event]").forEach((button) => {
    button.onclick = () => recordEvent(button.dataset.event);
  });
  $("#saveScore").onclick = saveScore;
  $("#finalizePackage").onclick = finalizePackage;
  $("#closeUnstarted").onclick = closeUnstarted;
  $("#deferReview").onclick = deferReview;
  $("#refreshRecordings").onclick = loadRecordings;
}

async function initialize() {
  setupNavigation();
  renderEvaluators();
  bindEvents();
  try {
    const [taskData, configData, layoutData, recordingData, sessionData] = await Promise.all([
      api("/api/tasks"),
      api("/api/config"),
      api("/api/layouts"),
      api("/api/recordings"),
      api("/api/rollouts/status"),
    ]);
    state.tasks = taskData;
    state.layouts = layoutData.layouts;
    state.layoutSignature = (layoutData.layouts || []).map((item) => [
      item.id, item.taskId, item.evaluationSet, item.rollout, item.revision, item.createdAt,
    ].join("\u001f")).join("\u001e");
    state.evaluationSets = layoutData.evaluationSets;
    state.recordings = recordingData.recordings;
    fillConfiguration(configData.config);
    renderTaskSelector();
    renderEvaluationSets();
    renderRollouts();
    renderRolloutDetails();
    renderLayoutChoices();
    renderChecklist();
    renderSubgoals();
    renderRecordings();
    updateSessionView(sessionData);
    setupLivePreviews();
    await Promise.all([refreshInfrastructure(false), loadEvaluationGroups()]);
  } catch (error) {
    toast(`初始化失败：${error.message}`, true, 12000);
  }
  state.elapsedTimer = setInterval(updateClock, 1000);
  setInterval(() => { if (!document.hidden) refreshSession(false); }, 2500);
  setInterval(() => { if (!document.hidden) refreshInfrastructure(false); }, 9000);
  // The layout generator is a separate tool and cannot push into this page.
  // Poll only while no rollout is locked; a new saved revision is then picked
  // up without requiring a manual refresh.
  setInterval(async () => {
    if (document.hidden || (state.current && state.current.status !== "finalized")) return;
    try {
      if (await loadLayouts()) toast("检测到新的 Layout，已自动刷新并选择最新 Revision。", false, 3200);
    } catch (_) {
      // Keep the evaluation page usable when the layout service is temporarily unavailable.
    }
  }, 3000);
  window.addEventListener("focus", async () => {
    if (state.current && state.current.status !== "finalized") return;
    try {
      if (await loadLayouts()) toast("Layout 已刷新。", false, 2200);
    } catch (_) {}
  });
}

initialize();
