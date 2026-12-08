"use strict";

// Offline UI checks: no network requests, ROS publishers or real player process.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../static/app.js"), "utf8")
  .replace(/initialize\(\);\s*$/, "");
const task = JSON.parse(fs.readFileSync(path.join(__dirname, "../tasks.json"), "utf8"))
  .tasks.find(item => item.id === "T1");
const rollouts = Object.entries(task.categories).flatMap(([category, entries]) =>
  entries.map(entry => ({...entry, category, categoryLabel: category, taskId: "T1"})))
  .map((entry, index) => ({...entry, rollout: index + 1}));

function harness() {
  const elements = new Map();
  function element(selector) {
    if (!elements.has(selector)) elements.set(selector, {
      value: "", checked: false, textContent: "", style: {}, dataset: {},
      readOnly: false, attrs: {}, setAttribute(name, value) {this.attrs[name] = value;},
      scrollIntoView() {},
    });
    return elements.get(selector);
  }
  const context = {
    document: {body: {dataset: {robot: "songling"}},
      querySelector: selector => selector.startsWith("meta[") ? {content: "test"} : element(selector),
      querySelectorAll: () => []},
    setTimeout: () => 0, setInterval: () => 0, clearInterval() {},
    rollouts, calls: [], notices: [], confirm: () => true,
  };
  vm.createContext(context);
  const run = script => vm.runInContext(script, context);
  run(source);
  run(`
    state.taskId = 'T1'; state.rollout = 1;
    state.config = {client: {arguments: ['--execute-actions']}};
    state.motion = {state: 'idle', emergencyStopLatched: false};
    currentRollout = () => rollouts[state.rollout - 1];
    currentTask = () => ({name: '按钮', requiredMaterials: []});
    renderMotionState = () => {};
    baselineRolloutBlockReason = () => '';
    motionInhibited = () => false;
    controllerUnavailable = () => false;
    canRecoverBeforeStart = () => false;
    motionBusy = () => false;
    selectedEvaluationSet = () => 't1_eval_23_v1';
    updateSessionView = () => {};
    resetScoreForm = () => {};
    refreshSession = async () => {};
    busy = () => {};
    toast = (message, error) => notices.push({message, error});
  `);
  context.api = async (url, options) => {context.calls.push({url, options}); return {current: null};};
  element("#layoutSelect").value = "layout-1";
  return {run, context, element};
}

test("all 23 T1 rollouts have automatic sequences, all five visual cases use RGBR", () => {
  const {run} = harness();
  const expected = ["RGBR", "GBRG", "BRGB", "RBGR", "GRBG",
    "RGBR", "RGBR", "RGBR", "RGBR", "RGBR",
    "RGBR", "RGBR", "RGBR", "RGBR", "RGBR",
    "RBRG", "GRGB", "BGBR", "RGRB", "GBGR", "RGBR", "RGBR", "RGBR"];
  assert.deepEqual(Array.from(run("rollouts.map(r => t1RgbSequence(r))")), expected);
  assert.equal(run("t1RgbSequence({category: 'visual_ood', rgbSequence: 'BBBB', setting: 'R→R'}, 'T1')"), "RGBR");
});

test("switching from ID2 to V3 replaces stale sequence and makes old template input readonly", () => {
  const {run, element} = harness();
  run("state.rollout = 2; renderRolloutDetails();");
  assert.equal(element("#rgbSequence").value, "GBRG");
  element("#rgbSequence").value = "YYYY";
  run("state.rollout = 8; renderRolloutDetails();");
  assert.equal(element("#rgbSequence").value, "RGBR");
  assert.equal(element("#rgbSequence").readOnly, true);
  assert.match(element("#rgbSequenceRow small").textContent, /无需手写/);
  assert.equal(element("#promptText").value, rollouts[7].prompt);
});

test("non-button tasks clear and hide sequence and presets can contain any positive length", () => {
  const {run, element} = harness();
  for (const taskId of ["T2", "T3"]) {
    run(`state.taskId = '${taskId}'; renderRolloutDetails();`);
    assert.equal(element("#rgbSequence").value, "");
    assert.equal(element("#rgbSequenceRow").style.display, "none");
  }
  assert.equal(run("t1RgbSequence({rgbSequence: 'r g b y r g b'}, 'T1')"), "RGBYRGB");
  assert.equal(run("t1RgbSequence({setting: 'sequence：R→G→B→Y→R→B'}, 'T1')"), "RGBYRB");
  assert.equal(run("t1RgbSequence({rgbSequence: 'R'}, 'T1')"), "R");
});

test("start payload uses current preset rather than stale DOM and leaves instruction unchanged", async () => {
  const {run, context, element} = harness();
  run("state.rollout = 8; renderRolloutDetails();");
  element("#rgbSequence").value = "GBRG";
  await run("startRollout()");
  assert.equal(context.calls.length, 1);
  assert.equal(context.calls[0].url, "/api/rollouts/start");
  assert.equal(context.calls[0].options.body.rgbSequence, "RGBR");
  assert.equal(context.calls[0].options.body.instruction, rollouts[7].prompt);
  assert(!context.calls[0].options.body.instruction.includes("RGBR"));
});

test("missing or invalid preset is not replaced with arbitrary user input", async () => {
  const {run, context, element} = harness();
  run("currentRollout = () => ({code: 'unknown', rollout: 1, setting: '未定义', prompt: 'Watch lights.'});");
  element("#rgbSequence").value = "RGBR";
  await run("startRollout()");
  assert.equal(context.calls.length, 0);
  assert.match(context.notices[0].message, /缺少有效的预设/);
  assert.equal(run("t1RgbSequence({rgbSequence:'RANDOM', setting:'R→G→B→R'}, 'T1')"), "");
});
