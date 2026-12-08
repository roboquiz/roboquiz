"use strict";

// Offline DOM/API tests only. No HTTP, ROS, services or actuator commands.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../static/app.js"), "utf8")
  .replace(/initialize\(\);\s*$/, "");

function harness() {
  const elements = new Map();
  function makeElement(tag = "div") {
    return {
      tagName: tag, textContent: "", children: [], disabled: false, hidden: false,
      className: "", title: "", dataset: {}, value: "", checked: false, options: [], style: {},
      classList: {add() {}, remove() {}, toggle() {}},
      append(...items) { this.children.push(...items); },
      replaceChildren(...items) { this.children = [...items]; },
      scrollIntoView() {},
    };
  }
  function element(selector) {
    if (!elements.has(selector)) elements.set(selector, makeElement());
    return elements.get(selector);
  }
  function all() {
    const result = [];
    function visit(el) { result.push(el); el.children.forEach(visit); }
    for (const el of elements.values()) visit(el);
    return result;
  }
  const context = {
    document: {
      body: {dataset: {robot: "songling"}}, createElement: makeElement,
      querySelector: selector => selector.startsWith("meta[") ? {content: "test"} : element(selector),
      querySelectorAll(selector) {
        if (selector === "[data-resume-review]") return all().filter(el => el.dataset.resumeReview);
        if (selector.startsWith(".recording-select")) return all().filter(el =>
          el.className === "recording-select" && (!selector.includes(":checked") || el.checked));
        return [];
      },
    },
    setTimeout: () => 0, setInterval: () => 0, clearInterval() {},
    calls: [], notices: [], confirmations: [],
  };
  context.confirm = message => { context.confirmations.push(message); return true; };
  vm.createContext(context);
  const run = script => vm.runInContext(script, context);
  run(source);
  run(`
    state.config = {client: {arguments: ['--execute-actions']}, a800: {checkpoint: '/new/pi05'}, armMotion: {}};
    state.reviewDeferralSupported = true;
    state.motion = {available: true, configured: true, enabled: true, state: 'idle',
      stopModes: ['direct', 'return_home'], controller: {available: true, holding: false, homing: false}};
    state.current = {id: 'session-old', status: 'stopped', recordingStarted: false, taskId: 'T2',
      rollout: 1, rolloutCode: 'ID1-L1', modelId: '/old/openwam', packagePath: '/recordings/old'};
    refreshSession = async () => {};
    loadRecordings = async () => {};
    toast = (message, error) => notices.push({message, error});
  `);
  context.api = async (url, options) => {
    context.calls.push({url, options});
    return {success: true, current: null, reviewDeferralSupported: true, client: {running: false}};
  };
  return {context, run, element, all};
}

const pendingRecord = {
  package: "old-package", sessionId: "session-old", status: "awaiting_review", scoreStatus: "unscored",
  model: {id: "/old/openwam"}, task: {id: "T2"}, rollout: {code: "ID1-L1"},
  review: {reason: "稍后评分", deferredAt: "2026-11-12T21:00:00+08:00"},
};

test("defer is capability gated and only a fully stopped session can be selected", () => {
  const {run, element, context} = harness();
  run("renderReviewActions()");
  assert.equal(element("#deferredReviewActions").hidden, false);
  assert.equal(element("#deferReview").disabled, false);
  for (const setup of ["state.current.status = 'running'", "state.current.status = 'setup_failed'",
    "state.current.recordingStarted = true", "state.motion.controller.holding = true",
    "state.motion.controller.homing = true", "state.clientRunning = true", "state.startPending = true"]) {
    const item = harness();
    item.run(`${setup}; renderReviewActions()`);
    assert.equal(item.element("#deferReview").disabled, true, setup);
  }
  run("state.reviewDeferralSupported = false; renderReviewActions()");
  assert.equal(element("#deferredReviewActions").hidden, true);
  assert.equal(context.calls.length, 0);
});

test("a stopped failed client can defer its intact record without robot or score requests", async () => {
  const {run, context, element} = harness();
  run("state.current.status = 'client_failed'; state.motion.state = 'home_failed'; renderReviewActions()");
  assert.equal(element("#deferredReviewActions").hidden, false);
  assert.equal(element("#deferReview").disabled, false);
  await run("deferReview()");
  assert.deepEqual(context.calls.map(call => call.url), ["/api/rollouts/defer-review"]);
  assert.equal(run("state.current"), null);
  assert.equal(run("state.motion.state"), "home_failed");
});

test("explicit defer sends only metadata disposition and never submits a score or robot request", async () => {
  const {run, context} = harness();
  await run("deferReview()");
  assert.equal(context.calls.length, 1);
  assert.equal(context.calls[0].url, "/api/rollouts/defer-review");
  assert.equal(context.calls[0].options.body.sessionId, "session-old");
  assert.equal(context.calls[0].options.body.confirm, true);
  assert.match(context.calls[0].options.body.reason, /未评分/);
  assert.equal(run("state.current"), null);
  assert.equal(run("state.config.a800.checkpoint"), "/new/pi05");
  assert.equal(run("state.reviewOperationPending"), false);
  assert.match(context.confirmations[0], /保留在本机/);
});

test("healthy fixed hold permits defer and resume without releasing the hold", async () => {
  const {run, context} = harness();
  context.record = pendingRecord;
  run(`state.motion.controller = {available: true, homing: false, holding: true,
    holdingAtTarget: true, holdingError: null};`);
  assert.equal(run("canDeferReview()"), true);
  await run("deferReview()");
  assert.equal(run("state.motion.controller.holding"), true);
  assert.equal(run("canResumeReview(record)"), true);
  await run("resumeReview(record, document.querySelector('#resume'))");
  assert.equal(run("state.motion.controller.holding"), true);
  assert.deepEqual(context.calls.map(call => call.url),
    ["/api/rollouts/defer-review", "/api/recordings/old-package/resume-review"]);
});

test("active home, unhealthy hold, unreached hold and unknown hold status block both review operations", async () => {
  const cases = [
    {homing: true}, {holdingAtTarget: false}, {available: false},
    {holdingError: "tracking fault"}, {holdingError: ""},
    {holdingError: undefined}, {homing: undefined}, {holding: undefined},
  ];
  for (const change of cases) {
    const {run, context, element} = harness();
    context.record = pendingRecord;
    context.controller = {available: true, homing: false, holding: true,
      holdingAtTarget: true, holdingError: null, ...change};
    run("state.motion.controller = controller; renderReviewActions()");
    assert.equal(run("canDeferReview()"), false, JSON.stringify(change));
    assert.equal(element("#deferReview").disabled, true);
    await run("deferReview()");
    run("state.current = null");
    assert.equal(run("canResumeReview(record)"), false, JSON.stringify(change));
    await run("resumeReview(record, document.querySelector('#resume'))");
    assert.equal(context.calls.length, 0);
  }
  const active = harness();
  active.context.record = pendingRecord;
  active.run(`state.motion.state = 'returning_home';
    state.motion.controller = {available: true, homing: false, holding: true,
      holdingAtTarget: true, holdingError: null};`);
  assert.equal(active.run("canDeferReview()"), false);
  active.run("state.current = null");
  assert.equal(active.run("canResumeReview(record)"), false);
});

test("declining confirmation or backend failure cannot discard the original session", async () => {
  const declined = harness();
  declined.context.confirm = () => false;
  await declined.run("deferReview()");
  assert.equal(declined.context.calls.length, 0);
  assert.equal(declined.run("state.current.id"), "session-old");
  const failed = harness();
  failed.context.api = async () => { throw new Error("recording conversion is active"); };
  await failed.run("deferReview()");
  assert.equal(failed.run("state.current.status"), "stopped");
  assert.equal(failed.run("state.current.modelId"), "/old/openwam");
  assert.equal(failed.run("state.reviewOperationPending"), false);
  assert.match(failed.context.notices[0].message, /conversion/);
});

test("awaiting-review row is visibly unscored and cannot be selected for upload or deletion", async () => {
  const {run, context, all} = harness();
  context.record = pendingRecord;
  run("state.current = null; state.recordings = [record]; renderRecordings()");
  const checkbox = all().find(el => el.className === "recording-select");
  assert(checkbox.disabled);
  checkbox.checked = true; // Even a stale select-all cannot bypass this filter.
  assert.equal(run("selectedRecordingPackages().length"), 0);
  const resume = all().find(el => el.dataset.resumeReview);
  assert.equal(resume.textContent, "恢复评分");
  assert.equal(resume.disabled, false);
  assert(all().some(el => el.textContent === "待评分（本机暂存）"));
  assert(all().some(el => /尚不能归档上传/.test(el.textContent)));
  await run("uploadSelectedRecordings()");
  await run("deleteSelectedRecordings()");
  assert.equal(context.calls.length, 0);
});

test("resume retains the original session and resets the requested score defaults", async () => {
  const {run, context, element} = harness();
  context.record = pendingRecord;
  run("state.current = null; state.recordings = [record]");
  element("#taskSuccess").value = "1";
  context.api = async (url, options) => {
    context.calls.push({url, options});
    return {success: true, reviewDeferralSupported: true, client: {running: false}, current: {
      id: "session-old", status: "stopped", taskId: "T2", rollout: 1,
      rolloutCode: "ID1-L1", modelId: "/old/openwam", recordingStarted: false,
    }};
  };
  await run("resumeReview(record, document.querySelector('#resume'))");
  assert.equal(context.calls.length, 1);
  assert.equal(context.calls[0].url, "/api/recordings/old-package/resume-review");
  assert.equal(context.calls[0].options.body.sessionId, "session-old");
  assert.equal(context.calls[0].options.body.confirm, true);
  assert.equal(run("state.current.modelId"), "/old/openwam");
  assert.equal(run("state.config.a800.checkpoint"), "/new/pi05");
  assert.equal(element("#taskSuccess").value, "0");
  assert.equal(element("#finalizePackage").disabled, true);
  assert.equal(element("#saveScore").disabled, false);
});

test("resume cannot overwrite any active unfinalized session", async () => {
  const {run, context} = harness();
  context.record = pendingRecord;
  await run("resumeReview(record, document.querySelector('#resume'))");
  assert.equal(context.calls.length, 0);
  assert.equal(context.confirmations.length, 0);
  assert.equal(run("state.current.id"), "session-old");
});

test("pending disposition blocks duplicate metadata requests and start but leaves direct stop available", async () => {
  const {run, context, element} = harness();
  let release;
  context.api = async (url, options) => {
    context.calls.push({url, options});
    return new Promise(resolve => { release = resolve; });
  };
  const first = run("deferReview()");
  await run("deferReview()");
  await run("startRollout()");
  assert.equal(context.calls.length, 1);
  assert.equal(element("#startRollout").disabled, true);
  assert.equal(element("#emergencyStop").disabled, false);
  release({success: true, current: null, reviewDeferralSupported: true, client: {running: false}});
  await first;
  assert.equal(run("state.reviewOperationPending"), false);
});
