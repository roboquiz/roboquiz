"use strict";
// Model picker behavior only: no real HTTP, ROS, server process, or arm command.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");
const source = fs.readFileSync(path.join(__dirname, "../static/app.js"), "utf8")
  .replace(/initialize\(\);\s*$/, "");

function harness(robot = "songling") {
  const elements = new Map();
  function node(tag = "div") {
    return {tagName: tag.toUpperCase(), value: "", textContent: "", disabled: false,
      className: "", title: "", dataset: {}, children: [], checked: false,
      replaceChildren() {this.children = [];}, append(child) {this.children.push(child);},
      scrollIntoView() {}, focus() {}};
  }
  function element(selector) {
    if (!elements.has(selector)) elements.set(selector, node());
    return elements.get(selector);
  }
  const context = {document: {body: {dataset: {robot}},
      querySelector: selector => selector.startsWith("meta[") ? {content: "test"} : element(selector),
      querySelectorAll: () => [], createElement: node},
    setTimeout: () => 0, setInterval: () => 0, clearInterval() {},
    calls: [], notices: [], confirm: () => {throw Error("unexpected confirmation");}};
  vm.createContext(context);
  const run = script => vm.runInContext(script, context);
  run(source);
  run(`state.config = {a800: {modelId:'xvla',checkpointId:'x30',checkpoint:'/x/30',remoteRepo:'/runtime/x',remotePort:8850,localPort:18850},
    client:{script:'/tools/agilex_eval_client/run.py',python:'/python',workdir:'/repo',arguments:['--execute-actions','--action-interface','eef'],
      profile:{actionInterface:'eef',controlFrequencyHz:'7.5',episodeHorizon:'1500',maxEpisodeSteps:'1500'},taskProfiles:{T2:{episodeHorizon:'1500'}}}};
    state.motion = {state:'idle'};
    state.infrastructure = {collectionServer:{status:{is_collecting:false}},policyServer:{health:{active:false},process:{running:false}}};
    state.modelCatalog = {stale:true,selected:{modelId:'xvla',checkpointId:'x30'},models:[
      {id:'xvla',name:'XVLA',actionInterface:'eef',checkpoints:[{id:'x30',label:'Step 30000',path:'/x/30',recommended:true}]},
      {id:'pi05',name:'π0.5',actionInterface:'joint',checkpoints:[{id:'p4',label:'Best 4000',path:'/p/4',recommended:true},{id:'p15',label:'Final 15000',path:'/p/15'}]},
      {id:'lingbot_vla',name:'LingBot-VLA',actionInterface:'joint',checkpoints:[{id:'l54',label:'54000 · 中间权重',path:'/l/54'}]}]};
    state.modelDraft = {modelId:'xvla',checkpointId:'x30'};
    toast = (message,error) => notices.push({message,error});
    refreshSession = async () => {}; refreshInfrastructure = async () => {};
    loadLayouts = async () => {};
  `);
  context.api = async (url, options) => {context.calls.push({url,options}); throw Error("unconfigured API");};
  return {run, context, element};
}

test("selecting model/checkpoint only edits draft; dynamic catalog retains intermediate labels", () => {
  const {run,context,element} = harness();
  run("setBaselineDraft('pi05'); renderBaselineChoices();");
  assert.equal(run("state.config.a800.modelId"), "xvla");
  assert.equal(run("state.modelDraft.checkpointId"), "p4");
  assert.equal(element("#baselineModel").children.length, 3);
  assert.match(element("#baselineInterface").textContent, /Joint/);
  assert.match(element("#baselineSelectionState").textContent, /待加载/);
  assert.equal(context.calls.length, 0);
  run("setBaselineDraft('lingbot_vla'); renderBaselineChoices();");
  assert.match(element("#baselineCheckpoint").children[0].textContent, /中间权重/);
});

test("Scale2Act waypoint diagnostic displays no interpolation and original timing", () => {
  const {run, element} = harness();
  run(`state.modelCatalog.models.push({id:'scale2act',name:'Scale2Act',actionInterface:'eef',
    chunkPlayback:'waypoints',checkpoints:[{id:'s5',label:'5000',path:'/s/5'}]});
    setBaselineDraft('scale2act','s5'); renderBaselineChoices();`);
  assert.match(element("#baselineCompatibility").textContent, /关闭软件插值/);
  assert.match(element("#baselineCompatibility").textContent, /10 Hz/);
  const profile = run(`interfaceProfile('eef',['--chunk-playback','waypoints',
    '--eef-command-mode','joint-ik','--control-frequency','10','--playback-time-scale','1',
    '--chunk-interp-factor','1','--chunk-blend-steps','0','--chunk-initial-blend-steps','0'])`);
  assert.equal(profile.actionPlayback, 'eef_joint_ik_waypoints');
  assert.equal(profile.commandPublishFrequencyHz, '10');
  assert.equal(profile.chunkExecutionSteps, 'full');
  assert.equal(profile.boundaryBlendSubsteps, '0');
  assert.equal(profile.initialBoundaryBlendSubsteps, '0');
});

test("a cached checkpoint list and selected model never imply a connected server", () => {
  const {run,element} = harness();
  run("state.loadedModel={checkpoint:'/x/30',checkpointIdentityVerified:false}; renderLoadedModel();");
  assert.match(element("#baselineCatalogStatus").textContent, /已记录/);
  assert.match(element("#baselineServerBadge").textContent, /未连接/);
  assert.doesNotMatch(element("#loadedModel").textContent, /\/x\/30/);
  run("state.loadedModel.checkpointIdentityVerified=true; renderLoadedModel();");
  assert.match(element("#baselineServerBadge").textContent, /未连接/);
});

test("an unapplied model draft cannot start a rollout with the previously loaded model", async () => {
  const {run,context} = harness();
  run("state.loadedModel={checkpoint:'/x/30',checkpointIdentityVerified:true};setBaselineDraft('pi05','p4');");
  assert.match(run("baselineRolloutBlockReason()"), /待加载/);
  await run("startRollout()");
  assert.equal(context.calls.length, 0);
  run("setBaselineDraft('xvla','x30')");
  assert.equal(run("baselineRolloutBlockReason()"), "");
  run("state.config.a800.checkpointId='changed-in-another-tab'");
  assert.match(run("baselineRolloutBlockReason()"), /待加载/);
});

test("catalog status and validation fields expose intermediate weights without duplicated recommendation labels", () => {
  const {run,element} = harness();
  run(`state.modelCatalog.models[2].checkpoints[0] = {id:'l54',label:'Step54000 · 推荐权重',path:'/l/54',
    status:'intermediate',recommended:true,validation:'夹爪输出曾越界'};
    setBaselineDraft('lingbot_vla');renderBaselineChoices();`);
  const label=element('#baselineCheckpoint').children[0].textContent;
  assert.match(label,/中间权重/);
  assert.equal(label.split('推荐').length,2);
  assert.match(element('#baselineValidationNote').textContent,/夹爪输出曾越界/);
});

test("server identity mismatch is distinguished from ordinary model loading", () => {
  const {run,element} = harness();
  run(`state.infrastructure.policyServer={process:{running:true},health:{active:false,identityMismatch:true,error:'checkpoint mismatch'}};
    renderBaselineControls();`);
  assert.match(element('#baselineServerBadge').textContent,/不匹配/);
  assert.match(element('#baselineLoadedCheckpoint').textContent,/checkpoint mismatch/);
});

test("motion, client, recording and unfinished review block model apply without invoking any API", async () => {
  const {run,context,element} = harness();
  for (const condition of ["state.clientRunning=true", "state.motion.state='returning_home'",
    "state.infrastructure.collectionServer.status.is_collecting=true", "state.current={status:'scored'}"]) {
    run("state.clientRunning=false;state.motion.state='idle';state.current=null;state.infrastructure.collectionServer.status.is_collecting=false;" + condition);
    run("renderBaselineControls()");
    assert(element("#startA800").disabled);
    await run("applyBaselineSelection()");
  }
  assert.equal(context.calls.length, 0);
});

test("apply sends only model and checkpoint IDs and updates config from backend response", async () => {
  const {run,context} = harness();
  run(`setBaselineDraft('pi05','p15');
    saveBaselineConnection=async()=>{calls.push({url:'saveExistingConfig',checkpoint:state.config.a800.checkpoint})};
    fillConfiguration=(config)=>{state.config=config}; loadModelCatalog=async()=>{};`);
  context.api = async (url,options) => {
    context.calls.push({url,options});
    return {config:{a800:{modelId:"pi05",checkpointId:"p15",checkpoint:"/p/15"},client:{}},
      selected:{modelId:"pi05",checkpointId:"p15"},process:{running:true}};
  };
  await run("applyBaselineSelection()");
  assert.equal(context.calls[0].checkpoint, "/x/30");
  assert.equal(context.calls[1].url, "/api/models/select");
  assert.deepEqual(JSON.parse(JSON.stringify(context.calls[1].options.body)), {modelId:"pi05",checkpointId:"p15",start:true});
  assert.equal(run("state.config.a800.modelId"), "pi05");
  assert.equal(run("state.loadedModel"), null);
  assert.equal(run("state.modelOperationPending"), false);
  assert.equal(context.calls.some(call=>/rollouts\/start|robot\/home/.test(call.url)), false);
});

test("failed apply keeps draft but rereads actual backend config; no false loaded identity", async () => {
  const {run,context,element} = harness();
  run(`setBaselineDraft('pi05'); saveBaselineConnection=async()=>{};
    fillConfiguration=config=>{state.config=config};
    state.loadedModel={checkpoint:'/x/30',checkpointIdentityVerified:false};`);
  context.api = async (url, options) => {
    context.calls.push({url,options});
    if (url === "/api/models/select") throw Error("SSH timeout");
    return {config:{a800:{modelId:"xvla",checkpoint:"/x/30"},client:{}}};
  };
  await run("applyBaselineSelection()");
  assert.equal(run("state.modelDraft.modelId"), "pi05");
  assert.equal(run("state.config.a800.modelId"), "xvla");
  assert.match(element("#baselineLoadedName").textContent, /尚未连接/);
  assert.equal(element("#baselineLogDetails").open, true);
  assert.equal(run("state.modelOperationPending"), false);
});

test("refresh failure preserves existing draft and explains cached list", async () => {
  const {run,context,element} = harness();
  run("setBaselineDraft('pi05','p15')");
  context.api = async () => {throw Error("remote unavailable");};
  await run("loadModelCatalog(true)");
  assert.equal(run("state.modelDraft.checkpointId"), "p15");
  assert.equal(run("state.modelCatalog.models.length"), 3);
  assert.match(element("#baselineCatalogStatus").textContent, /缓存列表/);
  assert.equal(run("state.modelCatalogPending"), false);
});

test("managed form cannot overwrite interface, preprocessing arguments or server paths", () => {
  const {run,element} = harness();
  for (const id of ["episodeHorizon","maxEpisodeSteps"]) element('#'+id).value='1200';
  element('#clientArguments').value='--action-interface joint';
  element('#actionInterface').value='joint';
  element('#checkpoint').value='/wrong/checkpoint';
  element('#remoteRepo').value='/wrong/runtime';
  const config=run("configurationFromForm()");
  assert.equal(config.a800.checkpoint,'/x/30');
  assert.equal(config.a800.remoteRepo,'/runtime/x');
  assert.equal(config.client.profile.actionInterface,'eef');
  assert.equal(config.client.arguments[2],'eef');
  assert.equal(config.client.profile.episodeHorizon,'1200');
  assert.equal(config.client.taskProfiles.T2.episodeHorizon,'1500');
});

test("baseline apply refreshes stale model config and only saves explicitly edited connection fields", async () => {
  const {run,context,element} = harness();
  const connection={sshTarget:'root@server',sshPort:4070,identityFile:'/key',device:'cuda:0',allowExternalServer:false};
  run(`Object.assign(state.config.a800,${JSON.stringify(connection)});fillConfiguration=config=>{state.config=config};`);
  for (const [key,value] of Object.entries(connection)) {
    if (typeof value==='boolean') element('#'+key).checked=value;
    else element('#'+key).value=String(value);
  }
  context.api=async(url,options)=>{
    context.calls.push({url,options});
    return {config:{a800:{...connection,modelId:'pi05',checkpoint:'/p/4'},client:{}}};
  };
  await run('saveBaselineConnection()');
  assert.equal(context.calls[0].url,'/api/config');
  assert.equal(context.calls[0].options,undefined);
  assert.equal(run('state.config.a800.modelId'),'pi05');
  element('#device').value='cuda:1';
  await run('saveBaselineConnection()');
  assert.deepEqual(JSON.parse(JSON.stringify(context.calls[1].options)),
    {method:'PUT',body:{config:{a800:{device:'cuda:1'}}}});
});

test("Tianyi retains its legacy interface and never queries Songling model catalog", async () => {
  const {run,context} = harness('tianyi');
  assert.equal(run("catalogManagedClient()"),false);
  await run("loadModelCatalog(true)");
  assert.equal(context.calls.length,0);
});
