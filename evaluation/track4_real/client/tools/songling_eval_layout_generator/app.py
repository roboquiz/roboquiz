#!/usr/bin/env python3
"""Generate and replay 23 categorized object layouts for robot evaluation rollouts."""

import argparse
import base64
import binascii
import json
import re
import shutil
import socket
import struct
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template_string, request, send_from_directory


DEFAULT_TOPIC = "/camera_f/color/image_raw/compressed"
DEFAULT_LAYOUT_DIR = Path.home() / "songling_eval_layouts"
DEFAULT_REFERENCE_DIR = Path.home() / "songling_eval_reference_frames"
ROLLOUT_GROUPS = (
    {"key": "evaluation_id", "label": "实际评测 ID", "short": "ID", "count": 5},
    {"key": "visual_ood", "label": "Visual OOD", "short": "V", "count": 5},
    {"key": "semantic_ood", "label": "Semantic OOD", "short": "S", "count": 5},
    {"key": "behavior_ood", "label": "Behavior OOD", "short": "B", "count": 5},
    {"key": "failure_recover", "label": "Failure Recover", "short": "FR", "count": 3},
)
EVAL_TASKS = (
    {"id": "T1", "label": "电子指示灯—按钮面板"},
    {"id": "T2", "label": "毛巾两次对折"},
    {"id": "T3", "label": "语义引导果蔬拼图"},
)
EVAL_TASK_IDS = {task["id"] for task in EVAL_TASKS}
TOTAL_ROLLOUTS = sum(group["count"] for group in ROLLOUT_GROUPS)
MAX_IMAGE_BYTES = 20 * 1024 * 1024
LAYOUT_ID_PATTERN = re.compile(r"^[0-9A-Za-z_-]+$")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 70 * 1024 * 1024

frame_condition = threading.Condition()
latest_frame = None
latest_frame_seq = 0
latest_frame_time = 0.0
latest_ros_stamp = None
layout_save_lock = threading.Lock()
layout_root = DEFAULT_LAYOUT_DIR
reference_root = DEFAULT_REFERENCE_DIR
camera_topic = DEFAULT_TOPIC
robot_code = "songling"
robot_display = "Songling"


def rollout_descriptor(rollout):
    start = 1
    for group in ROLLOUT_GROUPS:
        end = start + group["count"] - 1
        if start <= rollout <= end:
            return {
                **group,
                "index": rollout - start + 1,
                "start": start,
                "end": end,
            }
        start = end + 1
    raise ValueError(f"Rollout 编号必须为 1–{TOTAL_ROLLOUTS}")


PAGE = r"""
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{{ robot_display }} Evaluation Layout Generator</title>
  <style>
    :root {
      color-scheme:dark;
      --bg:#07100e; --panel:#10201b; --panel2:#0a1713; --line:rgba(203,232,222,.16);
      --text:#edf7f3; --muted:#8fa9a0; --accent:#77e5b6; --accent2:#3ca57c;
      --warn:#f0b45f; --bad:#ff8580; --blue:#75b9ff;
      font-family:Inter,"Noto Sans SC","Microsoft YaHei",system-ui,sans-serif;
    }
    * { box-sizing:border-box; }
    body {
      margin:0; color:var(--text);
      background:radial-gradient(circle at 10% 0,rgba(54,195,143,.13),transparent 28%),var(--bg);
    }
    button,input,select,textarea { font:inherit; }
    button { cursor:pointer; }
    main { width:min(1560px,calc(100% - 32px)); margin:0 auto; padding:24px 0 42px; }
    header { display:flex; justify-content:space-between; align-items:end; gap:18px; margin-bottom:14px; }
    h1 { margin:0 0 5px; font-size:clamp(27px,4vw,45px); letter-spacing:-.04em; }
    h2,h3,p { margin-top:0; }
    h2 { margin-bottom:12px; font-size:16px; }
    h3 { margin-bottom:5px; font-size:14px; }
    .eyebrow,.step { margin:0 0 5px; color:var(--accent); font-size:10px; font-weight:800; letter-spacing:.15em; }
    .subtitle,.hint { margin:0; color:var(--muted); font-size:12px; }
    .top-status { display:flex; align-items:center; gap:10px; }
    .pill { display:flex; align-items:center; gap:7px; padding:8px 11px; color:var(--muted); background:var(--panel2); border:1px solid var(--line); border-radius:999px; font:11px monospace; }
    .pill i { width:8px; height:8px; border-radius:50%; background:var(--bad); }
    .pill.active i { background:var(--accent); box-shadow:0 0 9px var(--accent); }
    .panel { background:linear-gradient(145deg,rgba(18,38,32,.97),rgba(8,19,16,.97)); border:1px solid var(--line); border-radius:13px; }
    .setup { display:grid; grid-template-columns:1.25fr .9fr 1fr; gap:10px; padding:14px; margin-bottom:10px; }
    .setup-block { min-width:0; padding:2px 4px; }
    .setup-block + .setup-block { padding-left:15px; border-left:1px solid var(--line); }
    label { display:grid; gap:5px; color:var(--muted); font-size:11px; }
    input,select,textarea {
      width:100%; min-width:0; padding:9px 10px; color:var(--text); background:#081411;
      border:1px solid var(--line); border-radius:7px; outline:none;
    }
    input:focus,select:focus,textarea:focus { border-color:var(--accent2); }
    input[type=file] { padding:7px; }
    input[type=range] { padding:0; accent-color:var(--accent); }
    input[type=checkbox] { width:auto; }
    button {
      padding:8px 11px; color:var(--text); background:#10241e;
      border:1px solid var(--line); border-radius:7px; font-weight:650;
    }
    button:hover { border-color:rgba(119,229,182,.55); }
    button:disabled { cursor:wait; opacity:.5; }
    button.primary { color:#06120e; background:var(--accent); border-color:var(--accent); }
    button.active { color:#06120e; background:var(--accent); border-color:var(--accent); }
    .row { display:flex; align-items:end; gap:7px; }
    .row > label,.grow { flex:1; min-width:0; }
    .mode-buttons { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
    .mode-copy { min-height:31px; margin:8px 0 0; color:var(--muted); font-size:11px; line-height:1.45; }
    .rollout-nav { display:grid; grid-template-columns:auto 90px auto; align-items:end; gap:6px; }
    .rollout-nav input { text-align:center; font-weight:800; font-size:17px; }
    .nav-extra { display:flex; gap:6px; margin-top:7px; }
    .workspace { display:grid; grid-template-columns:340px minmax(0,1fr); gap:10px; }
    .sidebar { padding:14px; }
    .progress-head { display:flex; justify-content:space-between; align-items:end; margin-bottom:8px; }
    .progress-count { color:var(--accent); font-size:22px; font-weight:800; }
    .progress-track { height:6px; overflow:hidden; margin-bottom:12px; background:#07110e; border-radius:99px; }
    .progress-track span { display:block; width:0; height:100%; background:linear-gradient(90deg,var(--accent2),var(--accent)); transition:width .2s; }
    .slot-groups { display:grid; gap:9px; }
    .slot-group { padding:8px; background:#081411; border:1px solid var(--line); border-radius:8px; }
    .slot-group-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }
    .slot-group-title { color:#c9ddd6; font-size:11px; font-weight:750; }
    .slot-group-progress { color:var(--muted); font:10px monospace; }
    .slots { display:grid; grid-template-columns:repeat(5,1fr); gap:5px; }
    .slot { position:relative; min-height:39px; padding:6px 3px; color:#6f8980; background:#07130f; font:700 12px monospace; }
    .slot.filled { color:var(--text); background:rgba(60,165,124,.20); border-color:rgba(119,229,182,.38); }
    .slot.filled::after { content:""; position:absolute; right:5px; top:5px; width:5px; height:5px; background:var(--accent); border-radius:50%; }
    .slot.selected { color:#06120e; background:var(--accent); border-color:var(--accent); box-shadow:0 0 0 2px rgba(119,229,182,.18); }
    .slot.selected::after { background:#06120e; }
    .slot-info { margin-top:12px; padding:10px; background:#081411; border:1px solid var(--line); border-radius:8px; }
    .slot-info dl { display:grid; grid-template-columns:auto 1fr; gap:4px 8px; margin:8px 0 0; color:var(--muted); font-size:10px; }
    .slot-info dd { margin:0; color:#c8dad4; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .content { display:grid; gap:10px; min-width:0; }
    .viewer-card { overflow:hidden; }
    .viewer-head { display:flex; justify-content:space-between; align-items:center; gap:12px; padding:11px 14px; border-bottom:1px solid var(--line); }
    #viewer { position:relative; width:100%; aspect-ratio:16/9; overflow:hidden; background:#020504; }
    #viewer img { position:absolute; width:100%; height:100%; object-fit:contain; }
    #reference { opacity:.42; }
    #empty { position:absolute; inset:0; display:grid; place-items:center; color:#627a71; }
    #noReference { position:absolute; right:11px; bottom:11px; padding:5px 8px; color:var(--warn); background:rgba(5,12,10,.82); border:1px solid rgba(240,180,95,.35); border-radius:5px; font-size:10px; }
    .viewer-foot { display:flex; justify-content:space-between; gap:12px; padding:9px 14px; color:var(--muted); font-size:11px; }
    .controls { display:grid; grid-template-columns:1.45fr 1fr; gap:10px; }
    .control-panel { padding:14px; }
    .source { margin-top:7px; overflow:hidden; color:#b8ccc5; font:10px monospace; text-overflow:ellipsis; white-space:nowrap; }
    .materials { margin-top:9px; padding:8px 10px; color:var(--muted); background:#081411; border:1px solid var(--line); border-radius:7px; font-size:10px; line-height:1.5; }
    .materials summary { cursor:pointer; color:#c9ddd6; font-weight:750; }
    .materials strong { display:block; margin-top:7px; color:var(--accent); }
    .materials p { margin:2px 0 0; white-space:pre-wrap; }
    .materials ul { margin:3px 0 0; padding-left:17px; }
    .toggle-row { display:flex; align-items:center; flex-wrap:wrap; gap:8px; margin-top:10px; }
    .toggle-row label { display:flex; align-items:center; gap:5px; }
    .save-grid { display:grid; grid-template-columns:1fr auto; align-items:end; gap:8px; }
    .save-grid textarea { min-height:61px; resize:vertical; }
    .save-actions { display:grid; gap:7px; }
    .save-actions button { min-height:40px; }
    .auto-next { display:flex; align-items:center; gap:5px; }
    .reproduce-callout { display:none; padding:11px; color:#cfe3dc; background:rgba(117,185,255,.09); border:1px solid rgba(117,185,255,.24); border-radius:8px; font-size:11px; line-height:1.5; }
    body.reproduce-mode .generate-only { display:none; }
    body.reproduce-mode .reproduce-callout { display:block; }
    .status-ok { color:var(--accent); } .status-bad { color:var(--bad); }
    @media(max-width:1050px) {
      .setup { grid-template-columns:1fr; }
      .setup-block + .setup-block { padding:8px 4px 2px; border-left:0; border-top:1px solid var(--line); }
      .workspace { grid-template-columns:1fr; }
    }
    @media(max-width:720px) {
      main { width:min(100% - 18px,1560px); padding-top:14px; }
      header,.top-status { align-items:start; flex-direction:column; }
      .slots { grid-template-columns:repeat(5,1fr); }
      .controls,.save-grid { grid-template-columns:1fr; }
      .viewer-foot { flex-direction:column; gap:3px; }
    }
  </style>
</head>
<body>
<main>
  <header>
    <div>
      <p class="eyebrow">{{ robot_display }} · 23-ROLLOUT EVALUATION</p>
      <h1>{{ robot_display }} Evaluation Layout Generator</h1>
      <p class="subtitle">实际评测 ID、Visual / Semantic / Behavior OOD 与 Failure Recover，共 23 次 rollout</p>
    </div>
    <div class="top-status">
      <div class="pill"><span id="headerProgress">当前方案 0 / {{ total_rollouts }}</span></div>
      <div class="pill" id="liveState"><i></i><span>等待相机流</span></div>
    </div>
  </header>

  <section class="panel setup">
    <div class="setup-block">
      <p class="step">01 · EVALUATION SET</p>
      <h2>评测方案</h2>
      <div class="row">
        <label>任务
          <select id="taskId">
            {% for task in eval_tasks %}<option value="{{ task.id }}">{{ task.id }} · {{ task.label }}</option>{% endfor %}
          </select>
        </label>
        <label>方案名称
          <input id="evaluationSet" list="evaluationSets" maxlength="80" value="eval_23_rollouts" placeholder="例如：pick_place_v1">
          <datalist id="evaluationSets"></datalist>
        </label>
        <button id="openSet" type="button">打开 / 新建</button>
      </div>
      <p class="mode-copy" id="setSummary">输入方案名称。首次保存时会自动创建方案。</p>
    </div>

    <div class="setup-block">
      <p class="step">02 · MODE</p>
      <h2>工作模式</h2>
      <div class="mode-buttons">
        <button id="generateMode" class="active" type="button">生成布局</button>
        <button id="reproduceMode" type="button">评测复现</button>
      </div>
      <p class="mode-copy" id="modeCopy">选择单帧或全 Episode 分布参考，摆放完成后把实时画面保存为该 rollout 的标准位置。</p>
    </div>

    <div class="setup-block">
      <p class="step">03 · ROLLOUT SLOT</p>
      <h2>当前 Rollout</h2>
      <div class="rollout-nav">
        <button id="previousRollout" type="button">←</button>
        <label>编号
          <input id="rolloutNumber" type="number" min="1" max="{{ total_rollouts }}" value="1">
        </label>
        <button id="nextRollout" type="button">→</button>
      </div>
      <div class="nav-extra">
        <button id="nextEmpty" type="button">下一个未完成</button>
        <button id="loadTarget" type="button">加载该槽位目标图</button>
      </div>
    </div>
  </section>

  <div class="workspace">
    <aside class="panel sidebar">
      <div class="progress-head">
        <div><p class="step">LAYOUT COVERAGE</p><h2>五类固定槽位</h2></div>
        <span class="progress-count" id="progressCount">0/{{ total_rollouts }}</span>
      </div>
      <div class="progress-track"><span id="progressBar"></span></div>
      <div class="slot-groups" id="slotGroups"></div>
      <div class="slot-info">
        <h3 id="slotTitle">Rollout 01 · 未定义</h3>
        <p class="hint" id="slotHint">选择摆放参考图并完成物体摆放后保存。</p>
        <dl>
          <dt>保存时间</dt><dd id="slotCreated">—</dd>
          <dt>历史版本</dt><dd id="slotRevisions">0</dd>
          <dt>备注</dt><dd id="slotNotes">—</dd>
        </dl>
      </div>
    </aside>

    <section class="content">
      <article class="panel viewer-card">
        <div class="viewer-head">
          <div><p class="step">LIVE OVERLAY · <span id="viewerMode">生成布局</span></p><h2>{{ topic }}</h2></div>
          <span id="resolution" class="hint">—</span>
        </div>
        <div id="viewer">
          <div id="empty">正在等待 {{ robot_display }} 实时相机…</div>
          <img id="live" src="/live.mjpg" alt="实时前视相机">
          <img id="reference" alt="目标参考图">
          <span id="noReference">尚未加载摆放参考图</span>
        </div>
        <div class="viewer-foot">
          <span>底图：实时相机　叠加：当前摆放参考</span>
          <span id="status">初始化中…</span>
        </div>
      </article>

      <div class="controls">
        <article class="panel control-panel">
          <p class="step">REFERENCE</p>
          <h2>摆放参考图与实时叠加</h2>
          <div class="generate-only">
            <input id="referenceFile" type="file" accept="image/png,image/jpeg,image/webp">
            <div class="row" style="margin-top:8px">
              <label>建议单帧（精确位置参考）
                <select id="referenceLibrary"><option value="">当前任务没有参考方案</option></select>
              </label>
              <button id="loadLibraryReference" type="button">加载建议参考</button>
            </div>
            <div class="row" style="margin-top:8px">
              <label>全部训练 Episode（分布范围参考）
                <select id="compositeReference"><option value="">当前任务没有全量叠图</option></select>
              </label>
              <button id="loadCompositeReference" type="button" disabled>叠加训练分布</button>
            </div>
            <p class="mode-copy" id="compositeHint" style="margin-top:7px">全量叠图只用于判断训练摆放范围；最终标准 Layout 保存当前真实画面。</p>
            <p class="mode-copy" id="rolloutSetting" style="margin-top:7px">尚未加载 Rollout 设置。</p>
            <details class="materials" open>
              <summary>当前槽位的 Prompt、必要材料与复位项</summary>
              <strong>Prompt</strong><p id="rolloutPrompt">—</p>
              <strong>必要材料</strong><ul id="requiredMaterials"><li>—</li></ul>
              <strong>任务复位</strong><ul id="resetChecklist"><li>—</li></ul>
            </details>
          </div>
          <div class="row" style="margin-top:8px">
            <button id="clearReference" type="button">清除</button>
            <button id="reloadTarget" type="button">载入当前槽位目标</button>
            <button id="blinkReference" type="button">闪烁对比</button>
          </div>
          <div class="source" id="referenceSource">尚未选择参考图</div>
          <label style="margin-top:11px">参考图透明度：<span id="alphaText">42%</span>
            <input id="alpha" type="range" min="0" max="100" value="42">
          </label>
          <div class="toggle-row">
            <label><input id="showReference" type="checkbox" checked> 显示参考图</label>
          </div>
        </article>

        <article class="panel control-panel">
          <div class="generate-only">
            <p class="step">CAPTURE STANDARD LAYOUT</p>
            <h2>保存标准物体位置</h2>
            <div class="save-grid">
              <label>该 Rollout 的备注（可选）
                <textarea id="layoutNotes" maxlength="500" placeholder="记录物体朝向、特殊约束等"></textarea>
              </label>
              <div class="save-actions">
                <button id="saveLayout" class="primary" type="button">保存 Rollout 01</button>
                <label class="auto-next"><input id="autoNext" type="checkbox" checked> 保存后转到下一空槽位</label>
              </div>
            </div>
            <p class="hint" style="margin-top:9px">重复保存同一槽位会生成新版本，旧版本保留在磁盘中。</p>
          </div>
          <div class="reproduce-callout">
            <strong>评测复现模式</strong><br>
            选择已完成的 rollout 后，系统会把当时保存的真实画面作为目标图。人工调整物体，直到目标图与实时画面重合即可开始本次评测。
          </div>
        </article>
      </div>
    </section>
  </div>
</main>

<script>
const TOTAL_ROLLOUTS={{ total_rollouts }};
const ROLLOUT_GROUPS={{ rollout_groups|tojson }};
const live=document.querySelector("#live"),reference=document.querySelector("#reference");
const referenceFile=document.querySelector("#referenceFile"),referenceSource=document.querySelector("#referenceSource");
const referenceLibrary=document.querySelector("#referenceLibrary");
const loadLibraryReference=document.querySelector("#loadLibraryReference");
const compositeReference=document.querySelector("#compositeReference");
const loadCompositeReference=document.querySelector("#loadCompositeReference");
const compositeHint=document.querySelector("#compositeHint");
const rolloutSetting=document.querySelector("#rolloutSetting");
const rolloutPrompt=document.querySelector("#rolloutPrompt");
const requiredMaterials=document.querySelector("#requiredMaterials");
const resetChecklist=document.querySelector("#resetChecklist");
const clearReference=document.querySelector("#clearReference"),showReference=document.querySelector("#showReference");
const alpha=document.querySelector("#alpha"),alphaText=document.querySelector("#alphaText");
const empty=document.querySelector("#empty"),noReference=document.querySelector("#noReference");
const status=document.querySelector("#status"),liveState=document.querySelector("#liveState");
const resolution=document.querySelector("#resolution"),evaluationSet=document.querySelector("#evaluationSet");
const taskId=document.querySelector("#taskId");
const evaluationSets=document.querySelector("#evaluationSets"),openSet=document.querySelector("#openSet");
const setSummary=document.querySelector("#setSummary"),generateMode=document.querySelector("#generateMode");
const reproduceMode=document.querySelector("#reproduceMode"),modeCopy=document.querySelector("#modeCopy");
const viewerMode=document.querySelector("#viewerMode"),rolloutNumber=document.querySelector("#rolloutNumber");
const previousRollout=document.querySelector("#previousRollout"),nextRollout=document.querySelector("#nextRollout");
const nextEmpty=document.querySelector("#nextEmpty"),loadTarget=document.querySelector("#loadTarget");
const reloadTarget=document.querySelector("#reloadTarget"),blinkReference=document.querySelector("#blinkReference");
const slotGroups=document.querySelector("#slotGroups"),progressCount=document.querySelector("#progressCount");
const progressBar=document.querySelector("#progressBar"),headerProgress=document.querySelector("#headerProgress");
const slotTitle=document.querySelector("#slotTitle"),slotHint=document.querySelector("#slotHint");
const slotCreated=document.querySelector("#slotCreated"),slotRevisions=document.querySelector("#slotRevisions");
const slotNotes=document.querySelector("#slotNotes"),layoutNotes=document.querySelector("#layoutNotes");
const saveLayout=document.querySelector("#saveLayout"),autoNext=document.querySelector("#autoNext");

let allSets=[],referencePlans=[],compositeReferenceGroups=[],compositeReferenceChoices=[];
let activeTaskId="T1",activeSetName="eval_23_rollouts",activeRollout=1,mode="generate";
let referenceInfo=null,referenceObjectUrl=null,blinkTimer=null;

function setStatus(text,ok=true){status.textContent=text;status.className=ok?"status-ok":"status-bad";}
function normalizeName(value){return value.trim().toLocaleLowerCase();}
function activeSet(){
  return allSets.find(item=>item.taskId===activeTaskId&&normalizeName(item.name)===normalizeName(activeSetName))
    ||allSets.find(item=>!item.taskId&&normalizeName(item.name)===normalizeName(activeSetName));
}
function activeReferencePlan(){
  const taskPlans=referencePlans.filter(item=>item.taskId===activeTaskId);
  return taskPlans.find(item=>normalizeName(item.evaluationSet)===normalizeName(activeSetName))
    ||taskPlans[0]||null;
}
function plannedRollout(){
  const plan=activeReferencePlan();
  return plan?.rollouts.find(item=>Number(item.rollout)===activeRollout)||null;
}
function slotMap(){
  const set=activeSet(),map=new Map();
  if(set)for(const item of set.slots)map.set(item.rollout,item);
  return map;
}
function currentSlot(){return slotMap().get(activeRollout);}
function prettyTime(value){return value?value.replace("T"," ").slice(0,19):"—";}
function renderList(element,items){
  const values=Array.isArray(items)&&items.length?items:["—"];
  element.replaceChildren(...values.map(value=>{const item=document.createElement("li");item.textContent=value;return item;}));
}
function rolloutMeta(number){
  let start=1;
  for(const group of ROLLOUT_GROUPS){
    const end=start+group.count-1;
    if(number>=start&&number<=end)return {...group,start,end,index:number-start+1};
    start=end+1;
  }
  return ROLLOUT_GROUPS[0];
}
function rolloutLabel(number){
  const meta=rolloutMeta(number);
  return `${meta.label} ${meta.index}/${meta.count}`;
}
function stopBlink(){
  if(blinkTimer)clearInterval(blinkTimer);
  blinkTimer=null;blinkReference.classList.remove("active");
  reference.style.visibility="visible";
}
function setReference(src,info,label,objectUrl=null){
  stopBlink();
  if(referenceObjectUrl&&referenceObjectUrl!==objectUrl)URL.revokeObjectURL(referenceObjectUrl);
  referenceObjectUrl=objectUrl;referenceInfo=info;
  reference.onload=()=>{
    noReference.style.display="none";referenceSource.textContent=label;
    reference.style.display=showReference.checked?"block":"none";
    setStatus("摆放参考图已加载");
  };
  reference.onerror=()=>setStatus("摆放参考图无法读取",false);
  reference.src=src;
}
function clearReferenceImage(){
  stopBlink();
  if(referenceObjectUrl)URL.revokeObjectURL(referenceObjectUrl);
  referenceObjectUrl=null;referenceInfo=null;reference.removeAttribute("src");
  reference.style.display="none";referenceFile.value="";
  referenceSource.textContent="尚未选择参考图";noReference.style.display="block";
}
function renderReferencePlan(){
  const plan=activeReferencePlan(),rollout=plannedRollout();
  referenceLibrary.replaceChildren();
  if(!plan){
    const option=document.createElement("option");option.value="";option.textContent="当前任务没有参考方案";
    referenceLibrary.append(option);referenceLibrary.disabled=true;loadLibraryReference.disabled=true;
    rolloutSetting.textContent="当前任务没有训练初始帧参考方案，可继续手工上传。";
    rolloutPrompt.textContent="—";renderList(requiredMaterials,[]);renderList(resetChecklist,[]);
    return;
  }
  for(const [layoutId,item] of Object.entries(plan.layouts)){
    const option=document.createElement("option");
    option.value=layoutId;
    const episode=Number.isInteger(item.episodeIndex)?` · ep ${item.episodeIndex}`:"";
    option.textContent=`${layoutId} · ${item.trainingId}${episode} · ${item.note}`;
    referenceLibrary.append(option);
  }
  if(rollout?.baseLayout&&plan.layouts[rollout.baseLayout])referenceLibrary.value=rollout.baseLayout;
  referenceLibrary.disabled=!referenceLibrary.options.length;
  loadLibraryReference.disabled=!referenceLibrary.value;
  rolloutSetting.textContent=rollout
    ? `${rollout.code} · ${rollout.setting}`
    : `参考方案 ${plan.id} 没有当前 rollout 的设置。`;
  rolloutPrompt.textContent=rollout?.prompt||"—";
  renderList(requiredMaterials,plan.requiredMaterials);
  renderList(resetChecklist,plan.resetChecklist);
}
const COMPOSITE_MODES=[
  {key:"dark",label:"物体显影",description:"逐像素最低亮度显影训练摆放范围"},
  {key:"occupancy",label:"毛巾覆盖热图",description:"暖色区域表示训练初始位置出现更频繁"},
  {key:"edges",label:"轮廓并集",description:"显示全部训练 episode 的边缘分布"}
];
function preferredTrainingId(){
  const plan=activeReferencePlan(),rollout=plannedRollout();
  return plan?.layouts?.[rollout?.baseLayout]?.trainingId||"";
}
function renderCompositeReferenceLibrary(){
  compositeReference.replaceChildren();compositeReferenceChoices=[];
  const groups=compositeReferenceGroups.filter(item=>item.taskId===activeTaskId);
  if(!groups.length){
    const option=document.createElement("option");option.value="";option.textContent="当前任务没有全量叠图";
    compositeReference.append(option);compositeReference.disabled=true;loadCompositeReference.disabled=true;
    compositeHint.textContent="全量训练 Episode 叠图当前仅为 T2 提供。";
    return;
  }
  for(const group of groups)for(const mode of COMPOSITE_MODES){
    const url=group.composites?.[mode.key];if(!url)continue;
    const choice={group,mode,url},option=document.createElement("option");
    option.value=String(compositeReferenceChoices.length);
    option.textContent=`${group.trainingId} · ${group.count} episodes · ${mode.label}`;
    compositeReferenceChoices.push(choice);compositeReference.append(option);
  }
  const preferred=preferredTrainingId();
  const preferredIndex=compositeReferenceChoices.findIndex(
    choice=>choice.group.trainingId===preferred&&choice.mode.key==="dark"
  );
  compositeReference.value=String(preferredIndex>=0?preferredIndex:0);
  compositeReference.disabled=!compositeReferenceChoices.length;
  loadCompositeReference.disabled=!compositeReferenceChoices.length;
  compositeHint.textContent=preferred
    ? `当前 Rollout 对应 ${preferred}；可先叠加全部训练样本，确认新 Layout 与训练分布的关系。`
    :"全量叠图只用于判断训练摆放范围；最终标准 Layout 保存当前真实画面。";
}
function loadSelectedLibraryReference(){
  const plan=activeReferencePlan(),layoutId=referenceLibrary.value;
  const item=plan?.layouts?.[layoutId],rollout=plannedRollout();
  if(!item)return setStatus("请选择有效的训练初始帧",false);
  setReference(
    `${item.url}?t=${Date.now()}`,
    {
      type:"training_initial_frame",name:layoutId,layoutId,
      evaluationSet:plan.evaluationSet,rollout:activeRollout,
      trainingId:item.trainingId,episodeIndex:item.episodeIndex,
      platformEpisodeId:item.platformEpisodeId,plan:plan.id
    },
    `训练参考：${layoutId} · ${item.trainingId} · episode ${item.episodeIndex}`
  );
  if(!layoutNotes.value.trim()&&rollout)layoutNotes.value=`${rollout.code} · ${rollout.setting} · 参考 ${layoutId}`;
}
function loadSelectedCompositeReference(){
  const choice=compositeReferenceChoices[Number(compositeReference.value)];
  if(!choice)return setStatus("请选择有效的训练分布叠图",false);
  const {group,mode:compositeMode,url}=choice;
  setReference(
    `${url}?t=${Date.now()}`,
    {
      type:"training_episode_composite",name:`${group.trainingId}_${compositeMode.key}`,
      trainingId:group.trainingId,episodeCount:group.count,
      compositeMode:compositeMode.key,groupId:group.id
    },
    `训练分布参考：${group.trainingId} · ${group.count} episodes · ${compositeMode.label}`
  );
  setStatus(`已加载 ${group.trainingId} 全部 ${group.count} 个 episode 的${compositeMode.label}`);
}
function autoLoadPlannedReference(){
  if(mode!=="generate"||referenceLibrary.disabled||!referenceLibrary.value)return false;
  loadSelectedLibraryReference();return true;
}
function renderSlots(){
  const map=slotMap(),set=activeSet(),completed=set?set.completed:0;
  slotGroups.replaceChildren();
  let start=1;
  for(const group of ROLLOUT_GROUPS){
    const container=document.createElement("section");container.className="slot-group";
    const head=document.createElement("div");head.className="slot-group-head";
    const title=document.createElement("span");title.className="slot-group-title";title.textContent=group.label;
    const groupCompleted=Array.from({length:group.count},(_,index)=>start+index).filter(number=>map.has(number)).length;
    const count=document.createElement("span");count.className="slot-group-progress";count.textContent=`${groupCompleted}/${group.count}`;
    head.append(title,count);
    const grid=document.createElement("div");grid.className="slots";
    for(let index=1;index<=group.count;index++){
      const number=start+index-1,item=map.get(number);
      const button=document.createElement("button");
      button.type="button";button.className="slot";button.textContent=`${group.short}${index}`;
      if(item)button.classList.add("filled");
      if(number===activeRollout)button.classList.add("selected");
      button.title=item
        ? `${group.label} ${index} · Rollout ${number} · ${prettyTime(item.createdAt)}`
        : `${group.label} ${index} · Rollout ${number} · 未定义`;
      button.onclick=()=>selectRollout(number,true);
      grid.append(button);
    }
    container.append(head,grid);slotGroups.append(container);
    start+=group.count;
  }
  progressCount.textContent=`${completed}/${TOTAL_ROLLOUTS}`;
  progressBar.style.width=`${completed/TOTAL_ROLLOUTS*100}%`;
  headerProgress.textContent=`当前方案 ${completed} / ${TOTAL_ROLLOUTS}`;
  setSummary.textContent=set
    ? `已打开「${set.name}」，完成 ${completed}/${TOTAL_ROLLOUTS}，最后更新 ${prettyTime(set.updatedAt)}`
    : `「${activeSetName}」尚未保存布局，首次保存时自动创建。`;
  renderSlotDetail();
}
function renderSlotDetail(){
  const item=currentSlot(),number=String(activeRollout).padStart(2,"0"),meta=rolloutMeta(activeRollout);
  const planned=plannedRollout(),plannedCode=planned?.code?` · ${planned.code}`:"";
  rolloutNumber.value=activeRollout;
  saveLayout.textContent=item?`重新采集 ${meta.short}${meta.index}`:`保存 ${meta.short}${meta.index}`;
  if(item){
    slotTitle.textContent=`${meta.label} ${meta.index}/${meta.count} · Rollout ${number}${plannedCode} · 已定义`;
    slotHint.textContent=mode==="reproduce"?"目标图已可用于人工复现。":"再次保存会创建新版本。";
    slotCreated.textContent=prettyTime(item.createdAt);
    slotRevisions.textContent=String(item.revisions||1);
    slotNotes.textContent=item.notes||"—";
    layoutNotes.value=item.notes||"";
  }else{
    slotTitle.textContent=`${meta.label} ${meta.index}/${meta.count} · Rollout ${number}${plannedCode} · 未定义`;
    slotHint.textContent=mode==="reproduce"
      ?"该槽位还没有可复现的目标布局。"
      :(planned?.setting||"上传参考图并完成物体摆放后保存。");
    slotCreated.textContent="—";slotRevisions.textContent="0";slotNotes.textContent="—";
    layoutNotes.value=planned?`${planned.code} · ${planned.setting}`:"";
  }
  renderReferencePlan();renderCompositeReferenceLibrary();
}
function selectRollout(number,loadForReproduction=false){
  activeRollout=Math.max(1,Math.min(TOTAL_ROLLOUTS,Number(number)||1));
  renderSlots();
  if(mode==="reproduce"&&loadForReproduction)loadCurrentTarget();
  else if(mode==="generate")autoLoadPlannedReference();
}
function openEvaluationSet(){
  const name=evaluationSet.value.trim();
  if(!name)return setStatus("请填写评测方案名称",false);
  const changed=normalizeName(name)!==normalizeName(activeSetName);
  if(changed)clearReferenceImage();
  activeSetName=name;renderSlots();
  if(mode==="reproduce")loadCurrentTarget();
  else if(!autoLoadPlannedReference())setStatus(`已打开评测方案：${name}`);
}
function loadCurrentTarget(){
  const item=currentSlot();
  if(!item)return setStatus(`${rolloutLabel(activeRollout)} 尚未定义布局`,false);
  setReference(
    `${item.liveUrl}?t=${Date.now()}`,
    {type:"saved_rollout",evaluationSet:activeSetName,rollout:activeRollout,layoutId:item.id},
    `标准布局：${activeSetName} / ${rolloutLabel(activeRollout)}`
  );
  if(Number.isFinite(item.opacity)){alpha.value=Math.round(item.opacity*100);alpha.oninput();}
}
function setMode(nextMode){
  mode=nextMode;const reproduce=mode==="reproduce";
  document.body.classList.toggle("reproduce-mode",reproduce);
  generateMode.classList.toggle("active",!reproduce);reproduceMode.classList.toggle("active",reproduce);
  viewerMode.textContent=reproduce?"评测复现":"生成布局";
  modeCopy.textContent=reproduce
    ?"选择已保存的 rollout，叠加标准目标图，人工复现当时的物体位置。"
    :"选择单帧或全 Episode 分布参考，摆放完成后把实时画面保存为该 rollout 的标准位置。";
  renderSlotDetail();
  if(reproduce)loadCurrentTarget();
  else autoLoadPlannedReference();
}
async function fetchSets(){
  const response=await fetch("/api/evaluation-sets",{cache:"no-store"}),result=await response.json();
  if(!response.ok)throw new Error(result.error||"读取评测方案失败");
  allSets=result.sets;
  evaluationSets.replaceChildren(...allSets.filter(item=>item.taskId===activeTaskId||!item.taskId).map(item=>{
    const option=document.createElement("option");option.value=item.name;return option;
  }));
  renderSlots();
}
async function fetchReferencePlans(){
  const response=await fetch("/api/reference-plans",{cache:"no-store"}),result=await response.json();
  if(!response.ok)throw new Error(result.error||"读取训练初始帧参考方案失败");
  referencePlans=result.plans||[];
  renderReferencePlan();
}
async function fetchCompositeReferences(){
  const response=await fetch("/api/composite-references",{cache:"no-store"}),result=await response.json();
  if(!response.ok)throw new Error(result.error||"读取训练分布叠图失败");
  compositeReferenceGroups=result.groups||[];
  renderCompositeReferenceLibrary();
}
function nextMissing(){
  const map=slotMap();
  for(let offset=1;offset<=TOTAL_ROLLOUTS;offset++){
    const candidate=(activeRollout-1+offset)%TOTAL_ROLLOUTS+1;
    if(!map.has(candidate)){selectRollout(candidate,false);return true;}
  }
  setStatus(`当前方案的 ${TOTAL_ROLLOUTS} 个 rollout 已全部完成`);return false;
}

referenceFile.onchange=()=>{
  const file=referenceFile.files[0];if(!file)return;
  const objectUrl=URL.createObjectURL(file);
  setReference(
    objectUrl,
    {type:"upload",name:file.name,lastModified:file.lastModified},
    `本地参考图：${file.name}`,
    objectUrl
  );
};
referenceLibrary.onchange=()=>{loadLibraryReference.disabled=!referenceLibrary.value;};
loadLibraryReference.onclick=loadSelectedLibraryReference;
compositeReference.onchange=()=>{loadCompositeReference.disabled=compositeReference.value==="";};
loadCompositeReference.onclick=loadSelectedCompositeReference;
clearReference.onclick=clearReferenceImage;
alpha.oninput=()=>{reference.style.opacity=Number(alpha.value)/100;alphaText.textContent=`${alpha.value}%`;};
showReference.onchange=()=>{stopBlink();reference.style.display=showReference.checked&&referenceInfo?"block":"none";};
blinkReference.onclick=()=>{
  if(!referenceInfo)return setStatus("请先加载目标参考图",false);
  if(blinkTimer){stopBlink();return;}
  showReference.checked=true;reference.style.display="block";blinkReference.classList.add("active");
  blinkTimer=setInterval(()=>{reference.style.visibility=reference.style.visibility==="hidden"?"visible":"hidden";},450);
};
live.onload=()=>{
  empty.style.display="none";liveState.classList.add("active");
  liveState.querySelector("span").textContent="相机流正常";
  resolution.textContent=`${live.naturalWidth} × ${live.naturalHeight}`;
};
live.onerror=()=>{liveState.classList.remove("active");liveState.querySelector("span").textContent="相机流断开";};

function drawContain(ctx,img,width,height){
  const scale=Math.min(width/img.naturalWidth,height/img.naturalHeight);
  const w=img.naturalWidth*scale,h=img.naturalHeight*scale;
  ctx.drawImage(img,(width-w)/2,(height-h)/2,w,h);
}
function canvas(width,height){const result=document.createElement("canvas");result.width=width;result.height=height;return result;}
function captureLayers(){
  if(!live.naturalWidth)throw new Error("实时相机尚未就绪");
  if(!referenceInfo||!reference.naturalWidth)throw new Error("请先选择或加载目标参考图");
  const width=live.naturalWidth,height=live.naturalHeight;
  const liveCanvas=canvas(width,height),referenceCanvas=canvas(width,height),overlayCanvas=canvas(width,height);
  liveCanvas.getContext("2d").drawImage(live,0,0,width,height);
  drawContain(referenceCanvas.getContext("2d"),reference,width,height);
  const overlay=overlayCanvas.getContext("2d");
  overlay.drawImage(liveCanvas,0,0);overlay.globalAlpha=Number(alpha.value)/100;
  overlay.drawImage(referenceCanvas,0,0);overlay.globalAlpha=1;
  return {
    liveImage:liveCanvas.toDataURL("image/png"),
    referenceImage:referenceCanvas.toDataURL("image/png"),
    overlayImage:overlayCanvas.toDataURL("image/png")
  };
}

saveLayout.onclick=async()=>{
  if(mode!=="generate")return;
  const setName=activeSetName.trim();
  if(!setName)return setStatus("请先打开或新建评测方案",false);
  try{
    saveLayout.disabled=true;setStatus(`正在保存 ${rolloutLabel(activeRollout)}…`);
    const layers=captureLayers();
    const response=await fetch("/api/layouts",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({
        taskId:activeTaskId,evaluationSet:setName,rollout:activeRollout,notes:layoutNotes.value.trim(),
        opacity:Number(alpha.value)/100,reference:referenceInfo,...layers
      })
    });
    const result=await response.json();
    if(!response.ok)throw new Error(result.error||"保存失败");
    await fetchSets();
    setStatus(`已保存 ${setName} / ${rolloutLabel(activeRollout)} · 第 ${result.layout.revision} 版`);
    if(autoNext.checked&&activeSet()?.completed<TOTAL_ROLLOUTS){
      clearReferenceImage();nextMissing();
    }
  }catch(error){setStatus(error.message,false);}
  finally{saveLayout.disabled=false;}
};

openSet.onclick=openEvaluationSet;
evaluationSet.onkeydown=event=>{if(event.key==="Enter")openEvaluationSet();};
taskId.onchange=()=>{
  activeTaskId=taskId.value;clearReferenceImage();
  const first=allSets.find(item=>item.taskId===activeTaskId||!item.taskId);
  const plan=referencePlans.find(item=>item.taskId===activeTaskId);
  if(first){activeSetName=first.name;evaluationSet.value=first.name;}
  else if(plan){activeSetName=plan.evaluationSet;evaluationSet.value=plan.evaluationSet;}
  fetchSets().then(autoLoadPlannedReference).catch(error=>setStatus(error.message,false));
};
generateMode.onclick=()=>setMode("generate");
reproduceMode.onclick=()=>setMode("reproduce");
rolloutNumber.onchange=()=>selectRollout(rolloutNumber.value,true);
previousRollout.onclick=()=>selectRollout(activeRollout===1?TOTAL_ROLLOUTS:activeRollout-1,true);
nextRollout.onclick=()=>selectRollout(activeRollout===TOTAL_ROLLOUTS?1:activeRollout+1,true);
nextEmpty.onclick=nextMissing;
loadTarget.onclick=loadCurrentTarget;
reloadTarget.onclick=loadCurrentTarget;

setInterval(async()=>{
  try{
    const response=await fetch("/health",{cache:"no-store"}),result=await response.json();
    liveState.classList.toggle("active",result.camera.active);
    liveState.querySelector("span").textContent=result.camera.active?"相机流正常":"等待相机流";
  }catch(_error){liveState.classList.remove("active");}
},1500);

Promise.all([fetchSets(),fetchReferencePlans(),fetchCompositeReferences()]).then(()=>{
  const first=allSets.find(item=>item.taskId===activeTaskId||!item.taskId);
  const plan=referencePlans.find(item=>item.taskId===activeTaskId);
  if(first&&!activeSet()){
    activeSetName=first.name;evaluationSet.value=activeSetName;
  }else if(!activeSet()&&plan){
    activeSetName=plan.evaluationSet;evaluationSet.value=activeSetName;
  }
  renderSlots();autoLoadPlannedReference();
}).catch(error=>setStatus(error.message,false));
</script>
</body>
</html>
"""


def ros_stamp_to_dict(stamp):
    return {"secs": int(stamp.secs), "nsecs": int(stamp.nsecs)}


def update_frame(data, stamp=None):
    global latest_frame, latest_frame_seq, latest_frame_time, latest_ros_stamp
    data = bytes(data)
    if not data:
        return
    with frame_condition:
        latest_frame = data
        latest_frame_seq += 1
        latest_frame_time = time.monotonic()
        latest_ros_stamp = stamp
        frame_condition.notify_all()


def mjpeg_stream():
    last_seq = -1
    while True:
        with frame_condition:
            frame_condition.wait_for(lambda: latest_frame_seq != last_seq, timeout=1.0)
            if latest_frame is None or latest_frame_seq == last_seq:
                continue
            data = latest_frame
            last_seq = latest_frame_seq
        yield b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-store\r\n\r\n" + data + b"\r\n"


def decode_png(value, field):
    text = str(value or "")
    prefix = "data:image/png;base64,"
    if not text.startswith(prefix):
        raise ValueError(f"{field} 不是 PNG")
    try:
        data = base64.b64decode(text[len(prefix) :], validate=True)
    except binascii.Error as exc:
        raise ValueError(f"{field} Base64 无效") from exc
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"{field} 为空或超过 20 MB")
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) < 24:
        raise ValueError(f"{field} PNG 数据损坏")
    width, height = struct.unpack(">II", data[16:24])
    if not (1 <= width <= 10000 and 1 <= height <= 10000):
        raise ValueError(f"{field} 图像尺寸无效")
    return data, width, height


def safe_reference_metadata(value):
    source = value if isinstance(value, dict) else {}
    result = {}
    for key in (
        "type",
        "name",
        "layoutId",
        "evaluationSet",
        "rollout",
        "lastModified",
        "trainingId",
        "episodeIndex",
        "platformEpisodeId",
        "plan",
        "episodeCount",
        "compositeMode",
        "groupId",
    ):
        value = source.get(key)
        if value is not None:
            result[key] = str(value)[:500]
    return result


def public_record(metadata, layout_id):
    category = rollout_descriptor(metadata["rollout"])
    return {
        "id": layout_id,
        "taskId": metadata.get("taskId", ""),
        "evaluationSet": metadata["evaluationSet"],
        "rollout": metadata["rollout"],
        "category": category["key"],
        "categoryLabel": category["label"],
        "categoryIndex": category["index"],
        "revision": metadata.get("revision", 1),
        "createdAt": metadata.get("createdAt", ""),
        "notes": metadata.get("notes", ""),
        "opacity": metadata.get("opacity", 0.42),
        "reference": metadata.get("reference", {}),
        "liveUrl": f"/api/layouts/{layout_id}/live.png",
        "referenceUrl": f"/api/layouts/{layout_id}/reference.png",
        "overlayUrl": f"/api/layouts/{layout_id}/overlay.png",
    }


def read_records():
    records = []
    if not layout_root.is_dir():
        return records
    for metadata_path in layout_root.glob("*/layout.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            layout_id = metadata_path.parent.name
            evaluation_set = str(metadata.get("evaluationSet", "")).strip()
            rollout = int(metadata.get("rollout", 0))
            if (
                not LAYOUT_ID_PATTERN.fullmatch(layout_id)
                or not evaluation_set
                or not 1 <= rollout <= TOTAL_ROLLOUTS
                or not (metadata_path.parent / "live.png").is_file()
            ):
                continue
            metadata["evaluationSet"] = evaluation_set
            metadata["rollout"] = rollout
            records.append(public_record(metadata, layout_id))
        except (OSError, TypeError, ValueError, KeyError):
            continue
    records.sort(key=lambda item: item["createdAt"], reverse=True)
    return records


def build_evaluation_sets(records=None):
    records = read_records() if records is None else records
    groups = {}
    for record in records:
        key = (record.get("taskId", ""), record["evaluationSet"].casefold())
        group = groups.setdefault(
            key,
            {
                "name": record["evaluationSet"],
                "taskId": record.get("taskId", ""),
                "updatedAt": record["createdAt"],
                "versions": {},
                "latest": {},
            },
        )
        group["versions"][record["rollout"]] = group["versions"].get(record["rollout"], 0) + 1
        group["latest"].setdefault(record["rollout"], record)

    result = []
    for group in groups.values():
        slots = []
        for rollout, record in sorted(group["latest"].items()):
            item = dict(record)
            item["revisions"] = group["versions"][rollout]
            slots.append(item)
        result.append(
            {
                "name": group["name"],
                "taskId": group["taskId"],
                "updatedAt": group["updatedAt"],
                "completed": len(slots),
                "total": TOTAL_ROLLOUTS,
                "groups": [
                    {
                        **definition,
                        "completed": sum(
                            1
                            for rollout in group["latest"]
                            if rollout_descriptor(rollout)["key"] == definition["key"]
                        ),
                    }
                    for definition in ROLLOUT_GROUPS
                ],
                "slots": slots,
            }
        )
    result.sort(key=lambda item: item["updatedAt"], reverse=True)
    return result


def read_reference_plans():
    plans = []
    if not reference_root.is_dir():
        return plans
    root = reference_root.resolve()
    for plan_path in sorted(reference_root.glob("*/layout_plan.json")):
        try:
            data = json.loads(plan_path.read_text(encoding="utf-8"))
            task_id = str(data.get("taskId", "")).strip()
            evaluation_set = str(data.get("evaluationSet", "")).strip()
            layouts = data.get("layouts")
            rollouts = data.get("rollouts")
            required_materials = data.get("requiredMaterials", [])
            reset_checklist = data.get("resetChecklist", [])
            if (
                task_id not in EVAL_TASK_IDS
                or not evaluation_set
                or not isinstance(layouts, dict)
                or not isinstance(rollouts, list)
                or not isinstance(required_materials, list)
                or not isinstance(reset_checklist, list)
            ):
                continue
            public_layouts = {}
            for layout_id, layout in layouts.items():
                if not LAYOUT_ID_PATTERN.fullmatch(str(layout_id)) or not isinstance(layout, dict):
                    continue
                image_name = str(layout.get("image", "")).strip()
                image_path = (plan_path.parent / image_name).resolve()
                image_path.relative_to(root)
                if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                if not image_path.is_file():
                    continue
                source = layout.get("source") if isinstance(layout.get("source"), dict) else {}
                public_layouts[str(layout_id)] = {
                    "id": str(layout_id),
                    "trainingId": str(layout.get("trainingId", ""))[:80],
                    "note": str(layout.get("note", ""))[:500],
                    "episodeIndex": source.get("episodeIndex"),
                    "platformEpisodeId": str(source.get("platformEpisodeId", ""))[:80],
                    "url": "/api/reference-files/"
                    + str(image_path.relative_to(root)).replace("\\", "/"),
                }
            public_rollouts = []
            for rollout in rollouts:
                if not isinstance(rollout, dict):
                    continue
                number = int(rollout.get("rollout", 0))
                base_layout = rollout.get("baseLayout")
                if not 1 <= number <= TOTAL_ROLLOUTS:
                    continue
                if base_layout is not None and str(base_layout) not in public_layouts:
                    continue
                public_rollouts.append(
                    {
                        "rollout": number,
                        "code": str(rollout.get("code", ""))[:80],
                        "baseLayout": str(base_layout) if base_layout is not None else None,
                        "setting": str(rollout.get("setting", ""))[:1000],
                        "prompt": str(rollout.get("prompt", ""))[:3000],
                    }
                )
            if len(public_rollouts) != TOTAL_ROLLOUTS:
                continue
            plans.append(
                {
                    "id": plan_path.parent.name,
                    "taskId": task_id,
                    "evaluationSet": evaluation_set,
                    "savedLayoutSlots": int(data.get("savedLayoutSlots", TOTAL_ROLLOUTS)),
                    "uniqueFlatGeometries": int(data.get("uniqueFlatGeometries", 0)),
                    "uniqueRecoveryStates": int(data.get("uniqueRecoveryStates", 0)),
                    "requiredMaterials": [
                        str(item)[:500]
                        for item in required_materials
                        if isinstance(item, str)
                    ][:30],
                    "resetChecklist": [
                        str(item)[:500]
                        for item in reset_checklist
                        if isinstance(item, str)
                    ][:30],
                    "layouts": public_layouts,
                    "rollouts": sorted(public_rollouts, key=lambda item: item["rollout"]),
                }
            )
        except (OSError, TypeError, ValueError, KeyError):
            continue
    return plans


def read_composite_reference_groups():
    groups = []
    if not reference_root.is_dir():
        return groups
    root = reference_root.resolve()

    def image_url(parent, relative):
        path = (parent / str(relative)).resolve()
        path.relative_to(root)
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise ValueError("unsupported image type")
        if not path.is_file():
            raise OSError(f"missing image: {path}")
        return "/api/reference-files/" + str(path.relative_to(root)).replace("\\", "/")

    for manifest_path in sorted(reference_root.glob("*/all_episodes_manifest.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            ids = data.get("ids")
            composites = data.get("composites", {})
            if not isinstance(ids, dict):
                continue
            task_id = str(data.get("taskId", "")).strip()
            if task_id not in EVAL_TASK_IDS:
                inferred = {
                    str(training_id).split("_", 1)[0]
                    for training_id in ids
                    if "_" in str(training_id)
                }
                task_id = inferred.pop() if len(inferred) == 1 else ""
            if task_id not in EVAL_TASK_IDS:
                continue
            for training_id, records in sorted(ids.items()):
                if not isinstance(records, list):
                    continue
                episode_count = 0
                for record in records:
                    if not isinstance(record, dict):
                        continue
                    image_url(manifest_path.parent, record["image"])
                    int(record["episodeIndex"])
                    episode_count += 1
                composite_data = composites.get(training_id, {})
                public_composites = {}
                if isinstance(composite_data, dict):
                    for mode in ("dark", "edges", "occupancy"):
                        if composite_data.get(mode):
                            public_composites[mode] = image_url(
                                manifest_path.parent, composite_data[mode]
                            )
                groups.append(
                    {
                        "id": f"{manifest_path.parent.name}:{training_id}",
                        "taskId": task_id,
                        "trainingId": str(training_id)[:80],
                        "name": f"T2 · {training_id} · 全部 {episode_count} 个 episode",
                        "count": episode_count,
                        "composites": public_composites,
                    }
                )
        except (OSError, TypeError, ValueError, KeyError):
            continue
    return groups


@app.get("/")
def index():
    return render_template_string(
        PAGE,
        topic=camera_topic,
        layout_dir=str(layout_root),
        total_rollouts=TOTAL_ROLLOUTS,
        rollout_groups=ROLLOUT_GROUPS,
        eval_tasks=EVAL_TASKS,
        robot_display=robot_display,
    )


@app.get("/live.mjpg")
def live():
    return Response(
        mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/evaluation-sets")
def list_evaluation_sets():
    return jsonify(
        {
            "sets": build_evaluation_sets(),
            "totalRollouts": TOTAL_ROLLOUTS,
            "rolloutGroups": ROLLOUT_GROUPS,
            "directory": str(layout_root),
        }
    )


@app.get("/api/reference-plans")
def list_reference_plans():
    return jsonify(
        {
            "plans": read_reference_plans(),
            "directory": str(reference_root),
        }
    )


@app.get("/api/composite-references")
def list_composite_references():
    groups = read_composite_reference_groups()
    return jsonify(
        {
            "groups": groups,
            "totalEpisodes": sum(group["count"] for group in groups),
            "directory": str(reference_root),
        }
    )


@app.get("/api/reference-files/<path:filename>")
def reference_file(filename):
    suffix = Path(filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        abort(404)
    return send_from_directory(reference_root, filename, conditional=True, max_age=0)


@app.get("/api/layouts")
def list_layouts():
    return jsonify({"layouts": read_records(), "directory": str(layout_root)})


@app.post("/api/layouts")
def save_layout():
    payload = request.get_json(silent=True) or {}
    task_id = str(payload.get("taskId", "")).strip()
    evaluation_set = str(payload.get("evaluationSet", "")).strip()
    notes = str(payload.get("notes", "")).strip()
    try:
        rollout = int(payload.get("rollout"))
    except (TypeError, ValueError):
        rollout = 0
    if task_id not in EVAL_TASK_IDS:
        return jsonify({"error": "任务必须是 T1、T2 或 T3"}), 400
    if not evaluation_set or len(evaluation_set) > 80:
        return jsonify({"error": "评测方案名称不能为空且不能超过 80 个字符"}), 400
    if not 1 <= rollout <= TOTAL_ROLLOUTS:
        return jsonify({"error": f"Rollout 编号必须为 1–{TOTAL_ROLLOUTS}"}), 400
    if len(notes) > 500:
        return jsonify({"error": "备注不能超过 500 个字符"}), 400
    try:
        live_png, width, height = decode_png(payload.get("liveImage"), "实时图")
        reference_png, ref_width, ref_height = decode_png(payload.get("referenceImage"), "参考图")
        overlay_png, overlay_width, overlay_height = decode_png(payload.get("overlayImage"), "叠加图")
        if (width, height) != (ref_width, ref_height) or (width, height) != (
            overlay_width,
            overlay_height,
        ):
            raise ValueError("三张图像尺寸不一致")
        opacity = min(max(float(payload.get("opacity", 0.42)), 0.0), 1.0)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    created = datetime.now().astimezone()
    layout_id = f"{created:%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:6]}"
    final_dir = layout_root / layout_id
    temp_dir = layout_root / f".tmp_{layout_id}"
    category = rollout_descriptor(rollout)

    try:
        with layout_save_lock:
            existing = [
                item
                for item in read_records()
                if item.get("taskId") == task_id
                and item["evaluationSet"].casefold() == evaluation_set.casefold()
                and item["rollout"] == rollout
            ]
            metadata = {
                "version": 4,
                "id": layout_id,
                "robot": robot_code,
                "taskId": task_id,
                "evaluationSet": evaluation_set,
                "rollout": rollout,
                "category": category["key"],
                "categoryLabel": category["label"],
                "categoryIndex": category["index"],
                "revision": len(existing) + 1,
                "notes": notes,
                "createdAt": created.isoformat(),
                "cameraTopic": camera_topic,
                "latestRosStamp": latest_ros_stamp,
                "opacity": opacity,
                "reference": safe_reference_metadata(payload.get("reference")),
                "image": {"width": width, "height": height},
                "files": {
                    "live": "live.png",
                    "reference": "reference.png",
                    "overlay": "overlay.png",
                },
            }
            layout_root.mkdir(parents=True, exist_ok=True)
            temp_dir.mkdir()
            (temp_dir / "live.png").write_bytes(live_png)
            (temp_dir / "reference.png").write_bytes(reference_png)
            (temp_dir / "overlay.png").write_bytes(overlay_png)
            (temp_dir / "layout.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp_dir.rename(final_dir)
    except OSError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return jsonify({"error": f"保存失败：{exc}"}), 500
    return jsonify({"layout": public_record(metadata, layout_id), "path": str(final_dir)}), 201


@app.get("/api/layouts/<layout_id>/<filename>")
def layout_image(layout_id, filename):
    if not LAYOUT_ID_PATTERN.fullmatch(layout_id):
        abort(404)
    if filename not in {"live.png", "reference.png", "overlay.png"}:
        abort(404)
    return send_from_directory(
        layout_root / layout_id,
        filename,
        conditional=True,
        max_age=0,
    )


@app.get("/health")
def health():
    evaluation_sets = build_evaluation_sets()
    return jsonify(
        {
            "tool": f"{robot_code}_eval_layout_generator",
            "robot": robot_code,
            "topic": camera_topic,
            "camera": {
                "active": bool(latest_frame_time and time.monotonic() - latest_frame_time < 2),
                "sequence": latest_frame_seq,
                "stamp": latest_ros_stamp,
            },
            "evaluationSets": len(evaluation_sets),
            "completedSlots": sum(item["completed"] for item in evaluation_sets),
            "layoutDirectory": str(layout_root),
            "referenceDirectory": str(reference_root),
            "referencePlans": len(read_reference_plans()),
        }
    )


def main():
    global layout_root, reference_root, camera_topic
    import rospy
    from sensor_msgs.msg import CompressedImage

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5052)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--layout-dir", default=str(DEFAULT_LAYOUT_DIR))
    parser.add_argument("--reference-dir", default=str(DEFAULT_REFERENCE_DIR))
    args = parser.parse_args()

    camera_topic = args.topic
    layout_root = Path(args.layout_dir).expanduser().resolve()
    reference_root = Path(args.reference_dir).expanduser().resolve()
    layout_root.mkdir(parents=True, exist_ok=True)

    def on_ros_frame(message):
        update_frame(message.data, ros_stamp_to_dict(message.header.stamp))

    rospy.init_node("songling_eval_layout_generator", anonymous=True, disable_signals=True)
    rospy.Subscriber(
        camera_topic,
        CompressedImage,
        on_ros_frame,
        queue_size=1,
        buff_size=2**24,
        tcp_nodelay=True,
    )
    print(f"Songling Evaluation Layout Generator：http://127.0.0.1:{args.port}/", flush=True)
    print(f"只读订阅：{camera_topic}", flush=True)
    print(f"保存目录：{layout_root}", flush=True)
    print(f"参考图库：{reference_root}", flush=True)
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("10.255.255.255", 1))
        lan_ip = probe.getsockname()[0]
        probe.close()
        print(f"局域网访问：http://{lan_ip}:{args.port}/", flush=True)
    except OSError:
        pass
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
