(() => {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];

  const state = {
    catalog: [],
    manifest: null,
    frames: [],
    activeDatasetId: null,
    master: null,
    videos: [],
    duration: 0,
    frontFps: 0,
    frameIndex: -1,
    animationFrame: 0,
    pollTimer: 0,
    gripRanges: {},
    trajectoryBounds: null,
  };

  const elements = {
    loading: $("#loadingScreen"),
    error: $("#errorBanner"),
    datasetSelect: $("#datasetSelect"),
    loadDataset: $("#loadDataset"),
    generationPanel: $("#generationPanel"),
    generationMessage: $("#generationMessage"),
    generationPercent: $("#generationPercent"),
    generationBar: $("#generationBar"),
    playPause: $("#playPause"),
    playIcon: $("#playIcon"),
    timeline: $("#timeline"),
    currentTime: $("#currentTime"),
    currentFrame: $("#currentFrame"),
    frameInput: $("#frameInput"),
    frameTotal: $("#frameTotal"),
    totalTime: $("#totalTime"),
    speed: $("#playbackSpeed"),
    canvas: $("#trajectoryCanvas"),
  };

  function setText(selector, value) {
    const element = $(selector);
    if (element) element.textContent = value;
  }

  function formatTime(seconds) {
    const safe = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
    const minutes = Math.floor(safe / 60);
    const remainder = safe - minutes * 60;
    return `${String(minutes).padStart(2, "0")}:${remainder.toFixed(2).padStart(5, "0")}`;
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return "—";
    const units = ["B", "KiB", "MiB", "GiB"];
    let value = bytes;
    let index = 0;
    while (value >= 1024 && index < units.length - 1) {
      value /= 1024;
      index += 1;
    }
    return `${value.toFixed(index < 2 ? 0 : 1)} ${units[index]}`;
  }

  function showError(error) {
    console.error(error);
    elements.loading.classList.add("done");
    elements.error.hidden = false;
    elements.error.textContent = `加载失败：${error.message || error}`;
  }

  function clearError() {
    elements.error.hidden = true;
    elements.error.textContent = "";
  }

  async function fetchJson(url, options = {}) {
    const response = await fetch(url, { cache: "no-store", ...options });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(payload.error || `${response.status} ${response.statusText}`);
    }
    return payload;
  }

  function selectedDataset() {
    return state.catalog.find((dataset) => dataset.id === elements.datasetSelect.value);
  }

  function renderCatalog(payload) {
    state.catalog = payload.datasets;
    setText("#datasetCount", `${payload.count} 条记录 · ${payload.collectionRoot}`);
    elements.datasetSelect.innerHTML = "";
    const groups = new Map();
    payload.datasets.forEach((dataset) => {
      if (!groups.has(dataset.group)) groups.set(dataset.group, []);
      groups.get(dataset.group).push(dataset);
    });
    groups.forEach((datasets, group) => {
      const optgroup = document.createElement("optgroup");
      optgroup.label = group || "未分组";
      datasets.forEach((dataset) => {
        const option = document.createElement("option");
        option.value = dataset.id;
        const stateLabel = dataset.ready ? "已缓存" : "需生成";
        option.textContent = `[${stateLabel}] ${dataset.relativeDirectory}`;
        option.disabled = !dataset.supported;
        optgroup.appendChild(option);
      });
      elements.datasetSelect.appendChild(optgroup);
    });

    const queryId = new URLSearchParams(location.search).get("dataset");
    const requested = state.catalog.some((dataset) => dataset.id === queryId)
      ? queryId
      : payload.defaultId;
    if (requested) elements.datasetSelect.value = requested;
    updateSelectedDataset();
  }

  function updateSelectedDataset() {
    const dataset = selectedDataset();
    if (!dataset) return;
    setText(
      "#selectedDatasetMeta",
      `${dataset.relativePath} · ${formatBytes(dataset.bytes)} · ${dataset.calibration || "无标定"}`,
    );
    const stateElement = $("#selectedDatasetState");
    stateElement.className = "";
    if (!dataset.supported) {
      stateElement.textContent = "缺少标定，无法重算";
      stateElement.classList.add("error");
      elements.loadDataset.disabled = true;
    } else if (dataset.ready) {
      stateElement.textContent = "缓存就绪";
      stateElement.classList.add("ready");
      elements.loadDataset.textContent = "载入数据";
      elements.loadDataset.disabled = false;
    } else {
      stateElement.textContent = "首次打开需生成缓存";
      stateElement.classList.add("missing");
      elements.loadDataset.textContent = "生成并载入";
      elements.loadDataset.disabled = false;
    }
  }

  function updateGeneration(status) {
    const active = ["queued", "running"].includes(status.state);
    elements.generationPanel.hidden = !(active || status.state === "error");
    elements.generationMessage.textContent = status.message || status.state;
    const progress = Math.min(Math.max(Number(status.progress || 0), 0), 100);
    elements.generationPercent.textContent = `${progress}%`;
    elements.generationBar.style.width = `${progress}%`;
    elements.loadDataset.disabled = active;
    const stateElement = $("#selectedDatasetState");
    if (active) {
      stateElement.textContent = status.state === "queued" ? "生成队列中" : "正在生成";
      stateElement.className = "missing";
    } else if (status.state === "error") {
      stateElement.textContent = "生成失败";
      stateElement.className = "error";
      elements.loadDataset.disabled = false;
    }
  }

  async function refreshCatalog(keepSelection = true) {
    const selected = keepSelection ? elements.datasetSelect.value : null;
    const payload = await fetchJson("/api/datasets?preferReady=0");
    renderCatalog(payload);
    if (selected && state.catalog.some((dataset) => dataset.id === selected)) {
      elements.datasetSelect.value = selected;
      updateSelectedDataset();
    }
  }

  async function requestDataset() {
    clearError();
    const dataset = selectedDataset();
    if (!dataset || !dataset.supported) return;
    const status = await fetchJson(`/api/datasets/${dataset.id}/status`);
    if (status.state === "ready" || status.state === "completed") {
      await loadDataset(dataset.id);
      return;
    }
    const started = await fetchJson(`/api/datasets/${dataset.id}/generate`, {
      method: "POST",
    });
    updateGeneration(started);
    pollGeneration(dataset.id);
  }

  function pollGeneration(datasetId) {
    clearTimeout(state.pollTimer);
    const poll = async () => {
      try {
        const status = await fetchJson(`/api/datasets/${datasetId}/status`);
        updateGeneration(status);
        if (status.state === "ready" || status.state === "completed") {
          await refreshCatalog(true);
          if (elements.datasetSelect.value === datasetId) await loadDataset(datasetId);
          return;
        }
        if (status.state === "error") return;
        state.pollTimer = window.setTimeout(poll, 1000);
      } catch (error) {
        showError(error);
      }
    };
    poll();
  }

  function datasetAssetUrl(base, manifestPath) {
    const filename = String(manifestPath).split("/").pop();
    return `${base}${filename}`;
  }

  function configureVideo(id, camera, videoPath, posterPath, assetBase) {
    const video = document.getElementById(id);
    video.pause();
    video.src = datasetAssetUrl(assetBase, videoPath);
    video.poster = datasetAssetUrl(assetBase, posterPath);
    video.dataset.offset = String(camera?.startOffsetSeconds || 0);
    video.load();
  }

  function configureVideoSources(manifest, datasetId) {
    const cameras = manifest.cameras;
    const assetBase = `/dataset-assets/${datasetId}/`;
    configureVideo("frontRaw", cameras.front, cameras.front.video, cameras.front.poster, assetBase);
    configureVideo(
      "frontProjection",
      cameras.front,
      cameras.projection.video,
      cameras.projection.poster,
      assetBase,
    );
    configureVideo(
      "frontRawMirror",
      cameras.front,
      cameras.front.video,
      cameras.front.poster,
      assetBase,
    );
    configureVideo("leftRaw", cameras.left, cameras.left.video, cameras.left.poster, assetBase);
    configureVideo("rightRaw", cameras.right, cameras.right.video, cameras.right.poster, assetBase);
  }

  async function loadDataset(datasetId) {
    clearError();
    pauseAll();
    elements.loadDataset.disabled = true;
    elements.loadDataset.textContent = "正在载入…";
    const assetBase = `/dataset-assets/${datasetId}/`;
    const [manifest, telemetry] = await Promise.all([
      fetchJson(`${assetBase}manifest.json`),
      fetchJson(`${assetBase}telemetry.json`),
    ]);
    if (!telemetry.frames?.length) throw new Error("遥测文件没有帧");

    state.activeDatasetId = datasetId;
    state.manifest = manifest;
    state.frames = telemetry.frames;
    state.frameIndex = -1;
    configureVideoSources(manifest, datasetId);
    fillSummary(manifest);
    renderTopics(manifest.topics, $("#topicFilter").value);
    prepareTelemetry();
    seekTo(0);
    updateTelemetry(0, true);
    elements.generationPanel.hidden = true;
    elements.loadDataset.disabled = false;
    elements.loadDataset.textContent = "重新载入";
    const dataset = state.catalog.find((item) => item.id === datasetId);
    if (dataset) {
      dataset.ready = true;
      updateSelectedDataset();
      elements.loadDataset.textContent = "重新载入";
    }
    history.replaceState(null, "", `${location.pathname}?dataset=${encodeURIComponent(datasetId)}`);
  }

  function fillSummary(manifest) {
    const dataset = manifest.dataset;
    const front = manifest.cameras.front;
    setText("#datasetName", `${dataset.bag} · ${front.width}×${front.height}`);
    setText("#findingText", "未保存投影 · 可以重新计算");
    setText("#findingDetail", manifest.finding.summary);
    setText("#durationMetric", `${dataset.durationSeconds.toFixed(2)} s`);
    setText("#framesMetric", `前视 ${front.frames.toLocaleString("zh-CN")} 帧`);
    setText("#syncMetric", `平均 ${manifest.method.meanPoseSyncMs.toFixed(2)} ms`);
    setText("#topicsMetric", `${dataset.topicCount} topics`);
    setText("#messagesMetric", `${dataset.messageCount.toLocaleString("zh-CN")} 条消息`);
    setText("#handCameraNote", manifest.finding.handCameraNote);
    ["front", "left", "right"].forEach((name) => {
      const camera = manifest.cameras[name];
      setText(
        `#${name}Meta`,
        `${camera.width}×${camera.height} · ${camera.frames}F · ${camera.fps.toFixed(2)}FPS`,
      );
    });
    const distortion = manifest.method.distortion;
    const allZero = distortion.every((value) => Math.abs(value) < 1e-12);
    setText("#distortionFact", allZero ? "全 0（已对齐画面）" : distortion.join(", "));
    setText("#bagFact", dataset.bag);
    setText("#sizeFact", formatBytes(dataset.bagBytes));
    setText(
      "#recordedFact",
      new Date(dataset.recordedAt).toLocaleString("zh-CN", {
        hour12: false,
        timeZone: "Asia/Shanghai",
      }),
    );
    setText("#calibrationFact", dataset.calibration);
    state.duration = front.durationSeconds;
    state.frontFps = front.fps;
    elements.timeline.max = String(state.duration);
    elements.totalTime.textContent = formatTime(state.duration);
    elements.frameInput.max = String(front.frames);
    elements.frameInput.value = "1";
    elements.frameTotal.textContent = `/ ${front.frames}`;
    elements.currentFrame.textContent = `F 1 / ${front.frames}`;
  }

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function renderTopics(topics, query = "") {
    if (!topics) return;
    const needle = query.trim().toLowerCase();
    const visible = topics.filter((topic) =>
      `${topic.topic} ${topic.schema} ${topic.encoding}`.toLowerCase().includes(needle),
    );
    $("#topicRows").innerHTML = visible
      .map(
        (topic) => `
          <tr>
            <td>${escapeHtml(topic.topic)}</td>
            <td>${escapeHtml(topic.schema)}</td>
            <td>${topic.count.toLocaleString("zh-CN")}</td>
            <td>${escapeHtml(topic.encoding)}</td>
          </tr>`,
      )
      .join("");
  }

  function setupTabs() {
    $$(".tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const selected = tab.dataset.view;
        $$(".tab").forEach((item) => item.classList.toggle("active", item === tab));
        $$(".view").forEach((view) => {
          const active = view.id === `view-${selected}`;
          view.hidden = !active;
          view.classList.toggle("active", active);
        });
      });
    });
  }

  function setupVideoElements() {
    state.master = $("#frontRaw");
    state.videos = $$(".synced-video");
    state.videos.forEach((video) => {
      video.muted = true;
      video.addEventListener("click", togglePlayback);
    });
    state.master.addEventListener("ended", () => {
      pauseAll();
      updatePlaybackButton();
    });
  }

  function desiredVideoTime(video, globalTime) {
    const offset = Number(video.dataset.offset || 0);
    const duration = Number.isFinite(video.duration) ? video.duration : state.duration;
    return Math.min(Math.max(globalTime - offset, 0), Math.max(duration - 0.001, 0));
  }

  function syncVideos(force = false) {
    if (!state.master?.src) return;
    const globalTime = state.master.currentTime;
    const playing = !state.master.paused && !state.master.ended;
    state.videos.forEach((video) => {
      if (video === state.master || video.readyState === 0) return;
      const desired = desiredVideoTime(video, globalTime);
      if (force || Math.abs(video.currentTime - desired) > 0.07) {
        try {
          video.currentTime = desired;
        } catch {
          // Metadata can still be loading; the next pass retries.
        }
      }
      video.playbackRate = state.master.playbackRate;
      if (playing && video.paused) video.play().catch(() => {});
      else if (!playing && !video.paused) video.pause();
    });
  }

  async function playAll() {
    if (!state.activeDatasetId) return;
    if (state.master.ended || state.master.currentTime >= state.duration - 0.02) seekTo(0);
    syncVideos(true);
    await Promise.all(state.videos.map((video) => video.play().catch(() => null)));
    updatePlaybackButton();
  }

  function pauseAll() {
    state.videos.forEach((video) => video.pause());
  }

  function togglePlayback() {
    if (!state.activeDatasetId) return;
    if (state.master.paused) playAll();
    else {
      pauseAll();
      updatePlaybackButton();
    }
  }

  function updatePlaybackButton() {
    const playing = state.master && !state.master.paused && !state.master.ended;
    elements.playIcon.textContent = playing ? "Ⅱ" : "▶";
    elements.playIcon.style.marginLeft = playing ? "0" : "2px";
    elements.playPause.setAttribute("aria-label", playing ? "暂停" : "播放");
  }

  function seekTo(seconds) {
    if (!state.activeDatasetId || !state.master) return;
    const target = Math.min(Math.max(seconds, 0), state.duration);
    try {
      state.master.currentTime = desiredVideoTime(state.master, target);
    } catch {
      // Video metadata may not have arrived yet.
    }
    syncVideos(true);
    updateTimeline(target);
  }

  function updateTimeline(time) {
    const safe = Math.min(Math.max(time, 0), state.duration);
    elements.timeline.value = String(safe);
    elements.currentTime.textContent = formatTime(safe);
    const totalFrames = state.frames.length;
    const frameNumber = totalFrames
      ? Math.min(
          Math.max(Math.floor(safe * state.frontFps + 1e-6) + 1, 1),
          totalFrames,
        )
      : 0;
    elements.currentFrame.textContent = frameNumber
      ? `F ${frameNumber} / ${totalFrames}`
      : "F — / —";
    if (document.activeElement !== elements.frameInput && frameNumber) {
      elements.frameInput.value = String(frameNumber);
    }
    const progress = state.duration ? (safe / state.duration) * 100 : 0;
    elements.timeline.style.background =
      `linear-gradient(90deg, var(--accent) ${progress}%, #294039 ${progress}%)`;
    updateTelemetry(safe);
  }

  function animationLoop() {
    if (state.activeDatasetId) {
      const time = state.master.currentTime;
      updateTimeline(time);
      if (!state.master.paused) syncVideos(false);
      updatePlaybackButton();
    }
    state.animationFrame = requestAnimationFrame(animationLoop);
  }

  function setupTransport() {
    elements.playPause.addEventListener("click", togglePlayback);
    $("#skipBack").addEventListener("click", () => seekTo(state.master.currentTime - 5));
    $("#skipForward").addEventListener("click", () => seekTo(state.master.currentTime + 5));
    elements.timeline.addEventListener("input", () => seekTo(Number(elements.timeline.value)));
    const jumpToFrame = () => {
      if (!state.activeDatasetId || !state.frames.length) return;
      const requested = Math.trunc(Number(elements.frameInput.value));
      if (!Number.isFinite(requested)) return;
      const frameNumber = Math.min(Math.max(requested, 1), state.frames.length);
      elements.frameInput.value = String(frameNumber);
      seekTo((frameNumber - 1) / state.frontFps);
    };
    $("#jumpFrame").addEventListener("click", jumpToFrame);
    elements.frameInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        jumpToFrame();
        elements.frameInput.select();
      }
    });
    elements.speed.addEventListener("change", () => {
      const rate = Number(elements.speed.value);
      state.videos.forEach((video) => {
        video.playbackRate = rate;
      });
    });
    document.addEventListener("keydown", (event) => {
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "SELECT") return;
      if (event.code === "Space") {
        event.preventDefault();
        togglePlayback();
      } else if (event.code === "ArrowLeft") seekTo(state.master.currentTime - 1);
      else if (event.code === "ArrowRight") seekTo(state.master.currentTime + 1);
    });
  }

  function nearestFrameIndex(time) {
    const frames = state.frames;
    if (!frames.length) return -1;
    let low = 0;
    let high = frames.length - 1;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (frames[middle].t < time) low = middle + 1;
      else high = middle;
    }
    if (low > 0 && Math.abs(frames[low - 1].t - time) <= Math.abs(frames[low].t - time)) {
      return low - 1;
    }
    return low;
  }

  function prepareTelemetry() {
    ["left", "right"].forEach((side) => {
      const values = state.frames
        .map((frame) => frame[side].gripper)
        .filter((value) => Number.isFinite(value));
      state.gripRanges[side] = { min: Math.min(...values), max: Math.max(...values) };
    });
    const allX = [];
    const allY = [];
    state.frames.forEach((frame) => {
      ["left", "right"].forEach((side) => {
        allX.push(frame[side].p[0]);
        allY.push(frame[side].p[1]);
      });
    });
    const minX = Math.min(...allX);
    const maxX = Math.max(...allX);
    const minY = Math.min(...allY);
    const maxY = Math.max(...allY);
    state.trajectoryBounds = {
      minX,
      maxX,
      minY,
      maxY,
      spanX: Math.max(maxX - minX, 0.02),
      spanY: Math.max(maxY - minY, 0.02),
    };
  }

  function updateArmReadout(side, values) {
    const prefix = side;
    ["X", "Y", "Z"].forEach((axis, index) => {
      setText(`#${prefix}${axis}`, `${(values.p[index] * 1000).toFixed(1)} mm`);
    });
    setText(`#${prefix}Sync`, `${values.poseSyncMs.toFixed(2)} ms`);
    setText(
      `#${prefix}Grip`,
      Number.isFinite(values.gripper) ? values.gripper.toFixed(4) : "—",
    );
    const range = state.gripRanges[side];
    const denominator = Math.max(range.max - range.min, 1e-9);
    const percent = Number.isFinite(values.gripper)
      ? ((values.gripper - range.min) / denominator) * 100
      : 0;
    $(`#${prefix}GripBar`).style.width = `${Math.min(Math.max(percent, 2), 100)}%`;
  }

  function updateTelemetry(time, force = false) {
    const index = nearestFrameIndex(time);
    if (index < 0 || (!force && index === state.frameIndex)) return;
    state.frameIndex = index;
    const frame = state.frames[index];
    updateArmReadout("left", frame.left);
    updateArmReadout("right", frame.right);
    setText(
      "#frameCounter",
      `FRAME ${String(index + 1).padStart(3, "0")} / ${state.frames.length}`,
    );
    drawTrajectory(index);
  }

  function drawTrajectory(currentIndex) {
    const canvas = elements.canvas;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height || !state.trajectoryBounds || currentIndex < 0) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(rect.width * ratio);
    const pixelHeight = Math.round(rect.height * ratio);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, rect.width, rect.height);
    const padding = 28;
    const bounds = state.trajectoryBounds;
    const toPoint = (position) => [
      padding + ((position[0] - bounds.minX) / bounds.spanX) * (rect.width - padding * 2),
      rect.height -
        padding -
        ((position[1] - bounds.minY) / bounds.spanY) * (rect.height - padding * 2),
    ];
    context.setLineDash([3, 5]);
    context.strokeStyle = "rgba(151, 186, 175, 0.13)";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(padding, rect.height / 2);
    context.lineTo(rect.width - padding, rect.height / 2);
    context.moveTo(rect.width / 2, padding);
    context.lineTo(rect.width / 2, rect.height - padding);
    context.stroke();
    context.setLineDash([]);
    [
      ["left", "#00ff00"],
      ["right", "#258cff"],
    ].forEach(([side, color]) => {
      const drawPath = (end, alpha, width) => {
        context.beginPath();
        for (let index = 0; index <= end; index += 1) {
          const [x, y] = toPoint(state.frames[index][side].p);
          if (index === 0) context.moveTo(x, y);
          else context.lineTo(x, y);
        }
        context.globalAlpha = alpha;
        context.strokeStyle = color;
        context.lineWidth = width;
        context.stroke();
      };
      drawPath(state.frames.length - 1, 0.15, 1.3);
      drawPath(currentIndex, 0.82, 2);
      const [x, y] = toPoint(state.frames[currentIndex][side].p);
      context.globalAlpha = 1;
      context.fillStyle = color;
      context.beginPath();
      context.arc(x, y, 4.5, 0, Math.PI * 2);
      context.fill();
      context.strokeStyle = "#07100f";
      context.lineWidth = 2;
      context.stroke();
    });
    context.globalAlpha = 1;
  }

  async function initialize() {
    try {
      setupTabs();
      setupVideoElements();
      setupTransport();
      elements.datasetSelect.addEventListener("change", updateSelectedDataset);
      elements.loadDataset.addEventListener("click", () => requestDataset().catch(showError));
      $("#topicFilter").addEventListener("input", (event) => {
        renderTopics(state.manifest?.topics, event.target.value);
      });
      const resizeObserver = new ResizeObserver(() => {
        state.frameIndex = -1;
        updateTelemetry(state.master?.currentTime || 0, true);
      });
      resizeObserver.observe(elements.canvas);
      const catalog = await fetchJson("/api/datasets");
      renderCatalog(catalog);
      const initial = selectedDataset();
      if (initial?.ready) await loadDataset(initial.id);
      elements.loading.classList.add("done");
      updatePlaybackButton();
      state.animationFrame = requestAnimationFrame(animationLoop);
    } catch (error) {
      showError(error);
    }
  }

  initialize();
})();
