(() => {
  "use strict";

  const MAX_BYTES = 10 * 1024 * 1024;
  const IMAGE_EXTENSIONS = /\.(jpe?g|png|webp|bmp)$/i;

  const state = {
    info: null,
    activeSampleId: null,
    previewUrl: null,
    request: null,
    selectionToken: 0,
  };

  const el = {
    initError: document.getElementById("initError"),
    viewer: document.getElementById("viewer"),
    fileInput: document.getElementById("fileInput"),
    viewerPlaceholder: document.getElementById("viewerPlaceholder"),
    previewImage: document.getElementById("previewImage"),
    imageMetaLeft: document.getElementById("imageMetaLeft"),
    imageMetaRight: document.getElementById("imageMetaRight"),
    inputPaneMeta: document.getElementById("inputPaneMeta"),
    uploadButton: document.getElementById("uploadButton"),
    pasteButton: document.getElementById("pasteButton"),
    clearButton: document.getElementById("clearButton"),
    sampleSection: document.getElementById("sampleSection"),
    sampleGrid: document.getElementById("sampleGrid"),
    sampleSourceLabel: document.getElementById("sampleSourceLabel"),
    sampleNote: document.getElementById("sampleNote"),
    resultArea: document.getElementById("resultArea"),
    resultMeta: document.getElementById("resultMeta"),
    footerMetrics: document.getElementById("footerMetrics"),
  };

  const escapeHtml = (value) =>
    String(value).replace(/[&<>"']/g, (character) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[character]));

  const isNumber = (value) => typeof value === "number" && Number.isFinite(value);

  const percent = (value, digits = 1) =>
    isNumber(value) ? `${(value * 100).toFixed(digits)}%` : "—";

  const fixed = (value, digits = 4) => (isNumber(value) ? value.toFixed(digits) : "—");

  const formatProbability = (value) => {
    if (!isNumber(value)) return "—";
    if (value > 0 && value < 0.0005) return "<0.1%";
    return `${(value * 100).toFixed(1)}%`;
  };

  const formatBytes = (bytes) => {
    if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  };

  const extensionFromMime = (type) => {
    const map = {
      "image/jpeg": "jpg",
      "image/png": "png",
      "image/webp": "webp",
      "image/bmp": "bmp",
      "image/gif": "gif",
    };
    return map[type] || "png";
  };

  const swatchClass = (key) => (key === "vgg11_bn" ? "vgg" : "");

  function showInitError(message) {
    el.initError.textContent = message;
    el.initError.hidden = false;
  }

  function setResultMeta(text) {
    el.resultMeta.textContent = text;
  }

  function setResultBusy(busy) {
    el.resultArea.setAttribute("aria-busy", busy ? "true" : "false");
  }

  function cancelCurrentRequest() {
    if (state.request) {
      state.request.abort();
      state.request = null;
    }
  }

  function revokePreview() {
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
  }

  function clearActiveSample() {
    state.activeSampleId = null;
    el.sampleGrid.querySelectorAll(".sample").forEach((node) => {
      node.classList.remove("is-active");
      node.setAttribute("aria-pressed", "false");
    });
  }

  function setActiveSample(sampleId) {
    clearActiveSample();
    state.activeSampleId = sampleId;
    el.sampleGrid.querySelectorAll(".sample").forEach((node) => {
      if (node.dataset.sampleId !== sampleId) return;
      node.classList.add("is-active");
      node.setAttribute("aria-pressed", "true");
    });
  }

  function setViewerImage(blob, metaLeft, paneMeta, alt) {
    revokePreview();
    const url = URL.createObjectURL(blob);
    state.previewUrl = url;
    el.previewImage.onload = () => {
      if (state.previewUrl !== url) return;
      el.imageMetaRight.textContent =
        `${el.previewImage.naturalWidth} × ${el.previewImage.naturalHeight}`;
    };
    el.previewImage.onerror = () => {
      if (state.previewUrl !== url) return;
      showErrorState("图片无法显示，请换一张图片重试。");
    };
    el.previewImage.alt = alt || "当前输入图片";
    el.previewImage.src = url;
    el.previewImage.hidden = false;
    el.viewerPlaceholder.hidden = true;
    el.viewer.classList.add("has-image");
    el.imageMetaLeft.textContent = metaLeft || "";
    el.imageMetaRight.textContent = "";
    el.inputPaneMeta.textContent = paneMeta || "输入图片";
    el.clearButton.disabled = false;
  }

  function resetViewer() {
    revokePreview();
    el.previewImage.onload = null;
    el.previewImage.onerror = null;
    el.previewImage.removeAttribute("src");
    el.previewImage.hidden = true;
    el.previewImage.alt = "当前输入图片";
    el.viewerPlaceholder.hidden = false;
    el.viewer.classList.remove("has-image", "dragging");
    el.imageMetaLeft.textContent = "";
    el.imageMetaRight.textContent = "";
    el.inputPaneMeta.textContent = "待输入";
    el.clearButton.disabled = true;
  }

  function renderEmptyState() {
    setResultBusy(false);
    setResultMeta("2 个模型 · 本地 CPU");
    el.resultArea.innerHTML = `
      <div class="empty-result">
        <strong>未选择图片</strong>
        <p>上传图片或选择左侧示例。两个模型会各自输出 Top-1 类别、置信度和八类概率。</p>
      </div>`;
  }

  function renderLoadingState() {
    setResultBusy(true);
    setResultMeta("2 个模型 · 推理中");
    el.resultArea.innerHTML = `
      <div class="loading-result">
        <span class="loading-dot" aria-hidden="true"></span>
        <span>正在本地运行两个模型…</span>
      </div>`;
  }

  function showErrorState(message) {
    setResultBusy(false);
    setResultMeta("2 个模型 · 本地 CPU");
    el.resultArea.innerHTML = `
      <div class="error-result">
        <strong>识别失败</strong>
        <p>${escapeHtml(message || "请换一张图片后重试")}</p>
      </div>`;
  }

  function renderFooterMetrics() {
    const models = (state.info && state.info.models) || [];
    if (!models.length) {
      el.footerMetrics.textContent = "最终测试结果不可用";
      return;
    }
    const summary = models
      .map((model) => (
        `${model.title} Acc ${percent(model.test_accuracy, 2)} · Macro-F1 ${fixed(model.test_macro_f1, 4)}`
      ))
      .join(" · ");
    el.footerMetrics.textContent = `最终测试（1,370 张）：${summary}`;
  }

  function renderSamples() {
    const samples = (state.info && state.info.samples) || [];
    if (!samples.length) {
      el.sampleSection.hidden = true;
      return;
    }

    el.sampleSection.hidden = false;
    el.sampleGrid.innerHTML = "";
    for (const sample of samples) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample";
      button.dataset.sampleId = sample.id;
      button.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-label", `示例 ${sample.id}：${sample.class_name_zh} ${sample.class_name}`);
      button.title = `${sample.id} · 真实类别：${sample.class_name_zh}（${sample.class_name}）`;

      const image = document.createElement("img");
      image.src = sample.url;
      image.alt = `${sample.class_name_zh} 示例图片`;
      image.loading = "lazy";
      image.decoding = "async";

      const label = document.createElement("span");
      label.textContent = sample.class_name_zh;
      button.append(image, label);

      button.addEventListener("click", () => selectSample(sample));
      el.sampleGrid.append(button);
    }

    const allTest = samples.every((sample) => sample.split === "test");
    el.sampleSourceLabel.textContent = allTest
      ? "8 类各一张 · 最终测试集"
      : "8 类各一张";

    const notes = [];
    if (samples[0].source_note) notes.push(samples[0].source_note);
    if (state.info.class_name_note) notes.push(state.info.class_name_note);
    el.sampleNote.textContent = notes.length ? `${notes.join("；")}。` : "";
  }

  function renderVerdict(predictions, sample) {
    const first = predictions[0];
    const allAgree = predictions.every((item) => item.predicted_id === first.predicted_id);
    const headline = allAgree
      ? `两模型一致 · ${escapeHtml(first.predicted_class_zh)} <span class="en">${escapeHtml(first.predicted_class)}</span>`
      : "两模型判断不同";

    const parts = [];
    if (sample) {
      parts.push(
        `<span>示例真实类别：<strong>${escapeHtml(sample.class_name_zh)} ${escapeHtml(sample.class_name)}</strong></span>`
      );
      for (const prediction of predictions) {
        const correct = prediction.predicted_class === sample.class_name;
        parts.push(
          `<span>${escapeHtml(prediction.title)} <span class="${correct ? "ok" : "bad"}">${correct ? "分类正确" : "分类错误"}</span></span>`
        );
      }
    } else if (!allAgree) {
      for (const prediction of predictions) {
        parts.push(
          `<span>${escapeHtml(prediction.title)} 判为 <strong>${escapeHtml(prediction.predicted_class_zh)} ${escapeHtml(prediction.predicted_class)}</strong></span>`
        );
      }
    }

    return `
      <div class="verdict">
        <div class="verdict-main">${headline}</div>
        ${parts.length ? `<div class="verdict-detail">${parts.join("")}</div>` : ""}
      </div>`;
  }

  function renderModelTable(predictions) {
    const rows = predictions.map((prediction) => {
      const latency = isNumber(prediction.latency_ms)
        ? `${prediction.latency_ms.toFixed(1)} ms`
        : "—";
      return `
        <tr>
          <td>
            <div class="model-cell">
              <span class="model-name"><i class="swatch ${swatchClass(prediction.key)}"></i>${escapeHtml(prediction.title)}</span>
              <span class="exp">${escapeHtml(prediction.experiment_id)}</span>
            </div>
          </td>
          <td>
            <div class="pred-cell">
              <strong>${escapeHtml(prediction.predicted_class_zh)}</strong>
              <span class="en">${escapeHtml(prediction.predicted_class)}</span>
            </div>
          </td>
          <td class="num"><span class="conf">${percent(prediction.confidence, 1)}</span></td>
          <td class="num"><span class="latency">${latency}</span></td>
        </tr>`;
    }).join("");

    return `
      <div class="table-wrap">
        <table class="model-table" aria-label="两个模型的 Top-1 预测对比">
          <thead>
            <tr>
              <th>模型</th>
              <th>Top-1 类别</th>
              <th class="num">置信度</th>
              <th class="num">耗时</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
  }

  function renderProbabilityTable(predictions, sample) {
    const leftModel = predictions[0];
    const rightModel = predictions[1];
    const leftSwatch = swatchClass(leftModel.key);
    const rightSwatch = swatchClass(rightModel.key);
    const classMap = new Map();

    for (const [model, side] of [[leftModel, "left"], [rightModel, "right"]]) {
      for (const item of model.probabilities || []) {
        let row = classMap.get(item.class_id);
        if (!row) {
          row = {
            class_id: item.class_id,
            class_name: item.class_name,
            class_name_zh: item.class_name_zh,
            left: 0,
            right: 0,
          };
          classMap.set(item.class_id, row);
        }
        row[side] = Number(item.probability);
      }
    }

    const rows = [...classMap.values()].sort(
      (left, right) => (right.left + right.right) - (left.left + left.right)
    );

    const barCell = (value, swatch) => {
      const clamped = isNumber(value) ? Math.max(0, Math.min(1, value)) : 0;
      return `
        <div class="bar-cell">
          <span class="track"><span class="fill ${swatch}" style="width:${(clamped * 100).toFixed(2)}%"></span></span>
          <span class="pct">${formatProbability(clamped)}</span>
        </div>`;
    };

    const body = rows.map((row) => {
      const truth = Boolean(sample && row.class_name === sample.class_name);
      const isTop = row.class_id === leftModel.predicted_id || row.class_id === rightModel.predicted_id;
      const rowClass = [isTop ? "is-top" : "", truth ? "is-truth" : ""].filter(Boolean).join(" ");
      return `
        <tr${rowClass ? ` class="${rowClass}"` : ""}>
          <td class="cls">
            <div class="cls-inner">
              <span class="cls-name">${escapeHtml(row.class_name_zh)}</span>
              <span class="en">${escapeHtml(row.class_name)}</span>
              ${truth ? '<span class="true-mark">真实</span>' : ""}
            </div>
          </td>
          <td>${barCell(row.left, leftSwatch)}</td>
          <td>${barCell(row.right, rightSwatch)}</td>
        </tr>`;
    }).join("");

    return `
      <div class="table-wrap">
        <table class="prob-table" aria-label="八类概率对比">
          <thead>
            <tr>
              <th>类别</th>
              <th><span class="series"><i class="swatch ${leftSwatch}"></i>${escapeHtml(leftModel.title)}</span></th>
              <th><span class="series"><i class="swatch ${rightSwatch}"></i>${escapeHtml(rightModel.title)}</span></th>
            </tr>
          </thead>
          <tbody>${body}</tbody>
        </table>
      </div>`;
  }

  function renderInputDetails(data) {
    if (!data.processed_preview) return "";
    const width = escapeHtml(data.image_width ?? "—");
    const height = escapeHtml(data.image_height ?? "—");
    return `
      <details class="input-details">
        <summary>查看模型输入（224 × 224 中心裁剪）</summary>
        <div class="input-details-body">
          <img src="${escapeHtml(data.processed_preview)}" alt="模型输入预处理结果">
          <p>原始图片 ${width} × ${height} 像素。模型将 RGB 图片居中裁剪并缩放到 224 × 224，再按训练配置做 ImageNet 归一化；超出中心区域的部分不参与判断。</p>
        </div>
      </details>`;
  }

  function renderResult(data, sample) {
    const predictions = Array.isArray(data.predictions) ? data.predictions : [];
    if (predictions.length < 2) {
      showErrorState("服务没有返回完整的双模型结果");
      return;
    }

    setResultBusy(false);
    const elapsed = isNumber(data.elapsed_ms) ? `${data.elapsed_ms.toFixed(1)} ms` : "—";
    setResultMeta(`2 个模型 · ${elapsed}`);

    el.resultArea.innerHTML = [
      renderVerdict(predictions, sample),
      renderModelTable(predictions),
      '<div class="prob-head"><h3>8 类概率对比</h3><span class="meta">按两模型平均概率排序</span></div>',
      renderProbabilityTable(predictions, sample),
      renderInputDetails(data),
      '<div class="result-foot"><span>输入 224 × 224 · RGB · ImageNet 归一化</span><span>置信度为 softmax 输出</span></div>',
    ].join("");
  }

  function validateFile(file) {
    if (!file) return "没有选择文件";
    if (file.size === 0) return "文件为空";
    if (file.size > MAX_BYTES) return "图片不能超过 10 MB";
    const looksLikeImage = file.type.startsWith("image/") || IMAGE_EXTENSIONS.test(file.name);
    if (!looksLikeImage) return "请选择 JPG、PNG 或 WebP 图片";
    return null;
  }

  async function runPrediction(blob, filename, sample, token) {
    cancelCurrentRequest();
    const controller = new AbortController();
    state.request = controller;
    renderLoadingState();

    const form = new FormData();
    form.append("file", blob, filename);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      let payload = null;
      try {
        payload = await response.json();
      } catch {
        payload = null;
      }
      if (!response.ok) {
        const detail = payload && payload.detail
          ? String(payload.detail)
          : `请求失败（HTTP ${response.status}）`;
        throw new Error(detail);
      }
      if (token !== state.selectionToken || controller !== state.request) return;
      renderResult(payload, sample);
    } catch (error) {
      if (error.name === "AbortError") return;
      if (token !== state.selectionToken) return;
      showErrorState(error.message || "推理失败，请稍后重试");
    } finally {
      if (state.request === controller) state.request = null;
    }
  }

  async function handleUpload(file) {
    const problem = validateFile(file);
    if (problem) {
      state.selectionToken += 1;
      cancelCurrentRequest();
      showErrorState(problem);
      return;
    }

    const token = ++state.selectionToken;
    cancelCurrentRequest();
    clearActiveSample();
    setViewerImage(
      file,
      `${file.name} · ${formatBytes(file.size)}`,
      "上传图片",
      file.name
    );
    await runPrediction(file, file.name, null, token);
  }

  async function selectSample(sample) {
    const token = ++state.selectionToken;
    cancelCurrentRequest();
    setActiveSample(sample.id);

    try {
      const response = await fetch(sample.url);
      if (!response.ok) throw new Error("示例图片加载失败");
      const blob = await response.blob();
      if (token !== state.selectionToken) return;
      setViewerImage(
        blob,
        sample.crop_path || `示例 ${sample.id}`,
        `示例 ${sample.id}`,
        `${sample.class_name_zh} 示例图片`
      );
      await runPrediction(blob, `${sample.id}.jpg`, sample, token);
    } catch (error) {
      if (token !== state.selectionToken) return;
      showErrorState(error.message || "示例图片加载失败");
    }
  }

  function clearAll() {
    state.selectionToken += 1;
    cancelCurrentRequest();
    clearActiveSample();
    resetViewer();
    renderEmptyState();
    el.fileInput.value = "";
  }

  function ensureFileName(file) {
    if (file.name && file.name.trim()) return file;
    return new File(
      [file],
      `clipboard.${extensionFromMime(file.type || "image/png")}`,
      { type: file.type || "image/png" }
    );
  }

  async function pasteFromClipboard() {
    if (!navigator.clipboard || typeof navigator.clipboard.read !== "function") {
      showErrorState("当前浏览器不支持读取剪贴板，请直接按 Ctrl+V 粘贴。");
      return;
    }
    try {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const imageType = item.types.find((type) => type.startsWith("image/"));
        if (!imageType) continue;
        const blob = await item.getType(imageType);
        const file = new File(
          [blob],
          `clipboard.${extensionFromMime(imageType)}`,
          { type: imageType }
        );
        handleUpload(file);
        return;
      }
      showErrorState("剪贴板里没有图片。");
    } catch (error) {
      showErrorState("无法读取剪贴板，请直接按 Ctrl+V 粘贴或上传文件。");
    }
  }

  function handlePasteEvent(event) {
    const items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (!item.type || !item.type.startsWith("image/")) continue;
      const file = item.getAsFile();
      if (!file) continue;
      event.preventDefault();
      handleUpload(ensureFileName(file));
      return;
    }
  }

  function bindEvents() {
    el.viewer.addEventListener("click", () => el.fileInput.click());

    el.viewer.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        el.fileInput.click();
      }
    });

    el.uploadButton.addEventListener("click", () => el.fileInput.click());
    el.pasteButton.addEventListener("click", pasteFromClipboard);
    el.clearButton.addEventListener("click", clearAll);

    el.fileInput.addEventListener("change", () => {
      const file = el.fileInput.files && el.fileInput.files[0];
      el.fileInput.value = "";
      if (file) handleUpload(file);
    });

    document.addEventListener("paste", handlePasteEvent);
    document.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      if (el.clearButton.disabled) return;
      event.preventDefault();
      clearAll();
    });

    const hasFiles = (event) => Array.from(event.dataTransfer?.types || []).includes("Files");
    let dragDepth = 0;

    el.viewer.addEventListener("dragenter", (event) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      dragDepth += 1;
      el.viewer.classList.add("dragging");
    });

    el.viewer.addEventListener("dragover", (event) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    });

    el.viewer.addEventListener("dragleave", () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) el.viewer.classList.remove("dragging");
    });

    el.viewer.addEventListener("drop", (event) => {
      event.preventDefault();
      dragDepth = 0;
      el.viewer.classList.remove("dragging");
      const files = event.dataTransfer && event.dataTransfer.files;
      if (files && files.length) handleUpload(files[0]);
    });

    window.addEventListener("dragover", (event) => {
      if (hasFiles(event)) event.preventDefault();
    });

    window.addEventListener("drop", (event) => {
      if (hasFiles(event)) event.preventDefault();
    });
  }

  async function init() {
    bindEvents();
    renderEmptyState();

    try {
      const response = await fetch("/api/info", { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      state.info = await response.json();
      renderFooterMetrics();
      renderSamples();

      const requested = new URLSearchParams(window.location.search).get("sample");
      if (requested) {
        const sample = (state.info.samples || []).find((item) => item.id === requested);
        if (sample) await selectSample(sample);
      }
    } catch (error) {
      showInitError("无法连接演示服务，请确认服务已启动后刷新页面。");
      el.footerMetrics.textContent = "最终测试记录加载失败";
      el.sampleSection.hidden = true;
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
