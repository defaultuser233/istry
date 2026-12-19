(() => {
  "use strict";

  const state = {
    busy: false,
    smilesDirty: false,
    lastResult: null,
    toastTimer: null,
  };

  const els = {};

  const REASON_DEFAULTS = "模型对本次预测给出了低可信提示，请结合化学知识谨慎判断。";

  const PANEL_HTML = `
    <div class="retro-header">
      <div class="retro-brand">
        <span class="retro-mark" aria-hidden="true">AI</span>
        <div class="retro-brand-text">
          <strong>逆合成分析</strong>
          <span>单步逆合成 · 产物 → 前体</span>
        </div>
      </div>
      <div class="retro-status" id="retro-status" title="">
        <span class="retro-dot" id="retro-dot"></span>
        <span id="retro-status-text">正在连接本地模型…</span>
      </div>
    </div>
    <p class="retro-hint">在画布中绘制一个目标产物，或粘贴 SMILES 后点击“分析逆合成”。</p>
    <div class="retro-target-box">
      <label class="retro-label" for="retro-smiles">目标产物 SMILES</label>
      <div class="retro-smiles-row">
        <input id="retro-smiles" class="retro-input" type="text" spellcheck="false" autocomplete="off"
          placeholder="例如 CC(=O)Oc1ccccc1C(=O)O" aria-describedby="retro-smiles-error" />
        <button type="button" class="retro-btn retro-btn-ghost" id="retro-load-btn" title="将 SMILES 载入画布">载入</button>
      </div>
      <p class="retro-field-error" id="retro-smiles-error" role="alert" hidden></p>
      <div class="retro-examples" aria-label="示例分子">
        <span class="retro-examples-label">示例</span>
        <button type="button" class="retro-chip" data-smiles="CC(=O)Oc1ccccc1C(=O)O">阿司匹林</button>
        <button type="button" class="retro-chip" data-smiles="CC(=O)Nc1ccc(O)cc1">对乙酰氨基酚</button>
        <button type="button" class="retro-chip" data-smiles="CC(C)Cc1ccc(C(C)C(=O)O)cc1">布洛芬</button>
        <button type="button" class="retro-chip" data-smiles="O=C(O)c1ccccc1O">水杨酸</button>
      </div>
      <div class="retro-run-row">
        <label class="retro-beam" for="retro-beam-size">候选数
          <select id="retro-beam-size">
            <option value="3">3</option>
            <option value="5" selected>5</option>
            <option value="8">8</option>
          </select>
        </label>
        <button type="button" class="retro-btn retro-btn-primary" id="retro-analyze-btn">
          <span id="retro-analyze-label">分析逆合成</span>
        </button>
      </div>
      <div class="retro-mini-actions">
        <button type="button" class="retro-link" id="retro-sync-btn" title="读取画布当前结构">读取画布</button>
        <button type="button" class="retro-link" id="retro-clear-btn" title="清空当前画布">清空画布</button>
      </div>
    </div>
    <div class="retro-results">
      <div class="retro-empty" id="retro-empty">
        <div class="retro-empty-art" aria-hidden="true">⇐</div>
        <strong>等待分析</strong>
        <p>结果会显示预测前体、结构式、置信度和可信度提示。</p>
      </div>
      <div class="retro-alert retro-alert-error" id="retro-error-box" role="alert" hidden>
        <strong>分析未完成</strong>
        <p id="retro-error-text"></p>
      </div>
      <div class="retro-loading" id="retro-loading" hidden>
        <span class="retro-spinner" aria-hidden="true"></span>
        <div>
          <strong>模型正在分析…</strong>
          <p id="retro-loading-text"></p>
        </div>
      </div>
      <div id="retro-content" hidden>
        <div class="retro-alert retro-alert-warn" id="retro-refusal" hidden>
          <strong>可信度提示</strong>
          <ul id="retro-refusal-reasons"></ul>
        </div>
        <div class="retro-summary">
          <div class="retro-summary-head">
            <span class="retro-summary-label">目标产物</span>
            <span class="retro-summary-formula" id="retro-target-formula"></span>
          </div>
          <div class="retro-smiles-line">
            <code id="retro-target-smiles"></code>
            <button type="button" class="retro-copy" id="retro-target-copy">复制</button>
          </div>
          <div class="retro-pills" id="retro-target-pills"></div>
          <p class="retro-note" id="retro-target-note"></p>
        </div>
        <div class="retro-conditions" id="retro-conditions" hidden>
          <div class="retro-section-head">
            <strong>推荐反应条件</strong>
            <span>数据驱动 · 仅供参考</span>
          </div>
          <div class="retro-condition-grid" id="retro-condition-grid"></div>
          <p class="retro-note" id="retro-condition-note"></p>
        </div>
        <div class="retro-section-head">
          <strong>候选原料组合</strong>
          <span id="retro-candidates-meta"></span>
        </div>
        <p class="retro-tip">点击原料片段可设为下一轮目标，继续逐级探索；模型仅做单步预测。</p>
        <div class="retro-candidates" id="retro-candidates"></div>
      </div>
    </div>
    <div class="retro-toast" id="retro-toast" role="status" aria-live="polite"></div>
  `;

  function $(id) {
    return document.getElementById(id);
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function formatNumber(value, digits = 3) {
    return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
  }

  function translateError(message) {
    if (!message) return "未知错误";
    if (message === "Invalid product SMILES") return "SMILES 无法解析为有效的目标产物结构。";
    if (message.startsWith("Input product exceeds")) {
      return "目标产物 SMILES 过长，或包含模型词表之外的字符。";
    }
    if (message.startsWith("beam_size must be")) return "候选数超出允许范围（1–10）。";
    return message;
  }

  function showToast(message, isError = false) {
    if (!els.toast) return;
    els.toast.textContent = message;
    els.toast.classList.toggle("error", isError);
    els.toast.classList.add("show");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => els.toast.classList.remove("show"), 2200);
  }

  function showSmilesError(message) {
    els.smiles.classList.add("input-error");
    els.smilesError.textContent = message;
    els.smilesError.hidden = false;
  }

  function clearSmilesError() {
    els.smiles.classList.remove("input-error");
    els.smilesError.textContent = "";
    els.smilesError.hidden = true;
  }

  function setBusy(busy) {
    state.busy = busy;
    for (const node of [els.analyze, els.loadBtn, els.clearBtn, els.syncBtn, els.beam]) {
      if (node) node.disabled = busy;
    }
    document.querySelectorAll("#retro-pane .retro-chip").forEach((chip) => {
      chip.disabled = busy;
    });
    els.analyzeLabel.textContent = busy ? "分析中…" : "分析逆合成";
  }

  function setView(view) {
    els.empty.hidden = view !== "empty";
    els.errorBox.hidden = view !== "error";
    els.loading.hidden = view !== "loading";
    els.content.hidden = view !== "content";
  }

  async function reactio(op, args = {}) {
    if (!window.ReactioAPI || typeof window.ReactioAPI.run !== "function") {
      throw new Error("结构编辑器尚未就绪，请稍后重试。");
    }
    return await Promise.resolve(window.ReactioAPI.run(op, args || {}));
  }

  async function readCanvasSmiles() {
    const structures = await reactio("list");
    if (!Array.isArray(structures) || structures.length === 0) return null;
    if (structures.length > 1) {
      throw new Error("画布中有多个结构。请只保留一个目标产物，或删除多余结构。");
    }
    const smiles = String(structures[0].smiles || "").trim();
    if (!smiles) {
      throw new Error("画布中的结构无法转换为 SMILES。");
    }
    return smiles;
  }

  async function loadSmilesToCanvas(smiles, { quiet = false } = {}) {
    try {
      await reactio("set", { text: smiles, format: "smiles" });
      await reactio("zoom", { fit: true }).catch(() => {});
    } catch (error) {
      throw new Error("SMILES 无法解析，或无法在画布中绘制该结构。");
    }
    state.smilesDirty = false;
    clearSmilesError();
    if (!quiet) showToast("已载入画布");
  }

  async function syncCanvasToInput({ quiet = false } = {}) {
    try {
      const smiles = await readCanvasSmiles();
      if (!smiles) {
        if (!quiet) {
          els.smiles.value = "";
          state.smilesDirty = false;
          showToast("画布为空");
        }
        return null;
      }
      els.smiles.value = smiles;
      state.smilesDirty = false;
      clearSmilesError();
      if (!quiet) showToast("已读取画布结构");
      return smiles;
    } catch (error) {
      if (!quiet) {
        showSmilesError(error.message);
        showToast(error.message, true);
      }
      return null;
    }
  }

  async function resolveTargetSmiles() {
    const smiles = await readCanvasSmiles();
    if (smiles) return smiles;
    throw new Error("画布为空。请先在画布中绘制目标产物，或在 SMILES 输入框中填写后点击“载入”。");
  }

  function appendSvg(container, svgText) {
    if (!svgText) return false;
    try {
      const documentSvg = new DOMParser().parseFromString(svgText, "image/svg+xml");
      const root = documentSvg.documentElement;
      if (!root || root.nodeName.toLowerCase() !== "svg" || documentSvg.querySelector("parsererror")) {
        return false;
      }
      const imported = document.importNode(root, true);
      imported.setAttribute("role", "img");
      imported.setAttribute("aria-label", "化学结构式");
      container.replaceChildren(imported);
      return true;
    } catch (error) {
      return false;
    }
  }

  function describeRefusal(data) {
    const reasons = Array.isArray(data.refusal_reasons) ? data.refusal_reasons : [];
    const lines = [];
    for (const reason of reasons) {
      if (reason === "invalid_structure") {
        lines.push("模型未能生成可解析的化学结构，请查看原始输出或调整候选数后重试。");
      } else if (reason === "ood_input") {
        lines.push(
          `目标产物超出训练数据分布：与训练集最相似产物的 Tanimoto 相似度为 ${formatNumber(
            data.input_max_train_similarity,
          )}，低于阈值 ${formatNumber(data.ood_threshold)}。结果仅供参考。`,
        );
      } else if (reason === "low_sequence_confidence") {
        lines.push(
          `候选的序列置信度低于校准阈值：平均 token 对数概率为 ${formatNumber(
            data.mean_token_logprob,
          )}（阈值 ${formatNumber(data.min_token_logprob)}）。`,
        );
      } else if (reason === "input_product_in_reactants") {
        lines.push("排名第一的预测前体中包含目标产物本身，作为逆合成原料并不合理，已标记为拒答。");
      } else {
        lines.push(reason);
      }
    }
    if (!lines.length) lines.push(REASON_DEFAULTS);
    return lines;
  }

  function makeBadge(text, kind) {
    return el("span", `retro-badge ${kind}`, text);
  }

  function makePill(text, kind = "") {
    return el("span", `retro-pill ${kind}`.trim(), text);
  }

  async function copyText(text, button) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const helper = document.createElement("textarea");
        helper.value = text;
        helper.style.position = "fixed";
        helper.style.opacity = "0";
        document.body.appendChild(helper);
        helper.select();
        const ok = document.execCommand("copy");
        helper.remove();
        if (!ok) throw new Error("copy failed");
      }
      const previous = button.textContent;
      button.textContent = "已复制";
      setTimeout(() => {
        button.textContent = previous;
      }, 1100);
      showToast("已复制 SMILES");
    } catch (error) {
      showToast("复制失败，请手动选择 SMILES", true);
    }
  }

  function renderCandidate(candidate, result, index) {
    const card = el("article", `retro-candidate${candidate.rank === 1 ? " rank-1" : ""}`);
    card.style.animationDelay = `${Math.min(index, 8) * 30}ms`;

    const head = el("div", "retro-candidate-head");
    const title = el("div", "retro-candidate-title");
    const rank = el("span", `retro-rank${candidate.rank === 1 ? " rank-1" : ""}`, String(candidate.rank));
    title.appendChild(rank);
    title.appendChild(el("strong", "", candidate.rank === 1 ? "首选候选" : `候选 ${candidate.rank}`));
    title.appendChild(makeBadge(candidate.valid ? "有效结构" : "无效结构", candidate.valid ? "ok" : "danger"));
    if (candidate.source === "template") {
      title.appendChild(makeBadge("规则模板", "ok"));
    }
    if (candidate.self_included) title.appendChild(makeBadge("含目标产物", "warn"));
    if (candidate.refusal_reasons?.includes("low_sequence_confidence")) {
      title.appendChild(makeBadge("低置信度", "warn"));
    }
    if (candidate.refusal_reasons?.includes("ood_input")) {
      title.appendChild(makeBadge("分布外", "warn"));
    }
    const score = el(
      "span",
      "retro-score",
      candidate.source === "template"
        ? candidate.rule_label || "规则模板"
        : `log p ${formatNumber(candidate.mean_token_logprob)}`,
    );
    score.title =
      candidate.source === "template"
        ? "由常见反应断键规则生成（酯/酰胺水解逆推）"
        : "平均单 token 对数概率，越接近 0 表示模型对该候选越自信";
    head.appendChild(title);
    head.appendChild(score);
    card.appendChild(head);

    if (candidate.valid && candidate.svg) {
      const svgBox = el("div", "retro-svg");
      if (!appendSvg(svgBox, candidate.svg)) {
        svgBox.textContent = candidate.smiles;
      }
      card.appendChild(svgBox);
    } else {
      const invalid = el(
        "div",
        "retro-invalid",
        candidate.raw ? `模型原始输出（无法解析）：${candidate.raw}` : "模型未生成完整结构。",
      );
      card.appendChild(invalid);
    }

    const details = el("div", "retro-details");

    const smilesLine = el("div", "retro-smiles-line");
    smilesLine.appendChild(el("code", "", candidate.smiles || candidate.raw || "—"));
    if (candidate.smiles) {
      const copyButton = el("button", "retro-copy", "复制");
      copyButton.type = "button";
      copyButton.addEventListener("click", () => copyText(candidate.smiles, copyButton));
      smilesLine.appendChild(copyButton);
    }
    details.appendChild(smilesLine);

    if (candidate.valid && Array.isArray(candidate.fragments) && candidate.fragments.length) {
      const fragmentRow = el("div", "retro-fragments");
      const many = candidate.fragments.length > 1;
      fragmentRow.appendChild(
        el("span", "retro-fragments-label", many ? "片段（点击继续）：" : "继续分析此片段："),
      );
      for (const fragment of candidate.fragments) {
        const isCurrentTarget = fragment === result.input_product;
        const chip = el(
          "button",
          `retro-fragment${isCurrentTarget ? " self" : ""}`,
          fragment,
        );
        chip.type = "button";
        chip.title = isCurrentTarget
          ? "该片段就是当前目标产物"
          : "以此为新的目标产物，继续做一轮逆合成分析";
        chip.disabled = isCurrentTarget;
        chip.addEventListener("click", () => exploreFragment(fragment));
        fragmentRow.appendChild(chip);
      }
      details.appendChild(fragmentRow);
    }

    const warnings = [];
    if (candidate.self_included) {
      warnings.push("该候选把目标产物本身列为原料，逆合成意义存疑。");
    }
    if (candidate.refusal_reasons?.includes("low_sequence_confidence")) {
      warnings.push("序列置信度低于校准阈值。");
    }
    if (warnings.length) {
      details.appendChild(el("p", "retro-candidate-warning", warnings.join(" ")));
    }

    card.appendChild(details);
    return card;
  }

  function renderConditionRow(grid, label, items) {
    const row = el("div", "retro-condition-row");
    row.appendChild(el("span", "retro-condition-label", label));
    const values = el("div", "retro-condition-values");
    if (!items || !items.length) {
      values.appendChild(el("span", "retro-condition-empty", "暂无高置信度建议"));
    } else {
      for (const item of items) {
        const text =
          typeof item === "string"
            ? item
            : `${item.smiles}${typeof item.probability === "number" ? ` · ${Math.round(item.probability * 100)}%` : ""}`;
        const chip = el("span", "retro-condition-chip", text);
        if (item && typeof item.probability === "number") {
          chip.title = `预测概率 ${formatNumber(item.probability)}（基于 ORD 条件统计）`;
        }
        values.appendChild(chip);
      }
    }
    row.appendChild(values);
    grid.appendChild(row);
  }

  function renderConditions(data) {
    const conditions = data.conditions;
    if (!els.conditions) return;
    if (!conditions) {
      els.conditions.hidden = true;
      return;
    }
    els.conditions.hidden = false;
    els.conditionGrid.replaceChildren();
    renderConditionRow(els.conditionGrid, "溶剂", conditions.solvents || []);
    renderConditionRow(els.conditionGrid, "试剂/催化剂", conditions.reagents_catalysts || []);
    const temperature =
      typeof conditions.temperature_c === "number" ? `${formatNumber(conditions.temperature_c, 1)} °C` : null;
    const time =
      typeof conditions.time_hours === "number" ? `${formatNumber(conditions.time_hours, 1)} 小时` : null;
    const numericRow = el("div", "retro-condition-row");
    numericRow.appendChild(el("span", "retro-condition-label", "温度 / 时间"));
    const numericValues = el("div", "retro-condition-values");
    numericValues.appendChild(el("span", "retro-condition-chip", temperature || "温度暂无"));
    numericValues.appendChild(el("span", "retro-condition-chip", time || "时间暂无"));
    numericRow.appendChild(numericValues);
    els.conditionGrid.appendChild(numericRow);
    els.conditionNote.textContent =
      "以上条件由 ORD 历史数据统计预测，针对首选候选原料；实际反应条件需由化学人员结合文献与安全规范确认。";
  }

  function renderResult(data) {
    state.lastResult = data;
    const target = data.target || {};
    const properties = target.properties || {};
    const candidates = Array.isArray(data.candidates) ? data.candidates : [];

    els.candidatesMeta.textContent = `${candidates.length} 个候选 · ${Math.round(data.elapsed_ms || 0)} ms`;

    els.refusal.hidden = !data.refused;
    els.refusalReasons.replaceChildren();
    if (data.refused) {
      for (const line of describeRefusal(data)) {
        els.refusalReasons.appendChild(el("li", "", line));
      }
    }

    els.targetFormula.textContent = properties.formula
      ? `${properties.formula} · ${formatNumber(properties.molecular_weight, 2)} g/mol`
      : "目标产物";

    els.targetPills.replaceChildren();
    if (typeof data.input_max_train_similarity === "number") {
      els.targetPills.appendChild(
        makePill(
          `训练集相似度 ${formatNumber(data.input_max_train_similarity)}`,
          data.ood_input ? "warn" : "good",
        ),
      );
    }
    els.targetPills.appendChild(
      makePill(data.refused ? "可信度提示已触发" : "拒答检查通过", data.refused ? "warn" : "good"),
    );
    const epoch = data.model_epoch != null ? `第 ${data.model_epoch} 轮` : "未知轮次";
    els.targetPills.appendChild(makePill(`模型 ${epoch}`));

    const inputSmiles = data.input_product || target.smiles || "";
    els.targetSmiles.textContent = inputSmiles || "—";
    els.targetCopy.onclick = () => {
      if (inputSmiles) copyText(inputSmiles, els.targetCopy);
    };

    const similarityText =
      typeof data.input_max_train_similarity === "number"
        ? `与训练集最相似产物的 Tanimoto 相似度为 ${formatNumber(data.input_max_train_similarity)}。`
        : "未加载 OOD 检测器。";
    els.targetNote.textContent = `${similarityText} 前体组合按 beam 搜索得分排序。`;

    renderConditions(data);

    els.candidates.replaceChildren();
    if (!candidates.length) {
      els.candidates.appendChild(el("p", "retro-tip", "模型没有返回候选结构。"));
    } else {
      candidates.forEach((candidate, index) => {
        els.candidates.appendChild(renderCandidate(candidate, data, index));
      });
    }

    setView("content");
    if (data.refused) showToast("模型给出可信度提示，请查看结果说明", true);

    try {
      const aside = document.querySelector("aside.info");
      if (aside) {
        const asideTop = aside.getBoundingClientRect().top;
        const contentTop = els.content.getBoundingClientRect().top - asideTop + aside.scrollTop;
        if (aside.scrollTop > contentTop - 36) aside.scrollTop = Math.max(0, contentTop - 36);
      }
    } catch (error) {
      // Scrolling is a convenience; result rendering already succeeded.
    }
  }

  function showLoading(smiles) {
    els.loadingText.textContent = `目标产物：${smiles}`;
    setView("loading");
  }

  function showError(message) {
    els.errorText.textContent = message;
    setView("error");
  }

  async function analyzeCurrent() {
    if (state.busy) return;
    clearSmilesError();
    setBusy(true);
    try {
      let targetSmiles = "";
      const typed = els.smiles.value.trim();
      if (state.smilesDirty && typed) {
        await loadSmilesToCanvas(typed, { quiet: true });
        targetSmiles = (await readCanvasSmiles()) || typed;
      } else {
        targetSmiles = await resolveTargetSmiles();
      }
      els.smiles.value = targetSmiles;
      state.smilesDirty = false;
      clearSmilesError();

      const beam = parseInt(els.beam.value, 10) || 5;
      showLoading(targetSmiles);
      const response = await fetch("/api/retrosynthesis", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ smiles: targetSmiles, beam_size: beam }),
      });
      let payload = null;
      try {
        payload = await response.json();
      } catch (error) {
        payload = null;
      }
      if (!response.ok) {
        throw new Error((payload && payload.error) || `推理服务返回错误（HTTP ${response.status}）。`);
      }
      if (!payload || !Array.isArray(payload.candidates)) {
        throw new Error("推理服务返回了无法识别的结果。");
      }
      renderResult(payload);
    } catch (error) {
      const message = translateError(error && error.message ? error.message : String(error));
      showError(message);
      if (/SMILES|画布|编辑器/.test(message)) showSmilesError(message);
    } finally {
      setBusy(false);
    }
  }

  async function exploreFragment(fragment) {
    if (state.busy) return;
    els.smiles.value = fragment;
    state.smilesDirty = false;
    clearSmilesError();
    setBusy(true);
    try {
      await loadSmilesToCanvas(fragment, { quiet: true });
    } catch (error) {
      setBusy(false);
      showSmilesError(error.message);
      showToast(error.message, true);
      return;
    }
    setBusy(false);
    await analyzeCurrent();
  }

  async function loadTypedSmiles() {
    if (state.busy) return;
    const typed = els.smiles.value.trim();
    if (!typed) {
      showSmilesError("请输入 SMILES。");
      els.smiles.focus();
      return;
    }
    clearSmilesError();
    setBusy(true);
    try {
      await loadSmilesToCanvas(typed);
      const canonical = await readCanvasSmiles();
      if (canonical) {
        els.smiles.value = canonical;
        state.smilesDirty = false;
      }
    } catch (error) {
      showSmilesError(error.message);
    } finally {
      setBusy(false);
    }
  }

  async function clearCanvas() {
    if (state.busy) return;
    setBusy(true);
    try {
      await reactio("clear");
    } catch (error) {
      showToast("画布清空失败，请重试", true);
    } finally {
      setBusy(false);
    }
    els.smiles.value = "";
    state.smilesDirty = false;
    state.lastResult = null;
    clearSmilesError();
    setView("empty");
  }

  async function runExample(smiles) {
    if (state.busy) return;
    els.smiles.value = smiles;
    state.smilesDirty = false;
    clearSmilesError();
    setBusy(true);
    try {
      await loadSmilesToCanvas(smiles, { quiet: true });
    } catch (error) {
      setBusy(false);
      showSmilesError(error.message);
      showToast(error.message, true);
      return;
    }
    setBusy(false);
    await analyzeCurrent();
  }

  async function loadStatus() {
    try {
      const response = await fetch("/api/status");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      els.dot.classList.remove("ready", "error");
      if (!data.ready) {
        els.statusText.textContent = "模型待加载";
        els.status.title = "服务已启动，首次分析时会加载检查点。";
        return;
      }
      const device = data.device && data.device.startsWith("cuda") ? "CUDA" : "CPU";
      const epoch = data.model_epoch != null ? ` · e${data.model_epoch}` : "";
      els.dot.classList.add("ready");
      els.statusText.textContent = `${device} · 已就绪${epoch}`;
      els.status.title = `检查点：${data.checkpoint}\n运行 ID：${data.run_id || "—"}\n参数量：${data.parameters ?? "—"}`;
    } catch (error) {
      els.dot.classList.remove("ready");
      els.dot.classList.add("error");
      els.statusText.textContent = "本地推理服务未连接";
      els.status.title = "请确认 WebUI 服务正在运行。";
    }
  }

  function bindEvents() {
    els.smiles.addEventListener("input", () => {
      state.smilesDirty = true;
      clearSmilesError();
    });
    els.smiles.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        event.stopPropagation();
        loadTypedSmiles();
      } else if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        event.stopPropagation();
        analyzeCurrent();
      }
    });
    els.loadBtn.addEventListener("click", loadTypedSmiles);
    els.analyze.addEventListener("click", analyzeCurrent);
    els.clearBtn.addEventListener("click", clearCanvas);
    els.syncBtn.addEventListener("click", () => syncCanvasToInput({ quiet: false }));
    document.querySelectorAll("#retro-pane .retro-chip").forEach((chip) => {
      chip.addEventListener("click", () => runExample(chip.dataset.smiles));
    });
  }

  function activateRetroTab(tab, aside) {
    const was = aside.querySelector('.tab[aria-selected="true"]');
    if (!was || was !== tab) aside.scrollTop = 0;
    aside.querySelectorAll(".tab").forEach((node) => {
      node.setAttribute("aria-selected", String(node === tab));
    });
    aside.querySelectorAll(".pane").forEach((pane) => {
      pane.hidden = pane.dataset.pane !== "retro";
    });
    if (document.documentElement.classList.contains("side-folded")) {
      aside.querySelector("[data-act='sideFold']")?.click();
    }
  }

  function init() {
    if (document.getElementById("retro-pane")) return;
    const aside = document.querySelector("aside.info");
    const tabs = aside?.querySelector(".tabs");
    if (!aside || !tabs) {
      setTimeout(init, 100);
      return;
    }
    if (!window.ReactioAPI || typeof window.ReactioAPI.run !== "function") {
      setTimeout(init, 100);
      return;
    }

    document.title = "逆合成工作台 · Reactio Draw";

    const tab = el("button", "tab", "逆合成");
    tab.type = "button";
    tab.setAttribute("role", "tab");
    tab.dataset.tab = "retro";
    tab.setAttribute("aria-selected", "false");
    tab.title = "Chem AI 逆合成分析（在画布绘制目标产物后运行）";
    tabs.insertBefore(tab, tabs.firstElementChild);

    const pane = el("div", "pane retro-pane");
    pane.id = "retro-pane";
    pane.dataset.pane = "retro";
    pane.hidden = true;
    pane.innerHTML = PANEL_HTML;
    aside.appendChild(pane);

    els.pane = pane;
    els.status = $("retro-status");
    els.statusText = $("retro-status-text");
    els.dot = $("retro-dot");
    els.smiles = $("retro-smiles");
    els.smilesError = $("retro-smiles-error");
    els.loadBtn = $("retro-load-btn");
    els.analyze = $("retro-analyze-btn");
    els.analyzeLabel = $("retro-analyze-label");
    els.beam = $("retro-beam-size");
    els.clearBtn = $("retro-clear-btn");
    els.syncBtn = $("retro-sync-btn");
    els.empty = $("retro-empty");
    els.errorBox = $("retro-error-box");
    els.errorText = $("retro-error-text");
    els.loading = $("retro-loading");
    els.loadingText = $("retro-loading-text");
    els.content = $("retro-content");
    els.refusal = $("retro-refusal");
    els.refusalReasons = $("retro-refusal-reasons");
    els.targetFormula = $("retro-target-formula");
    els.targetSmiles = $("retro-target-smiles");
    els.targetCopy = $("retro-target-copy");
    els.targetPills = $("retro-target-pills");
    els.targetNote = $("retro-target-note");
    els.candidatesMeta = $("retro-candidates-meta");
    els.candidates = $("retro-candidates");
    els.conditions = $("retro-conditions");
    els.conditionGrid = $("retro-condition-grid");
    els.conditionNote = $("retro-condition-note");
    els.toast = $("retro-toast");

    bindEvents();
    tab.addEventListener("click", () => activateRetroTab(tab, aside));
    activateRetroTab(tab, aside);
    // Reactio Draw may apply its narrow-window fold preference just after load.
    for (const delay of [120, 400, 800]) {
      setTimeout(() => {
        if (document.documentElement.classList.contains("side-folded")) {
          aside.querySelector("[data-act='sideFold']")?.click();
        }
      }, delay);
    }
    loadStatus();
    syncCanvasToInput({ quiet: true });
  }

  if (document.readyState === "complete") {
    init();
  } else {
    window.addEventListener("load", init, { once: true });
  }
})();
