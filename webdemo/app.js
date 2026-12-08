/* Unlimited-SVG Stroke-by-Stroke Compression Comparison Studio */
(() => {
  const PAINT_TAGS = new Set(["path", "rect", "circle", "ellipse", "line", "polygon", "polyline", "use"]);
  const SKIP_SUBTREES = new Set(["defs", "clipPath", "mask", "filter", "title", "desc", "metadata"]);
  const HERO_LABELS = {
    all: "全部",
    classic: "银发少年",
    yao: "曜",
    mengya: "蒙犽",
    allain: "亚连",
    cang: "苍",
    aoyin: "敖隐",
    yuanliu: "元流之子",
    xuance: "百里玄策",
  };

  const $ = (id) => document.getElementById(id);

  const state = {
    data: null,
    filtered: [],
    heroFilter: "all",
    search: "",
    sort: "default",
    current: null,
    mode: "side", // side | wipe | diff
    showRef: false,
    zoom: 1,
    panX: 0,
    panY: 0,
    wipePct: 50,
    highlight: false,

    // Active loaded SVGs (reused across Side & Wipe hosts)
    rawSvg: null,
    canonSvg: null,
    rawStrokes: [],
    canonStrokes: [],
    rawDefsById: new Map(),
    canonDefsById: new Map(),
    stages: [], // [{id, label, endIdx, startIdx}]
    shownCount: 0,
    totalStrokes: 0,
    highlightedPair: [null, null],

    // Playback
    playing: false,
    speed: 25,
    rafId: null,
    lastFrameTs: 0,
    accum: 0,
    svgTextCache: new Map(),
    loadToken: 0,
  };

  const fmtNum = (n) => Number(n).toLocaleString("en-US");
  const fmtK = (n) => (n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : n >= 1e4 ? (n / 1e3).toFixed(1) + "K" : fmtNum(n));

  function namespaceSvgText(svgText, prefix) {
    // Prefix every id="..." and every url(#...) / href="#..." so two inline SVGs never collide in the DOM.
    const ids = new Set();
    svgText.replace(/\bid="([^"]+)"/g, (_, id) => {
      ids.add(id);
      return _;
    });
    if (!ids.size) return svgText;
    let out = svgText.replace(/\bid="([^"]+)"/g, (_, id) => `id="${prefix}${id}"`);
    out = out.replace(/url\(#([^)]+)\)/g, (m, id) => (ids.has(id) ? `url(#${prefix}${id})` : m));
    out = out.replace(/(xlink:)?href="#([^"]+)"/g, (m, xl, id) =>
      ids.has(id) ? `${xl || ""}href="#${prefix}${id}"` : m
    );
    return out;
  }

  function extractStrokesAndDefs(svgEl, prefix) {
    const strokes = [];
    const defsMap = new Map();
    const stages = [];

    for (const defEl of svgEl.querySelectorAll("defs > *")) {
      const id = defEl.getAttribute("id");
      if (id) defsMap.set(id, defEl);
    }

    function walk(node, stageRef) {
      for (const ch of node.children) {
        const tag = ch.localName || ch.tagName.toLowerCase();
        if (SKIP_SUBTREES.has(tag)) continue;
        if (PAINT_TAGS.has(tag)) {
          strokes.push(ch);
          if (stageRef) stageRef.endIdx = strokes.length;
        } else {
          walk(ch, stageRef);
        }
      }
    }

    // Top-level groups correspond to drawing stages
    for (const ch of svgEl.children) {
      const tag = ch.localName || ch.tagName.toLowerCase();
      if (SKIP_SUBTREES.has(tag)) continue;
      if (tag === "g") {
        const rawId = (ch.getAttribute("id") || `stage-${stages.length + 1}`).replace(prefix, "");
        const titleEl = ch.querySelector(":scope > title");
        const label = titleEl && titleEl.textContent.trim() ? titleEl.textContent.trim() : rawId;
        const st = { id: rawId, label, startIdx: strokes.length, endIdx: strokes.length };
        walk(ch, st);
        if (st.endIdx > st.startIdx) stages.push(st);
      } else if (PAINT_TAGS.has(tag)) {
        strokes.push(ch);
      } else {
        walk(ch, null);
      }
    }
    return { strokes, defsMap, stages };
  }

  function setActiveHighlight(idx1Based) {
    for (const prev of state.highlightedPair) {
      if (prev) prev.classList.remove("stroke-pulse");
    }
    state.highlightedPair = [null, null];
    if (!state.highlight || idx1Based <= 0) return;
    const i = idx1Based - 1;
    const r = state.rawStrokes[i];
    const c = state.canonStrokes[i];
    if (r) {
      r.classList.add("stroke-pulse");
      state.highlightedPair[0] = r;
    }
    if (c) {
      c.classList.add("stroke-pulse");
      state.highlightedPair[1] = c;
    }
  }

  function applyStrokeCount(target) {
    const N = state.totalStrokes;
    const next = Math.max(0, Math.min(N, Math.round(target)));
    const prev = state.shownCount;

    if (next > prev) {
      for (let i = prev; i < next; i++) {
        if (state.rawStrokes[i]) state.rawStrokes[i].style.display = "";
        if (state.canonStrokes[i]) state.canonStrokes[i].style.display = "";
      }
    } else if (next < prev) {
      for (let i = next; i < prev; i++) {
        if (state.rawStrokes[i]) state.rawStrokes[i].style.display = "none";
        if (state.canonStrokes[i]) state.canonStrokes[i].style.display = "none";
      }
    }
    state.shownCount = next;
    setActiveHighlight(next);

    $("stroke-cur").textContent = fmtNum(next);
    $("stroke-slider").value = String(next);
    $("diff-stroke-idx").textContent = fmtNum(next);

    // Update current stage label & active chip
    let activeStageIdx = -1;
    if (next > 0) {
      for (let s = 0; s < state.stages.length; s++) {
        if (next > state.stages[s].startIdx && next <= state.stages[s].endIdx) {
          activeStageIdx = s;
          break;
        }
      }
    }
    const stageName =
      next === 0
        ? "空白画布"
        : next === N
        ? `成品（共 ${state.stages.length} 阶段）`
        : activeStageIdx >= 0
        ? state.stages[activeStageIdx].label
        : "绘制中";
    $("cur-stage-name").textContent = stageName;

    const chips = $("stage-chips").children;
    for (let s = 0; s < chips.length; s++) {
      chips[s].classList.toggle("active", s === activeStageIdx);
    }

    updateStrokeCodeInspector(next);
  }

  function cleanElementXml(el, prefix) {
    if (!el) return "";
    const clone = el.cloneNode(true);
    clone.removeAttribute("style");
    clone.classList.remove("stroke-pulse");
    if (!clone.getAttribute("class")) clone.removeAttribute("class");
    let xml = new XMLSerializer().serializeToString(clone);
    xml = xml.replace(/\s+xmlns="http:\/\/www\.w3\.org\/2000\/svg"/g, "");
    if (prefix) {
      const re = new RegExp(prefix, "g");
      xml = xml.replace(re, "");
    }
    return xml;
  }

  function collectReferencedDefsXml(el, defsMap, prefix) {
    if (!el) return "";
    const rawXml = new XMLSerializer().serializeToString(el);
    const seen = new Set();
    const snippets = [];
    for (const m of rawXml.matchAll(/url\(#([^)]+)\)/g)) {
      const id = m[1];
      if (!seen.has(id) && defsMap.has(id)) {
        seen.add(id);
        snippets.push(cleanElementXml(defsMap.get(id), prefix));
      }
    }
    return snippets.join("\n");
  }

  function countPathCommands(el) {
    if (!el || (el.localName || el.tagName).toLowerCase() !== "path") return null;
    const d = el.getAttribute("d") || "";
    const cmds = d.match(/[A-Za-z]/g);
    return cmds ? cmds.length : 0;
  }

  function updateStrokeCodeInspector(idx1Based) {
    if (idx1Based <= 0) {
      $("code-stroke-num").textContent = "0";
      $("code-diff-summary").textContent = "空白画布（点击「▶ 播放」或按 → 键查看第 1 笔）";
      $("code-raw-meta").textContent = "—";
      $("code-canon-meta").textContent = "—";
      $("code-raw").textContent = "（第 0 笔：画布为空）";
      $("code-canon").textContent = "（第 0 笔：画布为空）";
      return;
    }
    const i = idx1Based - 1;
    const rEl = state.rawStrokes[i];
    const cEl = state.canonStrokes[i];
    const rMain = cleanElementXml(rEl, "raw_");
    const cMain = cleanElementXml(cEl, "can_");
    const rDefs = collectReferencedDefsXml(rEl, state.rawDefsById, "raw_");
    const cDefs = collectReferencedDefsXml(cEl, state.canonDefsById, "can_");

    const rFull = rDefs ? `${rMain}\n\n<!-- 本笔引用定义 -->\n${rDefs}` : rMain;
    const cFull = cDefs ? `${cMain}\n\n<!-- 本笔引用定义 -->\n${cDefs}` : cMain;

    const rCmds = countPathCommands(rEl);
    const cCmds = countPathCommands(cEl);
    const rChars = rMain.length + rDefs.length;
    const cChars = cMain.length + cDefs.length;
    const diffPct = rChars > 0 ? Math.round((1 - cChars / rChars) * 100) : 0;

    $("code-stroke-num").textContent = fmtNum(idx1Based);
    const cmdInfo = rCmds !== null && cCmds !== null ? `曲线指令 ${rCmds} → ${cCmds} 段 · ` : "";
    $("code-diff-summary").textContent = `${cmdInfo}本笔含引用定义 ${fmtNum(rChars)} → ${fmtNum(cChars)} 字符 (${diffPct >= 0 ? "-" + diffPct : "+" + Math.abs(diffPct)}%)`;
    $("code-raw-meta").textContent = `${fmtNum(rChars)} 字符${rCmds !== null ? ` · ${rCmds} 段` : ""}`;
    $("code-canon-meta").textContent = `${fmtNum(cChars)} 字符${cCmds !== null ? ` · ${cCmds} 段` : ""}`;
    $("code-raw").textContent = rFull;
    $("code-canon").textContent = cFull;
  }

  function applyTransformAll() {
    const tf = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    for (const el of document.querySelectorAll(".pan-inner")) {
      el.style.transform = tf;
    }
    for (const btn of document.querySelectorAll(".zoom-btn[data-zoom]")) {
      btn.classList.toggle("active", Number(btn.dataset.zoom) === state.zoom);
    }
  }

  function mountSvgsForMode() {
    if (!state.rawSvg || !state.canonSvg) return;
    if (state.mode === "wipe") {
      $("wipe-host-raw").replaceChildren(state.rawSvg);
      $("wipe-host-canon").replaceChildren(state.canonSvg);
    } else {
      $("svg-host-raw").replaceChildren(state.rawSvg);
      $("svg-host-canon").replaceChildren(state.canonSvg);
    }
    applyTransformAll();
  }

  function setMode(mode) {
    state.mode = mode;
    for (const btn of document.querySelectorAll(".seg[data-mode]")) {
      const on = btn.dataset.mode === mode;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", String(on));
    }
    $("mode-side").hidden = mode !== "side";
    $("mode-wipe").hidden = mode !== "wipe";
    $("mode-diff").hidden = mode !== "diff";
    $("pan-tip").hidden = mode === "diff";
    mountSvgsForMode();
    if (mode === "diff") {
      computeLiveDiffHeatmap();
    }
  }

  function rasterizeSvgToCanvas(svgEl, canvas) {
    return new Promise((resolve, reject) => {
      const clone = svgEl.cloneNode(true);
      clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
      clone.setAttribute("width", "512");
      clone.setAttribute("height", "512");
      // Temporarily strip highlight pulse so diff measures pure artwork
      for (const h of clone.querySelectorAll(".stroke-pulse")) h.classList.remove("stroke-pulse");
      const xml = new XMLSerializer().serializeToString(clone);
      const blob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        URL.revokeObjectURL(url);
        resolve(ctx.getImageData(0, 0, canvas.width, canvas.height));
      };
      img.onerror = (err) => {
        URL.revokeObjectURL(url);
        reject(err);
      };
      img.src = url;
    });
  }

  function heatColor(v) {
    // Inferno-inspired perceptual colormap for amplified pixel diff [0..255]
    const t = Math.min(1, Math.max(0, v / 255));
    const r = Math.round(Math.min(255, t < 0.4 ? t * 420 : 168 + (t - 0.4) * 145));
    const g = Math.round(Math.min(255, t < 0.35 ? t * 40 : t < 0.75 ? 14 + (t - 0.35) * 440 : 190 + (t - 0.75) * 260));
    const b = Math.round(Math.min(255, t < 0.25 ? t * 380 : t < 0.65 ? 95 - (t - 0.25) * 190 : 19 + (t - 0.65) * 580));
    return [r, g, b];
  }

  async function computeLiveDiffHeatmap() {
    if (!state.rawSvg || !state.canonSvg) return;
    $("diff-live-stats").textContent = "正在渲染并计算逐像素差异…";
    try {
      const cRaw = $("diff-canvas-raw");
      const cCan = $("diff-canvas-canon");
      const cMap = $("diff-canvas-map");
      const [imgA, imgB] = await Promise.all([
        rasterizeSvgToCanvas(state.rawSvg, cRaw),
        rasterizeSvgToCanvas(state.canonSvg, cCan),
      ]);
      const dA = imgA.data;
      const dB = imgB.data;
      const ctxM = cMap.getContext("2d");
      const out = ctxM.createImageData(cMap.width, cMap.height);
      const dM = out.data;

      let sumAbs = 0;
      let sumSq = 0;
      let maxDiff = 0;
      const nPix = cMap.width * cMap.height;
      for (let i = 0; i < dA.length; i += 4) {
        const dr = Math.abs(dA[i] - dB[i]);
        const dg = Math.abs(dA[i + 1] - dB[i + 1]);
        const db = Math.abs(dA[i + 2] - dB[i + 2]);
        sumAbs += dr + dg + db;
        sumSq += dr * dr + dg * dg + db * db;
        const m = Math.max(dr, dg, db);
        if (m > maxDiff) maxDiff = m;
        const [hr, hg, hb] = heatColor(m * 10);
        dM[i] = hr;
        dM[i + 1] = hg;
        dM[i + 2] = hb;
        dM[i + 3] = 255;
      }
      ctxM.putImageData(out, 0, 0);
      const mae = sumAbs / (nPix * 3);
      const mse = sumSq / (nPix * 3);
      const psnr = mse > 1e-6 ? 10 * Math.log10((255 * 255) / mse) : 99.9;
      $("diff-live-stats").textContent = `当前帧 RGB MAE = ${mae.toFixed(2)} / 255 · PSNR = ${psnr.toFixed(1)} dB · 最大单通道差 = ${maxDiff}`;
    } catch (e) {
      $("diff-live-stats").textContent = "渲染对比失败：" + String(e);
    }
  }

  function renderWaterfall(container, raw, s1, s2, s3) {
    const pct = (v) => Math.max(2, (v / raw) * 100).toFixed(1) + "%";
    const rows = [
      { name: "原始 SVG", val: raw, cls: "wf-raw", delta: "基准 100%" },
      { name: "Step 1 · 滤镜去重 + 1024 整型坐标", val: s1, cls: "wf-s1", delta: `-${fmtNum(raw - s1)} (${((1 - s1 / raw) * 100).toFixed(1)}%)` },
      { name: "Step 2 · 过度细分曲线保角合并", val: s2, cls: "wf-s2", delta: `-${fmtNum(s1 - s2)}` },
      { name: "Step 3 · 渐变止点精简 + 局部 defs（成品）", val: s3, cls: "wf-s3", delta: `累计 -${((1 - s3 / raw) * 100).toFixed(1)}%` },
    ];
    container.innerHTML = rows
      .map(
        (r) => `
        <div class="wf-row">
          <div class="wf-label">
            <span>${r.name}</span>
            <span class="mono"><strong>${fmtNum(r.val)}</strong> <span class="muted">(${r.delta})</span></span>
          </div>
          <div class="wf-track"><div class="wf-fill ${r.cls}" style="width:${pct(r.val)}"></div></div>
        </div>`
      )
      .join("");
  }

  async function fetchSvgCached(url) {
    if (state.svgTextCache.has(url)) return state.svgTextCache.get(url);
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
    const txt = await resp.text();
    state.svgTextCache.set(url, txt);
    return txt;
  }

  function stopPlayback() {
    state.playing = false;
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    const btn = $("btn-play");
    btn.classList.remove("playing");
    btn.textContent = state.shownCount >= state.totalStrokes ? "▶ 从头逐笔播放" : "▶ 继续逐笔播放";
  }

  function startPlayback() {
    if (!state.totalStrokes) return;
    if (state.shownCount >= state.totalStrokes) {
      applyStrokeCount(0);
    }
    state.playing = true;
    state.lastFrameTs = performance.now();
    state.accum = 0;
    const btn = $("btn-play");
    btn.classList.add("playing");
    btn.textContent = "⏸ 暂停播放";

    const tick = (now) => {
      if (!state.playing) return;
      const dt = Math.min(0.1, (now - state.lastFrameTs) / 1000);
      state.lastFrameTs = now;
      state.accum += dt * state.speed;
      const step = Math.floor(state.accum);
      if (step >= 1) {
        state.accum -= step;
        const next = Math.min(state.totalStrokes, state.shownCount + step);
        applyStrokeCount(next);
        if (next >= state.totalStrokes) {
          stopPlayback();
          if (state.mode === "diff") computeLiveDiffHeatmap();
          return;
        }
      }
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  }

  async function selectPortrait(item) {
    stopPlayback();
    state.current = item;
    const myToken = ++state.loadToken;

    // Highlight active sidebar item
    for (const el of $("portrait-list").children) {
      el.classList.toggle("active", el.dataset.key === item.key);
    }

    // Update header & metrics immediately
    $("cur-title").textContent = item.title;
    $("cur-desc").textContent = item.description || "";
    const splitEl = $("cur-split");
    splitEl.textContent = item.split === "val" ? "VAL 验证集" : "TRAIN 训练集";
    splitEl.className = `split-pill ${item.split}`;

    const fitEl = $("cur-fit");
    if (item.fits_32k_full) {
      fitEl.textContent = "32K 整图直出 + 全过程";
      fitEl.className = "fit-pill";
    } else if (item.fits_64k_full) {
      fitEl.textContent = "32K 分段续画 / 64K 整图";
      fitEl.className = "fit-pill chunk";
    } else {
      fitEl.textContent = `32K 渐进 + ${item.sft_samples.track3_continuation} 段滚动续画`;
      fitEl.className = "fit-pill chunk";
    }

    $("ref-img").src = item.ref_img_url;
    $("meta-raw").textContent = `${fmtNum(item.tokens.raw)} tok · ${item.stats_raw.filters} 滤镜 · ${item.stats_raw.grads} 渐变`;
    $("meta-canon").textContent = `${fmtNum(item.tokens.final)} tok (-${item.tokens.saved_pct}%) · MAE ${item.mae}`;

    $("cur-saved-badge").textContent = `-${item.tokens.saved_pct}% (${fmtNum(item.tokens.raw)} → ${fmtNum(item.tokens.final)})`;
    renderWaterfall(
      $("cur-waterfall"),
      item.tokens.raw,
      item.tokens.after_xml_filter_int1024,
      item.tokens.after_curve_fit,
      item.tokens.final
    );

    $("cur-stat-matrix").innerHTML = `
      <div class="stat-box"><span>笔画保留（1 对 1 同步）</span><strong>${fmtNum(item.stats_raw.strokes)} / ${fmtNum(item.stats_final.strokes)} 笔 (100%)</strong></div>
      <div class="stat-box"><span>512×512 渲染色差 MAE</span><strong>${item.mae} / 255（PSNR ~${item.psnr} dB）</strong></div>
      <div class="stat-box"><span>高斯模糊滤镜合并</span><strong>${fmtNum(item.stats_raw.filters)} → ${fmtNum(item.stats_final.filters)} 个</strong></div>
      <div class="stat-box"><span>渐变 & 止点精简</span><strong>${fmtNum(item.stats_raw.grads)}→${fmtNum(item.stats_final.grads)} / ${fmtNum(item.stats_raw.stops)}→${fmtNum(item.stats_final.stops)}</strong></div>
      <div class="stat-box"><span>文件体积压缩</span><strong>${(item.raw_bytes / 1024).toFixed(1)} KB → ${(item.canon_bytes / 1024).toFixed(1)} KB</strong></div>
      <div class="stat-box"><span>生成 SFT 样本数</span><strong>直出 ${item.sft_samples.track1_32k} · 渐进 ${item.sft_samples.track2_progressive} · 续画 ${item.sft_samples.track3_continuation}</strong></div>
    `;

    $("loading-raw").hidden = false;
    $("loading-canon").hidden = false;

    try {
      const [rawText, canonText] = await Promise.all([
        fetchSvgCached(item.raw_svg_url),
        fetchSvgCached(item.canon_svg_url),
      ]);
      if (myToken !== state.loadToken) return;

      const parser = new DOMParser();
      const rawDoc = parser.parseFromString(namespaceSvgText(rawText, "raw_"), "image/svg+xml");
      const canonDoc = parser.parseFromString(namespaceSvgText(canonText, "can_"), "image/svg+xml");
      const rawSvg = rawDoc.documentElement;
      const canonSvg = canonDoc.documentElement;
      rawSvg.setAttribute("width", "100%");
      rawSvg.setAttribute("height", "100%");
      canonSvg.setAttribute("width", "100%");
      canonSvg.setAttribute("height", "100%");

      const rExt = extractStrokesAndDefs(rawSvg, "raw_");
      const cExt = extractStrokesAndDefs(canonSvg, "can_");

      state.rawSvg = rawSvg;
      state.canonSvg = canonSvg;
      state.rawStrokes = rExt.strokes;
      state.canonStrokes = cExt.strokes;
      state.rawDefsById = rExt.defsMap;
      state.canonDefsById = cExt.defsMap;
      state.stages = rExt.stages; // Raw stages keep original Chinese <title> descriptions!
      state.totalStrokes = Math.max(rExt.strokes.length, cExt.strokes.length);
      state.shownCount = state.totalStrokes;
      state.highlightedPair = [null, null];

      // Build stage jump chips
      $("stage-chips").innerHTML = state.stages
        .map(
          (st, idx) =>
            `<button type="button" class="stage-chip" data-stage-end="${st.endIdx}" title="跳到第 ${st.endIdx} 笔">${idx + 1}. ${st.label} (${st.endIdx})</button>`
        )
        .join("");

      $("stroke-max").textContent = fmtNum(state.totalStrokes);
      $("stroke-slider").max = String(state.totalStrokes);
      $("stroke-slider").value = String(state.totalStrokes);

      // Reset zoom/pan on new portrait
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;

      mountSvgsForMode();
      applyStrokeCount(state.totalStrokes);

      if (state.mode === "diff") {
        computeLiveDiffHeatmap();
      }
    } finally {
      if (myToken === state.loadToken) {
        $("loading-raw").hidden = true;
        $("loading-canon").hidden = true;
      }
    }
  }

  function renderPortraitList() {
    const q = state.search.trim().toLowerCase();
    let list = state.data.items.filter((it) => {
      if (state.heroFilter !== "all" && it.hero !== state.heroFilter) return false;
      if (q && !`${it.title} ${it.key} ${it.description}`.toLowerCase().includes(q)) return false;
      return true;
    });

    if (state.sort === "saved_desc") list = [...list].sort((a, b) => b.tokens.saved_pct - a.tokens.saved_pct);
    else if (state.sort === "mae_desc") list = [...list].sort((a, b) => b.mae - a.mae);
    else if (state.sort === "mae_asc") list = [...list].sort((a, b) => a.mae - b.mae);
    else if (state.sort === "strokes_desc") list = [...list].sort((a, b) => b.stats_raw.strokes - a.stats_raw.strokes);

    state.filtered = list;
    $("list-count").textContent = `${list.length} / ${state.data.count} 幅头像`;

    const container = $("portrait-list");
    container.innerHTML = list
      .map(
        (it) => `
      <button type="button" class="p-item ${state.current && state.current.key === it.key ? "active" : ""}" data-key="${it.key}" role="option">
        <img src="${it.ref_img_url}" alt="" loading="lazy" />
        <div>
          <div class="p-item-title">${it.title}</div>
          <div class="p-item-meta">
            <span>${fmtNum(it.stats_raw.strokes)}笔</span>
            <span class="pill-save">-${it.tokens.saved_pct}%</span>
            <span class="pill-mae">MAE ${it.mae}</span>
          </div>
        </div>
      </button>`
      )
      .join("");
  }

  function bindInteractions() {
    // Method explanation drawer
    $("toggle-method").addEventListener("click", () => {
      const drawer = $("method-drawer");
      const open = drawer.hidden;
      drawer.hidden = !open;
      $("toggle-method").setAttribute("aria-expanded", String(open));
    });

    // Sidebar filtering & selection
    $("search-input").addEventListener("input", (e) => {
      state.search = e.target.value;
      renderPortraitList();
    });
    $("sort-select").addEventListener("change", (e) => {
      state.sort = e.target.value;
      renderPortraitList();
    });
    $("hero-pills").addEventListener("click", (e) => {
      const btn = e.target.closest(".hero-pill");
      if (!btn) return;
      state.heroFilter = btn.dataset.hero;
      for (const el of $("hero-pills").children) el.classList.toggle("active", el === btn);
      renderPortraitList();
    });
    $("portrait-list").addEventListener("click", (e) => {
      const btn = e.target.closest(".p-item");
      if (!btn) return;
      const found = state.data.items.find((x) => x.key === btn.dataset.key);
      if (found) selectPortrait(found);
    });

    // Mode switching & ref toggle
    for (const btn of document.querySelectorAll(".seg[data-mode]")) {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    }
    $("toggle-ref").addEventListener("change", (e) => {
      state.showRef = e.target.checked;
      $("pane-ref").hidden = !state.showRef;
      $("mode-side").classList.toggle("with-ref", state.showRef);
    });

    // Zoom & synced pan
    for (const btn of document.querySelectorAll(".zoom-btn[data-zoom]")) {
      btn.addEventListener("click", () => {
        state.zoom = Number(btn.dataset.zoom);
        if (state.zoom === 1) {
          state.panX = 0;
          state.panY = 0;
        }
        applyTransformAll();
      });
    }
    $("reset-pan").addEventListener("click", () => {
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
      applyTransformAll();
    });

    let draggingPan = false;
    let panStartX = 0;
    let panStartY = 0;
    let origPanX = 0;
    let origPanY = 0;

    document.addEventListener("pointerdown", (e) => {
      if (e.target.closest("#wipe-divider")) return;
      const surface = e.target.closest(".pan-surface");
      if (!surface || state.zoom <= 1) return;
      draggingPan = true;
      panStartX = e.clientX;
      panStartY = e.clientY;
      origPanX = state.panX;
      origPanY = state.panY;
    });
    window.addEventListener("pointermove", (e) => {
      if (!draggingPan) return;
      state.panX = origPanX + (e.clientX - panStartX);
      state.panY = origPanY + (e.clientY - panStartY);
      applyTransformAll();
    });
    window.addEventListener("pointerup", () => {
      draggingPan = false;
    });

    // Curtain Wipe Dragging
    let draggingWipe = false;
    const setWipeFromClientX = (clientX) => {
      const rect = $("wipe-stage").getBoundingClientRect();
      const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
      state.wipePct = pct;
      $("wipe-divider").style.left = pct + "%";
      $("wipe-top-clip").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    };
    $("wipe-divider").addEventListener("pointerdown", (e) => {
      e.preventDefault();
      draggingWipe = true;
    });
    $("wipe-stage").addEventListener("pointerdown", (e) => {
      if (state.zoom === 1) {
        draggingWipe = true;
        setWipeFromClientX(e.clientX);
      }
    });
    window.addEventListener("pointermove", (e) => {
      if (!draggingWipe) return;
      setWipeFromClientX(e.clientX);
    });
    window.addEventListener("pointerup", () => {
      draggingWipe = false;
    });

    // Playback controls
    $("btn-play").addEventListener("click", () => (state.playing ? stopPlayback() : startPlayback()));
    $("btn-prev").addEventListener("click", () => {
      stopPlayback();
      applyStrokeCount(state.shownCount - 1);
    });
    $("btn-next").addEventListener("click", () => {
      stopPlayback();
      applyStrokeCount(state.shownCount + 1);
    });
    $("btn-zero").addEventListener("click", () => {
      stopPlayback();
      applyStrokeCount(0);
    });
    $("btn-end").addEventListener("click", () => {
      stopPlayback();
      applyStrokeCount(state.totalStrokes);
    });
    $("speed-select").addEventListener("change", (e) => {
      state.speed = Number(e.target.value);
    });
    $("stroke-slider").addEventListener("input", (e) => {
      stopPlayback();
      applyStrokeCount(Number(e.target.value));
    });
    $("stroke-slider").addEventListener("change", () => {
      if (state.mode === "diff") computeLiveDiffHeatmap();
    });
    $("toggle-highlight").addEventListener("change", (e) => {
      state.highlight = e.target.checked;
      setActiveHighlight(state.shownCount);
    });
    $("stage-chips").addEventListener("click", (e) => {
      const btn = e.target.closest(".stage-chip");
      if (!btn) return;
      stopPlayback();
      applyStrokeCount(Number(btn.dataset.stageEnd));
      if (state.mode === "diff") computeLiveDiffHeatmap();
    });
    $("recalc-diff").addEventListener("click", computeLiveDiffHeatmap);

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.target.matches("input, select, textarea")) return;
      if (e.code === "Space") {
        e.preventDefault();
        state.playing ? stopPlayback() : startPlayback();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        stopPlayback();
        applyStrokeCount(state.shownCount - (e.shiftKey ? 10 : 1));
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        stopPlayback();
        applyStrokeCount(state.shownCount + (e.shiftKey ? 10 : 1));
      }
    });
  }

  async function init() {
    bindInteractions();
    const resp = await fetch("./data.json");
    const data = await resp.json();
    state.data = data;

    // Populate Global KPIs
    const gt = data.global_tokens;
    const gs = data.global_stats;
    $("kpi-tokens").textContent = `${fmtK(gt.raw)} → ${fmtK(gt.final)} (-${gt.saved_pct}%)`;
    $("kpi-strokes").textContent = `${fmtNum(gs.final_strokes)} / ${fmtNum(gs.raw_strokes)} (100%)`;
    $("kpi-filters").textContent = `${fmtNum(gs.raw_filters)} → ${fmtNum(gs.final_filters)}`;
    $("kpi-mae").textContent = `${gs.mean_mae} / 255`;
    $("method-headline").textContent = `为什么 Token 能缩减 ${gt.saved_pct}%（省下 ${fmtK(gt.total_saved)}），画面却几乎看不出差别？`;

    $("m-step1-val").textContent = `-${fmtK(gt.saved_xml_filter_int1024)} Token（占总缩减 ${((gt.saved_xml_filter_int1024 / gt.total_saved) * 100).toFixed(1)}%）`;
    $("m-step2-val").textContent = `-${fmtK(gt.saved_curve_fit)} Token（占总缩减 ${((gt.saved_curve_fit / gt.total_saved) * 100).toFixed(1)}%）`;
    $("m-step3-val").textContent = `-${fmtK(gt.saved_grad_prune_fold)} Token（占总缩减 ${((gt.saved_grad_prune_fold / gt.total_saved) * 100).toFixed(1)}%）`;
    renderWaterfall($("global-waterfall"), gt.raw, gt.after_xml_filter_int1024, gt.after_curve_fit, gt.final);

    // Build Hero filter pills
    const counts = { all: data.count };
    for (const it of data.items) counts[it.hero] = (counts[it.hero] || 0) + 1;
    $("hero-pills").innerHTML = Object.keys(HERO_LABELS)
      .filter((h) => counts[h])
      .map(
        (h) =>
          `<button type="button" class="hero-pill ${h === "all" ? "active" : ""}" data-hero="${h}">${HERO_LABELS[h]} ${counts[h]}</button>`
      )
      .join("");

    renderPortraitList();

    // Pick a visually striking portrait with huge compression (aoyin_493: 1.13M -> 260K, -77%, MAE ~1.5) or classic
    const initialKey = new URLSearchParams(location.search).get("portrait") || "aoyin_493";
    const first = data.items.find((x) => x.key === initialKey) || data.items[0];
    if (first) selectPortrait(first);
  }

  init();
})();
