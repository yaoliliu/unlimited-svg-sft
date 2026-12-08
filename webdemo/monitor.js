/* Interactive Dashboard Logic for Unlimited-SVG ms-swift Training & Validation Monitor */
(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const DRAW_SELECTOR = "path, circle, ellipse, rect, polygon, polyline, line";

  const RUN2_TRACKS = [
    ["len_le_32k", "≤32K 短中图", "#4f46e5"],
    ["len_32k_64k", "32K–64K 长图", "#0d9488"],
    ["len_gt_64k", ">64K 超长图", "#d97706"],
  ];
  const RUN1_TRACKS = [
    ["full_portrait", "完整头像 (Track 1)", "#4f46e5"],
    ["process_progressive", "阶段渐进 (Track 2)", "#0d9488"],
    ["continuation_mid", "续画中段 (Track 3 Mid)", "#d97706"],
    ["continuation_final", "续画收尾 (Track 3 End)", "#e11d48"],
  ];

  const urlRun = new URLSearchParams(window.location.search).get("run");
  const state = {
    runName: urlRun || "ms_swift_v2_full_5ep",
    data: null,
    lossUnit: "loss", // 'loss' | 'ppl'
    subTab: "tracks", // 'tracks' | 'lr' | 'moe'
    visualMode: "strip", // 'strip' | 'wipe' | 'replay'
    selectedPortrait: "yao_517",
    wipeLeft: "ep0",
    wipeRight: "ep5",
    wipePct: 50,
    replayEpoch: null,
    replayNodes: [],
    replayIdx: 0,
    replayPlaying: false,
    replayRaf: null,
    replayLastTs: 0,
    replayAcc: 0,
    autoRefreshTimer: null,
  };

  function getMaxEpochs(d) {
    const epochs = d?.epochs || [];
    const maxFound = epochs.length ? Math.max(...epochs.map((e) => e.epoch || 0)) : 0;
    const declared = d?.run_meta?.num_train_epochs || (state.runName.includes("5ep") ? 5 : 3);
    return Math.max(declared, maxFound, 1);
  }

  function isV2Run(d) {
    if (state.runName.includes("v2")) return true;
    const eps = d?.epochs || [];
    return eps.some((e) => e.val_metrics?.by_track && ("len_le_32k" in e.val_metrics.by_track || "len_32k_64k" in e.val_metrics.by_track));
  }

  const $ = (id) => document.getElementById(id);

  function fmtNum(v, digits = 4) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Number(v).toFixed(digits);
  }

  function fmtPctDelta(oldV, newV, lowerIsBetter = true) {
    if (!Number.isFinite(oldV) || !Number.isFinite(newV) || oldV === 0) return "";
    const pct = ((newV - oldV) / Math.abs(oldV)) * 100;
    const good = lowerIsBetter ? pct < 0 : pct > 0;
    const sign = pct > 0 ? "+" : "";
    const cls = good ? "accent-emerald" : "accent-rose";
    return `<span class="${cls} mono">(${sign}${pct.toFixed(1)}%)</span>`;
  }

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = text;
    return el;
  }

  async function loadData(silent = false) {
    const dataUrl = `../experiments/${state.runName}/monitor_data.json`;
    try {
      const resp = await fetch(`${dataUrl}?t=${Date.now()}`, { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const json = await resp.json();
      state.data = json;
      if (
        json.val_portraits &&
        json.val_portraits.length > 0 &&
        !json.val_portraits.some((p) => p.key === state.selectedPortrait)
      ) {
        state.selectedPortrait = json.val_portraits[0].key;
      }
      renderAll();
    } catch (err) {
      if (!silent) {
        $("run-status-pill").classList.remove("running", "completed");
        $("run-status-text").textContent = "等待该实验数据生成…";
      }
    }
  }

  function renderAll() {
    if (!state.data) return;
    renderHeaderAndKpis();
    renderConfigDrawer();
    renderMainLossChart();
    renderSubChart();
    renderEpochTable();
    renderPortraitTabs();
    renderVisualSection();
  }

  function renderHeaderAndKpis() {
    const d = state.data;
    const rs = d.remote_status || {};
    const pipe = rs.pipeline || {};
    const steps = d.train_steps || [];
    const epochs = d.epochs || [];
    const maxEp = getMaxEpochs(d);
    const v2 = isV2Run(d);
    const lastStep = steps.length ? steps[steps.length - 1] : null;
    const firstStep = steps.length ? steps[0] : null;
    const maxSteps = lastStep?.max_steps || d.run_meta?.expected_total_steps || (v2 ? 21 * maxEp : 198);

    // Dynamic header & chart titles
    const subEl = $("header-subtitle");
    if (subEl) {
      subEl.textContent = v2
        ? `Run 2 · 全长原生语义 v2（YaRN 10.5× · 最高 335K · 100% </svg>+EOS）· ${maxEp} Epoch 逐轮 Loss 与足额预算 SVG 演进`
        : `Run 1 · BF16 rsLoRA + LoRA+ · 32K 切片三轨版 · ${maxEp} Epoch 逐轮 Loss 与未见验证集 SVG 演进`;
    }
    const legVal = $("main-legend-val");
    if (legVal) legVal.textContent = `Val Loss（Token 加权，Epoch 0–${maxEp}）`;
    const kpiValCnt = $("kpi-val-count");
    if (kpiValCnt) kpiValCnt.textContent = v2 ? "8 幅全长未见图" : "81 条未见样本";
    const tblTitle = $("table-title");
    if (tblTitle) {
      const epList = Array.from({ length: maxEp }, (_, i) => i + 1).join(" / ");
      tblTitle.textContent = `各 Epoch 量化验证总表（Epoch 0 基座 vs Epoch ${epList} 微调）`;
    }
    const tblDesc = $("table-desc");
    if (tblDesc) {
      tblDesc.textContent = v2
        ? "所有指标均在严格零泄漏的 8 幅完整原生验证头像（23K–122K tokens）及 4 幅足额预算纯贪心生成 SVG 上实测；绿色底色标出每列最优值"
        : "所有指标均在严格零泄漏的 8 幅未见验证头像（81 条样本）及 4 幅端到端纯贪心生成 SVG 上实测；绿色底色标出每列最优值";
    }

    // Status pill
    const pill = $("run-status-pill");
    const statusText = $("run-status-text");
    pill.classList.remove("running", "completed");
    if (pipe.stage === "completed" || epochs.some((e) => e.epoch === maxEp && e.generations?.length > 0)) {
      pill.classList.add("completed");
      statusText.textContent = `${maxEp} Epoch 微调与验证已完成`;
    } else if (pipe.stage) {
      pill.classList.add("running");
      if (pipe.stage === "baseline_eval") statusText.textContent = "Epoch 0 基座验证中…";
      else if (pipe.stage === "training") statusText.textContent = "ms-swift 训练中…";
      else if (pipe.stage.startsWith("eval_epoch_")) {
        const n = pipe.stage.replace("eval_epoch_", "");
        statusText.textContent = `Epoch ${n} 验证与生成中…`;
      } else {
        statusText.textContent = pipe.message || pipe.stage;
      }
    } else if (rs.active_processes > 0) {
      pill.classList.add("running");
      statusText.textContent = "训练任务运行中…";
    } else {
      statusText.textContent = steps.length ? "已有历史日志" : "就绪";
    }

    // GPU tag
    $("kpi-gpu-tag").textContent = rs.gpu_util
      ? `GPU ${rs.gpu_index || 2} · ${rs.gpu_util}`
      : "RTX 4090 (GPU 2)";

    // KPI 1: Progress
    const curStep = lastStep ? lastStep.step : 0;
    const curEpoch = lastStep ? lastStep.epoch : (epochs.length ? epochs[epochs.length - 1].epoch : 0);
    const pct = Math.min(100, Math.round((curStep / Math.max(1, maxSteps)) * 100));
    $("kpi-progress").textContent = `Ep ${fmtNum(curEpoch, 2)} / ${maxEp}`;
    $("kpi-progress-bar").style.width = `${pct}%`;
    const speedPart = lastStep?.elapsed_time
      ? `已耗时 ${lastStep.elapsed_time}${lastStep.remaining_time ? ` · 剩余 ${lastStep.remaining_time}` : ""}`
      : `已完成 ${epochs.length} 次验证快照`;
    $("kpi-progress-sub").textContent = `Step ${curStep} / ${maxSteps} (${pct}%) · ${speedPart}`;

    // KPI 2: Train Loss
    if (lastStep) {
      $("kpi-train-loss").textContent = fmtNum(lastStep.loss_ema, 4);
      $("kpi-lr-tag").textContent = lastStep.learning_rate
        ? `LR ${lastStep.learning_rate.toExponential(2)}`
        : "—";
      $("kpi-train-sub").innerHTML = `首步 ${fmtNum(firstStep.loss, 4)} → 末步 ${fmtNum(lastStep.loss, 4)} ${fmtPctDelta(firstStep.loss, lastStep.loss_ema, true)}`;
    } else {
      $("kpi-train-loss").textContent = "—";
      $("kpi-train-sub").textContent = "等待首个训练 step…";
    }

    // KPI 3: Validation Loss
    const valEpochs = epochs.filter((e) => e.val_metrics && Number.isFinite(e.val_metrics.overall_loss));
    if (valEpochs.length) {
      const ep0 = valEpochs.find((e) => e.epoch === 0) || valEpochs[0];
      const best = valEpochs.reduce((a, b) => (b.val_metrics.overall_loss < a.val_metrics.overall_loss ? b : a));
      $("kpi-val-loss").textContent = `${fmtNum(best.val_metrics.overall_loss, 4)} / ${fmtNum(best.val_metrics.overall_ppl, 2)}`;
      $("kpi-val-sub").innerHTML = `Ep0 ${fmtNum(ep0.val_metrics.overall_loss, 4)} → Best Ep${best.epoch} ${fmtPctDelta(ep0.val_metrics.overall_loss, best.val_metrics.overall_loss, true)}`;
    } else {
      $("kpi-val-loss").textContent = "—";
      $("kpi-val-sub").textContent = "等待 Epoch 0 基座验证…";
    }

    // KPI 4: Val Visual Quality
    const genEpochs = epochs.filter((e) => e.gen_aggregate && e.gen_aggregate.mean_mae_vs_ref !== null);
    if (genEpochs.length) {
      const ep0g = genEpochs.find((e) => e.epoch === 0) || genEpochs[0];
      const latest = genEpochs[genEpochs.length - 1];
      const bestG = genEpochs.reduce((a, b) =>
        b.gen_aggregate.mean_mae_vs_ref < a.gen_aggregate.mean_mae_vs_ref ? b : a
      );
      const eosPart = Number.isFinite(latest.gen_aggregate.eos_closed_rate)
        ? ` · EOS ${Math.round(latest.gen_aggregate.eos_closed_rate * 100)}%`
        : "";
      $("kpi-val-mae").textContent = `MAE ${fmtNum(bestG.gen_aggregate.mean_mae_vs_ref, 2)}`;
      $("kpi-val-mae-sub").innerHTML =
        `Ep0 ${fmtNum(ep0g.gen_aggregate.mean_mae_vs_ref, 2)} → Ep${latest.epoch} ${fmtNum(latest.gen_aggregate.mean_mae_vs_ref, 2)}${eosPart} · XML ${Math.round((latest.gen_aggregate.raw_xml_valid_rate || 0) * 100)}%`;
    } else {
      $("kpi-val-mae").textContent = "—";
      $("kpi-val-mae-sub").textContent = "等待验证集 SVG 生成与渲染…";
    }

    // KPI 5: MoE Health & VRAM
    const moeEpochs = epochs.filter((e) => e.moe_routing?.aggregate);
    const peakMem = steps.length
      ? Math.max(...steps.map((s) => s.memory_gib || 0))
      : null;
    if (moeEpochs.length) {
      const curM = moeEpochs[moeEpochs.length - 1].moe_routing.aggregate;
      $("kpi-moe-health").textContent = `H=${fmtNum(curM.normalized_entropy, 3)} · ${curM.active_experts}/${curM.total_experts}`;
      const memStr = peakMem ? `峰值显存 ${fmtNum(peakMem, 2)} GiB` : (rs.vram_used ? `当前显存 ${rs.vram_used}` : "24 GiB RTX 4090");
      $("kpi-moe-sub").textContent = `路由无坍塌（Top专家占比 ${(curM.top_expert_share * 100).toFixed(1)}%）· ${memStr}`;
    } else {
      $("kpi-moe-health").textContent = rs.vram_used || "—";
      $("kpi-moe-sub").textContent = "等待 MoE 路由统计…";
    }

    $("meta-updated").textContent = `最近同步：${d.updated_at || "—"}`;
  }

  function renderConfigDrawer() {
    const m = state.data.run_meta || {};
    const items = [
      ["微调框架", m.framework || "ms-swift 4.6.1 + Liger Kernel 0.8.6"],
      ["基座模型", m.model || "baidu/Unlimited-SVG (3.35B MoE, 0.5B Active)"],
      ["微调算法", m.tuner || "BF16 rsLoRA (r=64, α=16) + LoRA+ (lr_B = 4×lr_A)"],
      ["LoRA 挂载层", m.target_modules_desc || "12层 Attention + Layer 0 Dense MLP + 11层 Shared Experts（15.9M 参数）"],
      ["MoE 防坍塌策略", m.moe_strategy || "冻结 mlp.gate 路由门控，保留 aux_loss_alpha=0.001 + 排序分派加速"],
      ["32K 显存优化", m.long_ctx_opt || "SDPA FlashAttention + Liger 融合线性 CE（显存 34GB→0.4GB）+ 梯度检查点"],
      ["优化器与调度", m.optim || "AdamW · lr=5e-5 (Cosine, warmup=8%) · eff_batch=8 · wd=0.01 · clip=1.0"],
      ["数据规模与隔离", m.dataset || "Train 533条 (42幅) / Val 81条 (8幅零泄漏) · 全程 ≤32,351 tokens"],
    ];
    $("config-grid").innerHTML = items
      .map(
        ([k, v]) =>
          `<div class="config-item"><div class="c-label">${k}</div><div class="c-val">${v}</div></div>`
      )
      .join("");
  }

  function renderMainLossChart() {
    const svg = $("main-loss-svg");
    svg.innerHTML = "";
    const d = state.data;
    const steps = d.train_steps || [];
    const epochs = (d.epochs || []).filter((e) => e.val_metrics && Number.isFinite(e.val_metrics.overall_loss));
    const usePpl = state.lossUnit === "ppl";
    const toYVal = (loss) => (usePpl ? Math.exp(Math.min(loss, 10)) : loss);

    const W = 760, H = 310;
    const pad = { l: 54, r: 22, t: 18, b: 36 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;

    const maxEp = getMaxEpochs(d);
    const maxSteps = steps.length
      ? Math.max(steps[steps.length - 1].max_steps || steps[steps.length - 1].step, maxEp)
      : maxEp;
    const xByEpoch = (ep) => pad.l + (ep / maxEp) * cw;
    const xByStep = (st, ep) => {
      if (Number.isFinite(ep) && ep >= 0) return pad.l + (Math.min(ep, maxEp) / maxEp) * cw;
      return pad.l + (st / maxSteps) * cw;
    };

    const yVals = [];
    for (const s of steps) {
      yVals.push(toYVal(s.loss));
      if (Number.isFinite(s.loss_ema)) yVals.push(toYVal(s.loss_ema));
    }
    for (const e of epochs) {
      yVals.push(toYVal(e.val_metrics.overall_loss));
    }

    if (!yVals.length) {
      svg.appendChild(
        svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#64636b", "font-size": 14 }, "等待训练与验证数据写入…")
      );
      return;
    }

    let yMin = Math.min(...yVals);
    let yMax = Math.max(...yVals);
    const span = Math.max(yMax - yMin, usePpl ? 0.4 : 0.15);
    yMin = Math.max(0, yMin - span * 0.12);
    yMax = yMax + span * 0.12;
    const yScale = (v) => pad.t + ch - ((v - yMin) / (yMax - yMin)) * ch;

    // Horizontal grid + Y labels
    const ticks = 5;
    for (let i = 0; i <= ticks; i++) {
      const v = yMin + ((yMax - yMin) * i) / ticks;
      const y = yScale(v);
      svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "#eceae2", "stroke-width": 1 }));
      svg.appendChild(
        svgEl("text", { x: pad.l - 8, y: y + 4, "text-anchor": "end", fill: "#64636b", "font-size": 11, class: "mono" }, v.toFixed(usePpl ? 2 : 3))
      );
    }

    // Vertical epoch gridlines (0 .. maxEp)
    for (let ep = 0; ep <= maxEp; ep++) {
      const x = xByEpoch(ep);
      svg.appendChild(
        svgEl("line", {
          x1: x, y1: pad.t, x2: x, y2: pad.t + ch,
          stroke: ep === 0 ? "#d4cfc2" : "#e5e2d9",
          "stroke-dasharray": ep === 0 ? null : "4 4",
          "stroke-width": 1,
        })
      );
      svg.appendChild(
        svgEl("text", { x, y: H - 12, "text-anchor": "middle", fill: "#52525b", "font-size": 11.5, "font-weight": 600 }, ep === 0 ? "Ep 0 (Base)" : `Epoch ${ep}`)
      );
    }

    // Raw Train Loss polyline
    if (steps.length >= 2) {
      const rawPts = steps.map((s) => `${xByStep(s.step, s.epoch).toFixed(1)},${yScale(toYVal(s.loss)).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polyline", { points: rawPts, fill: "none", stroke: "rgba(79,70,229,0.28)", "stroke-width": 1.6 }));

      const emaPts = steps.map((s) => `${xByStep(s.step, s.epoch).toFixed(1)},${yScale(toYVal(s.loss_ema)).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polyline", { points: emaPts, fill: "none", stroke: "#4f46e5", "stroke-width": 2.6, "stroke-linejoin": "round" }));
    }

    // Val Loss line + diamond markers
    if (epochs.length) {
      const sortedEp = [...epochs].sort((a, b) => a.epoch - b.epoch);
      if (sortedEp.length >= 2) {
        const valPts = sortedEp
          .map((e) => `${xByEpoch(e.epoch).toFixed(1)},${yScale(toYVal(e.val_metrics.overall_loss)).toFixed(1)}`)
          .join(" ");
        svg.appendChild(
          svgEl("polyline", {
            points: valPts, fill: "none", stroke: "#0d9488", "stroke-width": 2.4, "stroke-dasharray": "6 4",
          })
        );
      }
      for (const e of sortedEp) {
        const cx = xByEpoch(e.epoch);
        const cy = yScale(toYVal(e.val_metrics.overall_loss));
        const r = 6.5;
        svg.appendChild(
          svgEl("polygon", {
            points: `${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`,
            fill: "#0d9488", stroke: "#ffffff", "stroke-width": 2,
          })
        );
        svg.appendChild(
          svgEl(
            "text",
            {
              x: cx,
              y: cy - 11,
              "text-anchor": e.epoch === 0 ? "start" : e.epoch === maxEp ? "end" : "middle",
              fill: "#0f766e",
              "font-size": 11,
              "font-weight": 700,
              class: "mono",
            },
            toYVal(e.val_metrics.overall_loss).toFixed(usePpl ? 2 : 4)
          )
        );
      }
    }

    // Hover interactive overlay
    const hoverLine = svgEl("line", { x1: 0, y1: pad.t, x2: 0, y2: pad.t + ch, stroke: "#94a3b8", "stroke-dasharray": "3 3", visibility: "hidden" });
    const hoverDot = svgEl("circle", { cx: 0, cy: 0, r: 4.5, fill: "#4f46e5", stroke: "#fff", "stroke-width": 2, visibility: "hidden" });
    svg.appendChild(hoverLine);
    svg.appendChild(hoverDot);

    const tip = $("main-tooltip");
    const hit = svgEl("rect", { x: pad.l, y: pad.t, width: cw, height: ch, fill: "transparent", style: "cursor:crosshair" });
    hit.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const mx = ((ev.clientX - rect.left) / rect.width) * W;
      const hoverEpoch = Math.max(0, Math.min(maxEp, ((mx - pad.l) / cw) * maxEp));
      let html = "";
      let snapX = mx;
      let snapY = null;

      if (steps.length) {
        let bestS = steps[0];
        let bestDist = Infinity;
        for (const s of steps) {
          const sx = xByStep(s.step, s.epoch);
          const dist = Math.abs(sx - mx);
          if (dist < bestDist) {
            bestDist = dist;
            bestS = s;
          }
        }
        snapX = xByStep(bestS.step, bestS.epoch);
        snapY = yScale(toYVal(bestS.loss_ema));
        html += `<div><strong>Step ${bestS.step}</strong> · Epoch ${bestS.epoch.toFixed(2)}</div>`;
        html += `<div class="mono">Train: ${toYVal(bestS.loss).toFixed(4)} · EMA: ${toYVal(bestS.loss_ema).toFixed(4)}</div>`;
        if (bestS.learning_rate) html += `<div class="mono">LR: ${bestS.learning_rate.toExponential(2)} · Grad: ${fmtNum(bestS.grad_norm, 2)}</div>`;
      } else if (epochs.length) {
        const nearestEp = epochs.reduce((a, b) =>
          Math.abs(b.epoch - hoverEpoch) < Math.abs(a.epoch - hoverEpoch) ? b : a
        );
        snapX = xByEpoch(nearestEp.epoch);
        snapY = yScale(toYVal(nearestEp.val_metrics.overall_loss));
        html += `<div><strong>Epoch ${nearestEp.epoch}</strong></div>`;
        html += `<div class="mono">Val Loss: ${nearestEp.val_metrics.overall_loss.toFixed(4)} (PPL ${nearestEp.val_metrics.overall_ppl.toFixed(2)})</div>`;
      }

      // Check if close to an epoch val point
      const closeEp = epochs.find((e) => Math.abs(xByEpoch(e.epoch) - mx) < 28);
      if (closeEp && steps.length) {
        html += `<div class="mono" style="color:#5eead4;margin-top:3px;">◆ Ep${closeEp.epoch} Val: ${toYVal(closeEp.val_metrics.overall_loss).toFixed(4)}</div>`;
      }

      if (html) {
        hoverLine.setAttribute("x1", snapX);
        hoverLine.setAttribute("x2", snapX);
        hoverLine.setAttribute("visibility", "visible");
        if (snapY !== null) {
          hoverDot.setAttribute("cx", snapX);
          hoverDot.setAttribute("cy", snapY);
          hoverDot.setAttribute("visibility", "visible");
        }
        tip.innerHTML = html;
        tip.hidden = false;
        const boxRect = $("main-chart-box").getBoundingClientRect();
        const tx = Math.min(boxRect.width - 220, Math.max(12, ev.clientX - boxRect.left + 12));
        const ty = Math.max(8, ev.clientY - boxRect.top - 58);
        tip.style.left = `${tx}px`;
        tip.style.top = `${ty}px`;
      }
    });
    hit.addEventListener("mouseleave", () => {
      hoverLine.setAttribute("visibility", "hidden");
      hoverDot.setAttribute("visibility", "hidden");
      tip.hidden = true;
    });
    svg.appendChild(hit);
  }

  function renderSubChart() {
    const svg = $("sub-chart-svg");
    const legend = $("sub-chart-legend");
    svg.innerHTML = "";
    legend.innerHTML = "";
    const W = 540, H = 310;
    const pad = { l: 50, r: 22, t: 18, b: 36 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;

    const maxEp = getMaxEpochs(state.data);
    const v2 = isV2Run(state.data);
    if (state.subTab === "tracks") {
      const tracks = v2 ? RUN2_TRACKS : RUN1_TRACKS;
      $("sub-chart-title").textContent = v2 ? "分长度档位 Validation Loss 拆解" : "分轨道 Validation Loss 拆解";
      $("sub-chart-desc").textContent = v2
        ? "追踪 ≤32K、32K–64K、>64K（最高 122K）三档完整未切图在 5 轮微调中的同步收敛表现"
        : "追踪完整头像、阶段渐进、续画中段与续画收尾四类任务的同步收敛情况";
      const epochs = (state.data.epochs || [])
        .filter((e) => e.val_metrics?.by_track && Object.keys(e.val_metrics.by_track).length > 0)
        .sort((a, b) => a.epoch - b.epoch);

      if (!epochs.length) {
        svg.appendChild(svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#64636b", "font-size": 13 }, "等待验证数据…"));
        return;
      }

      const vals = [];
      for (const e of epochs) {
        for (const [k] of tracks) {
          const v = e.val_metrics.by_track[k]?.loss;
          if (Number.isFinite(v)) vals.push(v);
        }
      }
      if (!vals.length) {
        svg.appendChild(svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#64636b", "font-size": 13 }, "等待分档验证数据…"));
        return;
      }
      let yMin = Math.max(0, Math.min(...vals) - 0.12);
      let yMax = Math.max(...vals) + 0.12;
      const yScale = (v) => pad.t + ch - ((v - yMin) / Math.max(0.01, yMax - yMin)) * ch;
      const xScale = (ep) => pad.l + (ep / maxEp) * cw;

      for (let i = 0; i <= 4; i++) {
        const v = yMin + ((yMax - yMin) * i) / 4;
        const y = yScale(v);
        svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "#eceae2" }));
        svg.appendChild(svgEl("text", { x: pad.l - 7, y: y + 4, "text-anchor": "end", fill: "#64636b", "font-size": 11, class: "mono" }, v.toFixed(2)));
      }
      for (let ep = 0; ep <= maxEp; ep++) {
        const x = xScale(ep);
        svg.appendChild(svgEl("text", { x, y: H - 12, "text-anchor": "middle", fill: "#52525b", "font-size": 11.5, "font-weight": 600 }, `Ep ${ep}`));
      }

      for (const [k, label, color] of tracks) {
        const pts = epochs
          .filter((e) => Number.isFinite(e.val_metrics.by_track[k]?.loss))
          .map((e) => [xScale(e.epoch), yScale(e.val_metrics.by_track[k].loss), e.val_metrics.by_track[k].loss]);
        if (pts.length >= 2) {
          svg.appendChild(
            svgEl("polyline", {
              points: pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "),
              fill: "none", stroke: color, "stroke-width": 2.2,
            })
          );
        }
        for (const [cx, cy] of pts) {
          svg.appendChild(svgEl("circle", { cx, cy, r: 4, fill: color, stroke: "#fff", "stroke-width": 1.5 }));
        }
        legend.innerHTML += `<span class="legend-item"><span class="legend-swatch" style="background:${color};height:3px;"></span>${label}</span>`;
      }
    } else if (state.subTab === "lr") {
      $("sub-chart-title").textContent = "学习率调度与梯度范数（Grad Norm）";
      $("sub-chart-desc").textContent = "Cosine 衰减曲线（青）与每步梯度范数（琥珀），用于排查训练尖峰与发散";
      const steps = state.data.train_steps || [];
      if (steps.length < 2) {
        svg.appendChild(svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#64636b", "font-size": 13 }, "训练启动后将实时绘制 LR 与梯度范数…"));
        return;
      }
      const maxS = Math.max(steps[steps.length - 1].max_steps || steps[steps.length - 1].step, 2);
      const xScale = (s) => pad.l + (s / maxS) * cw;
      const gVals = steps.map((s) => s.grad_norm || 0);
      const gMax = Math.max(...gVals, 1.0) * 1.15;
      const lrVals = steps.map((s) => s.learning_rate || 0);
      const lrMax = Math.max(...lrVals, 1e-6) * 1.15;

      for (let i = 0; i <= 4; i++) {
        const y = pad.t + (ch * i) / 4;
        svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "#eceae2" }));
        const gv = gMax * (1 - i / 4);
        svg.appendChild(svgEl("text", { x: pad.l - 7, y: y + 4, "text-anchor": "end", fill: "#b45309", "font-size": 10.5, class: "mono" }, gv.toFixed(1)));
      }
      const gPts = steps.map((s) => `${xScale(s.step).toFixed(1)},${(pad.t + ch - ((s.grad_norm || 0) / gMax) * ch).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polyline", { points: gPts, fill: "none", stroke: "#d97706", "stroke-width": 1.8 }));
      const lrPts = steps.map((s) => `${xScale(s.step).toFixed(1)},${(pad.t + ch - ((s.learning_rate || 0) / lrMax) * ch).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polyline", { points: lrPts, fill: "none", stroke: "#0d9488", "stroke-width": 2.2 }));

      legend.innerHTML =
        `<span class="legend-item"><span class="legend-swatch" style="background:#d97706;height:3px;"></span>Grad Norm（左轴）</span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:#0d9488;height:3px;"></span>Learning Rate（归一化）</span>`;
    } else {
      $("sub-chart-title").textContent = "MoE 11 层路由专家均衡度（归一化熵）";
      $("sub-chart-desc").textContent = "64 个路由专家的激活分布熵（越接近 1.0 越均衡），对比基座与最新微调轮次验证零坍塌";
      const moeEps = (state.data.epochs || []).filter((e) => e.moe_routing?.per_layer).sort((a, b) => a.epoch - b.epoch);
      if (!moeEps.length) {
        svg.appendChild(svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#64636b", "font-size": 13 }, "等待 MoE 路由统计…"));
        return;
      }
      const ep0 = moeEps[0];
      const epLast = moeEps[moeEps.length - 1];
      const layers = Object.keys(epLast.moe_routing.per_layer);
      const yScale = (v) => pad.t + ch - ((Math.max(0.5, Math.min(1.0, v)) - 0.5) / 0.5) * ch;
      for (let i = 0; i <= 5; i++) {
        const v = 0.5 + i * 0.1;
        const y = yScale(v);
        svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "#eceae2" }));
        svg.appendChild(svgEl("text", { x: pad.l - 7, y: y + 4, "text-anchor": "end", fill: "#64636b", "font-size": 10.5, class: "mono" }, v.toFixed(1)));
      }
      const slotW = cw / layers.length;
      layers.forEach((lk, idx) => {
        const x0 = pad.l + idx * slotW + 6;
        const bw = Math.max(8, (slotW - 14) / (epLast.epoch !== ep0.epoch ? 2 : 1));
        const v0 = ep0.moe_routing.per_layer[lk].normalized_entropy;
        const y0 = yScale(v0);
        svg.appendChild(svgEl("rect", { x: x0, y: y0, width: bw, height: pad.t + ch - y0, rx: 3, fill: "#94a3b8" }));
        if (epLast.epoch !== ep0.epoch) {
          const v1 = epLast.moe_routing.per_layer[lk].normalized_entropy;
          const y1 = yScale(v1);
          svg.appendChild(svgEl("rect", { x: x0 + bw + 2, y: y1, width: bw, height: pad.t + ch - y1, rx: 3, fill: "#0d9488" }));
        }
        svg.appendChild(svgEl("text", { x: pad.l + (idx + 0.5) * slotW, y: H - 12, "text-anchor": "middle", fill: "#52525b", "font-size": 10.5, class: "mono" }, `L${lk.replace("layer_", "")}`));
      });
      legend.innerHTML =
        `<span class="legend-item"><span class="legend-swatch" style="background:#94a3b8;height:8px;"></span>Epoch ${ep0.epoch}</span>` +
        (epLast.epoch !== ep0.epoch ? `<span class="legend-item"><span class="legend-swatch" style="background:#0d9488;height:8px;"></span>Epoch ${epLast.epoch}</span>` : "");
    }
  }

  function renderEpochTable() {
    const thead = $("epoch-table-head");
    const tbody = $("epoch-table-body");
    const v2 = isV2Run(state.data);
    const cols = v2
      ? [
          { title: "总 Val Loss", fn: (e) => e.val_metrics?.overall_loss, dir: "min", fmt: (v) => v.toFixed(4) },
          { title: "Val PPL", fn: (e) => e.val_metrics?.overall_ppl, dir: "min", fmt: (v) => v.toFixed(3) },
          { title: "≤32K Loss", fn: (e) => e.val_metrics?.by_track?.len_le_32k?.loss, dir: "min", fmt: (v) => v.toFixed(4) },
          { title: "32K–64K Loss", fn: (e) => e.val_metrics?.by_track?.len_32k_64k?.loss, dir: "min", fmt: (v) => v.toFixed(4) },
          { title: ">64K Loss", fn: (e) => e.val_metrics?.by_track?.len_gt_64k?.loss, dir: "min", fmt: (v) => v.toFixed(4) },
          { title: "MoE 归一化熵", fn: (e) => e.moe_routing?.aggregate?.normalized_entropy, dir: "max", fmt: (v) => v.toFixed(4) },
          { title: "EOS 闭合率", fn: (e) => e.gen_aggregate?.eos_closed_rate, dir: "max", fmt: (v) => `${Math.round(v * 100)}%` },
          { title: "XML 合法率", fn: (e) => e.gen_aggregate?.raw_xml_valid_rate, dir: "max", fmt: (v) => `${Math.round(v * 100)}%` },
          { title: "平均笔画数", fn: (e) => e.gen_aggregate?.mean_strokes, dir: "none", fmt: (v) => v.toFixed(0) },
          { title: "MAE vs 原图 ↓", fn: (e) => e.gen_aggregate?.mean_mae_vs_ref, dir: "min", fmt: (v) => v.toFixed(2) },
          { title: "PSNR vs 原图 ↑", fn: (e) => e.gen_aggregate?.mean_psnr_vs_ref, dir: "max", fmt: (v) => v.toFixed(2) },
          { title: "MAE vs GT ↓", fn: (e) => e.gen_aggregate?.mean_mae_vs_gt, dir: "min", fmt: (v) => v.toFixed(2) },
        ]
      : [
          { title: "总 Val Loss", fn: (e) => e.val_metrics?.overall_loss, dir: "min", fmt: (v) => v.toFixed(4) },
          { title: "Val PPL", fn: (e) => e.val_metrics?.overall_ppl, dir: "min", fmt: (v) => v.toFixed(3) },
          { title: "完整头像 Loss", fn: (e) => e.val_metrics?.by_track?.full_portrait?.loss, dir: "min", fmt: (v) => v.toFixed(4) },
          { title: "阶段渐进 Loss", fn: (e) => e.val_metrics?.by_track?.process_progressive?.loss, dir: "min", fmt: (v) => v.toFixed(4) },
          { title: "续画中段 Loss", fn: (e) => e.val_metrics?.by_track?.continuation_mid?.loss, dir: "min", fmt: (v) => v.toFixed(4) },
          { title: "续画收尾 Loss", fn: (e) => e.val_metrics?.by_track?.continuation_final?.loss, dir: "min", fmt: (v) => v.toFixed(4) },
          { title: "MoE 归一化熵", fn: (e) => e.moe_routing?.aggregate?.normalized_entropy, dir: "max", fmt: (v) => v.toFixed(4) },
          { title: "XML 合法率", fn: (e) => e.gen_aggregate?.raw_xml_valid_rate, dir: "max", fmt: (v) => `${Math.round(v * 100)}%` },
          { title: "平均笔画数", fn: (e) => e.gen_aggregate?.mean_strokes, dir: "none", fmt: (v) => v.toFixed(0) },
          { title: "MAE vs 原图 ↓", fn: (e) => e.gen_aggregate?.mean_mae_vs_ref, dir: "min", fmt: (v) => v.toFixed(2) },
          { title: "PSNR vs 原图 ↑", fn: (e) => e.gen_aggregate?.mean_psnr_vs_ref, dir: "max", fmt: (v) => v.toFixed(2) },
          { title: "MAE vs GT ↓", fn: (e) => e.gen_aggregate?.mean_mae_vs_gt, dir: "min", fmt: (v) => v.toFixed(2) },
        ];

    if (thead) {
      thead.innerHTML = `<tr><th>检查点 / Epoch</th>${cols.map((c) => `<th>${c.title}</th>`).join("")}</tr>`;
    }

    const epochs = [...(state.data.epochs || [])].sort((a, b) => a.epoch - b.epoch);
    if (!epochs.length) {
      tbody.innerHTML = `<tr><td colspan="${cols.length + 1}" class="muted" style="text-align:center;padding:22px;">等待 Epoch 0 基座验证完成…</td></tr>`;
      return;
    }

    const bestVals = cols.map((c) => {
      if (c.dir === "none") return null;
      const vs = epochs.map(c.fn).filter((v) => Number.isFinite(v));
      if (!vs.length) return null;
      return c.dir === "min" ? Math.min(...vs) : Math.max(...vs);
    });

    tbody.innerHTML = epochs
      .map((e) => {
        const label = e.epoch === 0 ? "Epoch 0 · 原始基座" : `Epoch ${e.epoch} · 微调权重`;
        const cells = cols.map((c, idx) => {
          const v = c.fn(e);
          const isBest = c.dir !== "none" && Number.isFinite(v) && bestVals[idx] !== null && Math.abs(v - bestVals[idx]) < 1e-6;
          const txt = Number.isFinite(v) ? c.fmt(v) : "—";
          return `<td class="mono ${isBest ? "best-cell" : ""}">${txt}</td>`;
        });
        return `<tr><td><span class="ep-badge ep-${Math.min(e.epoch, 5)}">${label}</span></td>${cells.join("")}</tr>`;
      })
      .join("");
  }

  function renderPortraitTabs() {
    const host = $("portrait-tabs");
    const list = state.data.val_portraits || [];
    const v2 = isV2Run(state.data);
    host.innerHTML = list
      .map((p) => {
        const tokTag = v2
          ? `${(p.gt_tokens / 1000).toFixed(1)}K tok 全长`
          : (p.fits_32k_full ? "32K全图" : "超32K复杂图");
        return `
      <button type="button" class="portrait-tab ${p.key === state.selectedPortrait ? "active" : ""}" data-key="${p.key}">
        <img src="${p.ref_url}" alt="${p.title}" loading="lazy" />
        <div>
          <div class="pt-name">${p.title}</div>
          <div class="pt-meta mono">${p.key} · GT ${p.gt_strokes}笔 · ${tokTag}</div>
        </div>
      </button>`;
      })
      .join("");

    host.querySelectorAll(".portrait-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedPortrait = btn.dataset.key;
        renderPortraitTabs();
        renderVisualSection();
      });
    });
  }

  function getPortraitEpochs(key) {
    const map = {};
    for (const ep of state.data.epochs || []) {
      const g = (ep.generations || []).find((x) => x.portrait_key === key);
      if (g) map[ep.epoch] = g;
    }
    return map;
  }

  function renderVisualSection() {
    const p = (state.data.val_portraits || []).find((x) => x.key === state.selectedPortrait);
    if (!p) return;
    $("view-strip").hidden = state.visualMode !== "strip";
    $("view-wipe").hidden = state.visualMode !== "wipe";
    $("view-replay").hidden = state.visualMode !== "replay";

    if (state.visualMode === "strip") renderStrip(p);
    else if (state.visualMode === "wipe") renderWipe(p);
    else renderReplay(p);
  }

  function renderStrip(p) {
    const epMap = getPortraitEpochs(p.key);
    const maes = Object.entries(epMap)
      .filter(([, g]) => g.metrics_vs_ref && Number.isFinite(g.metrics_vs_ref.mae))
      .map(([ep, g]) => [Number(ep), g.metrics_vs_ref.mae]);
    const bestEp = maes.length ? maes.reduce((a, b) => (b[1] < a[1] ? b : a))[0] : null;

    const cards = [
      `
      <article class="visual-card">
        <div class="visual-head"><span>原始参考图 (输入)</span><span class="mono muted">2048px</span></div>
        <div class="visual-frame"><img src="${p.ref_url}" alt="Reference" /></div>
        <div class="visual-stats">
          <div class="vstat"><span class="k">定位</span><span class="v">未见验证集</span></div>
          <div class="vstat"><span class="k">GT 笔数</span><span class="v mono">${p.gt_strokes}</span></div>
        </div>
      </article>`,
      `
      <article class="visual-card">
        <div class="visual-head"><span>GT 标准 SVG</span><span class="mono accent-teal">${p.gt_tokens.toLocaleString()} tok</span></div>
        <div class="visual-frame"><img src="${p.gt_png_url}" alt="GT SVG" /></div>
        <div class="visual-stats">
          <div class="vstat"><span class="k">笔画数</span><span class="v mono">${p.gt_strokes}</span></div>
          <div class="vstat"><span class="k">上限参考</span><span class="v accent-teal">Canonical</span></div>
        </div>
      </article>`,
    ];

    const maxEp = getMaxEpochs(state.data);
    for (let epNum = 0; epNum <= maxEp; epNum++) {
      const g = epMap[epNum];
      const title = epNum === 0 ? "Epoch 0 (基座)" : `Epoch ${epNum}`;
      if (!g) {
        cards.push(`
          <article class="visual-card">
            <div class="visual-head"><span>${title}</span><span class="muted">等待中</span></div>
            <div class="visual-frame"><div class="visual-placeholder">该轮次验证尚未完成<br/>训练结束后自动渲染对比</div></div>
            <div class="visual-stats">
              <div class="vstat"><span class="k">MAE vs 原图</span><span class="v mono">—</span></div>
              <div class="vstat"><span class="k">笔画数</span><span class="v mono">—</span></div>
            </div>
          </article>`);
        continue;
      }
      const mRef = g.metrics_vs_ref || {};
      const mGt = g.metrics_vs_gt || {};
      const epRec = (state.data.epochs || []).find((x) => x.epoch === epNum);
      const dec = epRec?.decoding;
      const scaleTag = dec?.lora_scale && dec.lora_scale !== 1.0 ? `×${dec.lora_scale} · ` : "";
      const decTag = dec?.do_sample
        ? `${scaleTag}T=${dec.temperature} · rp=${dec.repetition_penalty}`
        : `${scaleTag}Greedy`;
      const statusBadge = g.raw_xml_valid
        ? `<span class="tag-ok">${g.finished_eos ? "EOS 闭合" : "XML 合法"}</span>`
        : `<span class="tag-warn">${g.loop_stopped ? "重复熔断" : (g.finished_eos ? "修复渲染" : "触达上限")}</span>`;
      const tokBudget = g.max_new_tokens ? `${g.tokens_generated}/${Math.round(g.max_new_tokens / 1024)}K` : `${g.tokens_generated}`;
      cards.push(`
        <article class="visual-card ${bestEp === epNum ? "is-best" : ""}">
          <div class="visual-head">
            <span>${title}${bestEp === epNum ? " ★" : ""} <small class="muted mono" style="font-weight:500;">${decTag}</small></span>
            ${statusBadge}
          </div>
          <div class="visual-frame">
            ${g.png_url ? `<img src="${g.png_url}?t=${Date.now()}" alt="${title}" />` : `<div class="visual-placeholder">SVG 为空或无法渲染</div>`}
          </div>
          <div class="visual-stats">
            <div class="vstat"><span class="k">MAE 原图</span><span class="v mono">${fmtNum(mRef.mae, 2)}</span></div>
            <div class="vstat"><span class="k">PSNR</span><span class="v mono">${fmtNum(mRef.psnr, 1)} dB</span></div>
            <div class="vstat"><span class="k">笔画 / Token</span><span class="v mono">${g.stroke_count} / ${tokBudget}</span></div>
            <div class="vstat"><span class="k">MAE GT</span><span class="v mono">${fmtNum(mGt.mae, 2)}</span></div>
          </div>
        </article>`);
    }
    $("epoch-strip").innerHTML = cards.join("");
  }

  function renderWipe(p) {
    const epMap = getPortraitEpochs(p.key);
    const maxEp = getMaxEpochs(state.data);
    const options = [
      { id: "ref", label: "原始参考图 (Ref)", url: p.ref_url },
      { id: "gt", label: "GT 标准 SVG", url: p.gt_png_url },
    ];
    for (let epNum = 0; epNum <= maxEp; epNum++) {
      if (epMap[epNum]?.png_url) {
        options.push({
          id: `ep${epNum}`,
          label: epNum === 0 ? "Epoch 0 (基座)" : `Epoch ${epNum} 微调`,
          url: epMap[epNum].png_url,
        });
      }
    }

    const leftSel = $("wipe-left-sel");
    const rightSel = $("wipe-right-sel");
    const optHtml = options.map((o) => `<option value="${o.id}">${o.label}</option>`).join("");
    leftSel.innerHTML = optHtml;
    rightSel.innerHTML = optHtml;

    if (!options.some((o) => o.id === state.wipeLeft)) state.wipeLeft = options.length > 2 ? options[2].id : options[0].id;
    if (!options.some((o) => o.id === state.wipeRight)) state.wipeRight = options[options.length - 1].id;
    leftSel.value = state.wipeLeft;
    rightSel.value = state.wipeRight;

    const updateImgs = () => {
      const lo = options.find((o) => o.id === leftSel.value) || options[0];
      const ro = options.find((o) => o.id === rightSel.value) || options[options.length - 1];
      state.wipeLeft = lo.id;
      state.wipeRight = ro.id;
      $("wipe-img-left").src = lo.url;
      $("wipe-img-right").src = ro.url;
      $("wipe-label-left").textContent = lo.label;
      $("wipe-label-right").textContent = ro.label;
    };
    leftSel.onchange = updateImgs;
    rightSel.onchange = updateImgs;
    updateImgs();
    applyWipePct(state.wipePct);
  }

  function applyWipePct(pct) {
    state.wipePct = Math.max(0, Math.min(100, pct));
    $("wipe-slider").value = String(Math.round(state.wipePct));
    $("wipe-overlay").style.clipPath = `inset(0 ${(100 - state.wipePct).toFixed(2)}% 0 0)`;
    $("wipe-divider").style.left = `${state.wipePct.toFixed(2)}%`;
  }

  async function renderReplay(p) {
    stopReplay();
    $("replay-ref-img").src = p.ref_url;
    $("replay-gt-img").src = p.gt_png_url;

    const epMap = getPortraitEpochs(p.key);
    const avail = Object.keys(epMap)
      .map(Number)
      .filter((ep) => epMap[ep].svg_url)
      .sort((a, b) => a - b);
    const sel = $("replay-epoch-sel");
    if (!avail.length) {
      sel.innerHTML = `<option value="">暂无可回放 SVG</option>`;
      $("replay-svg-host").innerHTML = `<div class="visual-placeholder">等待验证生成 SVG…</div>`;
      $("replay-counter").textContent = "0 / 0 笔";
      return;
    }
    sel.innerHTML = avail
      .map((ep) => `<option value="${ep}">${ep === 0 ? "Epoch 0 (基座)" : `Epoch ${ep} 微调`} (${epMap[ep].stroke_count} 笔)</option>`)
      .join("");
    if (!avail.includes(state.replayEpoch)) state.replayEpoch = avail[avail.length - 1];
    sel.value = String(state.replayEpoch);
    sel.onchange = () => {
      state.replayEpoch = Number(sel.value);
      loadReplaySvg(epMap[state.replayEpoch], state.replayEpoch);
    };
    await loadReplaySvg(epMap[state.replayEpoch], state.replayEpoch);
  }

  async function loadReplaySvg(genRec, epNum) {
    stopReplay();
    $("replay-gen-title").textContent = `${epNum === 0 ? "Epoch 0 (基座)" : `Epoch ${epNum} 微调`} · 模型生成 SVG 逐笔回放`;
    const host = $("replay-svg-host");
    host.innerHTML = `<div class="visual-placeholder">正在加载 SVG…</div>`;
    try {
      const resp = await fetch(`${genRec.svg_url}?t=${Date.now()}`);
      const txt = await resp.text();
      const parser = new DOMParser();
      const doc = parser.parseFromString(txt, "image/svg+xml");
      const svgElNode = doc.querySelector("svg");
      if (!svgElNode) throw new Error("No <svg> root");
      svgElNode.removeAttribute("width");
      svgElNode.removeAttribute("height");
      if (!svgElNode.getAttribute("viewBox")) svgElNode.setAttribute("viewBox", "0 0 1024 1024");
      host.innerHTML = "";
      host.appendChild(svgElNode);

      const allDraw = Array.from(svgElNode.querySelectorAll(DRAW_SELECTOR)).filter((el) => !el.closest("defs"));
      state.replayNodes = allDraw;
      const slider = $("replay-slider");
      slider.max = String(allDraw.length);
      setReplayCount(allDraw.length);
    } catch (err) {
      host.innerHTML = `<div class="visual-placeholder">无法解析该轮 SVG：${err.message}</div>`;
      state.replayNodes = [];
    }
  }

  function setReplayCount(n) {
    const total = state.replayNodes.length;
    state.replayIdx = Math.max(0, Math.min(total, n));
    for (let i = 0; i < total; i++) {
      state.replayNodes[i].style.display = i < state.replayIdx ? "" : "none";
    }
    $("replay-slider").value = String(state.replayIdx);
    $("replay-counter").textContent = `${state.replayIdx} / ${total} 笔`;
    if (state.replayIdx > 0 && state.replayNodes[state.replayIdx - 1]) {
      const cur = state.replayNodes[state.replayIdx - 1];
      const grp = cur.closest("g");
      const gInfo = grp && grp.id ? `<!-- group #${grp.id} -->\n` : "";
      $("replay-code").textContent = `${gInfo}${cur.outerHTML.slice(0, 600)}`;
    } else {
      $("replay-code").textContent = "空白画布（第 0 笔）— 点击“播放”观察模型从第一笔开始落墨";
    }
  }

  function stopReplay() {
    state.replayPlaying = false;
    if (state.replayRaf) cancelAnimationFrame(state.replayRaf);
    state.replayRaf = null;
    $("replay-play").textContent = "▶ 播放";
  }

  function startReplay() {
    if (!state.replayNodes.length) return;
    if (state.replayIdx >= state.replayNodes.length) setReplayCount(0);
    state.replayPlaying = true;
    $("replay-play").textContent = "⏸ 暂停";
    state.replayLastTs = performance.now();
    state.replayAcc = 0;
    const tick = (ts) => {
      if (!state.replayPlaying) return;
      const dt = Math.min(0.1, (ts - state.replayLastTs) / 1000);
      state.replayLastTs = ts;
      const speed = Number($("replay-speed").value || 12);
      state.replayAcc += dt * speed;
      if (state.replayAcc >= 1) {
        const inc = Math.floor(state.replayAcc);
        state.replayAcc -= inc;
        setReplayCount(state.replayIdx + inc);
      }
      if (state.replayIdx >= state.replayNodes.length) {
        stopReplay();
        return;
      }
      state.replayRaf = requestAnimationFrame(tick);
    };
    state.replayRaf = requestAnimationFrame(tick);
  }

  function wireEvents() {
    const runSel = $("run-select");
    if (runSel) {
      if ([...runSel.options].some((o) => o.value === state.runName)) {
        runSel.value = state.runName;
      } else {
        state.runName = runSel.value;
      }
      runSel.addEventListener("change", () => {
        state.runName = runSel.value;
        state.data = null;
        state.replayEpoch = null;
        const url = new URL(window.location.href);
        url.searchParams.set("run", state.runName);
        window.history.replaceState({}, "", url);
        loadData(false);
      });
    }

    $("toggle-config").addEventListener("click", () => {
      const dr = $("config-drawer");
      dr.hidden = !dr.hidden;
      $("toggle-config").setAttribute("aria-expanded", String(!dr.hidden));
    });

    $("btn-refresh").addEventListener("click", () => loadData(false));

    $("auto-refresh").addEventListener("change", (ev) => {
      if (ev.target.checked) startAutoRefresh();
      else stopAutoRefresh();
    });

    $("loss-unit-tabs").querySelectorAll(".seg").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("loss-unit-tabs").querySelectorAll(".seg").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.lossUnit = btn.dataset.unit;
        renderMainLossChart();
      });
    });

    $("sub-chart-tabs").querySelectorAll(".seg").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("sub-chart-tabs").querySelectorAll(".seg").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.subTab = btn.dataset.tab;
        renderSubChart();
      });
    });

    $("visual-mode-tabs").querySelectorAll(".seg").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("visual-mode-tabs").querySelectorAll(".seg").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.visualMode = btn.dataset.mode;
        renderVisualSection();
      });
    });

    $("wipe-slider").addEventListener("input", (ev) => applyWipePct(Number(ev.target.value)));
    const stage = $("wipe-stage");
    let dragging = false;
    const onPtr = (ev) => {
      const rect = stage.getBoundingClientRect();
      applyWipePct(((ev.clientX - rect.left) / rect.width) * 100);
    };
    stage.addEventListener("pointerdown", (ev) => {
      dragging = true;
      stage.setPointerCapture(ev.pointerId);
      onPtr(ev);
    });
    stage.addEventListener("pointermove", (ev) => {
      if (dragging) onPtr(ev);
    });
    stage.addEventListener("pointerup", () => {
      dragging = false;
    });

    $("replay-play").addEventListener("click", () => {
      if (state.replayPlaying) stopReplay();
      else startReplay();
    });
    $("replay-reset").addEventListener("click", () => {
      stopReplay();
      setReplayCount(0);
    });
    $("replay-slider").addEventListener("input", (ev) => {
      stopReplay();
      setReplayCount(Number(ev.target.value));
    });
  }

  function startAutoRefresh() {
    stopAutoRefresh();
    state.autoRefreshTimer = setInterval(() => loadData(true), 15000);
  }
  function stopAutoRefresh() {
    if (state.autoRefreshTimer) clearInterval(state.autoRefreshTimer);
    state.autoRefreshTimer = null;
  }

  wireEvents();
  loadData(false);
  startAutoRefresh();
})();
