/* ============================================================
   Dataset Lab — tabs, upload, charts, training progress, predict
   ============================================================ */
(() => {
  "use strict";

  // ---------- Tabs ----------
  const tabs = [...document.querySelectorAll('[role="tab"]')];

  function showTab(name, focus) {
    tabs.forEach((t) => {
      const on = t.dataset.tab === name;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
      if (on && focus) t.focus();
    });
    document.querySelectorAll(".hero-copy").forEach((h) => { h.hidden = h.dataset.for !== name; });
    document.body.dataset.tab = name;
    if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
  }

  tabs.forEach((t, i) => {
    t.addEventListener("click", () => showTab(t.dataset.tab));
    t.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      showTab(next.dataset.tab, true);
    });
  });
  showTab(location.hash === "#lab" ? "lab" : "dashboard");

  // ---------- Helpers ----------
  const $ = (id) => document.getElementById(id);

  function el(tag, attrs = {}, text) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v;
      else n.setAttribute(k, v);
    }
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }

  const fmt = (v, digits = 2) => {
    if (v === null || v === undefined || v === "") return "—";
    if (typeof v !== "number") return String(v);
    if (Number.isInteger(v)) return v.toLocaleString();
    const a = Math.abs(v);
    return v.toLocaleString(undefined, { maximumFractionDigits: a >= 100 ? 1 : a >= 1 ? digits : 3 });
  };

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    let data = {};
    try { data = await res.json(); } catch (e) { /* non-JSON error page */ }
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status}).`);
    return data;
  }

  // ---------- Chart setup ----------
  const css = getComputedStyle(document.documentElement);
  const C = {
    s1: css.getPropertyValue("--series-1").trim() || "#257de0",
    s2: css.getPropertyValue("--series-2").trim() || "#f47230",
    s3: css.getPropertyValue("--series-3").trim() || "#00b894",
    neg: "#ec4647", mid: "#efefef", pos: "#257de0",
    ink: "#3A4F4C", muted: "#6B7F7B", grid: "#E9EEEC", surface: "#ffffff",
  };
  const SERIES = [C.s1, C.s2, C.s3];

  const hasChart = typeof window.Chart !== "undefined";
  if (hasChart) {
    Chart.defaults.font.family = '"Inter", system-ui, sans-serif';
    Chart.defaults.font.size = 11.5;
    Chart.defaults.color = C.muted;
    Chart.defaults.borderColor = C.grid;
    Chart.defaults.maintainAspectRatio = false;
    Chart.defaults.animation.duration = 400;
    Chart.defaults.plugins.legend.display = false;
    Object.assign(Chart.defaults.plugins.tooltip, {
      backgroundColor: "#10211F", padding: 10, cornerRadius: 8,
      titleFont: { weight: "600" }, bodyFont: { family: '"IBM Plex Mono", monospace' },
      displayColors: true, boxPadding: 4,
    });
  }

  const charts = {};
  function chart(id, config) {
    if (!hasChart) return null;
    if (charts[id]) charts[id].destroy();
    const canvas = typeof id === "string" ? $(id) : id;
    charts[id] = new Chart(canvas, config);
    return charts[id];
  }
  function destroyCharts(prefix) {
    Object.keys(charts).forEach((k) => {
      if (k.startsWith(prefix)) { charts[k].destroy(); delete charts[k]; }
    });
  }

  const barDefaults = { borderRadius: 4, borderSkipped: "start", borderWidth: 0, maxBarThickness: 46 };
  const axisTicks = { color: C.muted };
  const gridOff = { display: false };

  // Diverging color for a correlation in [-1, 1]
  function mix(a, b, t) {
    const pa = parseInt(a.slice(1), 16), pb = parseInt(b.slice(1), 16);
    const ch = (p, s) => (p >> s) & 255;
    const c = (s) => Math.round(ch(pa, s) + (ch(pb, s) - ch(pa, s)) * t);
    return `rgb(${c(16)}, ${c(8)}, ${c(0)})`;
  }
  const divColor = (v) => mix(C.mid, v >= 0 ? C.pos : C.neg, Math.min(1, Math.abs(v)));
  const seqColor = (t) => mix("#eef4fd", "#1757ac", Math.min(1, Math.max(0, t)));

  // ---------- State ----------
  const state = { profile: null, target: null, zero: new Set(), jobId: null, pollTimer: null,
                  result: null, predictTimer: null, predictSeq: 0, trainedSettings: "" };

  // ---------- 1. Load ----------
  const drop = $("dropzone");
  const fileInput = $("fileInput");

  fileInput.addEventListener("change", () => { if (fileInput.files[0]) upload(fileInput.files[0]); });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => {
    e.preventDefault(); drop.classList.add("drag");
  }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => {
    e.preventDefault(); drop.classList.remove("drag");
  }));
  drop.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0];
    if (f) upload(f);
  });
  $("sampleDataBtn").addEventListener("click", () => load(() => api("/api/lab/sample", { method: "POST" }), "the built-in dataset"));

  function upload(file) {
    if (file.size > 10 * 1024 * 1024) { $("labError").textContent = "The file is larger than the 10 MB limit."; return; }
    const fd = new FormData();
    fd.append("file", file);
    load(() => api("/api/lab/upload", { method: "POST", body: fd }), file.name);
    fileInput.value = "";
  }

  async function load(request, label) {
    $("labError").textContent = "";
    drop.classList.add("busy");
    $("dropHint").textContent = `Reading ${label}…`;
    try {
      const prof = await request();
      onLoaded(prof);
    } catch (e) {
      $("labError").textContent = e.message;
      $("dropHint").textContent = state.profile ? `Loaded: ${state.profile.name}` : "Nothing loaded yet";
    } finally {
      drop.classList.remove("busy");
    }
  }

  function onLoaded(p) {
    stopPolling();
    state.profile = p;
    state.result = null;
    $("dropHint").textContent = `Loaded: ${p.name} · drop another file to replace it`;
    $("datasetInfo").hidden = false;

    renderTiles($("tiles"), [
      ["Rows", fmt(p.rows)], ["Columns", fmt(p.columns)],
      ["Numeric", fmt(p.numeric)], ["Categorical", fmt(p.categorical)],
      ["Missing cells", fmt(p.missing_cells)], ["Duplicate rows", fmt(p.duplicates)],
    ]);

    const sel = $("targetSelect");
    sel.replaceChildren(...p.column_names.map((c) => el("option", { value: c }, c)));
    sel.value = p.suggested_target;
    sel.onchange = () => selectTarget(sel.value);

    renderPreview(p);
    renderProfile(p);

    state.zero = new Set(p.zero_suggest);
    ["labResults", "labPredict"].forEach((id) => { $(id).hidden = true; });
    selectTarget(p.suggested_target);
  }

  function renderTiles(container, items) {
    container.replaceChildren(...items.map(([k, v, isText]) => {
      const t = el("div", { class: "tile" });
      t.appendChild(el("div", { class: "k" }, k));
      t.appendChild(el("div", { class: isText ? "v text" : "v" }, v));
      return t;
    }));
  }

  function renderPreview(p) {
    const t = $("previewTable");
    const head = el("tr");
    p.column_names.forEach((c) => head.appendChild(el("th", {}, c)));
    const thead = el("thead"); thead.appendChild(head);
    const tbody = el("tbody");
    p.preview.forEach((row) => {
      const tr = el("tr");
      row.forEach((v) => {
        const isNum = typeof v === "number";
        tr.appendChild(el("td", { class: v === null ? "null" : isNum ? "" : "txt" }, v === null ? "missing" : (isNum ? fmt(v, 3) : v)));
      });
      tbody.appendChild(tr);
    });
    t.replaceChildren(thead, tbody);
    $("previewNote").textContent = `first ${p.preview.length} of ${fmt(p.rows)} rows`;
  }

  function renderProfile(p) {
    const t = $("profileTable");
    const cols = ["Column", "Type", "Missing", "Zeros", "Unique", "Min", "Median", "Max"];
    const head = el("tr");
    cols.forEach((c) => head.appendChild(el("th", {}, c)));
    const thead = el("thead"); thead.appendChild(head);
    const tbody = el("tbody");
    p.profile.forEach((c) => {
      const tr = el("tr");
      const num = c.type === "numeric";
      tr.appendChild(el("td", { class: "txt" }, c.name));
      tr.appendChild(el("td", { class: "txt" }, c.type));
      tr.appendChild(el("td", { class: c.missing ? "pill-num" : "" }, fmt(c.missing)));
      tr.appendChild(el("td", {}, num ? fmt(c.zeros) : "—"));
      tr.appendChild(el("td", {}, fmt(c.unique)));
      tr.appendChild(el("td", {}, num ? fmt(c.min) : "—"));
      tr.appendChild(el("td", { class: num ? "" : "txt" }, num ? fmt(c.median) : (c.top ?? "—")));
      tr.appendChild(el("td", {}, num ? fmt(c.max) : "—"));
      tbody.appendChild(tr);
    });
    t.replaceChildren(thead, tbody);
  }

  function selectTarget(target) {
    state.target = target;
    const task = state.profile.tasks[target];
    $("taskBadge").textContent = task === "classification" ? "Classification: predict a category" : "Regression: predict a number";
    renderZeroChips();
    explore();
    train();
  }

  // ---------- 2. Explore ----------
  async function explore() {
    const p = state.profile;
    const target = state.target;
    $("labExplore").hidden = false;
    try {
      const e = await api(`/api/lab/${p.dataset_id}/explore?target=${encodeURIComponent(target)}`);
      if (state.profile !== p || state.target !== target) return;
      renderExplore(e);
    } catch (err) {
      $("labError").textContent = err.message;
    }
  }

  function renderExplore(e) {
    $("exploreNote").textContent = e.skipped.length
      ? `Not charted because they look like IDs: ${e.skipped.join(", ")}.` : "";
    // Target distribution
    $("targetChartTitle").textContent = `Target distribution: ${e.target}`;
    if (e.task === "classification") {
      chart("targetChart", {
        type: "bar",
        data: { labels: e.target_counts.map((d) => d.label),
                datasets: [{ label: "Rows", data: e.target_counts.map((d) => d.count), backgroundColor: C.s1, ...barDefaults }] },
        options: { scales: { x: { grid: gridOff, ticks: axisTicks, title: { display: true, text: e.target } },
                             y: { beginAtZero: true, ticks: axisTicks, title: { display: true, text: "Rows" } } } },
      });
    } else {
      const h = e.target_hist;
      chart("targetChart", histConfig(h.edges, [{ name: "Rows", counts: h.counts }], e.target));
    }

    // Correlation with target
    const tc = e.target_corr || [];
    $("targetCorrFig").hidden = tc.length === 0;
    $("targetCorrNote").textContent = e.target_corr_note ? `(${e.target_corr_note})` : "";
    if (tc.length) {
      const lim = Math.max(0.1, ...tc.map((d) => Math.abs(d.r)));
      chart("targetCorrChart", {
        type: "bar",
        data: { labels: tc.map((d) => d.column),
                datasets: [{ label: "Correlation", data: tc.map((d) => d.r),
                             backgroundColor: tc.map((d) => (d.r >= 0 ? C.pos : C.neg)), ...barDefaults, borderSkipped: false }] },
        options: {
          indexAxis: "y",
          scales: { x: { min: -Math.ceil(lim * 10) / 10, max: Math.ceil(lim * 10) / 10, ticks: axisTicks,
                         title: { display: true, text: "Pearson r (blue: rises with target, red: falls)" } },
                    y: { grid: gridOff, ticks: { color: C.ink } } },
          plugins: { tooltip: { callbacks: { label: (ctx) => ` r = ${ctx.parsed.x.toFixed(3)}` } } },
        },
      });
    }

    // Heatmap
    const hm = $("heatmap");
    $("heatmapFig").hidden = !e.corr;
    if (e.corr) {
      const cols = e.corr.columns;
      const thead = el("thead");
      const hr = el("tr"); hr.appendChild(el("th"));
      cols.forEach((c) => hr.appendChild(el("th", { scope: "col" }, c)));
      thead.appendChild(hr);
      const tbody = el("tbody");
      e.corr.matrix.forEach((row, i) => {
        const tr = el("tr");
        tr.appendChild(el("th", { scope: "row" }, cols[i]));
        row.forEach((v, j) => {
          const td = el("td", { title: `${cols[i]} × ${cols[j]}: r = ${v === null ? "n/a" : v.toFixed(3)}` },
                        v === null ? "" : v.toFixed(2));
          if (v !== null) {
            td.style.background = divColor(v);
            td.style.color = Math.abs(v) > 0.55 ? "#fff" : "#3A4F4C";
          }
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
      hm.replaceChildren(thead, tbody);
    }

    // Histograms (small multiples)
    destroyCharts("hist-");
    const legend = $("histLegend");
    legend.replaceChildren(...(e.hist_classes.length
      ? e.hist_classes.map((c, i) => {
          const s = el("span"); const sw = el("i"); sw.style.background = SERIES[i];
          s.appendChild(sw); s.appendChild(document.createTextNode(`${e.target} = ${c}`)); return s;
        })
      : []));
    const grid = $("histGrid");
    grid.replaceChildren();
    e.histograms.forEach((h, i) => {
      const box = el("div", { class: "mini-chart" });
      box.appendChild(el("h4", {}, h.column));
      const zeroNote = h.zeros ? `${fmt(h.zeros)} rows are exactly 0` : "";
      const note = el("p", { class: state.zero.has(h.column) && h.zeros ? "warn-note" : "" }, zeroNote);
      box.appendChild(note);
      const cb = el("div", { class: "chart-box" });
      const cv = el("canvas", { "aria-label": `Histogram of ${h.column}`, role: "img" });
      cb.appendChild(cv); box.appendChild(cb); grid.appendChild(box);
      const cfg = histConfig(h.edges, h.series, h.column, true);
      if (hasChart) { charts[`hist-${i}`] = new Chart(cv, cfg); }
    });

    // Categorical columns
    destroyCharts("cat-");
    $("catSection").hidden = !e.categoricals.length;
    const cg = $("catGrid");
    cg.replaceChildren();
    e.categoricals.forEach((c, i) => {
      const box = el("div", { class: "mini-chart" });
      box.appendChild(el("h4", {}, c.column));
      box.appendChild(el("p", {}, "Most common values"));
      const cb = el("div", { class: "chart-box" });
      const cv = el("canvas", { "aria-label": `Value counts of ${c.column}`, role: "img" });
      cb.appendChild(cv); box.appendChild(cb); cg.appendChild(box);
      if (hasChart) {
        charts[`cat-${i}`] = new Chart(cv, {
          type: "bar",
          data: { labels: c.counts.map((d) => d.label),
                  datasets: [{ label: "Rows", data: c.counts.map((d) => d.count), backgroundColor: C.s1, ...barDefaults, borderSkipped: "start" }] },
          options: { indexAxis: "y", scales: { x: { beginAtZero: true, ticks: { ...axisTicks, maxTicksLimit: 4 } },
                                               y: { grid: gridOff, ticks: { color: C.ink } } } },
        });
      }
    });
  }

  function histConfig(edges, series, xLabel, compact) {
    const labels = edges.slice(0, -1).map((v) => fmt(v));
    return {
      type: "bar",
      data: {
        labels,
        datasets: series.map((s, i) => ({
          label: s.name, data: s.counts, backgroundColor: SERIES[i % SERIES.length],
          borderColor: C.surface, borderWidth: series.length > 1 ? { top: 1 } : 0,
          borderRadius: 2, borderSkipped: "start",
          categoryPercentage: 1, barPercentage: 0.94, stack: "s",
        })),
      },
      options: {
        scales: {
          x: { stacked: true, grid: gridOff, ticks: { ...axisTicks, maxTicksLimit: compact ? 5 : 8, maxRotation: 0 },
               title: { display: !compact, text: xLabel } },
          y: { stacked: true, beginAtZero: true, ticks: { ...axisTicks, maxTicksLimit: compact ? 4 : 6 },
               title: { display: !compact, text: "Rows" } },
        },
        plugins: {
          tooltip: {
            mode: "index", intersect: false,
            callbacks: { title: (items) => {
              const i = items[0].dataIndex;
              return `${xLabel}: ${fmt(edges[i])} to ${fmt(edges[i + 1])}`;
            } },
          },
        },
      },
    };
  }

  // ---------- 3. Train ----------
  function renderZeroChips() {
    const p = state.profile;
    const numeric = p.profile.filter((c) => c.type === "numeric" && c.name !== state.target && c.zeros > 0
                                             && !p.id_like.includes(c.name));
    $("zeroBox").hidden = numeric.length === 0;
    $("zeroChips").replaceChildren(...numeric.map((c) => {
      const b = el("button", { type: "button", class: "zero-chip", "aria-pressed": String(state.zero.has(c.name)) },
                   `${c.name} (${fmt(c.zeros)})`);
      b.addEventListener("click", () => {
        if (state.zero.has(c.name)) state.zero.delete(c.name); else state.zero.add(c.name);
        b.setAttribute("aria-pressed", String(state.zero.has(c.name)));
        $("retrainBtn").hidden = settingsKey() === state.trainedSettings;
      });
      return b;
    }));
    $("retrainBtn").hidden = true;
  }

  $("retrainBtn").addEventListener("click", () => train());

  function settingsKey() {
    return JSON.stringify([state.target, [...state.zero].sort()]);
  }

  async function train() {
    const p = state.profile;
    stopPolling();
    $("labTrain").hidden = false;
    $("retrainBtn").hidden = true;
    state.trainedSettings = settingsKey();
    $("progressText").textContent = "Starting…";
    $("progressBar").style.width = "0%";
    $("pipeline").replaceChildren();
    try {
      const numericZero = [...state.zero].filter((c) => c !== state.target);
      const { job_id } = await api(`/api/lab/${p.dataset_id}/train`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target: state.target, zero_missing: numericZero }),
      });
      state.jobId = job_id;
      poll(job_id);
    } catch (e) {
      $("progressText").textContent = e.message;
    }
  }

  function stopPolling() {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
    state.jobId = null;
  }

  async function poll(jobId) {
    if (state.jobId !== jobId) return;
    try {
      const job = await api(`/api/lab/jobs/${jobId}`);
      if (state.jobId !== jobId) return;
      renderPipeline(job);
      if (job.status === "running") {
        state.pollTimer = setTimeout(() => poll(jobId), 300);
      } else if (job.status === "done") {
        onTrained(job.result);
      }
    } catch (e) {
      $("progressText").textContent = e.message;
    }
  }

  const ICON = { pending: "", running: "", done: "✓", error: "!" };
  const openSteps = new Set();

  function renderPipeline(job) {
    const done = job.steps.filter((s) => s.status === "done").length;
    $("progressBar").style.width = `${(done / job.steps.length) * 100}%`;
    const running = job.steps.find((s) => s.status === "running");
    $("progressText").textContent =
      job.status === "error" ? job.error
      : job.status === "done" ? `Finished in ${job.elapsed}s. ${job.result.best_model} was selected.`
      : `${running ? running.name : "Working"}… (${done} of ${job.steps.length} steps done)`;

    const ol = $("pipeline");
    ol.replaceChildren(...job.steps.map((s) => {
      const li = el("li", { class: s.status });
      li.appendChild(el("span", { class: "icon", "aria-hidden": "true" }, ICON[s.status]));
      const det = el("details");
      if (openSteps.has(s.key)) det.open = true;
      det.addEventListener("toggle", () => { if (det.open) openSteps.add(s.key); else openSteps.delete(s.key); });
      const sum = el("summary");
      sum.appendChild(el("span", { class: "s-name" }, s.name));
      if (s.seconds !== null && s.status === "done") sum.appendChild(el("span", { class: "s-time" }, `${s.seconds}s`));
      const body = stepDetail(s);
      if (body) sum.appendChild(el("span", { class: "s-more" }));
      sum.appendChild(el("span", { class: "s-summary" },
        s.status === "pending" ? "Waiting" : s.status === "running" ? "Running…" : s.summary));
      det.appendChild(sum);
      if (body) { const wrap = el("div", { class: "s-detail" }); wrap.appendChild(body); det.appendChild(wrap); }
      else sum.style.cursor = "default";
      li.appendChild(det);
      return li;
    }));
  }

  function table(headers, rows) {
    const t = el("table", { class: "data-table" });
    const thead = el("thead"); const tr = el("tr");
    headers.forEach((h) => tr.appendChild(el("th", {}, h)));
    thead.appendChild(tr);
    const tbody = el("tbody");
    rows.forEach((r) => {
      const row = el("tr");
      r.forEach((v, i) => row.appendChild(el("td", { class: i === 0 || typeof v !== "number" ? "txt" : "" },
                                               typeof v === "number" ? fmt(v, 3) : v)));
      tbody.appendChild(row);
    });
    t.append(thead, tbody);
    const wrap = el("div", { class: "table-scroll" }); wrap.appendChild(t);
    return wrap;
  }

  function stepDetail(s) {
    const d = s.detail;
    if (!d || s.status !== "done") return null;
    switch (s.key) {
      case "target":
        if (d.classes) return table(["Class", "Rows"], d.classes.map((c) => [c.label, c.count]));
        return null;
      case "drop": {
        if (!d.dropped.length) return null;
        const ul = el("ul");
        d.dropped.forEach((x) => ul.appendChild(el("li", {}, `${x.column}: ${x.reason}`)));
        return ul;
      }
      case "zeros":
        return d.columns.length ? table(["Column", "Zeros marked missing"], d.columns.map((c) => [c.column, c.count])) : null;
      case "split":
        return table(["Set", "Rows"], [["Train", d.train], ["Test", d.test]]);
      case "impute":
        return d.columns.length ? table(["Column", "Missing", "Filled with", "Strategy"],
          d.columns.map((c) => [c.column, c.missing, c.filled_with, c.strategy])) : null;
      case "encode":
        return d.columns.length ? table(["Column", "Categories", "Examples"],
          d.columns.map((c) => [c.column, c.categories, c.examples.join(", ")])) : null;
      case "scale":
        return d.columns.length ? table(["Column", "Mean (subtracted)", "Std. dev. (divided by)"],
          d.columns.map((c) => [c.column, c.mean, c.std])) : null;
      default:
        if (s.key.startsWith("model_") && d.metrics) {
          const m = d.metrics;
          const rows = "accuracy" in m
            ? [["Test accuracy", `${m.accuracy}%`], ["Test F1 (macro)", `${m.f1}%`],
               [`${d.folds}-fold CV accuracy`, m.cv_mean === null ? "—" : `${m.cv_mean}% ± ${m.cv_std}`]]
            : [["Test R²", m.r2], ["Test MAE", m.mae], ["Test RMSE", m.rmse],
               [`${d.folds}-fold CV R²`, m.cv_mean === null ? "—" : `${fmt(m.cv_mean, 3)} ± ${fmt(m.cv_std, 3)}`]];
          return table(["Metric", "Value"], rows);
        }
        return null;
    }
  }

  // ---------- 4. Results ----------
  function onTrained(res) {
    state.result = res;
    $("labResults").hidden = false;
    const cls = res.task === "classification";
    const best = res.models.find((m) => m.name === res.best_model);
    $("resultsNote").textContent =
      `Trained on ${fmt(res.train_rows)} rows and tested on ${fmt(res.test_rows)} rows the models never saw. ` +
      `The best model is chosen by its ${res.selection}.`;

    renderTiles($("resultTiles"), cls
      ? [["Best model", res.best_model, true], ["Test accuracy", `${best.accuracy}%`],
         ["CV accuracy", best.cv_mean === null ? "—" : `${best.cv_mean}%`], ["F1 (macro)", `${best.f1}%`]]
      : [["Best model", res.best_model, true], ["Test R²", fmt(best.r2, 3)],
         ["Test MAE", fmt(best.mae)], ["Test RMSE", fmt(best.rmse)]]);

    // Model comparison: two measures on the same scale
    const names = res.models.map((m) => m.name);
    $("modelChartTitle").textContent = cls ? "Models compared (accuracy, %)" : "Models compared (R²)";
    const testVals = res.models.map((m) => (cls ? m.accuracy : m.r2));
    const cvVals = res.models.map((m) => m.cv_mean);
    const minR2 = cls ? 0 : Math.min(0, ...testVals, ...cvVals.filter((v) => v !== null));
    chart("modelChart", {
      type: "bar",
      data: { labels: names, datasets: [
        { label: "Test set", data: testVals, backgroundColor: C.s1, ...barDefaults },
        { label: "Cross-validation", data: cvVals, backgroundColor: C.s2, ...barDefaults },
      ] },
      options: {
        plugins: { legend: { display: true, position: "top", align: "start",
                             labels: { boxWidth: 10, boxHeight: 10, useBorderRadius: true, borderRadius: 3, color: C.ink } },
                   tooltip: { callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${cls ? ctx.parsed.y + "%" : fmt(ctx.parsed.y, 3)}` } } },
        scales: { x: { grid: gridOff, ticks: { color: C.ink } },
                  y: { min: minR2, max: cls ? 100 : 1, ticks: axisTicks } },
      },
    });

    const imp = res.importances.slice(0, 12);
    chart("importanceChart", {
      type: "bar",
      data: { labels: imp.map((d) => d.column),
              datasets: [{ label: "Share of importance", data: imp.map((d) => +(d.importance * 100).toFixed(1)), backgroundColor: C.s1, ...barDefaults }] },
      options: { indexAxis: "y",
                 scales: { x: { beginAtZero: true, ticks: { ...axisTicks, callback: (v) => `${v}%` } },
                           y: { grid: gridOff, ticks: { color: C.ink } } },
                 plugins: { tooltip: { callbacks: { label: (ctx) => ` ${ctx.parsed.x}% of total importance` } } } },
    });

    $("confusionFig").hidden = !cls;
    $("scatterFig").hidden = cls;
    if (cls) renderConfusion(res.classes, res.confusion);
    else renderScatter(res.scatter);

    renderPredictForm(res);
  }

  function renderConfusion(classes, m) {
    const max = Math.max(1, ...m.flat());
    const t = $("confusion");
    const thead = el("thead");
    const r1 = el("tr"); r1.appendChild(el("th")); r1.appendChild(el("th", { class: "axis", colspan: classes.length }, "Predicted"));
    const r2 = el("tr"); r2.appendChild(el("th", { class: "axis" }, "Actual"));
    classes.forEach((c) => r2.appendChild(el("th", { scope: "col" }, c)));
    thead.append(r1, r2);
    const tbody = el("tbody");
    m.forEach((row, i) => {
      const tr = el("tr");
      tr.appendChild(el("th", { scope: "row" }, classes[i]));
      const total = row.reduce((a, b) => a + b, 0) || 1;
      row.forEach((v, j) => {
        const td = el("td", { title: `Actual ${classes[i]}, predicted ${classes[j]}: ${v} rows (${((v / total) * 100).toFixed(1)}% of actual ${classes[i]})` }, String(v));
        const t01 = v / max;
        td.style.background = seqColor(t01);
        td.style.color = t01 > 0.5 ? "#fff" : "#10211F";
        if (i === j) td.style.boxShadow = "inset 0 0 0 2px #10211F";
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    t.replaceChildren(thead, tbody);
  }

  function renderScatter(points) {
    const vals = points.flatMap((p) => [p.actual, p.predicted]);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    chart("scatterChart", {
      type: "scatter",
      data: { datasets: [
        { label: "Test row", data: points.map((p) => ({ x: p.actual, y: p.predicted })),
          backgroundColor: "rgba(37,125,224,.55)", borderColor: C.surface, borderWidth: 1, pointRadius: 4, pointHoverRadius: 6 },
        { type: "line", label: "Perfect prediction", data: [{ x: lo, y: lo }, { x: hi, y: hi }],
          borderColor: C.muted, borderDash: [4, 4], borderWidth: 1.5, pointRadius: 0, pointHitRadius: 0 },
      ] },
      options: {
        scales: { x: { title: { display: true, text: `Actual ${state.result.target}` }, ticks: axisTicks },
                  y: { title: { display: true, text: `Predicted ${state.result.target}` }, ticks: axisTicks } },
        plugins: { tooltip: { filter: (item) => item.datasetIndex === 0,
                              callbacks: { label: (ctx) => ` actual ${fmt(ctx.parsed.x)}, predicted ${fmt(ctx.parsed.y)}` } } },
      },
    });
  }

  // ---------- 5. Predict ----------
  function renderPredictForm(res) {
    $("labPredict").hidden = false;
    const box = $("labFields");
    box.replaceChildren();
    res.schema.forEach((f, i) => {
      const id = `lab-f-${i}`;
      const wrap = el("div");
      wrap.appendChild(el("label", { for: id }, f.name));
      let input;
      if (f.type === "numeric") {
        input = el("input", { type: "number", id, step: f.integer ? "1" : "any", inputmode: "decimal" });
        input.value = f.default ?? "";
        wrap.appendChild(input);
        wrap.appendChild(el("span", { class: "hint" }, `range ${fmt(f.min)} to ${fmt(f.max)}${f.zero_missing ? " · 0 = missing" : ""}`));
      } else {
        input = el("select", { id });
        f.options.forEach((o) => input.appendChild(el("option", { value: o }, o)));
        input.value = f.default;
        wrap.appendChild(input);
      }
      input.dataset.col = f.name;
      input.addEventListener("input", schedulePredict);
      input.addEventListener("change", schedulePredict);
      box.appendChild(wrap);
    });
    $("labResult").replaceChildren();
    predictNow();
  }

  function schedulePredict() {
    clearTimeout(state.predictTimer);
    state.predictTimer = setTimeout(predictNow, 250);
  }

  async function predictNow() {
    const p = state.profile;
    const res = state.result;
    if (!p || !res) return;
    const values = {};
    $("labFields").querySelectorAll("[data-col]").forEach((inp) => { values[inp.dataset.col] = inp.value; });
    const seq = ++state.predictSeq;
    $("predictError").textContent = "";
    $("labResult").classList.add("loading");
    try {
      const out = await api(`/api/lab/${p.dataset_id}/predict`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ values }),
      });
      if (seq !== state.predictSeq) return;
      renderPrediction(out);
    } catch (e) {
      if (seq === state.predictSeq) $("predictError").textContent = e.message;
    } finally {
      if (seq === state.predictSeq) $("labResult").classList.remove("loading");
    }
  }

  function renderPrediction(out) {
    const box = $("labResult");
    const nodes = [el("p", { class: "k" }, `Predicted ${out.target}`)];
    if (out.task === "classification") {
      nodes.push(el("p", { class: "big" }, out.label));
      nodes.push(el("p", { class: "sub2" }, `${out.confidence}% confident · ${out.model}`));
      const ul = el("ul", { class: "probs" });
      out.probabilities.slice(0, 6).forEach((pr) => {
        const li = el("li");
        li.appendChild(el("span", { title: pr.label }, pr.label));
        const bar = el("span", { class: "bar" }); const i = el("i"); i.style.width = `${pr.p}%`; bar.appendChild(i);
        li.appendChild(bar);
        li.appendChild(el("span", { class: "p" }, `${pr.p}%`));
        ul.appendChild(li);
      });
      nodes.push(ul);
    } else {
      nodes.push(el("p", { class: "big" }, fmt(out.value)));
      const best = state.result.models.find((m) => m.name === state.result.best_model);
      nodes.push(el("p", { class: "sub2" }, `${out.model} · typical error ±${fmt(best.mae)} (test MAE)`));
    }
    box.replaceChildren(...nodes);
  }
})();
