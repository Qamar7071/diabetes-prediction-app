/* ============================================================
   Diabetes Risk Screening — front-end logic
   Builds the form, keeps number inputs and sliders in sync,
   and re-runs the prediction (debounced) whenever a value changes.
   ============================================================ */

// Feature config: label, unit, helper text, slider range, group, and an
// optional reference-range classifier that returns [text, level] or null.
const FEATURES = [
  { key: "Glucose", label: "Glucose", unit: "mg/dL", help: "Plasma glucose, 2 h after oral glucose test",
    min: 0, max: 250, step: 1, group: "Clinical readings",
    status: (v) => v === 0 ? null : v < 140 ? ["Normal", "ok"] : v < 200 ? ["Prediabetes range", "warn"] : ["Diabetes range", "bad"] },
  { key: "Insulin", label: "Insulin", unit: "µU/mL", help: "2-hour serum insulin",
    min: 0, max: 900, step: 1, group: "Clinical readings" },
  { key: "BloodPressure", label: "Blood pressure", unit: "mm Hg", help: "Diastolic (lower number)",
    min: 0, max: 140, step: 1, group: "Clinical readings",
    status: (v) => v === 0 ? null : v < 80 ? ["Normal", "ok"] : v < 90 ? ["Elevated", "warn"] : ["High", "bad"] },
  { key: "BMI", label: "BMI", unit: "kg/m²", help: "Body mass index",
    min: 0, max: 70, step: 0.1, group: "Clinical readings",
    status: (v) => v === 0 ? null : v < 18.5 ? ["Underweight", "warn"] : v < 25 ? ["Healthy", "ok"] : v < 30 ? ["Overweight", "warn"] : ["Obese", "bad"] },

  { key: "SkinThickness", label: "Skin thickness", unit: "mm", help: "Triceps skin fold",
    min: 0, max: 100, step: 1, group: "Body & history" },
  { key: "Age", label: "Age", unit: "years", help: "Age in years",
    min: 1, max: 100, step: 1, group: "Body & history" },
  { key: "Pregnancies", label: "Pregnancies", unit: "count", help: "Number of times pregnant",
    min: 0, max: 17, step: 1, group: "Body & history" },
  { key: "DiabetesPedigreeFunction", label: "Pedigree function", unit: "score", help: "Family-history likelihood score",
    min: 0, max: 2.5, step: 0.001, group: "Body & history" },
];

const GROUP_ORDER = ["Clinical readings", "Body & history"];

const SHORT_NAMES = {
  DiabetesPedigreeFunction: "Pedigree",
  BloodPressure: "Blood pressure",
  SkinThickness: "Skin thickness",
};

// Dataset medians, used if /api/info is unavailable
const FALLBACK_MEDIANS = {
  Glucose: 117, Insulin: 125, BloodPressure: 72, BMI: 32.3,
  SkinThickness: 29, Age: 29, Pregnancies: 3, DiabetesPedigreeFunction: 0.3725,
};

const PRESETS = {
  healthy: { Glucose: 95, Insulin: 80, BloodPressure: 70, BMI: 23.4,
             SkinThickness: 20, Age: 26, Pregnancies: 1, DiabetesPedigreeFunction: 0.25 },
  risk:    { Glucose: 168, Insulin: 190, BloodPressure: 88, BMI: 43.1,
             SkinThickness: 42, Age: 51, Pregnancies: 8, DiabetesPedigreeFunction: 0.887 },
};

const RISK_COLORS = {
  Low:      ["var(--low)",  "var(--low-bg)",  "var(--low-ink)"],
  Moderate: ["var(--mod)",  "var(--mod-bg)",  "var(--mod-ink)"],
  High:     ["var(--high)", "var(--high-bg)", "var(--high-ink)"],
};

const els = {};
let medians = { ...FALLBACK_MEDIANS };
let importances = null;
let debounceTimer = null;
let requestSeq = 0;
let shownPct = 0;

document.addEventListener("DOMContentLoaded", () => {
  buildForm();
  cache();
  wire();
  loadInfo();
});

function cache() {
  const id = (x) => document.getElementById(x);
  Object.assign(els, {
    error: id("formError"),
    card: id("resultCard"),
    gaugeValue: id("gaugeValue"),
    gaugeNeedle: id("gaugeNeedle"),
    pct: id("gaugePct"),
    pill: id("verdictPill"),
    text: id("verdictText"),
    badgeModel: id("badgeModel"),
    badgeAcc: id("badgeAcc"),
    heroSamples: id("heroSamples"),
    drivers: id("drivers"),
    modelsBody: document.querySelector("#models tbody"),
    mini: id("miniResult"),
    miniPct: id("miniPct"),
    miniLabel: id("miniLabel"),
  });
}

// ---------- Build the grouped form ----------
function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function buildForm() {
  const container = document.getElementById("formGroups");
  GROUP_ORDER.forEach((group) => {
    const groupEl = el("div", { class: "field-group" });
    groupEl.appendChild(el("p", { class: "group-title" }, group));
    const fieldsEl = el("div", { class: "fields" });

    FEATURES.filter((f) => f.group === group).forEach((f) => {
      const field = el("div", { class: "field" });

      const label = el("label", { for: f.key });
      label.appendChild(document.createTextNode(f.label));
      label.appendChild(el("span", { class: "status", id: `${f.key}-status` }));
      field.appendChild(label);
      field.appendChild(el("span", { class: "helper" }, f.help));

      const wrap = el("div", { class: "input-wrap" });
      wrap.appendChild(el("input", {
        type: "number", id: f.key, name: f.key, min: f.min, step: f.step,
        inputmode: "decimal", placeholder: "0", "aria-describedby": `${f.key}-status`,
      }));
      wrap.appendChild(el("span", { class: "unit" }, f.unit));
      field.appendChild(wrap);

      field.appendChild(el("input", {
        type: "range", id: `${f.key}-range`, min: f.min, max: f.max, step: f.step,
        "aria-label": `${f.label} slider`, tabindex: "-1",
      }));

      fieldsEl.appendChild(field);
    });

    groupEl.appendChild(fieldsEl);
    container.appendChild(groupEl);
  });
}

function wire() {
  FEATURES.forEach((f) => {
    const num = document.getElementById(f.key);
    const range = document.getElementById(`${f.key}-range`);
    num.addEventListener("input", () => { syncRange(f); onChange(); });
    range.addEventListener("input", () => {
      num.value = range.value;
      syncRange(f);
      onChange();
    });
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => { fill(PRESETS[btn.dataset.preset]); predictNow(); });
  });
  document.getElementById("resetBtn").addEventListener("click", () => { fill(medians); predictNow(); });
}

function syncRange(f) {
  const num = document.getElementById(f.key);
  const range = document.getElementById(`${f.key}-range`);
  const v = parseFloat(num.value);
  if (!Number.isNaN(v)) range.value = Math.min(f.max, Math.max(f.min, v));
  const fill = ((range.value - f.min) / (f.max - f.min)) * 100;
  range.style.setProperty("--fill", `${fill}%`);
  updateStatus(f, v);
}

function updateStatus(f, v) {
  const chip = document.getElementById(`${f.key}-status`);
  const res = f.status && !Number.isNaN(v) ? f.status(v) : null;
  chip.textContent = res ? res[0] : "";
  chip.className = res ? `status ${res[1]}` : "status";
}

function fill(values) {
  FEATURES.forEach((f) => {
    if (values[f.key] === undefined) return;
    document.getElementById(f.key).value = values[f.key];
    syncRange(f);
  });
  els.error.textContent = "";
}

// ---------- Model metadata ----------
async function loadInfo() {
  try {
    const res = await fetch("/api/info");
    if (!res.ok) throw new Error("info unavailable");
    const meta = await res.json();

    medians = meta.feature_medians || medians;
    importances = meta.feature_importances || null;

    const best = meta.best_model;
    const acc = meta.metrics?.[best]?.accuracy;
    els.badgeModel.textContent = best;
    els.badgeAcc.textContent = acc ? `${acc}% acc.` : "";
    if (meta.n_samples) els.heroSamples.textContent = meta.n_samples;

    renderModels(meta.metrics || {}, best);
  } catch (e) {
    els.badgeModel.textContent = "Model ready";
  }
  fill(medians);
  renderDrivers();
  predictNow();
}

function renderModels(metrics, best) {
  els.modelsBody.replaceChildren();
  Object.entries(metrics)
    .sort((a, b) => b[1].accuracy - a[1].accuracy)
    .forEach(([name, m]) => {
      const tr = el("tr", name === best ? { class: "best" } : {});
      tr.appendChild(el("td", {}, name));
      tr.appendChild(el("td", {}, `${m.accuracy.toFixed(1)}%`));
      tr.appendChild(el("td", {}, `${m.cv_mean.toFixed(1)} ± ${m.cv_std.toFixed(1)}`));
      els.modelsBody.appendChild(tr);
    });
}

function renderDrivers() {
  const card = els.drivers.closest(".card");
  if (!importances) { card.hidden = true; return; }

  const entries = Object.entries(importances).sort((a, b) => b[1] - a[1]);
  const max = entries[0][1];
  els.drivers.replaceChildren();
  entries.forEach(([key, w]) => {
    const li = el("li", { "data-key": key });
    li.appendChild(el("span", {}, SHORT_NAMES[key] || key));
    const bar = el("span", { class: "bar" });
    const fillBar = el("i");
    fillBar.style.width = `${(w / max) * 100}%`;
    bar.appendChild(fillBar);
    li.appendChild(bar);
    li.appendChild(el("span", { class: "val" }, `${Math.round(w * 100)}%`));
    els.drivers.appendChild(li);
  });
  highlightDrivers();
}

function highlightDrivers() {
  els.drivers.querySelectorAll("li").forEach((li) => {
    const key = li.dataset.key;
    const v = parseFloat(document.getElementById(key)?.value);
    li.classList.toggle("above", !Number.isNaN(v) && v > medians[key]);
  });
}

// ---------- Prediction ----------
function onChange() {
  highlightDrivers();
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(predict, 250);
}

function predictNow() {
  clearTimeout(debounceTimer);
  highlightDrivers();
  predict();
}

async function predict() {
  els.error.textContent = "";

  const payload = {};
  for (const f of FEATURES) {
    const raw = document.getElementById(f.key).value.trim();
    if (raw === "") {
      els.error.textContent = `Enter a value for ${f.label} to update the estimate.`;
      return;
    }
    payload[f.key] = raw;
  }

  const seq = ++requestSeq;
  els.card.classList.add("is-loading");
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (seq !== requestSeq) return; // a newer request superseded this one
    if (!res.ok) {
      els.error.textContent = data.error || "Something went wrong.";
      return;
    }
    showResult(data);
  } catch (e) {
    if (seq === requestSeq) {
      els.error.textContent = "Could not reach the server. Is app.py running?";
    }
  } finally {
    if (seq === requestSeq) els.card.classList.remove("is-loading");
  }
}

function showResult(data) {
  const [color, bg, ink] = RISK_COLORS[data.risk] || ["var(--muted)", "#EEF2F1", "var(--muted)"];
  const root = document.documentElement.style;
  root.setProperty("--signal", color);
  root.setProperty("--signal-bg", bg);
  root.setProperty("--signal-ink", ink);

  const frac = Math.max(0, Math.min(1, data.probability / 100));
  els.gaugeValue.style.strokeDashoffset = 100 * (1 - frac);
  els.gaugeNeedle.style.transform = `rotate(${-90 + frac * 180}deg)`;
  animatePct(data.probability);

  els.pill.textContent = `${data.risk} risk`;
  els.text.textContent = data.prediction === 1
    ? `${data.model} predicts diabetes is likely.`
    : `${data.model} predicts diabetes is unlikely.`;

  els.mini.dataset.risk = data.risk;
  els.miniPct.textContent = data.probability.toFixed(1);
  els.miniLabel.textContent = `${data.risk} risk`;
}

function animatePct(target) {
  const from = shownPct;
  shownPct = target;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    els.pct.textContent = target.toFixed(1);
    return;
  }
  const start = performance.now();
  const dur = 700;
  function tick(now) {
    const t = Math.min(1, (now - start) / dur);
    const eased = 1 - Math.pow(1 - t, 3);
    els.pct.textContent = (from + (target - from) * eased).toFixed(1);
    if (t < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
