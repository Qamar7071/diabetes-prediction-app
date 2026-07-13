/* ============================================================
   Diabetes Risk Screening — front-end logic
   ============================================================ */

// Feature config: label, unit, helper text, input constraints, group
const FEATURES = [
  { key: "Glucose",       label: "Glucose",        unit: "mg/dL",   help: "Plasma glucose",        min: 0, max: 300, step: 1,     group: "Blood work" },
  { key: "Insulin",       label: "Insulin",        unit: "mu U/ml", help: "2-hour serum insulin",  min: 0, max: 900, step: 1,     group: "Blood work" },
  { key: "BloodPressure", label: "Blood pressure", unit: "mm Hg",   help: "Diastolic",             min: 0, max: 200, step: 1,     group: "Blood work" },

  { key: "BMI",           label: "BMI",            unit: "kg/m²",   help: "Body mass index",       min: 0, max: 70,  step: 0.1,   group: "Body & profile" },
  { key: "SkinThickness", label: "Skin thickness", unit: "mm",      help: "Triceps skin fold",     min: 0, max: 100, step: 1,     group: "Body & profile" },
  { key: "Age",           label: "Age",            unit: "years",   help: "In years",              min: 1, max: 120, step: 1,     group: "Body & profile" },
  { key: "Pregnancies",   label: "Pregnancies",    unit: "count",   help: "Times pregnant",        min: 0, max: 20,  step: 1,     group: "Body & profile" },

  { key: "DiabetesPedigreeFunction", label: "Pedigree function", unit: "score", help: "Family history likelihood", min: 0, max: 3, step: 0.001, group: "Family history" },
];

const GROUP_ORDER = ["Blood work", "Body & profile", "Family history"];

// Sensible fallback defaults (dataset medians) if /api/info is unavailable
const FALLBACK = {
  Glucose: 117, Insulin: 125, BloodPressure: 72, BMI: 32,
  SkinThickness: 29, Age: 29, Pregnancies: 3, DiabetesPedigreeFunction: 0.372,
};

// A clearly higher-risk example for the "Load sample" button
const SAMPLE = {
  Glucose: 168, Insulin: 190, BloodPressure: 88, BMI: 43.1,
  SkinThickness: 42, Age: 51, Pregnancies: 8, DiabetesPedigreeFunction: 0.887,
};

const els = {};

document.addEventListener("DOMContentLoaded", () => {
  buildForm();
  cache();
  wire();
  loadInfo();
});

function cache() {
  els.error      = document.getElementById("formError");
  els.gaugeValue = document.getElementById("gaugeValue");
  els.gaugeNeedle = document.getElementById("gaugeNeedle");
  els.gaugePct   = document.getElementById("gaugePct");
  els.verdictLbl = document.getElementById("verdictLabel");
  els.verdictRisk = document.getElementById("verdictRisk");
  els.badgeModel = document.getElementById("badgeModel");
  els.badgeAcc   = document.getElementById("badgeAcc");
  els.footModel  = document.getElementById("footModel");
}

// ---- Build the grouped form ----
function buildForm() {
  const container = document.getElementById("formGroups");
  GROUP_ORDER.forEach((group) => {
    const feats = FEATURES.filter((f) => f.group === group);
    const groupEl = document.createElement("div");
    groupEl.className = "field-group";
    groupEl.innerHTML = `<p class="group-title">${group}</p>`;

    const fieldsEl = document.createElement("div");
    fieldsEl.className = "fields";

    feats.forEach((f) => {
      const field = document.createElement("div");
      field.className = "field";
      field.innerHTML = `
        <label for="${f.key}">${f.label}
          <span class="helper">— ${f.help}</span>
        </label>
        <div class="input-wrap">
          <input type="number" id="${f.key}" name="${f.key}"
                 min="${f.min}" max="${f.max}" step="${f.step}"
                 inputmode="decimal" placeholder="0" />
          <span class="unit">${f.unit}</span>
        </div>`;
      fieldsEl.appendChild(field);
    });

    groupEl.appendChild(fieldsEl);
    container.appendChild(groupEl);
  });
}

function wire() {
  document.getElementById("assessBtn").addEventListener("click", assess);
  document.getElementById("sampleBtn").addEventListener("click", () => fill(SAMPLE));
  document.getElementById("resetBtn").addEventListener("click", resetForm);

  // Enter key on any field triggers assessment
  document.querySelectorAll(".field input").forEach((inp) => {
    inp.addEventListener("keydown", (e) => { if (e.key === "Enter") assess(); });
  });
}

function fill(values) {
  Object.entries(values).forEach(([k, v]) => {
    const el = document.getElementById(k);
    if (el) el.value = v;
  });
  els.error.textContent = "";
}

function resetForm() {
  FEATURES.forEach((f) => { document.getElementById(f.key).value = ""; });
  els.error.textContent = "";
  setGauge(null);
}

// ---- Load model metadata (defaults, badge, model name) ----
async function loadInfo() {
  try {
    const res = await fetch("/api/info");
    if (!res.ok) throw new Error("info unavailable");
    const meta = await res.json();

    // Prefill defaults from dataset medians
    fill(meta.feature_medians || FALLBACK);

    const best = meta.best_model;
    const acc = meta.metrics?.[best]?.accuracy;
    els.badgeModel.textContent = best;
    els.badgeAcc.textContent = acc ? `${acc}% test accuracy` : "";
    els.footModel.textContent = `${meta.n_samples ?? 768} training records`;
  } catch (e) {
    fill(FALLBACK);
    els.badgeModel.textContent = "Model ready";
    els.badgeAcc.textContent = "";
  }
}

// ---- Run prediction ----
async function assess() {
  els.error.textContent = "";

  const payload = {};
  for (const f of FEATURES) {
    const raw = document.getElementById(f.key).value.trim();
    if (raw === "") {
      els.error.textContent = `Enter a value for ${f.label}.`;
      document.getElementById(f.key).focus();
      return;
    }
    payload[f.key] = raw;
  }

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      els.error.textContent = data.error || "Something went wrong.";
      return;
    }
    showResult(data);
  } catch (e) {
    els.error.textContent = "Could not reach the server. Is app.py running?";
  }
}

// ---- Render result + animate gauge ----
function showResult(data) {
  const p = data.probability; // 0–100
  const color =
    data.risk === "High" ? "var(--high)" :
    data.risk === "Moderate" ? "var(--mod)" : "var(--low)";

  document.documentElement.style.setProperty("--gauge-color", color);
  setGauge(p);

  els.verdictLbl.textContent = data.label;
  els.verdictRisk.textContent =
    `${data.risk} risk band · predicted by ${data.model}`;
}

// ---- Gauge control ----
const ARC_LEN = 377; // ~ π * r (r=120)

function setGauge(pct) {
  if (pct === null) {
    els.gaugeValue.style.strokeDashoffset = ARC_LEN;
    els.gaugeNeedle.style.transform = "rotate(-90deg)";
    els.gaugePct.textContent = "—";
    document.documentElement.style.setProperty("--gauge-color", "var(--muted)");
    els.verdictLbl.textContent = "Awaiting input";
    els.verdictRisk.textContent = "Fill the fields and run an assessment.";
    return;
  }
  const frac = Math.max(0, Math.min(1, pct / 100));
  els.gaugeValue.style.strokeDashoffset = ARC_LEN * (1 - frac);
  els.gaugeNeedle.style.transform = `rotate(${-90 + frac * 180}deg)`;
  countUp(pct);
}

function countUp(target) {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) { els.gaugePct.textContent = target.toFixed(1); return; }
  const start = performance.now();
  const dur = 900;
  function tick(now) {
    const t = Math.min(1, (now - start) / dur);
    const eased = 1 - Math.pow(1 - t, 3);
    els.gaugePct.textContent = (target * eased).toFixed(1);
    if (t < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
