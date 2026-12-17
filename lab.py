"""
lab.py
------------------------------------------------------------------
Dataset Lab: upload any CSV, explore it, and let the app pick the
task (classification or regression), preprocess the data, train three
models, keep the best one, and serve predictions from it.

Everything here is kept in memory for the life of the server process,
so an uploaded dataset and its model disappear when app.py restarts.
------------------------------------------------------------------
"""

import io
import math
import threading
import time
import uuid

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------
# Limits and heuristics
# ----------------------------------------------------------------------
MAX_COLUMNS = 60            # wider files are rejected
MAX_TRAIN_ROWS = 20000      # larger files are sampled down before training
MAX_DATASETS = 10           # oldest uploads are evicted past this
MAX_CLASSES = 20            # more distinct target values -> regression or rejected
MAX_CATEGORIES = 50         # categorical columns with more levels are dropped
MAX_MISSING_SHARE = 0.6     # columns missing more than this are dropped
HIST_BINS = 20

NA_VALUES = ["?", "NA", "N/A", "na", "n/a", "", "null", "NULL", "None", "nan", "NaN", "-"]

# Column names where a 0 cannot be a real measurement (Pima-style data)
ZERO_INVALID_HINTS = {"glucose", "bloodpressure", "skinthickness", "insulin", "bmi"}
TARGET_HINTS = ["outcome", "target", "label", "class", "diagnosis", "result", "y"]
ID_HINTS = {"id", "index", "unnamed: 0", "row", "rowid", "row_id"}

DATASETS = {}
JOBS = {}
_lock = threading.Lock()


class LabError(ValueError):
    """An error whose message is safe to show to the user."""


# ----------------------------------------------------------------------
# JSON helpers
# ----------------------------------------------------------------------
def clean(obj):
    """Make numpy / NaN values JSON-safe (NaN and inf become null)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, np.bool_):
        return bool(obj)
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def r(x, n=4):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, n)


# ----------------------------------------------------------------------
# Loading and profiling
# ----------------------------------------------------------------------
def read_csv(raw: bytes) -> pd.DataFrame:
    if not raw:
        raise LabError("The file is empty.")
    try:
        df = pd.read_csv(io.BytesIO(raw), na_values=NA_VALUES, skipinitialspace=True)
        if df.shape[1] == 1 and b";" in raw[:2000]:
            df = pd.read_csv(io.BytesIO(raw), sep=";", na_values=NA_VALUES, skipinitialspace=True)
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw), na_values=NA_VALUES, skipinitialspace=True, encoding="latin-1")
    except Exception as exc:  # pandas raises many parser error types
        raise LabError(f"Could not read this file as CSV ({exc.__class__.__name__}).") from exc

    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if df.shape[1] < 2:
        raise LabError("The dataset needs at least two columns (features and a target).")
    if df.shape[1] > MAX_COLUMNS:
        raise LabError(f"The dataset has {df.shape[1]} columns; the limit is {MAX_COLUMNS}.")
    if len(df) < 20:
        raise LabError("The dataset needs at least 20 rows to train a model.")
    if len(set(df.columns)) != len(df.columns):
        raise LabError("Column names must be unique.")
    return df


def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def detect_task(s: pd.Series) -> str:
    s = s.dropna()
    if not is_numeric(s):
        return "classification"
    uniq = s.nunique()
    if uniq <= 10 and np.allclose(s, np.round(s)):
        return "classification"
    return "regression"


def suggest_target(df: pd.DataFrame) -> str:
    lower = {c.lower(): c for c in df.columns}
    for hint in TARGET_HINTS:
        if hint in lower:
            return lower[hint]
    return df.columns[-1]


def is_id_like(name: str, s: pd.Series) -> bool:
    n = len(s)
    if name.lower() in ID_HINTS or name.lower().endswith("_id"):
        return True
    if n < 20:
        return False
    uniq = s.nunique(dropna=True)
    if not is_numeric(s):
        return uniq > 0.95 * n
    if pd.api.types.is_integer_dtype(s) and uniq == n and s.is_monotonic_increasing:
        return True
    return False


def column_profile(df: pd.DataFrame) -> list:
    out = []
    for c in df.columns:
        s = df[c]
        num = is_numeric(s)
        info = {
            "name": c,
            "type": "numeric" if num else "categorical",
            "missing": int(s.isna().sum()),
            "unique": int(s.nunique(dropna=True)),
        }
        if num:
            info.update(
                zeros=int((s == 0).sum()),
                min=r(s.min()), max=r(s.max()), mean=r(s.mean()), median=r(s.median()),
            )
        else:
            top = s.value_counts().head(1)
            info["top"] = str(top.index[0]) if len(top) else None
        out.append(info)
    return out


def preview_rows(df: pd.DataFrame, n=8) -> list:
    rows = []
    for _, row in df.head(n).iterrows():
        rows.append([None if pd.isna(v) else (r(v) if isinstance(v, (int, float, np.number)) else str(v))
                     for v in row.tolist()])
    return rows


def profile(ds_id: str) -> dict:
    ds = get_dataset(ds_id)
    df = ds["df"]
    target = suggest_target(df)
    numeric_cols = [c for c in df.columns if is_numeric(df[c])]
    id_like = [c for c in df.columns if is_id_like(c, df[c])]
    zero_suggest = [c for c in numeric_cols
                    if c.lower() in ZERO_INVALID_HINTS and (df[c] == 0).any()]
    return clean({
        "dataset_id": ds_id,
        "name": ds["name"],
        "rows": len(df),
        "columns": df.shape[1],
        "numeric": len(numeric_cols),
        "categorical": df.shape[1] - len(numeric_cols),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "column_names": list(df.columns),
        "preview": preview_rows(df),
        "profile": column_profile(df),
        "suggested_target": target,
        "tasks": {c: detect_task(df[c]) for c in df.columns},
        "zero_suggest": zero_suggest,
        "id_like": id_like,
    })


def add_dataset(df: pd.DataFrame, name: str) -> str:
    ds_id = uuid.uuid4().hex[:12]
    with _lock:
        DATASETS[ds_id] = {"df": df, "name": name, "created": time.time(), "model": None}
        if len(DATASETS) > MAX_DATASETS:
            oldest = min(DATASETS, key=lambda k: DATASETS[k]["created"])
            DATASETS.pop(oldest, None)
    return ds_id


def get_dataset(ds_id: str) -> dict:
    ds = DATASETS.get(ds_id)
    if ds is None:
        raise LabError("This dataset is no longer loaded (the server may have restarted). Upload it again.")
    return ds


# ----------------------------------------------------------------------
# Exploration (charts)
# ----------------------------------------------------------------------
def _target_classes(y: pd.Series):
    counts = y.astype(str).value_counts()
    return [str(k) for k in counts.index]


def explore(ds_id: str, target: str) -> dict:
    df = get_dataset(ds_id)["df"]
    if target not in df.columns:
        raise LabError(f"Unknown target column: {target}")
    task = detect_task(df[target])
    y = df[target]
    skipped = [c for c in df.columns if c != target and is_id_like(c, df[c])]
    features = [c for c in df.columns if c != target and c not in skipped]

    out = {"target": target, "task": task, "skipped": skipped}

    # Target distribution
    if task == "classification":
        counts = y.astype(str).where(y.notna(), None).value_counts()
        out["target_counts"] = [{"label": str(k), "count": int(v)} for k, v in counts.head(MAX_CLASSES).items()]
        classes = _target_classes(y.dropna())
    else:
        vals = y.dropna().astype(float)
        counts, edges = np.histogram(vals, bins=HIST_BINS)
        out["target_hist"] = {"edges": [r(e) for e in edges], "counts": counts.tolist()}
        classes = []

    # Histograms of numeric features, split by class when there are 2-3 classes
    split = task == "classification" and 2 <= len(classes) <= 3
    hists = []
    for c in features:
        s = df[c]
        if not is_numeric(s) or s.dropna().empty:
            continue
        vals = s.dropna().astype(float)
        lo, hi = float(vals.min()), float(vals.max())
        if lo == hi:
            hi = lo + 1
        edges = np.linspace(lo, hi, HIST_BINS + 1)
        series = []
        if split:
            ys = y.astype(str)
            for cls in classes:
                part = s[(ys == cls) & s.notna()].astype(float)
                series.append({"name": cls, "counts": np.histogram(part, bins=edges)[0].tolist()})
        else:
            series.append({"name": "All rows", "counts": np.histogram(vals, bins=edges)[0].tolist()})
        hists.append({"column": c, "edges": [r(e) for e in edges], "series": series,
                      "zeros": int((s == 0).sum())})
    out["histograms"] = hists[:16]
    out["hist_classes"] = classes if split else []

    # Categorical feature counts
    cats = []
    for c in features:
        s = df[c]
        if is_numeric(s):
            continue
        vc = s.astype(str).where(s.notna(), "(missing)").value_counts().head(8)
        cats.append({"column": c, "counts": [{"label": str(k), "count": int(v)} for k, v in vc.items()]})
    out["categoricals"] = cats[:8]

    # Correlations (numeric columns only)
    num_cols = [c for c in df.columns if is_numeric(df[c]) and c not in skipped][:14]
    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        out["corr"] = {"columns": num_cols,
                       "matrix": [[r(v, 3) for v in row] for row in corr.values.tolist()]}

    # Correlation of each numeric feature with the target
    y_num = None
    if is_numeric(y):
        y_num = y.astype(float)
    elif task == "classification" and len(classes) == 2:
        y_num = (y.astype(str) == classes[-1]).astype(float).where(y.notna())
    if y_num is not None:
        tc = []
        for c in features:
            if is_numeric(df[c]):
                v = df[c].astype(float).corr(y_num)
                if v is not None and not math.isnan(v):
                    tc.append({"column": c, "r": r(v, 3)})
        tc.sort(key=lambda d: abs(d["r"]), reverse=True)
        out["target_corr"] = tc
        if not is_numeric(y):
            out["target_corr_note"] = f"Target encoded as 1 = {classes[-1]}"
    return clean(out)


# ----------------------------------------------------------------------
# Training job
# ----------------------------------------------------------------------
STEP_NAMES = [
    ("load", "Load data"),
    ("target", "Prepare target"),
    ("dedupe", "Remove duplicate rows"),
    ("drop", "Drop unusable columns"),
    ("zeros", "Treat impossible zeros as missing"),
    ("split", "Split into train and test sets"),
    ("impute", "Fill missing values"),
    ("encode", "Encode categorical columns"),
    ("scale", "Scale numeric features"),
    ("model_0", "Train model 1"),
    ("model_1", "Train model 2"),
    ("model_2", "Train model 3"),
    ("select", "Pick the best model"),
]


class Job:
    def __init__(self, ds_id):
        self.id = uuid.uuid4().hex[:12]
        self.ds_id = ds_id
        self.status = "running"
        self.error = None
        self.result = None
        self.started = time.time()
        self.steps = [{"key": k, "name": n, "status": "pending", "summary": "", "detail": None,
                       "seconds": None} for k, n in STEP_NAMES]
        self._t = {}

    def _step(self, key):
        return next(s for s in self.steps if s["key"] == key)

    def start(self, key, name=None):
        st = self._step(key)
        st["status"] = "running"
        if name:
            st["name"] = name
        self._t[key] = time.time()

    def done(self, key, summary, detail=None, status="done"):
        st = self._step(key)
        st.update(status=status, summary=summary, detail=clean(detail) if detail is not None else None,
                  seconds=r(time.time() - self._t.get(key, time.time()), 2))

    def to_dict(self):
        return clean({"job_id": self.id, "status": self.status, "error": self.error,
                      "steps": self.steps, "result": self.result,
                      "elapsed": r(time.time() - self.started, 1)})


def start_training(ds_id: str, target: str, zero_cols: list) -> Job:
    ds = get_dataset(ds_id)
    if target not in ds["df"].columns:
        raise LabError(f"Unknown target column: {target}")
    job = Job(ds_id)
    with _lock:
        JOBS[job.id] = job
        # keep the job table small
        if len(JOBS) > 50:
            for k in sorted(JOBS, key=lambda k: JOBS[k].started)[:-50]:
                JOBS.pop(k, None)
    t = threading.Thread(target=_run_job, args=(job, ds, target, zero_cols), daemon=True)
    t.start()
    return job


def get_job(job_id: str) -> Job:
    job = JOBS.get(job_id)
    if job is None:
        raise LabError("Unknown training job.")
    return job


def _models(task):
    if task == "classification":
        return [
            ("Logistic Regression", LogisticRegression(max_iter=2000)),
            ("Random Forest", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
            ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
        ]
    return [
        ("Ridge Regression", Ridge()),
        ("Random Forest", RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)),
        ("Gradient Boosting", GradientBoostingRegressor(random_state=42)),
    ]


def _build_preprocessor(num_cols, cat_cols):
    parts = []
    if num_cols:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), num_cols))
    if cat_cols:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols))
    return ColumnTransformer(parts)


def _as_object(s: pd.Series) -> pd.Series:
    """Categorical column as plain Python strings with np.nan for missing."""
    return s.astype(object).map(lambda v: np.nan if pd.isna(v) else str(v))


def _importances(model, pre, num_cols, cat_cols):
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        raw = np.abs(coef).mean(axis=0) if coef.ndim == 2 else np.abs(coef)
    else:
        return []
    sizes = [(c, 1) for c in num_cols]
    if cat_cols:
        enc = pre.named_transformers_["cat"].named_steps["onehot"]
        sizes += [(c, len(cats)) for c, cats in zip(cat_cols, enc.categories_)]
    agg, i = {}, 0
    for c, n in sizes:
        agg[c] = float(raw[i:i + n].sum())
        i += n
    total = sum(agg.values()) or 1.0
    return sorted(({"column": c, "importance": r(v / total)} for c, v in agg.items()),
                  key=lambda d: d["importance"], reverse=True)


def _run_job(job: Job, ds: dict, target: str, zero_cols: list):
    try:
        _train(job, ds, target, zero_cols)
        job.status = "done"
    except LabError as exc:
        job.status, job.error = "error", str(exc)
    except Exception as exc:  # surface unexpected failures to the UI
        job.status, job.error = "error", f"Training failed: {exc.__class__.__name__}: {exc}"
    finally:
        for st in job.steps:
            if st["status"] == "running":
                st["status"] = "error" if job.status == "error" else "done"


def _train(job: Job, ds: dict, target: str, zero_cols: list):
    # 1. Load
    job.start("load")
    df = ds["df"].copy()
    sampled = len(df) > MAX_TRAIN_ROWS
    if sampled:
        df = df.sample(MAX_TRAIN_ROWS, random_state=42)
    job.done("load", f"{len(df):,} rows × {df.shape[1]} columns"
             + (f" (randomly sampled from {len(ds['df']):,} rows)" if sampled else ""))

    # 2. Target
    job.start("target")
    task = detect_task(df[target])
    missing_y = int(df[target].isna().sum())
    df = df[df[target].notna()]
    y_raw = df[target]
    detail = {"task": task, "dropped_missing_target": missing_y}
    if task == "classification":
        y_str = y_raw.astype(str)
        counts = y_str.value_counts()
        if len(counts) > MAX_CLASSES:
            raise LabError(f"The target has {len(counts)} classes; the limit is {MAX_CLASSES}.")
        rare = counts[counts < 2].index.tolist()
        if rare:
            keep = ~y_str.isin(rare)
            df, y_str = df[keep], y_str[keep]
        if y_str.nunique() < 2:
            raise LabError("The target needs at least two classes with two or more rows each.")
        le = LabelEncoder().fit(y_str)
        y = le.transform(y_str)
        classes = [str(c) for c in le.classes_]
        detail.update(classes=[{"label": c, "count": int((y_str == c).sum())} for c in classes],
                      dropped_rare_classes=rare)
        summary = f"Classification with {len(classes)} classes: " + ", ".join(classes[:6]) \
            + ("…" if len(classes) > 6 else "")
    else:
        y = y_raw.astype(float).to_numpy()
        classes = None
        detail.update(min=r(y.min()), max=r(y.max()), mean=r(y.mean()))
        summary = f"Regression: predict a number between {r(y.min(), 2)} and {r(y.max(), 2)}"
    if missing_y:
        summary += f" · dropped {missing_y} rows with no target"
    job.done("target", summary, detail)

    # 3. Duplicates
    job.start("dedupe")
    dup_mask = df.duplicated()
    n_dup = int(dup_mask.sum())
    if n_dup:
        df = df[~dup_mask]
        y = y[~dup_mask.to_numpy()]
    job.done("dedupe", f"Removed {n_dup} duplicate rows" if n_dup else "No duplicate rows found",
             {"removed": n_dup, "rows_left": len(df)})

    # 4. Drop unusable columns
    job.start("drop")
    X = df.drop(columns=[target])
    dropped = []
    for c in list(X.columns):
        s = X[c]
        reason = None
        if is_id_like(c, s):
            reason = "looks like an ID (a different value on every row)"
        elif s.nunique(dropna=True) <= 1:
            reason = "has the same value on every row"
        elif s.isna().mean() > MAX_MISSING_SHARE:
            reason = f"{s.isna().mean() * 100:.0f}% of values are missing"
        elif not is_numeric(s) and s.nunique(dropna=True) > MAX_CATEGORIES:
            reason = f"text column with {s.nunique(dropna=True)} distinct values"
        if reason:
            dropped.append({"column": c, "reason": reason})
            X = X.drop(columns=[c])
    if X.shape[1] == 0:
        raise LabError("No usable feature columns are left after cleaning.")
    job.done("drop", f"Dropped {len(dropped)} column(s)" if dropped else "All feature columns kept",
             {"dropped": dropped, "kept": list(X.columns)})

    num_cols = [c for c in X.columns if is_numeric(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    for c in cat_cols:
        X[c] = _as_object(X[c])
    for c in num_cols:
        X[c] = X[c].astype(float)

    # 5. Impossible zeros
    job.start("zeros")
    zero_cols = [c for c in (zero_cols or []) if c in num_cols]
    zero_detail = []
    for c in zero_cols:
        n = int((X[c] == 0).sum())
        X.loc[X[c] == 0, c] = np.nan
        zero_detail.append({"column": c, "count": n})
    total_z = sum(d["count"] for d in zero_detail)
    job.done("zeros", f"Marked {total_z} zero values as missing in {len(zero_cols)} column(s)"
             if zero_cols else "Skipped (no columns selected)", {"columns": zero_detail})

    # 6. Split
    job.start("split")
    stratify = y if task == "classification" and np.bincount(y).min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)
    split_detail = {"train": len(X_tr), "test": len(X_te), "stratified": stratify is not None}
    job.done("split", f"{len(X_tr):,} rows to train on, {len(X_te):,} held back to test"
             + (" (class balance kept the same in both)" if stratify is not None else ""), split_detail)

    # 7-9. Preprocessing (fit on training rows only)
    pre = _build_preprocessor(num_cols, cat_cols)
    job.start("impute")
    pre.fit(X_tr)
    miss = []
    if num_cols:
        imp = pre.named_transformers_["num"].named_steps["impute"]
        for c, v in zip(num_cols, imp.statistics_):
            n = int(X[c].isna().sum())
            if n:
                miss.append({"column": c, "missing": n, "filled_with": r(v, 3), "strategy": "median"})
    if cat_cols:
        imp = pre.named_transformers_["cat"].named_steps["impute"]
        for c, v in zip(cat_cols, imp.statistics_):
            n = int(X[c].isna().sum())
            if n:
                miss.append({"column": c, "missing": n, "filled_with": str(v), "strategy": "most frequent"})
    total_m = sum(d["missing"] for d in miss)
    job.done("impute", (f"Filled {total_m} missing values in {len(miss)} column(s) "
                        "using values learned from the training rows") if miss else "No missing values",
             {"columns": miss})

    job.start("encode")
    if cat_cols:
        enc = pre.named_transformers_["cat"].named_steps["onehot"]
        enc_detail = [{"column": c, "categories": len(cats), "examples": [str(x) for x in cats[:5]]}
                      for c, cats in zip(cat_cols, enc.categories_)]
        n_out = sum(d["categories"] for d in enc_detail)
        job.done("encode", f"One-hot encoded {len(cat_cols)} column(s) into {n_out} binary features",
                 {"columns": enc_detail})
    else:
        job.done("encode", "Skipped (all features are numeric)", {"columns": []})

    job.start("scale")
    if num_cols:
        sc = pre.named_transformers_["num"].named_steps["scale"]
        scale_detail = [{"column": c, "mean": r(m, 3), "std": r(s, 3)}
                        for c, m, s in zip(num_cols, sc.mean_, sc.scale_)]
        job.done("scale", f"Standardised {len(num_cols)} numeric column(s) to mean 0 and standard deviation 1",
                 {"columns": scale_detail})
    else:
        job.done("scale", "Skipped (no numeric features)", {"columns": []})

    # 10-12. Models
    if task == "classification":
        min_class = int(np.bincount(y_tr).min())
        folds = min(5, min_class)
        cv = StratifiedKFold(folds, shuffle=True, random_state=42) if folds >= 2 else None
        scoring = "accuracy"
    else:
        cv = KFold(5, shuffle=True, random_state=42)
        scoring = "r2"

    results = []
    for i, (name, est) in enumerate(_models(task)):
        key = f"model_{i}"
        job.start(key, f"Train {name}")
        pipe = Pipeline([("pre", _build_preprocessor(num_cols, cat_cols)), ("model", est)])
        cv_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring=scoring) if cv else np.array([np.nan])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        if task == "classification":
            metrics = {"accuracy": r(accuracy_score(y_te, pred) * 100, 2),
                       "f1": r(f1_score(y_te, pred, average="macro") * 100, 2),
                       "cv_mean": r(cv_scores.mean() * 100, 2), "cv_std": r(cv_scores.std() * 100, 2)}
            summary = f"Test accuracy {metrics['accuracy']}% · cross-validation {metrics['cv_mean']}%"
        else:
            metrics = {"r2": r(r2_score(y_te, pred), 4),
                       "mae": r(mean_absolute_error(y_te, pred), 4),
                       "rmse": r(math.sqrt(mean_squared_error(y_te, pred)), 4),
                       "cv_mean": r(cv_scores.mean(), 4), "cv_std": r(cv_scores.std(), 4)}
            summary = f"Test R² {metrics['r2']} · MAE {metrics['mae']} · cross-validation R² {metrics['cv_mean']}"
        results.append({"name": name, "pipe": pipe, "pred": pred, "metrics": metrics})
        job.done(key, summary, {"metrics": metrics, "folds": cv.get_n_splits() if cv else 0})

    # 13. Select
    job.start("select")
    def score(res):
        m = res["metrics"]
        return m["cv_mean"] if m["cv_mean"] is not None else (m.get("accuracy") or m.get("r2") or 0)
    best = max(results, key=score)
    job.done("select", f"{best['name']} has the best cross-validation score and is now used for predictions")

    pipe = best["pipe"]
    importances = _importances(pipe.named_steps["model"], pipe.named_steps["pre"], num_cols, cat_cols)

    result = {
        "task": task,
        "target": target,
        "best_model": best["name"],
        "selection": "cross-validation score",
        "models": [{"name": x["name"], **x["metrics"]} for x in results],
        "importances": importances,
        "train_rows": len(X_tr),
        "test_rows": len(X_te),
    }
    if task == "classification":
        cm = confusion_matrix(y_te, best["pred"], labels=list(range(len(classes))))
        result["classes"] = classes
        result["confusion"] = cm.tolist()
    else:
        idx = np.random.RandomState(0).permutation(len(y_te))[:300]
        result["scatter"] = [{"actual": r(y_te[i]), "predicted": r(best["pred"][i])} for i in idx]

    # Form schema for the predict panel
    schema = []
    for c in X.columns:
        s = X[c]
        if c in num_cols:
            vals = s.dropna()
            integer = bool(np.allclose(vals, np.round(vals))) if len(vals) else False
            schema.append({"name": c, "type": "numeric", "default": r(vals.median(), 3),
                           "min": r(vals.min(), 3), "max": r(vals.max(), 3), "integer": integer,
                           "zero_missing": c in zero_cols})
        else:
            vc = s.value_counts()
            schema.append({"name": c, "type": "categorical", "options": [str(v) for v in vc.index[:MAX_CATEGORIES]],
                           "default": str(vc.index[0]) if len(vc) else ""})
    result["schema"] = schema

    ds["model"] = {"pipe": pipe, "task": task, "classes": classes, "num_cols": num_cols,
                   "cat_cols": cat_cols, "zero_cols": zero_cols, "name": best["name"],
                   "target": target, "job_id": job.id}
    job.result = clean(result)


# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
def predict(ds_id: str, values: dict) -> dict:
    ds = get_dataset(ds_id)
    m = ds.get("model")
    if m is None:
        raise LabError("Train a model on this dataset first.")
    row = {}
    for c in m["num_cols"]:
        v = values.get(c, "")
        if v is None or str(v).strip() == "":
            row[c] = np.nan
            continue
        try:
            row[c] = float(v)
        except (TypeError, ValueError):
            raise LabError(f"{c} must be a number.")
        if c in m["zero_cols"] and row[c] == 0:
            row[c] = np.nan
    for c in m["cat_cols"]:
        v = values.get(c, "")
        row[c] = np.nan if v is None or str(v).strip() == "" else str(v)
    X = pd.DataFrame([row], columns=m["num_cols"] + m["cat_cols"])
    for c in m["cat_cols"]:
        X[c] = X[c].astype(object)

    pipe = m["pipe"]
    out = {"model": m["name"], "task": m["task"], "target": m["target"]}
    if m["task"] == "classification":
        idx = int(pipe.predict(X)[0])
        proba = pipe.predict_proba(X)[0]
        out["label"] = m["classes"][idx]
        out["probabilities"] = sorted(
            ({"label": m["classes"][i], "p": r(p * 100, 1)} for i, p in enumerate(proba)),
            key=lambda d: d["p"], reverse=True)
        out["confidence"] = r(proba[idx] * 100, 1)
    else:
        out["value"] = r(pipe.predict(X)[0], 4)
    return clean(out)
