"""
train_model.py
------------------------------------------------------------------
Trains the diabetes-prediction models, picks the best one, and saves
it to disk so the Flask app (app.py) can serve live predictions.

This mirrors the exact pipeline from the original notebook:
  1. Load diabetes.csv (Pima Indians Diabetes dataset)
  2. Replace biologically-invalid zeros with the column median
  3. 80/20 stratified train/test split
  4. StandardScaler feature scaling
  5. Train Logistic Regression, Random Forest, Gradient Boosting
  6. Evaluate + pick the best model by test accuracy
  7. Save best_model.pkl, scaler.pkl and metadata.json into ./models/

Run once before starting the app:
    python train_model.py
------------------------------------------------------------------
"""

import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "diabetes.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Columns where a value of 0 is biologically invalid (missing data)
ZERO_INVALID = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"  shape: {df.shape}")

    # --- Clean: replace invalid zeros with median ---
    df_clean = df.copy()
    medians = {}
    for col in ZERO_INVALID:
        median_val = df_clean[col].replace(0, np.nan).median()
        df_clean[col] = df_clean[col].replace(0, median_val)
        medians[col] = float(median_val)

    # Median of every feature -> used as sensible form defaults in the UI
    feature_medians = {col: float(df_clean[col].median()) for col in FEATURES}

    X = df_clean[FEATURES]
    y = df_clean["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # --- Train + evaluate the three models ---
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    print("\nTraining models...")
    for name, model in models.items():
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        acc = accuracy_score(y_test, y_pred)
        cv = cross_val_score(model, X_train_sc, y_train, cv=5, scoring="accuracy")
        results[name] = {
            "model": model,
            "accuracy": float(acc),
            "cv_mean": float(cv.mean()),
            "cv_std": float(cv.std()),
        }
        print(f"  {name:22s} test={acc*100:5.2f}%  cv={cv.mean()*100:5.2f}%")

    # --- Pick the best model by test accuracy ---
    best_name = max(results, key=lambda n: results[n]["accuracy"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name} "
          f"({results[best_name]['accuracy']*100:.2f}%)")

    # Feature importances (only for tree models)
    importances = {}
    if hasattr(best_model, "feature_importances_"):
        importances = {
            f: float(v) for f, v in zip(FEATURES, best_model.feature_importances_)
        }

    # --- Save artifacts ---
    with open(os.path.join(MODEL_DIR, "best_model.pkl"), "wb") as f:
        pickle.dump(best_model, f)
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    metadata = {
        "best_model": best_name,
        "features": FEATURES,
        "feature_medians": feature_medians,
        "cleaning_medians": medians,
        "metrics": {
            name: {
                "accuracy": round(r["accuracy"] * 100, 2),
                "cv_mean": round(r["cv_mean"] * 100, 2),
                "cv_std": round(r["cv_std"] * 100, 2),
            }
            for name, r in results.items()
        },
        "feature_importances": importances,
        "n_samples": int(df.shape[0]),
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved to {MODEL_DIR}/")
    print("  - best_model.pkl")
    print("  - scaler.pkl")
    print("  - metadata.json")
    print("\nDone. Now run:  python app.py")


if __name__ == "__main__":
    main()
