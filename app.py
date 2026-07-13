"""
app.py
------------------------------------------------------------------
Flask web app that serves the diabetes-prediction GUI and a small
JSON prediction API.

Routes
  GET  /            -> the web interface (templates/index.html)
  GET  /api/info    -> model metadata (best model name, metrics, medians)
  POST /predict     -> JSON prediction from 8 health measurements

Before running, make sure the model is trained:
    python train_model.py
Then start the server:
    python app.py
Open http://127.0.0.1:5000 in your browser.
------------------------------------------------------------------
"""

import json
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__)

# ----------------------------------------------------------------------
# Load model artifacts once at startup
# ----------------------------------------------------------------------
try:
    with open(os.path.join(MODEL_DIR, "best_model.pkl"), "rb") as f:
        MODEL = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        SCALER = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "metadata.json"), "r") as f:
        META = json.load(f)
    print(f"Loaded model: {META['best_model']}")
except FileNotFoundError:
    MODEL = SCALER = META = None
    print("Model files not found. Run  python train_model.py  first.")

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/info")
def info():
    """Model metadata for the UI (best model, metrics, sensible defaults)."""
    if META is None:
        return jsonify({"error": "Model not trained yet."}), 503
    return jsonify(META)


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({"error": "Model not trained. Run train_model.py first."}), 503

    data = request.get_json(silent=True) or {}

    # Validate + collect the 8 features in the correct order
    try:
        row = []
        for feat in FEATURES:
            if feat not in data or data[feat] == "":
                return jsonify({"error": f"Missing value for {feat}"}), 400
            val = float(data[feat])
            if val < 0:
                return jsonify({"error": f"{feat} cannot be negative"}), 400
            row.append(val)
    except (TypeError, ValueError):
        return jsonify({"error": "All inputs must be numeric."}), 400

    # Wrap in a DataFrame with the original feature names so the scaler
    # and model receive columns exactly as they were trained.
    X = pd.DataFrame([row], columns=FEATURES)
    X_scaled = SCALER.transform(X)

    pred = int(MODEL.predict(X_scaled)[0])
    proba = float(MODEL.predict_proba(X_scaled)[0][1])  # P(diabetes)

    # Simple 3-band risk label
    if proba < 0.35:
        risk = "Low"
    elif proba < 0.65:
        risk = "Moderate"
    else:
        risk = "High"

    return jsonify({
        "prediction": pred,                      # 0 or 1
        "label": "Diabetes" if pred == 1 else "No Diabetes",
        "probability": round(proba * 100, 1),    # percent
        "risk": risk,
        "model": META["best_model"],
    })


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
