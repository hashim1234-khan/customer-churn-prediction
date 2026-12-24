"""Flask web app: shows the form, predicts churn and shows model results."""
import json
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE = Path(__file__).parent  # project folder (works locally and on Vercel)
app = Flask(__name__)
model = joblib.load(BASE / "model" / "model.joblib")  # load the saved pipeline once
info = json.loads((BASE / "model" / "metrics.json").read_text())
NUMBERS = {"tenure": (0, 100), "MonthlyCharges": (0, 500), "TotalCharges": (0, 50000)}

@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    values = {"tenure": "12", "MonthlyCharges": "70", "TotalCharges": "840"}
    if request.method == "POST":
        values = request.form.to_dict()
        try:
            row = {}
            for name, (low, high) in NUMBERS.items():
                row[name] = float(values[name])
                if not low <= row[name] <= high:
                    raise ValueError(f"{name} must be between {low} and {high}")
            for name, allowed in info["options"].items():
                value = int(values[name]) if name == "SeniorCitizen" else values[name]
                if value not in allowed:
                    raise ValueError(f"Invalid {name}")
                row[name] = value
            # keep service answers consistent with each other
            if row["PhoneService"] == "No":
                row["MultipleLines"] = "No phone service"
            elif row["MultipleLines"] == "No phone service":
                row["MultipleLines"] = "No"
            for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                         "TechSupport", "StreamingTV", "StreamingMovies"]:
                if row["InternetService"] == "No":
                    row[name] = "No internet service"
                elif row[name] == "No internet service":
                    row[name] = "No"
            frame = pd.DataFrame([row])
            result = {"churn": bool(model.predict(frame)[0]),
                      "score": round(float(model.predict_proba(frame)[0, 1]) * 100)}
        except (KeyError, ValueError) as problem:
            error = str(problem)
    return render_template("index.html", info=info, values=values, result=result, error=error)

if __name__ == "__main__":
    app.run(debug=True)
