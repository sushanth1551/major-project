from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import torch
from pathlib import Path

# import DL model
from model.dl_model import IDSDeepModel

# ---------------- CONFIG ----------------
USE_DL = True   # 🔥 switch between ML and DL

# ---------------- APP SETUP ----------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- MODEL LOADING ----------------
model_path = Path("model/ids.pkl")

if USE_DL:
    # Load encoders
    encoders = joblib.load("model/dl_encoders.pkl")

    # Get input size from training data
    sample_df = pd.read_csv("data/Train_data.csv")
    if "class" in sample_df.columns:
        sample_df = sample_df.drop("class", axis=1)

    input_size = sample_df.shape[1]

    # Load DL model
    dl_model = IDSDeepModel(input_size)
    dl_model.load_state_dict(torch.load("model/dl_model.pth"))
    dl_model.eval()

else:
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run: python -m model.train")

    model_data = joblib.load(model_path)
    model = model_data["model"]
    encoders = model_data["encoders"]

# ---------------- ROUTES ----------------

@app.get("/")
def home():
    return {"status": "running", "model": "Deep Learning" if USE_DL else "Machine Learning"}


@app.post("/predict")
def predict(data: dict):
    try:
        df = pd.DataFrame([data])

        # Encode categorical columns
        for col, encoder in encoders.items():
            if col in df.columns:
                df[col] = encoder.transform(df[col])

        # ---------------- PREDICTION ----------------
        if USE_DL:
            x = torch.tensor(df.values, dtype=torch.float32)

            with torch.no_grad():
                outputs = dl_model(x)
                probs = torch.softmax(outputs, dim=1).numpy()[0]

            pred = "anomaly" if probs[1] > 0.5 else "normal"

        else:
            probs = model.predict_proba(df)[0]
            pred = model.predict(df)[0]

        # ---------------- CONFIDENCE ----------------
        confidence = float(max(probs))
        risk_score = int(confidence * 100)

        # ---------------- ALERT LOGIC ----------------
        if confidence < 0.75:
            alert = "⚠ Suspicious Traffic"
        elif pred == "anomaly":
            alert = "🚨 Attack Detected"
        else:
            alert = "✅ Normal Traffic"

        return {
            "prediction": str(pred),
            "confidence": confidence,
            "risk_score": risk_score,
            "alert": alert
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))