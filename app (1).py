# --------------------------------------------
# File: app.py
# --------------------------------------------
import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st

MODEL_PATH = "models/fraud_detector_pipeline.joblib"
META_PATH = "models/metadata.json"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("⚠️ Train the model first with train_model.py")
        return None, None
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r") as f:
        metadata = json.load(f)
    return model, metadata

st.set_page_config(page_title="Fraud Detector", layout="wide")
st.title("💰 Financial Statement Fraud Detection")

model, metadata = load_model()
if model is None:
    st.stop()

uploaded_file = st.file_uploader("📂 Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Uploaded Data Preview")
    st.dataframe(df.head())

    # Drop metadata cols if present
    drop_cols = ["companyName", "fraudType", "fraudGeneratedAt"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # Align with training features
    feature_cols = metadata["feature_columns"]
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    X = df[feature_cols].fillna(0)

    preds = model.predict(X)
    probs = model.predict_proba(X)[:,1]

    results = df.copy()
    results["fraud_probability"] = probs
    results["prediction"] = preds

    st.subheader("🔎 Predictions")
    st.dataframe(results.head())

    st.download_button(
        "⬇️ Download Results",
        results.to_csv(index=False).encode("utf-8"),
        "predictions.csv",
        "text/csv"
    )
