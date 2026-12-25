"""Step 4: serve the model. Run: uvicorn api:app --reload"""
import time

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from common import ADDRESS, MODEL_FILE, WALLETS_FILE
from explain import Explainer

# Loaded once at startup, not on every request
bundle = joblib.load(MODEL_FILE)
model, cols, threshold = bundle["model"], bundle["columns"], bundle["threshold"]
explainer = Explainer(model, cols)
wallets = pd.read_parquet(WALLETS_FILE).set_index(ADDRESS)

app = FastAPI(title="Wallet risk scorer")


@app.get("/score/{address}")
def score(address: str):
    start = time.perf_counter()
    if address not in wallets.index:
        raise HTTPException(404, "Wallet not in the dataset")
    row = wallets.loc[[address]]
    risk = float(model.predict_proba(row[cols])[0, 1])
    return {
        "address": address,
        "risk_score": round(risk, 4),  # a ranking score, not a true probability
        "threshold": round(threshold, 4),
        "verdict": "high risk, needs review" if risk >= threshold else "no strong warning signs",
        "reasons": explainer.top_reasons(row[cols]),
        "seen_in_training": bool(row["seen_in_training"].iloc[0]),
        "trained_on_fake_data": bundle["fake_data"],
        "inference_ms": round((time.perf_counter() - start) * 1000, 2),
    }
