"""Step 4: serve the model. Run: uvicorn api:app --reload"""
import time
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Path
from pydantic import BaseModel, Field, StringConstraints

from common import ADDRESS, ID_PATTERN, MODEL_FILE, WALLETS_FILE
from explain import Explainer

MAX_BATCH = 100

# Loaded once at startup, not on every request
bundle = joblib.load(MODEL_FILE)
model, cols, threshold = bundle["model"], bundle["columns"], bundle["threshold"]
explainer = Explainer(model, cols)
wallets = pd.read_parquet(WALLETS_FILE).set_index(ADDRESS)

app = FastAPI(title="WalletWatch risk scorer")


class BatchRequest(BaseModel):
    # FastAPI answers 422 by itself if the list or any ID breaks these rules
    addresses: list[Annotated[str, StringConstraints(pattern=ID_PATTERN)]] = Field(
        min_length=1, max_length=MAX_BATCH)


def score_wallets(ids):
    """Score wallets we know about. One model call and one SHAP call for all of them."""
    rows = wallets.loc[ids]
    risks = model.predict_proba(rows[cols])[:, 1]
    reasons = explainer.top_reasons(rows[cols])
    return [
        {
            "address": wallet_id,
            "risk_score": round(float(risk), 4),  # a ranking score, not a true probability
            "threshold": round(threshold, 4),
            "verdict": "high risk, needs review" if risk >= threshold else "no strong warning signs",
            "reasons": why,
            "seen_in_training": bool(seen),
            "trained_on_fake_data": bundle["fake_data"],
        }
        for wallet_id, risk, why, seen in zip(ids, risks, reasons, rows["seen_in_training"])
    ]


def ms_since(start):
    return round((time.perf_counter() - start) * 1000, 2)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "wallets_loaded": len(wallets),
        "trained_on_fake_data": bundle["fake_data"],
    }


@app.get("/score/{address}")
def score(address: Annotated[str, Path(pattern=ID_PATTERN)]):
    start = time.perf_counter()
    if address not in wallets.index:
        raise HTTPException(404, "Wallet not in the dataset")
    return {**score_wallets([address])[0], "inference_ms": ms_since(start)}


@app.post("/score/batch")
def score_batch(request: BatchRequest):
    start = time.perf_counter()
    ids = list(dict.fromkeys(request.addresses))  # drop repeats, keep first-seen order
    known = [i for i in ids if i in wallets.index]
    return {
        "results": score_wallets(known) if known else [],
        "not_found": [i for i in ids if i not in wallets.index],
        "inference_ms": ms_since(start),
    }
