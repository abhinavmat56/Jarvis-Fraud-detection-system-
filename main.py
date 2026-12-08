import io

import pandas as pd
from dotenv import load_dotenv

load_dotenv()  # reads backend/.env for PLAID_CLIENT_ID / PLAID_SECRET / PLAID_ENV

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import plaid_client
from .database import (
    get_history,
    get_review_queue,
    get_review_stats,
    get_summary,
    init_db,
    log_scan,
    submit_review_decision,
)
from .model import fraud_model
from .schema import BatchPredictionResponse, PredictionResponse, Transaction

app = FastAPI(
    title="JARVIS Fraud Detection API",
    description="Real-time transaction fraud scoring with explainable AI",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "online", "system": "JARVIS Fraud Detection"}


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction, source: str = "single"):
    payload = transaction.model_dump()
    result = fraud_model.predict_one(payload)
    log_scan(payload, result, source=source)  # log_scan adds action/review_status onto result
    return result


@app.post("/predict/upload", response_model=BatchPredictionResponse)
async def predict_upload(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    missing = set(fraud_model.features) - set(df.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required columns: {sorted(missing)}",
        )

    transactions = df.to_dict(orient="records")
    scored = fraud_model.predict_batch(transactions)
    for txn, result in zip(transactions, scored["results"]):
        log_scan(txn, result, source="batch")
    return scored


@app.get("/history")
def history(limit: int = 100, risk_level: str | None = None, source: str | None = None):
    return {"results": get_history(limit=limit, risk_level=risk_level, source=source)}


@app.get("/history/summary")
def history_summary():
    return get_summary()


# =========================================================
# REVIEW QUEUE — tiered decision logic lives in database.py
# (critical = auto-block, high = queued for a human, low/medium = auto-approve)
# =========================================================

class ReviewDecisionRequest(BaseModel):
    scan_id: int
    decision: str  # "confirmed_fraud" | "false_positive"


@app.get("/review-queue")
def review_queue(limit: int = 100):
    return {"results": get_review_queue(limit=limit)}


@app.post("/review-queue/decide")
def review_decide(payload: ReviewDecisionRequest):
    if payload.decision not in ("confirmed_fraud", "false_positive"):
        raise HTTPException(status_code=400, detail="decision must be 'confirmed_fraud' or 'false_positive'")
    submit_review_decision(payload.scan_id, payload.decision)
    return {"status": "ok", "scan_id": payload.scan_id, "decision": payload.decision}


@app.get("/review-queue/stats")
def review_stats():
    return get_review_stats()


# =========================================================
# PLAID INTEGRATION — connect a real (Sandbox) bank account
# =========================================================

_connected_items: dict[str, str] = {}


class ExchangeTokenRequest(BaseModel):
    public_token: str


@app.get("/plaid/status")
def plaid_status():
    return {"configured": plaid_client.is_configured()}


@app.post("/plaid/link-token")
def plaid_link_token():
    if not plaid_client.is_configured():
        raise HTTPException(
            status_code=400,
            detail="Plaid isn't configured. Add PLAID_CLIENT_ID and PLAID_SECRET to backend/.env",
        )
    try:
        token = plaid_client.create_link_token()
        return {"link_token": token}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Plaid error: {e}")


@app.post("/plaid/exchange-token")
def plaid_exchange_token(payload: ExchangeTokenRequest):
    if not plaid_client.is_configured():
        raise HTTPException(status_code=400, detail="Plaid isn't configured.")
    try:
        access_token = plaid_client.exchange_public_token(payload.public_token)
        item_key = f"item-{len(_connected_items) + 1}"
        _connected_items[item_key] = access_token
        return {"item_key": item_key, "status": "connected"}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Plaid error: {e}")


@app.get("/plaid/transactions")
def plaid_transactions(item_key: str):
    if not plaid_client.is_configured():
        raise HTTPException(status_code=400, detail="Plaid isn't configured.")
    access_token = _connected_items.get(item_key)
    if not access_token:
        raise HTTPException(status_code=404, detail="Unknown item_key — reconnect your bank.")

    try:
        featurized = plaid_client.fetch_and_featurize_transactions(access_token, item_key)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Plaid error: {e}")

    if not featurized:
        return {"results": [], "summary": {"total": 0, "flagged": 0, "flagged_rate": 0, "avg_probability": 0}}

    display_meta = {t["transaction_id"]: t for t in featurized}
    scored = fraud_model.predict_batch(featurized)
    for r in scored["results"]:
        meta = display_meta.get(r["transaction_id"], {})
        r["merchant_name"] = meta.get("merchant_name")
        r["date"] = meta.get("date")
        log_scan(meta, r, source="plaid")

    return scored
