"""
JARVIS Fraud Detection — Plaid Integration
----------------------------------------------
Sandbox setup (free, no approval needed):
  1. Sign up at https://dashboard.plaid.com/signup
  2. Grab your client_id and Sandbox secret from the dashboard
  3. Put them in backend/.env (copy .env.example)

Sandbox test login when Link opens:
  Username: user_good
  Password: pass_good
  2FA code (if asked): 1234
"""

import os
from collections import defaultdict
from datetime import datetime
from statistics import median

from plaid.api import plaid_api
from plaid.model.country_code import CountryCode
from plaid.model.item_public_token_exchange_request import ItemPublicTokenExchangeRequest
from plaid.model.link_token_create_request import LinkTokenCreateRequest
from plaid.model.link_token_create_request_user import LinkTokenCreateRequestUser
from plaid.model.products import Products
from plaid.model.transactions_sync_request import TransactionsSyncRequest
from plaid import Configuration, ApiClient

PLAID_CLIENT_ID = os.getenv("PLAID_CLIENT_ID", "")
PLAID_SECRET = os.getenv("PLAID_SECRET", "")
PLAID_ENV = os.getenv("PLAID_ENV", "sandbox")

_ENV_HOSTS = {
    "sandbox": "https://sandbox.plaid.com",
    "production": "https://production.plaid.com",
}


def _get_client():
    configuration = Configuration(
        host=_ENV_HOSTS.get(PLAID_ENV, _ENV_HOSTS["sandbox"]),
        api_key={"clientId": PLAID_CLIENT_ID, "secret": PLAID_SECRET},
    )
    api_client = ApiClient(configuration)
    return plaid_api.PlaidApi(api_client)


client = _get_client() if PLAID_CLIENT_ID and PLAID_SECRET else None

_account_history: dict[str, list[dict]] = defaultdict(list)
_sync_cursors: dict[str, str] = {}


def is_configured() -> bool:
    return client is not None


def create_link_token(user_id: str = "jarvis-demo-user") -> str:
    if not client:
        raise RuntimeError("Plaid is not configured — set PLAID_CLIENT_ID and PLAID_SECRET")
    request = LinkTokenCreateRequest(
        products=[Products("transactions")],
        client_name="JARVIS Fraud Detection",
        country_codes=[CountryCode("US")],
        language="en",
        user=LinkTokenCreateRequestUser(client_user_id=user_id),
    )
    response = client.link_token_create(request)
    return response.link_token


def exchange_public_token(public_token: str) -> str:
    if not client:
        raise RuntimeError("Plaid is not configured — set PLAID_CLIENT_ID and PLAID_SECRET")
    request = ItemPublicTokenExchangeRequest(public_token=public_token)
    response = client.item_public_token_exchange(request)
    return response.access_token


def _compute_features(txn: dict, item_key: str) -> dict:
    amount = abs(txn["amount"])

    date_str = txn.get("datetime") or txn.get("date")
    try:
        dt = datetime.fromisoformat(str(date_str).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        dt = datetime.utcnow()

    hour = dt.hour if txn.get("datetime") else 12
    day_of_week = dt.weekday()

    history = _account_history[item_key]
    past_amounts = [h["amount"] for h in history]
    median_amount = median(past_amounts) if past_amounts else amount
    ratio_to_median = amount / median_amount if median_amount > 0 else 1.0

    merchant = (txn.get("merchant_name") or txn.get("name") or "").lower()
    seen_before = any(h["merchant"] == merchant for h in history)

    payment_channel = txn.get("payment_channel", "other")
    online_order = 1 if payment_channel == "online" else 0

    history.append({"merchant": merchant, "amount": amount})

    return {
        "transaction_id": txn.get("transaction_id"),
        "transaction_amount": round(amount, 2),
        "transaction_hour": hour,
        "day_of_week": day_of_week,
        "ratio_to_median_purchase_price": round(ratio_to_median, 3),
        "repeat_retailer": int(seen_before),
        "online_order": online_order,
        "merchant_name": txn.get("merchant_name") or txn.get("name") or "Unknown",
        "date": str(date_str),
    }


def fetch_and_featurize_transactions(access_token: str, item_key: str) -> list[dict]:
    if not client:
        raise RuntimeError("Plaid is not configured — set PLAID_CLIENT_ID and PLAID_SECRET")

    cursor = _sync_cursors.get(item_key)
    request = TransactionsSyncRequest(access_token=access_token, cursor=cursor)
    response = client.transactions_sync(request)

    added = response.added
    _sync_cursors[item_key] = response.next_cursor

    featurized = []
    for txn in sorted(added, key=lambda t: str(t.date)):
        raw = {
            "transaction_id": txn.transaction_id,
            "amount": txn.amount,
            "date": str(txn.date),
            "datetime": str(txn.datetime) if getattr(txn, "datetime", None) else None,
            "merchant_name": txn.merchant_name,
            "name": txn.name,
            "payment_channel": txn.payment_channel,
        }
        featurized.append(_compute_features(raw, item_key))

    return featurized
