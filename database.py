"""
JARVIS Fraud Detection — Scan History Database (v2, with review queue)
--------------------------------------------------------------------------
Adds analyst review tracking on top of the original scan history:
  - action: what the SYSTEM did automatically (auto_approve | auto_block | queued)
  - review_status: what a HUMAN later decided (pending | confirmed_fraud | false_positive)

This is what makes the tiered logic real: critical-risk transactions get
auto-blocked and logged immediately with no human involved; only the
ambiguous "high risk" band sits in a queue waiting for a decision.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "scans.db"


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                source TEXT NOT NULL,
                transaction_id TEXT,
                merchant_name TEXT,
                transaction_amount REAL,
                transaction_hour INTEGER,
                day_of_week INTEGER,
                ratio_to_median_purchase_price REAL,
                repeat_retailer INTEGER,
                online_order INTEGER,
                fraud_probability REAL NOT NULL,
                is_fraud INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                top_factors TEXT,
                action TEXT NOT NULL DEFAULT 'auto_approve',
                review_status TEXT NOT NULL DEFAULT 'not_required',
                reviewed_at TEXT
            )
        """)
        # migration-safe: add columns if this DB was created before this version
        existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(scans)")}
        if "action" not in existing_cols:
            conn.execute("ALTER TABLE scans ADD COLUMN action TEXT NOT NULL DEFAULT 'auto_approve'")
        if "review_status" not in existing_cols:
            conn.execute("ALTER TABLE scans ADD COLUMN review_status TEXT NOT NULL DEFAULT 'not_required'")
        if "reviewed_at" not in existing_cols:
            conn.execute("ALTER TABLE scans ADD COLUMN reviewed_at TEXT")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_scanned_at ON scans(scanned_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_risk_level ON scans(risk_level)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_review_status ON scans(review_status)")


# ---- Tiered decision logic ----
# This is the actual answer to "millions of transactions, how does a human
# keep up" — only 'high' risk goes to a human. Critical is auto-blocked
# immediately (too confident to need a person). Low/medium are auto-approved
# (not confident enough to bother anyone), though medium gets flagged for
# later batch auditing rather than being ignored entirely.
def decide_action(risk_level: str) -> tuple[str, str]:
    """Returns (action, review_status) for a given risk level."""
    if risk_level == "critical":
        return "auto_block", "not_required"
    if risk_level == "high":
        return "queued", "pending"
    if risk_level == "medium":
        return "auto_approve", "sample_audit"  # not urgent, but sampled later
    return "auto_approve", "not_required"


def log_scan(transaction: dict, result: dict, source: str):
    try:
        action, review_status = decide_action(result["risk_level"])
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO scans (
                    scanned_at, source, transaction_id, merchant_name,
                    transaction_amount, transaction_hour, day_of_week,
                    ratio_to_median_purchase_price, repeat_retailer, online_order,
                    fraud_probability, is_fraud, risk_level, top_factors,
                    action, review_status
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    datetime.utcnow().isoformat(),
                    source,
                    result.get("transaction_id"),
                    transaction.get("merchant_name"),
                    transaction.get("transaction_amount"),
                    transaction.get("transaction_hour"),
                    transaction.get("day_of_week"),
                    transaction.get("ratio_to_median_purchase_price"),
                    transaction.get("repeat_retailer"),
                    transaction.get("online_order"),
                    result["fraud_probability"],
                    int(result["is_fraud"]),
                    result["risk_level"],
                    json.dumps(result.get("top_factors", [])),
                    action,
                    review_status,
                ),
            )
        result["action"] = action
        result["review_status"] = review_status
    except Exception:
        pass


def get_history(limit: int = 100, risk_level: str | None = None, source: str | None = None):
    query = "SELECT * FROM scans"
    conditions, params = [], []
    if risk_level:
        conditions.append("risk_level = ?")
        params.append(risk_level)
    if source:
        conditions.append("source = ?")
        params.append(source)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY scanned_at DESC LIMIT ?"
    params.append(limit)

    with get_conn() as conn:
        rows = conn.execute(query, params).fetchall()

    results = []
    for row in rows:
        d = dict(row)
        d["top_factors"] = json.loads(d["top_factors"]) if d["top_factors"] else []
        d["is_fraud"] = bool(d["is_fraud"])
        results.append(d)
    return results


def get_summary():
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) c FROM scans").fetchone()["c"]
        flagged = conn.execute("SELECT COUNT(*) c FROM scans WHERE is_fraud = 1").fetchone()["c"]
        by_risk = conn.execute("SELECT risk_level, COUNT(*) c FROM scans GROUP BY risk_level").fetchall()
        by_source = conn.execute("SELECT source, COUNT(*) c FROM scans GROUP BY source").fetchall()
        avg_prob = conn.execute("SELECT AVG(fraud_probability) a FROM scans").fetchone()["a"]

    return {
        "total": total,
        "flagged": flagged,
        "flagged_rate": round(flagged / total, 4) if total else 0,
        "avg_probability": round(avg_prob, 4) if avg_prob else 0,
        "by_risk_level": {r["risk_level"]: r["c"] for r in by_risk},
        "by_source": {r["source"]: r["c"] for r in by_source},
    }


# ---- Review queue ----
def get_review_queue(limit: int = 100):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM scans WHERE review_status = 'pending' ORDER BY scanned_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    results = []
    for row in rows:
        d = dict(row)
        d["top_factors"] = json.loads(d["top_factors"]) if d["top_factors"] else []
        d["is_fraud"] = bool(d["is_fraud"])
        results.append(d)
    return results


def submit_review_decision(scan_id: int, decision: str):
    """decision: 'confirmed_fraud' or 'false_positive'"""
    if decision not in ("confirmed_fraud", "false_positive"):
        raise ValueError("decision must be 'confirmed_fraud' or 'false_positive'")
    with get_conn() as conn:
        conn.execute(
            "UPDATE scans SET review_status = ?, reviewed_at = ? WHERE id = ?",
            (decision, datetime.utcnow().isoformat(), scan_id),
        )


def get_review_stats():
    """The metric that actually matters for a production system: of what
    the model flagged and a human reviewed, how often was it right?"""
    with get_conn() as conn:
        confirmed = conn.execute(
            "SELECT COUNT(*) c FROM scans WHERE review_status = 'confirmed_fraud'"
        ).fetchone()["c"]
        false_positive = conn.execute(
            "SELECT COUNT(*) c FROM scans WHERE review_status = 'false_positive'"
        ).fetchone()["c"]
        pending = conn.execute(
            "SELECT COUNT(*) c FROM scans WHERE review_status = 'pending'"
        ).fetchone()["c"]
        auto_blocked = conn.execute(
            "SELECT COUNT(*) c FROM scans WHERE action = 'auto_block'"
        ).fetchone()["c"]
        auto_approved = conn.execute(
            "SELECT COUNT(*) c FROM scans WHERE action = 'auto_approve'"
        ).fetchone()["c"]

    reviewed_total = confirmed + false_positive
    return {
        "pending_review": pending,
        "confirmed_fraud": confirmed,
        "false_positive": false_positive,
        "analyst_precision": round(confirmed / reviewed_total, 4) if reviewed_total else None,
        "auto_blocked": auto_blocked,
        "auto_approved": auto_approved,
    }
