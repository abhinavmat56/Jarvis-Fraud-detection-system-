import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


class FraudModel:
    def __init__(self):
        with open(MODEL_DIR / "feature_names.json") as f:
            config = json.load(f)
        self.features = config["features"]
        self.threshold = config["threshold"]

        self.model = XGBClassifier()
        self.model.load_model(str(MODEL_DIR / "fraud_model.json"))

        self.explainer = shap.TreeExplainer(self.model)

    def _risk_level(self, prob: float) -> str:
        if prob < 0.25:
            return "low"
        elif prob < 0.5:
            return "medium"
        elif prob < 0.8:
            return "high"
        return "critical"

    def predict_one(self, transaction: dict) -> dict:
        row = pd.DataFrame([{k: transaction[k] for k in self.features}])

        prob = float(self.model.predict_proba(row)[:, 1][0])
        is_fraud = prob >= self.threshold

        shap_values = self.explainer.shap_values(row)
        contributions = list(zip(self.features, row.iloc[0].values, shap_values[0]))
        contributions.sort(key=lambda x: abs(x[2]), reverse=True)

        top_factors = [
            {"feature": f, "value": float(v), "impact": float(s)}
            for f, v, s in contributions[:5]
        ]

        return {
            "transaction_id": transaction.get("transaction_id"),
            "fraud_probability": round(prob, 4),
            "is_fraud": bool(is_fraud),
            "risk_level": self._risk_level(prob),
            "top_factors": top_factors,
        }

    def predict_batch(self, transactions: list[dict]) -> dict:
        results = [self.predict_one(t) for t in transactions]
        fraud_count = sum(r["is_fraud"] for r in results)
        summary = {
            "total": len(results),
            "flagged": fraud_count,
            "flagged_rate": round(fraud_count / len(results), 4) if results else 0,
            "avg_probability": round(
                float(np.mean([r["fraud_probability"] for r in results])), 4
            ) if results else 0,
        }
        return {"results": results, "summary": summary}


fraud_model = FraudModel()
