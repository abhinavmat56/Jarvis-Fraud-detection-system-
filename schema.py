from typing import List, Optional
from pydantic import BaseModel, Field


class Transaction(BaseModel):
    transaction_id: Optional[str] = None
    transaction_amount: float
    transaction_hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6, description="0=Monday ... 6=Sunday")
    ratio_to_median_purchase_price: float = Field(..., description="Amount / cardholder's median purchase")
    repeat_retailer: int = Field(..., ge=0, le=1)
    online_order: int = Field(..., ge=0, le=1)


class FeatureContribution(BaseModel):
    feature: str
    value: float
    impact: float


class PredictionResponse(BaseModel):
    transaction_id: Optional[str]
    fraud_probability: float
    is_fraud: bool
    risk_level: str
    top_factors: List[FeatureContribution]
    action: Optional[str] = None
    review_status: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    results: List[dict]
    summary: dict
