# Fraud Detection — Model Comparison Report

Three algorithms trained and evaluated on the same train/test split 
(80/20, stratified by fraud label) using identical features.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.9252 | 0.6444 | 0.1996 | 0.8250 | 0.3214 |
| Random Forest | 0.9330 | 0.6436 | 0.4551 | 0.6750 | 0.5436 |
| XGBoost (tuned + calibrated) | 0.9385 | 0.6883 | 0.8219 | 0.5000 | 0.6218 |

**Best model: XGBoost (tuned + calibrated)** (selected by PR-AUC — the right metric for 
imbalanced fraud data, since ROC-AUC can look artificially good when the 
negative class dominates).

## Why PR-AUC over plain accuracy or ROC-AUC
With ~3% fraud rate, a model that predicts "never fraud" scores 97% accuracy 
while catching zero fraud. Precision-Recall AUC focuses specifically on how well 
the model finds the rare positive class, which is what actually matters here.

## Calibration
The final model uses isotonic calibration (via `CalibratedClassifierCV`), so its 
probability outputs are genuinely interpretable — a 73% score means ~73% of 
transactions with that score are actually fraudulent, rather than an arbitrary 
confidence number. See `calibration_curve.png`.