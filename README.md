# JARVIS Fraud Detection — Complete Updated Project

This is your **real project** with all recent upgrades applied directly —
not a patch, not instructions. Replace your existing folder with this one
entirely (or copy `backend/` and `frontend/` over your current copies).

## What's new in this version

### 1. Tuned, calibrated model (from your model_comparison.py run)
- `backend/models/fraud_model.json` is now the tuned XGBoost model
  (shallower trees, regularisation, isotonic calibration) — your comparison
  showed it beating both Logistic Regression and Random Forest on PR-AUC
- `backend/data/transactions.csv` is the exact dataset that model was
  trained on, so everything stays consistent

### 2. Red fraud alert flash
Any transaction scoring **high or critical** risk — from Single Scan, the
simulated feed, or real Plaid data — triggers a full-screen red pulse for
about a second. Wired into `updateRing()` (Single Scan) and
`registerLiveResult()` (Live Monitor / Plaid), so all three sources trigger
it automatically.

### 3. Review Queue (tiered decision logic)
This answers the "millions of transactions" scalability question directly:
- **Critical risk** → auto-blocked instantly, logged, no human needed
- **High risk** → sent to the new Review Queue tab for a human decision
- **Medium risk** → auto-approved, flagged for later batch sampling
- **Low risk** → auto-approved, nothing further happens

New endpoints: `/review-queue`, `/review-queue/decide`, `/review-queue/stats`.
The stats panel shows your **analyst precision** — of what you've reviewed
and confirmed, how often the model was actually right. That's the metric
that matters in a real production system, not lab accuracy.

### 4. Model evidence (in `model_evidence/`)
Your actual comparison results — keep these for your CV/dissertation:
- `model_comparison_report.md` — the table showing XGBoost beat both baselines
- `roc_comparison.png` — the chart to screenshot into a report
- `model_comparison.py` — the script that produced them

## How to run it

```bash
cd backend
conda deactivate          # if you use Conda — avoids the PATH conflict from before
source venv/bin/activate  # or create one fresh: python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000
```

Then open `frontend/index.html` in your browser. No need to regenerate the
dataset or retrain — both are already included and match what's in
`models/`.

## Try the new features

1. Run a scan with a high amount + high ratio-to-median (e.g. amount `500`,
   ratio `4.5`) — watch the screen flash red
2. Go to the **Review Queue** tab — anything that scored "high" (not
   critical) will be sitting there waiting for Confirm/False Positive
3. Check the stats panel update as you make decisions
