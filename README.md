# Smartphone Addiction Prediction — Kaggle Playground S6E8

Predict the probability of `addicted_label` for each user. Metric: **ROC AUC**.

## Data
- `train.csv` — 691,369 rows, 13 features + binary target (`addicted_label`, base rate ≈ 0.709)
- `test.csv` — 296,302 rows
- 9 numeric features (screen time, social media, gaming, sleep, notifications, etc.),
  3 categorical (`gender`, `stress_level`, `academic_work_impact`)
- Synthetic dataset with injected missingness (4–20% per column). Missing values are
  kept as NaN and handled natively by the gradient-boosting models.

## Approach (`src/`)
- **`common.py`** — feature engineering: ratios of activity to total screen time,
  awake/free-time budgets, weekend-vs-weekday gap, notifications/opens intensity,
  sleep interactions, and a per-row missing-value count.
- **`train.py`** — 5-fold stratified CV ensemble of three GBDTs:
  - LightGBM (2 seeds/fold, native categoricals & NaNs)
  - XGBoost (`hist`, category codes)
  - CatBoost (native categorical handling)
  - Blend weights found by maximizing OOF AUC (Nelder–Mead).

## Cross-validation
| model | OOF AUC |
|-------|---------|
| LightGBM (raw features) | 0.9637 |
| LightGBM (+ FE) | 0.9641 |
| Ensemble (LGB+XGB+CAT) | see `train.log` |

## Reproduce
```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost scipy
python src/train.py      # writes submission.csv
```
