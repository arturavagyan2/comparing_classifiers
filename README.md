# Bank Marketing — Model Comparison

**Objective:** Prioritize customers most likely to subscribe to a term deposit using pre-call data.

**Models compared:** Logistic Regression, Decision Tree, Linear SVM, KNN  
**Primary metric:** ROC-AUC (also Accuracy, Precision, Recall, F1, PR-AUC)  
**Baselines:** Majority class, DummyClassifier

## Data & Prep
- Target `y`: yes/no → {1,0}
- Categorical: `job, marital, education, default, housing, loan, contact, month, day_of_week, poutcome`
- Numeric: `age, campaign, pdays, previous`
- Special: `pdays==999 → NaN`, add `prev_contacted`
- **Leakage:** drop `duration` (known only post-call)
- Encoding: One-Hot (categoricals), impute+scale (numerics) via ColumnTransformer

## Results (Test Set)
- **Champion:** Logistic Regression (C=0.5) — best ROC-AUC/PR-AUC and interpretable
- Decision Tree & Linear SVM close behind; KNN slower and weaker in one-hot space

## Outputs (created by notebook)
- `model_outputs/final_model_comparison.csv`
- `model_outputs/threshold_sweep.csv`
- `model_outputs/profit_curve.csv`
- `model_outputs/logreg_best.joblib`