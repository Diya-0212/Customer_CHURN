# Customer Churn Prediction & Analytics Dashboard

Predicts which bank customers are likely to leave (`Exited = 1`), compares five supervised models
(Logistic Regression, Decision Tree, Random Forest, SVM, and the original ANN) and presents everything in a Streamlit dashboard.

## Project files

| File | Purpose |
|---|---|
| `Churn_Modelling.csv` | Dataset (10,000 customers, 14 columns) |
| `eda.ipynb` | EDA, data-cleaning decisions, preprocessing and split (runs on its own) |
| `train_models.py` | Trains + evaluates all models, saves everything to `artifacts/` |
| `app.py` | Streamlit dashboard (loads from `artifacts/`; nothing is retrained) |
| `artifacts/` | Generated: 4 sklearn pipelines (`*.joblib`), `ann_model.keras`, `ann_preprocessor.joblib`, `results.joblib` (metrics, ROC curves, confusion matrices) |
| `.streamlit/config.toml` | Dashboard colour theme |
| `experiments.ipynb`, `prediction.ipynb`, `salaryregression.ipynb` | Original notebooks, left unchanged (see "Legacy files") |

## Setup and run (in this order)

Use Python 3.10 – 3.12 in a fresh virtual environment.

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python train_models.py           # 1. trains all models, saves artifacts/ (about 2 minutes)
streamlit run app.py             # 2. launches the dashboard at http://localhost:8501
jupyter notebook eda.ipynb       # optional: open the EDA notebook (independent of the other steps)
```

Re-run `python train_models.py` whenever you change the data, the models or your Python/scikit-learn/TensorFlow version.
The saved `.joblib`/`.keras` files should be loaded with the same library versions that created them.

## Preprocessing (identical for all models)

- Dropped identifier columns: `RowNumber`, `CustomerId`, `Surname`.
- Numeric (`CreditScore, Age, Tenure, Balance, NumOfProducts, EstimatedSalary`): `StandardScaler`.
- `Geography`, `Gender`: `OneHotEncoder(handle_unknown="ignore")`. Unseen categories do not crash predictions.
- `HasCrCard`, `IsActiveMember`: already 0/1, passed through.
- Stratified 80/20 split (`random_state=42`). Preprocessing sits inside a scikit-learn `Pipeline`, so it is fitted on training data only.

## Evaluation procedure

1. Each model is scored with 5-fold stratified cross-validation on the **training set**. The mean ROC-AUC picks the recommended model.
2. Each model is then scored **once** on the untouched test set (2,000 customers). Test results are for reporting only.
3. `class_weight="balanced"` is used (only ~20% of customers churn). Class decision threshold: 0.5.

## Results (test set, from `train_models.py`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC (train) |
|---|---|---|---|---|---|---|
| Random Forest | 0.845 | 0.616 | 0.634 | 0.625 | 0.859 | 0.856 |
| SVM (RBF) | 0.788 | 0.485 | 0.735 | 0.585 | 0.855 | 0.849 |
| ANN | 0.817 | 0.537 | 0.717 | 0.614 | 0.852 | 0.838 |
| Decision Tree | 0.770 | 0.461 | 0.767 | 0.576 | 0.838 | 0.830 |
| Logistic Regression | 0.714 | 0.387 | 0.700 | 0.499 | 0.777 | 0.766 |

**Recommended: Random Forest**, with the highest cross-validated ROC-AUC (chosen without using the test set), and also the best test F1 and ROC-AUC.
Models with higher recall (Decision Tree, SVM) catch more churners but wrongly flag many more loyal customers.
These numbers were reproducible across two consecutive runs on the same machine; small differences (especially for the ANN) are possible on other machines or library versions.

## What was fixed compared with the original project

- **Test-set leakage in the ANN:** the original notebook passed the *test set* as `validation_data` for early stopping. The ANN now uses a validation slice of the training data.
- **Artifact clash:** `salaryregression.ipynb` overwrote `scaler.pkl`, `label_encoder_gender.pkl` and `onehot_encoder_geo.pkl` with versions fitted for a different task (it removes `EstimatedSalary` and keeps `Exited`, yet still has 12 columns, so no error would be raised). The new workflow keeps its own artifacts in `artifacts/`.
- **Unseen categories:** the original `OneHotEncoder()` had no `handle_unknown`, so a new category would crash the app. Fixed.
- `app.py` defaults (e.g. credit score 0, age slider starting at 18) were replaced with realistic defaults and ranges.

The original ANN architecture (64 → 32 → 1, Adam lr 0.01) is unchanged.

## Legacy files

`experiments.ipynb`, `prediction.ipynb` and `salaryregression.ipynb` are kept as they were, but the app no longer uses `model.h5`, `scaler.pkl`, `label_encoder_gender.pkl` or `onehot_encoder_geo.pkl`.
`prediction.ipynb` still needs those old files to run.

## Limitations

One static snapshot of 10,000 customers, limited features (no transactions or service history), imbalanced target,
a fixed 0.5 threshold, light hyperparameter tuning, and correlation rather than causation. Gender and Geography are used as features,
which a real deployment would need to review for fairness. Predictions are estimates, not guarantees.
