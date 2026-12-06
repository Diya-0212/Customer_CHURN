"""Train and evaluate all churn models, then save artifacts for the Streamlit app.

Run:  python train_models.py
"""
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
DATA_PATH = BASE / "Churn_Modelling.csv"
ART = BASE / "artifacts"
ART.mkdir(exist_ok=True)
SEED = 42

# ---------------------------------------------------------------- data
df = pd.read_csv(DATA_PATH)
# RowNumber, CustomerId, Surname are identifiers: they carry no predictive information
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
X = df.drop(columns="Exited")
y = df["Exited"]

NUMERIC = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
CATEGORICAL = ["Geography", "Gender"]
BINARY = ["HasCrCard", "IsActiveMember"]  # already 0/1, passed through unchanged

# One stratified split, shared by every model. The test set is only used for the final report.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Churn rate  train={y_train.mean():.4f}  test={y_test.mean():.4f}")


def make_preprocessor():
    # Fitted on training data only (inside Pipeline / inside each CV fold)
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])


# ---------------------------------------------------------------- classical models
# class_weight="balanced" because only ~20% of customers churn
classical_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20,
                                            class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                            random_state=SEED, n_jobs=-1),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED),
}
pipelines = {name: Pipeline([("prep", make_preprocessor()), ("model", m)])
             for name, m in classical_models.items()}


def evaluate(name, y_true, y_pred, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return {
        "metrics": {
            "Model": name,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
            "F1-score": f1_score(y_true, y_pred),
            "ROC-AUC": roc_auc_score(y_true, y_score),
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "report": classification_report(y_true, y_pred, target_names=["Stayed", "Churned"]),
        "roc": (fpr, tpr),
    }


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results, cv_auc = {}, {}

for name, pipe in pipelines.items():
    print(f"\nTraining {name} ...")
    # 5-fold CV on the TRAINING data only -> used to pick the recommended model
    cv_auc[name] = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    pipe.fit(X_train, y_train)
    results[name] = evaluate(name, y_test, pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1])
    joblib.dump(pipe, ART / f"{name.split(' (')[0].lower().replace(' ', '_')}.joblib")

# feature importance for the tree-based models
for name in ["Decision Tree", "Random Forest"]:
    pipe = pipelines[name]
    names = [n.split("__")[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    results[name]["feature_importance"] = dict(zip(names, pipe.named_steps["model"].feature_importances_))

# ---------------------------------------------------------------- ANN (kept from the original project)
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

keras.utils.set_random_seed(SEED)


def build_ann(n_features):
    # Same architecture as the original experiments.ipynb: 64 -> 32 -> 1 (sigmoid), Adam lr=0.01
    model = keras.Sequential([
        keras.layers.Input(shape=(n_features,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def fit_ann(X_arr, y_arr):
    # Early stopping watches a validation slice of the TRAINING data (the original used the test set)
    n_neg, n_pos = np.bincount(y_arr)
    class_weight = {0: len(y_arr) / (2 * n_neg), 1: len(y_arr) / (2 * n_pos)}  # same as "balanced"
    model = build_ann(X_arr.shape[1])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    model.fit(X_arr, y_arr, validation_split=0.15, epochs=100, batch_size=32,
              callbacks=[stop], class_weight=class_weight, verbose=0)
    return model


print("\nTraining ANN ...")
ann_aucs = []
for tr_idx, va_idx in cv.split(X_train, y_train):
    prep = make_preprocessor().fit(X_train.iloc[tr_idx])
    ann = fit_ann(prep.transform(X_train.iloc[tr_idx]), y_train.iloc[tr_idx].to_numpy())
    p = ann.predict(prep.transform(X_train.iloc[va_idx]), verbose=0).ravel()
    ann_aucs.append(roc_auc_score(y_train.iloc[va_idx], p))
cv_auc["ANN"] = float(np.mean(ann_aucs))

ann_prep = make_preprocessor().fit(X_train)
ann_model = fit_ann(ann_prep.transform(X_train), y_train.to_numpy())
ann_proba = ann_model.predict(ann_prep.transform(X_test), verbose=0).ravel()
results["ANN"] = evaluate("ANN", y_test, (ann_proba >= 0.5).astype(int), ann_proba)
ann_model.save(ART / "ann_model.keras")
joblib.dump(ann_prep, ART / "ann_preprocessor.joblib")

# ---------------------------------------------------------------- comparison + recommendation
table = pd.DataFrame([r["metrics"] for r in results.values()]).set_index("Model")
table["CV ROC-AUC (train)"] = pd.Series(cv_auc)
table = table.sort_values("CV ROC-AUC (train)", ascending=False)

# Recommendation rule (decided before looking at test results):
# highest 5-fold CV ROC-AUC on the training data. ROC-AUC does not depend on the 0.5 threshold and is
# reliable with imbalanced classes. The test set is NOT used to choose.
recommended = table.index[0]

joblib.dump({
    "table": table, "results": results, "recommended": recommended,
    "feature_columns": list(X.columns), "numeric": NUMERIC, "categorical": CATEGORICAL, "binary": BINARY,
    "test_size": len(X_test), "train_size": len(X_train),
}, ART / "results.joblib")

pd.set_option("display.width", 200)
print("\n=== Model comparison (test metrics; sorted by CV ROC-AUC) ===")
print(table.round(4))
print(f"\nRecommended model: {recommended}")
for name, r in results.items():
    print(f"\n--- {name} ---\nConfusion matrix [[TN FP] [FN TP]]:\n{r['confusion_matrix']}\n{r['report']}")
print("\nSaved artifacts:", sorted(p.name for p in ART.iterdir()))
