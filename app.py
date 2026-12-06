"""Customer Churn Analytics dashboard.

Run order:  python train_models.py   then   streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
ART = BASE / "artifacts"
STAY_COLOR, CHURN_COLOR = "#4C78A8", "#E45756"
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "SVM (RBF)": "svm.joblib",
}

st.set_page_config(page_title="Customer Churn Analytics", page_icon="📉", layout="wide")
st.markdown("""
<style>
[data-testid="stMetric"] {background:#F3F6FB; border-left:5px solid #3B6FD4; padding:14px 18px; border-radius:8px;}
[data-testid="stMetricLabel"] {font-size:0.9rem; color:#4B5563;}
[data-testid="stMetricValue"] {font-size:1.8rem; font-weight:700; color:#1F2937;}
h1, h2, h3 {color:#1F2937;}
.note {background:#FFF8E5; border-left:5px solid #F2A900; padding:12px 16px; border-radius:6px;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ cached loading
@st.cache_data
def load_data():
    df = pd.read_csv(BASE / "Churn_Modelling.csv").drop(columns=["RowNumber", "CustomerId", "Surname"])
    df["Status"] = df["Exited"].map({0: "Stayed", 1: "Churned"})
    return df


@st.cache_resource
def load_artifacts():
    results = joblib.load(ART / "results.joblib")
    models = {name: joblib.load(ART / f) for name, f in MODEL_FILES.items()}
    from tensorflow import keras  # imported here so the app starts fast if TF is slow to load
    ann = keras.models.load_model(ART / "ann_model.keras")
    ann_prep = joblib.load(ART / "ann_preprocessor.joblib")
    return results, models, (ann_prep, ann)


def predict_one(name, row, models, ann):
    """Return (predicted class, churn probability) for one customer row."""
    if name == "ANN":
        prep, net = ann
        proba = float(net.predict(prep.transform(row), verbose=0).ravel()[0])
        return int(proba >= 0.5), proba
    pipe = models[name]
    return int(pipe.predict(row)[0]), float(pipe.predict_proba(row)[0, 1])


df = load_data()
if not (ART / "results.joblib").exists():
    st.error("Trained models not found. Run `python train_models.py` first, then restart the app.")
    st.stop()
res, models, ann = load_artifacts()
table, results = res["table"], res["results"]
recommended = res["recommended"]

# ------------------------------------------------------------------ sidebar navigation
st.sidebar.title("📉 Churn Analytics")
page = st.sidebar.radio("Navigate", ["Overview", "Exploratory Data Analysis", "Model Comparison",
                                     "Predict Customer Churn", "Methodology & Limitations"])
st.sidebar.markdown("---")
st.sidebar.caption("Bank customer churn project\n\nDataset: 10,000 customers, 3 countries")


def churn_rate_by(data, col):
    return (data.groupby(col)["Exited"].mean() * 100).reset_index(name="Churn rate (%)")


# ================================================================== A. OVERVIEW
if page == "Overview":
    st.title("Customer Churn Prediction")
    st.caption("Predicting which bank customers are likely to leave, and comparing machine-learning models.")

    total, churned = len(df), int(df["Exited"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{total:,}")
    c2.metric("Churned customers", f"{churned:,}")
    c3.metric("Churn rate", f"{churned / total:.1%}")
    c4.metric("Predictive features", df.shape[1] - 2)  # minus target and the Status helper column

    st.subheader("Business problem")
    st.write(
        "Keeping an existing customer is generally cheaper than winning a new one. "
        "If the bank can identify customers who are likely to leave, the retention team can contact them "
        "*before* they go. This project analyses a dataset of 10,000 bank customers (France, Germany, Spain), "
        "trains several classification models to predict whether a customer **exits**, "
        "and compares them using metrics suited to an imbalanced problem (only ~20% of customers churn)."
    )
    left, right = st.columns([1, 1])
    with left:
        fig = px.pie(df, names="Status", hole=0.55, color="Status",
                     color_discrete_map={"Stayed": STAY_COLOR, "Churned": CHURN_COLOR})
        fig.update_layout(title="Stayed vs churned", margin=dict(t=50, b=10), template="plotly_white")
        st.plotly_chart(fig)
    with right:
        st.markdown("#### Project at a glance")
        st.markdown(
            f"- **Target:** `Exited` (1 = customer left the bank)\n"
            f"- **Models compared:** Logistic Regression, Decision Tree, Random Forest, SVM, ANN\n"
            f"- **Recommended model:** **{recommended}** "
            f"(CV ROC-AUC {table.loc[recommended, 'CV ROC-AUC (train)']:.3f}, "
            f"test ROC-AUC {table.loc[recommended, 'ROC-AUC']:.3f})\n"
            f"- **Train / test split:** {res['train_size']:,} / {res['test_size']:,} customers (stratified)"
        )
        st.info("Use the sidebar to explore the data, compare models, or predict churn for a customer.")
    with st.expander("Preview the dataset"):
        st.dataframe(df.drop(columns="Status").head(20))

# ================================================================== B. EDA
elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")

    f1, f2, f3 = st.columns(3)
    geos = f1.multiselect("Geography", sorted(df["Geography"].unique()), default=sorted(df["Geography"].unique()))
    genders = f2.multiselect("Gender", sorted(df["Gender"].unique()), default=sorted(df["Gender"].unique()))
    age_lo, age_hi = f3.slider("Age range", int(df.Age.min()), int(df.Age.max()),
                               (int(df.Age.min()), int(df.Age.max())))
    d = df[df["Geography"].isin(geos) & df["Gender"].isin(genders) & df["Age"].between(age_lo, age_hi)]

    if d.empty:
        st.warning("No customers match these filters. Please widen the selection.")
        st.stop()

    k1, k2, k3 = st.columns(3)
    k1.metric("Customers in selection", f"{len(d):,}")
    k2.metric("Churned", f"{int(d['Exited'].sum()):,}")
    k3.metric("Churn rate", f"{d['Exited'].mean():.1%}", delta=f"{(d['Exited'].mean() - df['Exited'].mean()) * 100:+.1f} pts vs all",
              delta_color="inverse")
    if len(d) < 100:
        st.caption("⚠️ Small selection: percentages can be unreliable.")

    tab1, tab2, tab3, tab4 = st.tabs(["Categorical features", "Numerical features", "Churn by age", "Correlation"])

    with tab1:
        col = st.selectbox("Feature", ["Geography", "Gender", "NumOfProducts", "IsActiveMember", "HasCrCard", "Tenure"])
        rate = churn_rate_by(d, col)
        rate[col] = rate[col].astype(str)
        counts = d.groupby(col).size().reset_index(name="Customers")
        counts[col] = counts[col].astype(str)
        rate = rate.merge(counts, on=col)
        fig = px.bar(rate, x=col, y="Churn rate (%)", text=rate["Churn rate (%)"].round(1).astype(str) + "%",
                     hover_data=["Customers"], color_discrete_sequence=[CHURN_COLOR])
        fig.add_hline(y=d["Exited"].mean() * 100, line_dash="dash", line_color="grey",
                      annotation_text="selection average")
        fig.update_layout(template="plotly_white", title=f"Churn rate by {col}")
        st.plotly_chart(fig)
        top = rate.loc[rate["Churn rate (%)"].idxmax()]
        st.caption(f"💡 Highest churn in this selection: **{col} = {top[col]}** at {top['Churn rate (%)']:.1f}% "
                   f"({int(top['Customers']):,} customers). Dashed line = average churn rate of the selection.")
        if col == "NumOfProducts":
            st.caption("Customers with 3–4 products are few, so treat those bars with care.")

    with tab2:
        col = st.selectbox("Feature", ["Age", "Balance", "CreditScore", "EstimatedSalary", "Tenure"])
        fig = px.histogram(d, x=col, color="Status", barmode="overlay", opacity=0.65, nbins=30,
                           color_discrete_map={"Stayed": STAY_COLOR, "Churned": CHURN_COLOR})
        fig.update_layout(template="plotly_white", title=f"{col} distribution: stayed vs churned")
        st.plotly_chart(fig)
        means = d.groupby("Status")[col].mean()
        if len(means) == 2:
            st.caption(f"💡 Average {col}: churned **{means['Churned']:,.1f}** vs stayed **{means['Stayed']:,.1f}**.")
        if col == "Balance":
            st.caption("The spike at 0 is customers with an empty balance – a valid value, not missing data.")

    with tab3:
        bands = pd.cut(d["Age"], [17, 30, 40, 50, 60, 100], labels=["18-30", "31-40", "41-50", "51-60", "60+"])
        r = (d.groupby(bands, observed=True)["Exited"].mean() * 100).reset_index(name="Churn rate (%)")
        r = r.rename(columns={"Age": "Age band"})
        fig = px.bar(r, x="Age band", y="Churn rate (%)", text=r["Churn rate (%)"].round(1).astype(str) + "%",
                     color_discrete_sequence=[CHURN_COLOR])
        fig.update_layout(template="plotly_white", title="Churn rate by age band")
        st.plotly_chart(fig)
        st.caption("💡 Age is one of the strongest signals in the data: churn is low for young customers and "
                   "much higher for customers in their 40s and 50s.")

    with tab4:
        corr = df.assign(Gender=(df["Gender"] == "Female").astype(int)).drop(columns=["Geography", "Status"]).corr()
        fig = px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(title="Correlation matrix (full dataset, Gender: Female = 1)")
        st.plotly_chart(fig)
        st.caption("💡 `Exited` correlates most with Age (positive), IsActiveMember (negative) and Balance (positive). "
                   "No two input features are strongly correlated, so multicollinearity is not a concern. "
                   "Correlation only measures *linear* relationships: NumOfProducts has a U-shaped link to churn that this misses.")

# ================================================================== C. MODEL COMPARISON
elif page == "Model Comparison":
    st.title("Model Comparison")
    st.caption(f"All metrics below are measured on the same held-out test set of {res['test_size']:,} customers, "
               "using a 0.5 decision threshold.")

    metric = st.selectbox("Sort / compare by", ["ROC-AUC", "F1-score", "Recall", "Precision", "Accuracy",
                                                "CV ROC-AUC (train)"])
    shown = table.sort_values(metric, ascending=False)
    st.dataframe(shown.style.format("{:.3f}").highlight_max(axis=0, color="#CFE8CF"))

    st.success(
        f"**Recommended model: {recommended}.** It has the highest 5-fold cross-validated ROC-AUC on the *training* data "
        f"({table.loc[recommended, 'CV ROC-AUC (train)']:.3f}), so it was chosen without looking at the test set. "
        f"Test-set results: ROC-AUC {table.loc[recommended, 'ROC-AUC']:.3f}, F1 {table.loc[recommended, 'F1-score']:.3f}, "
        f"recall {table.loc[recommended, 'Recall']:.3f}. "
        "ROC-AUC is used because it does not depend on a threshold and is reliable when classes are imbalanced."
    )
    st.caption("Recall matters for churn: a missed churner (false negative) costs more than an unnecessary retention call. "
               "Models with higher recall catch more churners but flag more loyal customers by mistake (lower precision).")

    long = table.reset_index().melt(id_vars="Model",
                                    value_vars=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
                                    var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group", color_discrete_sequence=px.colors.qualitative.Safe)
    fig.update_layout(template="plotly_white", title="All metrics by model", yaxis_range=[0, 1])
    st.plotly_chart(fig)

    st.subheader("Confusion matrix")
    names = list(table.index)
    chosen = st.selectbox("Model", names, index=names.index(recommended))
    cm = results[chosen]["confusion_matrix"]
    labels = ["Stayed", "Churned"]
    fig = px.imshow(cm, x=[f"Predicted {l}" for l in labels], y=[f"Actual {l}" for l in labels],
                    text_auto=True, color_continuous_scale="Blues", aspect="auto")
    fig.update_layout(template="plotly_white", title=f"{chosen}: confusion matrix (test set)")
    cc1, cc2 = st.columns([3, 2])
    cc1.plotly_chart(fig)
    tn, fp, fn, tp = cm.ravel()
    cc2.markdown(
        f"- **True negatives:** {tn} (stayed, predicted stayed)\n"
        f"- **False positives:** {fp} (stayed, flagged as churn)\n"
        f"- **False negatives:** {fn} (churned, missed)\n"
        f"- **True positives:** {tp} (churned, caught)\n\n"
        f"The model catches **{tp / (tp + fn):.0%}** of real churners."
    )
    with st.expander("Classification report"):
        st.code(results[chosen]["report"])

    st.subheader("ROC curve")
    fig = go.Figure()
    for i, name in enumerate(names):
        fpr, tpr = results[name]["roc"]
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {table.loc[name, 'ROC-AUC']:.3f})",
                                 line=dict(width=4 if name == chosen else 2, color=px.colors.qualitative.Safe[i])))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(dash="dash", color="grey")))
    fig.update_layout(template="plotly_white", xaxis_title="False positive rate", yaxis_title="True positive rate",
                      title="ROC curves (test set; selected model in bold)")
    st.plotly_chart(fig)
    st.caption("The closer a curve is to the top-left corner, the better. AUC = 0.5 is random guessing, 1.0 is perfect.")

    st.subheader("Feature importance (tree-based models)")
    tree_choice = st.radio("Model", ["Random Forest", "Decision Tree"], horizontal=True)
    imp = pd.Series(results[tree_choice]["feature_importance"]).sort_values()
    fig = px.bar(imp, orientation="h", color_discrete_sequence=[STAY_COLOR])
    fig.update_layout(template="plotly_white", showlegend=False, xaxis_title="Importance", yaxis_title="",
                      title=f"{tree_choice}: feature importance")
    st.plotly_chart(fig)
    st.caption("Importance = how much a feature reduces impurity across the tree(s). It shows what the model *uses*, "
               "not a cause of churn. One-hot columns such as Geography_Germany are shown separately.")

# ================================================================== D. PREDICT
elif page == "Predict Customer Churn":
    st.title("Predict Customer Churn")
    model_name = st.selectbox("Model", list(table.index), index=list(table.index).index(recommended),
                              help="The recommended model is selected by default.")
    with st.form("customer_form"):
        a, b, c = st.columns(3)
        geography = a.selectbox("Geography", sorted(df["Geography"].unique()))
        gender = b.selectbox("Gender", sorted(df["Gender"].unique()))
        age = c.slider("Age", 18, 92, 40)
        credit_score = a.slider("Credit score", 350, 850, 650)
        tenure = b.slider("Tenure (years)", 0, 10, 5)
        products = c.slider("Number of products", 1, 4, 1)
        balance = a.number_input("Balance", min_value=0.0, value=75000.0, step=1000.0)
        salary = b.number_input("Estimated salary", min_value=0.0, value=100000.0, step=1000.0)
        has_card = c.selectbox("Has credit card", ["Yes", "No"])
        active = a.selectbox("Is active member", ["Yes", "No"])
        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "CreditScore": credit_score, "Geography": geography, "Gender": gender, "Age": age, "Tenure": tenure,
            "Balance": balance, "NumOfProducts": products, "HasCrCard": int(has_card == "Yes"),
            "IsActiveMember": int(active == "Yes"), "EstimatedSalary": salary,
        }])[res["feature_columns"]]
        label, proba = predict_one(model_name, row, models, ann)

        r1, r2 = st.columns([1, 1])
        with r1:
            if label == 1:
                st.error(f"### Likely to churn\nEstimated churn probability: **{proba:.1%}**")
            else:
                st.success(f"### Likely to stay\nEstimated churn probability: **{proba:.1%}**")
            st.caption(f"Model used: {model_name}")
        with r2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=proba * 100, number={"suffix": "%"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": CHURN_COLOR if label else STAY_COLOR},
                       "threshold": {"line": {"color": "black", "width": 3}, "value": 50}}))
            fig.update_layout(height=230, margin=dict(t=20, b=10, l=20, r=20))
            st.plotly_chart(fig)

        if model_name == "SVM (RBF)":
            st.caption("SVM note: its probability is a separate estimate (Platt scaling), so it can sometimes sit on the "
                       "other side of 50% from the class label. The class label comes from the SVM decision boundary.")

        st.markdown('<div class="note"><b>Please note:</b> this is a statistical estimate from a model trained on 10,000 '
                    'historical customers, not a guarantee. Use it to prioritise attention, not to make decisions '
                    'about a person on its own.</div>', unsafe_allow_html=True)

        with st.expander("What does each model say about this customer?"):
            rows = []
            for name in table.index:
                lab, p = predict_one(name, row, models, ann)
                rows.append({"Model": name, "Prediction": "Churn" if lab else "Stay", "Churn probability": f"{p:.1%}"})
            st.dataframe(pd.DataFrame(rows), hide_index=True)

# ================================================================== E. METHODOLOGY
else:
    st.title("Methodology & Limitations")
    st.subheader("Workflow")
    st.markdown("""
1. **Data check:** 10,000 rows, no missing values, no duplicates.
2. **Cleaning:** `RowNumber`, `CustomerId`, `Surname` dropped (identifiers, no predictive meaning). No outliers removed: all values are valid.
3. **Preprocessing:** numeric features standardised; `Geography` and `Gender` one-hot encoded (unseen categories are ignored safely); `HasCrCard` and `IsActiveMember` kept as 0/1.
4. **Split:** 80% train / 20% test, **stratified** on `Exited`, fixed random seed.
5. **Models:** Logistic Regression, Decision Tree (max depth 5), Random Forest (300 trees), SVM with RBF kernel, and the original ANN (64 → 32 → 1 neurons). `class_weight="balanced"` is used because only ~20% of customers churn.
6. **Model selection:** 5-fold stratified cross-validation on the training data only; the best mean ROC-AUC gives the recommended model.
7. **Final evaluation:** every model is scored once on the untouched test set (accuracy, precision, recall, F1, ROC-AUC, confusion matrix).
""")
    st.subheader("Preventing data leakage")
    st.markdown("""
- Scaler and encoder live **inside** a scikit-learn pipeline, so they are fitted on training data only (and re-fitted in each CV fold).
- The test set is never used for tuning or model choice. The ANN's early stopping uses a validation slice of the *training* data.
- The app loads the exact pipelines saved by `train_models.py`.
""")
    st.subheader("Limitations")
    st.markdown("""
- **Single, static snapshot:** 10,000 customers from three countries; no time dimension, so we cannot model *when* customers leave.
- **Simplified data:** the dataset is a public teaching-style dataset (possibly synthetic); features are limited (no transactions, complaints or service history), and results may not transfer to a real bank.
- **Imbalance:** only ~20% churners, so precision/recall trade off. A 0.5 threshold was used; a bank could choose a different threshold depending on the cost of missing a churner.
- **Small groups:** customers with 3–4 products are few (326), so estimates for them are less reliable.
- **Correlation, not causation:** feature importance shows what the model uses, not what *causes* churn.
- **Limited tuning:** hyperparameters were set to sensible fixed values rather than searched extensively, so scores could improve slightly with more tuning.
- **Fairness:** `Gender` and `Geography` are included as features; a real deployment would need a fairness and legal review.
""")
