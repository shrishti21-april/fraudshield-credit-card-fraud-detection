from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from fraudshield import load_transactions, train_and_compare, evaluate_model

st.set_page_config(page_title="FraudShield | Transaction Risk Lab", page_icon="🛡️", layout="wide")
st.title("FraudShield")
st.caption("Credit-card fraud detection · imbalanced-learning lab")
st.info(
    "This demo uses anonymized PCA transaction features from a public credit-card fraud dataset. "
    "It is an educational prototype, not a production payment-screening system."
)

@st.cache_data(show_spinner="Downloading and validating the public dataset…")
def get_data():
    return load_transactions()

@st.cache_resource(show_spinner="Training and evaluating models on a stratified holdout split…")
def get_run(X, y):
    return train_and_compare(X, y)

try:
    X, y = get_data()
    run = get_run(X, y)
except Exception as exc:
    st.error(f"Could not load or train the project: {exc}")
    st.code("pip install -r requirements.txt\nstreamlit run app.py")
    st.stop()

fraud_count = int(y.sum())
legit_count = int((y == 0).sum())
fraud_rate = 100 * fraud_count / len(y)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Transactions", f"{len(y):,}")
col2.metric("Fraud cases", f"{fraud_count:,}")
col3.metric("Legitimate cases", f"{legit_count:,}")
col4.metric("Fraud prevalence", f"{fraud_rate:.3f}%")

st.subheader("Model comparison")
st.write("Models are ranked by average precision (area under the precision–recall curve), which is more informative than accuracy for rare fraud cases.")
rank = run.ranking.copy()
rank["Average precision (PR-AUC)"] = rank["Average precision (PR-AUC)"].map(lambda x: f"{x:.4f}")
rank["ROC-AUC"] = rank["ROC-AUC"].map(lambda x: f"{x:.4f}")
for col in ["Precision @ 0.50", "Recall @ 0.50", "F1 @ 0.50"]:
    rank[col] = rank[col].map(lambda x: f"{x:.4f}")
st.dataframe(rank, use_container_width=True, hide_index=True)

model_names = list(run.models.keys())
best = str(run.ranking.iloc[0]["Model"])
selected_name = st.selectbox("Choose a model", model_names, index=model_names.index(best))
model = run.models[selected_name]
threshold = st.slider("Fraud alert threshold", min_value=0.01, max_value=0.99, value=0.50, step=0.01,
                      help="Lower thresholds usually catch more fraud while increasing false alerts.")
metrics = evaluate_model(model, run.X_test, run.y_test, threshold)

st.subheader("Holdout performance at selected threshold")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Average precision (PR-AUC)", f"{metrics['average_precision']:.4f}")
m2.metric("Precision", f"{metrics['precision']:.3f}")
m3.metric("Recall", f"{metrics['recall']:.3f}")
m4.metric("F1", f"{metrics['f1']:.3f}")
cm = metrics["confusion_matrix"]
fig_cm = go.Figure(data=go.Heatmap(
    z=cm, x=["Predicted legitimate", "Predicted fraud"], y=["Actual legitimate", "Actual fraud"],
    colorscale="Blues", text=cm, texttemplate="%{text}", showscale=True,
))
fig_cm.update_layout(title="Confusion matrix", xaxis_title="Prediction", yaxis_title="Ground truth", height=380)
st.plotly_chart(fig_cm, use_container_width=True)

st.subheader("Score a held-out transaction")
st.write("Choose a row from the untouched test split. The original labels are hidden until you expand the verification panel.")
row_id = st.number_input("Test-row number", min_value=0, max_value=len(run.X_test)-1, value=0, step=1)
row_index = int(row_id)
transaction = run.X_test.iloc[[row_index]]
probability = float(model.predict_proba(transaction)[0, 1])
predicted_fraud = probability >= threshold
result_col, prob_col = st.columns(2)
result_col.metric("Model decision", "FRAUD ALERT" if predicted_fraud else "Likely legitimate")
prob_col.metric("Fraud probability", f"{probability:.2%}")
with st.expander("Reveal ground truth for this test example"):
    actual = int(run.y_test.iloc[row_index])
    st.write("Actual label: **Fraud**" if actual == 1 else "Actual label: **Legitimate**")
    st.caption("Test examples are not used to fit the selected model.")

with st.expander("Dataset and responsible-use notes"):
    st.markdown(
        "- Source: [Hugging Face dataset mirror](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection), SHA-256 verified before loading.\n"
        "- The CSV contains 284,807 anonymized historical card transactions and 492 fraud labels.\n"
        "- Inputs include time, amount, and PCA-transformed variables V1–V28.\n"
        "- Fraud is a tiny minority class, so accuracy alone can hide poor fraud detection.\n"
        "- This historical dataset is for learning. A real payment system needs current data, cost-aware thresholding, monitoring, privacy controls, and human review."
    )
