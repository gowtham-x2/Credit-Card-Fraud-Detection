from pathlib import Path

import pandas as pd
import streamlit as st

from fraud_system import FEATURE_NAMES, load_artifact, load_metrics, load_or_create_dataset, predict_batch, predict_single, train_and_save

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

st.title("Credit Card Fraud Detection System")
st.caption("Portfolio-grade demo using generated transaction data and a trained fraud classifier.")

base_dir = Path(__file__).resolve().parent
artifact = load_artifact()
metrics = load_metrics()
dataset = load_or_create_dataset()

with st.sidebar:
    st.header("Model Actions")
    if st.button("Retrain Model", use_container_width=True):
        artifact, metrics = train_and_save()
        st.success("Model retrained and artifacts updated.")

    st.header("Model Summary")
    st.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
    st.metric("Average Precision", f"{metrics['average_precision']:.3f}")
    st.metric("Decision Threshold", f"{metrics['threshold']:.3f}")

left_column, right_column = st.columns([1.2, 1])

with left_column:
    st.subheader("Single Transaction Prediction")
    default_values = {
        "time_step": 35000,
        "amount": 120.0,
        "v1": 0.2,
        "v2": -0.1,
        "v3": 0.5,
        "v4": 0.1,
        "v5": -0.2,
        "v6": 0.0,
        "v7": 0.3,
        "v8": -0.4,
        "v9": 0.2,
        "v10": -0.1,
    }

    with st.form("single_prediction_form"):
        values: dict[str, float] = {}
        values["time_step"] = st.number_input("Time Step", min_value=0, max_value=172800, value=default_values["time_step"])
        values["amount"] = st.number_input("Transaction Amount", min_value=0.0, value=default_values["amount"], step=1.0)

        feature_columns = st.columns(2)
        for index, feature in enumerate(FEATURE_NAMES[2:]):
            with feature_columns[index % 2]:
                values[feature] = st.slider(
                    feature.upper(),
                    min_value=-5.0,
                    max_value=5.0,
                    value=float(default_values[feature]),
                    step=0.1,
                )

        submitted = st.form_submit_button("Predict Transaction Risk", use_container_width=True)

    if submitted:
        result = predict_single(values, artifact=artifact)
        st.metric("Fraud Probability", f"{result['fraud_probability']:.2%}")
        if result["prediction"] == 1:
            st.error("This transaction was flagged as potentially fraudulent.")
        else:
            st.success("This transaction was classified as legitimate.")

with right_column:
    st.subheader("Batch CSV Scoring")
    st.write("Upload a CSV with the required feature columns to score multiple transactions.")
    uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])
    if uploaded_file is not None:
        batch_frame = pd.read_csv(uploaded_file)
        missing_columns = [column for column in FEATURE_NAMES if column not in batch_frame.columns]
        if missing_columns:
            st.error(f"Missing columns: {', '.join(missing_columns)}")
        else:
            scored_frame = predict_batch(batch_frame, artifact=artifact)
            st.dataframe(scored_frame.head(20), use_container_width=True)
            st.download_button(
                "Download Scored CSV",
                scored_frame.to_csv(index=False).encode("utf-8"),
                file_name="fraud_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

    st.subheader("Sample Dataset Preview")
    st.dataframe(dataset.head(10), use_container_width=True)

st.subheader("Artifacts")
st.write(f"Model artifact: `{base_dir / 'models' / 'fraud_model.joblib'}`")
st.write(f"Metrics report: `{base_dir / 'reports' / 'metrics.json'}`")
st.write(f"Confusion matrix image: `{base_dir / 'reports' / 'confusion_matrix.png'}`")
