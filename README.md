# Machine Learning Projects

This workspace contains two complete Python projects:

1. `credit_card_fraud_detection`
2. `drug_recommendation_system`

Each project includes:

- synthetic dataset generation so it works without external downloads
- a model training script
- saved artifact and evaluation reports
- a Streamlit app for interactive predictions

## Quick Start

From the workspace root:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run The Fraud Detection Project

```bash
cd credit_card_fraud_detection
python train_model.py
streamlit run app.py
```

## Run The Drug Recommendation Project

```bash
cd drug_recommendation_system
python train_model.py
streamlit run app.py
```

## Notes

- Both projects use generated sample data for demonstration and portfolio use.
- The drug recommendation project is not medical advice.
- The fraud detection project is not intended for production banking decisions without real-world validation, monitoring, and governance.
