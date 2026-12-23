# FraudShield — fraud detection and threshold evaluation

FraudShield is a Streamlit risk-analysis lab for the public, anonymized European credit-card fraud dataset. It compares four scikit-learn model families, selects alert thresholds using a validation partition, then reports performance on a separate untouched test partition.

## What is included

- Four model families: class-weighted logistic regression, random forest, Extra Trees, and histogram gradient boosting.
- A presentation-ready Streamlit dashboard with separate Overview, Model comparison, Score transactions, and Methodology tabs.
- Stratified, disjoint **60% train / 20% validation / 20% test** split with fixed random seed.
- Validation-only operating threshold selection: F1, target recall, illustrative false-positive/false-negative costs, or a fixed 0.50 baseline.
- Rare-event metrics: average precision (PR-AUC), ROC-AUC, precision, recall, F1, F2, Brier score, false alerts, and missed frauds.
- Confusion matrix and precision–recall / ROC curves on test predictions.
- Schema-checked CSV scoring with a downloadable prediction file.
- Feature-signal view for models that expose coefficients or built-in feature importance.
- Checksum verification of the public CSV before it enters the local cache.
- Automated unit tests and GitHub Actions CI.

## Run locally

Use Python 3.10 or newer. The first run downloads the public dataset (about 144 MB) and trains four models; allow some time for it to finish.

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Run tests and generate metrics

```bash
pytest -q
python train.py
```

`train.py` downloads/validates the dataset, fits the models, and writes measured results to `metrics.json`. The file is ignored by Git by default so you don't accidentally commit stale metrics. Use the values from your own run if you add numbers to your CV.

## How threshold evaluation works

Training data fits each model. Validation data ranks candidate models and selects an operating threshold. The final test partition is kept separate from both fitting and threshold selection. The UI reports final test metrics after you choose the model and policy.

Threshold options use validation labels and probabilities:

- **Validation F1 optimum:** maximizes F1 on validation predictions.
- **Target validation recall:** picks the highest threshold that meets the selected validation recall target.
- **Cost-sensitive validation:** minimizes the supplied relative false-alert and missed-fraud costs on validation data.
- **Fixed 0.50:** baseline threshold.

The cost units are user-supplied examples, not estimates of real financial loss. Do not keep changing policies based on the displayed final test results; that would turn the test set into another tuning set.

## Score new rows from CSV

Use the app's **Score a CSV of new transactions** section. The CSV must contain the same numeric feature columns as the public training dataset (`Time`, `Amount`, and `V1`–`V28`). The `Class` label is optional and is dropped if present. The uploader rejects missing/extra columns, blanks, and non-numeric values. It adds `fraud_probability` and a threshold-based `decision` column to the downloadable output.

Only use the public demo data in a public showcase. Do not upload real payment card details, personal data, or confidential transaction records to an exposed demo.

## Data source and limitations

The app downloads the anonymized historical European credit-card dataset from [the Hugging Face dataset mirror](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection). It checks the CSV against the SHA-256 digest pinned in `fraudshield.py` before use. The dataset has 284,807 rows and 492 positive fraud labels. `V1`–`V28` are transformed features; their original meanings are not available.

This is an educational benchmark, not a production payment screening system. Its historical sample does not show live performance or establish fairness, causal factors, regulatory readiness, or operational suitability. A real service needs permitted current data, independent validation, calibration review, access controls, monitoring, incident procedures, and human oversight.

## Project structure

```text
FraudShield/
├── app.py                    # Streamlit dashboard
├── fraudshield.py            # Data, models, splits, metrics, threshold and CSV validation
├── train.py                  # Reproducible metrics export
├── tests/                    # Unit tests
├── .github/workflows/tests.yml
├── requirements.txt
└── README.md
```

## Resume entry

**FraudShield — Fraud Detection & Risk Evaluation** | Python, scikit-learn, Streamlit, pandas, Plotly

- Built a Streamlit fraud-risk lab comparing four classifier families on a checksum-verified public dataset, with stratified train/validation/test partitions and validation-selected alert thresholds.
- Added PR-AUC/ROC-AUC, precision/recall/F1/F2, cost-sensitive threshold analysis, confusion-matrix and curve visualizations, and schema-validated CSV scoring.

Add exact metric values only after running `python train.py`; name the metric and say they come from the held-out test partition. Do not describe this as deployed or live fraud prevention.
