# FraudShield — credit-card fraud detection

FraudShield is a runnable machine-learning project that compares logistic regression and random forest on the public European credit-card fraud dataset. A Hugging Face dataset mirror provides the CSV; the downloader verifies its SHA-256 before use. The Streamlit dashboard supports model comparison, threshold tuning, confusion-matrix review, and scoring a held-out transaction.

The dataset is highly imbalanced. The project reports average precision (area under the precision–recall curve), precision, recall, F1, and ROC-AUC instead of relying on accuracy alone. Training and evaluation use one reproducible 80/20 stratified holdout split. The test rows are not used to fit either model.

## Run it

Use Python 3.10 or newer.

```bash
git clone https://github.com/shrishti21-april/fraudshield-credit-card-fraud-detection.git
cd fraudshield-credit-card-fraud-detection
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the 151 MB CSV from Hugging Face and verifies its SHA-256. Internet access is required for the initial download. The CSV is stored in `~/.cache/fraudshield/` outside the project directory. Streamlit caches the data and trained models for the current app session.

To run evaluation without opening the dashboard:

```bash
python train.py
```

This prints the measured holdout results and writes them to `metrics.json`. A measured snapshot is included in this repository.

## What each file does

- `app.py` — interactive Streamlit dashboard.
- `fraudshield.py` — verified dataset download, stratified splitting, model definitions, and evaluation functions.
- `train.py` — command-line evaluation and JSON metrics export.
- `requirements.txt` — Python dependencies.

## Learn it in small steps

1. **Load the data:** the loader downloads the CSV from the Hugging Face mirror and verifies the file hash. `Class` is the label: `1` means fraud and `0` means legitimate.
2. **Inspect imbalance:** compare the number of fraud cases with all transactions. A model can look accurate by predicting “legitimate” for almost every row.
3. **Split before training:** `split_data()` creates a stratified holdout set. Stratification preserves the rare-fraud proportion in both partitions.
4. **Fit baselines:** logistic regression uses feature scaling and class weights. Random forest uses balanced bootstrap weights.
5. **Evaluate:** average precision summarizes the precision–recall curve. The dashboard also recalculates precision, recall, F1, and the confusion matrix for the selected alert threshold.
6. **Tune the threshold:** lower thresholds tend to catch more fraud and create more false alerts. The right threshold depends on operational costs and must be selected using validation data in a production workflow.
7. **Inspect one held-out case:** the dashboard scores a test transaction and reveals its true label only after the prediction, for a simple leakage-aware demo.

## Verified holdout results

With random state 42 and a stratified 80/20 split, the test set had 56,962 transactions, including 98 fraud cases. At a fixed 0.50 threshold, the random forest reached **0.849 average precision**, **0.895 precision**, **0.786 recall**, and **0.837 F1**. It flagged 9 legitimate transactions and missed 21 of the 98 fraud cases. The measured output is saved in `metrics.json`.

The class-weighted logistic-regression baseline reached 0.719 average precision and 0.918 recall at the same threshold, but precision was 0.061. This demonstrates why a fraud model must be evaluated using more than one metric.

## Dataset notes

The source dataset contains 284,807 transactions made by European cardholders in September 2013, including 492 fraud cases. Most input variables (`V1`–`V28`) are anonymized PCA components; `Time` and `Amount` are also included. The [Hugging Face dataset card](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection) identifies its mirror as MIT-licensed and says it was uploaded from the [Kaggle mlg-ulb/creditcardfraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). This historical dataset is for learning and benchmarking, not evidence that a model is ready to screen live payments.

## Resume-ready entry

**FraudShield | Credit-Card Fraud Detection** · Python, scikit-learn, Streamlit, pandas, Plotly

- Built an interactive fraud-detection app comparing class-weighted logistic regression and random forest on 284,807 anonymized transactions using a stratified 80/20 holdout split.
- Achieved 0.849 average precision, 0.895 precision, and 0.786 recall with random forest at a 0.50 threshold; evaluated the minority fraud class using precision–recall metrics and threshold-adjustable confusion matrices.

## Next improvements

- Add a train/validation/test split so threshold selection does not use the final test set.
- Add PR-curve plotting and cost-based threshold selection.
- Add tests and a data/model drift monitoring example.
- Add a safe, schema-validated upload flow for new transactions.
