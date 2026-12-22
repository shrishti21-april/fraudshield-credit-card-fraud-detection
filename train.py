"""Download the dataset, compare models, and save verified holdout metrics."""
import json
from pathlib import Path

from fraudshield import load_transactions, train_and_compare, evaluate_model

X, y = load_transactions()
run = train_and_compare(X, y)
report = {
    "dataset": "European credit-card fraud dataset, Hugging Face mirror (SHA-256 verified)",
    "rows": int(len(y)),
    "fraud_rows": int(y.sum()),
    "test_rows": int(len(run.y_test)),
    "test_fraud_rows": int(run.y_test.sum()),
    "random_state": 42,
    "split": "80/20 stratified holdout",
    "models_at_threshold_0.50": {},
}
for name, model in run.models.items():
    metrics = evaluate_model(model, run.X_test, run.y_test)
    report["models_at_threshold_0.50"][name] = {
        key: metrics[key] for key in ["average_precision", "roc_auc", "precision", "recall", "f1", "confusion_matrix"]
    }
Path("metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
print("\nSaved metrics.json")
