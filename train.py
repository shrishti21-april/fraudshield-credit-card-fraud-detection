"""Run the reproducible model comparison and export measured metrics as JSON."""
import json
from pathlib import Path
from fraudshield import load_transactions, train_and_compare, evaluate_probabilities, select_threshold

X, y = load_transactions()
run = train_and_compare(X, y)
report = {"dataset":"public European credit-card fraud CSV (checksum verified)", "rows":int(len(y)),
    "fraud_rows":int(y.sum()), "split":"60/20/20 stratified train/validation/test", "random_state":42,
    "validation_model_ranking":[], "untouched_test_results":{}}
for _, row in run.ranking.iterrows():
    report["validation_model_ranking"].append({"model":row["Model"],"validation_pr_auc":float(row["Validation PR-AUC"])})
    name=row["Model"]; threshold=select_threshold(run.y_valid,run.validation_probabilities[name],"f1")
    metrics=evaluate_probabilities(run.y_test,run.test_probabilities[name],threshold)
    report["untouched_test_results"][name]={k:metrics[k] for k in ("average_precision","roc_auc","precision","recall","f1","f2","brier_score","threshold","false_alerts","missed_frauds","confusion_matrix")}
Path("metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2)); print("\nSaved metrics.json")
