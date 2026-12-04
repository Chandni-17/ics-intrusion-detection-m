"""Shared scoring function.

TEMPORARY VERSION written for Member B so work is not blocked.
When Member A pushes the real src/evaluate.py, compare its function name and
output keys with this one and adjust nsl_kdd.py if they differ.

Every dataset/model must return a dict with these keys, so the comparison
table and chart work for all datasets:
    dataset, model, accuracy, precision, recall, f1, confusion_matrix
"""
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)


def evaluate(model, X_test, y_test, name, model_name):
    pred = model.predict(X_test)
    result = {
        "dataset": name,
        "model": model_name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        # rows = true class, columns = predicted class; [[TN, FP], [FN, TP]]
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    print(f"\n{name} - {model_name}")
    for k in ("accuracy", "precision", "recall", "f1"):
        print(f"  {k:<9}: {result[k]:.4f}")
    print("  confusion matrix [[TN, FP], [FN, TP]]:", result["confusion_matrix"])
    return result
