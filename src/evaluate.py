import os
import matplotlib
matplotlib.use("Agg")  # save plots to files; no pop-up window needed
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
)


def evaluate_model(y_true, y_pred, model_name, dataset_name, results_dir="results"):
    """Print and return the evaluation metrics, and save a confusion matrix image.

    y_true: the real labels (0 = normal, 1 = attack)
    y_pred: the labels predicted by the model (0 or 1)
    """
    # Confusion matrix layout for labels [0, 1]:
    #   [[TN, FP],
    #    [FN, TP]]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "dataset": dataset_name,
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        # False-positive rate = normal sessions wrongly flagged as attacks
        "fpr": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    print(f"\n=== {model_name} on {dataset_name} ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1']:.4f}")
    print(f"FPR      : {metrics['fpr']:.4f}")
    print(f"Confusion matrix -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Save the confusion matrix as an image
    os.makedirs(results_dir, exist_ok=True)
    cm = [[tn, fp], [fn, tp]]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Attack"])
    ax.set_yticklabels(["Normal", "Attack"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name}\n{dataset_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > max(tn, tp) / 2 else "black")
    fig.tight_layout()
    safe_name = f"{dataset_name}_{model_name}".replace(" ", "_").lower()
    fig.savefig(f"{results_dir}/cm_{safe_name}.png", dpi=120)
    plt.close(fig)

    return metrics


if __name__ == "__main__":
    # Tiny self-test with made-up labels, so we can check the function works
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 0]
    y_pred = [0, 0, 1, 0, 1, 1, 0, 1, 1, 0]
    evaluate_model(y_true, y_pred, "Dummy Model", "Dummy Data", results_dir="results/test")