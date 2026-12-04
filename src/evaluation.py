"""Metrics shared by the baseline and future classifiers."""

from sklearn.metrics import accuracy_score, classification_report


def classification_metrics(y_true, y_pred, label_names):
    """Score predicted integer labels in the dataset's canonical label order."""
    report = classification_report(
        y_true, y_pred, labels=list(range(len(label_names))),
        target_names=label_names, output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": {name: report[name] for name in label_names},
    }
