import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(y_true, y_pred):
    """
    Evaluate a trained classification model.

    Returns accuracy, precision, recall, F1-score,
    and confusion matrix.
    """

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).tolist()
    }

    return metrics


def print_evaluation_report(model_name, metrics):

    print("\n" + "=" * 50)
    print("MODEL:", model_name)
    print("=" * 50)

    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1_score']:.4f}")

    print("\nConfusion Matrix:")

    print(
        np.array(metrics["confusion_matrix"])
    )

    print("=" * 50)
