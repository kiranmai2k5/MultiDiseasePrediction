from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedGroupKFold

from ml.preprocessing import load_and_split, create_preprocessor
from ml.train import get_models
from ml.evaluation import evaluate_model


DATASETS = [
    "heart",
    "diabetes",
    "kidney",
    "liver",
    "parkinsons",
    "lung_cancer",
]


def run_training():

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    comparison_results = []
    final_results = []

    for dataset_name in DATASETS:

        print("\n" + "=" * 60)
        print("DATASET:", dataset_name.upper())
        print("=" * 60)

        data = load_and_split(dataset_name)

        X_raw = data["X_train_raw"]
        y = data["y_train"]

        # Create an internal validation split.
        if dataset_name == "parkinsons":

            splitter = StratifiedGroupKFold(
                n_splits=3,
                shuffle=True,
                random_state=42
            )

            train_idx, val_idx = next(
                splitter.split(
                    X_raw,
                    y,
                    groups=data["groups_train"]
                )
            )

        else:

            train_idx, val_idx = train_test_split(
                range(len(y)),
                test_size=0.20,
                random_state=42,
                stratify=y
            )

        X_inner_train = X_raw.iloc[train_idx]
        X_validation = X_raw.iloc[val_idx]

        y_inner_train = y[train_idx]
        y_validation = y[val_idx]

        # Fit preprocessing ONLY on inner training data.
        validation_preprocessor = create_preprocessor(
            X_inner_train
        )

        X_inner_processed = validation_preprocessor.fit_transform(
            X_inner_train
        )

        X_validation_processed = validation_preprocessor.transform(
            X_validation
        )

        models = get_models()

        best_model_name = None
        best_f1 = -1
        best_model = None

        # Compare four models using validation data.
        for model_name, model in models.items():

            print("\nTraining:", model_name)

            model.fit(X_inner_processed, y_inner_train)

            predictions = model.predict(X_validation_processed)

            metrics = evaluate_model(
                y_validation,
                predictions
            )

            comparison_results.append({
                "dataset": dataset_name,
                "model": model_name,
                "validation_accuracy": metrics["accuracy"],
                "validation_precision": metrics["precision"],
                "validation_recall": metrics["recall"],
                "validation_f1": metrics["f1_score"],
            })

            print(
                f"Validation F1-score: {metrics['f1_score']:.4f}"
            )

            if metrics["f1_score"] > best_f1:
                best_f1 = metrics["f1_score"]
                best_model_name = model_name
                best_model = model

        print("\nSelected model:", best_model_name)

        # Refit the selected model on the complete training set.
        final_model = get_models()[best_model_name]

        final_model.fit(
            data["X_train"],
            data["y_train"]
        )

        # Evaluate exactly once on the untouched test set.
        test_predictions = final_model.predict(data["X_test"])

        test_metrics = evaluate_model(
            data["y_test"],
            test_predictions
        )

        print("\nFINAL TEST RESULTS")
        print("Accuracy :", round(test_metrics["accuracy"], 4))
        print("Precision:", round(test_metrics["precision"], 4))
        print("Recall   :", round(test_metrics["recall"], 4))
        print("F1-score :", round(test_metrics["f1_score"], 4))

        # Save model and its matching preprocessing object together.
        artifact = {
            "dataset": dataset_name,
            "model_name": best_model_name,
            "model": final_model,
            "preprocessor": data["preprocessor"],
            "feature_names": data["feature_names"],
        }

        joblib.dump(
            artifact,
            f"models/{dataset_name}_model.joblib"
        )

        final_results.append({
            "dataset": dataset_name,
            "selected_model": best_model_name,
            "test_accuracy": test_metrics["accuracy"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1_score"],
            "confusion_matrix": str(
                test_metrics["confusion_matrix"]
            ),
        })

        print("Saved:", f"models/{dataset_name}_model.joblib")

    # Save model comparison report.
    pd.DataFrame(comparison_results).to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    # Save final selected model evaluation report.
    pd.DataFrame(final_results).to_csv(
        "reports/final_model_results.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("ALL SIX DATASETS TRAINED SUCCESSFULLY")
    print("=" * 60)

    print("\nMODEL COMPARISON:")
    print(pd.DataFrame(comparison_results).to_string(index=False))

    print("\nFINAL RESULTS:")
    print(pd.DataFrame(final_results).to_string(index=False))


if __name__ == "__main__":
    run_training()
