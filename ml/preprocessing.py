import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATASETS = {
    "heart": {
        "file": "heart.csv",
        "target": "num",
    },
    "diabetes": {
        "file": "diabetes.csv",
        "target": "Outcome",
    },
    "kidney": {
        "file": "kidney.csv",
        "target": "class",
    },
    "liver": {
        "file": "liver.csv",
        "target": "Selector",
    },
    "parkinsons": {
        "file": "parkinsons.csv",
        "target": "status",
    },
    "lung_cancer": {
        "file": "lung_cancer_demo.csv",
        "target": "lung_cancer",
    },
}


def clean_dataframe(df):
    """Clean whitespace and common missing-value markers."""
    df = df.copy()

    for column in df.select_dtypes(
        include=["object", "category", "string"]
    ).columns:

        df[column] = df[column].astype("string").str.strip()

        df[column] = df[column].replace(
            {
                "?": pd.NA,
                "": pd.NA,
                "nan": pd.NA,
                "None": pd.NA
            }
        )

        # Convert missing values to np.nan without changing numeric columns.
        df[column] = (
            df[column]
            .astype(object)
            .where(df[column].notna(), np.nan)
        )

    return df


def normalize_target(dataset_name, target):
    """Convert each dataset's target into binary labels: 0 and 1."""
    if dataset_name == "heart":
        values = pd.to_numeric(target, errors="coerce")
        return values.map(lambda value: 0 if value == 0 else 1 if value in [1, 2, 3, 4] else np.nan)

    if dataset_name == "diabetes":
        values = pd.to_numeric(target, errors="coerce")
        return values.where(values.isin([0, 1]))

    if dataset_name == "kidney":
        values = target.astype("string").str.strip().str.lower()
        mapping = {"ckd": 1, "notckd": 0}
        return values.map(mapping)

    if dataset_name == "liver":
        values = pd.to_numeric(target, errors="coerce")
        return values.map({1: 1, 2: 0})

    if dataset_name in ["parkinsons", "lung_cancer"]:
        values = pd.to_numeric(target, errors="coerce")
        return values.where(values.isin([0, 1]))

    raise ValueError(f"Unknown dataset: {dataset_name}")


def extract_subject_id(recording_name):
    """Extract the subject ID from a Parkinson's recording name."""
    match = re.search(r"_S(\d+)_", str(recording_name))

    if not match:
        return None

    return f"S{match.group(1)}"


def create_preprocessor(X):
    """Build numerical and categorical preprocessing pipelines."""
    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        column for column in X.columns
        if column not in numerical_columns
    ]

    transformers = []

    if numerical_columns:
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("No usable feature columns were found.")

    return ColumnTransformer(transformers)


def load_and_split(dataset_name, data_dir="data", test_size=0.2, random_state=42):
    """
    Load, clean, split, and preprocess one dataset.

    The preprocessor is fitted only on training data to prevent data leakage.
    Parkinson's uses subject-wise splitting to prevent recordings from the
    same person appearing in both training and testing sets.
    """
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Choose from: {list(DATASETS.keys())}"
        )

    config = DATASETS[dataset_name]
    file_path = Path(data_dir) / config["file"]
    target_column = config["target"]

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    # Load and clean the original dataset in memory.
    df = pd.read_csv(file_path)
    df = clean_dataframe(df)

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in {file_path.name}"
        )

    # Remove exact duplicate rows from the working copy of the liver dataset.
    if dataset_name == "liver":
        df = df.drop_duplicates().copy()

    # Convert medically invalid zero values to missing values in diabetes data.
    if dataset_name == "diabetes":
        zero_as_missing = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
        ]

        for column in zero_as_missing:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")
                df.loc[df[column] == 0, column] = np.nan

    # Normalize the target and remove rows with invalid or missing targets.
    y = normalize_target(dataset_name, df[target_column])
    valid_target = y.notna()

    df = df.loc[valid_target].copy()
    y = y.loc[valid_target].astype(int)

    # Remove the original target from the feature data.
    X = df.drop(columns=[target_column]).copy()

    # Parkinson's recording names are used only for grouping, never as features.
    groups = None

    if dataset_name == "parkinsons":
        if "name" not in X.columns:
            raise ValueError("Parkinson's dataset must contain a 'name' column.")

        groups = X["name"].apply(extract_subject_id)

        if groups.isna().any():
            raise ValueError(
                "Some Parkinson's recording names do not contain a valid subject ID."
            )

        X = X.drop(columns=["name"])

        # A subject must not have recordings with conflicting target labels.
        subject_label_counts = pd.DataFrame({
            "subject": groups,
            "target": y,
        }).groupby("subject")["target"].nunique()

        if (subject_label_counts > 1).any():
            raise ValueError(
                "A Parkinson's subject has inconsistent target labels."
            )

        # Four-fold stratified group split keeps each subject in one partition.
        splitter = StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=random_state,
        )

        train_indices, test_indices = next(
            splitter.split(X, y, groups=groups)
        )

        X_train = X.iloc[train_indices].copy()
        X_test = X.iloc[test_indices].copy()
        y_train = y.iloc[train_indices].copy()
        y_test = y.iloc[test_indices].copy()

        train_groups = groups.iloc[train_indices]
        test_groups = groups.iloc[test_indices]

        if set(train_groups).intersection(set(test_groups)):
            raise RuntimeError(
                "Parkinson's subject leakage detected between train and test."
            )

    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

    # Fit preprocessing on training data only.
    preprocessor = create_preprocessor(X_train)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    return {
        "dataset_name": dataset_name,
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "X_train_raw": X_train.copy(),
        "X_test_raw": X_test.copy(),
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "preprocessor": preprocessor,
        "feature_names": preprocessor.get_feature_names_out().tolist(),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "original_rows": len(df),
        "train_class_distribution": y_train.value_counts().to_dict(),
        "test_class_distribution": y_test.value_counts().to_dict(),
        "groups_train": (
            train_groups.to_numpy()
            if dataset_name == "parkinsons"
            else None
        ),
        "groups_test": (
            test_groups.to_numpy()
            if dataset_name == "parkinsons"
            else None
        ),
    }
