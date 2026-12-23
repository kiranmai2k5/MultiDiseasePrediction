import os
import re
import pandas as pd
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")

REPORT_PATH = os.path.join(
    DATA_DIR,
    "dataset_validation_report.txt"
)


DATASETS = {

    "Heart Disease": {
        "file": "heart.csv",
        "target": "num"
    },

    "Diabetes": {
        "file": "diabetes.csv",
        "target": "Outcome"
    },

    "Kidney Disease": {
        "file": "kidney.csv",
        "target": "class"
    },

    "Liver Disease": {
        "file": "liver.csv",
        "target": "Selector"
    },

    "Parkinson's Disease": {
        "file": "parkinsons.csv",
        "target": "status"
    },

    "Lung Cancer DEMO": {
        "file": "lung_cancer_demo.csv",
        "target": "lung_cancer"
    }

}


report = []


def log(message=""):

    print(message)

    report.append(str(message))


# ==========================================
# TARGET ENCODING
# ==========================================

def normalize_target(disease, series):

    values = series.astype(str).str.strip().str.lower()

    if disease == "Heart Disease":

        return values.map(
            lambda x: 0 if x == "0" else
            1 if x in ["1", "2", "3", "4"]
            else np.nan
        )

    elif disease == "Diabetes":

        return pd.to_numeric(
            values,
            errors="coerce"
        )

    elif disease == "Kidney Disease":

        mapping = {
            "ckd": 1,
            "notckd": 0
        }

        return values.map(mapping)

    elif disease == "Liver Disease":

        mapping = {
            "1": 1,
            "2": 0
        }

        return values.map(mapping)

    elif disease == "Parkinson's Disease":

        return pd.to_numeric(
            values,
            errors="coerce"
        )

    elif disease == "Lung Cancer DEMO":

        return pd.to_numeric(
            values,
            errors="coerce"
        )


# ==========================================
# PARKINSON'S SUBJECT EXTRACTION
# ==========================================

def extract_subject_id(name):

    match = re.search(
        r"_S(\d+)_",
        str(name)
    )

    if match:

        return "S" + match.group(1)

    return None


# ==========================================
# PARKINSON'S GROUP VALIDATION
# ==========================================

def validate_parkinsons(df):

    log("\nPARKINSON'S SUBJECT VALIDATION")

    if "name" not in df.columns:

        log("FAILED: Subject identifier missing.")

        return

    df = df.copy()

    df["subject_id"] = df["name"].apply(
        extract_subject_id
    )

    log("Subject identifier: name")

    log(
        "Total recordings: "
        + str(len(df))
    )

    log(
        "Unique recording identifiers: "
        + str(df["name"].nunique())
    )

    log(
        "Unique subjects: "
        + str(df["subject_id"].nunique())
    )

    log(
        "Missing subject IDs: "
        + str(df["subject_id"].isnull().sum())
    )

    log("\nRecordings per subject:")

    counts = df.groupby("subject_id").size()

    log(counts.to_string())

    # Check subject label consistency.

    subject_status = df.groupby(
        "subject_id"
    )["status"].nunique()

    inconsistent = subject_status[
        subject_status > 1
    ]

    log(
        "\nSubjects with inconsistent disease labels: "
        + str(len(inconsistent))
    )

    # Number of independent subjects per class.

    log("\nSubjects per disease class:")

    subject_labels = df.groupby(
        "subject_id"
    )["status"].first()

    group_distribution = subject_labels.value_counts()

    log(group_distribution.to_string())

    # Grouped CV feasibility.

    log("\nSTRATIFIED GROUPED FIVE-FOLD READINESS")

    minimum_groups = group_distribution.min()

    if minimum_groups >= 5:

        log(
            "PASSED: Each class has at least "
            "5 independent subjects."
        )

        log(
            "Five-fold grouped stratification is "
            "feasible based on group counts."
        )

    else:

        log(
            "WARNING: Insufficient independent subjects "
            "in at least one class for five folds."
        )

    # Final checks.

    if df["subject_id"].isnull().any():

        log("FAILED: Some subject IDs could not be extracted.")

    elif len(inconsistent) > 0:

        log("WARNING: Subject labels are inconsistent.")

    else:

        log("Subject identifier validation: PASSED")


# ==========================================
# DATASET VALIDATION
# ==========================================

def validate_dataset(disease, config):

    filename = config["file"]

    target = config["target"]

    path = os.path.join(
        DATA_DIR,
        filename
    )

    log("\n" + "=" * 70)

    log("DATASET: " + disease)

    log("=" * 70)

    if not os.path.exists(path):

        log("ERROR: Dataset file not found.")

        return

    # Load CSV.

    df = pd.read_csv(path)

    log("\nDATASET DIMENSIONS")

    log("Rows: " + str(df.shape[0]))

    log("Columns: " + str(df.shape[1]))

    # Column inspection.

    log("\nCOLUMN NAMES")

    log(str(df.columns.tolist()))

    # Duplicate column detection.

    duplicate_columns = df.columns[
        df.columns.duplicated()
    ].tolist()

    log("\nDUPLICATE COLUMNS")

    log(str(duplicate_columns))

    # Data types.

    log("\nDATA TYPES")

    log(df.dtypes.to_string())

    # Missing values.

    df = df.replace(
        r"^\s*\?\s*$",
        np.nan,
        regex=True
    )

    df = df.replace(
        r"^\s*$",
        np.nan,
        regex=True
    )

    log("\nMISSING VALUES")

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if len(missing) > 0:

        log(missing.to_string())

    else:

        log("No missing values found.")

    log(
        "Total missing cells: "
        + str(df.isnull().sum().sum())
    )

    # Duplicate rows.

    log("\nDUPLICATE RECORDS")

    log(str(df.duplicated().sum()))

    # Target validation.

    log("\nTARGET VALIDATION")

    if target not in df.columns:

        log("ERROR: Target column missing: " + target)

        return

    log("Target column: " + target)

    log("\nOriginal target distribution:")

    log(
        df[target].value_counts(
            dropna=False
        ).to_string()
    )

    normalized = normalize_target(
        disease,
        df[target]
    )

    log("\nNormalized target distribution:")

    log(
        normalized.value_counts(
            dropna=False
        ).to_string()
    )

    log(
        "Invalid target values: "
        + str(normalized.isnull().sum())
    )

    # Class distribution.

    log("\nCLASS DISTRIBUTION")

    log(
        "Negative: "
        + str((normalized == 0).sum())
    )

    log(
        "Positive: "
        + str((normalized == 1).sum())
    )

    # Categorical columns.

    log("\nCATEGORICAL FEATURES")

    categorical = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    log(str(categorical))

    for column in categorical:

        if column == "name":

            continue

        log("\n" + column)

        log(
            df[column].value_counts(
                dropna=False
            ).head(15).to_string()
        )

    # Diabetes zero measurements.

    if disease == "Diabetes":

        log("\nDIABETES ZERO-VALUE INSPECTION")

        zero_columns = [

            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI"

        ]

        for column in zero_columns:

            if column in df.columns:

                count = (df[column] == 0).sum()

                log(
                    f"{column}: {count} zero values"
                )

    # Parkinson's group validation.

    if disease == "Parkinson's Disease":

        validate_parkinsons(df)

    # Synthetic dataset warning.

    if disease == "Lung Cancer DEMO":

        log("\nIMPORTANT DISCLAIMER")

        log("SYNTHETIC DEMONSTRATION DATA ONLY.")

        log("NOT REAL PATIENT DATA.")

        log("NOT CLINICALLY VALIDATED.")

        log("MUST NOT BE USED FOR MEDICAL DECISIONS.")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    log("MULTI-DISEASE DATASET VALIDATION REPORT")

    log("=" * 70)

    for disease, config in DATASETS.items():

        validate_dataset(
            disease,
            config
        )

    log("\n" + "=" * 70)

    log("DATASET VALIDATION COMPLETED")

    log("=" * 70)

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(report)
        )

    print("\nReport saved successfully:")

    print(REPORT_PATH)