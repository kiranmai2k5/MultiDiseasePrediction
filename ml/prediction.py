import joblib
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


MODEL_MAPPING = {
    "heart": "heart",
    "diabetes": "diabetes",
    "kidney": "kidney",
    "liver": "liver",
    "parkinsons": "parkinsons",
    "lung": "lung_cancer"
}


def predict_disease(disease, input_data):

    if disease not in MODEL_MAPPING:
        raise ValueError("Invalid disease selected.")

    model_name = MODEL_MAPPING[disease]

    model_path = MODEL_DIR / f"{model_name}_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    # Load saved model artifact
    artifact = joblib.load(model_path)

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]
    feature_names = list(preprocessor.feature_names_in_)
    # Create DataFrame with exact training feature order
    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    # Identify available preprocessing columns
    numerical_columns = []
    categorical_columns = []

    for name, transformer, columns in preprocessor.transformers_:

        if name == "numerical":
            numerical_columns = list(columns)

        elif name == "categorical":
            categorical_columns = list(columns)

    # Convert numerical values
    for column in numerical_columns:

        input_df[column] = pd.to_numeric(
            input_df[column],
            errors="raise"
        )

    # Convert categorical values
    for column in categorical_columns:

        input_df[column] = input_df[column].astype(str)

    # Apply saved preprocessing pipeline
    processed_data = preprocessor.transform(input_df)

    # Generate prediction
    prediction = int(model.predict(processed_data)[0])

    # Calculate positive-class probability
    probability = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(processed_data)[0]

        classes = list(model.classes_)

        if 1 in classes:

            probability = round(
                float(probabilities[classes.index(1)]) * 100,
                2
            )

    # Generate readable result
    if prediction == 1:
        result = "Higher Predicted Risk"
    else:
        result = "Lower Predicted Risk"

    return {
        "prediction": prediction,
        "result": result,
        "probability": probability,
        "model_name": artifact["model_name"]
    }