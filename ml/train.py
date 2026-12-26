from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


def get_models(random_state=42):
    """
    Return four machine learning classification models.
    """

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=random_state
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1
        ),

        "SVM": SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=random_state
        )

    }

    return models

def train_models(X_train, y_train, random_state=42):
    """
    Train all four machine learning models.

    Parameters:
        X_train: Preprocessed training features.
        y_train: Training target labels.

    Returns:
        Dictionary containing trained models.
    """

    models = get_models(random_state)

    trained_models = {}

    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")

        model.fit(X_train, y_train)

        trained_models[model_name] = model

        print(f"{model_name} training completed!")

    return trained_models
