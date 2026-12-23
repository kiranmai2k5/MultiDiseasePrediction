import os
import pandas as pd
import numpy as np

from ucimlrepo import fetch_ucirepo


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(DATA_DIR, exist_ok=True)


# ==========================================
# UCI DATASET DOWNLOADER
# ==========================================

def download_uci_dataset(dataset_id, filename, dataset_name):

    print("\nDownloading:", dataset_name)

    try:

        dataset = fetch_ucirepo(id=dataset_id)

        features = dataset.data.features.copy()

        targets = dataset.data.targets.copy()

        # Fix duplicate Parkinson's feature names.
        if dataset_id == 174:

            original_columns = features.columns.tolist()

            renamed_columns = []

            occurrence = {}

            for column in original_columns:

                occurrence[column] = occurrence.get(column, 0) + 1

                if column == "MDVP:Jitter":

                    if occurrence[column] == 1:
                        renamed_columns.append("MDVP:Jitter")

                    else:
                        renamed_columns.append("MDVP:Jitter_Abs")

                elif column == "MDVP:Shimmer":

                    if occurrence[column] == 1:
                        renamed_columns.append("MDVP:Shimmer")

                    else:
                        renamed_columns.append("MDVP:Shimmer_dB")

                else:

                    renamed_columns.append(column)

            features.columns = renamed_columns

            # Retrieve subject identifiers.
            identifiers = dataset.data.ids

            if identifiers is None or "name" not in identifiers.columns:

                raise ValueError(
                    "Parkinson's subject identifiers are unavailable."
                )

            identifiers = identifiers.reset_index(drop=True)

            features = features.reset_index(drop=True)

            targets = targets.reset_index(drop=True)

            df = pd.concat(
                [identifiers, features, targets],
                axis=1
            )

        else:

            df = pd.concat(
                [
                    features.reset_index(drop=True),
                    targets.reset_index(drop=True)
                ],
                axis=1
            )

        output_path = os.path.join(
            DATA_DIR,
            filename
        )

        df.to_csv(output_path, index=False)

        print("Successfully downloaded:", filename)

        print("Shape:", df.shape)

        print("Columns:", df.columns.tolist())

        return True

    except Exception as error:

        print("DOWNLOAD FAILED:", dataset_name)

        print(error)

        return False


# ==========================================
# DIABETES DOWNLOAD
# ==========================================

def download_diabetes():

    print("\nDownloading Diabetes Dataset")

    url = (
        "https://raw.githubusercontent.com/"
        "Kabin24/Pima-Indians-Diabetes-Dataset/"
        "main/diabetes.csv"
    )

    try:

        df = pd.read_csv(url)

        df.to_csv(
            os.path.join(DATA_DIR, "diabetes.csv"),
            index=False
        )

        print("Diabetes downloaded successfully.")

        print("Shape:", df.shape)

        return True

    except Exception as error:

        print("Diabetes download failed:", error)

        return False


# ==========================================
# SYNTHETIC LUNG CANCER DATA
# ==========================================

def generate_lung_cancer_demo():

    print("\nGenerating synthetic Lung Cancer data")

    np.random.seed(42)

    samples = 1000

    age = np.random.randint(20, 85, samples)

    gender = np.random.choice([0, 1], samples)

    smoking = np.random.choice(
        [0, 1], samples, p=[0.65, 0.35]
    )

    yellow_fingers = np.random.choice([0, 1], samples)

    anxiety = np.random.choice([0, 1], samples)

    chronic_disease = np.random.choice([0, 1], samples)

    fatigue = np.random.choice([0, 1], samples)

    allergy = np.random.choice([0, 1], samples)

    wheezing = np.random.choice([0, 1], samples)

    alcohol_consuming = np.random.choice([0, 1], samples)

    coughing = np.random.choice([0, 1], samples)

    shortness_of_breath = np.random.choice([0, 1], samples)

    swallowing_difficulty = np.random.choice([0, 1], samples)

    chest_pain = np.random.choice([0, 1], samples)

    score = (

        0.025 * (age - 20)

        + 1.2 * smoking

        + 0.4 * yellow_fingers

        + 0.5 * anxiety

        + 0.6 * chronic_disease

        + 0.4 * fatigue

        + 0.2 * allergy

        + 0.6 * wheezing

        + 0.3 * alcohol_consuming

        + 0.7 * coughing

        + 0.7 * shortness_of_breath

        + 0.8 * swallowing_difficulty

        + 0.8 * chest_pain

        + np.random.normal(0, 0.8, samples)
    )

    probability = 1 / (1 + np.exp(-score + 2.8))

    lung_cancer = np.random.binomial(
        1,
        probability
    )

    df = pd.DataFrame({

        "age": age,

        "gender": gender,

        "smoking": smoking,

        "yellow_fingers": yellow_fingers,

        "anxiety": anxiety,

        "chronic_disease": chronic_disease,

        "fatigue": fatigue,

        "allergy": allergy,

        "wheezing": wheezing,

        "alcohol_consuming": alcohol_consuming,

        "coughing": coughing,

        "shortness_of_breath": shortness_of_breath,

        "swallowing_difficulty": swallowing_difficulty,

        "chest_pain": chest_pain,

        "lung_cancer": lung_cancer

    })

    df.to_csv(
        os.path.join(DATA_DIR, "lung_cancer_demo.csv"),
        index=False
    )

    print("Synthetic dataset generated.")

    print("Shape:", df.shape)

    print("DEMO DATA ONLY")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("\nMULTI-DISEASE DATA COLLECTION")

    download_uci_dataset(
        45, "heart.csv", "Heart Disease"
    )

    download_diabetes()

    download_uci_dataset(
        336, "kidney.csv", "Kidney Disease"
    )

    download_uci_dataset(
        225, "liver.csv", "Liver Disease"
    )

    download_uci_dataset(
        174, "parkinsons.csv", "Parkinson's Disease"
    )

    generate_lung_cancer_demo()

    print("\nALL DATASETS PROCESSED")