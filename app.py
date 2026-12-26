from flask import Flask, render_template, request
from ml.prediction import predict_disease   
app = Flask(__name__)

diseases = {
    "heart": "Heart Disease",
    "diabetes": "Diabetes",
    "kidney": "Kidney Disease",
    "liver": "Liver Disease",
    "parkinsons": "Parkinson's Disease",
    "lung": "Lung Cancer"
}

fields = {
    "heart": [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal"
    ],
    "diabetes": [
        "Pregnancies", "Glucose", "BloodPressure",
        "SkinThickness", "Insulin", "BMI",
        "DiabetesPedigreeFunction", "Age"
    ],
    "kidney": [
        "age", "bp", "sg", "al", "su", "rbc", "pc",
        "pcc", "ba", "bgr", "bu", "sc", "sod", "pot",
        "hemo", "pcv", "wbcc", "rbcc", "htn", "dm",
        "cad", "appet", "pe", "ane"
    ],
    "liver": [
        "Age", "Gender", "TB", "DB", "Alkphos",
        "Sgpt", "Sgot", "TP", "ALB", "A/G Ratio"
    ],
    "parkinsons": [
        "MDVP:Fo", "MDVP:Fhi", "MDVP:Flo",
        "MDVP:Jitter", "MDVP:Jitter_Abs",
        "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
        "MDVP:Shimmer", "MDVP:Shimmer_dB",
        "Shimmer:APQ3", "Shimmer:APQ5",
        "MDVP:APQ", "Shimmer:DDA", "NHR",
        "HNR", "RPDE", "DFA", "spread1",
        "spread2", "D2", "PPE"
    ],
    "lung": [
        "age", "gender", "smoking", "yellow_fingers",
        "anxiety", "chronic_disease", "fatigue",
        "allergy", "wheezing", "alcohol_consuming",
        "coughing", "shortness_of_breath",
        "swallowing_difficulty", "chest_pain"
    ]
}

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", diseases=diseases)


@app.route("/comparison")
def comparison():
    import pandas as pd
    results = pd.read_csv("reports/final_model_results.csv").to_dict("records")
    return render_template("comparison.html", results=results)


@app.route("/predict/<disease>")
def predict(disease):
    if disease not in diseases:
        return "Disease not found", 404

    if disease == "heart":
        return render_template("heart_form.html")

    return render_template(
        "disease_form.html",
        disease_name=diseases[disease],
        disease=disease,
        fields=fields[disease]
    )


@app.route("/submit/<disease>", methods=["POST"])
def submit(disease):

    if disease not in fields:
        return "Invalid disease", 404

    submitted_data = request.form.to_dict()

    if set(submitted_data) != set(fields[disease]):
        return "Invalid or missing fields.", 400

    if any(not value.strip() for value in submitted_data.values()):
        return "Please fill in all fields.", 400

    categories = {
        "heart": {
            "sex": ["0", "1"],
            "cp": ["1", "2", "3", "4"],
            "fbs": ["0", "1"],
            "restecg": ["0", "1", "2"],
            "exang": ["0", "1"],
            "slope": ["1", "2", "3"],
            "ca": ["0", "1", "2", "3"],
            "thal": ["3", "6", "7"]
        },
        "kidney": {
            "rbc": ["normal", "abnormal"],
            "pc": ["normal", "abnormal"],
            "pcc": ["present", "notpresent"],
            "ba": ["present", "notpresent"],
            "htn": ["yes", "no"],
            "dm": ["yes", "no"],
            "cad": ["yes", "no"],
            "appet": ["good", "poor"],
            "pe": ["yes", "no"],
            "ane": ["yes", "no"]
        },
        "liver": {"Gender": ["male", "female"]},
        "lung": {
            "gender": ["0", "1"],
            "smoking": ["0", "1"],
            "yellow_fingers": ["0", "1"],
            "anxiety": ["0", "1"],
            "chronic_disease": ["0", "1"],
            "fatigue": ["0", "1"],
            "allergy": ["0", "1"],
            "wheezing": ["0", "1"],
            "alcohol_consuming": ["0", "1"],
            "coughing": ["0", "1"],
            "shortness_of_breath": ["0", "1"],
            "swallowing_difficulty": ["0", "1"],
            "chest_pain": ["0", "1"]
        }
    }

    ranges = {
        "heart": {
            "age": (29, 77), "trestbps": (94, 200),
            "chol": (126, 564), "thalach": (71, 202),
            "oldpeak": (0, 6.2)
        },
        "diabetes": {
            "Pregnancies": (0, 17), "Glucose": (0, 199),
            "BloodPressure": (0, 122), "SkinThickness": (0, 99),
            "Insulin": (0, 846), "BMI": (0, 67.1),
            "DiabetesPedigreeFunction": (0.078, 2.42),
            "Age": (21, 81)
        },
        "kidney": {
            "age": (2, 90), "bp": (50, 180), "sg": (1.005, 1.025),
            "al": (0, 5), "su": (0, 5), "bgr": (22, 490),
            "bu": (1.5, 391), "sc": (0.4, 76), "sod": (4.5, 163),
            "pot": (2.5, 47), "hemo": (3.1, 17.8), "pcv": (9, 54),
            "wbcc": (2200, 26400), "rbcc": (2.1, 8)
        },
        "liver": {
            "Age": (4, 90), "TB": (0.4, 75), "DB": (0.1, 19.7),
            "Alkphos": (63, 2110), "Sgpt": (10, 2000),
            "Sgot": (10, 4929), "TP": (2.7, 9.6),
            "ALB": (0.9, 5.5), "A/G Ratio": (0.3, 2.8)
        },
        "parkinsons": {
            "MDVP:Fo": (88.333, 260.105),
            "MDVP:Fhi": (102.145, 592.03),
            "MDVP:Flo": (65.476, 239.17),
            "MDVP:Jitter": (0.00168, 0.03316),
            "MDVP:Jitter_Abs": (0.00168, 0.03316),
            "MDVP:RAP": (0.00068, 0.02144),
            "MDVP:PPQ": (0.00092, 0.01958),
            "Jitter:DDP": (0.00204, 0.06433),
            "MDVP:Shimmer": (0.00954, 0.11908),
            "MDVP:Shimmer_dB": (0.00954, 0.11908),
            "Shimmer:APQ3": (0.00455, 0.05647),
            "Shimmer:APQ5": (0.0057, 0.0794),
            "MDVP:APQ": (0.00719, 0.13778),
            "Shimmer:DDA": (0.01364, 0.16942),
            "NHR": (0.00065, 0.31482),
            "HNR": (8.441, 33.047),
            "RPDE": (0.25657, 0.685151),
            "DFA": (0.574282, 0.825288),
            "spread1": (-7.964984, -2.434031),
            "spread2": (0.006274, 0.450493),
            "D2": (1.423287, 3.671155),
            "PPE": (0.044539, 0.527367)
        },
        "lung": {"age": (20, 84)}
    }

    try:
        for field, allowed in categories.get(disease, {}).items():
            value = submitted_data[field].strip().lower()
            if value not in allowed:
                return f"Invalid value for {field}.", 400
            submitted_data[field] = value

        for field, (minimum, maximum) in ranges.get(disease, {}).items():
            value = float(submitted_data[field])

            if not __import__("math").isfinite(value):
                return f"Invalid value for {field}.", 400

            if not minimum <= value <= maximum:
                return f"{field} must be between {minimum} and {maximum}.", 400

        prediction_result = predict_disease(disease, submitted_data)

    except (ValueError, TypeError, KeyError):
        return "Please enter valid numeric values.", 400

    except Exception:
        app.logger.exception("Prediction failed")
        return "Unable to generate prediction. Please check the server logs.", 500

    import sqlite3

    with sqlite3.connect("predictions.db") as conn:
        conn.execute(
            """INSERT INTO prediction_history
            (disease, result, model_name, probability)
            VALUES (?, ?, ?, ?)""",
            (
                diseases[disease],
                prediction_result["result"],
                prediction_result["model_name"],
                prediction_result.get("probability")
            )
        )

    return render_template(
        "submission.html",
        disease_name=diseases[disease],
        submitted_data=submitted_data,
        prediction_result=prediction_result
    )

if __name__ == "__main__":
    app.run(debug=True)



@app.route("/history")
def history():
    import sqlite3
    with sqlite3.connect("predictions.db") as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM prediction_history ORDER BY id DESC"
        ).fetchall()
    return render_template("history.html", history=rows)

