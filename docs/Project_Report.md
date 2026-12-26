# MULTI-DISEASE RISK PREDICTION SYSTEM USING MACHINE LEARNING

> Educational prototype — not for clinical use.

## Table of Contents

- Abstract
- 1. Introduction
- 2. Problem Statement
- 3. Objectives
- 4. Scope and Limitations
- 5. Diseases and Datasets
- 6. System Requirements and Technologies
- 7. System Architecture
- 8. Data Preprocessing
- 9. Model Training and Selection
- 10. Evaluation Metrics
- 11. Results and Discussion
- 12. Web Application Implementation
- 13. Testing
- 14. GitHub and Project Organization
- 15. Conclusion
- 16. Future Enhancements
- References and Supporting Materials

## Abstract

This project presents a machine-learning-based web application for estimating the risk of six diseases: heart disease, diabetes, chronic kidney disease, liver disease, Parkinson’s disease, and lung cancer. The system uses separate datasets and trained classification pipelines for each prediction task. Data preprocessing includes missing-value imputation, categorical encoding, numerical feature scaling, and training/testing separation. Four classification algorithms—Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM)—are considered. Model selection is based on validation F1-score, followed by evaluation on a held-out test set. A Flask application provides disease-specific input forms, prediction results, a model-comparison page, and a SQLite-based prediction history. The lung-cancer component uses synthetic demonstration data and is not clinically validated. The complete system is intended for educational demonstration and must not be used for medical diagnosis or treatment decisions.

## 1. Introduction

Machine learning can identify patterns in structured health datasets and support educational demonstrations of risk classification. This project combines multiple independent disease-classification workflows into one web application. Instead of building a single model for all conditions, the system maintains a separate preprocessing and prediction pipeline for each disease because the datasets contain different features and target definitions.

The application allows a user to select a disease, enter the corresponding input values, and receive the output produced by the relevant trained model. It also provides model-performance information and stores prediction summaries for demonstration purposes.

## 2. Problem Statement

Health-related datasets differ in their feature sets, data types, missing-value patterns, and target definitions. Building and presenting separate machine-learning experiments for multiple diseases can be difficult to manage consistently. The project addresses this software and educational problem by creating a common application that connects six disease-specific preprocessing and classification pipelines to a single Flask interface.

## 3. Objectives

• Collect and organize datasets for six disease prediction tasks.
• Build preprocessing workflows suitable for numerical and categorical features.
• Train and compare multiple classification algorithms.
• Select a model using validation F1-score and evaluate it on held-out test data.
• Integrate the trained pipelines into a Flask web application.
• Provide prediction forms, a dashboard, model comparison, and prediction history.
• Document limitations clearly, especially the use of synthetic lung-cancer demonstration data.

## 4. Scope and Limitations

The project covers six separate binary-classification demonstrations. It includes dataset preprocessing, model training, evaluation, web-based input validation, prediction display, and storage of prediction summaries.

The project is not a clinically validated medical device. Dataset performance does not establish real-world diagnostic accuracy. The lung-cancer dataset is synthetic demonstration data and its reported metrics must not be interpreted as evidence of clinical performance. Predictions for all conditions are educational outputs only; users should consult qualified healthcare professionals for medical concerns.

## 5. Diseases and Datasets

The application contains six disease-specific tasks:
• Heart disease
• Diabetes
• Chronic kidney disease
• Liver disease
• Parkinson’s disease
• Lung cancer (synthetic demonstration dataset)

The datasets do not share a common feature schema. Each disease uses its own configured target column and input features. The project therefore preprocesses and trains each task independently. Exact dataset provenance, licensing, collection details, and any dataset-specific caveats should be recorded alongside the original dataset files before external or academic redistribution.

## 6. System Requirements and Technologies

Software and libraries used in the project include Python, Pandas, NumPy, Scikit-learn, Flask, HTML, CSS, SQLite, Git, and GitHub. The application is run locally through Flask. The development environment recorded for this project is Ubuntu 24.04 under WSL2 on Windows 11, using Python 3.12.3 and a virtual environment named multidisease.

The application entry point is app.py. Machine-learning code is organized under ml/, trained model artifacts are stored under models/, evaluation outputs are stored under reports/, and web templates are stored under templates/.

## 7. System Architecture

The system follows this high-level workflow:
1. Dataset files are stored in the data/ directory.
2. Disease-specific configuration identifies each dataset, target column, and preprocessing requirements.
3. Preprocessing separates input features from the target, handles missing values, encodes categorical variables, scales numerical variables, and creates training/testing partitions.
4. Candidate classifiers are trained and compared using validation data.
5. The selected pipeline is refitted using the outer training partition and evaluated on the held-out test partition.
6. Trained artifacts and evaluation reports are saved.
7. The Flask application loads the appropriate saved pipeline based on the selected disease.
8. Submitted values are validated and passed to the matching prediction pipeline.
9. The result is displayed and a summary record is stored in SQLite.

Core application components include ml/preprocessing.py, ml/train.py, ml/evaluation.py, ml/model_pipeline.py, ml/prediction.py, app.py, templates/, models/, and reports/.

## 8. Data Preprocessing

Preprocessing is performed independently for each dataset. Numerical features use median imputation and standard scaling. Categorical features use most-frequent imputation and one-hot encoding with unknown categories ignored at transform time. Target labels are normalized to binary values where applicable. The preprocessing transformations are fitted on training data rather than the test data to reduce information leakage.

The project uses stratified splitting for the datasets where applicable. Parkinson’s data uses StratifiedGroupKFold with recording-derived subject groups so recordings belonging to the same subject do not appear in both training and test partitions. The reported Parkinson’s split contains 24 training subjects and 8 test subjects, with zero subject overlap.

Recorded train/test sizes and original feature counts are:
• Heart: 242 training rows, 61 test rows, 13 input features.
• Diabetes: 614 training rows, 154 test rows, 8 input features.
• Kidney: 320 training rows, 80 test rows, 34 input features.
• Liver: 456 training rows, 114 test rows, 11 input features.
• Parkinson’s: 146 training rows, 49 test rows, 22 input features.
• Lung synthetic: 800 training rows, 200 test rows, 14 input features.

## 9. Model Training and Selection

The project evaluates four classification algorithms: Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine. Candidate models are compared using an internal validation split, with F1-score used as the selection metric. After selection, the chosen model pipeline is refitted on the outer training data and evaluated once on the held-out test set.

This approach separates model selection from final test evaluation. Parkinson’s validation splitting is group-aware to respect the subject grouping used for that dataset. The selected model can differ by disease because the datasets and feature distributions differ.

## 10. Evaluation Metrics

The project reports accuracy, precision, recall, and F1-score. Accuracy is the proportion of correct predictions. Precision measures the proportion of predicted positive cases that are actually positive in the labelled test data. Recall measures the proportion of actual positive cases detected. F1-score is the harmonic mean of precision and recall. Confusion matrices are also recorded to show true negatives, false positives, false negatives, and true positives.

These metrics describe performance on the project’s particular held-out test partitions. They do not establish clinical validity, generalizability to other populations, or suitability for medical decision-making.

## 11. Results and Discussion

| Disease | Selected model | Accuracy | Precision | Recall | F1-score |
|---|---|---:|---:|---:|---:|
| Heart disease | Decision Tree | 78.69% | 71.43% | 89.29% | 79.37% |
| Diabetes | SVM | 72.73% | 59.09% | 72.22% | 65.00% |
| Kidney disease | Logistic Regression | 97.50% | 100.00% | 96.00% | 97.96% |
| Liver disease | Decision Tree | 65.79% | 71.88% | 85.19% | 77.97% |
| Parkinson’s disease | Random Forest | 87.76% | 91.89% | 91.89% | 91.89% |
| Lung cancer (synthetic) | Random Forest | 69.50% | 76.97% | 81.82% | 79.32% |

The kidney model achieved the highest recorded accuracy in this test split, while the liver model had the lowest. Results across different datasets are not directly comparable.

| Disease | Confusion matrix (TN, FP; FN, TP) |
|---|---|
| Heart | [[23, 10], [3, 25]] |
| Diabetes | [[73, 27], [15, 39]] |
| Kidney | [[30, 0], [2, 48]] |
| Liver | [[6, 27], [12, 69]] |
| Parkinson’s | [[9, 3], [3, 34]] |
| Lung synthetic | [[22, 35], [26, 117]] |

Confusion matrices use the format `[[TN, FP], [FN, TP]]`.

## 12. Web Application Implementation

The Flask application provides a home page, a disease dashboard, six disease-specific prediction forms, a model-comparison page, and a prediction-history page. The dashboard links to the disease forms. The comparison page reads the final model results report and presents the selected model and evaluation metrics. The prediction form routes validate submitted fields, accepted categories, finite numeric values, and configured value ranges before invoking prediction.

After a prediction is generated, the application stores a summary in predictions.db. The prediction_history table records the disease, result, model name, probability (when available), and timestamp. Patient input feature values are not stored in the prediction-history table. The database is a local application artifact and is excluded from Git using .gitignore.

## 13. Testing

The project’s recorded checks include Python compilation of the application, checks of preprocessing outputs, direct prediction tests for all six trained pipelines, and Flask test-client checks for all six disease-form routes. Each of the six disease GET form routes returned HTTP 200. POST prediction tests using representative rows from the corresponding datasets passed. The home page, dashboard, comparison page, and history page returned HTTP 200. A successful heart-disease prediction was also checked for insertion into the SQLite prediction history.

These checks verify application behavior for the tested inputs and environment; they are not a substitute for broader security, usability, clinical, or deployment testing.

## 14. GitHub and Project Organization

The project source is maintained in the GitHub repository: https://github.com/kiranmai2k5/MultiDiseasePrediction

The root README.md summarizes the project and Modules 1–5. The ml/README.md documents the model-training module. The repository includes the application source, machine-learning code, templates, datasets, model artifacts, and reports as committed by the project owner. Local environment folders, Python cache files, and the SQLite prediction-history database are excluded through .gitignore where configured.

## 15. Conclusion

The project demonstrates an end-to-end workflow for six independent disease-classification tasks, from preprocessing and model evaluation to web-based prediction. It combines multiple trained pipelines in one Flask application and provides a dashboard, model comparison, and prediction-history functionality. The recorded tests indicate that the core routes and prediction workflows operated successfully in the development environment.

The system remains an educational prototype. Its metrics are dataset-specific, and the synthetic lung-cancer dataset is not clinically validated. No output should be used to diagnose, rule out, or treat a medical condition.

## 16. Future Enhancements

Possible future work includes documenting dataset sources and licenses in detail; adding automated unit and integration tests; improving accessibility and responsive design; adding secure authentication and role-based access if deployed; reviewing data retention and privacy requirements; adding model versioning and reproducible experiment tracking; testing on independent external datasets; and conducting rigorous clinical validation with appropriate domain experts before any healthcare use. The synthetic lung-cancer demonstration task should be replaced with a suitable, ethically sourced, documented real dataset for research evaluation, while still avoiding clinical claims without validation.

## References and Supporting Materials

The implementation, datasets, trained artifacts, and evaluation reports are maintained in the project repository. Relevant project files include app.py; ml/preprocessing.py; ml/train.py; ml/evaluation.py; ml/model_pipeline.py; ml/prediction.py; reports/final_model_results.csv; and the HTML templates under templates/. Dataset-specific citations and license references should be added here after verifying the exact source and version of each dataset.

## Repository

https://github.com/kiranmai2k5/MultiDiseasePrediction
