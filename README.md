Customer Churn Prediction — Mini Production ML System

1. Project Overview

This project develops a machine learning system to predict whether a telecom customer is likely to discontinue their service.

The system uses the Kaggle Telco Customer Churn dataset and implements a complete machine learning workflow, from data preparation and model training to API-based inference and production monitoring.

2. Problem Statement

Customer churn affects business revenue and customer retention. The objective is to identify customers who are likely to leave so that businesses can take appropriate retention measures.

Target variable: Churn

1: Customer churned

0: Customer did not churn

3. Dataset

Source: Kaggle — Telco Customer Churn

Dataset size: 7,043 records and 21 original columns.

The dataset is cross-sectional and does not contain a suitable historical timestamp for temporal splitting. Therefore, stratified train, validation and test splitting was used.

4. Technology Stack

Python

Pandas and NumPy

Scikit-learn

Matplotlib

Joblib

FastAPI

Pydantic

Uvicorn

Pytest

5. Project Structure

Customer_Churn_Prediction/
├── artifacts/
├── data/
├── notebooks/
├── serving/
│   ├── __init__.py
│   ├── app.py
│   └── schemas.py
├── src/
├── tests/
│   └── test_model.py
├── requirements.txt
└── README.md

6. How to Run

Create a virtual environment

python -m venv .venv

Activate it on Windows

.venv\Scripts\activate

Install dependencies

pip install -r requirements.txt

Start the API

python -m uvicorn serving.app:app --reload

Access API documentation

http://127.0.0.1:8000/docs

Run automated tests

python -m pytest tests/ -v

7. Model and Evaluation

The project evaluates a Dummy Classifier baseline, Logistic Regression and Random Forest.

The evaluation includes precision, recall, F1-score, ROC-AUC and PR-AUC. The classification threshold is selected using validation data, while final performance is measured on the separate test set.

Actual evaluation results are documented in the project report.

8. Production Features

Saved preprocessing and model pipeline

Configurable classification threshold

FastAPI inference interface

Pydantic input validation

Inference latency profiling

Robustness checks

PSI-based numerical feature drift monitoring

API error handling and manual-review fallback

9. Limitations

The dataset does not contain historical snapshots or a suitable timestamp for temporal validation. Stratified splitting was therefore used.

PSI monitoring currently compares training and test distributions as a demonstration. A deployed system would monitor newly arriving production data.

10. Repository

GitHub repository: https://github.com/Jancy-007-droid/customer-churn-prediction