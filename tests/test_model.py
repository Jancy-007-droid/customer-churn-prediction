import joblib
import pandas as pd
from pathlib import Path


# Locate project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Load saved artifacts
model = joblib.load(
    BASE_DIR / "artifacts" / "churn_pipeline.joblib"
)

threshold = joblib.load(
    BASE_DIR / "artifacts" / "churn_threshold.joblib"
)


# Sample customer
sample_customer = pd.DataFrame([{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.5,
    "TotalCharges": 906.0
}])


def test_prediction_probability():
    probabilities = model.predict_proba(sample_customer)

    assert probabilities.shape == (1, 2)
    assert 0 <= probabilities[0][1] <= 1


def test_prediction_class():
    probabilities = model.predict_proba(sample_customer)
    prediction = int(probabilities[0][1] >= threshold)

    assert prediction in [0, 1]


def test_threshold_range():
    assert 0 <= threshold <= 1


def test_unseen_category():
    customer = sample_customer.copy()
    customer["PaymentMethod"] = "New Payment Method"

    probabilities = model.predict_proba(customer)

    assert probabilities.shape == (1, 2)


def test_missing_numeric_value():
    customer = sample_customer.copy()
    customer["MonthlyCharges"] = float("nan")

    probabilities = model.predict_proba(customer)

    assert probabilities.shape == (1, 2)

