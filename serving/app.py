from fastapi import FastAPI
import pandas as pd
import joblib
from pathlib import Path

from serving.schemas import CustomerInput


# Locate project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Load trained model and threshold
model = joblib.load(
    BASE_DIR / "artifacts" / "churn_pipeline.joblib"
)

threshold = joblib.load(
    BASE_DIR / "artifacts" / "churn_threshold.joblib"
)


# Initialize API
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict telecom customer churn",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running"
    }


@app.post("/predict")
def predict_churn(customer: CustomerInput):

    try:

        customer_data = pd.DataFrame(
            [customer.model_dump()]
        )

        probability = float(
            model.predict_proba(customer_data)[0][1]
        )

        prediction = int(probability >= threshold)

        return {
            "churn_prediction": prediction,
            "churn_status": (
                "Likely to Churn"
                if prediction == 1
                else "Not Likely to Churn"
            ),
            "churn_probability": round(probability, 4),
            "threshold_used": float(threshold)
        }

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail={
                "message": "Prediction service temporarily unavailable.",
                "fallback": "Please retry later or use manual review."
            }
        )
    


from fastapi import FastAPI, HTTPException




# # Build the API
# from fastapi import FastAPI
# import pandas as pd
# import joblib
# from pathlib import Path

# from serving.schemas import CustomerInput


# # Project directory
# BASE_DIR = Path(__file__).resolve().parents[1]

# # Load trained model and threshold
# model_path = BASE_DIR / "artifacts" / "churn_pipeline.joblib"
# threshold_path = BASE_DIR / "artifacts" / "churn_threshold.joblib"

# model = joblib.load(model_path)
# threshold = joblib.load(threshold_path)


# # Create FastAPI application
# app = FastAPI(
#     title="Customer Churn Prediction API",
#     description="Predict whether a telecom customer is likely to churn.",
#     version="1.0.0"
# )


# # Health-check endpoint
# @app.get("/")
# def home():
#     return {
#         "message": "Customer Churn Prediction API is running"
#     }


# # Prediction endpoint
# @app.post("/predict")
# def predict_churn(customer: CustomerInput):

#     # Convert input into a DataFrame
#     customer_data = pd.DataFrame(
#         [customer.model_dump()]
#     )

#     # Predict churn probability
#     probability = float(
#         model.predict_proba(customer_data)[0][1]
#     )

#     # Apply selected classification threshold
#     prediction = int(probability >= threshold)

#     return {
#         "churn_prediction": prediction,
#         "churn_status": (
#             "Likely to Churn"
#             if prediction == 1
#             else "Not Likely to Churn"
#         ),
#         "churn_probability": round(probability, 4),
#         "threshold_used": threshold
#     }

# from fastapi import FastAPI

# app = FastAPI(
#     title="Customer Churn Prediction API",
#     description="Predict whether a telecom customer is likely to churn.",
#     version="1.0.0"
# )
# from fastapi import FastAPI

# app = FastAPI(
#     title="Customer Churn Prediction API",
#     version="1.0.0"
# )

# @app.get("/")
# def home():
#     return {
#         "message": "Customer Churn Prediction API is running"
#     }
