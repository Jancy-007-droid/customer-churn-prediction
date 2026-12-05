import time
import requests
import numpy as np

URL = "http://127.0.0.1:8000/predict"

customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35,
    "TotalCharges": 844.20
}

# Warm-up request
response = requests.post(URL, json=customer)
response.raise_for_status()

latencies = []

# Measure 100 sequential requests
for i in range(100):
    start = time.perf_counter()
    response = requests.post(URL, json=customer)
    end = time.perf_counter()

    response.raise_for_status()
    latencies.append((end - start) * 1000)

print("\nAPI PERFORMANCE RESULTS")
print("-----------------------")
print("Requests:", len(latencies))
print(f"p50 latency: {np.percentile(latencies, 50):.2f} ms")
print(f"p95 latency: {np.percentile(latencies, 95):.2f} ms")
print(f"p99 latency: {np.percentile(latencies, 99):.2f} ms")
print(f"Mean latency: {np.mean(latencies):.2f} ms")
print(f"Maximum latency: {np.max(latencies):.2f} ms")
