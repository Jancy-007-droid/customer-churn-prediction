from pydantic import BaseModel, Field


class CustomerInput(BaseModel):

    SeniorCitizen: int = Field(ge=0, le=1)
    tenure: int = Field(ge=0)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    gender: str
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str



# # Define the input schema
# from pydantic import BaseModel, Field


# class CustomerInput(BaseModel):

#     # Numerical features
#     SeniorCitizen: int = Field(ge=0, le=1)
#     tenure: int = Field(ge=0)
#     MonthlyCharges: float = Field(ge=0)
#     TotalCharges: float = Field(ge=0)

#     # Categorical features
#     gender: str
#     Partner: str
#     Dependents: str
#     PhoneService: str
#     MultipleLines: str
#     InternetService: str
#     OnlineSecurity: str
#     OnlineBackup: str
#     DeviceProtection: str
#     TechSupport: str
#     StreamingTV: str
#     StreamingMovies: str
#     Contract: str
#     PaperlessBilling: str
#     PaymentMethod: str
