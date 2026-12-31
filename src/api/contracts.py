from pydantic import BaseModel, Field, field_validator


class TransactionInput(BaseModel):
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(description="Amount of the transaction")

    @field_validator("Amount")
    @classmethod
    def validate_non_neg(cls, value: float):
        if value < 0:
            raise ValueError("The amount mmust be greater than 0")
        return value


class PredictionOutput(BaseModel):
    is_fraud: bool
    fraud_probability: float
    model_version: str