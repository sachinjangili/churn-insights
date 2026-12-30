"""Shared training and serving feature contract."""
from pydantic import BaseModel, ConfigDict, Field

FEATURES = {
    "call_failures": "Call  Failure",
    "complaint": "Complains",
    "subscription_months": "Subscription  Length",
    "charge_band": "Charge  Amount",
    "call_seconds": "Seconds of Use",
    "call_count": "Frequency of use",
    "sms_count": "Frequency of SMS",
    "distinct_numbers": "Distinct Called Numbers",
    "tariff_plan": "Tariff Plan",
}


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    call_failures: int = Field(ge=0, le=1000000)
    complaint: int = Field(ge=0, le=1)
    subscription_months: int = Field(ge=0, le=1200)
    charge_band: int = Field(ge=0, le=10)
    call_seconds: int = Field(ge=0, le=100000000)
    call_count: int = Field(ge=0, le=1000000)
    sms_count: int = Field(ge=0, le=1000000)
    distinct_numbers: int = Field(ge=0, le=1000000)
    tariff_plan: int = Field(ge=1, le=2)
