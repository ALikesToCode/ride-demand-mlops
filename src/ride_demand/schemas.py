"""Request and response schemas shared by the HTTP service and the batch CLI."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# A real hour from the holdout window (2012-12-31 21:00), as `sample-requests` writes it.
_EXAMPLE: dict[str, Any] = {
    "timestamp": "2012-12-31T21:00:00",
    "holiday": False,
    "weathersit": 1,
    "temp": 0.26,
    "atemp": 0.2576,
    "hum": 0.6,
    "windspeed": 0.1642,
    "cnt_lag_24h": 47,
    "cnt_lag_168h": 22,
}


class HourInput(BaseModel):
    """Inputs for one hour. Weather values use the source dataset's 0-1 scaling."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [_EXAMPLE]})

    timestamp: datetime = Field(
        description="Start of the hour in the system's local time, without a timezone."
    )
    holiday: bool = Field(description="Whether the day is a public holiday.")
    weathersit: int = Field(
        ge=1, le=4, description="1 clear, 2 mist or cloud, 3 light rain or snow, 4 heavy rain."
    )
    temp: float = Field(ge=0.0, le=1.0, description="Temperature, scaled 0-1 as in the source.")
    atemp: float = Field(ge=0.0, le=1.0, description="Feels-like temperature, scaled 0-1.")
    hum: float = Field(ge=0.0, le=1.0, description="Relative humidity, scaled 0-1.")
    windspeed: float = Field(ge=0.0, le=1.0, description="Wind speed, scaled 0-1.")
    cnt_lag_24h: int = Field(ge=0, description="Rentals in the same hour one day earlier.")
    cnt_lag_168h: int = Field(ge=0, description="Rentals in the same hour one week earlier.")

    @field_validator("timestamp")
    @classmethod
    def _on_the_hour(cls, value: datetime) -> datetime:
        if value.tzinfo is not None:
            raise ValueError("timestamp must be local time without a timezone offset")
        if value.minute or value.second or value.microsecond:
            raise ValueError("timestamp must be the start of an hour (minutes and seconds 0)")
        return value


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instances: list[HourInput] = Field(min_length=1, max_length=10_000)


class Prediction(BaseModel):
    timestamp: datetime
    predicted_count: float


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    predictions: list[Prediction]


class Contribution(BaseModel):
    feature: str
    value: float = Field(description="The feature value the model saw.")
    shap_log: float = Field(description="SHAP value in the model's log-count space.")
    multiplier: float = Field(description="exp(shap_log): factor on the expected count.")


class Explanation(BaseModel):
    timestamp: datetime
    predicted_count: float
    base_count: float = Field(description="Expected count before any feature is considered.")
    contributions: list[Contribution]


class ExplainResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    explanations: list[Explanation]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_version: str | None


class ReadyResponse(HealthResponse):
    detail: str | None = None


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    created_at: datetime
    algorithm: str
    hyperparameters: dict[str, Any]
    feature_columns: list[str]
    training_window: dict[str, Any]
    selection: dict[str, Any]
    sklearn_version: str
    model_sha256: str
