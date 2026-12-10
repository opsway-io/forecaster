import hmac
import os
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from src.predict import forecast_for_monitor, predict_timings_for_monitor

app = FastAPI(title="Opsway Forecaster API")


def _expected_api_key() -> str:
    return (
        os.getenv("OPSWAY_HUB_INTERNAL_KEY")
        or os.getenv("AGENT_API_KEY")
        or ""
    ).strip()


def _auth_enabled() -> bool:
    if _expected_api_key():
        return True
    return os.getenv("AUTH_ENABLED", "").strip().lower() in ("true", "1", "yes")


def verify_internal_auth(authorization: Optional[str] = Header(default=None)) -> None:
    if not _auth_enabled():
        return
    expected = _expected_api_key()
    if not expected:
        raise HTTPException(status_code=401, detail="Unauthorized")
    raw = (authorization or "").strip()
    if not raw.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized")
    provided = raw[len("Bearer ") :].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


class TimingMetrics(BaseModel):
    response_time: float
    dns_lookup: float
    tcp_connection: float
    tls_handshake: float
    server_processing: float
    content_transfer: float
    created_at: Optional[str] = None


class PredictRequest(BaseModel):
    team_id: Optional[int] = None
    monitor_id: int
    timings: list[TimingMetrics]


class PredictResponse(BaseModel):
    anomalies: list[bool]
    predictions: list[float]
    upper_bounds: list[float]
    lower_bounds: list[float]


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_internal_auth)])
def predict(req: PredictRequest):
    if req.team_id is None or req.team_id <= 0:
        raise HTTPException(status_code=400, detail="team_id is required")
    timings_dicts = [t.model_dump() if hasattr(t, "model_dump") else t.dict() for t in req.timings]
    anomalies, predictions, upper_bounds, lower_bounds = predict_timings_for_monitor(
        req.monitor_id, timings_dicts, team_id=req.team_id
    )
    return PredictResponse(
        anomalies=anomalies,
        predictions=predictions,
        upper_bounds=upper_bounds,
        lower_bounds=lower_bounds,
    )


class ForecastRequest(BaseModel):
    team_id: Optional[int] = None
    monitor_id: int
    timestamps: list[str]


class ForecastResponse(BaseModel):
    predictions: list[float]
    upper_bounds: list[float]
    lower_bounds: list[float]


@app.post("/forecast", response_model=ForecastResponse, dependencies=[Depends(verify_internal_auth)])
def forecast(req: ForecastRequest):
    if req.team_id is None or req.team_id <= 0:
        raise HTTPException(status_code=400, detail="team_id is required")
    predictions, upper_bounds, lower_bounds = forecast_for_monitor(
        req.monitor_id, req.timestamps, team_id=req.team_id
    )
    return ForecastResponse(
        predictions=predictions,
        upper_bounds=upper_bounds,
        lower_bounds=lower_bounds,
    )


@app.get("/health")
def health():
    return {"status": "ok"}
