"""Local inference service. Only load a trusted, locally trained artifact."""
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from churn.schema import Customer, FEATURES

ROOT = Path(__file__).resolve().parents[1]


def create_app(model_path: Path = ROOT / "models/churn.joblib"):
    @asynccontextmanager
    async def lifespan(app):
        app.state.bundle = joblib.load(model_path)
        yield

    app = FastAPI(title="Churn Insights", version="1.0.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(ROOT / "web/index.html")

    @app.get("/health")
    def health():
        return {"status": "ready"}

    @app.get("/metrics")
    def evaluation():
        return app.state.bundle["metrics"]

    @app.post("/predict")
    def predict(customer: Customer):
        bundle = app.state.bundle
        row = pd.DataFrame([customer.model_dump()], columns=list(FEATURES))
        score = float(bundle["model"].predict_proba(row)[0, 1])
        return {"risk_score": score, "flag_for_review": bool(score >= bundle["threshold"]),
                "threshold": bundle["threshold"], "model": bundle["metrics"]["selected_model"]}

    @app.post("/predict/batch")
    def batch(customers: list[Customer]):
        if not 1 <= len(customers) <= 100:
            raise HTTPException(422, "Batch must contain 1–100 customers")
        return [predict(customer) for customer in customers]

    return app


app = create_app()
