# Churn Insights

**An end-to-end telecom customer churn prediction and retention analytics lab.**

[![Train and test](https://github.com/sachinjangili/churn-insights/actions/workflows/ci.yml/badge.svg)](https://github.com/sachinjangili/churn-insights/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3670A0)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688)

A machine learning portfolio project that turns historical, anonymized
telecom activity into a risk score and a review flag. It compares models
against a majority baseline, measures the rare positive class, and serves
predictions through a tested API and responsive dashboard.

![Actual dashboard screenshot with a sample prediction](reports/dashboard.png)

[View measured holdout chart](reports/evaluation.svg).

## Measured results

UCI Iranian Churn, 3,150 records, 15.71% churn. All reported test numbers
come from a held-out set of 626 rows (100 churners).

| Metric | Majority baseline | Selected Random Forest |
|---|---:|---:|
| ROC AUC | 0.5000 | **0.9669** |
| Average precision | 0.1597 | **0.8401** |
| Recall | 0% | **94%** |
| Precision | 0% | 67.63% |
| F1 | 0 | 0.7866 |
| Accuracy | 84.03% | 91.85% |

At the validation-selected threshold of 0.33: 94 true positives, 6 false
negatives, 45 false positives, 481 true negatives. This is a historical
benchmark, not a production claim. See the [model card](reports/MODEL_CARD.md)
and [evaluation JSON](reports/metrics.json).

## Architecture

```mermaid
flowchart LR
    D[UCI CSV] --> P[Group-aware train / validation / test]
    P --> M[Logistic regression and Random Forest]
    M --> V[Validation model and F2 threshold selection]
    V --> T[Holdout metrics]
    V --> A[Local model artifact]
    A --> F[FastAPI inference]
    T --> F
    F --> U[Browser dashboard and API clients]
```

- **ML:** pandas, NumPy, scikit-learn; group-aware splitting; class weighting;
  separate validation for model/threshold selection; ROC AUC, AP, F2 and Brier score.
- **Backend:** FastAPI, Pydantic validation, health, single and bounded batch inference.
- **Frontend:** responsive HTML/CSS/JavaScript dashboard, live model evaluation and examples.
- **Engineering:** pinned primary dependencies, reproducible training, pytest,
  Ruff, Docker and GitHub Actions. Trained artifacts stay out of Git.

## Quick start

Python 3.12 recommended. No API key or paid service.

```bash
git clone https://github.com/sachinjangili/churn-insights.git
cd churn-insights
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m churn.train
python -m pytest -q
uvicorn churn.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the dashboard and
http://127.0.0.1:8000/docs for interactive API documentation.
Select an example, adjust inputs, and click **Analyze risk**.

### Docker

```bash
docker build -t churn-insights .
docker run --rm -p 127.0.0.1:8000:8000 churn-insights
```

The image trains the model from the bundled, attributed dataset at build time.
The server runs as a non-root user. Keep this educational service local.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Readiness |
| GET | /metrics | Training and holdout evaluation |
| POST | /predict | One customer prediction |
| POST | /predict/batch | 1–100 validated profiles |
| GET | /docs | OpenAPI UI |

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"call_failures":3,"complaint":0,"subscription_months":40,"charge_band":3,"call_seconds":6000,"call_count":100,"sms_count":70,"distinct_numbers":22,"tariff_plan":1}'
```

Returns a risk score in [0, 1], review flag, threshold, and model name.
The risk score is not calibrated. No customer input is persisted by the app.

## Repository layout

```text
churn/        Shared schema, training and inference service
data/         Original licensed CSV and dataset attribution
web/          Dashboard
tests/        API, input schema and evaluation checks
reports/      evaluation, model card, interview guide and screenshot
.github/      Automated verification workflow
Dockerfile    Container build
```

## Data and responsible use

[Iranian Churn Dataset (2020), UCI ML Repository](https://doi.org/10.24432/C5JW3Z),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See
[data attribution](data/README.md). The input contract excludes direct age,
status and derived customer value. We group identical feature patterns to
reduce cross-split contamination; temporal validation and calibration remain
future work. Never load an untrusted joblib file. No secrets are required.

This is an AI-assisted portfolio learning project, not a deployed enterprise
product. [Interview walkthrough](reports/INTERVIEW_GUIDE.md) explains design
choices and limitations.
