"""Reproducible model selection; test fold stays untouched until evaluation."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, fbeta_score,
    precision_score, recall_score, roc_auc_score, f1_score, accuracy_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churn.schema import FEATURES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/customer_churn.csv"
SEED = 42


def metrics(y, scores, threshold):
    pred = scores >= threshold
    return {
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "average_precision": round(float(average_precision_score(y, scores)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y, pred, beta=2, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y, scores)), 4),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def run(data_path=DATA, output=ROOT / "models", report=ROOT / "reports/metrics.json"):
    raw = pd.read_csv(data_path)
    x = raw[list(FEATURES.values())].rename(columns={v: k for k, v in FEATURES.items()})
    y = raw["Churn"].astype(int)
    if x.isna().any().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Expected complete feature data and binary labels")
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    dev, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(x, y, groups))
    tr, va = next(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(
        x.iloc[dev], y.iloc[dev], groups[dev]))
    train, val = dev[tr], dev[va]
    assert not (set(groups[train]) & set(groups[val]) or set(groups[dev]) & set(groups[test]))
    candidates = {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        "random_forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=3,
                                               class_weight="balanced", random_state=SEED, n_jobs=1),
    }
    validation = {}
    for name, model in candidates.items():
        model.fit(x.iloc[train], y.iloc[train])
        scores = model.predict_proba(x.iloc[val])[:, 1]
        validation[name] = metrics(y.iloc[val], scores, 0.5)
    winner = max((n for n in candidates if n != "baseline"), key=lambda n: validation[n]["average_precision"])
    model = candidates[winner]
    scores = model.predict_proba(x.iloc[val])[:, 1]
    threshold = float(max(np.arange(0.05, 0.96, 0.01),
                          key=lambda t: fbeta_score(y.iloc[val], scores >= t, beta=2, zero_division=0)))
    threshold = round(threshold, 2)
    holdout = metrics(y.iloc[test], model.predict_proba(x.iloc[test])[:, 1], threshold)
    baseline = metrics(y.iloc[test], candidates["baseline"].predict_proba(x.iloc[test])[:, 1], 0.5)
    result = {
        "dataset": "UCI Iranian Churn", "sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        "rows": len(raw), "churn_rate": round(float(y.mean()), 4),
        "unique_feature_patterns": len(set(groups)), "seed": SEED,
        "splits": {n: {"rows": len(s), "positives": int(y.iloc[s].sum())}
                   for n, s in [("train", train), ("validation", val), ("test", test)]},
        "selection_metric": "validation average precision", "threshold_objective": "validation F2",
        "validation_at_0_5": validation, "selected_model": winner, "threshold": threshold,
        "test": holdout, "test_baseline": baseline,
        "sklearn_version": sklearn.__version__, "features": list(FEATURES),
    }
    output.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "metrics": result}, output / "churn.joblib")
    report.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
