"""평가·기록·재현성 공용 함수. 모든 팀이 같은 기준으로 지표를 계산하도록 한다."""
import datetime as dt
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def flat(X):
    """(N, H, W) 이미지를 (N, H*W) 표 형태로 바꾼다 (ML 모델용)."""
    return np.asarray(X).reshape(len(X), -1)


def evaluate(d, y_true, y_pred=None, y_score=None):
    """분류: accuracy/precision/recall/f1(+roc_auc, pr_auc). 회귀: rmse/mae/r2. y_score 는 양성 클래스 확률."""
    y_true = np.asarray(y_true).ravel()
    if d.task == "regression":
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        y_pred = np.asarray(y_pred).ravel()
        return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                "mae": float(mean_absolute_error(y_true, y_pred)),
                "r2": float(r2_score(y_true, y_pred))}
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    y_pred = np.asarray(y_pred).ravel()
    avg = "binary" if len(np.unique(y_true)) <= 2 else "macro"
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
           "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
           "f1": f1_score(y_true, y_pred, average=avg, zero_division=0)}
    if y_score is not None and avg == "binary":
        y_score = np.asarray(y_score).ravel()
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return {k: float(v) for k, v in out.items()}


def results_path():
    return Path(os.environ.get("MINIPROJ_RESULTS", ROOT / "reports" / "results.csv"))


def log_result(d, name, family, metrics, split="val", note=""):
    """실험 결과를 reports/results.csv 에 누적한다. family: 'ML' | 'DL', split: 'val' | 'test'."""
    row = {"time": dt.datetime.now().isoformat(timespec="seconds"), "track": d.name,
           "team": os.environ.get("TEAM_NAME", "team"), "family": family, "model": name,
           "split": split, "note": note, **{k: round(v, 5) for k, v in metrics.items()}}
    p = results_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if p.exists():
        df = pd.concat([pd.read_csv(p), df], ignore_index=True)
    df.to_csv(p, index=False)
    return row


def load_results(d=None):
    p = results_path()
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    return df if d is None else df[df["track"] == d.name]


class Persistence:
    """올해 값을 내년 예측으로 그대로 쓰는 기준선(ESG 트랙). 모든 모델이 반드시 이겨야 하는 상대."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X["co2_per_capita"], dtype=float)


class DeltaRegressor:
    """'내년 - 올해' 변화량을 학습하는 래퍼(ESG 트랙 체크포인트용)."""

    def __init__(self, base):
        self.base = base

    def fit(self, X, y):
        self.base.fit(X, np.asarray(y, dtype=float) - np.asarray(X["co2_per_capita"], dtype=float))
        return self

    def predict(self, X):
        return np.asarray(X["co2_per_capita"], dtype=float) + self.base.predict(X)
