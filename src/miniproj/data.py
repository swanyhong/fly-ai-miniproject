"""트랙별 데이터 로더. 모든 팀이 동일한 분할(고정 시드)을 사용한다."""
import os
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .common import ROOT, SEED

DATA = ROOT / "data"
ESG_FUEL = ["coal_co2_per_capita", "oil_co2_per_capita", "gas_co2_per_capita", "cement_co2_per_capita"]
ESG_KEEP = ["country", "iso_code", "year", "population", "gdp", "co2_per_capita", "energy_per_capita", *ESG_FUEL,
            "methane_per_capita", "primary_energy_consumption"]
ESG_SPLIT = {"train": (1990, 2012), "val": (2013, 2016), "test": (2017, 2021)}  # 특성 연도 기준, 목표는 다음 해


@dataclass
class Track:
    name: str
    task: str                 # classification | regression
    primary: str              # 팀 비교 때 우선하는 지표
    description: str
    X_train: object = None
    y_train: object = None
    X_val: object = None
    y_val: object = None
    X_test: object = None
    y_test: object = None
    classes: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def models_dir(self):
        p = Path(os.environ.get("MINIPROJ_MODELS", ROOT / "models")) / self.name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def summary(self):
        print(f"[{self.name}] {self.description}\n  과제={self.task}, 대표 지표={self.primary}")
        for s in ("train", "val", "test"):
            X, y = getattr(self, f"X_{s}"), getattr(self, f"y_{s}")
            if self.task == "classification":
                ratio = {int(k): round(float(v), 4) for k, v in pd.Series(np.ravel(y)).value_counts(normalize=True).items()}
                extra = f"  클래스 비율={ratio}"
            else:
                extra = f"  목표 평균={float(np.mean(y)):.2f}"
            print(f"  {s:5s} X={X.shape}{extra}")


def esg_panel(raw):
    """OWID 원본 → 국가-연도 패널 (1990~2022, 국가만). 연료별 CO2 결측은 0 으로 채운다(가정)."""
    df = raw[raw["iso_code"].notna() & raw["year"].between(1990, 2022)].copy()
    df = df[df["iso_code"].str.len() == 3]
    df[ESG_FUEL] = df[ESG_FUEL].fillna(0)
    df = df[ESG_KEEP].dropna(subset=["population", "gdp", "co2_per_capita", "energy_per_capita",
                                     "methane_per_capita", "primary_energy_consumption"])
    return df.sort_values(["iso_code", "year"]).reset_index(drop=True)


def _esg_supervised(panel):
    nxt = panel[["iso_code", "year", "co2_per_capita"]].copy()
    nxt["year"] -= 1
    m = panel.merge(nxt.rename(columns={"co2_per_capita": "target_next"}), on=["iso_code", "year"])
    m["gdp_per_capita"] = m["gdp"] / m["population"]
    feats = ["population", "gdp_per_capita", "co2_per_capita", "energy_per_capita", *ESG_FUEL,
             "methane_per_capita", "primary_energy_consumption"]
    return m, feats


def _load_esg():
    if os.environ.get("MINIPROJ_DEMO"):
        from .demo import esg
        panel = esg_panel(esg())
    else:
        panel = pd.read_csv(DATA / "esg" / "esg_panel.csv")
    m, feats = _esg_supervised(panel)
    t = Track("esg", "regression", "rmse", "국가별 다음 해 1인당 CO2 배출량(톤) 예측 — OWID CO2 데이터 (CC BY 4.0)")
    for s, (a, b) in ESG_SPLIT.items():
        part = m[m["year"].between(a, b)]
        setattr(t, f"X_{s}", part[feats].reset_index(drop=True))
        setattr(t, f"y_{s}", part["target_next"].reset_index(drop=True))
        t.meta[s] = part[["country", "iso_code", "year"]].reset_index(drop=True)
    return t


def _load_fraud():
    from sklearn.model_selection import train_test_split
    if os.environ.get("MINIPROJ_DEMO"):
        from .demo import fraud
        df = fraud()
    else:
        df = pd.read_csv(DATA / "fraud" / "creditcard_sample.csv.gz")
    X, y = df.drop(columns="Class"), df["Class"].astype(int)
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=SEED)
    t = Track("fraud", "classification", "pr_auc", "신용카드 거래 사기 탐지(Class=1 이 사기) — 극단적 불균형 표 데이터")
    for s, a, b in (("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)):
        setattr(t, f"X_{s}", a.reset_index(drop=True))
        setattr(t, f"y_{s}", b.reset_index(drop=True))
    t.classes = ["정상", "사기"]
    return t


def _load_med(flag="pneumoniamnist"):
    t = Track("med", "classification", "f1", "흉부 X-ray(28x28) 폐렴 여부 분류 — MedMNIST v3 PneumoniaMNIST (CC BY 4.0)")
    if os.environ.get("MINIPROJ_DEMO"):
        from .demo import med
        for s, (X, y) in med().items():
            setattr(t, f"X_{s}", X)
            setattr(t, f"y_{s}", y)
    else:
        z = np.load(DATA / "med" / f"{flag}.npz")
        for s in ("train", "val", "test"):
            setattr(t, f"X_{s}", z[f"{s}_images"].astype("float32") / 255.0)
            setattr(t, f"y_{s}", z[f"{s}_labels"].ravel().astype(int))
    t.classes = ["정상", "폐렴"]
    return t


_LOADERS = {"med": _load_med, "fraud": _load_fraud, "esg": _load_esg}


def load_track(name):
    if name not in _LOADERS:
        raise ValueError(f"track 은 {list(_LOADERS)} 중 하나여야 합니다.")
    return _LOADERS[name]()
