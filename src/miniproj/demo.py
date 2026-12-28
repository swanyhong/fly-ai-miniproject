"""데이터 없이 노트북·스크립트를 점검하기 위한 합성 데이터 (MINIPROJ_DEMO=1). 실제 수업에서는 사용하지 않는다."""
import numpy as np
import pandas as pd


def fraud(seed=0):
    rng = np.random.default_rng(seed)
    n = 6000
    y = (rng.random(n) < 0.015).astype(int)
    X = rng.normal(size=(n, 28))
    X[y == 1, :5] += rng.normal(1.8, 0.5, size=(int(y.sum()), 5))
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172800, n)))
    df["Amount"] = rng.lognormal(3, 1.2, n)
    df["Class"] = y
    return df


def med(seed=0):
    rng = np.random.default_rng(seed)

    def make(n):
        y = (rng.random(n) < 0.6).astype(int)
        X = rng.normal(0.3, 0.1, size=(n, 28, 28)).astype("float32")
        X[y == 1, 8:20, 8:20] += 0.25
        return np.clip(X, 0, 1), y
    return {k: make(n) for k, n in (("train", 800), ("val", 200), ("test", 200))}


def esg(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(30):
        base, trend = rng.uniform(1, 12), rng.normal(0, 0.05)
        co2 = base
        for y in range(1990, 2023):
            co2 = max(0.1, co2 * (1 + trend + rng.normal(0, 0.03)))
            pop = 1e7 * (1 + 0.01 * (y - 1990))
            rows.append(dict(country=f"C{c:02d}", iso_code=f"C{c:02d}", year=y, population=pop,
                             gdp=pop * 8000 * (1 + 0.02 * (y - 1990)) * (1 + 0.1 * c / 30),
                             co2_per_capita=co2, energy_per_capita=co2 * 4000 + rng.normal(0, 500),
                             coal_co2_per_capita=co2 * 0.4, oil_co2_per_capita=co2 * 0.35,
                             gas_co2_per_capita=co2 * 0.2, cement_co2_per_capita=co2 * 0.03,
                             methane_per_capita=rng.uniform(0.5, 2), primary_energy_consumption=pop * co2 * 3e-3))
    return pd.DataFrame(rows)
