"""轻量机器学习：横截面特征 + 滚动岭回归（纯 numpy，无 sklearn）。

用途：把“因子打分”从手工权重换成**用历史数据训练出来的权重**，
并在滚动窗口上做样本外评估（walk-forward），这正是量化里的“训练迭代”。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES = ["r5", "r20", "r60", "r120", "mom_12_1", "vol20", "vol60",
                 "gap20", "gap60", "vratio", "range20", "hi52", "dvol20"]


def build_panel(data: dict[str, pd.DataFrame]) -> dict:
    """把 {symbol: df} 变成对齐的面板矩阵（同时预算好排名数组，训练时直接切片）。"""
    px = pd.DataFrame({s: d.set_index("date")["close"] for s, d in data.items()}).sort_index()
    px = px.ffill()
    vol = pd.DataFrame({s: d.set_index("date")["volume"] for s, d in data.items()}).reindex(px.index).ffill()
    ret = px.pct_change()
    ma20 = px.rolling(20, min_periods=10).mean()
    ma60 = px.rolling(60, min_periods=20).mean()
    ma120 = px.rolling(120, min_periods=40).mean()
    f = {
        "r5": px / px.shift(5) - 1,
        "r20": px / px.shift(20) - 1,
        "r60": px / px.shift(60) - 1,
        "r120": px / px.shift(120) - 1,
        "mom_12_1": (px / px.shift(120) - 1) - (px / px.shift(20) - 1),
        "vol20": ret.rolling(20, min_periods=10).std() * np.sqrt(252),
        "vol60": ret.rolling(60, min_periods=20).std() * np.sqrt(252),
        "gap20": px / ma20 - 1,
        "gap60": px / ma60 - 1,
        "vratio": vol.rolling(5, min_periods=3).mean() / vol.rolling(60, min_periods=20).mean(),
        "range20": (px.rolling(20).max() - px.rolling(20).min()) / px,
        "hi52": px / px.rolling(250, min_periods=60).max() - 1,
        "dvol20": ret.clip(upper=0).rolling(20, min_periods=10).std() * np.sqrt(252),
        "ma120": ma120,
    }
    ranked = {k: cross_rank(v).to_numpy(dtype=float) for k, v in f.items() if k in FEATURE_NAMES}
    return {"px": px, "ret": ret, "features": f, "vol60": f["vol60"],
            "ranked": ranked, "cols": list(px.columns), "px_arr": px.to_numpy(dtype=float),
            "fwd_cache": {}}


def cross_rank(df: pd.DataFrame) -> pd.DataFrame:
    """按日做横截面排名（-1~1），抗极值。"""
    return (df.rank(axis=1, pct=True) - 0.5) * 2.0


def _forward_rank(panel: dict, horizon: int) -> np.ndarray:
    cache = panel["fwd_cache"]
    if horizon not in cache:
        px = panel["px"]
        fwd = px.shift(-horizon) / px - 1.0
        cache[horizon] = cross_rank(fwd).to_numpy(dtype=float)
    return cache[horizon]


def stack_samples(panel: dict, dates: pd.DatetimeIndex, symbols: list[str],
                  horizon: int, rank: bool = True,
                  rank_y: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """构造训练样本：X=(n_samples, n_features)，y=未来 horizon 日收益排名。

    走预计算数组的切片，避免每个窗口重复做排名（训练速度差 10 倍以上）。
    """
    cols = panel["cols"]
    col_idx = np.array([cols.index(c) for c in symbols if c in cols], dtype=int)
    pos = panel["px"].index.get_indexer(dates)
    pos = pos[pos >= 0]
    if len(pos) == 0:
        return np.empty((0, len(FEATURE_NAMES))), np.empty(0), []
    mats = [panel["ranked"][name][np.ix_(pos, col_idx)].ravel() for name in FEATURE_NAMES]
    X = np.stack(mats, axis=1)
    y_all = _forward_rank(panel, horizon) if rank_y else None
    if rank_y:
        y = y_all[np.ix_(pos, col_idx)].ravel()
    else:
        px = panel["px_arr"]
        fwd = np.full_like(px, np.nan)
        fwd[:-horizon] = px[horizon:] / px[:-horizon] - 1.0
        y = fwd[np.ix_(pos, col_idx)].ravel()
    names = np.repeat(np.array([cols[i] for i in col_idx]), len(pos))
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    return X[ok], y[ok], list(names[ok])


def predict_at(panel: dict, date, symbols: list[str], model, rank: bool = True) -> pd.Series:
    cols = panel["cols"]
    col_idx = np.array([cols.index(c) for c in symbols if c in cols], dtype=int)
    pos = panel["px"].index.get_indexer([pd.Timestamp(date)])[0]
    out = pd.Series(np.nan, index=[cols[i] for i in col_idx])
    if pos < 0 or len(col_idx) == 0:
        return out
    mats = [panel["ranked"][name][pos, col_idx] for name in FEATURE_NAMES]
    X = np.stack(mats, axis=1)
    ok = np.isfinite(X).all(axis=1)
    if ok.any():
        out.iloc[np.where(ok)[0]] = model.predict(X[ok])
    return out


class RidgeModel:
    """标准化 + 岭回归，带截距；闭式解，几行 numpy。"""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.mu = None
        self.sd = None
        self.w = None
        self.b = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeModel":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-9] = 1.0
        Z = (X - self.mu) / self.sd
        Z1 = np.hstack([np.ones((len(Z), 1)), Z])
        n, k = Z1.shape
        A = Z1.T @ Z1 + self.alpha * np.eye(k)
        A[0, 0] -= self.alpha        # 截距不正则化
        self.w = np.linalg.solve(A, Z1.T @ y)
        self.b = float(self.w[0])
        self.w = self.w[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=float) - self.mu) / self.sd
        return self.b + Z @ self.w

    def coef(self) -> dict:
        return {k: round(float(v), 5) for k, v in zip(FEATURE_NAMES, self.w)}

    def r2(self, X: np.ndarray, y: np.ndarray) -> float:
        p = self.predict(X)
        ss_res = float(((y - p) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0


def rank_ic(pred: pd.Series, actual: pd.Series) -> float:
    """Spearman 秩相关（手写实现，避免依赖 scipy）。"""
    df = pd.concat([pred, actual], axis=1).dropna()
    if len(df) < 5:
        return float("nan")
    a = df.iloc[:, 0].rank()
    b = df.iloc[:, 1].rank()
    if a.std(ddof=1) < 1e-12 or b.std(ddof=1) < 1e-12:
        return float("nan")
    return float(a.corr(b))
