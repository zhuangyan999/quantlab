"""训练出来的策略：滚动训练岭回归打分 → 选股 → 波动率目标 → 下单。

与手工因子不同，这里的权重来自历史数据；每 retrain 个交易日重新拟合一次，
只用“当时已经实现”的样本（特征日 <= T - horizon），所以不存在未来函数。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.universe import BY_SYMBOL
from ..ml.model import RidgeModel, build_panel, predict_at, stack_samples
from .advanced import _PortfolioBase


class LearnedAlpha(_PortfolioBase):
    name = "学习型选股"
    description = "实验：滚动训练岭回归打分选股（样本外 IC 0.07，但组合层未跑赢风险平价）"

    def __init__(self, horizon: int = 10, train_days: int = 250, retrain: int = 20,
                 top_n: int = 10, ridge_alpha: float = 3.0, target_vol: float = 0.16,
                 max_leverage: float = 1.2, rebalance: int = 10, band: float = 0.08,
                 min_score: float = 0.1, long_only: bool = True, buffer_mult: float = 3.0,
                 regime_ma: int = 0, regime_scale: float = 0.6):
        self.horizon, self.train_days, self.retrain = horizon, train_days, retrain
        self.top_n, self.ridge_alpha = top_n, ridge_alpha
        self.target_vol, self.max_leverage = target_vol, max_leverage
        self.rebalance, self.band = rebalance, band
        self.min_score, self.long_only = min_score, long_only
        self.buffer_mult = buffer_mult
        self.regime_ma, self.regime_scale = regime_ma, regime_scale
        self._last = -10**6
        self._model: RidgeModel | None = None
        self._last_fit = -10**6
        self.fits: list[dict] = []
        self.oos_ic: list[float] = []

    def setup(self, data: dict[str, pd.DataFrame]) -> None:
        super().setup(data)
        self.panel = build_panel(data)
        self._dates = self.panel["px"].index
        idx = self.panel["px"].mean(axis=1)
        self._idx = idx
        self._idx_ma = idx.rolling(max(20, self.regime_ma), min_periods=20).mean() if self.regime_ma else None

    # ---------- 训练 ----------
    def _fit(self, ctx) -> None:
        idx = self._dates.get_indexer([pd.Timestamp(ctx.date)])[0]
        if idx < 0:
            return
        end = idx - self.horizon
        start = max(0, end - self.train_days)
        if end - start < 60:
            return
        dates = self._dates[start:end]
        X, y, _ = stack_samples(self.panel, dates, list(self.panel["px"].columns), self.horizon)
        if len(y) < 300:
            return
        m = RidgeModel(alpha=self.ridge_alpha).fit(X, y)
        r2 = m.r2(X, y)
        self._model = m
        self._last_fit = ctx.i
        self.fits.append({"date": str(ctx.date)[:10], "n": int(len(y)), "r2": round(r2, 4),
                          "coef": m.coef()})

    # ---------- 交易 ----------
    def on_bar(self, ctx):
        if ctx.i - self._last < self.rebalance:
            return
        self._last = ctx.i
        if self._model is None or (ctx.i - self._last_fit) >= self.retrain:
            self._fit(ctx)
        if self._model is None:
            return
        d = pd.Timestamp(ctx.date)
        if d not in self.panel["px"].index:
            return
        live = [s for s in self.panel["px"].columns if ctx.has(s)]
        if len(live) < 10:
            return
        scores = predict_at(self.panel, d, live, self._model).dropna()
        scores = scores[scores > self.min_score] if self.min_score else scores
        if scores.empty:
            self._apply(ctx, {}, self.band)
            return
        # 行业上限，避免全押一个板块
        ranked = scores.sort_values(ascending=False)
        # 持仓缓冲：老仓位只要还在前 top_n*buffer 名里就继续持有，显著降换手
        held = [s for s, p in ctx.account.positions.items() if p.qty > 0 and s in ranked.index]
        buffer_set = set(ranked.index[: max(self.top_n, int(self.top_n * self.buffer_mult))])
        picks: list[str] = [s for s in held if s in buffer_set][: self.top_n]
        per_sector: dict[str, int] = {}
        for s in picks:
            sec = BY_SYMBOL[s].sector if s in BY_SYMBOL else "NA"
            per_sector[sec] = per_sector.get(sec, 0) + 1
        for s in ranked.index:
            if len(picks) >= self.top_n:
                break
            sec = BY_SYMBOL[s].sector if s in BY_SYMBOL else "NA"
            if per_sector.get(sec, 0) >= 2:
                continue
            per_sector[sec] = per_sector.get(sec, 0) + 1
            picks.append(s)
        if not picks:
            return
        vol = self.panel["vol60"].loc[d]
        inv = {s: 1.0 / max(float(vol.get(s, 0.25) or 0.25), 0.08) for s in picks}
        tot = sum(inv.values())
        w = {s: inv[s] / tot for s in picks}
        scale = self._vol_scale(w, d, self.target_vol, self.max_leverage)
        if self._idx_ma is not None and d in self._idx_ma.index:
            try:
                if float(self._idx.loc[d]) < float(self._idx_ma.loc[d]):
                    scale *= self.regime_scale
            except Exception:
                pass
        self._apply(ctx, {s: v * scale for s, v in w.items()}, self.band, self.max_leverage)

    def diagnostics(self) -> dict:
        return {"fits": len(self.fits), "last_fit": self.fits[-1] if self.fits else None}
