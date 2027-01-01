"""生产向组合策略：多因子选股、趋势+波动率目标、风险平价。

设计原则（针对实盘会踩的坑）：
1. 少交易：调仓间隔 + 无交易带，避免每周全仓重排带来的 60 倍换手；
2. 会空仓：市场趋势过滤，指数跌破均线时降杠杆而不是硬扛；
3. 会集中：只持最强的一小撮，而不是 26 只等权摊薄；
4. 会加杠杆：波动率目标控制风险预算，杠杆上限内把收益放大；
5. 不做空个股（牛市里做空最弱股是负 alpha），需要中性时用低仓位表达。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..data.universe import BY_SYMBOL, SECTORS
from .base import Strategy


class _PortfolioBase(Strategy):
    name = "portfolio_base"
    description = ""

    def setup(self, data: dict[str, pd.DataFrame]) -> None:
        super().setup(data)
        self.px = pd.DataFrame({s: d.set_index("date")["close"] for s, d in data.items()})
        self.px = self.px.sort_index().ffill()
        self.ret = self.px.pct_change()
        self.dates = self.px.index
        self._last = -10**6

    # ---------- 组合波动率 ----------
    def _vol_scale(self, w: dict[str, float], date, target_vol: float, max_lev: float,
                   window: int = 60) -> float:
        gross = sum(abs(v) for v in w.values())
        if gross <= 1e-9:
            return 0.0
        sub = self.ret.loc[:date].tail(window).dropna(axis=1, how="all").fillna(0.0)
        if len(sub) < 20:
            return min(1.0, max_lev / gross)
        cols = list(sub.columns)
        cov = sub.cov().to_numpy() * 252.0
        v = np.array([w.get(c, 0.0) for c in cols])
        pvol = float(math.sqrt(max(v @ cov @ v, 1e-12)))
        if pvol <= 1e-6:
            return min(1.0, max_lev / gross)
        return max(0.0, min(target_vol / pvol, max_lev / gross))

    # ---------- 下单 ----------
    def _apply(self, ctx, targets: dict[str, float], band: float, cap: float | None = None) -> None:
        eq = ctx.equity
        if eq <= 0:
            return
        if cap:
            g = sum(abs(v) for v in targets.values())
            if g > cap:
                targets = {k: v * cap * 0.98 / g for k, v in targets.items()}

        # 两段式下单：先减仓/清仓，再加仓，避免同批成交时杠杆瞬时超限
        reduce_q: list[tuple[str, float]] = []
        add_q: list[tuple[str, float]] = []
        for s, tgt in targets.items():
            if not ctx.has(s):
                continue
            cur = ctx.qty(s) * ctx.price(s) * ctx.account.fx_of(s) / eq
            # 交易带按单标的目标权重自适应，避免“目标权重小于带宽 → 永不交易”
            eff = min(band, max(0.004, abs(tgt) * 0.5))
            if tgt < cur - eff:
                reduce_q.append((s, tgt))
            elif tgt > cur + eff:
                add_q.append((s, tgt))
        for s, p in list(ctx.account.positions.items()):
            if abs(p.qty) < 1e-9 or s in targets or not ctx.has(s):
                continue
            cur = p.qty * p.last_price * ctx.account.fx_of(s) / eq
            if abs(cur) > band:
                reduce_q.append((s, 0.0))

        for s, tgt in reduce_q:
            ctx.target_weight(s, tgt, tag=self.name)
        for s, tgt in add_q:
            ctx.target_weight(s, tgt, tag=self.name)


class MultiFactor(_PortfolioBase):
    name = "多因子选股"
    description = "动量+趋势+低波动打分，取最强一档，月度调仓、无交易带、波动率目标与市场择时。"

    def __init__(self, lookback: int = 120, skip: int = 10, top_n: int = 6,
                 rebalance: int = 10, band: float = 0.05, target_vol: float = 0.28,
                 max_leverage: float = 1.7, trend_window: int = 200,
                 w_mom: float = 1.0, w_vol: float = 0.5, w_trend: float = 0.8,
                 regime: bool = True, vol_weight: bool = True, core: float = 0.0,
                 dd_guard: float = 0.0, regime_scale: float = 0.7,
                 require_trend: bool = True, max_per_sector: int = 2):
        self.lookback, self.skip, self.top_n = lookback, skip, top_n
        self.rebalance, self.band = rebalance, band
        self.target_vol, self.max_leverage = target_vol, max_leverage
        self.trend_window = trend_window
        self.w_mom, self.w_vol, self.w_trend = w_mom, w_vol, w_trend
        self.regime, self.vol_weight = regime, vol_weight
        self.core = core
        self.dd_guard = dd_guard
        self.regime_scale = regime_scale
        self.require_trend = require_trend
        self.max_per_sector = max_per_sector
        self._peak = 0.0

    def setup(self, data):
        super().setup(data)
        px = self.px
        mom = px.shift(self.skip) / px.shift(self.lookback) - 1.0
        vol = self.ret.rolling(60, min_periods=20).std() * np.sqrt(252)
        ma = px.rolling(self.trend_window, min_periods=20).mean()
        trend = (px > ma).astype(float)
        # 截面排名（-1 ~ 1），抗极值
        self.f_mom = (mom.rank(axis=1, pct=True) - 0.5) * 2
        self.f_vol = (vol.rank(axis=1, pct=True) - 0.5) * 2
        self.f_trend = trend
        self.f_volraw = vol
        idx = px.mean(axis=1)
        self.f_index_trend = (idx > idx.rolling(self.trend_window, min_periods=20).mean()).astype(float)

    def on_bar(self, ctx):
        if ctx.i - self._last < self.rebalance:
            return
        self._last = ctx.i
        d = ctx.date
        if d not in self.f_mom.index:
            return
        score = (self.w_mom * self.f_mom.loc[d].fillna(0)
                 + self.w_trend * self.f_trend.loc[d].fillna(0)
                 - self.w_vol * self.f_vol.loc[d].fillna(0))
        score = score.dropna()
        if len(score) < 3:
            return
        if self.require_trend:
            tr = self.f_trend.loc[d]
            score = score[[s for s in score.index if float(tr.get(s, 0)) > 0.5]]
            if len(score) < 2:
                self._apply(ctx, {}, self.band)
                return
        ranked = score.sort_values(ascending=False)
        picks_idx: list[str] = []
        per_sector: dict[str, int] = {}
        for s in ranked.index:
            if len(picks_idx) >= self.top_n:
                break
            sec = BY_SYMBOL[s].sector if s in BY_SYMBOL else "NA"
            if self.max_per_sector and per_sector.get(sec, 0) >= self.max_per_sector:
                continue
            per_sector[sec] = per_sector.get(sec, 0) + 1
            picks_idx.append(s)
        picks = ranked[ranked.index.isin(picks_idx)]
        picks = picks[picks > 0]
        if len(picks) == 0:
            self._apply(ctx, {}, self.band)
            return
        if self.vol_weight:
            iv = {s: 1.0 / max(float(self.f_volraw.loc[d].get(s, 0.25) or 0.25), 0.08) for s in picks.index}
        else:
            iv = {s: 1.0 for s in picks.index}
        tot = sum(iv.values())
        w = {s: iv[s] / tot for s in picks.index}
        scale = self._vol_scale(w, d, self.target_vol, self.max_leverage)
        if self.regime:
            it = float(self.f_index_trend.loc[d]) if d in self.f_index_trend.index else 1.0
            scale *= 1.0 if it > 0.5 else self.regime_scale
        if self.dd_guard > 0:
            eq = ctx.equity
            self._peak = max(self._peak, eq)
            dd = eq / self._peak - 1.0 if self._peak > 0 else 0.0
            if dd < -self.dd_guard:
                scale *= 0.5
            elif dd < -self.dd_guard * 0.5:
                scale *= 0.8
        targets = {s: w[s] * scale for s in w}
        # 核心仓：一部分资金摊在全池（趋势向上的），降低踏空风险
        if self.core > 0:
            trend_row = self.f_trend.loc[d]
            elig = [s for s in trend_row.index if ctx.has(s) and float(trend_row.get(s, 0)) > 0.5]
            if elig:
                cw = self.core * scale / len(elig)
                for s in elig:
                    targets[s] = targets.get(s, 0.0) + cw
        self._apply(ctx, targets, self.band, self.max_leverage)


class TrendVol(_PortfolioBase):
    name = "趋势波动率目标"
    description = "逐标的双均线趋势，按波动率倒数分配风险预算，组合波动率目标动态加杠杆。"

    def __init__(self, fast: int = 20, slow: int = 100, rebalance: int = 5,
                 band: float = 0.03, target_vol: float = 0.22, max_leverage: float = 1.6,
                 per_name_cap: float = 0.35, trend_window: int = 200):
        self.fast, self.slow, self.rebalance = fast, slow, rebalance
        self.band, self.target_vol, self.max_leverage = band, target_vol, max_leverage
        self.per_name_cap, self.trend_window = per_name_cap, trend_window

    def setup(self, data):
        super().setup(data)
        px = self.px
        self.ma_fast = px.rolling(self.fast, min_periods=5).mean()
        self.ma_slow = px.rolling(self.slow, min_periods=20).mean()
        self.vol = self.ret.rolling(60, min_periods=20).std() * np.sqrt(252)
        idx = px.mean(axis=1)
        self.idx_trend = idx > idx.rolling(self.trend_window, min_periods=20).mean()

    def on_bar(self, ctx):
        if ctx.i - self._last < self.rebalance:
            return
        self._last = ctx.i
        d = ctx.date
        if d not in self.vol.index:
            return
        raw = {}
        for s in self.px.columns:
            if not ctx.has(s):
                continue
            f = self.ma_fast.loc[d].get(s)
            sl = self.ma_slow.loc[d].get(s)
            v = self.vol.loc[d].get(s)
            if f is None or sl is None or v is None or not np.isfinite(v) or v <= 0:
                continue
            if f > sl:
                raw[s] = 1.0 / v
        if not raw:
            self._apply(ctx, {}, self.band)
            return
        tot = sum(raw.values())
        w = {s: min(self.per_name_cap, raw[s] / tot) for s in raw}
        g = sum(w.values())
        if g <= 0:
            return
        w = {s: v / g for s, v in w.items()}
        scale = self._vol_scale(w, d, self.target_vol, self.max_leverage)
        if d in self.idx_trend.index and not bool(self.idx_trend.loc[d]):
            scale *= 0.6
        targets = {s: v * scale for s, v in w.items()}
        self._apply(ctx, targets, self.band, self.max_leverage)


class RiskParity(_PortfolioBase):
    name = "风险平价"
    description = "全池按波动率倒数配权，剔除跌破长期均线的标的，月度调仓 + 波动率目标。"

    def __init__(self, rebalance: int = 40, band: float = 0.03, target_vol: float = 0.24,
                 max_leverage: float = 1.7, trend_window: int = 250, top_n: int = 20,
                 breadth_filter: bool = False, breadth_low: float = 0.35,
                 trend_scale: float = 0.0, trend_ma: int = 200,
                 hedge: float = 0.0, hedge_breadth: float = 0.45, hedge_n: int = 3,
                 beta_core: float = 0.0):
        self.rebalance, self.band = rebalance, band
        self.target_vol, self.max_leverage = target_vol, max_leverage
        self.trend_window, self.top_n = trend_window, top_n
        self.breadth_filter, self.breadth_low = breadth_filter, breadth_low
        self.trend_scale, self.trend_ma = trend_scale, trend_ma
        self.hedge, self.hedge_breadth, self.hedge_n = hedge, hedge_breadth, hedge_n
        self.beta_core = beta_core

    def setup(self, data):
        super().setup(data)
        px = self.px
        self.vol = self.ret.rolling(60, min_periods=20).std() * np.sqrt(252)
        self.ma = px.rolling(self.trend_window, min_periods=20).mean()
        self.trend = px > self.ma
        self.breadth = self.trend.mean(axis=1)
        self.mom60 = self.px / self.px.shift(60) - 1.0
        nav = (1 + self.ret.mean(axis=1).fillna(0)).cumprod()
        self.nav = nav
        self.nav_ma = nav.rolling(self.trend_ma, min_periods=40).mean()

    def on_bar(self, ctx):
        if ctx.i - self._last < self.rebalance:
            return
        self._last = ctx.i
        d = ctx.date
        if d not in self.vol.index:
            return
        raw = {}
        for s in self.px.columns:
            if not ctx.has(s):
                continue
            v = self.vol.loc[d].get(s)
            ok = bool(self.trend.loc[d].get(s, False))
            if ok and v and np.isfinite(v) and v > 0:
                raw[s] = 1.0 / v
        if not raw:
            self._apply(ctx, {}, self.band)
            return
        top = dict(sorted(raw.items(), key=lambda kv: kv[1], reverse=True)[: self.top_n])
        tot = sum(top.values())
        w = {s: v / tot for s, v in top.items()}
        if self.beta_core > 0:
            tr = self.trend.loc[d]
            elig = [c for c in self.px.columns if ctx.has(c) and bool(tr.get(c, False))]
            if len(elig) >= 5:
                base = self.beta_core / len(elig)
                w = {k: v * (1 - self.beta_core) for k, v in w.items()}
                for c in elig:
                    w[c] = w.get(c, 0.0) + base
        scale = self._vol_scale(w, d, self.target_vol, self.max_leverage)
        if self.trend_scale > 0 and d in self.nav_ma.index:
            mao = float(self.nav_ma.loc[d]); nv = float(self.nav.loc[d])
            if mao > 0:
                ratio = nv / mao - 1.0
                scale *= float(np.clip(1.0 + self.trend_scale * ratio, 0.30, 1.0))
        if self.breadth_filter and d in self.breadth.index:
            b = float(self.breadth.loc[d])
            if b < self.breadth_low:
                scale *= 0.5
            elif b < self.breadth_low + 0.15:
                scale *= 0.78
        targets = {s: v * scale for s, v in w.items()}
        if self.hedge > 0 and d in self.breadth.index and float(self.breadth.loc[d]) < self.hedge_breadth:
            mo = self.mom60.loc[d].dropna()
            mo = mo[[s for s in mo.index if s in BY_SYMBOL and BY_SYMBOL[s].shortable]]
            if len(mo) >= self.hedge_n:
                weak = mo.sort_values().head(self.hedge_n)
                for s in weak.index:
                    targets[s] = targets.get(s, 0.0) - self.hedge
        self._apply(ctx, targets, self.band, self.max_leverage + abs(self.hedge) * self.hedge_n)
