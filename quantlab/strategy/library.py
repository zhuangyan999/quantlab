"""策略库：趋势、截面动量、均值回归、配对、网格、波动率目标。

全部为向量化/事件混合实现，只使用 t 时点及之前的数据，信号在 t 收盘生成、
t+1 开盘成交（引擎保证）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.universe import BY_SYMBOL
from .advanced import MultiFactor, RiskParity, TrendVol
from .learned import LearnedAlpha
from .base import Strategy


class DualMA(Strategy):
    name = "双均线趋势"
    description = "快慢均线金叉做多、死叉做空，等权分配，每周调仓。"

    def __init__(self, fast: int = 20, slow: int = 60, gross: float = 0.9,
                 allow_short: bool = False, rebalance: int = 5, symbols: list[str] | None = None):
        self.fast, self.slow, self.gross = fast, slow, gross
        self.allow_short = allow_short
        self.rebalance = rebalance
        self.symbols = symbols
        self._last = -999

    def on_bar(self, ctx):
        if ctx.i - self._last < self.rebalance:
            return
        self._last = ctx.i
        syms = [s for s in (self.symbols or ctx.symbols) if ctx.has(s)]
        if not syms:
            return
        targets: dict[str, float] = {}
        for s in syms:
            c = ctx.close(s, self.slow + 1)
            if len(c) < self.slow + 1:
                continue
            fast = c[-self.fast:].mean()
            slow = c[-self.slow:].mean()
            if fast > slow and c[-1] > slow:
                targets[s] = 1.0
            elif self.allow_short and fast < slow and c[-1] < slow:
                targets[s] = -1.0
            else:
                targets[s] = 0.0
        active = [s for s, w in targets.items() if w != 0]
        if not active:
            ctx.close_all("flat")
            return
        w = self.gross / len(active)
        for s in syms:
            ctx.target_weight(s, targets.get(s, 0.0) * w, tag="ma")


class CrossMomentum(Strategy):
    name = "截面动量多空"
    description = "按 N 日收益排序，做多最强 K 只、做空最弱 K 只，周频调仓。"

    def __init__(self, lookback: int = 60, top: int = 3, bottom: int = 0,
                 gross: float = 0.8, rebalance: int = 5, symbols: list[str] | None = None):
        self.lookback, self.top, self.bottom = lookback, top, bottom
        self.gross, self.rebalance = gross, rebalance
        self.symbols = symbols
        self._last = -999

    def on_bar(self, ctx):
        if ctx.i - self._last < self.rebalance:
            return
        self._last = ctx.i
        syms = [s for s in (self.symbols or ctx.symbols) if ctx.has(s)]
        scores = {}
        for s in syms:
            c = ctx.close(s, self.lookback + 1)
            if len(c) < self.lookback + 1:
                continue
            scores[s] = c[-1] / c[0] - 1.0
        if len(scores) < 3:
            return
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        longs = [s for s, _ in ranked[: self.top]]
        shorts = [s for s, _ in ranked[-self.bottom:]] if self.bottom > 0 else []
        w_long = self.gross / 2 / max(len(longs), 1)
        w_short = self.gross / 2 / max(len(shorts), 1) if shorts else 0.0
        for s in syms:
            if s in longs:
                ctx.target_weight(s, w_long, tag="mom_long")
            elif s in shorts:
                ctx.target_weight(s, -w_short, tag="mom_short")
            else:
                ctx.target_weight(s, 0.0, tag="mom_flat")


class MeanReversion(Strategy):
    name = "均值回归"
    description = "价格偏离 N 日均值 Z 倍入场，回归后离场；可做空高估标的。"

    def __init__(self, lookback: int = 20, entry_z: float = 2.0, exit_z: float = 0.4,
                 weight: float = 0.35, allow_short: bool = True, symbols: list[str] | None = None):
        self.lookback, self.entry_z, self.exit_z = lookback, entry_z, exit_z
        self.weight, self.allow_short = weight, allow_short
        self.symbols = symbols
        self.state: dict[str, int] = {}

    def on_bar(self, ctx):
        for s in (self.symbols or ctx.symbols):
            if not ctx.has(s):
                continue
            c = ctx.close(s, self.lookback + 1)
            if len(c) < self.lookback + 1:
                continue
            mu, sd = c[-self.lookback:].mean(), c[-self.lookback:].std(ddof=1)
            if sd <= 1e-9:
                continue
            z = (c[-1] - mu) / sd
            st = self.state.get(s, 0)
            if st == 0:
                if z <= -self.entry_z:
                    ctx.target_weight(s, self.weight, tag="mr_long")
                    self.state[s] = 1
                elif z >= self.entry_z and self.allow_short:
                    ctx.target_weight(s, -self.weight, tag="mr_short")
                    self.state[s] = -1
            elif st == 1 and z >= -self.exit_z:
                ctx.target_weight(s, 0.0, tag="mr_exit")
                self.state[s] = 0
            elif st == -1 and z <= self.exit_z:
                ctx.target_weight(s, 0.0, tag="mr_exit")
                self.state[s] = 0


class PairsTrade(Strategy):
    name = "配对套利"
    description = "协整/价差 Z-score 配对：价差低买高卖，回归平仓。"

    def __init__(self, sym_a: str, sym_b: str, lookback: int = 60,
                 entry_z: float = 2.0, exit_z: float = 0.5, weight: float = 0.5):
        self.a, self.b = sym_a, sym_b
        self.lookback, self.entry_z, self.exit_z = lookback, entry_z, exit_z
        self.weight = weight
        self.state = 0
        self.beta = 1.0

    def on_bar(self, ctx):
        if not (ctx.has(self.a) and ctx.has(self.b)):
            return
        ca = ctx.close(self.a, self.lookback)
        cb = ctx.close(self.b, self.lookback)
        n = min(len(ca), len(cb))
        if n < self.lookback:
            return
        ca, cb = ca[-n:], cb[-n:]
        # 滚动 OLS: a = alpha + beta*b
        beta = float(np.polyfit(cb, ca, 1)[0])
        spread = ca - beta * cb
        mu, sd = spread.mean(), spread.std(ddof=1)
        if sd <= 1e-9:
            return
        z = (spread[-1] - mu) / sd
        self.beta = beta
        if self.state == 0:
            if z <= -self.entry_z:
                ctx.target_weight(self.a, self.weight, tag="pair_long_a")
                ctx.target_weight(self.b, -self.weight * beta * ctx.price(self.a) / ctx.price(self.b), tag="pair_short_b")
                self.state = 1
            elif z >= self.entry_z:
                ctx.target_weight(self.a, -self.weight, tag="pair_short_a")
                ctx.target_weight(self.b, self.weight * beta * ctx.price(self.a) / ctx.price(self.b), tag="pair_long_b")
                self.state = -1
        elif abs(z) <= self.exit_z or np.sign(z) == self.state:
            ctx.target_weight(self.a, 0.0, tag="pair_exit")
            ctx.target_weight(self.b, 0.0, tag="pair_exit")
            self.state = 0


class GridTrading(Strategy):
    name = "网格交易"
    description = "以均线为锚，每跌一格买一份、涨一格卖一份，适合震荡市。"

    def __init__(self, symbol: str, grid_pct: float = 0.025, levels: int = 6,
                 per_level: float = 0.08, lookback: int = 20):
        self.symbol, self.grid_pct, self.levels = symbol, grid_pct, levels
        self.per_level, self.lookback = per_level, lookback
        self.anchor: float | None = None
        self.held = 0

    def on_bar(self, ctx):
        if not ctx.has(self.symbol):
            return
        c = ctx.close(self.symbol, self.lookback)
        if len(c) < self.lookback:
            return
        if self.anchor is None:
            self.anchor = float(c[-1])
        price = float(c[-1])
        eq = ctx.equity
        grid = self.anchor * self.grid_pct
        dev = (price - self.anchor) / grid
        target = int(np.clip(-round(dev), -self.levels, self.levels)) * self.per_level
        ctx.target_weight(self.symbol, target, tag=f"grid_{int(dev)}")
        # 慢速漂移锚，避免长期偏离
        self.anchor = 0.995 * self.anchor + 0.005 * price


class VolTarget(Strategy):
    name = "波动率目标趋势"
    description = "趋势方向 × 目标波动率杠杆，展示融资加杠杆与动态调仓。"

    def __init__(self, symbol: str, lookback: int = 60, target_vol: float = 0.15,
                 max_lev: float = 1.6, allow_short: bool = True):
        self.symbol, self.lookback = symbol, lookback
        self.target_vol, self.max_lev, self.allow_short = target_vol, max_lev, allow_short

    def on_bar(self, ctx):
        if not ctx.has(self.symbol):
            return
        c = ctx.close(self.symbol, 121)
        if len(c) < 61:
            return
        r = np.diff(c[-61:]) / c[-61:-1]
        vol = r.std(ddof=1) * np.sqrt(252)
        mom = c[-1] / c[-61] - 1.0
        if vol < 1e-6:
            return
        lev = min(self.max_lev, self.target_vol / vol)
        direction = 1.0 if mom > 0 else (-1.0 if self.allow_short else 0.0)
        ctx.target_weight(self.symbol, direction * lev, tag="voltgt")


class BuyHold(Strategy):
    name = "买入持有"
    description = "等权买入全池并持有，用作基准。"

    def __init__(self, weight: float = 0.95):
        self.weight = weight
        self.done = False

    def on_bar(self, ctx):
        if self.done:
            return
        syms = [s for s in ctx.symbols if ctx.has(s)]
        if not syms:
            return
        w = self.weight / len(syms)
        for s in syms:
            ctx.target_weight(s, w, tag="bh")
        self.done = True


REGISTRY = {
    "risk_parity": RiskParity,
    "learned": LearnedAlpha,
    "multi_factor": MultiFactor,
    "trend_vol": TrendVol,
    "dual_ma": DualMA,
    "momentum": CrossMomentum,
    "mean_reversion": MeanReversion,
    "pairs": PairsTrade,
    "grid": GridTrading,
    "vol_target": VolTarget,
    "buy_hold": BuyHold,
}


def _register_ai() -> None:
    """AI 配置官按需注册，避免核心策略库依赖网络模块。"""
    try:
        from ..ai.strategy import AIDirector
        REGISTRY["ai_director"] = AIDirector
    except Exception:  # noqa: BLE001
        pass


_register_ai()


def build(name: str, **kwargs) -> Strategy:
    if name not in REGISTRY:
        raise KeyError(f"未知策略 {name}，可选：{list(REGISTRY)}")
    return REGISTRY[name](**kwargs)
