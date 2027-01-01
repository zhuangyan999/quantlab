"""模拟盘的“实时行情”：在不接真实行情的前提下，用历史波动率驱动价格的随机游走。

- tick：按分钟级波动率推进一小步，价格和持仓盈亏实时跳动；
- day：收盘结算（T+1 解冻、融资利息、融券费、强平检查），日期前进一天；
- 所有状态可由 `snapshot()` 一次性取回，前端 2 秒轮询即可。
"""
from __future__ import annotations

import math
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..data.fetch import load_daily
from ..data.universe import BY_SYMBOL, UNIVERSE


class LiveBook:
    def __init__(self, account, prices: dict[str, float], start_date: str):
        self.account = account
        self.prices: dict[str, float] = dict(prices)
        self._base: dict[str, float] = dict(prices)
        self.date = pd.Timestamp(start_date).date()
        self.tick = 0
        self.feed: list[dict] = []
        self.day_open_equity = account.equity()
        self.day_open_date = self.date
        self._vol: dict[str, float] = {}
        self._load_vol()
        self._pending_settle = False

    # ---------- 波动率 ----------
    def _load_vol(self) -> None:
        for inst in UNIVERSE:
            try:
                df = load_daily(inst.symbol)
                if len(df) < 30:
                    self._vol[inst.symbol] = 0.02 / math.sqrt(240)
                    continue
                r = df["close"].pct_change().tail(60).dropna()
                self._vol[inst.symbol] = float(r.std(ddof=1) / math.sqrt(240)) or 0.0005
            except Exception:  # noqa: BLE001
                self._vol[inst.symbol] = 0.0005

    # ---------- 推进 ----------
    def advance(self, n: int = 1) -> None:
        rng = np.random.default_rng()
        for _ in range(max(1, n)):
            for sym, px in list(self.prices.items()):
                vol = self._vol.get(sym, 0.0006)
                shock = float(rng.normal(0.0, vol))
                self.prices[sym] = max(0.01, round(px * math.exp(shock), 4))
            self.tick += 1
        self.account.mark(self.prices)

    def new_day(self) -> list[dict]:
        """收盘结算 + 进入下一天。"""
        events = []
        self.account.mark(self.prices)
        settle = self.account.settle_day(str(self.date))
        if settle.get("interest", 0) > 0.01:
            events.append({"type": "利息", "msg": f"融资利息 {settle['interest']:.2f}"})
        if settle.get("borrow", 0) > 0.01:
            events.append({"type": "融券费", "msg": f"融券费用 {settle['borrow']:.2f}"})
        if settle.get("margin_call"):
            acts = self.account.risk_liquidate(str(self.date))
            for a in acts:
                events.append({"type": "强平", "msg": f"{a['symbol']} 强平 {a['qty']:.0f} 股"})
        else:
            unlocked = [p.symbol for p in self.account.positions.values()
                        if p.qty > 0 and p.sellable > 0 and p.today_buy > 0]
            if unlocked:
                events.append({"type": "T+1", "msg": f"{len(unlocked)} 只标的今日可卖"})
        # 日期前进
        self.date = self.date + timedelta(days=1)
        while self.date.weekday() >= 5:
            self.date = self.date + timedelta(days=1)
        # 隔夜跳空：按日波动率重新定价
        rng = np.random.default_rng()
        for sym, px in list(self.prices.items()):
            vol = self._vol.get(sym, 0.0006) * math.sqrt(240)
            self.prices[sym] = max(0.01, round(px * math.exp(float(rng.normal(0, vol * 0.9))), 4))
        self.account.mark(self.prices)
        self._base = dict(self.prices)
        self.tick = 0
        self.day_open_equity = self.account.equity()
        self.day_open_date = self.date
        for e in events:
            e["date"] = str(self.date)
            self.feed.append(e)
        self.feed = self.feed[-50:]
        return events

    def apply(self, fn):
        """在价格更新后执行一次账户操作（下单）。"""
        fn()
        self.account.mark(self.prices)

    # ---------- 快照 ----------
    def snapshot(self) -> dict:
        a = self.account
        a.mark(self.prices)
        eq = a.equity()
        day_pnl = eq - self.day_open_equity
        moves = []
        for sym, px in self.prices.items():
            inst = BY_SYMBOL.get(sym)
            if not inst:
                continue
            base = self._base.get(sym, px)
            moves.append({"symbol": sym, "name": inst.name, "price": px,
                          "chg": (px / base - 1) * 100 if base else 0.0})
        moves.sort(key=lambda d: d["chg"], reverse=True)
        return {
            "date": str(self.date),
            "tick": self.tick,
            "equity": round(eq, 2),
            "day_pnl": round(day_pnl, 2),
            "day_pnl_pct": round(day_pnl / max(self.day_open_equity, 1e-9) * 100, 3),
            "cash": round(a.cash, 2),
            "positions": a.positions_list(),
            "feed": self.feed[-12:],
            "movers": moves[:5] + moves[-3:],
            "summary": a.summary(),
        }
