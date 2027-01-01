"""高频撮合仿真：被动挂单 + 主动吃单、排队成交概率、库存风控、AI 慢层倾斜。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.universe import BY_SYMBOL, Instrument
from ..market.rules import spec
from .alpha import LocalAlpha


@dataclass
class HftConfig:
    initial_cash: float = 1_000_000.0
    order_size: float = 200.0
    max_inventory: float = 2000.0
    edge_ticks: float = 0.0
    inv_skew: float = 0.9
    alpha_scale_ticks: float = 1.6
    participation: float = 0.2
    stop_drawdown: float = 0.03
    ai_every: int = 900
    ai_scale_ticks: float = 1.5
    maker_fee_bps: float = 0.3
    taker_fee_bps: float = 2.5
    touch_fill_prob: float = 0.5
    taker_threshold: float = 3.0
    flatten_eod: bool = True
    tick: float = 0.01


@dataclass
class HftResult:
    symbol: str
    mode: str
    equity: list[dict]
    fills: list[dict]
    metrics: dict
    alpha_weights: dict
    ai: list[dict]
    events: list[dict]
    config: dict
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "mode": self.mode, "equity": self.equity,
            "fills": self.fills[-800:], "metrics": self.metrics,
            "alpha_weights": self.alpha_weights, "ai": self.ai[-50:],
            "events": self.events[-100:], "config": self.config,
            "diagnostics": self.diagnostics,
        }


class HftSimulator:
    def __init__(self, symbol: str, ticks: pd.DataFrame, cfg: HftConfig,
                 alpha: LocalAlpha | None = None, ai=None, mode: str = "local", seed: int = 42):
        self.symbol = symbol
        self.inst: Instrument = BY_SYMBOL[symbol]
        self.ticks = ticks.reset_index(drop=True)
        self.cfg = cfg
        self.alpha = alpha or LocalAlpha()
        self.ai = ai
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.cash = cfg.initial_cash
        self.inv = 0.0
        self.avg_cost = 0.0
        self.realized = 0.0
        self.fees = 0.0
        self.fills: list[dict] = []
        self.eq_ts: list[str] = []
        self.eq_val: list[float] = []
        self.eq_inv: list[float] = []
        self.eq_mid: list[float] = []
        self.eq_alpha: list[float] = []
        self.eq_ai: list[float] = []
        self.events: list[dict] = []
        self.ai_log: list[dict] = []
        self.peak = cfg.initial_cash
        self.halted = False
        self._trade_pnls: list[float] = []
        self._ai_tilt = 0.0
        self._last_ai = -10**9
        self.daily: dict[str, dict] = {}

    # ---------- 成交 ----------
    def _fill(self, ts, price: float, qty: float, side: str, maker: bool) -> None:
        notional = price * qty
        fee_bps = self.cfg.maker_fee_bps if maker else self.cfg.taker_fee_bps
        fee = notional * fee_bps / 1e4
        self.fees += fee
        old_inv = self.inv
        pnl = 0.0
        if side == "BUY":
            self.cash -= notional + fee
            if old_inv < 0:
                closed = min(qty, -old_inv)
                pnl = (self.avg_cost - price) * closed - fee
            new_inv = old_inv + qty
            if old_inv >= 0:
                self.avg_cost = (self.avg_cost * old_inv + price * qty) / new_inv if new_inv > 0 else 0.0
            elif new_inv > 0:
                self.avg_cost = price
        else:
            self.cash += notional - fee
            if old_inv > 0:
                closed = min(qty, old_inv)
                pnl = (price - self.avg_cost) * closed - fee
            new_inv = old_inv - qty
            if old_inv <= 0:
                self.avg_cost = (self.avg_cost * (-old_inv) + price * qty) / (-new_inv) if new_inv < 0 else 0.0
            elif new_inv < 0:
                self.avg_cost = price
        if pnl:
            self.realized += pnl
            self._trade_pnls.append(pnl)
        self.inv = new_inv if abs(new_inv) > 1e-9 else 0.0
        if self.inv == 0:
            self.avg_cost = 0.0
        d = str(ts)[:10]
        day = self.daily.setdefault(d, {"fills": 0, "notional": 0.0, "fees": 0.0, "pnl": 0.0})
        day["fills"] += 1
        day["notional"] += notional
        day["fees"] += fee
        self.fills.append({"ts": str(ts), "side": side, "qty": round(qty, 2),
                           "price": round(price, 4), "fee": round(fee, 2),
                           "maker": maker, "inv": round(self.inv, 2),
                           "realized": round(self.realized, 2)})

    # ---------- 主循环 ----------
    def run(self) -> HftResult:
        cfg = self.cfg
        df = self.ticks
        n = len(df)
        ts = df["ts"].astype(str).to_numpy()
        mid = df["mid"].to_numpy(dtype=float)
        px = df["price"].to_numpy(dtype=float)
        vol = df["volume"].to_numpy(dtype=float)
        bs = df["bid_size"].to_numpy(dtype=float)
        asz = df["ask_size"].to_numpy(dtype=float)
        spb = df["spread_bps"].to_numpy(dtype=float)
        tick = cfg.tick
        rand = self.rng.random(n)
        dates = pd.Series(ts).str[:10].to_numpy()
        observe = self.alpha.observe

        bid_q = ask_q = 0.0
        quote_valid = False
        alpha_ticks = 0.0
        half = tick / 2

        for i in range(n):
            m = mid[i]
            if not np.isfinite(m) or m <= 0:
                continue
            spread = max(spb[i] / 1e4 * m, tick)
            b = m - spread / 2
            a = m + spread / 2
            st = observe(m, b, a, bs[i], asz[i], px[i], vol[i])
            alpha_ticks = st.signal_ticks

            # AI 慢层
            if self.ai is not None and self.mode in ("ai", "hybrid") and (i - self._last_ai) >= cfg.ai_every:
                self._last_ai = i
                try:
                    dec = self.ai.decide({
                        "symbol": self.symbol, "name": self.inst.name,
                        "price": round(m, 3),
                        "ret_20": round(float(np.log(m / self.alpha._mids[-20])) if len(self.alpha._mids) >= 20 else 0.0, 5),
                        "spread_bps": round(float(spb[i]), 2),
                        "imbalance": round(float((bs[i] - asz[i]) / max(bs[i] + asz[i], 1e-9)), 3),
                        "ofi": round(st.features.get("ofi", 0.0), 3),
                        "vol_norm": round(st.features.get("vol20", 0.0), 3),
                        "signal_ticks": round(alpha_ticks, 2),
                        "inventory": round(self.inv, 1),
                    })
                    self._ai_tilt = float(np.clip(dec.get("tilt", 0.0), -1, 1))
                    self.ai_log.append({"tick": i, "ts": ts[i], "tilt": self._ai_tilt,
                                        "regime": dec.get("regime", ""),
                                        "conf": dec.get("confidence", 0),
                                        "reason": dec.get("reason", ""),
                                        "source": dec.get("source", "deepseek")})
                except Exception as e:  # noqa: BLE001
                    self.events.append({"ts": ts[i], "type": "ai_error", "msg": str(e)[:160]})

            effective = alpha_ticks + (self._ai_tilt * cfg.ai_scale_ticks if self.mode in ("ai", "hybrid") else 0.0)

            # 1) 以当前盘口刷新报价（连续改单，无跨 tick 陈旧报价）
            if not self.halted:
                half = spread / 2
                inv_skew = -self.inv / max(cfg.max_inventory, 1.0) * cfg.inv_skew * half
                reserve = m + effective * cfg.alpha_scale_ticks * tick + inv_skew
                bid_q = round(reserve - half - cfg.edge_ticks * tick, 4)
                ask_q = round(reserve + half + cfg.edge_ticks * tick, 4)
                if bid_q >= ask_q:
                    bid_q, ask_q = round(m - tick, 4), round(m + tick, 4)
                quote_valid = True

            # 2) 本 tick 成交（成交价扫到我们的挂单价）
            if quote_valid and not self.halted:
                qty_cap = max(1.0, min(cfg.order_size, vol[i] * cfg.participation))
                if px[i] <= bid_q + tick * 0.05:
                    penetrate = px[i] < bid_q - tick * 0.05
                    if penetrate or rand[i] < cfg.touch_fill_prob:
                        if self.inv + qty_cap <= cfg.max_inventory:
                            self._fill(ts[i], bid_q, qty_cap, "BUY", maker=True)
                if px[i] >= ask_q - tick * 0.05:
                    penetrate = px[i] > ask_q + tick * 0.05
                    if penetrate or rand[i] < cfg.touch_fill_prob:
                        if self.inv - qty_cap >= -cfg.max_inventory:
                            self._fill(ts[i], ask_q, qty_cap, "SELL", maker=True)

            # 3) 主动吃单（alpha 强时）
            if not self.halted and abs(effective) >= cfg.taker_threshold:
                side = "BUY" if effective > 0 else "SELL"
                qty = max(1.0, cfg.order_size * min(1.0, abs(effective) / (cfg.taker_threshold * 2)))
                if vol[i] > 0:
                    qty = min(qty, max(1.0, vol[i] * cfg.participation))
                if side == "BUY" and self.inv + qty <= cfg.max_inventory:
                    self._fill(ts[i], a, qty, "BUY", maker=False)
                elif side == "SELL" and self.inv - qty >= -cfg.max_inventory:
                    self._fill(ts[i], b, qty, "SELL", maker=False)

            # 4) 日内收盘前平仓 + 风控
            is_last = (i == n - 1) or (dates[i] != dates[i + 1])
            if cfg.flatten_eod and is_last and abs(self.inv) > 0:
                self._fill(ts[i], m, abs(self.inv), "SELL" if self.inv > 0 else "BUY", maker=False)
                quote_valid = False

            equity = self.cash + self.inv * m
            self.peak = max(self.peak, equity)
            dd = equity / self.peak - 1.0
            if dd < -cfg.stop_drawdown and not self.halted:
                self.halted = True
                self.events.append({"ts": ts[i], "type": "halt", "msg": f"回撤 {dd:.2%} 触发熔断"})
                if abs(self.inv) > 0:
                    self._fill(ts[i], m, abs(self.inv), "SELL" if self.inv > 0 else "BUY", maker=False)
                quote_valid = False

            self.eq_ts.append(ts[i])
            self.eq_val.append(equity)
            self.eq_inv.append(self.inv)
            self.eq_mid.append(m)
            self.eq_alpha.append(alpha_ticks)
            self.eq_ai.append(self._ai_tilt)
            if is_last:
                d = self.daily.setdefault(dates[i], {"fills": 0, "notional": 0.0, "fees": 0.0, "pnl": 0.0})
                d["pnl"] = equity - cfg.initial_cash - sum(v["pnl"] for k, v in self.daily.items() if k < dates[i])
                d["equity"] = equity

        return self._result()

    # ---------- 结果 ----------
    def _result(self) -> HftResult:
        cfg = self.cfg
        e = np.asarray(self.eq_val, dtype=float)
        metrics: dict = {}
        if len(e) > 10:
            n_days = max(1, len(self.daily))
            bucket = max(1, len(e) // max(1, n_days * 48))   # 约 30 分钟一个收益点
            ee = e[::bucket]
            ret = np.diff(ee) / np.maximum(ee[:-1], 1e-9)
            ann = float(np.sqrt(48.0 * 252.0))
            sd = ret.std(ddof=1)
            sharpe = float(ret.mean() / sd * ann) if sd > 1e-12 else 0.0
            peak = np.maximum.accumulate(e)
            dd = float((e / peak - 1).min())
            pnl = float(e[-1] - cfg.initial_cash)
            traded = sum(f["qty"] * f["price"] for f in self.fills)
            n_days = max(1, len(self.daily))
            rets = pnl / cfg.initial_cash
            ann_ret = (1 + rets) ** (252.0 / n_days) - 1 if rets > -1 else -1.0
            ann_ret = max(-1.0, min(float(ann_ret), 10.0))   # 短样本年化上限 +1000%，避免失真
            metrics = {
                "pnl": round(pnl, 2),
                "return": round(rets, 5),
                "annual_return": round(float(ann_ret), 4),
                "sharpe": round(sharpe, 2),
                "max_drawdown": round(dd, 5),
                "fills": len(self.fills),
                "traded_notional": round(traded, 2),
                "fees": round(self.fees, 2),
                "realized": round(self.realized, 2),
                "final_inventory": round(float(self.inv), 2),
                "edge_bps": round(self.realized / traded * 1e4, 3) if traded > 0 else 0.0,
                "win_rate": round(sum(1 for p in self._trade_pnls if p > 0) / max(len(self._trade_pnls), 1), 4),
                "ticks": len(e),
                "halted": self.halted,
                "alpha_r2": round(float(self.alpha.state.r2), 4),
            }
        daily = [{"date": k, **{kk: round(vv, 2) if isinstance(vv, float) else vv
                                for kk, vv in v.items()}} for k, v in sorted(self.daily.items())]
        step = max(1, len(self.eq_ts) // 600)
        equity = [{"ts": self.eq_ts[i], "equity": round(self.eq_val[i], 2),
                   "inv": round(self.eq_inv[i], 2), "mid": round(self.eq_mid[i], 4),
                   "alpha": round(self.eq_alpha[i], 3), "ai": round(self.eq_ai[i], 3)}
                  for i in range(0, len(self.eq_ts), step)]
        return HftResult(
            symbol=self.symbol, mode=self.mode, equity=equity, fills=self.fills,
            metrics=metrics, alpha_weights=self.alpha.weights(), ai=self.ai_log,
            events=self.events,
            config={"order_size": cfg.order_size, "max_inventory": cfg.max_inventory,
                    "edge_ticks": cfg.edge_ticks, "maker_fee_bps": cfg.maker_fee_bps,
                    "taker_fee_bps": cfg.taker_fee_bps, "ai_every": cfg.ai_every,
                    "stop_drawdown": cfg.stop_drawdown},
            diagnostics={"alpha_updates": self.alpha._n_updates,
                         "ai_calls": len(self.ai_log), "daily": daily,
                         "last_alpha": self.alpha.state.features},
        )
