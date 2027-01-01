"""事件驱动回测引擎：T+1/涨跌停/整手/滑点/冲击成本/融资融券/强平。"""
from __future__ import annotations

import json
import math
import traceback
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from ..account.portfolio import Account
from ..config import RUNS_DIR, SimConfig
from ..data.universe import BY_SYMBOL, Instrument
from ..market.orders import Fill, OStatus, OType, Order, Side, TradeRejected
from ..market.rules import price_band, round_lot, spec
from .metrics import compute_metrics


@dataclass
class BacktestResult:
    name: str
    equity: pd.DataFrame
    trades: list[dict]
    fills: list[dict]
    positions: list[dict]
    metrics: dict
    config: dict
    orders: list[dict] = field(default_factory=list)
    rejects: list[dict] = field(default_factory=list)
    benchmark: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self, include_series: bool = True) -> dict:
        d = {
            "name": self.name, "metrics": self.metrics, "config": self.config,
            "positions": self.positions, "trades": self.trades[-2000:],
            "orders": self.orders[-500:], "rejects": self.rejects[-500:],
            "benchmark": self.benchmark, "events": self.events[-500:],
            "errors": self.errors,
        }
        if include_series:
            d["equity"] = self.equity.reset_index().rename(columns={"index": "date"}).to_dict("records")
        return d

    def save(self, tag: str = "", extra: dict | None = None) -> str:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = "".join(c if c.isalnum() else "_" for c in self.name)[:40]
        p = RUNS_DIR / f"{ts}_{slug}{('_' + tag) if tag else ''}.json"
        payload = self.to_dict(True)
        if extra:
            payload.update(extra)
        p.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
        return str(p)


class Context:
    """策略可见的市场视图 + 下单接口（只暴露 t 及之前的数据）。"""

    def __init__(self, bt: "Backtester", i: int, date: pd.Timestamp):
        self.bt = bt
        self.i = i
        self.date = date
        self.account = bt.account
        self.cfg = bt.cfg
        self.logs: list[str] = []
        self._today: dict[str, dict] = {}

    # ---------- 行情 ----------
    def has(self, symbol: str) -> bool:
        return symbol in self._today

    def bar(self, symbol: str) -> dict | None:
        return self._today.get(symbol)

    def price(self, symbol: str) -> float:
        b = self._today.get(symbol)
        if b:
            return float(b["close"])
        p = self.account.positions.get(symbol)
        return float(p.last_price) if p else 0.0

    def _arr(self, symbol: str, col: str) -> np.ndarray | None:
        a = self.bt.arrays.get(symbol)
        if a is None:
            return None
        j = self.bt.row_index.get(symbol, {}).get(self.date)
        if j is None:
            j = int(np.searchsorted(a["date"], np.datetime64(self.date), side="right")) - 1
        if j < 0:
            return None
        return a[col][: j + 1]

    def close(self, symbol: str, n: int | None = None) -> np.ndarray:
        a = self._arr(symbol, "close")
        if a is None or len(a) == 0:
            return np.array([])
        return a[-n:] if n else a

    def volume(self, symbol: str, n: int | None = None) -> np.ndarray:
        a = self._arr(symbol, "volume")
        if a is None or len(a) == 0:
            return np.array([])
        return a[-n:] if n else a

    def returns(self, symbol: str, n: int = 20) -> np.ndarray:
        c = self.close(symbol, n + 1)
        if len(c) < 2:
            return np.array([])
        return np.diff(c) / c[:-1]

    def hist(self, symbol: str, n: int = 60) -> pd.DataFrame:
        df = self.bt.data.get(symbol)
        if df is None:
            return pd.DataFrame()
        j = self.bt.row_index.get(symbol, {}).get(self.date)
        if j is None:
            j = int(np.searchsorted(df["date"].values, np.datetime64(self.date), side="right")) - 1
        return df.iloc[max(0, j - n + 1): j + 1]

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        return self.bt.dates

    @property
    def symbols(self) -> list[str]:
        return list(self.bt.data.keys())

    def tradable(self) -> list[str]:
        return [s for s in self._today if self._today[s]["volume"] > 0]

    # ---------- 账户 ----------
    @property
    def equity(self) -> float:
        return self.account.equity()

    @property
    def cash(self) -> float:
        return self.account.cash

    def position(self, symbol: str):
        return self.account.positions.get(symbol)

    def qty(self, symbol: str) -> float:
        p = self.account.positions.get(symbol)
        return p.qty if p else 0.0

    def weight(self, symbol: str) -> float:
        eq = self.account.equity()
        p = self.account.positions.get(symbol)
        if not p or eq <= 0:
            return 0.0
        return p.qty * p.last_price * self.account.fx_of(symbol) / eq

    def gross_leverage(self) -> float:
        eq = self.account.equity()
        return self.account.gross() / eq if eq > 0 else 0.0

    def log(self, msg: str) -> None:
        self.logs.append(f"{self.date.date()} {msg}")
        if len(self.logs) > 5000:
            self.logs = self.logs[-5000:]

    # ---------- 下单 ----------
    def submit(self, symbol: str, side: str, qty: float | None = None,
               value: float | None = None, limit: float | None = None,
               otype: OType = OType.MARKET, tag: str = "") -> Order | None:
        if symbol not in self.bt.data:
            self.log(f"未知标的 {symbol}")
            return None
        price = self.price(symbol) or 1.0
        if qty is None:
            qty = (value or 0.0) / price
        inst = BY_SYMBOL[symbol]
        sd = Side(side)
        qty = round_lot(qty, inst.lot, sd.value)
        if qty <= 0:
            return None
        o = Order(symbol=symbol, side=sd, qty=qty, price=limit,
                  otype=OType.LIMIT if limit else otype, tag=tag,
                  created=str(self.date.date()))
        self.bt.pending.setdefault(symbol, []).append(o)
        return o

    def buy(self, symbol: str, qty: float | None = None, value: float | None = None,
            limit: float | None = None, tag: str = "") -> Order | None:
        return self.submit(symbol, "BUY", qty, value, limit, tag=tag)

    def sell(self, symbol: str, qty: float | None = None, value: float | None = None,
             limit: float | None = None, tag: str = "") -> Order | None:
        return self.submit(symbol, "SELL", qty, value, limit, tag=tag)

    def short(self, symbol: str, qty: float | None = None, value: float | None = None,
              limit: float | None = None, tag: str = "short") -> Order | None:
        if not self.cfg.allow_short:
            return None
        q = qty if qty is not None else (value or 0.0) / (self.price(symbol) or 1)
        o = self.submit(symbol, "SELL", q, None, limit, tag=tag)
        return o

    def cover(self, symbol: str, qty: float | None = None, limit: float | None = None,
              tag: str = "cover") -> Order | None:
        q = qty if qty is not None else abs(self.qty(symbol))
        return self.submit(symbol, "BUY", q, None, limit, tag=tag)

    def target_weight(self, symbol: str, w: float, tag: str = "rebalance") -> Order | None:
        """把单标的市值权重调整到 w（可为负=做空）。"""
        eq = self.account.equity()
        if eq <= 0:
            return None
        target_mv = eq * w
        price = self.price(symbol) or 1.0
        cur = self.qty(symbol) * price * self.account.fx_of(symbol)
        delta = target_mv - cur
        if abs(delta) < eq * 0.002:
            return None
        qty = abs(delta) / (price * self.account.fx_of(symbol))
        if delta > 0:
            return self.buy(symbol, qty, tag=tag)
        return self.sell(symbol, qty, tag=tag)

    def close_all(self, tag: str = "close") -> None:
        for s, p in list(self.account.positions.items()):
            if p.qty > 0:
                self.sell(s, p.qty, tag=tag)
            elif p.qty < 0:
                self.cover(s, tag=tag)

    def cancel(self, symbol: str | None = None) -> None:
        if symbol:
            self.bt.pending.pop(symbol, None)
        else:
            self.bt.pending.clear()


class Backtester:
    def __init__(self, strategy, data: dict[str, pd.DataFrame], cfg: SimConfig | None = None,
                 start: str | None = None, end: str | None = None, name: str | None = None):
        self.strategy = strategy
        self.cfg = cfg or SimConfig()
        self.name = name or getattr(strategy, "name", strategy.__class__.__name__)
        # 保留完整历史：训练型策略需要 start 之前的数据做 warmup，
        # 只把“交易区间”限制在 start~end，而不是把数据裁掉。
        self.data: dict[str, pd.DataFrame] = {}
        for s, df in data.items():
            d = df.copy().sort_values("date").reset_index(drop=True)
            if len(d) > 1:
                self.data[s] = d
        if not self.data:
            raise ValueError("没有可用行情数据，请先运行 python -m quantlab.data.fetch --all")
        self.dates = pd.DatetimeIndex(sorted(set().union(*[set(d["date"]) for d in self.data.values()])))
        if start:
            self.dates = self.dates[self.dates >= pd.to_datetime(start)]
        if end:
            self.dates = self.dates[self.dates <= pd.to_datetime(end)]
        if len(self.dates) == 0:
            raise ValueError("指定的回测区间内没有行情")
        self.arrays = {}
        self.row_index = {}
        for s, d in self.data.items():
            arr = {c: d[c].to_numpy() for c in ("open", "high", "low", "close", "volume")}
            arr["date"] = d["date"].to_numpy()
            self.arrays[s] = arr
            self.row_index[s] = {pd.Timestamp(k): i for i, k in enumerate(d["date"])}
        self.account = Account(self.cfg)
        self.pending: dict[str, list[Order]] = {}
        self.orders: list[dict] = []
        self.rejects: list[dict] = []
        self.events: list[dict] = []
        self.errors: list[str] = []
        self._i = 0

    # ---------- 撮合 ----------
    def _slip(self, side: str, base: float, qty: float, bar_volume: float) -> float:
        part = min(1.0, qty / max(bar_volume, 1.0))
        bps = self.cfg.slippage_bps + self.cfg.impact_coef * 100.0 * math.sqrt(part)
        sign = 1 if side == "BUY" else -1
        return base * (1 + sign * bps / 1e4)

    def _try_fill(self, symbol: str, bar: dict, date, orders: list[Order]) -> tuple[list[Order], list[Order]]:
        inst = BY_SYMBOL[symbol]
        lo = hi = None
        prev_close = bar.get("prev_close")
        lo, hi = price_band(inst, prev_close)
        day_vol = float(bar["volume"])
        cap = max(day_vol * self.cfg.max_participation, 0.0)
        filled, keep = [], []
        for o in orders:
            if o.status in (OStatus.FILLED, OStatus.REJECTED, OStatus.CANCELLED, OStatus.EXPIRED):
                continue
            # 一字板流动性缺失
            if inst.market.startswith("CN") and bar["high"] == bar["low"] and hi is not None:
                if (o.side == Side.BUY and float(bar["low"]) >= hi - 1e-6) or \
                   (o.side == Side.SELL and float(bar["high"]) <= lo + 1e-6):
                    o.status = OStatus.REJECTED
                    o.reason = "涨跌停一字板无法成交"
                    self.rejects.append({"ts": str(date)[:10], "symbol": symbol, "side": o.side.value,
                                         "qty": o.qty, "reason": o.reason})
                    continue
            if o.otype == OType.LIMIT and o.price:
                if o.side == Side.BUY:
                    if float(bar["low"]) > o.price:
                        keep.append(o)
                        continue
                    px_base = min(float(bar["open"]), o.price)
                else:
                    if float(bar["high"]) < o.price:
                        keep.append(o)
                        continue
                    px_base = max(float(bar["open"]), o.price)
            else:
                px_base = float(bar["open"])

            qty = min(o.remaining, cap if cap > 0 else o.remaining)
            if qty <= 0:
                o.status = OStatus.REJECTED
                o.reason = "当日零成交"
                continue
            price = self._slip(o.side.value, px_base, qty, day_vol)
            if lo is not None:
                price = max(lo, min(hi, price))
            try:
                fills = self.account.order(symbol, o.side, qty, price, str(date)[:10], tag=o.tag)
                got = sum(f.qty for f in fills)
                o.filled_qty += got
                o.avg_price = price if o.avg_price == 0 else (o.avg_price + price) / 2
                o.status = OStatus.FILLED if o.filled_qty >= o.qty - 1e-9 else OStatus.PARTIAL
                o.reason = "" if o.status == OStatus.FILLED else f"成交量约束，仅成交 {got:.0f}"
                filled.append(o)
            except TradeRejected as e:
                o.status = OStatus.REJECTED
                o.reason = f"{e.reason}"
                self.rejects.append({"ts": str(date)[:10], "symbol": symbol, "side": o.side.value,
                                     "qty": o.qty, "reason": str(e), "tag": o.tag})
        return filled, keep

    def _execute_pending(self, date, today_rows: dict[str, dict]) -> None:
        for symbol in list(self.pending.keys()):
            orders = self.pending.get(symbol) or []
            if not orders:
                self.pending.pop(symbol, None)
                continue
            bar = today_rows.get(symbol)
            if bar is None:
                keep = []
                for o in orders:
                    age = (date - pd.to_datetime(o.created)).days if o.created else 0
                    if age > 7:
                        o.status = OStatus.EXPIRED
                        o.reason = "超时未成交"
                    else:
                        keep.append(o)
                self.pending[symbol] = keep
                continue
            filled, keep = self._try_fill(symbol, bar, date, orders)
            for o in filled + [k for k in keep]:
                self.orders.append(o.to_dict())
            # 未成交的限价单保留 1 天（DAY），市价单当日必成交或拒绝
            keep = [o for o in keep if o.otype == OType.LIMIT and o.tif != "IOC"]
            for o in keep:
                age = (date - pd.to_datetime(o.created)).days if o.created else 0
                if age >= 1:
                    o.status = OStatus.EXPIRED
            self.pending[symbol] = [o for o in keep if o.status not in (OStatus.EXPIRED,)]

    # ---------- 主循环 ----------
    def run(self) -> BacktestResult:
        strat = self.strategy
        if hasattr(strat, "setup"):
            strat.setup(self.data)
        ctx0 = None
        fast = {}
        for s, d in self.data.items():
            fast[s] = (
                d["open"].to_numpy(dtype=float), d["high"].to_numpy(dtype=float),
                d["low"].to_numpy(dtype=float), d["close"].to_numpy(dtype=float),
                d["volume"].to_numpy(dtype=float),
            )
        for i, date in enumerate(self.dates):
            self._i = i
            today_rows: dict[str, dict] = {}
            for s, arrs in fast.items():
                j = self.row_index[s].get(date)
                if j is None:
                    continue
                o, h, l, c, v = arrs[0][j], arrs[1][j], arrs[2][j], arrs[3][j], arrs[4][j]
                prev_close = float(arrs[3][j - 1]) if j > 0 else float(o)
                today_rows[s] = {
                    "open": float(o), "high": float(h),
                    "low": float(l), "close": float(c),
                    "volume": float(v), "prev_close": prev_close,
                }
            # 1) 开盘撮合
            self.account.mark({s: r["open"] for s, r in today_rows.items()})
            self._execute_pending(date, today_rows)
            # 2) 收盘估值
            self.account.mark({s: r["close"] for s, r in today_rows.items()})
            # 3) 策略
            ctx = Context(self, i, date)
            ctx._today = today_rows
            if i == 0:
                try:
                    if hasattr(strat, "on_start"):
                        strat.on_start(ctx)
                except Exception as e:  # noqa: BLE001
                    self.errors.append(f"on_start: {e}\n{traceback.format_exc(limit=3)}")
            try:
                strat.on_bar(ctx)
            except Exception as e:  # noqa: BLE001
                msg = f"on_bar {date.date()}: {type(e).__name__}: {e}"
                if len(self.errors) < 20:
                    self.errors.append(msg + "\n" + traceback.format_exc(limit=2))
            # 4) 日终结算
            settle = self.account.settle_day(str(date)[:10])
            # 5) 保证金
            if self.account.maintenance_ratio() < self.cfg.maintenance:
                acts = self.account.risk_liquidate(str(date)[:10])
                for a in acts:
                    self.events.append({"ts": str(date)[:10], "type": "margin_call", **a})
            if settle.get("margin_call"):
                self.events.append({"ts": str(date)[:10], "type": "margin_warning",
                                    "ratio": round(self.account.maintenance_ratio(), 3)})
            # 6) 快照
            self.account.snapshot(str(date)[:10])
            ctx0 = ctx

        if ctx0 is not None and hasattr(strat, "on_finish"):
            try:
                strat.on_finish(ctx0)
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"on_finish: {e}")

        eq = pd.DataFrame([s.to_dict() for s in self.account.history])
        eq = eq.rename(columns={"debt": "margin_debt"})
        eq["date"] = pd.to_datetime(eq["ts"])
        eq = eq.set_index("date").sort_index()
        equity_series = eq["equity"]
        bench = self._benchmark(equity_series.index)
        metrics = compute_metrics(equity_series, bench, self.account.trades,
                                  self.cfg.init_cash, 252, self.cfg.rf_rate)
        cfg_info = {
            "init_cash": self.cfg.init_cash, "leverage_cap": self.cfg.max_gross_leverage,
            "margin_interest": self.cfg.margin_interest, "slippage_bps": self.cfg.slippage_bps,
            "max_participation": self.cfg.max_participation,
            "allow_short": self.cfg.allow_short, "allow_margin": self.cfg.allow_margin,
        }
        bench_curve = [{"date": str(d)[:10], "nav": round(float(v), 4)}
                       for d, v in bench.items()] if bench is not None else []
        return BacktestResult(
            name=self.name,
            equity=eq[["equity", "cash", "margin_debt", "long_mv", "short_mv", "gross", "net",
                       "ratio", "drawdown", "accrued_interest"]],
            trades=self.account.trades,
            fills=[f.to_dict() for f in self.account.fills],
            positions=self.account.positions_list(),
            metrics={**metrics, **self.account.summary()},
            config=cfg_info,
            orders=self.orders,
            rejects=self.rejects,
            benchmark=bench_curve,
            events=self.events,
            errors=self.errors,
        )

    def _benchmark(self, index: pd.DatetimeIndex) -> pd.Series | None:
        """等权买入持有基准。"""
        rets = []
        for s, d in self.data.items():
            r = d.set_index("date")["close"].pct_change()
            rets.append(r)
        if not rets:
            return None
        df = pd.concat(rets, axis=1).mean(axis=1)
        df = df.reindex(index).fillna(0.0)
        return (1 + df).cumprod()
