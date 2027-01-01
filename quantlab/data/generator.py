"""合成行情：离线兜底、分钟线补全、tick 级微观结构重建。

真实日线/分钟线 → 合成 tick：布朗桥约束在 [low, high] 内，买卖盘口按
成交量与波动率给出深度，用于高频撮合仿真。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .universe import Instrument

REF_PRICES: dict[str, float] = {
    "600519.SH": 1453.0, "000001.SZ": 11.81, "601318.SH": 58.0, "600036.SH": 44.0,
    "000858.SZ": 128.0, "601899.SH": 19.5, "600030.SH": 28.0, "002594.SZ": 105.0,
    "300750.SZ": 260.0, "300059.SZ": 25.0, "688981.SH": 95.0, "688111.SH": 280.0,
    "00700.HK": 419.8, "09988.HK": 104.9, "03690.HK": 110.0, "01810.HK": 45.0,
    "00941.HK": 85.0, "01299.HK": 72.0,
    "AAPL.US": 342.37, "NVDA.US": 186.64, "MSFT.US": 470.0, "TSLA.US": 358.22,
    "AMZN.US": 240.0, "GOOGL.US": 210.0, "META.US": 620.0, "AMD.US": 165.0,
}

MARKET_VOL = {"CN": 0.26, "CN-GEM": 0.38, "CN-STAR": 0.40, "HK": 0.32, "US": 0.30}


def _dates(start: str, n: int) -> pd.DatetimeIndex:
    return pd.bdate_range(start=pd.to_datetime(start), periods=n)


def synth_daily(inst: Instrument, start: str = "2023-01-01", n: int = 940,
                seed: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed if seed is not None else abs(hash(inst.symbol)) % (2**32))
    idx = _dates(start, n)
    vol = MARKET_VOL.get(inst.market, 0.3) / np.sqrt(252)
    # 双状态波动率 + 温和漂移
    state = np.zeros(n)
    for i in range(1, n):
        state[i] = state[i - 1] if rng.random() > 0.02 else rng.integers(0, 2)
    vol_mult = np.where(state > 0, 1.8, 1.0)
    drift = rng.normal(0.00025, 0.0008)
    rets = rng.normal(drift, vol * vol_mult)
    close = REF_PRICES.get(inst.symbol, 100.0) * np.exp(np.cumsum(rets) - np.cumsum(rets)[-1])
    prev = np.concatenate([[close[0] / (1 + rets[0])], close[:-1]])
    gap = rng.normal(0, vol * 0.35)
    open_ = prev * (1 + gap)
    hi_ext = np.abs(rng.normal(0, vol * 0.7, n))
    lo_ext = np.abs(rng.normal(0, vol * 0.7, n))
    high = np.maximum(open_, close) * (1 + hi_ext)
    low = np.minimum(open_, close) * (1 - lo_ext)
    vol_base = {"CN": 4e7, "CN-GEM": 6e7, "CN-STAR": 3e7, "HK": 3e7, "US": 1.2e8}.get(inst.market, 4e7)
    volume = np.round(vol_base * np.exp(rng.normal(0, 0.45, n)) * (1 + 3 * np.abs(rets) / vol))
    vwap = (high + low + close) / 3
    df = pd.DataFrame({
        "date": idx, "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "amount": volume * vwap, "vwap": vwap,
        "pct_chg": pd.Series(close).pct_change().values * 100,
        "turnover": rng.uniform(0.3, 3.0, n), "amplitude": (high - low) / prev * 100,
        "symbol": inst.symbol, "source": "synthetic",
    })
    return df.dropna(subset=["close"]).reset_index(drop=True)


def synth_minute(inst: Instrument, days: int = 5, seed: int | None = None) -> pd.DataFrame:
    """从日线（或参考价）生成逐分钟 K 线，A股 240 根/日，港股 330，美股 390。"""
    from .fetch import load_daily
    rng = np.random.default_rng(seed if seed is not None else abs(hash(inst.symbol + "m")) % (2**32))
    daily = load_daily(inst.symbol)
    if daily.empty:
        daily = synth_daily(inst)
    daily = daily.tail(days)
    per_day = {"CN": 240, "CN-GEM": 240, "CN-STAR": 240, "HK": 330, "US": 390}.get(inst.market, 240)
    out = []
    prev_close = None
    for _, row in daily.iterrows():
        o, c, h, l, v = float(row["open"]), float(row["close"]), float(row["high"]), float(row["low"]), float(row["volume"])
        day = row["date"]
        n = per_day
        # U 型成交量分布
        u = np.linspace(-1, 1, n)
        w = 0.55 + 0.45 * (u ** 2) + rng.uniform(0, 0.15, n)
        w = w / w.sum()
        vols = v * w
        # 布朗桥 + 高频噪声，夹在高低点内
        bridge = np.linspace(0, 1, n)
        noise = rng.normal(0, 1, n).cumsum()
        noise = noise - np.linspace(noise[0], noise[-1], n)
        path = o + (c - o) * bridge + noise * (h - l) * 0.06
        path = np.clip(path, l, h)
        path[-1] = c
        path[0] = o
        for i in range(n):
            if inst.market.startswith("CN"):
                session = "上午" if i < 120 else "下午"
                k = i if i < 120 else i - 120
                base_min = 9 * 60 + 30 + k if session == "上午" else 13 * 60 + k
            elif inst.market == "HK":
                base_min = (9 * 60 + 30 + i) if i < 150 else (13 * 60 + (i - 150))
            else:
                base_min = 9 * 60 + 30 + i
            ts = pd.Timestamp(day) + pd.Timedelta(minutes=int(base_min))
            close = float(path[i])
            open_ = prev_close if prev_close is not None else close
            hi = max(open_, close) * (1 + abs(rng.normal(0, 0.0006)))
            lo = min(open_, close) * (1 - abs(rng.normal(0, 0.0006)))
            out.append([ts, ts.normalize(), ts.strftime("%H:%M"), open_, hi, lo, close,
                        float(vols[i]), float(vols[i] * close), inst.symbol, "synthetic"])
            prev_close = close
    df = pd.DataFrame(out, columns=["dt", "date", "time", "open", "high", "low", "close",
                                    "volume", "amount", "symbol", "source"])
    return df


def synth_ticks(minute: pd.DataFrame, ticks_per_bar: int = 12, seed: int | None = None) -> pd.DataFrame:
    """把分钟线展开成逐笔成交 + 盘口快照。

    微观结构模型：中间价走布朗桥贴合 OHLC，成交价在买卖价之间来回跳动
    （Roll 模型的买卖价反弹），成交方向有持续性（订单流自相关）。
    列：ts, price, volume, side, bid, ask, bid_size, ask_size, mid, spread_bps
    """
    rng = np.random.default_rng(seed if seed is not None else 7)
    rows = []
    for _, bar in minute.iterrows():
        o, h, l, c, v = (float(bar["open"]), float(bar["high"]), float(bar["low"]),
                         float(bar["close"]), float(bar["volume"]))
        n = max(2, int(ticks_per_bar))
        bridge = np.linspace(0, 1, n)
        noise = rng.normal(0, 1, n).cumsum()
        noise -= np.linspace(noise[0], noise[-1], n)
        path = np.clip(o + (c - o) * bridge + noise * max((h - l) * 0.05, c * 0.00015), l, h)
        path[-1] = c
        ticks = max(0.01, round(c * 0.00005, 2))
        spread = max(ticks, round(c * 0.00006, 2))
        half = spread / 2.0
        sign = 1 if rng.random() > 0.5 else -1
        for i in range(n):
            mid = float(path[i])
            # 成交方向：60% 延续，形成短期订单流自相关
            if rng.random() > 0.60:
                sign = -sign
            # 45% 的成交直接打在买/卖一价上（对手方吃单），其余在价差内成交
            u = 1.0 if rng.random() < 0.45 else rng.uniform(0.3, 0.95)
            trade = mid + sign * half * u
            trade = float(np.clip(trade, l, h)) if l < h else trade
            bid = round(mid - half, 4)
            ask = round(mid + half, 4)
            qty = max(1.0, v / n * rng.uniform(0.4, 1.6))
            rows.append([bar["dt"] + pd.Timedelta(seconds=int(60 * i / n)),
                         round(trade, 4), qty, "B" if sign > 0 else "S",
                         bid, ask, qty * rng.uniform(0.6, 2.2), qty * rng.uniform(0.6, 2.2),
                         round(mid, 4), spread / mid * 1e4])
    return pd.DataFrame(rows, columns=["ts", "price", "volume", "side", "bid", "ask",
                                       "bid_size", "ask_size", "mid", "spread_bps"])
