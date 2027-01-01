"""因子选股器：横截面因子打分 + 加权排名。"""
from __future__ import annotations

import math
import threading
import time

import numpy as np
import pandas as pd

from ..data.fetch import load_daily
from ..data.universe import UNIVERSE

FACTORS = {
    "mom20": {"label": "20 日动量", "desc": "近 20 个交易日涨幅，越高越强", "default": 1.0},
    "mom60": {"label": "60 日动量", "desc": "近 60 个交易日涨幅", "default": 1.0},
    "mom120": {"label": "120 日动量", "desc": "近半年涨幅，看中期趋势", "default": 0.6},
    "vol20": {"label": "低波动", "desc": "20 日年化波动率，越低得分越高", "default": 0.8},
    "volratio": {"label": "量比", "desc": "5 日均量 ÷ 20 日均量，资金关注度", "default": 0.6},
    "ma20_dev": {"label": "MA20 偏离", "desc": "收盘价相对 20 日均线的偏离度", "default": 0.5},
    "ma_align": {"label": "均线多头", "desc": "MA5 > MA20 > MA60 的多头排列强度", "default": 0.6},
    "rsi14": {"label": "RSI(14)", "desc": "14 日相对强弱，过高偏超买", "default": 0.4},
    "maxdd60": {"label": "60 日回撤小", "desc": "近 60 日最大回撤，越小得分越高", "default": 0.6},
    "near_high": {"label": "接近 120 日新高", "desc": "距 120 日最高收盘的距离，越近越强", "default": 0.5},
    "amount": {"label": "成交额", "desc": "近 20 日日均成交额（流动性），越大越好", "default": 0.4},
    "streak": {"label": "连涨天数", "desc": "最近连续上涨的天数", "default": 0.3},
}

CACHE = {"ts": 0.0, "key": "", "payload": None}
LOCK = threading.Lock()


def _rsi(close: pd.Series, n: int = 14) -> float:
    """RSI(14)：优先用开源库 ta（Wilder 平滑，MIT 许可），不可用时退回本地简单均值算法。"""
    try:
        from ta.momentum import RSIIndicator
        v = RSIIndicator(pd.Series(close.to_numpy(dtype=float)), window=n).rsi().iloc[-1]
        if v == v:  # 非 NaN
            return float(v)
    except Exception:  # noqa: BLE001
        pass
    d = close.diff().dropna()
    if len(d) < n:
        return 50.0
    up = d.clip(lower=0).rolling(n).mean()
    dn = -d.clip(upper=0).rolling(n).mean()
    last_up, last_dn = float(up.iloc[-1]), float(dn.iloc[-1])
    if last_dn <= 1e-12:
        return 100.0
    rs = last_up / last_dn
    return float(100 - 100 / (1 + rs))


def _streak(close: pd.Series) -> int:
    diffs = close.diff().dropna().tail(30).to_numpy()
    n = 0
    for v in diffs[::-1]:
        if v > 0:
            n += 1
        else:
            break
    return n


def _factors_for(symbol: str) -> dict | None:
    df = load_daily(symbol)
    if df is None or df.empty or "close" not in df.columns:
        return None
    close = pd.to_numeric(df["close"], errors="coerce").dropna()
    if len(close) < 70:
        return None
    vol = pd.to_numeric(df.get("volume"), errors="coerce") if "volume" in df else None
    amt = pd.to_numeric(df.get("amount"), errors="coerce") if "amount" in df else None
    px = float(close.iloc[-1])
    r = lambda k: float(close.iloc[-1] / close.iloc[-1 - k] - 1.0) if len(close) > k else 0.0
    rets = close.pct_change().dropna().tail(20)
    ma5, ma20, ma60 = (float(close.tail(k).mean()) for k in (5, 20, 60))
    recent = close.tail(60)
    dd60 = float(recent.min() / recent.cummax().max() - 1.0) if len(recent) else 0.0
    high120 = float(close.tail(120).max())
    return {
        "symbol": symbol,
        "price": px,
        "mom20": r(20), "mom60": r(60), "mom120": r(120),
        "vol20": float(rets.std(ddof=1) * math.sqrt(252)) if len(rets) > 3 else 0.0,
        "volratio": float(vol.tail(5).mean() / vol.tail(20).mean()) if vol is not None and len(vol) >= 20 and vol.tail(20).mean() > 0 else 1.0,
        "ma20_dev": float(px / ma20 - 1.0) if ma20 else 0.0,
        "ma_align": float((ma5 > ma20) + (ma20 > ma60)) / 2.0,
        "rsi14": _rsi(close),
        "maxdd60": dd60,
        "near_high": float(px / high120 - 1.0) if high120 else 0.0,
        "amount": float(amt.tail(20).mean()) if amt is not None and len(amt) >= 1 else 0.0,
        "streak": _streak(close),
    }


def _raw_table(markets: list[str] | None = None) -> list[dict]:
    rows = []
    for inst in UNIVERSE:
        if markets and inst.market not in markets:
            continue
        f = _factors_for(inst.symbol)
        if not f:
            continue
        f["name"] = inst.name
        f["market"] = inst.market
        f["sector"] = inst.sector
        rows.append(f)
    return rows


def _pct_rank(vals: list[float], higher_better: bool = True) -> list[float]:
    """百分位打分 0–100（越大越好）。"""
    n = len(vals)
    if n <= 1:
        return [50.0] * n
    s = pd.Series(vals, dtype=float)
    r = s.rank(pct=True) * 100.0
    if not higher_better:
        r = 100.0 - r
    return [round(float(v), 1) for v in r.fillna(50.0)]


def screen(weights: dict | None = None, markets: list[str] | None = None,
           top: int = 30) -> dict:
    w = {k: float((weights or {}).get(k, FACTORS[k]["default"])) for k in FACTORS}
    if not any(v > 0 for v in w.values()):
        return {"error": "至少给一个因子正权重"}
    t0 = time.time()
    rows = _raw_table(markets)
    if not rows:
        return {"error": "没有可用的行情数据"}
    scores = {k: [0.0] * len(rows) for k in FACTORS}
    for k, meta in FACTORS.items():
        vals = [r[k] for r in rows]
        if k == "vol20":
            pcts = _pct_rank([-v for v in vals])
        elif k == "maxdd60":
            pcts = _pct_rank(vals)          # -0.05 > -0.30，越大越好
        elif k == "rsi14":
            pcts = _pct_rank([-abs(v - 55.0) for v in vals])
        else:
            pcts = _pct_rank(vals)
        scores[k] = pcts
    total_w = sum(v for v in w.values() if v > 0) or 1.0
    out = []
    for i, r in enumerate(rows):
        parts = {k: scores[k][i] for k in FACTORS}
        score = sum(parts[k] * max(w[k], 0.0) for k in FACTORS) / total_w
        item = dict(r)
        item["factors"] = parts
        item["score"] = round(score, 2)
        out.append(item)
    out.sort(key=lambda x: x["score"], reverse=True)
    for i, r in enumerate(out):
        r["rank"] = i + 1
    return {"rows": out[:max(1, min(top, 100))], "total": len(out), "weights": w,
            "factors": FACTORS, "secs": round(time.time() - t0, 2),
            "scanned": len(rows)}


def scan_cached(weights: dict | None, markets: list[str] | None, top: int) -> dict:
    key = repr((sorted((weights or {}).items()), markets, top))
    with LOCK:
        if CACHE["payload"] and CACHE["key"] == key and (time.time() - CACHE["ts"]) < 120:
            return CACHE["payload"]
    payload = screen(weights, markets, top)
    if not payload.get("error"):
        with LOCK:
            CACHE.update({"ts": time.time(), "key": key, "payload": payload})
    return payload
