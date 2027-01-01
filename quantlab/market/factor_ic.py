"""因子有效性检验：逐期截面 Rank IC、ICIR、胜率与分位多空收益差。"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..data.fetch import load_daily
from ..data.universe import UNIVERSE
from .factors import FACTORS


def _panel(markets: list[str] | None) -> dict[str, pd.DataFrame]:
    close, vol, amt, names = {}, {}, {}, {}
    for inst in UNIVERSE:
        if markets and inst.market not in markets:
            continue
        df = load_daily(inst.symbol)
        if df is None or df.empty or "close" not in df.columns:
            continue
        d = df.set_index(pd.to_datetime(df["date"])).sort_index()
        c = pd.to_numeric(d["close"], errors="coerce")
        if c.notna().sum() < 150:
            continue
        close[inst.symbol] = c
        if "volume" in d:
            vol[inst.symbol] = pd.to_numeric(d["volume"], errors="coerce")
        if "amount" in d:
            amt[inst.symbol] = pd.to_numeric(d["amount"], errors="coerce")
        names[inst.symbol] = inst.name
    if not close:
        return {}
    return {"close": pd.DataFrame(close).sort_index(),
            "vol": pd.DataFrame(vol).sort_index(),
            "amt": pd.DataFrame(amt).sort_index(),
            "names": names}


def _factor_panels(p: dict) -> dict[str, pd.DataFrame]:
    c = p["close"]
    r1 = c.pct_change()
    vol, amt = p["vol"], p["amt"]
    ma5, ma20, ma60 = c.rolling(5).mean(), c.rolling(20).mean(), c.rolling(60).mean()
    d = r1.clip(lower=0).rolling(14).mean()
    dn = (-r1.clip(upper=0)).rolling(14).mean()
    rs = d / dn.replace(0, np.nan)
    return {
        "mom20": c / c.shift(20) - 1,
        "mom60": c / c.shift(60) - 1,
        "mom120": c / c.shift(120) - 1,
        "vol20": -r1.rolling(20).std() * np.sqrt(252),
        "volratio": vol.rolling(5).mean() / vol.rolling(20).mean().replace(0, np.nan),
        "ma20_dev": c / ma20 - 1,
        "ma_align": ((ma5 > ma20).astype(float) + (ma20 > ma60).astype(float)) / 2.0,
        "rsi14": -(100 - 100 / (1 + rs) - 55.0).abs(),
        "maxdd60": c / c.rolling(60).max() - 1,
        "near_high": c / c.rolling(120).max() - 1,
        "amount": amt.rolling(20).mean() if not amt.empty else pd.DataFrame(index=c.index),
    }


def _sample_dates(fwd: pd.DataFrame, days: int, horizon: int, min_stocks: int) -> list:
    recent = fwd.tail(days + horizon)
    counts = recent.notna().sum(axis=1)
    dates = [d for d in recent.index[:-horizon] if counts.get(d, 0) >= min_stocks]
    return dates[::horizon]


def _spearman(a: pd.Series, b: pd.Series) -> float:
    df = pd.concat([a, b], axis=1).dropna()
    if len(df) < 8:
        return float("nan")
    x = df.iloc[:, 0].rank()
    y = df.iloc[:, 1].rank()
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def ic_report(days: int = 240, horizon: int = 5, markets: list[str] | None = None,
              min_stocks: int = 30) -> dict:
    t0 = time.time()
    p = _panel(markets)
    if not p:
        return {"error": "没有可用的行情数据"}
    c = p["close"]
    fwd = c.shift(-horizon) / c - 1
    panels = _factor_panels(p)
    dates = _sample_dates(fwd, days, horizon, min_stocks)
    if len(dates) < 6:
        return {"error": "样本期太短，换更长的区间或更多标的"}

    comp = None
    for k in FACTORS:
        if k not in panels:
            continue
        rk = panels[k].rank(pct=True)
        comp = rk if comp is None else comp.add(rk)
    if comp is not None:
        panels["composite"] = comp
    labels = dict((k, v["label"]) for k, v in FACTORS.items())
    labels["composite"] = "综合打分（默认权重）"

    out = []
    for key, pan in panels.items():
        if pan.empty:
            continue
        ics, spreads, tops = [], [], []
        for d in dates:
            f = pan.loc[d] if d in pan.index else None
            y = fwd.loc[d] if d in fwd.index else None
            if f is None or y is None:
                continue
            ic = _spearman(f, y)
            if not np.isnan(ic):
                ics.append(ic)
            df = pd.concat([f.rename("f"), y.rename("y")], axis=1).dropna()
            if len(df) >= min_stocks:
                q = df["f"].rank(pct=True)
                top = df.loc[q >= 0.8, "y"].mean()
                bot = df.loc[q <= 0.2, "y"].mean()
                if not (np.isnan(top) or np.isnan(bot)):
                    spreads.append(float(top - bot))
                    tops.append(float(top))
        if not ics:
            continue
        mean = float(np.mean(ics))
        std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
        out.append({
            "key": key, "label": labels.get(key, key),
            "ic_mean": round(mean, 4),
            "ic_std": round(std, 4),
            "icir": round(mean / std, 3) if std > 1e-9 else 0.0,
            "win": round(float(np.mean([1.0 if x > 0 else 0.0 for x in ics])), 3),
            "abs_ic": round(float(np.mean([abs(x) for x in ics])), 4),
            "spread": round(float(np.mean(spreads)) * 100, 2) if spreads else 0.0,
            "top_ret": round(float(np.mean(tops)) * 100, 2) if tops else 0.0,
            "n": len(ics),
        })
    out.sort(key=lambda r: abs(r["ic_mean"]), reverse=True)
    for i, r in enumerate(out):
        r["rank"] = i + 1
    return {"rows": out, "periods": len(dates), "horizon": horizon,
            "days": days, "stocks": int(c.shape[1]),
            "start": str(dates[0].date()), "end": str(dates[-1].date()),
            "secs": round(time.time() - t0, 2),
            "note": "IC 为因子值与未来 %d 日收益率的截面秩相关；spread 为前 20%% 减后 20%% 的平均未来收益" % horizon}
