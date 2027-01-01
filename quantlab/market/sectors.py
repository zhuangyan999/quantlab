"""板块看板：按行业聚合涨跌幅 / 成交额 / 量比 / 涨跌广度，供「板块」tab 的矩形树图与下钻。

全部由本地日线计算，不依赖被拦的外部资金流接口。
"""
from __future__ import annotations

import time

from ..data.fetch import load_daily
from ..data.universe import UNIVERSE

_CACHE = {"ts": 0.0, "data": None}
TTL = 20.0


def _symbol_row(inst) -> dict | None:
    df = load_daily(inst.symbol)
    if df is None or len(df) < 2:
        return None
    c = df["close"].astype(float).to_numpy()
    last, prev = float(c[-1]), float(c[-2])
    chg = last / prev - 1 if prev else 0.0
    n = len(c)
    r5 = last / float(c[-6]) - 1 if n > 6 else None
    r20 = last / float(c[-21]) - 1 if n > 21 else None
    amt = None
    if "amount" in df.columns:
        arr = df["amount"].astype(float).to_numpy()
        if len(arr) and arr[-1] and arr[-1] > 0:
            amt = arr
    if amt is None and "volume" in df.columns:
        vol = df["volume"].astype(float).to_numpy()
        amt = vol * c
    amt_last = float(amt[-1]) if amt is not None and len(amt) else 0.0
    base = amt[-21:-1] if amt is not None and len(amt) > 21 else (amt[:-1] if amt is not None and len(amt) > 1 else None)
    avg20 = float(base.mean()) if base is not None and len(base) else 0.0
    vol_ratio = amt_last / avg20 if avg20 > 0 else None
    date = str(df["date"].iloc[-1])[:10]
    return {"symbol": inst.symbol, "name": inst.name, "sector": inst.sector or "其他",
            "market": inst.market, "price": round(last, 3), "chg": chg,
            "amount": amt_last, "amount_avg20": avg20, "vol_ratio": vol_ratio,
            "r5": r5, "r20": r20, "date": date}


def board(force: bool = False) -> dict:
    if not force and _CACHE["data"] is not None and time.time() - _CACHE["ts"] < TTL:
        return _CACHE["data"]
    rows = []
    for inst in UNIVERSE:
        try:
            r = _symbol_row(inst)
        except Exception:  # noqa: BLE001
            r = None
        if r:
            rows.append(r)

    secs: dict[str, list[dict]] = {}
    for r in rows:
        secs.setdefault(r["sector"], []).append(r)

    out = []
    for name, items in secs.items():
        amt = sum(r["amount"] for r in items)
        amt_avg = sum(r["amount_avg20"] for r in items)
        wchg = sum(r["chg"] * r["amount"] for r in items) / amt if amt > 0 else (
            sum(r["chg"] for r in items) / len(items))
        w = [r["r5"] for r in items if r["r5"] is not None]
        w20 = [r["r20"] for r in items if r["r20"] is not None]
        leader = max(items, key=lambda r: r["chg"])
        laggard = min(items, key=lambda r: r["chg"])
        out.append({
            "name": name, "count": len(items),
            "chg": round(wchg, 5),
            "amount": round(amt, 1), "vol_ratio": round(amt / amt_avg, 3) if amt_avg > 0 else None,
            "up": sum(1 for r in items if r["chg"] > 0), "down": sum(1 for r in items if r["chg"] < 0),
            "r5": round(sum(w) / len(w), 5) if w else None,
            "r20": round(sum(w20) / len(w20), 5) if w20 else None,
            "leader": {"symbol": leader["symbol"], "name": leader["name"], "chg": leader["chg"]},
            "laggard": {"symbol": laggard["symbol"], "name": laggard["name"], "chg": laggard["chg"]},
            "members": sorted(items, key=lambda r: -r["amount"]),
        })
    out.sort(key=lambda s: -s["amount"])
    total_amt = sum(s["amount"] for s in out)
    for s in out:
        s["share"] = round(s["amount"] / total_amt, 5) if total_amt > 0 else 0.0
    data = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "as_of": max((r["date"] for r in rows), default=""),
        "totals": {"amount": round(total_amt, 1), "sectors": len(out), "symbols": len(rows),
                   "up_sectors": sum(1 for s in out if s["chg"] > 0),
                   "down_sectors": sum(1 for s in out if s["chg"] < 0),
                   "up_symbols": sum(1 for r in rows if r["chg"] > 0),
                   "down_symbols": sum(1 for r in rows if r["chg"] < 0)},
        "sectors": out,
    }
    _CACHE["ts"] = time.time()
    _CACHE["data"] = data
    return data
