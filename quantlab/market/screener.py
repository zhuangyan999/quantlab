"""组合条件筛选器：对全池因子表做多条件 AND 过滤（涨跌 / 波动 / RSI / 量比 / 回撤 / 距新高 / 成交额）。"""
from __future__ import annotations

import time

from . import factors

# key -> (标签, 单位, 说明)
FIELDS = {
    "mom20": ("20 日涨幅", "%", "近 20 个交易日涨跌"),
    "mom60": ("60 日涨幅", "%", "近 60 个交易日涨跌"),
    "vol20": ("20 日年化波动", "%", "越小越稳"),
    "rsi14": ("RSI(14)", "", "70 以上偏超买，30 以下偏超卖"),
    "volratio": ("量比", "x", "5 日均量 ÷ 20 日均量"),
    "maxdd60": ("60 日最大回撤", "%", "负数，越接近 0 越好"),
    "near_high": ("距 120 日新高", "%", "0 = 就在新高，负数 = 低于新高"),
    "ma20_dev": ("MA20 偏离", "%", "收盘价相对 20 日均线"),
    "amount": ("20 日均成交额", "元", "流动性"),
}
OPS = {"gte": ">=", "lte": "<=", "gt": ">", "lt": "<"}


def screen(filters: list[dict], markets: list[str] | None = None, top: int = 50) -> dict:
    """filters: [{"key": "mom20", "op": "gte", "value": 5}, ...] —— 全部满足才入选。"""
    t0 = time.time()
    clean = []
    for f in filters or []:
        k = str(f.get("key") or "")
        op = str(f.get("op") or "gte")
        if k not in FIELDS or op not in OPS:
            continue
        try:
            v = float(f.get("value"))
        except (TypeError, ValueError):
            continue
        # 界面上用百分数输入，这里统一换算成小数
        if FIELDS[k][1] == "%":
            v = v / 100.0
        elif k == "amount":
            v = v * 1e8 if v < 1e4 else v          # 界面填「亿」
        clean.append((k, op, v))
    if not clean:
        return {"error": "至少加一个有效条件"}
    rows = factors._raw_table(markets)
    if not rows:
        return {"error": "没有可用的行情数据"}

    def ok(r: dict) -> bool:
        for k, op, v in clean:
            x = float(r.get(k) or 0.0)
            if op == "gte" and x < v:
                return False
            if op == "lte" and x > v:
                return False
            if op == "gt" and x <= v:
                return False
            if op == "lt" and x >= v:
                return False
        return True

    hit = [r for r in rows if ok(r)]
    hit.sort(key=lambda r: -(float(r.get("amount") or 0)))
    out = []
    for i, r in enumerate(hit[:max(1, min(top, 200))]):
        out.append({
            "rank": i + 1, "symbol": r["symbol"], "name": r["name"], "market": r["market"],
            "sector": r["sector"], "price": round(float(r["price"]), 3),
            "values": {k: round(float(r.get(k) or 0) / (1e8 if k == "amount" else 1) * (100 if FIELDS[k][1] == "%" else 1), 2)
                       for k in FIELDS},
        })
    return {"rows": out, "matched": len(hit), "scanned": len(rows), "secs": round(time.time() - t0, 2),
            "fields": {k: {"label": v[0], "unit": v[1], "desc": v[2]} for k, v in FIELDS.items()},
            "filters": [{"key": k, "op": op, "value": v} for k, op, v in clean]}
