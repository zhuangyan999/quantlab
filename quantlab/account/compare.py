"""模拟盘权益快照 vs 回测净值：按日期对齐后比一比——同一段时间里「策略回测」和「你自己做」谁更强。"""
from __future__ import annotations

import json
import math

from ..config import RUNS_DIR
from . import equity


def _runs() -> list:
    return sorted(RUNS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:20]


def compare(app, idx: int = 0) -> dict:
    snap = equity.summary()
    rows = snap.get("rows") or []
    if len(rows) < 2:
        return {"error": "至少要有 2 天的权益快照（模拟交易页点「过一天」）才能对照"}
    files = _runs()
    if idx < 0 or idx >= len(files):
        return {"error": "没有这份历史回测"}
    f = files[idx]
    try:
        bt = json.loads(f.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"error": f"读取回测失败：{exc}"}
    eq_rows = bt.get("equity") or []
    bt_map = {}
    for r in eq_rows:
        try:
            bt_map[str(r.get("date"))[:10]] = float(r.get("equity"))
        except (TypeError, ValueError):
            continue
    if not bt_map:
        return {"error": "这份回测没有净值序列"}
    common = [r for r in rows if str(r.get("date"))[:10] in bt_map]
    align_mode = "按日期对齐"
    pairs = []
    if len(common) >= 2:
        for r in common:
            pairs.append((str(r["date"])[:10], float(r["equity"]), bt_map[str(r["date"])[:10]]))
    else:
        # 日期对不上时按交易日序号对齐：拿回测最后 N 个交易日配 N 条权益快照
        bt_days = [(d, v) for d, v in sorted(bt_map.items())][-len(rows):]
        if len(bt_days) < 2:
            return {"error": "这份回测的净值天数太少，无法对照"}
        align_mode = "按交易日序号对齐（回测最后 N 个交易日）"
        for r, (bd, bv) in zip(rows[-len(bt_days):], bt_days):
            pairs.append((str(r["date"])[:10], float(r["equity"]), bv))
    a0, b0 = pairs[0][1], pairs[0][2]
    aligned, ra, rb = [], [], []
    for d, av0, bv0 in pairs:
        av = av0 / a0 * 100.0
        bv = bv0 / b0 * 100.0
        aligned.append({"date": d, "account": round(av, 2), "backtest": round(bv, 2),
                        "diff": round(av - bv, 2)})
        ra.append(av)
        rb.append(bv)
    ar = [ra[i] / ra[i - 1] - 1 for i in range(1, len(ra))]
    br = [rb[i] / rb[i - 1] - 1 for i in range(1, len(rb))]
    corr = None
    if len(ar) >= 2:
        ma, mb = sum(ar) / len(ar), sum(br) / len(br)
        cov = sum((x - ma) * (y - mb) for x, y in zip(ar, br))
        va = math.sqrt(sum((x - ma) ** 2 for x in ar))
        vb = math.sqrt(sum((y - mb) ** 2 for y in br))
        corr = round(cov / (va * vb), 3) if va > 0 and vb > 0 else None
    return {
        "ok": True, "run": f.name, "name": bt.get("name") or bt.get("strategy") or "回测",
        "days": len(aligned), "start": aligned[0]["date"], "end": aligned[-1]["date"],
        "account_return": round(ra[-1] - 100, 2), "backtest_return": round(rb[-1] - 100, 2),
        "excess": round(ra[-1] - rb[-1], 2), "corr": corr, "rows": aligned,
        "align": align_mode,
        "note": f"{align_mode}；两边都以首日 = 100 归一；示例数据 · 非真实收入。",
    }
