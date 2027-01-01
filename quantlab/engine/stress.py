"""回测压力测试 / 情景分析：只用最近一次回测的日权益序列做「如果……会怎样」的扰动。

六类情景（都不重跑回测，秒级出结果）：
1. 剔除最差 5 / 10 个交易日（少赚点运气）；
2. 剔除最好 5 个交易日（运气没了还剩多少）；
3. 日波动放大 1.5 倍（把每天的涨跌都放大后复利）；
4. 单日 -20% 黑天鹅（任一交易日踩雷）；
5. 交易成本翻倍（把已付费用再扣一次，近似）；
6. 蒙特卡洛 bootstrap：对日收益有放回抽样 N 条路径，看 5%~95% 分位终值与回撤、亏损概率。
"""
from __future__ import annotations

import math

import numpy as np


def _mdd(eqs: np.ndarray) -> float:
    peak = np.maximum.accumulate(eqs)
    return float(np.min(eqs / np.maximum(peak, 1e-12) - 1.0))


def _compound(rets: np.ndarray) -> float:
    return float(np.prod(1.0 + rets) - 1.0)


def analyse(bt: dict, paths: int = 500, seed: int = 42) -> dict:
    if not bt or not bt.get("equity"):
        return {"error": "还没有回测结果，先跑一次回测"}
    rows = bt.get("equity") or []
    eqs, dates = [], []
    for r in rows:
        try:
            v = float(r.get("equity"))
        except (TypeError, ValueError):
            continue
        eqs.append(v)
        dates.append(str(r.get("date") or "")[:10])
    if len(eqs) < 20:
        return {"error": "回测天数太少，无法做压力测试"}
    arr = np.asarray(eqs, dtype=float)
    rets = arr[1:] / arr[:-1] - 1.0
    n = len(rets)
    base_total = float(arr[-1] / arr[0] - 1.0)
    m = bt.get("metrics") or {}
    fees = float(m.get("fees") or 0.0)
    init = float(arr[0] or 1.0)

    def pct(x):
        return round(float(x) * 100, 2)

    scen = []
    order = np.argsort(rets)
    r_drop_worst5 = np.delete(rets, order[:5]) if n > 10 else rets         # 去掉最差 5 天（保持原顺序，回撤才有意义）
    r_drop_worst10 = np.delete(rets, order[:10]) if n > 20 else rets       # 去掉最差 10 天
    r_drop_best5 = np.delete(rets, order[-5:]) if n > 10 else rets         # 去掉最好 5 天
    r_vol = rets * 1.5
    r_crash = np.concatenate([rets, np.array([-0.20])])
    r_cost = rets.copy()

    def add(key, name, desc, r, tone, total=None):
        tr = _compound(r) if total is None else total
        dd = _mdd(np.cumprod(1.0 + r)) if total is None else None
        row = {"key": key, "name": name, "desc": desc, "total_return": pct(tr),
               "delta": pct(tr - base_total), "tone": tone}
        if dd is not None:
            row["max_drawdown"] = pct(dd)
            row["dd_delta"] = pct(dd - base_mdd)
        scen.append(row)

    base_mdd = float(m.get("max_drawdown") or _mdd(arr))
    add("drop_worst5", "剔除最差 5 天", "假设这 5 天没亏（最乐观）", r_drop_worst5, "good")
    add("drop_worst10", "剔除最差 10 天", "少 10 天亏损的乐观上限", r_drop_worst10, "good")
    add("drop_best5", "剔除最好 5 天", "运气不在时还剩多少（更该关心）", r_drop_best5, "bad")
    add("vol15", "波动放大 1.5 倍", "日收益 ×1.5 后复利（涨跌都放大）", r_vol, "bad")
    add("crash20", "单日 -20% 黑天鹅", "任一交易日踩一次 -20%", r_crash, "bad")
    cost2 = (arr[-1] - fees) / init - 1.0
    add("cost2x", "交易成本翻倍", f"再扣一次已付费用（{fees:,.0f} 元）", r_cost, "bad", total=cost2)
    _ = base_mdd

    # 蒙特卡洛 bootstrap
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(paths, n))
    sim = rets[draws]
    cur = np.cumprod(1.0 + sim, axis=1) * init
    final = cur[:, -1] / init - 1.0
    peaks = np.maximum.accumulate(cur, axis=1)
    dds = (cur / np.maximum(peaks, 1e-12) - 1.0).min(axis=1)
    q = lambda a, p: pct(np.quantile(a, p))
    monte = {
        "paths": paths, "days": n,
        "total_return_p5": q(final, 0.05), "total_return_p25": q(final, 0.25),
        "total_return_p50": q(final, 0.50), "total_return_p75": q(final, 0.75),
        "total_return_p95": q(final, 0.95),
        "dd_p50": q(dds, 0.50), "dd_p95": q(dds, 0.05),
        "loss_prob": pct(float((final < 0).mean())),
        "dd_over_20_prob": pct(float((dds < -0.20).mean())),
        "hist": [q(final, i / 9) for i in range(9)],
    }
    return {
        "ok": True, "name": bt.get("name") or bt.get("strategy") or "回测",
        "days": n, "start": dates[0], "end": dates[-1],
        "base": {"total_return": pct(base_total), "max_drawdown": pct(m.get("max_drawdown") or _mdd(arr)),
                 "sharpe": round(float(m.get("sharpe") or 0), 2), "fees": round(fees, 2)},
        "scenarios": scen, "monte": monte,
    }
