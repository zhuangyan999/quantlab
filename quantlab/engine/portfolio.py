"""多策略组合回测 + 权重方案（手动 / 等权 / 反波动 / 网格寻优最大夏普）。"""
from __future__ import annotations

import inspect
import itertools
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

from ..config import RUNS_DIR, SimConfig
from ..data.fetch import load_universe_daily
from ..strategy.library import REGISTRY
from .backtest import Backtester
from .metrics import compute_metrics

MAX_MEMBERS = 5
GRID_STEP = 0.1


def _member_params(key: str, params: dict, symbols, logger=None) -> dict:
    cls = REGISTRY[key]
    sig = inspect.signature(cls.__init__)
    valid = {k: v for k, v in (params or {}).items() if k in sig.parameters}
    if "symbols" in sig.parameters and symbols:
        valid["symbols"] = symbols
    if key == "pairs":
        valid.setdefault("sym_a", "600519.SH")
        valid.setdefault("sym_b", "000858.SZ")
    if key in ("grid", "vol_target"):
        valid.setdefault("symbol", "000001.SZ")
    return valid


def _series_returns(equity: pd.DataFrame) -> pd.Series:
    s = equity["equity"].astype(float)
    return s.pct_change().fillna(0.0)


def _combine(curves: dict[str, pd.Series], weights: dict[str, float], index: pd.DatetimeIndex,
             init_cash: float) -> tuple[pd.Series, pd.Series]:
    rp = pd.Series(0.0, index=index)
    for k, w in weights.items():
        rp = rp.add(curves[k].reindex(index).fillna(0.0) * float(w), fill_value=0.0)
    eq = init_cash * (1.0 + rp).cumprod()
    eq.name = "equity"
    return eq, rp


def _sharpe(eq: pd.Series, init_cash: float) -> float:
    m = compute_metrics(eq, None, [], init_cash)
    return float(m.get("sharpe") or 0.0)


def _inverse_vol(curves: dict[str, pd.Series]) -> dict[str, float]:
    inv = {}
    for k, r in curves.items():
        v = float(r.std(ddof=1) or 0.0)
        inv[k] = 0.0 if v < 1e-9 else 1.0 / v
    tot = sum(inv.values())
    if tot <= 0:
        return {k: 1.0 / len(curves) for k in curves}
    return {k: v / tot for k, v in inv.items()}


def _grid_opt(curves: dict[str, pd.Series], index: pd.DatetimeIndex,
              init_cash: float) -> tuple[dict[str, float], list[dict]]:
    keys = list(curves)
    n = len(keys)
    steps = int(round(1.0 / GRID_STEP))
    cands = []
    for combo in itertools.product(range(steps + 1), repeat=n):
        if sum(combo) != steps:
            continue
        w = {k: combo[i] * GRID_STEP for i, k in enumerate(keys)}
        eq, _ = _combine(curves, w, index, init_cash)
        cands.append({"weights": w, "sharpe": round(_sharpe(eq, init_cash), 4)})
    cands.sort(key=lambda c: c["sharpe"], reverse=True)
    return cands[0]["weights"], cands[:5]


def run_portfolio(body: dict) -> dict:
    members = body.get("members") or []
    if not isinstance(members, list) or len(members) < 2:
        return {"error": "组合至少需要 2 个策略"}
    if len(members) > MAX_MEMBERS:
        return {"error": f"成员上限 {MAX_MEMBERS} 个"}
    start = body.get("start") or "2024-01-01"
    init_cash = float(body.get("init_cash", 1_000_000) or 1_000_000)
    lev = float(body.get("leverage", 1.9) or 1.9)
    allow_short = bool(body.get("allow_short", True))
    symbols = body.get("symbols") or None
    mode = (body.get("mode") or "manual").lower()
    t0 = time.time()
    data = load_universe_daily(symbols, start="2023-01-01")
    cfg = SimConfig(init_cash=init_cash, max_gross_leverage=lev, allow_short=allow_short,
                    allow_margin=True)

    names, curves, members_out, errors = [], {}, [], []
    for i, m in enumerate(members):
        key = m.get("strategy")
        if key not in REGISTRY:
            return {"error": f"未知策略 {key}"}
        valid = _member_params(key, m.get("params") or {}, symbols)
        tag = REGISTRY[key].__name__ if hasattr(REGISTRY[key], "__name__") else key
        label = f"{key}#{i + 1}"
        t1 = time.time()
        try:
            res = Backtester(REGISTRY[key](**valid), data, cfg, start=start).run()
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{label} 回测失败：{type(exc).__name__}: {exc}"}
        if res.errors:
            errors.extend(f"{label}: {e.splitlines()[0]}" for e in res.errors[:3])
        eq = res.equity["equity"].astype(float)
        curves[label] = eq.pct_change().fillna(0.0)
        names.append(label)
        m_metrics = res.metrics or {}
        members_out.append({
            "label": label, "strategy": key, "title": (m.get("title") or key),
            "params": valid,
            "metrics": {k: m_metrics.get(k) for k in (
                "total_return", "cagr", "sharpe", "max_drawdown", "volatility",
                "win_rate", "profit_factor", "trades", "turnover_x")},
            "equity": [{"date": str(d)[:10], "nav": round(float(v) / init_cash, 4)}
                       for d, v in eq.resample("W-FRI").last().dropna().items()],
            "span": [m_metrics.get("start"), m_metrics.get("end")],
            "secs": round(time.time() - t1, 2),
            "tag": tag,
        })

    index = curves[names[0]].index
    for k in names[1:]:
        index = index.intersection(curves[k].index)
    index = index.sort_values()
    for k in names:
        curves[k] = curves[k].reindex(index).fillna(0.0)

    manual = body.get("weights") or []
    if mode == "equal":
        weights = {k: 1.0 / len(names) for k in names}
    elif mode == "invvol":
        weights = _inverse_vol(curves)
    elif mode == "opt":
        weights, cands = _grid_opt(curves, index, init_cash)
        body_saved = [{"weights": {k: round(v, 3) for k, v in c["weights"].items()},
                       "sharpe": c["sharpe"]} for c in cands]
    else:
        vals = []
        for i in range(len(names)):
            try:
                vals.append(float(manual[i]))
            except (IndexError, TypeError, ValueError):
                vals.append(1.0)
        tot = sum(vals) or 1.0
        weights = {names[i]: vals[i] / tot for i in range(len(names))}
    if mode != "opt":
        body_saved = []

    eq, rp = _combine(curves, weights, index, init_cash)
    bench = None
    try:
        rets = []
        for _s, _d in data.items():
            r = _d.set_index("date")["close"].pct_change()
            rets.append(r.reindex(index))
        if rets:
            avg = pd.concat(rets, axis=1).mean(axis=1).fillna(0.0)
            if len(avg) > 10:
                bench = (1 + avg).cumprod()
    except Exception:  # noqa: BLE001
        bench = None
    pm = compute_metrics(eq, bench, [], init_cash)
    eq_w = eq.resample("W-FRI").last().dropna()
    dd_w = eq_w / eq_w.cummax() - 1.0

    contribution = []
    for mo in members_out:
        w = float(weights[mo["label"]])
        tr = float(mo["metrics"].get("total_return") or 0.0)
        contribution.append({
            "label": mo["label"], "strategy": mo["strategy"], "weight": round(w, 4),
            "total_return": mo["metrics"].get("total_return"),
            "sharpe": mo["metrics"].get("sharpe"),
            "max_drawdown": mo["metrics"].get("max_drawdown"),
            "contribution": round(w * tr, 6),
        })

    corr_labels = names
    cm = [[0.0] * len(names) for _ in names]
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            va, vb = curves[a].to_numpy(dtype=float), curves[b].to_numpy(dtype=float)
            if len(va) > 3 and va.std() > 1e-12 and vb.std() > 1e-12:
                cm[i][j] = round(float(np.corrcoef(va, vb)[0, 1]), 3)
            else:
                cm[i][j] = 1.0 if i == j else 0.0

    payload = {
        "kind": "portfolio",
        "generated": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "span": [str(index[0])[:10], str(index[-1])[:10]] if len(index) else [],
        "days": int(len(index)),
        "init_cash": init_cash,
        "leverage": lev,
        "allow_short": allow_short,
        "symbols": symbols,
        "members": members_out,
        "weights": {k: round(float(v), 4) for k, v in weights.items()},
        "weight_candidates": body_saved,
        "portfolio": {
            "metrics": pm,
            "equity": [{"date": str(d)[:10], "nav": round(float(v) / init_cash, 4),
                        "dd": round(float(dd_w.iloc[i]), 4)}
                       for i, (d, v) in enumerate(eq_w.items())],
        },
        "benchmark": [{"date": str(d)[:10], "nav": round(float(v), 4)}
                      for d, v in (bench.resample("W-FRI").last().dropna().items()
                                   if bench is not None else [])],
        "contribution": contribution,
        "correlation": {"labels": corr_labels, "matrix": cm},
        "errors": errors,
        "secs": round(time.time() - t0, 2),
    }
    try:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        p = RUNS_DIR / f"{ts}_portfolio_{mode}.json"
        slim = dict(payload)
        slim["name"] = f"组合·{len(names)} 策略"
        slim["metrics"] = pm
        slim["strategy"] = "portfolio"
        p.write_text(json.dumps(slim, ensure_ascii=False, default=str), encoding="utf-8")
        payload["saved"] = p.name
    except Exception as exc:  # noqa: BLE001
        payload["save_error"] = str(exc)[:200]
    return payload
