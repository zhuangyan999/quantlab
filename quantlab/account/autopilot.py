"""策略自动跟单机器人：把「因子选股 Top N → 等权目标 → 再平衡下单」变成每日自动执行的任务。

- 配置与运行历史落 data/autopilot.json；
- 开启后，每次在模拟盘点「过一天」（/api/live/day）结算完自动跑一次；也可手动「立即运行一次」；
- 每次运行都记 选股 → 计划 → 成交 → 运行后权益，并落一条权益快照（复盘页用）。
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime

from ..config import DATA_DIR
from ..market import factors
from . import equity, rebalance

FILE = DATA_DIR / "autopilot.json"
LOCK = threading.Lock()
MAX_RUNS = 40

DEFAULTS = {
    "enabled": False, "source": "picker", "top": 5, "leverage": 1.0,
    "weights": None, "markets": None, "min_order": 1000.0,
}


def _load() -> dict:
    try:
        d = json.loads(FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        d = {}
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in d.items() if k in DEFAULTS})
    cfg["runs"] = list(d.get("runs") or [])[-MAX_RUNS:]
    cfg["last"] = d.get("last")
    return cfg


def _save(cfg: dict) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out = dict(cfg)
        out["runs"] = list(cfg.get("runs") or [])[-MAX_RUNS:]
        FILE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def state() -> dict:
    with LOCK:
        cfg = _load()
    return {"config": {k: cfg.get(k) for k in DEFAULTS},
            "last": cfg.get("last"), "runs": list(reversed(cfg.get("runs") or [])),
            "factor_labels": {k: m["label"] for k, m in factors.FACTORS.items()}}


def configure(body: dict) -> dict:
    """改配置（只改传进来的字段），返回最新 state。"""
    with LOCK:
        cfg = _load()
        if "enabled" in body:
            cfg["enabled"] = bool(body.get("enabled"))
        if "top" in body:
            try:
                cfg["top"] = max(1, min(20, int(body.get("top") or 5)))
            except (TypeError, ValueError):
                pass
        if "leverage" in body:
            try:
                cfg["leverage"] = round(max(0.0, min(3.0, float(body.get("leverage") or 1.0))), 2)
            except (TypeError, ValueError):
                pass
        if "min_order" in body:
            try:
                cfg["min_order"] = max(0.0, float(body.get("min_order") or 1000.0))
            except (TypeError, ValueError):
                pass
        if "source" in body:
            src = str(body.get("source") or "picker")
            if src in ("picker", "ai_query"):
                cfg["source"] = src
        if "weights" in body:
            w = body.get("weights")
            if isinstance(w, dict):
                clean = {}
                for k, v in w.items():
                    if k in factors.FACTORS:
                        try:
                            clean[k] = max(0.0, min(3.0, float(v)))
                        except (TypeError, ValueError):
                            continue
                cfg["weights"] = clean if any(x > 0 for x in clean.values()) else None
            elif w is None:
                cfg["weights"] = None
        if "markets" in body:
            mk = body.get("markets")
            if mk in ("all", "", None):
                cfg["markets"] = None
            elif isinstance(mk, str):
                cfg["markets"] = [m for m in mk.split(",") if m] or None
            elif isinstance(mk, list):
                cfg["markets"] = [str(m) for m in mk if m] or None
        if "query" in body:
            cfg["query"] = str(body.get("query") or "")[:120]
        _save(cfg)
        return {"config": {k: cfg.get(k) for k in DEFAULTS}, "last": cfg.get("last"),
                "runs": list(reversed(cfg.get("runs") or []))}


def run_once(app, lock=None, trigger: str = "manual", force: bool = False) -> dict:
    """跑一次：选股 → 计划 → 下单 → 记历史 → 记权益快照。"""
    with LOCK:
        cfg = _load()
    if not cfg.get("enabled") and not force:
        return {"ok": False, "skipped": True, "reason": "自动跟单未开启"}
    t0 = time.time()
    top = int(cfg.get("top") or 5)
    lev = float(cfg.get("leverage") or 1.0)
    markets = cfg.get("markets")
    weights = cfg.get("weights")
    scan = factors.screen(weights, markets, max(top, 1))
    if scan.get("error"):
        return {"ok": False, "error": scan["error"]}
    symbols = [r["symbol"] for r in (scan.get("rows") or [])[:top]]
    if not symbols:
        return {"ok": False, "error": "选股没有结果，无法跟单"}
    plan = rebalance.plan(app, symbols, lev, min_order=float(cfg.get("min_order") or 1000.0), lock=lock)
    if plan.get("error"):
        return {"ok": False, "error": plan["error"]}
    # 不在本期入选名单里的旧持仓先平掉（跟单＝换到最新 Top N 组合）
    live_px = getattr(getattr(app, "live", None), "prices", {}) or {}
    closes = []
    for sym, pos in list(getattr(app.account, "positions", {}).items()):
        q = float(getattr(pos, "qty", 0) or 0)
        if abs(q) < 1e-9 or sym in symbols:
            continue
        px = float(live_px.get(sym) or (app.prices or {}).get(sym) or 0)
        if px <= 0:
            continue
        closes.append({"symbol": sym, "side": "SELL" if q > 0 else "BUY", "qty": abs(q),
                       "price": round(px, 3), "notional": round(abs(q) * px, 2), "close": True})
    plan_orders = list(plan.get("orders") or [])
    # 先平旧仓 / 卖超配，再买缺口，避免中途总杠杆瞬时超限被拒
    orders_all = closes + [o for o in plan_orders if o["side"] == "SELL"] + [o for o in plan_orders if o["side"] == "BUY"]
    res = rebalance.execute(app, orders_all, lock=lock)
    acc = app.account.summary()
    live_date = str(getattr(getattr(app, "live", None), "date", "") or "")[:10]
    run = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "date": live_date or datetime.now().strftime("%Y-%m-%d"),
        "trigger": trigger,
        "top": top, "leverage": lev,
        "weights": weights, "markets": markets,
        "picks": [{"symbol": r["symbol"], "name": r["name"], "score": r["score"]} for r in scan["rows"][:top]],
        "orders": [{"symbol": o["symbol"], "side": o["side"], "qty": o["qty"], "price": o["price"],
                    "notional": o["notional"], "close": bool(o.get("close"))} for o in orders_all],
        "buy_notional": round(sum(float(o["notional"]) for o in orders_all if o["side"] == "BUY"), 2),
        "sell_notional": round(sum(float(o["notional"]) for o in orders_all if o["side"] == "SELL"), 2),
        "closed": len(closes),
        "filled": res.get("filled", 0),
        "errors": [str(e.get("error"))[:80] for e in (res.get("errors") or [])][:5],
        "equity_after": float(acc.get("equity") or 0),
        "positions_after": int(acc.get("positions") or 0),
        "fill_details": [{"symbol": f.get("symbol"), "side": f.get("side"), "qty": f.get("qty"),
                          "price": f.get("price")} for f in (res.get("fills") or [])][:30],
        "secs": round(time.time() - t0, 2),
    }
    with LOCK:
        cfg = _load()
        cfg["runs"] = (list(cfg.get("runs") or []) + [run])[-MAX_RUNS:]
        cfg["last"] = {k: run[k] for k in ("ts", "date", "trigger", "top", "leverage", "filled",
                                           "orders", "equity_after", "picks")}
        _save(cfg)
    try:
        equity.record(app, source="autopilot", date=live_date or None)
    except Exception:  # noqa: BLE001
        pass
    if run["errors"] and run["filled"] == 0:
        return {"ok": False, "error": "下单全部被拒：" + "；".join(run["errors"][:2]), "run": run}
    return {"ok": True, "run": run, "scan_secs": scan.get("secs"),
            "planned": len(orders_all), "filled": res.get("filled", 0)}
