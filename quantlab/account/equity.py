"""权益复盘：逐日记录模拟账户权益快照（data/equity_history.json），供盈亏月历与权益曲线使用。"""
from __future__ import annotations

import json
import threading
from datetime import datetime

from ..config import DATA_DIR

FILE = DATA_DIR / "equity_history.json"
LOCK = threading.Lock()
MAX_ROWS = 400


def _load() -> list[dict]:
    try:
        rows = json.loads(FILE.read_text(encoding="utf-8"))
        return [r for r in rows if isinstance(r, dict) and r.get("date")]
    except Exception:  # noqa: BLE001
        return []


def _save(rows: list[dict]) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        FILE.write_text(json.dumps(rows[-MAX_ROWS:], ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def _today(app) -> str:
    live = getattr(app, "live", None)
    d = getattr(live, "date", None) if live is not None else None
    return str(d)[:10] if d else datetime.now().strftime("%Y-%m-%d")


def record(app, source: str = "manual", date: str | None = None) -> dict:
    """记录/覆盖某一天的权益快照，返回这一天的记录（含相对前一日的盈亏）。"""
    day = str(date or _today(app))[:10]
    acc = app.account.summary()
    equity = float(acc.get("equity") or 0)
    with LOCK:
        rows = _load()
        prev = None
        for r in rows:
            if str(r.get("date")) < day:
                prev = r
        pnl = equity - float(prev.get("equity") or equity) if prev else 0.0
        pnl_pct = (pnl / float(prev.get("equity")) * 100) if prev and float(prev.get("equity") or 0) > 0 else 0.0
        rec = {
            "date": day, "equity": round(equity, 2), "cash": float(acc.get("cash") or 0),
            "gross": float(acc.get("gross") or 0), "leverage": float(acc.get("leverage") or 0),
            "positions": int(acc.get("positions") or 0),
            "pnl": round(pnl, 2), "pnl_pct": round(pnl_pct, 3),
            "source": source, "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        rows = [r for r in rows if str(r.get("date")) != day]
        rows.append(rec)
        rows.sort(key=lambda r: str(r.get("date")))
        # 覆盖某天的记录后，后面那天的盈亏也要跟着重算
        for i, r in enumerate(rows):
            if i == 0:
                r["pnl"], r["pnl_pct"] = 0.0, 0.0
                continue
            base = float(rows[i - 1].get("equity") or 0)
            cur = float(r.get("equity") or 0)
            r["pnl"] = round(cur - base, 2)
            r["pnl_pct"] = round((cur / base - 1) * 100, 3) if base > 0 else 0.0
        _save(rows)
    return rec


def summary() -> dict:
    """统计 + 日历行，给「复盘」页用。"""
    rows = sorted(_load(), key=lambda r: str(r.get("date")))
    if not rows:
        return {"rows": [], "stats": None, "empty": True}
    eqs = [float(r.get("equity") or 0) for r in rows]
    start, end = eqs[0], eqs[-1]
    peak, mdd = eqs[0], 0.0
    for v in eqs:
        peak = max(peak, v)
        if peak > 0:
            mdd = min(mdd, v / peak - 1)
    wins = [r for r in rows[1:] if float(r.get("pnl") or 0) > 0]
    losses = [r for r in rows[1:] if float(r.get("pnl") or 0) < 0]
    days = len(rows) - 1
    best = max(rows[1:], key=lambda r: float(r.get("pnl") or 0)) if days > 0 else None
    worst = min(rows[1:], key=lambda r: float(r.get("pnl") or 0)) if days > 0 else None
    stats = {
        "start": rows[0]["date"], "end": rows[-1]["date"], "days": days,
        "start_equity": round(start, 2), "end_equity": round(end, 2),
        "total_pnl": round(end - start, 2),
        "total_return": round(end / start - 1, 4) if start > 0 else 0.0,
        "max_drawdown": round(mdd, 4),
        "win_days": len(wins), "loss_days": len(losses),
        "win_rate": round(len(wins) / days, 3) if days else None,
        "avg_pnl": round(sum(float(r.get("pnl") or 0) for r in rows[1:]) / days, 2) if days else 0.0,
        "best": {"date": best["date"], "pnl": best.get("pnl")} if best else None,
        "worst": {"date": worst["date"], "pnl": worst.get("pnl")} if worst else None,
    }
    return {"rows": rows, "stats": stats, "empty": False}
