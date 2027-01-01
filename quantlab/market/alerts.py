"""自选条件预警：价格 / 涨跌幅 / 均线穿越，规则与触发历史落盘 data/alerts.json。"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..config import DATA_DIR
from ..data.fetch import load_daily

FILE = DATA_DIR / "alerts.json"
LOCK = threading.Lock()
KINDS = {
    "price_above": "价格 ≥",
    "price_below": "价格 ≤",
    "chg_above": "日涨幅 ≥",
    "chg_below": "日跌幅 ≤",
    "ma_up": "上穿 MA20",
    "ma_down": "下穿 MA20",
}
MAX_EVENTS = 300


def _load() -> dict:
    if FILE.exists():
        try:
            d = json.loads(FILE.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                d.setdefault("rules", [])
                d.setdefault("events", [])
                return d
        except Exception:  # noqa: BLE001
            pass
    return {"rules": [], "events": []}


def _save(d: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    d["events"] = d["events"][-MAX_EVENTS:]
    FILE.write_text(json.dumps(d, ensure_ascii=False, default=str), encoding="utf-8")


def state() -> dict:
    with LOCK:
        d = _load()
    events = d["events"][-100:][::-1]
    unread = sum(1 for e in events if not e.get("read"))
    return {"rules": d["rules"], "events": events, "unread": unread,
            "kinds": KINDS, "checked": d.get("checked")}


def _snapshot(symbol: str) -> dict | None:
    df = load_daily(symbol)
    if df is None or df.empty or "close" not in df.columns:
        return None
    close = pd.to_numeric(df["close"], errors="coerce").dropna()
    if len(close) < 2:
        return None
    last, prev = float(close.iloc[-1]), float(close.iloc[-2])
    ma20 = float(close.tail(20).mean()) if len(close) >= 20 else last
    ma20_prev = float(close.iloc[-21:-1].mean()) if len(close) >= 21 else ma20
    return {"price": last, "prev": prev, "chg": (last / prev - 1.0) if prev else 0.0,
            "ma20": ma20, "ma20_prev": ma20_prev,
            "date": str(df["date"].iloc[-1])[:10], "bars": int(len(close))}


def _fired(rule: dict, snap: dict) -> str | None:
    kind = rule.get("kind")
    try:
        v = float(rule.get("value") or 0.0)
    except (TypeError, ValueError):
        return None
    px, chg = snap["price"], snap["chg"]
    if kind == "price_above" and px >= v:
        return f"{px:.2f} ≥ {v:.2f}"
    if kind == "price_below" and px <= v:
        return f"{px:.2f} ≤ {v:.2f}"
    if kind == "chg_above" and chg >= v / 100.0:
        return f"日涨 {chg * 100:+.2f}% ≥ {v:.2f}%"
    if kind == "chg_below" and chg <= v / 100.0:
        return f"日跌 {chg * 100:+.2f}% ≤ {v:.2f}%"
    if kind == "ma_up" and snap["ma20_prev"] <= snap["ma20"] and snap["price"] > snap["ma20"]:
        return f"上穿 MA20（{snap['ma20']:.2f}）"
    if kind == "ma_down" and snap["ma20_prev"] >= snap["ma20"] and snap["price"] < snap["ma20"]:
        return f"下穿 MA20（{snap['ma20']:.2f}）"
    return None


def add_rule(body: dict) -> dict:
    symbol = str(body.get("symbol") or "").strip()
    kind = str(body.get("kind") or "").strip()
    if not symbol:
        return {"error": "请选择标的"}
    if kind not in KINDS:
        return {"error": "未知的预警条件"}
    value = body.get("value")
    if kind not in ("ma_up", "ma_down"):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return {"error": "阈值必须是数字"}
    else:
        value = None
    snap = _snapshot(symbol)
    rule = {"id": f"{int(time.time() * 1000)}", "symbol": symbol,
            "name": body.get("name") or symbol, "kind": kind, "value": value,
            "note": str(body.get("note") or "")[:60], "enabled": True,
            "created": datetime.now().isoformat(timespec="seconds"),
            "last_fired": None, "last_text": None, "last_price": None,
            "price_now": snap["price"] if snap else None,
            "chg_now": round(snap["chg"], 4) if snap else None}
    with LOCK:
        d = _load()
        if len(d["rules"]) >= 60:
            return {"error": "预警规则上限 60 条，请先删掉一些"}
        if any(r["symbol"] == symbol and r["kind"] == kind and r.get("value") == value
               and r.get("enabled") for r in d["rules"]):
            return {"error": "已经有一条一样的预警了"}
        d["rules"].append(rule)
        _save(d)
    return {"ok": True, "rule": rule}


def delete_rule(rule_id: str) -> dict:
    with LOCK:
        d = _load()
        d["rules"] = [r for r in d["rules"] if r.get("id") != rule_id]
        _save(d)
    return {"ok": True}


def toggle_rule(rule_id: str) -> dict:
    with LOCK:
        d = _load()
        hit = None
        for r in d["rules"]:
            if r.get("id") == rule_id:
                r["enabled"] = not r.get("enabled", True)
                hit = r
        if hit is None:
            return {"error": "没有这条预警"}
        _save(d)
    return {"ok": True, "rule": hit}


def mark_read(rule_id: str | None = None) -> dict:
    with LOCK:
        d = _load()
        for e in d["events"]:
            if rule_id is None or e.get("rule_id") == rule_id:
                e["read"] = True
        _save(d)
    return {"ok": True}


def clear_events() -> dict:
    with LOCK:
        d = _load()
        d["events"] = []
        _save(d)
    return {"ok": True}


def check(force: bool = False) -> dict:
    """遍历启用规则，条件成立就写一条预警事件（同规则 30 分钟内不重复提醒）。"""
    now = time.time()
    new_events = []
    with LOCK:
        d = _load()
        for r in d["rules"]:
            if not r.get("enabled", True):
                continue
            snap = _snapshot(r["symbol"])
            if not snap:
                continue
            r["price_now"] = round(snap["price"], 3)
            r["chg_now"] = round(snap["chg"], 4)
            text = _fired(r, snap)
            if not text:
                continue
            last = r.get("last_ts") or 0
            if not force and (now - float(last)) < 1800:
                continue
            r["last_ts"] = now
            r["last_fired"] = datetime.now().isoformat(timespec="seconds")
            r["last_text"] = text
            r["last_price"] = round(snap["price"], 3)
            ev = {"id": f"{int(now * 1000)}-{r['id']}", "ts": r["last_fired"],
                  "rule_id": r["id"], "symbol": r["symbol"], "name": r.get("name"),
                  "kind": r["kind"], "kind_label": KINDS.get(r["kind"], r["kind"]),
                  "text": text, "price": round(snap["price"], 3),
                  "chg": round(snap["chg"], 4), "note": r.get("note", ""),
                  "data_date": snap["date"], "read": False}
            d["events"].append(ev)
            new_events.append(ev)
        d["checked"] = datetime.now().isoformat(timespec="seconds")
        _save(d)
    return {"ok": True, "new": new_events, "count": len(new_events), "state": state()}
