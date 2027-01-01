"""自选筛选规则：把「组合条件筛选」的条件存成规则，按需/定时扫描，命中就记一条提醒事件。

落 data/screen_rules.json；不依赖外部调度，由 server 的预警线程每分钟顺带 check 一次（有规则时才跑）。
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime

from ..config import DATA_DIR
from . import screener

FILE = DATA_DIR / "screen_rules.json"
LOCK = threading.Lock()
MAX_RULES = 30
MAX_EVENTS = 120


def _load() -> dict:
    try:
        d = json.loads(FILE.read_text(encoding="utf-8"))
        return {"rules": d.get("rules") or [], "events": d.get("events") or []}
    except Exception:  # noqa: BLE001
        return {"rules": [], "events": []}


def _save(d: dict) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        d["rules"] = d.get("rules", [])[-MAX_RULES:]
        d["events"] = d.get("events", [])[-MAX_EVENTS:]
        FILE.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def state() -> dict:
    with LOCK:
        d = _load()
    return {"rules": d["rules"], "events": list(reversed(d["events"])), "total": len(d["rules"])}


def add(name: str, filters: list[dict], markets=None, top: int = 10) -> dict:
    clean = []
    for f in filters or []:
        k = str(f.get("key") or "")
        op = str(f.get("op") or "gte")
        if k not in screener.FIELDS or op not in screener.OPS:
            continue
        try:
            v = float(f.get("value"))
        except (TypeError, ValueError):
            continue
        clean.append({"key": k, "op": op, "value": v})
    if not clean:
        return {"error": "没有有效的筛选条件"}
    rule = {
        "id": uuid.uuid4().hex[:8], "name": (str(name or "").strip() or "未命名规则")[:30],
        "filters": clean, "markets": markets or None, "top": max(1, min(50, int(top or 10))),
        "enabled": True, "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "last": None,
    }
    with LOCK:
        d = _load()
        d["rules"].append(rule)
        _save(d)
    return {"ok": True, "rule": rule}


def remove(rule_id: str) -> dict:
    with LOCK:
        d = _load()
        keep = [r for r in d["rules"] if str(r.get("id")) != str(rule_id)]
        if len(keep) == len(d["rules"]):
            return {"error": "没有这条规则"}
        d["rules"] = keep
        _save(d)
    return {"ok": True}


def toggle(rule_id: str) -> dict:
    with LOCK:
        d = _load()
        hit = False
        for r in d["rules"]:
            if str(r.get("id")) == str(rule_id):
                r["enabled"] = not bool(r.get("enabled", True))
                hit = True
        if not hit:
            return {"error": "没有这条规则"}
        _save(d)
    return {"ok": True}


def check(force: bool = False) -> dict:
    """对全部启用的规则跑一遍筛选；命中（且标的集合与上次不同）就记一条事件。"""
    with LOCK:
        d = _load()
    checked, events = 0, []
    for r in d["rules"]:
        if not r.get("enabled", True):
            continue
        try:
            res = screener.screen(r["filters"], r.get("markets"), r.get("top") or 10)
        except Exception as exc:  # noqa: BLE001
            r["last"] = {"ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "error": str(exc)[:120]}
            continue
        if res.get("error"):
            r["last"] = {"ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "error": res["error"]}
            continue
        syms = [x["symbol"] for x in res.get("rows") or []]
        names = [x["name"] for x in res.get("rows") or []]
        prev = (r.get("last") or {}).get("symbols") or []
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        r["last"] = {"ts": ts, "matched": res.get("matched", 0), "symbols": syms, "names": names,
                     "top": [{"symbol": x["symbol"], "name": x["name"]} for x in (res.get("rows") or [])[:5]]}
        checked += 1
        if syms and (syms != prev or force):
            ev = {"ts": ts, "rule": r.get("name"), "rule_id": r.get("id"), "matched": res.get("matched", 0),
                  "symbols": syms[:8], "names": names[:8]}
            events.append(ev)
            d["events"].append(ev)
    with LOCK:
        d2 = _load()
        # 合并：把本轮更新后的 last 写回（_load 时另一个线程可能已改）
        by_id = {r["id"]: r for r in d["rules"]}
        for r in d2["rules"]:
            if r["id"] in by_id:
                r["last"] = by_id[r["id"]].get("last")
        for ev in events:
            d2["events"].append(ev)
        _save(d2)
    return {"ok": True, "checked": checked, "events": len(events), "state": state()}
