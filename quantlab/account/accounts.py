"""多账户：纸面账户的新建 / 切换 / 删除与并排对比。

- 默认账户（main）沿用 runs/paper_account.json，其余账户存 runs/paper_accounts/<id>.json；
- 账户清单（名称 / 初始资金 / 每日权益序列）在 data/paper_accounts.json。
"""
from __future__ import annotations

import json
import threading
from datetime import datetime

from ..config import DATA_DIR, RUNS_DIR, SimConfig

DEFAULT_ID = "main"
DEFAULT_NAME = "主账户"
META_FILE = DATA_DIR / "paper_accounts.json"
ACCOUNT_DIR = RUNS_DIR / "paper_accounts"
LOCK = threading.Lock()
MAX_POINTS = 120


def state_path(aid: str):
    if aid == DEFAULT_ID:
        return RUNS_DIR / "paper_account.json"
    ACCOUNT_DIR.mkdir(parents=True, exist_ok=True)
    return ACCOUNT_DIR / f"{aid}.json"


def _load_meta() -> dict:
    try:
        d = json.loads(META_FILE.read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("items"), list):
            return d
    except Exception:  # noqa: BLE001
        pass
    return {"active": DEFAULT_ID, "items": []}


def _save_meta(meta: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    META_FILE.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def _history_series() -> list[dict]:
    """配置里的权益快照只有一份，多账户之前它记的就是主账户 —— 迁移时把这段历史灌进主账户的序列。"""
    try:
        rows = json.loads((DATA_DIR / "equity_history.json").read_text(encoding="utf-8"))
        out = [{"date": str(r.get("date"))[:10], "equity": round(float(r.get("equity") or 0), 2)}
               for r in rows if isinstance(r, dict) and r.get("date")]
        return out[-MAX_POINTS:]
    except Exception:  # noqa: BLE001
        return []


def _ensure_locked() -> dict:
    meta = _load_meta()
    changed = False
    if not any(it.get("id") == DEFAULT_ID for it in meta["items"]):
        meta["items"].insert(0, {"id": DEFAULT_ID, "name": DEFAULT_NAME,
                                 "initial": SimConfig().init_cash,
                                 "created": "2026-11-06", "series": []})
        changed = True
    main_item = next((it for it in meta["items"] if it.get("id") == DEFAULT_ID), None)
    if main_item is not None:
        series = list(main_item.get("series") or [])
        have = {r.get("date") for r in series}
        added = [r for r in _history_series() if r.get("date") not in have]
        if added:
            series = sorted(series + added, key=lambda r: str(r.get("date") or ""))[-MAX_POINTS:]
            main_item["series"] = series
            changed = True
    ids = {it.get("id") for it in meta["items"]}
    if meta.get("active") not in ids:
        meta["active"] = DEFAULT_ID
        changed = True
    if changed or not META_FILE.exists():
        _save_meta(meta)
    return meta


def ensure() -> dict:
    with LOCK:
        return _ensure_locked()


def initial_of(aid: str) -> float:
    for it in ensure()["items"]:
        if it.get("id") == aid:
            return float(it.get("initial") or SimConfig().init_cash)
    return float(SimConfig().init_cash)


def name_of(aid: str) -> str:
    for it in ensure()["items"]:
        if it.get("id") == aid:
            return str(it.get("name") or aid)
    return aid


def exists(aid: str) -> bool:
    return any(it.get("id") == aid for it in ensure()["items"])


def set_active(aid: str) -> bool:
    with LOCK:
        meta = _ensure_locked()
        if not any(it.get("id") == aid for it in meta["items"]):
            return False
        meta["active"] = aid
        _save_meta(meta)
        return True


def create(name: str, initial: float = 0.0) -> dict:
    name = (name or "").strip()[:24] or "新账户"
    try:
        initial = float(initial or 0)
    except (TypeError, ValueError):
        initial = 0.0
    if initial <= 0:
        initial = float(SimConfig().init_cash)
    with LOCK:
        meta = _ensure_locked()
        ids = {it.get("id") for it in meta["items"]}
        n = 1
        while f"a{n}" in ids:
            n += 1
        item = {"id": f"a{n}", "name": name, "initial": round(initial, 2),
                "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "series": []}
        meta["items"].append(item)
        _save_meta(meta)
        return item


def rename(aid: str, name: str) -> dict:
    name = (name or "").strip()[:24]
    if not name:
        return {"ok": False, "error": "名称不能为空"}
    with LOCK:
        meta = _ensure_locked()
        for it in meta["items"]:
            if it.get("id") == aid:
                it["name"] = name
                _save_meta(meta)
                return {"ok": True, "item": it}
        return {"ok": False, "error": "账户不存在"}


def remove(aid: str) -> dict:
    if aid == DEFAULT_ID:
        return {"ok": False, "error": "默认账户不可删除"}
    with LOCK:
        meta = _ensure_locked()
        if meta.get("active") == aid:
            return {"ok": False, "error": "正在使用的账户不能删，先切到别的账户"}
        before = len(meta["items"])
        meta["items"] = [it for it in meta["items"] if it.get("id") != aid]
        if len(meta["items"]) == before:
            return {"ok": False, "error": "账户不存在"}
        _save_meta(meta)
    p = state_path(aid)
    try:
        if p.exists():
            p.unlink()
    except OSError:
        pass
    return {"ok": True, "removed": aid}


def set_date(aid: str, day: str) -> None:
    with LOCK:
        meta = _ensure_locked()
        for it in meta["items"]:
            if it.get("id") == aid:
                it["date"] = str(day)[:10]
                _save_meta(meta)
                return


def date_of(aid: str) -> str | None:
    for it in ensure()["items"]:
        if it.get("id") == aid:
            return it.get("date")
    return None


def load_state(aid: str) -> dict | None:
    p = state_path(aid)
    try:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    return None


def save_state(aid: str, state: dict) -> None:
    p = state_path(aid)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def clone_state(src_state: dict, initial: float, prices: dict[str, float]) -> dict:
    """把源账户的持仓按「占权益比例」缩放到新本金上，返回一个新账户的 state（走真实下单，费用照算）。"""
    from ..data.universe import BY_SYMBOL
    from ..market.orders import Side
    from .portfolio import Account

    src = Account(SimConfig(init_cash=initial))
    src.load_state(src_state or {})
    src.mark(prices)
    eq = float(src.equity()) or 0.0
    out = Account(SimConfig(init_cash=initial))
    out.mark(prices)
    if eq <= 0:
        return out.to_state()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    scale = float(initial) / eq
    for p in list(src.positions.values()):
        if abs(p.qty) < 1e-9:
            continue
        px = float(prices.get(p.symbol) or 0)
        if px <= 0:
            continue
        inst = BY_SYMBOL.get(p.symbol)
        lot = int(inst.lot) if inst and getattr(inst, "lot", 0) else 100
        lots = int(round(abs(p.qty) * scale / lot))
        if lots <= 0:
            continue
        try:
            out.order(p.symbol, Side.BUY if p.qty > 0 else Side.SELL, lots * lot, px, ts, tag="clone")
        except Exception:  # noqa: BLE001
            continue
    return out.to_state()


def record_point(aid: str, date: str, equity: float) -> None:
    day = str(date)[:10]
    with LOCK:
        meta = _ensure_locked()
        for it in meta["items"]:
            if it.get("id") == aid:
                series = [r for r in (it.get("series") or []) if r.get("date") != day]
                series.append({"date": day, "equity": round(float(equity), 2)})
                series.sort(key=lambda r: str(r.get("date") or ""))
                it["series"] = series[-MAX_POINTS:]
                _save_meta(meta)
                return


def summary_rows(prices: dict[str, float]) -> list[dict]:
    """每个账户按最新价重算一遍，得到可并排对比的一行。"""
    from .portfolio import Account

    meta = ensure()
    rows: list[dict] = []
    for it in meta["items"]:
        aid = str(it.get("id"))
        initial = float(it.get("initial") or SimConfig().init_cash)
        acc = Account(SimConfig(init_cash=initial))
        st = load_state(aid)
        if st:
            try:
                acc.load_state(st)
            except Exception:  # noqa: BLE001
                pass
        try:
            acc.mark(prices)
        except Exception:  # noqa: BLE001
            pass
        s = acc.summary()
        eq = float(s.get("equity") or 0)
        rows.append({
            "id": aid, "name": str(it.get("name") or aid),
            "initial": round(initial, 2), "created": str(it.get("created") or ""),
            "active": aid == meta.get("active"),
            "equity": round(eq, 2),
            "ret": round(eq / initial - 1, 4) if initial > 0 else 0.0,
            "pnl": round(eq - initial, 2),
            "positions": int(s.get("positions") or 0),
            "cash": round(float(s.get("cash") or 0), 2),
            "leverage": float(s.get("leverage") or 0),
            "fills": len(acc.fill_history or []),
            "series": [r for r in (it.get("series") or [])][-60:],
        })
    return rows
