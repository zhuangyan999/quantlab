"""交易笔记：给模拟盘/复盘留一手记录（日期 + 标签 + 正文），落 data/journal.json。"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import date as _date
from datetime import datetime

from ..config import DATA_DIR

FILE = DATA_DIR / "journal.json"
LOCK = threading.Lock()
MAX_NOTES = 500
TAGS = ["纪律", "情绪", "失误", "心得", "计划"]


def _load() -> list[dict]:
    try:
        rows = json.loads(FILE.read_text(encoding="utf-8"))
        return [r for r in rows if isinstance(r, dict) and r.get("text")]
    except Exception:  # noqa: BLE001
        return []


def _save(rows: list[dict]) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        FILE.write_text(json.dumps(rows[-MAX_NOTES:], ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def state() -> dict:
    with LOCK:
        rows = _load()
    counts = {t: 0 for t in TAGS}
    for r in rows:
        for t in (r.get("tags") or []):
            if t in counts:
                counts[t] += 1
    rows = sorted(rows, key=lambda r: (str(r.get("date") or ""), str(r.get("ts") or "")), reverse=True)
    return {"notes": rows, "tags": TAGS, "counts": counts, "total": len(rows)}


def add(text: str, date: str | None = None, tags: list[str] | None = None) -> dict:
    body = str(text or "").strip()
    if not body:
        return {"error": "先写点内容"}
    if len(body) > 2000:
        body = body[:2000]
    day = str(date or datetime.now().strftime("%Y-%m-%d"))[:10]
    clean_tags = [t for t in dict.fromkeys(tags or []) if t in TAGS]
    note = {"id": uuid.uuid4().hex[:10], "date": day, "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "tags": clean_tags, "text": body}
    with LOCK:
        rows = _load()
        rows.append(note)
        _save(rows)
    return {"ok": True, "note": note}


def remove(note_id: str) -> dict:
    with LOCK:
        rows = _load()
        keep = [r for r in rows if str(r.get("id")) != str(note_id)]
        if len(keep) == len(rows):
            return {"error": "没有这条笔记"}
        _save(keep)
    return {"ok": True, "removed": note_id}


def filter_notes(tag: str | None = None, q: str | None = None) -> list[dict]:
    """按标签 / 关键词过滤笔记（关键词匹配正文与标签）。"""
    rows = state()["notes"]
    if tag:
        rows = [r for r in rows if tag in (r.get("tags") or [])]
    kw = str(q or "").strip().lower()
    if kw:
        rows = [r for r in rows if kw in str(r.get("text") or "").lower() or kw in " ".join(r.get("tags") or []).lower()]
    return rows


def to_markdown(tag: str | None = None, q: str | None = None) -> str:
    """把笔记导出成 Markdown（按日期分组，带标签与时间）。"""
    rows = filter_notes(tag, q)
    lines = ["# QuantLab 交易笔记", ""]
    scope = []
    if tag:
        scope.append(f"标签 {tag}")
    if q:
        scope.append(f"关键词「{q}」")
    if scope:
        lines += [f"> 筛选：{' · '.join(scope)} · {len(rows)} 条", ""]
    cur = None
    for r in reversed(rows):
        d = r.get("date") or ""
        if d != cur:
            cur = d
            lines += ["", f"## {d}", ""]
        tags = "".join(f"`#{t}` " for t in (r.get("tags") or []))
        lines.append(f"- **{(r.get('ts') or '')[11:16]}** {tags}{r.get('text')}")
    if not rows:
        lines.append("（没有符合条件的笔记）")
    lines += ["", "---", "示例数据 · 非真实收入，不构成投资建议。", ""]
    return "\n".join(lines)


def today_default() -> str:
    return _date.today().strftime("%Y-%m-%d")
