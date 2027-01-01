"""数据导出中心：把平台里的真实数据（持仓 / 成交 / 权益 / 跟单 / 预警 / 质检 / 回测历史）导成 CSV、JSON 或 zip 打包。

纯标准库（csv / json / zipfile / io），CSV 带 UTF-8 BOM（Excel 双击不乱码），字段用中文表头。
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

from ..config import DATA_DIR, RUNS_DIR

BOM = "\ufeff"


def _json_file(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def datasets(app) -> list[dict]:
    """每个数据集：{id, name, desc, columns, rows}。"""
    out: list[dict] = []

    acc = app.account
    try:
        acc.mark(app.prices)
    except Exception:  # noqa: BLE001
        pass
    summary = acc.summary()
    pos_rows = []
    for p in acc.positions_list() if hasattr(acc, "positions_list") else []:
        pos_rows.append({"代码": p.get("symbol"), "名称": p.get("name"), "方向": p.get("side"),
                         "数量": p.get("qty"), "可卖": p.get("sellable"), "成本": p.get("avg_cost"),
                         "现价": p.get("last"), "市值": p.get("mv"), "浮动盈亏": p.get("unrealized")})
    out.append({"id": "positions", "name": "持仓与账户", "desc": "模拟账户摘要 + 当前持仓",
                "columns": ["代码", "名称", "方向", "数量", "可卖", "成本", "现价", "市值", "浮动盈亏"],
                "rows": pos_rows, "summary": summary})

    fills = []
    for f in (getattr(acc, "fill_history", None) or []):
        if isinstance(f, dict):
            fills.append({"时间": f.get("ts") or f.get("time"), "代码": f.get("symbol"),
                          "方向": f.get("side"), "数量": f.get("qty"), "价格": f.get("price"),
                          "费用": f.get("fee"), "备注": f.get("tag")})
    out.append({"id": "fills", "name": "成交记录", "desc": "模拟账户全部成交明细",
                "columns": ["时间", "代码", "方向", "数量", "价格", "费用", "备注"], "rows": fills})

    eq = _json_file(DATA_DIR / "equity_history.json", [])
    out.append({"id": "equity", "name": "权益快照", "desc": "逐日权益（复盘日历数据）",
                "columns": ["date", "equity", "cash", "leverage", "positions", "pnl", "pnl_pct", "source"],
                "rows": eq if isinstance(eq, list) else []})

    ap = _json_file(DATA_DIR / "autopilot.json", {})
    ap_rows = []
    for r in (ap.get("runs") or []):
        ap_rows.append({"时间": r.get("ts"), "触发": r.get("trigger"), "取前": r.get("top"),
                        "杠杆": r.get("leverage"), "成交笔数": r.get("filled"),
                        "买入额": r.get("buy_notional"), "卖出额": r.get("sell_notional"),
                        "运行后权益": r.get("equity_after"),
                        "入选": "、".join(f"{p.get('name') or p.get('symbol')}" for p in (r.get("picks") or [])),
                        "拒单": "；".join(r.get("errors") or [])})
    out.append({"id": "autopilot", "name": "自动跟单运行记录", "desc": "每次跟单的选股、成交与权益",
                "columns": ["时间", "触发", "取前", "杠杆", "成交笔数", "买入额", "卖出额", "运行后权益", "入选", "拒单"],
                "rows": ap_rows})

    al = _json_file(DATA_DIR / "alerts.json", {})
    al_rows = []
    for e in (al.get("events") or []):
        al_rows.append({"时间": e.get("ts"), "标的": e.get("name") or e.get("symbol"),
                        "条件": e.get("kind_label"), "说明": e.get("text"),
                        "触发价": e.get("price"), "备注": e.get("note")})
    out.append({"id": "alerts", "name": "预警触发历史", "desc": "条件预警的历史事件",
                "columns": ["时间", "标的", "条件", "说明", "触发价", "备注"], "rows": al_rows})

    q = _json_file(DATA_DIR / "quality_latest.json", {})
    q_rows = []
    for it in (q.get("issues") or []):
        q_rows.append({"代码": it.get("symbol"), "名称": it.get("name"), "市场": it.get("market"),
                       "问题": "；".join(it.get("issues") or []) if isinstance(it.get("issues"), list) else it.get("issue"),
                       "覆盖度": it.get("coverage")})
    out.append({"id": "quality", "name": "数据质检问题标的", "desc": f"最新质检 {q.get('as_of') or '—'} · 评分 {q.get('score') or '—'}",
                "columns": ["代码", "名称", "市场", "问题", "覆盖度"], "rows": q_rows,
                "summary": {k: q.get(k) for k in ("score", "grade", "as_of", "issues_total")}})

    runs = []
    files = sorted(RUNS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]
    for f in files:
        d = _json_file(f, {})
        m = d.get("metrics") or {}
        runs.append({"文件": f.name, "策略": d.get("name") or d.get("strategy"),
                     "总收益": m.get("total_return"), "夏普": m.get("sharpe"),
                     "最大回撤": m.get("max_drawdown"), "区间起": m.get("start"), "区间止": m.get("end"),
                     "成交笔数": m.get("trades"), "费用": m.get("fees")})
    out.append({"id": "runs", "name": "回测历史（最近 40 份）", "desc": "回测 / 组合结果的关键指标",
                "columns": ["文件", "策略", "总收益", "夏普", "最大回撤", "区间起", "区间止", "成交笔数", "费用"],
                "rows": runs})
    return out


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) < 1e15 else str(v)
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def to_csv(columns: list[str], rows: list[dict]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)
    w.writerow(columns)
    for r in rows:
        w.writerow([_cell(r.get(c)) for c in columns])
    return (BOM + buf.getvalue()).encode("utf-8")


def to_json(rows) -> bytes:
    return json.dumps(rows, ensure_ascii=False, indent=1, default=str).encode("utf-8")


def meta(app) -> dict:
    items = []
    for ds in datasets(app):
        items.append({"id": ds["id"], "name": ds["name"], "desc": ds.get("desc", ""),
                      "count": len(ds["rows"]), "columns": len(ds["columns"]),
                      "csv": f"/api/export/{ds['id']}.csv", "json": f"/api/export/{ds['id']}.json",
                      "summary": ds.get("summary")})
    return {"datasets": items, "zip": "/api/export/all.zip",
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "note": "导出内容均为本机模拟/回测数据（示例数据 · 非真实收入）"}


def build_file(app, ds_id: str, fmt: str) -> tuple[bytes, str] | None:
    ds = next((d for d in datasets(app) if d["id"] == ds_id), None)
    if not ds:
        return None
    stem = f"quantlab_{ds_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if fmt == "csv":
        return to_csv(ds["columns"], ds["rows"]), stem + ".csv"
    return to_json(ds["rows"]), stem + ".json"


def build_zip(app) -> tuple[bytes, str]:
    buf = io.BytesIO()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        readme = ["QuantLab 数据导出包", f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                  "说明：全部为本机模拟/回测数据（示例数据 · 非真实收入），CSV 带 UTF-8 BOM，Excel 可直接打开。", ""]
        for ds in datasets(app):
            z.writestr(f"{ds['id']}.csv", to_csv(ds["columns"], ds["rows"]))
            z.writestr(f"{ds['id']}.json", to_json({"name": ds["name"], "desc": ds.get("desc", ""),
                                                   "summary": ds.get("summary"), "rows": ds["rows"]}))
            readme.append(f"- {ds['id']}.csv / {ds['id']}.json · {ds['name']} · {len(ds['rows'])} 行")
        z.writestr("README.txt", "\n".join(readme).encode("utf-8"))
    return buf.getvalue(), f"quantlab_export_{stamp}.zip"
