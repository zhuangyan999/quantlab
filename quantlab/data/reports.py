"""每日盘后报告：把账户、回测、数据状态、组合与预警汇总成一份 Markdown 归档。"""
from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from ..config import DATA_DIR

REPORTS_DIR = DATA_DIR.parent / "reports"
LOCK = threading.Lock()


def _pct(v) -> str:
    try:
        return f"{float(v) * 100:+.2f}%"
    except (TypeError, ValueError):
        return "—"


def build(app, as_of: str | None = None) -> dict:
    """汇总当日盘后要点，返回 {"md","name","date","sections"}。"""
    day = as_of or datetime.now().strftime("%Y-%m-%d")
    lines: list[str] = [f"# QuantLab 每日盘后报告 · {day}", ""]
    sections = []

    try:
        acc = app.account.summary()
        eq = float(acc.get("equity") or 0)
        lines += ["## 一、模拟账户", "",
                  f"- 总资产：{eq:,.2f} 元（现金 {float(acc.get('cash') or 0):,.2f}，持仓市值 {float(acc.get('long_mv') or 0):,.2f}）",
                  f"- 杠杆：{(float(acc.get('gross') or 0) / eq if eq else 0.0):.2f}x，持仓 {acc.get('positions') or 0} 只"]
        sections.append("账户")
    except Exception as exc:  # noqa: BLE001
        lines += ["## 一、模拟账户", "", f"- 读取失败：{exc}"]
    lines.append("")

    bt = getattr(app, "last_backtest", None)
    lines += ["## 二、回测概览", ""]
    if bt and bt.get("metrics"):
        m = bt["metrics"]
        lines += [f"- 策略：{bt.get('name') or bt.get('strategy') or '—'}（{m.get('start')} → {m.get('end')}，{m.get('days')} 个交易日）",
                  f"- 总收益 {_pct(m.get('total_return'))} · 年化 {_pct(m.get('cagr'))} · 夏普 {float(m.get('sharpe') or 0):.2f} · 最大回撤 {_pct(m.get('max_drawdown'))}",
                  f"- 成交 {int(m.get('trades') or 0)} 笔 · 费用 {float(m.get('fees') or 0):,.0f} 元"]
        sections.append("回测")
    else:
        lines.append("- 今天还没有回测记录。")
    lines.append("")

    pf = getattr(app, "last_portfolio", None)
    lines += ["## 三、组合回测", ""]
    if pf and pf.get("members"):
        pm = (pf.get("portfolio") or {}).get("metrics") or {}
        lines += [f"- 成员 {len(pf['members'])} 个 · 权重方案 {pf.get('mode')}",
                  f"- 组合总收益 {_pct(pm.get('total_return'))} · 夏普 {float(pm.get('sharpe') or 0):.2f} · 最大回撤 {_pct(pm.get('max_drawdown'))}"]
        sections.append("组合")
    else:
        lines.append("- 还没有组合回测结果。")
    lines.append("")

    try:
        from ..market import alerts as alerts_mod
        st = alerts_mod.state()
        rules = st.get("rules") or []
        evs = [e for e in (st.get("events") or []) if str(e.get("ts", ""))[:10] == day]
        lines += ["## 四、条件预警", "",
                  f"- 启用规则 {sum(1 for r in rules if r.get('enabled'))} / {len(rules)} 条，今日触发 {len(evs)} 条"]
        for e in evs[:8]:
            lines.append(f"  - {e.get('ts', '')[11:16]} {e.get('name') or e.get('symbol')} {e.get('kind_label')} {e.get('text')}")
        sections.append("预警")
    except Exception as exc:  # noqa: BLE001
        lines += ["## 四、条件预警", "", f"- 读取失败：{exc}"]
    lines.append("")

    try:
        from . import quality
        q = quality.analyse()
        lines += ["## 五、数据状态", "",
                  f"- 数据评分 {q.get('score')}（{q.get('grade')}），最新交易日 {q.get('as_of')}",
                  f"- 问题标的 {q.get('issues_total', 0)} 条：落后 {q.get('stale') or 0} / 缺口 {q.get('gaps') or 0} / 异动 {q.get('jumps') or 0}"]
        sections.append("数据")
    except Exception as exc:  # noqa: BLE001
        lines += ["## 五、数据状态", "", f"- 读取失败：{exc}"]
    lines.append("")

    try:
        from ..data import quality as _q  # noqa: F401
        a = app.account
        a.mark(app.prices)
        gross = float(a.gross() or 0)
        rows = []
        for p_ in a.positions_list():
            mv = abs(float(p_.get("mv") or 0))
            rows.append((p_.get("symbol", ""), mv / gross if gross > 0 else 0.0))
        rows.sort(key=lambda x: -x[1])
        if rows:
            bym = app.names or {}
            top = "、".join(f"{bym.get(sy, sy)} {w * 100:.0f}%" for sy, w in rows[:3])
            hhi = sum(w * w for _, w in rows)
            lines += ["## 六、持仓风险", "",
                      f"- 第一大持仓占比 {rows[0][1] * 100:.1f}% · 前三大 {sum(w for _, w in rows[:3]) * 100:.1f}% · 集中度 HHI {hhi:.3f}",
                      f"- 仓位分布：{top}"]
            if rows[0][1] > 0.4:
                lines.append(f"- ⚠ 单票集中度偏高（{rows[0][1] * 100:.0f}% > 40%），注意分散")
            if float(a.summary().get("leverage") or 0) > 2.0:
                lines.append(f"- ⚠ 杠杆 {float(a.summary().get('leverage')):.2f}x 超过 2x")
        else:
            lines += ["## 六、持仓风险", "", "- 当前空仓"]
        sections.append("风险")
    except Exception as exc:  # noqa: BLE001
        lines += ["## 六、持仓风险", "", f"- 读取失败：{exc}"]
    lines.append("")

    lines += ["## 七、自动跟单与筛选规则", ""]
    try:
        from ..account import autopilot
        c = autopilot.state().get("config") or {}
        runs = [r for r in autopilot.state().get("runs") or [] if str(r.get("ts", ""))[:10] == day]
        last = autopilot.state().get("last")
        lines.append(f"- 自动跟单：{'已开启' if c.get('enabled') else '关闭'} · 取前 {c.get('top')} 只 · 目标杠杆 {c.get('leverage')} · 今日运行 {len(runs)} 次")
        if runs:
            for r in runs[:4]:
                picks = "、".join(str(x.get("name") or x.get("symbol")) for x in (r.get("picks") or [])[:5])
                lines.append(f"  - {str(r.get('ts', ''))[11:16]} {r.get('trigger')} · 成交 {r.get('filled')} 笔 · 运行后权益 {float(r.get('equity_after') or 0):,.0f} 元 · 入选 {picks}")
        elif last:
            lines.append(f"  - 最近一次：{last.get('ts')}（不是今天）")
        else:
            lines.append("  - 还没有运行过")
        sections.append("跟单")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"- 自动跟单读取失败：{exc}")
    try:
        from ..market import screen_rules
        st = screen_rules.state()
        evs = [e for e in st.get("events") or [] if str(e.get("ts", ""))[:10] == day]
        lines.append(f"- 筛选规则：{st.get('total', 0)} 条 · 今日命中 {len(evs)} 次")
        for e in evs[:4]:
            lines.append(f"  - {str(e.get('ts', ''))[11:16]} {e.get('rule')} 命中 {e.get('matched')} 只：{'、'.join(e.get('names') or [])}")
        sections.append("规则")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"- 筛选规则读取失败：{exc}")
    lines.append("")

    lines += ["---", "",
              "> 说明：本报告中的收益、回撤等数字均为回测/模拟结果，不代表真实收入。",
              f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"]
    md = "\n".join(lines)
    return {"md": md, "date": day, "sections": sections,
            "name": f"report_{day}.md"}


def save(md: str, day: str) -> str:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    p = REPORTS_DIR / f"report_{day}.md"
    with LOCK:
        p.write_text(md, encoding="utf-8")
    return p.name


def list_reports(limit: int = 30) -> list[dict]:
    if not REPORTS_DIR.exists():
        return []
    files = sorted(REPORTS_DIR.glob("report_*.md"), key=lambda f: f.stat().st_mtime, reverse=True)
    out = []
    for f in files[:limit]:
        out.append({"name": f.name, "date": f.stem.replace("report_", ""),
                    "size": f.stat().st_size,
                    "mtime": datetime.fromtimestamp(f.stat().st_mtime).strftime("%m-%d %H:%M")})
    return out


def read(name: str) -> dict:
    p = (REPORTS_DIR / name).resolve()
    if not str(p).startswith(str(REPORTS_DIR.resolve())) or not p.is_file():
        return {"error": "没有这份报告"}
    return {"name": p.name, "md": p.read_text(encoding="utf-8")}


def auto_tick(app, now=None, hour: int = 16, minute: int = 35) -> str | None:
    """盘后自动出报告：过了收盘时间且当天还没归档就生成一份，返回文件名或 None。"""
    t = now or datetime.now()
    if (t.hour, t.minute) < (hour, minute):
        return None
    day = t.strftime("%Y-%m-%d")
    with LOCK:
        if (REPORTS_DIR / f"report_{day}.md").exists():
            return None
    rep = build(app, day)
    return save(rep["md"], day)


def to_html(md: str, title: str = "QuantLab 每日盘后报告") -> str:
    """把 Markdown 报告转成单文件 HTML（标题 / 小节 / 列表 / 引用）。"""
    import html as _html
    import re as _re
    out, in_list = [], False
    for line in md.splitlines():
        esc = _html.escape(line)
        if line.startswith("# "):
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(f"<h1>{esc[2:]}</h1>")
        elif line.startswith("## "):
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(f"<h2>{esc[3:]}</h2>")
        elif line.startswith("  - ") or line.startswith("- "):
            if not in_list:
                out.append("<ul>"); in_list = True
            body = _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc.lstrip()[2:])
            out.append(f"<li>{body}</li>")
        elif line.startswith(">"):
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(f'<p class="q">{esc.lstrip("&gt; ").strip()}</p>')
        elif line.strip() in ("", "---"):
            if in_list:
                out.append("</ul>"); in_list = False
        else:
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(f"<p>{esc}</p>")
    if in_list:
        out.append("</ul>")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{_html.escape(title)}</title>
<style>
body{{margin:0;background:#05080f;color:#c7d8ea;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:860px;margin:0 auto;padding:34px 26px 60px}}
h1{{font-size:22px;color:#eaf4ff;margin:0 0 12px}}
h2{{font-size:15px;color:#6ad3ff;margin:24px 0 8px;border-bottom:1px solid #16222f;padding-bottom:6px}}
ul{{margin:6px 0 0;padding-left:20px}} li{{margin:5px 0;line-height:1.8;font-size:13.5px}}
p{{font-size:13px;line-height:1.8}} .q{{color:#e8c97a;font-size:12.5px}}
</style></head><body><div class="wrap">{''.join(out)}</div></body></html>"""
