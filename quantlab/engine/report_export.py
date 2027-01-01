"""回测结果导出：把一次回测（指标 / 净值曲线 / 回撤 / 交易明细）拼成自包含 HTML 报告。"""
from __future__ import annotations

import html
from datetime import datetime

PCT_KEYS = ("total_return", "cagr", "max_drawdown", "win_rate")
NUM_KEYS = ("sharpe", "profit_factor", "trades", "fees", "final_equity", "turnover_x", "volatility")


def _pct(v) -> str:
    try:
        return f"{float(v) * 100:+.2f}%"
    except (TypeError, ValueError):
        return "—"


def _num(v, digits: int = 2) -> str:
    try:
        return f"{float(v):,.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _series(payload: dict) -> list[tuple[str, float]]:
    raw = payload.get("equity") or []
    out = []
    for r in raw:
        if isinstance(r, dict):
            d, v = r.get("date") or r.get("ts") or "", r.get("equity")
        else:
            d, v = (r[0], r[1]) if len(r) > 1 else ("", None)
        try:
            out.append((str(d)[:10], float(v)))
        except (TypeError, ValueError):
            continue
    return out


def _svg(series: list[tuple[str, float]], w: int = 900, h: int = 260, color: str = "#6ad3ff") -> str:
    if len(series) < 2:
        return '<div class="muted">没有净值序列</div>'
    step = max(1, len(series) // 420)
    pts = series[::step] + ([series[-1]] if (len(series) - 1) % step else [])
    ys = [v for _, v in pts]
    lo, hi = min(ys), max(ys)
    rng = (hi - lo) or 1.0
    n = len(pts)
    coords = []
    for i, (_, v) in enumerate(pts):
        x = 10 + (w - 20) * i / (n - 1)
        y = h - 26 - (h - 44) * (v - lo) / rng
        coords.append(f"{x:.1f},{y:.1f}")
    base_y = h - 26
    path = " ".join(coords)
    area = f"10,{base_y} " + path + f" {coords[-1].split(',')[0]},{base_y}"
    up = ys[-1] >= ys[0]
    c = color if up else "#ff5f6d"
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" preserveAspectRatio="none">'
            f'<polygon points="{area}" fill="{c}" opacity="0.10"/>'
            f'<polyline points="{path}" fill="none" stroke="{c}" stroke-width="1.6"/>'
            f'<text x="12" y="16" fill="#7b93ab" font-size="11">{html.escape(pts[0][0])} · {hi:,.0f}</text>'
            f'<text x="{w - 12}" y="16" text-anchor="end" fill="#7b93ab" font-size="11">'
            f'{html.escape(pts[-1][0])} · {ys[-1]:,.0f}</text>'
            f'<text x="12" y="{h - 6}" fill="#7b93ab" font-size="11">低 {lo:,.0f}</text></svg>')


def _dd_svg(series: list[tuple[str, float]], w: int = 900, h: int = 140) -> str:
    if len(series) < 2:
        return ""
    step = max(1, len(series) // 420)
    pts = series[::step] + ([series[-1]] if (len(series) - 1) % step else [])
    peak, dd = pts[0][1], []
    for _, v in pts:
        peak = max(peak, v)
        dd.append((v / peak - 1.0) if peak else 0.0)
    lo = min(dd) or -1e-6
    n = len(dd)
    coords = [f"{10 + (w - 20) * i / (n - 1):.1f},{18 + (h - 30) * (-v) / (-lo):.1f}" for i, v in enumerate(dd)]
    path = " ".join(coords)
    area = f"10,18 " + path + f" {coords[-1].split(',')[0]},18"
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" preserveAspectRatio="none">'
            f'<polygon points="{area}" fill="#ff5f6d" opacity="0.14"/>'
            f'<polyline points="{path}" fill="none" stroke="#ff5f6d" stroke-width="1.4"/>'
            f'<text x="12" y="{h - 6}" fill="#7b93ab" font-size="11">最大回撤 {lo * 100:.2f}%</text></svg>')


def build_backtest_html(payload: dict) -> str:
    m = payload.get("metrics") or {}
    params = payload.get("params") or {}
    name = payload.get("name") or payload.get("strategy") or "回测"
    series = _series(payload)
    trades = payload.get("trades") or []
    cost = payload.get("cost") or {}
    cards = [
        ("总收益", _pct(m.get("total_return"))),
        ("年化收益", _pct(m.get("cagr"))),
        ("夏普", _num(m.get("sharpe"))),
        ("最大回撤", _pct(m.get("max_drawdown"))),
        ("胜率", _pct(m.get("win_rate"))),
        ("盈亏比", _num(m.get("profit_factor"))),
        ("交易笔数", _num(m.get("trades"), 0)),
        ("费用合计", _num(m.get("fees"), 0)),
        ("期末权益", _num(m.get("final_equity"), 0)),
    ]
    card_html = "".join(
        f'<div class="card"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div></div>'
        for k, v in cards)
    row_html = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
                       for k, v in params.items() if not isinstance(v, (list, dict)))
    tr_rows = []
    for t in trades[:300]:
        if not isinstance(t, dict):
            continue
        tr_rows.append("<tr>" + "".join(
            f"<td>{html.escape(str(t.get(k, '')))}</td>"
            for k in ("date", "symbol", "side", "qty", "price", "amount", "fee", "pnl")) + "</tr>")
    tr_head = "".join(f"<th>{k}</th>" for k in ("日期", "标的", "方向", "数量", "价格", "金额", "费用", "盈亏"))
    span = f"{m.get('start') or (series[0][0] if series else '')} → {m.get('end') or (series[-1][0] if series else '')}"
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>QuantLab 回测报告 · {html.escape(str(name))}</title>
<style>
body{{margin:0;background:#05080f;color:#c7d8ea;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1040px;margin:0 auto;padding:32px 26px 56px}}
h1{{font-size:22px;margin:0 0 6px;color:#eaf4ff}}
h2{{font-size:15px;margin:26px 0 10px;color:#6ad3ff}}
.sub{{color:#7b93ab;font-size:12.5px}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:18px}}
.card{{background:#0b1520;border:1px solid #1d2c3c;border-radius:10px;padding:12px 14px}}
.card .k{{font-size:11.5px;color:#7b93ab}}
.card .v{{font-size:19px;color:#eaf4ff;margin-top:4px;font-variant-numeric:tabular-nums}}
.panel{{background:#0b1520;border:1px solid #1d2c3c;border-radius:10px;padding:12px 14px;margin-top:10px}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{padding:6px 8px;border-bottom:1px solid #16222f;text-align:left}}
th{{color:#7b93ab;font-weight:500}}
.note{{margin-top:26px;padding:12px 14px;border-radius:10px;background:#1a1206;border:1px solid #6b4d12;color:#e8c97a;font-size:12.5px}}
</style></head><body><div class="wrap">
<h1>QuantLab 回测报告 · {html.escape(str(name))}</h1>
<div class="sub">{html.escape(span)} · 生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
<div class="grid">{card_html}</div>
<h2>净值曲线</h2><div class="panel">{_svg(series)}</div>
<h2>回撤曲线</h2><div class="panel">{_dd_svg(series)}</div>
<h2>策略参数</h2><table>{row_html or '<tr><td>—</td><td>—</td></tr>'}</table>
<div class="sub" style="margin-top:8px">成本设置：佣金 {cost.get('commission') if cost.get('commission') is not None else '默认'} ·
印花税 {cost.get('stamp_duty') if cost.get('stamp_duty') is not None else '默认'} ·
滑点 {cost.get('slippage_bps') if cost.get('slippage_bps') is not None else '默认'} bps</div>
<h2>交易明细（前 300 笔）</h2><div class="panel" style="overflow:auto">
<table><thead><tr>{tr_head}</tr></thead><tbody>{''.join(tr_rows) or '<tr><td colspan="8">本次回测没有成交记录</td></tr>'}</tbody></table></div>
<div class="note">⚠️ 说明：本报告中的所有收益、回撤、夏普等数字均为历史回测/模拟结果，不代表真实收入，也不构成投资建议。</div>
</div></body></html>"""


def _multi_svg(lines: list[tuple[str, list, str]], w: int = 900, h: int = 280) -> str:
    """多条净值曲线：lines = [(label, [(date, nav)], color)]。"""
    lines = [(lab, pts, c) for lab, pts, c in lines if len(pts) >= 2]
    if not lines:
        return '<div class="muted">没有净值序列</div>'
    allv = [v for _, pts, _ in lines for _, v in pts]
    lo, hi = min(allv), max(allv)
    rng = (hi - lo) or 1.0
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" preserveAspectRatio="none">']
    for lab, pts, col in lines:
        step = max(1, len(pts) // 420)
        sel = pts[::step] + ([pts[-1]] if (len(pts) - 1) % step else [])
        n = len(sel)
        coords = [f"{10 + (w - 20) * i / (n - 1):.1f},{h - 26 - (h - 44) * (v - lo) / rng:.1f}"
                  for i, (_, v) in enumerate(sel)]
        out.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{col}" stroke-width="1.5" opacity="0.95"/>')
    out.append(f'<text x="12" y="16" fill="#7b93ab" font-size="11">{html.escape(lines[0][1][0][0])} · 高 {hi:.2f}</text>')
    out.append(f'<text x="12" y="{h - 6}" fill="#7b93ab" font-size="11">低 {lo:.2f}</text></svg>')
    legend = "".join(f'<span style="display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:11.5px;color:#9fb6cc">'
                     f'<i style="width:10px;height:3px;background:{c};display:inline-block"></i>{html.escape(lab)}</span>'
                     for lab, _, c in lines)
    return out[0] + "".join(out[1:]) + f'<div style="margin-top:6px">{legend}</div>'


def _nav(pts: list[dict]) -> list[tuple[str, float]]:
    out = []
    for r in pts or []:
        try:
            out.append((str(r.get("date"))[:10], float(r.get("nav"))))
        except (TypeError, ValueError):
            continue
    return out


def build_portfolio_html(payload: dict) -> str:
    pm = (payload.get("portfolio") or {}).get("metrics") or {}
    members = payload.get("members") or []
    weights = payload.get("weights") or {}
    colors = ["#6ad3ff", "#31d98b", "#ffb347", "#b48cff", "#ff5f6d", "#7de2d1"]
    lines = [("组合", _nav((payload.get("portfolio") or {}).get("equity")), "#6ad3ff")]
    if payload.get("benchmark"):
        lines.append(("等权基准", _nav(payload["benchmark"]), "#8ea3b8"))
    for i, m in enumerate(members):
        lines.append((m.get("label") or m.get("title") or f"成员{i + 1}", _nav(m.get("equity")),
                      colors[(i + 2) % len(colors)]))
    cards = [
        ("总收益", _pct(pm.get("total_return"))),
        ("年化收益", _pct(pm.get("cagr"))),
        ("夏普", _num(pm.get("sharpe"))),
        ("最大回撤", _pct(pm.get("max_drawdown"))),
        ("年化波动", _pct(pm.get("volatility"))),
        ("相对基准", _pct(pm.get("excess_return"))),
    ]
    card_html = "".join(f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in cards)
    w_rows = "".join(f"<tr><td>{html.escape(str(lab))}</td><td>{_pct(w)}</td></tr>" for lab, w in weights.items())
    c_rows = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(str(c.get("label"))), _pct(c.get("weight")), _pct(c.get("total_return")),
            _num(c.get("sharpe")), _pct(c.get("max_drawdown")), _pct(c.get("contribution")))
        for c in (payload.get("contribution") or []))
    corr = payload.get("correlation") or {}
    labels = corr.get("labels") or []
    matrix = corr.get("matrix") or []
    head = "".join(f"<th>{html.escape(str(x))}</th>" for x in labels)
    m_rows = "".join("<tr><td>{}</td>{}</tr>".format(
        html.escape(str(labels[i])),
        "".join(f"<td>{matrix[i][j]:.2f}</td>" for j in range(len(matrix[i]))))
        for i in range(len(matrix)))
    span = payload.get("span") or ["", ""]
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>QuantLab 组合回测报告</title>
<style>
body{{margin:0;background:#05080f;color:#c7d8ea;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1040px;margin:0 auto;padding:32px 26px 56px}}
h1{{font-size:22px;margin:0 0 6px;color:#eaf4ff}}
h2{{font-size:15px;margin:26px 0 10px;color:#6ad3ff}}
.sub{{color:#7b93ab;font-size:12.5px}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:18px}}
.card{{background:#0b1520;border:1px solid #1d2c3c;border-radius:10px;padding:12px 14px}}
.card .k{{font-size:11.5px;color:#7b93ab}}
.card .v{{font-size:19px;color:#eaf4ff;margin-top:4px;font-variant-numeric:tabular-nums}}
.panel{{background:#0b1520;border:1px solid #1d2c3c;border-radius:10px;padding:12px 14px;margin-top:10px}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{padding:6px 8px;border-bottom:1px solid #16222f;text-align:left}}
th{{color:#7b93ab;font-weight:500}}
.note{{margin-top:26px;padding:12px 14px;border-radius:10px;background:#1a1206;border:1px solid #6b4d12;color:#e8c97a;font-size:12.5px}}
</style></head><body><div class="wrap">
<h1>QuantLab 组合回测报告 · {len(members)} 个策略</h1>
<div class="sub">{html.escape(str(span[0]))} → {html.escape(str(span[1]))} · {payload.get('days', 0)} 个交易日 ·
权重方案 {html.escape(str(payload.get('mode')))} · 杠杆上限 {payload.get('leverage')} · 初始资金 {_num(payload.get('init_cash'), 0)} 元 ·
生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
<div class="grid">{card_html}</div>
<h2>净值曲线</h2><div class="panel">{_multi_svg(lines)}</div>
<h2>权重</h2><table>{w_rows}</table>
<h2>成员贡献</h2><div class="panel" style="overflow:auto"><table><thead><tr><th>成员</th><th>权重</th><th>单独收益</th><th>夏普</th><th>最大回撤</th><th>加权贡献</th></tr></thead><tbody>{c_rows}</tbody></table></div>
<h2>日收益相关性</h2><div class="panel" style="overflow:auto"><table><thead><tr><th></th>{head}</tr></thead><tbody>{m_rows}</tbody></table></div>
<div class="note">⚠️ 说明：本报告中的所有收益、回撤、夏普等数字均为历史回测/模拟结果，不代表真实收入，也不构成投资建议。</div>
</div></body></html>"""


def build_runs_html(items: list[dict]) -> str:
    """把回测历史（最近 N 份）导出成一页 HTML 对比报告：指标表 + 总收益条形图。"""
    import html as _h
    rows = sorted(items, key=lambda x: -(x.get("total_return") or -9e9))
    mx = max([abs(x.get("total_return") or 0) for x in rows] or [0.01]) or 0.01
    bars = ""
    for r in rows:
        tr = float(r.get("total_return") or 0)
        w = max(2, int(abs(tr) / mx * 100))
        col = "#31d98b" if tr >= 0 else "#ff6f7a"
        bars += (f'<div style="display:flex;align-items:center;gap:8px;margin:4px 0;font-size:11.5px">'
                 f'<div style="flex:0 0 200px;color:#8aa4bd;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">{_h.escape(str(r.get("strategy") or r.get("name") or "—"))}</div>'
                 f'<div style="flex:1;background:#0a1420;border-radius:3px"><div style="width:{w}%;height:10px;background:{col};border-radius:3px"></div></div>'
                 f'<div style="flex:0 0 62px;text-align:right;color:{col}">{tr * 100:+.1f}%</div></div>')
    trs = "".join(
        f'<tr><td>{i + 1}</td><td>{_h.escape(str(r.get("strategy") or r.get("name") or "—"))}</td>'
        f'<td>{_h.escape(str(r.get("mtime") or ""))}</td>'
        f'<td style="text-align:right;color:{"#31d98b" if (r.get("total_return") or 0) >= 0 else "#ff6f7a"}">{(r.get("total_return") or 0) * 100:+.2f}%</td>'
        f'<td style="text-align:right">{_num(r.get("sharpe"), 2)}</td>'
        f'<td style="text-align:right">{(r.get("max_drawdown") or 0) * 100:.2f}%</td>'
        f'<td>{_h.escape(str(r.get("start") or "—"))} → {_h.escape(str(r.get("end") or "—"))}</td>'
        f'<td>{_h.escape(str(r.get("kind") or ""))}</td></tr>' for i, r in enumerate(rows))
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>QuantLab 回测历史对比报告</title>
<style>
body{{margin:0;background:#05080f;color:#c7d8ea;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1040px;margin:0 auto;padding:32px 26px 56px}}
h1{{font-size:22px;margin:0 0 6px;color:#eaf4ff}}h2{{font-size:15px;margin:24px 0 10px;color:#6ad3ff}}
.sub{{color:#7b93ab;font-size:12.5px}}
.panel{{background:#0b1520;border:1px solid #1d2c3c;border-radius:10px;padding:12px 14px;margin-top:10px}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{padding:6px 8px;border-bottom:1px solid #16222f;text-align:left}}
th{{color:#7b93ab;font-weight:500}}
.note{{margin-top:24px;padding:12px 14px;border-radius:10px;background:#1a1206;border:1px solid #6b4d12;color:#e8c97a;font-size:12.5px}}
</style></head><body><div class="wrap">
<h1>QuantLab 回测历史对比报告</h1>
<div class="sub">共 {len(rows)} 份回测 · 按总收益排序 · 生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
<h2>总收益对比</h2><div class="panel">{bars or '<div class="sub">没有回测记录</div>'}</div>
<h2>明细</h2><div class="panel" style="overflow:auto"><table>
<thead><tr><th>#</th><th>策略</th><th>时间</th><th style="text-align:right">总收益</th><th style="text-align:right">夏普</th><th style="text-align:right">最大回撤</th><th>区间</th><th>类型</th></tr></thead>
<tbody>{trs}</tbody></table></div>
<div class="note">⚠️ 说明：以上均为历史回测/模拟结果，不代表真实收入，也不构成投资建议。</div>
</div></body></html>"""
