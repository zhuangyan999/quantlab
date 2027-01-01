"""独立 HTML 报告：净值、回撤、持仓、成交、指标。"""
from __future__ import annotations

import json
from datetime import datetime

from ..config import RUNS_DIR
from .backtest import BacktestResult

TEMPLATE = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>QuantLab 回测报告 · __NAME__</title>
<style>
body{background:#0a0e13;color:#dbe6f2;font:13px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;margin:0;padding:24px}
h1{font-size:18px;margin:0 0 4px} .sub{color:#7d8fa3;margin-bottom:18px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin-bottom:18px}
.card{background:#101821;border:1px solid #1c2836;border-radius:8px;padding:10px}
.card i{display:block;color:#7d8fa3;font-style:normal;font-size:11px}
.card b{font-size:18px;font-variant-numeric:tabular-nums}
.panel{background:#101821;border:1px solid #1c2836;border-radius:10px;padding:14px;margin-bottom:14px}
table{width:100%;border-collapse:collapse;font-size:12px}
th{text-align:right;color:#7d8fa3;font-weight:500;padding:6px;border-bottom:1px solid #1c2836}
th:first-child,td:first-child{text-align:left}
td{padding:5px 6px;border-bottom:1px solid #131d27;text-align:right;font-variant-numeric:tabular-nums}
.pos{color:#31d98b} .neg{color:#ff5f6d} .dim{color:#7d8fa3}
canvas{width:100%}
.chart{position:relative;width:100%}
</style></head><body>
<h1>QuantLab 回测报告 · __NAME__</h1>
<div class="sub">__START__ → __END__ · 初始资金 __CASH__ · 生成于 __TS__</div>
<div class="cards">__CARDS__</div>
<div class="panel"><div id="eq" class="chart" style="height:320px"></div></div>
<div class="panel"><div id="dd" class="chart" style="height:140px"></div></div>
<div class="panel"><h3>持仓（期末）</h3><table><thead><tr><th>标的</th><th>方向</th><th>数量</th><th>成本</th><th>现价</th><th>市值</th><th>浮动盈亏</th><th>已实现</th></tr></thead><tbody>__POSITIONS__</tbody></table></div>
<div class="panel"><h3>最近成交</h3><table><thead><tr><th>日期</th><th>标的</th><th>方向</th><th>数量</th><th>价格</th><th>费用</th><th>实现盈亏</th></tr></thead><tbody>__TRADES__</tbody></table></div>
<div class="panel"><h3>风控 / 拒单</h3><table><thead><tr><th>日期</th><th>标的</th><th>原因</th></tr></thead><tbody>__REJECTS__</tbody></table></div>
<script>
const DATA = __DATA__;
function line(el, series, yfmt){
  const w = Math.max(320, Math.round(el.getBoundingClientRect().width)||900);
  const h = parseInt(el.style.height)||320;
  const all = series.flatMap(s=>s.data);
  let mn=Math.min(...all), mx=Math.max(...all);
  const pad=(mx-mn)*0.08||1; mn-=pad; mx+=pad;
  const L=64,R=14,T=12,B=20;
  const n0 = series[0].data.length;
  const X = i => L + i*(w-L-R)/Math.max(1,n0-1);
  const Y = v => T + (mx-v)*(h-T-B)/(mx-mn);
  let s = `<svg width="${w}" height="${h}" xmlns="http://www.w3.org/2000/svg">`;
  for(let i=0;i<=4;i++){
    const y=T+i*(h-T-B)/4;
    s += `<line x1="${L}" y1="${y}" x2="${w-R}" y2="${y}" stroke="#16212d"/>`;
    s += `<text x="4" y="${y+3.5}" fill="#5b6f84" font-size="10" font-family="sans-serif">${yfmt?yfmt(mx-i*(mx-mn)/4):(mx-i*(mx-mn)/4).toFixed(0)}</text>`;
  }
  series.forEach(sr=>{
    const pts = sr.data.map((v,i)=>[X(i),Y(v)]);
    const d = pts.map((p,i)=>(i?'L':'M')+p[0].toFixed(1)+' '+p[1].toFixed(1)).join(' ');
    if(sr.fill) s += `<path d="${d} L ${pts[pts.length-1][0].toFixed(1)} ${h-B} L ${pts[0][0].toFixed(1)} ${h-B} Z" fill="${sr.fill}" stroke="none"/>`;
    s += `<path d="${d}" fill="none" stroke="${sr.color}" stroke-width="${sr.w||1.6}"/>`;
  });
  s += '</svg>';
  el.innerHTML = s;
}
const eq=DATA.equity.map(r=>r.equity), dd=DATA.equity.map(r=>r.drawdown);
line(document.getElementById('eq'), [{data:eq,color:'#31d98b',w:1.8,fill:'rgba(49,217,139,.08)'}]);
line(document.getElementById('dd'), [{data:dd,color:'#ff5f6d',fill:'rgba(255,95,109,.15)'}], v=>(v*100).toFixed(0)+'%');
</script></body></html>"""


def build_report(res: BacktestResult) -> str:
    m = res.metrics
    cards = [
        ("总收益", f"{m.get('total_return', 0)*100:.2f}%"),
        ("年化", f"{m.get('cagr', 0)*100:.2f}%"),
        ("夏普", f"{m.get('sharpe', 0):.2f}"),
        ("最大回撤", f"{m.get('max_drawdown', 0)*100:.2f}%"),
        ("胜率", f"{m.get('win_rate', 0)*100:.1f}%"),
        ("盈亏比", f"{m.get('profit_factor', 0):.2f}"),
        ("成交笔数", f"{m.get('trades', 0)}"),
        ("费用", f"{m.get('fees', 0):,.0f}"),
        ("融资利息", f"{m.get('interest', 0):,.0f}"),
        ("期末权益", f"{m.get('final_equity', 0):,.0f}"),
        ("换手倍数", f"{m.get('turnover_x', 0):.1f}"),
        ("相对基准", f"{m.get('alpha_vs_bench', 0)*100:.2f}%"),
    ]
    card_html = "".join(f'<div class="card"><i>{k}</i><b>{v}</b></div>' for k, v in cards)
    rows = []
    for p in res.positions:
        rows.append(
            f"<tr><td>{p['name']}<span class='dim'> {p['symbol']}</span></td>"
            f"<td class=\"{'neg' if p['side']=='SHORT' else 'pos'}\">{'空' if p['side']=='SHORT' else '多'}</td>"
            f"<td>{p['qty']:,.0f}</td><td>{p['avg_cost']:.3f}</td><td>{p['last']:.3f}</td>"
            f"<td>{p['mv']:,.0f}</td>"
            f"<td class=\"{'pos' if p['unrealized']>=0 else 'neg'}\">{p['unrealized']:,.0f}</td>"
            f"<td class=\"{'pos' if p['realized']>=0 else 'neg'}\">{p['realized']:,.0f}</td></tr>")
    trade_rows = []
    for t in res.trades[-60:][::-1]:
        trade_rows.append(
            f"<tr><td>{t['ts']}</td><td>{t['symbol']}</td>"
            f"<td class=\"{'pos' if t['side']=='BUY' else 'neg'}\">{'买' if t['side']=='BUY' else '卖'}</td>"
            f"<td>{t['qty']:,.0f}</td><td>{t['price']:.3f}</td><td class='dim'>{t['fee']:,.2f}</td>"
            f"<td class=\"{'pos' if t.get('realized',0)>=0 else 'neg'}\">{t.get('realized',0):,.0f}</td></tr>")
    reject_rows = "".join(
        f"<tr><td>{r['ts']}</td><td>{r['symbol']}</td><td class='dim'>{r['reason']}</td></tr>"
        for r in res.rejects[-40:]) or "<tr><td colspan=3 class='dim'>无</td></tr>"
    payload = {
        "equity": [{"equity": round(float(v), 2), "drawdown": round(float(d), 4), "ts": str(i)[:10]}
                   for i, v, d in zip(res.equity.index, res.equity["equity"], res.equity["drawdown"])],
    }
    html = (TEMPLATE
            .replace("__NAME__", res.name)
            .replace("__START__", str(m.get("start", "")))
            .replace("__END__", str(m.get("end", "")))
            .replace("__CASH__", f"{res.config.get('init_cash', 0):,.0f}")
            .replace("__TS__", datetime.now().strftime("%Y-%m-%d %H:%M"))
            .replace("__CARDS__", card_html)
            .replace("__POSITIONS__", "".join(rows) or "<tr><td colspan=8 class='dim'>空仓</td></tr>")
            .replace("__TRADES__", "".join(trade_rows) or "<tr><td colspan=7 class='dim'>无</td></tr>")
            .replace("__REJECTS__", reject_rows)
            .replace("__DATA__", json.dumps(payload, ensure_ascii=False)))
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    p = RUNS_DIR / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    p.write_text(html, encoding="utf-8")
    return str(p)
