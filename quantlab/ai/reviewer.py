"""AI 复盘官：把最近权益、持仓、跟单与回测事实交给 ask.mjs（DeepSeek），出 3 条大白话复盘 + 1~2 条建议。

模型不可用 / 超时 / 输出不合法时退回本地规则（标注来源），页面永远有内容可看。
"""
from __future__ import annotations

import time
from datetime import datetime

from ..account import autopilot, equity
from . import llm

SYSTEM = ("你是 QuantLab 的盘后复盘助手。根据给定的模拟账户事实做复盘，只输出一个 JSON 对象，"
          "不要 markdown、不要解释。语气克制、不承诺收益，所有数字必须来自给定事实。")


def _facts(app, days: int = 30) -> dict:
    eq = equity.summary()
    rows = (eq.get("rows") or [])[-days:]
    facts = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "days": len(rows),
        "start": rows[0]["date"] if rows else None,
        "end": rows[-1]["date"] if rows else None,
        "total_return_pct": round(float((eq.get("stats") or {}).get("total_return") or 0) * 100, 2),
        "max_drawdown_pct": round(float((eq.get("stats") or {}).get("max_drawdown") or 0) * 100, 2),
        "win_days": (eq.get("stats") or {}).get("win_days"),
        "loss_days": (eq.get("stats") or {}).get("loss_days"),
        "best_day": (eq.get("stats") or {}).get("best"),
        "worst_day": (eq.get("stats") or {}).get("worst"),
    }
    try:
        acc = app.account.summary()
        facts["equity"] = float(acc.get("equity") or 0)
        facts["leverage"] = float(acc.get("leverage") or 0)
        facts["positions"] = int(acc.get("positions") or 0)
        facts["margin_debt"] = float(acc.get("margin_debt") or 0)
        tops = []
        for p in app.account.positions_list():
            mv = abs(float(p.get("mv") or 0))
            tops.append((p.get("name") or p.get("symbol"), p.get("side"), round(float(p.get("unrealized") or 0), 2), mv))
        gross = sum(t[3] for t in tops) or 1.0
        facts["holdings"] = [{"name": t[0], "side": t[1], "unrealized": t[2], "weight_pct": round(t[3] / gross * 100, 1)}
                             for t in tops[:6]]
    except Exception:  # noqa: BLE001
        pass
    try:
        st = autopilot.state()
        runs = st.get("runs") or []
        facts["autopilot_enabled"] = bool((st.get("config") or {}).get("enabled"))
        facts["autopilot_runs"] = len(runs)
        facts["autopilot_last"] = (st.get("last") or {}).get("ts")
    except Exception:  # noqa: BLE001
        pass
    bt = getattr(app, "last_backtest", None)
    if bt and bt.get("metrics"):
        m = bt["metrics"]
        facts["last_backtest"] = {"name": bt.get("name") or bt.get("strategy"),
                                  "total_return_pct": round(float(m.get("total_return") or 0) * 100, 2),
                                  "sharpe": round(float(m.get("sharpe") or 0), 2),
                                  "max_drawdown_pct": round(float(m.get("max_drawdown") or 0) * 100, 2)}
    return facts


def _prompt(facts: dict) -> str:
    import json as _json
    return ("下面是 QuantLab 模拟账户最近的事实（JSON）。请复盘：\n"
            + _json.dumps(facts, ensure_ascii=False)
            + "\n\n输出 JSON：{\"summary\":\"一句话总结\",\"points\":[\"观察 1\",\"观察 2\",\"观察 3\"],"
              "\"advice\":[\"建议 1\"]}\n要求：points 恰好 3 条，每条不超过 60 字，必须引用事实里的具体数字；"
              "advice 1~2 条，给可执行的下一天动作（例如降低杠杆 / 减少交易 / 检查集中度）；"
              "不要承诺收益，不要用「必涨 / 稳赚」这类词。")


def _local(facts: dict) -> dict:
    pts, adv = [], []
    tr = facts.get("total_return_pct") or 0
    pts.append(f"快照 {facts.get('days')} 天累计 {tr:+.2f}%，权益 {facts.get('equity', 0):,.0f} 元。")
    pts.append(f"最大回撤 {facts.get('max_drawdown_pct', 0):.2f}%，涨 {facts.get('win_days') or 0} 天 / 跌 {facts.get('loss_days') or 0} 天。")
    lev = facts.get("leverage") or 0
    pts.append(f"当前杠杆 {lev:.2f}x，持仓 {facts.get('positions') or 0} 只" + ("，仓位偏重。" if lev > 1.5 else "。"))
    if lev > 1.5:
        adv.append("杠杆高于 1.5x，先降到 1.0–1.2x 再谈收益。")
    if (facts.get("positions") or 0) == 0:
        adv.append("当前空仓，可先用「策略自动跟单」小额建仓。")
    if not adv:
        adv.append("保持当前节奏，每日记录权益快照，观察回撤是否扩大。")
    return {"summary": "本地规则复盘（模型未可用）", "points": pts[:3], "advice": adv[:2]}


def review(app, days: int = 30, use_ai: bool = True) -> dict:
    facts = _facts(app, days)
    t0 = time.time()
    if use_ai and llm.available():
        res = llm.ask(_prompt(facts), system=SYSTEM, timeout=90)
        if res.get("ok"):
            got = llm.extract_json(res.get("text") or "")
            if isinstance(got, dict) and got.get("points"):
                pts = [str(x)[:120] for x in (got.get("points") or [])][:3]
                adv = [str(x)[:120] for x in (got.get("advice") or [])][:2]
                return {"ok": True, "source": "deepseek", "model": "deepseek-v4.1-flash-1017",
                        "secs": res.get("secs"), "summary": str(got.get("summary") or "")[:160],
                        "points": pts, "advice": adv, "facts": facts}
    out = _local(facts)
    return {"ok": True, "source": "local", "model": "", "secs": round(time.time() - t0, 2),
            "facts": facts, **out}
