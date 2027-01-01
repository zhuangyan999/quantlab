"""绩效指标。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _safe(x, default=0.0):
    try:
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return default
        return float(x)
    except Exception:  # noqa: BLE001
        return default


def max_drawdown(equity: pd.Series) -> tuple[float, str, str]:
    if equity.empty:
        return 0.0, "", ""
    peak = equity.cummax()
    dd = equity / peak - 1.0
    i = dd.idxmin()
    peak_date = equity.loc[:i].idxmax()
    return float(dd.min()), str(peak_date)[:10], str(i)[:10]


def compute_metrics(equity: pd.Series, benchmark: pd.Series | None, trades: list[dict],
                    initial: float, periods_per_year: int = 252, rf: float = 0.02) -> dict:
    if equity.empty:
        return {}
    rets = equity.pct_change().dropna()
    total = equity.iloc[-1] / initial - 1.0
    years = max(len(equity) / periods_per_year, 1e-9)
    cagr = (equity.iloc[-1] / initial) ** (1 / years) - 1 if equity.iloc[-1] > 0 else -1.0
    vol = rets.std(ddof=1) * math.sqrt(periods_per_year) if len(rets) > 2 else 0.0
    downside = rets[rets < 0].std(ddof=1) * math.sqrt(periods_per_year) if (rets < 0).sum() > 2 else 0.0
    sharpe = (cagr - rf) / vol if vol > 0.005 else 0.0
    sortino = (cagr - rf) / downside if downside > 0.005 else 0.0
    mdd, peak_d, trough_d = max_drawdown(equity)
    calmar = cagr / abs(mdd) if abs(mdd) > 0.002 else 0.0

    closed = [t for t in trades if abs(t.get("realized", 0)) > 1e-9]
    wins = [t for t in closed if t["realized"] > 0]
    losses = [t for t in closed if t["realized"] < 0]
    gross_win = sum(t["realized"] for t in wins)
    gross_loss = -sum(t["realized"] for t in losses)
    win_rate = len(wins) / len(closed) if closed else 0.0
    profit_factor = gross_win / gross_loss if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)
    avg_win = gross_win / len(wins) if wins else 0.0
    avg_loss = gross_loss / len(losses) if losses else 0.0

    turnover = sum(abs(t.get("qty", 0) * t.get("price", 0)) for t in trades)
    avg_eq = equity.mean()
    fees = sum(t.get("fee", 0) for t in trades)

    beta = alpha = info = 0.0
    if benchmark is not None and len(benchmark) > 10:
        b = benchmark.reindex(equity.index).ffill().pct_change().dropna()
        r = rets.reindex(b.index).dropna()
        if len(r) > 10 and b.std() > 1e-12:
            beta = float(np.cov(r, b)[0, 1] / np.var(b, ddof=1))
            b_cum = float((1 + b).prod() - 1)
            alpha = float((1 + total) / (1 + b_cum) - 1) if b_cum > -1 else 0.0
            ex = r - b
            info = float(ex.mean() / ex.std(ddof=1) * math.sqrt(periods_per_year)) if ex.std(ddof=1) > 1e-12 else 0.0

    return {
        "total_return": round(_safe(total), 4),
        "cagr": round(_safe(cagr), 4),
        "volatility": round(_safe(vol), 4),
        "sharpe": round(_safe(sharpe), 3),
        "sortino": round(_safe(sortino), 3),
        "max_drawdown": round(_safe(mdd), 4),
        "max_dd_peak": peak_d,
        "max_dd_trough": trough_d,
        "calmar": round(_safe(calmar), 3),
        "win_rate": round(_safe(win_rate), 4),
        "profit_factor": round(_safe(profit_factor), 3),
        "avg_win": round(_safe(avg_win), 2),
        "avg_loss": round(_safe(avg_loss), 2),
        "trades": len(trades),
        "closed_trades": len(closed),
        "turnover_x": round(_safe(turnover / avg_eq if avg_eq > 0 else 0), 2),
        "fees": round(_safe(fees), 2),
        "beta": round(_safe(beta), 3),
        "alpha_vs_bench": round(_safe(alpha), 4),
        "info_ratio": round(_safe(info), 3),
        "final_equity": round(_safe(equity.iloc[-1]), 2),
        "start": str(equity.index[0])[:10],
        "end": str(equity.index[-1])[:10],
        "days": int(len(equity)),
    }
