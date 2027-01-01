"""组合最优参数：趋势均线 + 波动率目标 + 回撤闸门。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.strategy.advanced import MultiFactor

DATA = load_universe_daily(start="2023-01-01")
CFG = SimConfig(init_cash=1_000_000, max_gross_leverage=1.8)
SPLITS = [("IN ", "2023-01-01", "2024-12-31"), ("OUT", "2025-01-01", "2026-11-06"), ("ALL", "2023-01-01", "2026-11-06")]

def show(name, **kw):
    parts, allm = [], None
    for tag, s, e in SPLITS:
        r = Backtester(MultiFactor(**kw), DATA, CFG, start=s, end=e).run()
        m = r.metrics
        if tag == "ALL":
            allm = m
        parts.append(f"{tag} {m['total_return']:>7.1%} 夏{m['sharpe']:>5.2f} 回{m['max_drawdown']:>6.1%} 超{m['alpha_vs_bench']:>6.1%}")
    print(f"{name:<28}" + " | ".join(parts) + f" | 换{allm['turnover_x']:>5.1f}x 费{allm['fees']/1e4:.1f}万", flush=True)

base = dict(top_n=6, lookback=120, rebalance=10, band=0.05, target_vol=0.25,
            max_leverage=1.6, trend_window=200)
print("=" * 160)
show("组合A T6 vol25 lev1.6 tw200", **base)
show("组合B A+回撤闸门6%", **base, dd_guard=0.06)
show("组合C A+回撤闸门10%", **base, dd_guard=0.10)
show("组合D T5", **{**base, "top_n": 5})
show("组合E T7", **{**base, "top_n": 7})
show("组合F T6 vol28 lev1.7",
     **{**base, "target_vol": 0.28, "max_leverage": 1.7})
show("组合G T6 调仓15日带0.05",
     **{**base, "rebalance": 15})
show("组合H T6 核心30%",
     **{**base, "core": 0.3})
