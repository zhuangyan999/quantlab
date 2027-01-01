"""精细搜索：多因子参数 + 核心仓结构，样本内外同时看。"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.strategy.advanced import MultiFactor
from quantlab.strategy.library import BuyHold

DATA = load_universe_daily(start="2023-01-01")
CFG = SimConfig(init_cash=1_000_000, max_gross_leverage=1.8)
SPLITS = [("IN ", "2023-01-01", "2024-12-31"), ("OUT", "2025-01-01", "2026-11-06"), ("ALL", "2023-01-01", "2026-11-06")]

def run(mk, s, e):
    return Backtester(mk(), DATA, CFG, start=s, end=e).run()

def show(name, mk):
    out = []
    for tag, s, e in SPLITS:
        t0 = time.time()
        r = run(mk, s, e)
        m = r.metrics
        out.append(f"{tag} {m['total_return']:>7.1%} 夏{m['sharpe']:>5.2f} 回{m['max_drawdown']:>6.1%} "
                   f"换{m['turnover_x']:>5.1f}x 超{m['alpha_vs_bench']:>6.1%}")
    print(f"{name:<34}" + " | ".join(out), flush=True)

print("=" * 130)
show("等权买入持有", lambda: BuyHold())
print("-" * 130)
for lb in (100, 120, 150):
    for tn in (5, 6):
        show(f"多因子 T{tn} L{lb} 月度", lambda lb=lb, tn=tn: MultiFactor(top_n=tn, lookback=lb, rebalance=10))
print("-" * 130)
for core in (0.3, 0.5, 0.7):
    show(f"多因子 T5 L120 核心{int(core*100)}%", lambda core=core: MultiFactor(top_n=5, lookback=120, rebalance=10, core=core, target_vol=0.24, max_leverage=1.6))
print("-" * 130)
for tv, lev in ((0.20, 1.4), (0.24, 1.6), (0.28, 1.8)):
    show(f"多因子 T5 L120 vol{tv} lev{lev}", lambda tv=tv, lev=lev: MultiFactor(top_n=5, lookback=120, rebalance=10, target_vol=tv, max_leverage=lev))
print("-" * 130)
for rb in (5, 20):
    show(f"多因子 T5 L120 调仓{rb}日", lambda rb=rb: MultiFactor(top_n=5, lookback=120, rebalance=rb))
