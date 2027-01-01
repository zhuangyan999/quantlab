"""择时/杠杆/换手带 二轮搜索。"""
import sys, time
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
    base = dict(top_n=6, lookback=120, rebalance=10, target_vol=0.22, max_leverage=1.5)
    base.update(kw)
    parts, allm = [], None
    for tag, s, e in SPLITS:
        r = Backtester(MultiFactor(**base), DATA, CFG, start=s, end=e).run()
        m = r.metrics
        if tag == "ALL":
            allm = m
        parts.append(f"{tag} {m['total_return']:>7.1%} 夏{m['sharpe']:>5.2f} 回{m['max_drawdown']:>6.1%} 超{m['alpha_vs_bench']:>6.1%}")
    print(f"{name:<30}" + " | ".join(parts) + f" | 换{allm['turnover_x']:>5.1f}x", flush=True)

print("=" * 150)
show("基准 T6 L120 vol22 lev1.5")
print("-" * 150)
for b in (0.02, 0.05, 0.08):
    show(f"交易带 {b}", band=b)
print("-" * 150)
for sk in (0, 5, 20):
    show(f"skip {sk}", skip=sk)
print("-" * 150)
for tw in (60, 150, 200):
    show(f"择时均线 {tw}", trend_window=tw)
print("-" * 150)
for tv, lev in ((0.25, 1.6), (0.30, 1.8), (0.35, 1.8)):
    show(f"vol{tv} lev{lev}", target_vol=tv, max_leverage=lev)
print("-" * 150)
for rb in (5, 15):
    show(f"调仓 {rb} 日", rebalance=rb, band=0.05)
