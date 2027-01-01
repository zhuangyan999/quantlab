"""滚动窗口稳健性：滚动 1 年，看是否只靠某一段行情。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.strategy.advanced import MultiFactor
from quantlab.strategy.library import BuyHold

DATA = load_universe_daily(start="2023-01-01")
CFG = SimConfig(init_cash=1_000_000, max_gross_leverage=1.8)
F = dict(top_n=6, lookback=120, rebalance=10, band=0.05, target_vol=0.28,
         max_leverage=1.7, trend_window=200)

starts = pd.date_range("2023-01-01", "2025-11-01", freq="6MS")
print(f"{'窗口':<14}{'策略':>9}{'基准':>9}{'超额':>9}{'夏普':>7}{'回撤':>8}   {'买卖持有':>9}")
rows = []
for st in starts:
    en = min(st + pd.DateOffset(years=1), pd.Timestamp("2026-11-06"))
    if (en - st).days < 200:
        continue
    r = Backtester(MultiFactor(**F), DATA, CFG, start=str(st.date()), end=str(en.date())).run()
    b = Backtester(BuyHold(), DATA, CFG, start=str(st.date()), end=str(en.date())).run()
    m, bm = r.metrics, b.metrics
    print(f"{str(st.date())[:7]}~{str(en.date())[:7]:<6}{m['total_return']:>8.1%}{bm['total_return']:>9.1%}"
          f"{m['alpha_vs_bench']:>9.1%}{m['sharpe']:>7.2f}{m['max_drawdown']:>8.1%}   {bm['total_return']:>9.1%}")
    rows.append((m['total_return'], bm['total_return'], m['sharpe'], m['max_drawdown']))
wins = sum(1 for a, b, *_ in rows if a > b)
print(f"\n跑赢等权持有: {wins}/{len(rows)} 个窗口 | 平均夏普 {sum(r[2] for r in rows)/len(rows):.2f} "
      f"| 最差回撤 {min(r[3] for r in rows):.1%}")
