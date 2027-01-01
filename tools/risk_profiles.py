"""三档风险预算（稳健/均衡/进取）与平均仓位。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.strategy.advanced import MultiFactor

DATA = load_universe_daily(start="2023-01-01")
CFG = SimConfig(init_cash=1_000_000, max_gross_leverage=1.9)
base = dict(top_n=6, lookback=120, rebalance=10, band=0.05, trend_window=200)

for name, tv, lev in [("稳健", 0.18, 1.2), ("均衡", 0.28, 1.7), ("进取", 0.36, 1.85), ("激进", 0.42, 1.9)]:
    r = Backtester(MultiFactor(**base, target_vol=tv, max_leverage=lev), DATA, CFG,
                   start="2023-01-01").run()
    m = r.metrics
    eq = r.equity
    exp = (eq["gross"] / eq["equity"]).mean()
    print(f"{name:<6} vol{tv:.2f} lev{lev:.2f} | 收益{m['total_return']:>8.1%} 年化{m['cagr']:>7.1%} "
          f"夏普{m['sharpe']:>5.2f} 回撤{m['max_drawdown']:>7.1%} 卡玛{m['calmar']:>5.2f} "
          f"平均仓位{exp:>4.2f}x 利息{m['interest']/1e4:>4.1f}万")
