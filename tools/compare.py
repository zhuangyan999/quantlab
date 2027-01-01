"""同风险对比：杠杆买入持有 vs 多因子择时。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.strategy.advanced import MultiFactor
from quantlab.strategy.library import BuyHold

DATA = load_universe_daily(start="2023-01-01")
CFG = SimConfig(init_cash=1_000_000, max_gross_leverage=1.9)
F = dict(top_n=6, lookback=120, rebalance=10, band=0.05, target_vol=0.28,
         max_leverage=1.7, trend_window=200)

for name, s in [("买入持有 0.9x", BuyHold(0.9)), ("买入持有 1.3x", BuyHold(1.25)),
                ("买入持有 1.7x", BuyHold(1.7)), ("多因子择时(默认)", MultiFactor(**F))]:
    r = Backtester(s, DATA, CFG, start="2023-01-01").run()
    m = r.metrics
    print(f"{name:<16} 收益{m['total_return']:>8.1%}  年化{m['cagr']:>7.1%}  夏普{m['sharpe']:>5.2f}  "
          f"回撤{m['max_drawdown']:>7.1%}  卡玛{m['calmar']:>5.2f}  利息{m['interest']/1e4:>5.1f}万  "
          f"费用{m['fees']/1e4:>5.1f}万")
