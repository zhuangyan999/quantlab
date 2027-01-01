"""两段式下单后重新校准：波动目标 / 交易带 / 回撤闸门。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.strategy.advanced import MultiFactor

DATA = load_universe_daily(start="2023-01-01")
CFG = SimConfig(init_cash=1_000_000, max_gross_leverage=1.9)
base = dict(top_n=6, lookback=120, rebalance=10, band=0.05, trend_window=200, max_leverage=1.7)

def show(name, **kw):
    r = Backtester(MultiFactor(**base, **kw), DATA, CFG, start="2023-01-01").run()
    m = r.metrics
    print(f"{name:<26} 收益{m['total_return']:>8.1%} 年化{m['cagr']:>7.1%} 夏普{m['sharpe']:>5.2f} "
          f"回撤{m['max_drawdown']:>7.1%} 卡玛{m['calmar']:>5.2f} 换{m['turnover_x']:>5.1f}x "
          f"费{m['fees']/1e4:>4.1f}万 拒{len(r.rejects)}", flush=True)

for tv in (0.24, 0.26, 0.28, 0.30):
    show(f"vol {tv}", target_vol=tv)
for b in (0.06, 0.08):
    show(f"band {b}", band=b)
show("vol0.26 band0.06", target_vol=0.26, band=0.06)
show("vol0.26 + 闸门8%", target_vol=0.26, dd_guard=0.08)
show("vol0.26 band0.06 闸门8%", target_vol=0.26, band=0.06, dd_guard=0.08)
