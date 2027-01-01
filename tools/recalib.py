"""宽池重标定：经典动量参数（月频）+ 基准对照。"""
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

b = Backtester(BuyHold(), DATA, CFG, start="2023-01-01").run()
print(f"宽池等权基准: 收益 {b.metrics['total_return']:.1%} 夏普 {b.metrics['sharpe']:.2f} 回撤 {b.metrics['max_drawdown']:.1%}", flush=True)

base = dict(top_n=8, rebalance=20, band=0.06, trend_window=200, regime_scale=0.7,
            target_vol=0.28, max_leverage=1.7, w_vol=0.25)

def show(name, **kw):
    p = dict(base); p.update(kw)
    r = Backtester(MultiFactor(**p), DATA, CFG, start="2023-01-01").run(); m = r.metrics
    print(f"{name:<28} 收益{m['total_return']:>8.1%} 夏普{m['sharpe']:>5.2f} 回撤{m['max_drawdown']:>7.1%} 超额{m['alpha_vs_bench']:>7.1%}", flush=True)

for lb, sk in [(120, 10), (250, 20), (60, 5)]:
    for top in (6, 10):
        show(f"动量{lb}/跳过{sk} 持仓{top}", lookback=lb, skip=sk, top_n=top)
