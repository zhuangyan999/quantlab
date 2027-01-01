"""扩池后诊断：选股、暴露、与 26 只子集的对比。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collections import Counter
from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.strategy.advanced import MultiFactor

DATA_ALL = load_universe_daily(start="2023-01-01")
OLD = ["600519.SH","000001.SZ","601318.SH","600036.SH","000858.SZ","601899.SH","600030.SH","002594.SZ",
       "300750.SZ","300059.SZ","688981.SH","688111.SH","00700.HK","09988.HK","03690.HK","01810.HK",
       "00941.HK","01299.HK","AAPL.US","NVDA.US","MSFT.US","TSLA.US","AMZN.US","GOOGL.US","META.US","AMD.US"]
DATA_OLD = {k: v for k, v in DATA_ALL.items() if k in OLD}
CFG = SimConfig(init_cash=1_000_000, max_gross_leverage=1.9)
base = dict(top_n=6, lookback=120, rebalance=10, band=0.05, trend_window=200, regime_scale=0.7)

def show(name, data, **kw):
    p = dict(base); p.update(kw)
    r = Backtester(MultiFactor(**p), data, CFG, start="2023-01-01").run()
    m = r.metrics; eq = r.equity
    exp = (eq["gross"]/eq["equity"]).mean()
    cnt = Counter(t["symbol"] for t in r.trades)
    top = ", ".join(f"{k}:{v}" for k, v in cnt.most_common(5))
    print(f"{name:<26} N={len(data):>3} 收益{m['total_return']:>8.1%} 夏普{m['sharpe']:>5.2f} "
          f"回撤{m['max_drawdown']:>7.1%} 仓位{exp:>4.2f}x 超额{m['alpha_vs_bench']:>7.1%} | {top}", flush=True)

show("全池 103 默认", DATA_ALL)
show("旧 26 只", DATA_OLD)
show("全池 top10", DATA_ALL, top_n=10)
show("全池 vol0.35", DATA_ALL, target_vol=0.35, max_leverage=1.85)
show("全池 top10 vol0.35", DATA_ALL, top_n=10, target_vol=0.35, max_leverage=1.85)
show("全池 月频 band0.08", DATA_ALL, rebalance=20, band=0.08)
