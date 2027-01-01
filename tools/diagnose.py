"""诊断：钱到底亏在哪 —— 成本、换手、暴露、择时。"""
import sys
sys.path.insert(0, r"D:\AppData\quant-lab")
import numpy as np, pandas as pd
from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.strategy.library import DualMA, CrossMomentum, BuyHold

data = load_universe_daily(start="2023-01-01")
px = pd.DataFrame({s: d.set_index("date")["close"] for s, d in data.items()}).sort_index()
ew = px.pct_change().mean(axis=1)
print("等权基准(日频再平衡):", f"{(1+ew).prod()-1:+.1%}", " 年化波动:", f"{ew.std()*np.sqrt(252):.1%}")

cfg = SimConfig()
for name, s in [("双均线20/60", DualMA(20, 60, gross=0.9)), ("动量多空", CrossMomentum(60, 3, 3, 0.8)), ("买入持有", BuyHold())]:
    r = Backtester(s, data, cfg, start="2023-01-01").run()
    m = r.metrics
    print(f"\n{name}")
    print(f"  收益 {m['total_return']:+.1%} | 夏普 {m['sharpe']:.2f} | 回撤 {m['max_drawdown']:.1%}")
    print(f"  换手 {m['turnover_x']:.1f}x | 费用 {m['fees']:,.0f} | 费用/初始资金 {m['fees']/1e6:.1%}")
    print(f"  成交 {m['trades']} 笔 | 平均单笔 {m['fees']/max(m['trades'],1):.0f} 元")
    eq = r.equity
    print(f"  平均仓位 {eq['gross'].mean()/eq['equity'].mean():.2f}x | 平均净敞口 {eq['net'].mean()/eq['equity'].mean():+.2f}x")
