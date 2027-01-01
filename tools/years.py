"""分段诊断：2023 / 2024 / 2025 / 2026 各年表现，找出 2025-2026 为什么不行。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.strategy.advanced import RiskParity, MultiFactor, TrendVol
from quantlab.strategy.library import BuyHold

DATA = load_universe_daily(start="2023-01-01")
CFG = SimConfig(init_cash=1_000_000, max_gross_leverage=1.95)
PERIODS = [("2023", "2023-01-01", "2023-12-31"), ("2024", "2024-01-01", "2024-12-31"),
           ("2025", "2025-01-01", "2025-12-31"), ("2026", "2026-01-01", "2026-11-06")]

def row(name, mk):
    out = [f"{name:<22}"]
    for tag, s, e in PERIODS:
        r = Backtester(mk(), DATA, CFG, start=s, end=e).run()
        m = r.metrics
        out.append(f"{tag}:{m['total_return']:>7.1%}")
    r = Backtester(mk(), DATA, CFG, start="2023-01-01").run()
    m = r.metrics
    out.append(f"| 全期{m['total_return']:>6.1%} 夏{m['sharpe']:>4.2f} 回{m['max_drawdown']:>6.1%}")
    print(" ".join(out), flush=True)

row("等权买入持有", lambda: BuyHold())
row("风险平价 默认", lambda: RiskParity())
row("风险平价 无杠杆", lambda: RiskParity(target_vol=0.10, max_leverage=1.0))
row("多因子", lambda: MultiFactor(lookback=120, top_n=8, rebalance=20, band=0.06))
row("趋势波动率", lambda: TrendVol())
