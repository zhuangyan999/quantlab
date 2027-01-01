"""策略研究台：参数网格 + 样本内/外对比。

    python tools/research.py            # 默认网格
    python tools/research.py --quick    # 只看几组
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.strategy.advanced import MultiFactor, RiskParity, TrendVol
from quantlab.strategy.library import BuyHold, DualMA

DATA = load_universe_daily(start="2023-01-01")
SPLITS = [("样本内 23-01~24-12", "2023-01-01", "2024-12-31"),
          ("样本外 25-01~26-11", "2025-01-01", "2026-11-06")]
CFG = SimConfig(init_cash=1_000_000, max_gross_leverage=1.8, allow_short=True)


def run(strat, start, end, data=None):
    bt = Backtester(strat, data or DATA, CFG, start=start, end=end)
    return bt.run()


def line(name, res, secs):
    m = res.metrics
    return (f"{name:<30} {m['total_return']:>8.1%} {m['cagr']:>7.1%} {m['sharpe']:>6.2f} "
            f"{m['max_drawdown']:>7.1%} {m['turnover_x']:>6.1f}x {m['fees']/1e4:>6.1f}万 "
            f"{m['alpha_vs_bench']:>8.1%} {secs:>4.1f}s")


def evaluate(strategies, data=None, title=""):
    print(f"\n{'='*104}\n{title}\n{'='*104}")
    print(f"{'策略':<30} {'收益':>8} {'年化':>7} {'夏普':>6} {'回撤':>7} {'换手':>7} {'费用':>7} {'超额':>8}")
    for name, maker in strategies:
        for sname, s, e in SPLITS:
            t0 = time.time()
            res = run(maker(), s, e, data)
            print(line(f"{name} | {sname[:6]}", res, time.time() - t0), flush=True)


def grid(quick: bool):
    evaluate([
        ("等权买入持有", lambda: BuyHold()),
        ("双均线20/60", lambda: DualMA(20, 60, gross=0.9)),
    ], title="基线")

    evaluate([
        ("多因子 T6 120d", lambda: MultiFactor(top_n=6, lookback=120, rebalance=10)),
        ("多因子 T4 120d", lambda: MultiFactor(top_n=4, lookback=120, rebalance=10)),
        ("多因子 T8 120d", lambda: MultiFactor(top_n=8, lookback=120, rebalance=10)),
        ("多因子 T6 60d", lambda: MultiFactor(top_n=6, lookback=60, rebalance=5)),
        ("多因子 T6 250d", lambda: MultiFactor(top_n=6, lookback=250, rebalance=20)),
    ], title="多因子选股")

    evaluate([
        ("趋势波动率 20/100", lambda: TrendVol(20, 100, rebalance=5)),
        ("趋势波动率 10/60", lambda: TrendVol(10, 60, rebalance=5)),
        ("趋势波动率 20/200", lambda: TrendVol(20, 200, rebalance=10)),
        ("风险平价 12", lambda: RiskParity(rebalance=20)),
    ], title="趋势 / 风险平价")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    grid(ap.parse_args().quick)
