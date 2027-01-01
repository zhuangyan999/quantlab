"""训练迭代台：滚动训练 → 样本外 IC → 组合回测。

    python tools/train.py                # 默认网格
    python tools/train.py --quick        # 少量配置
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from quantlab.config import SimConfig
from quantlab.data.fetch import load_universe_daily
from quantlab.engine.backtest import Backtester
from quantlab.ml.model import RidgeModel, build_panel, predict_at, rank_ic, stack_samples
from quantlab.strategy.learned import LearnedAlpha
from quantlab.strategy.library import REGISTRY  # noqa: F401  (确保策略可注册)

DATA = load_universe_daily(start="2023-01-01")
PANEL = build_panel(DATA)
DATES = PANEL["px"].index
SYMS = list(PANEL["px"].columns)


def walk_forward(horizon=10, train_days=250, alpha=3.0, step=20,
                 start_idx=250, end_idx=None) -> dict:
    end_idx = end_idx or len(DATES) - horizon - 1
    ics, rows = [], []
    for i in range(start_idx, end_idx, step):
        d = DATES[i]
        tr_dates = DATES[max(0, i - horizon - train_days): i - horizon]
        X, y, _ = stack_samples(PANEL, tr_dates, SYMS, horizon)
        if len(y) < 300:
            continue
        m = RidgeModel(alpha=alpha).fit(X, y)
        pred = predict_at(PANEL, d, SYMS, m).dropna()
        fwd = (PANEL["px"].shift(-horizon) / PANEL["px"] - 1).loc[d].dropna()
        ic = rank_ic(pred, fwd)
        if np.isfinite(ic):
            ics.append(ic)
            rows.append({"date": str(d)[:10], "ic": round(ic, 4),
                         "n": len(pred), "r2": round(m.r2(X, y), 4)})
    ics_arr = np.array(ics)
    return {
        "n_folds": len(ics_arr),
        "ic": float(ics_arr.mean()) if len(ics_arr) else float("nan"),
        "ic_std": float(ics_arr.std(ddof=1)) if len(ics_arr) > 2 else float("nan"),
        "icir": float(ics_arr.mean() / ics_arr.std(ddof=1)) if len(ics_arr) > 2 and ics_arr.std(ddof=1) > 1e-9 else 0.0,
        "pos": float((ics_arr > 0).mean()) if len(ics_arr) else float("nan"),
        "rows": rows[-8:],
    }


def run_grid(quick: bool) -> dict:
    configs = [
        ("h10/a3/250d", dict(horizon=10, alpha=3.0, train_days=250)),
        ("h10/a10/250d", dict(horizon=10, alpha=10.0, train_days=250)),
        ("h5/a3/250d", dict(horizon=5, alpha=3.0, train_days=250)),
        ("h20/a3/400d", dict(horizon=20, alpha=3.0, train_days=400)),
    ]
    if not quick:
        configs += [
            ("h20/a10/400d", dict(horizon=20, alpha=10.0, train_days=400)),
            ("h10/a1/400d", dict(horizon=10, alpha=1.0, train_days=400)),
        ]
    results = {}
    print(f"{'配置':<16}{'折数':>5}{'平均IC':>9}{'ICIR':>7}{'正IC率':>8}")
    for name, kw in configs:
        r = walk_forward(**kw)
        results[name] = {**r, "params": kw}
        print(f"{name:<16}{r['n_folds']:>5}{r['ic']:>9.4f}{r['icir']:>7.2f}{r['pos']:>8.1%}", flush=True)
    best = max(results.items(), key=lambda kv: kv[1]["icir"])
    print(f"\n最佳配置: {best[0]}  IC={best[1]['ic']:.4f} ICIR={best[1]['icir']:.2f}")
    for row in best[1]["rows"]:
        print("   ", row)
    return {"all": results, "best": best[0], "params": best[1]["params"]}


def backtest_learned(params: dict) -> dict:
    cfg = SimConfig(init_cash=1_000_000, max_gross_leverage=1.9, allow_short=True)
    strat = LearnedAlpha(ridge_alpha=params["alpha"], horizon=params["horizon"],
                         train_days=params["train_days"])
    res = Backtester(strat, DATA, cfg, start="2024-03-01").run()
    m = res.metrics
    print(f"\n组合回测（学习型选股）: 收益 {m['total_return']:.1%} 年化 {m['cagr']:.1%} "
          f"夏普 {m['sharpe']:.2f} 回撤 {m['max_drawdown']:.1%} 换手 {m['turnover_x']:.1f}x")
    print(f"  训练次数 {len(strat.fits)}，最后系数 {strat.fits[-1]['coef'] if strat.fits else '-'}")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = run_grid(args.quick)
    backtest_learned(out["params"])
