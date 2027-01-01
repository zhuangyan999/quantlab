"""训练模块测试：岭回归能否学到已知关系、学习型策略是否下单。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.config import SimConfig
from quantlab.engine.backtest import Backtester
from quantlab.ml.model import RidgeModel, build_panel, rank_ic, stack_samples
from quantlab.strategy.learned import LearnedAlpha


class TestRidge(unittest.TestCase):
    def test_recovers_linear_relation(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(800, 3))
        true_w = np.array([1.5, -2.0, 0.5])
        y = X @ true_w + 0.3 + rng.normal(0, 0.05, 800)
        m = RidgeModel(alpha=0.01).fit(X, y)
        self.assertGreater(m.r2(X, y), 0.99)
        np.testing.assert_allclose(m.w / m.sd, true_w, atol=0.01)

    def test_rank_ic_direction(self):
        a = pd.Series([1, 2, 3, 4, 5, 6])
        b = pd.Series([2, 1, 4, 3, 6, 5])
        self.assertGreater(rank_ic(a, b), 0.8)
        self.assertLess(rank_ic(a, -b), -0.8)


def _panel(n=320, k=10):
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=n)
    data = {}
    names = ["600519.SH", "000001.SZ", "600036.SH", "601318.SH", "601899.SH",
             "00700.HK", "01810.HK", "AAPL.US", "NVDA.US", "MSFT.US"][:k]
    for i, s in enumerate(names):
        drift = 0.001 * (1 + (i % 3))
        close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.012, n)))
        vol = rng.lognormal(16, 0.3, n)
        data[s] = pd.DataFrame({
            "date": dates, "open": close * 0.998, "high": close * 1.01,
            "low": close * 0.99, "close": close, "volume": vol,
            "amount": close * vol, "vwap": close,
        })
    return data


class TestLearnedStrategy(unittest.TestCase):
    def test_panel_and_samples(self):
        data = _panel()
        panel = build_panel(data)
        dates = panel["px"].index[130:150]
        X, y, names = stack_samples(panel, dates, list(panel["px"].columns), horizon=5)
        self.assertGreater(len(y), 50)
        self.assertEqual(X.shape[1], 13)

    def test_strategy_trades(self):
        data = _panel()
        strat = LearnedAlpha(horizon=5, train_days=80, retrain=20, top_n=4,
                             rebalance=5, band=0.05, target_vol=0.12, max_leverage=1.0,
                             min_score=0.0)
        bt = Backtester(strat, data, SimConfig(init_cash=1_000_000, max_gross_leverage=1.2),
                        start="2024-09-02")
        res = bt.run()
        self.assertGreater(res.metrics["trades"], 3, res.errors)
        self.assertTrue(strat.fits, "应当至少训练一次")


if __name__ == "__main__":
    unittest.main(verbosity=2)
