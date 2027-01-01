"""回测压力测试 / 情景分析（stress.py）测试：用合成权益序列，验证方向与分布。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.engine import stress


def make_bt(n=120, seed=7):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0008, 0.01, size=n)
    eq = 1_000_000 * np.cumprod(1 + rets)
    rows = [{"date": f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}", "equity": float(v)} for i, v in enumerate(eq)]
    return {"name": "合成", "equity": rows,
            "metrics": {"total_return": float(eq[-1] / eq[0] - 1), "max_drawdown": -0.15, "sharpe": 0.9, "fees": 5000.0}}


class TestStress(unittest.TestCase):
    def test_no_backtest(self):
        self.assertIn("error", stress.analyse(None))
        self.assertIn("error", stress.analyse({"equity": [{"equity": 1}]}))

    def test_scenarios_direction(self):
        out = stress.analyse(make_bt(), paths=120)
        sc = {s["key"]: s for s in out["scenarios"]}
        base = out["base"]["total_return"]
        self.assertGreater(sc["drop_worst5"]["total_return"], base)     # 去掉最差 → 更好
        self.assertGreater(sc["drop_worst10"]["total_return"], sc["drop_worst5"]["total_return"])
        self.assertLess(sc["drop_best5"]["total_return"], base)         # 去掉最好 → 更差
        expect = ((1 + base / 100) * 0.8 - 1) * 100 - base          # 在原总收益上再叠一个 -20% 日
        self.assertAlmostEqual(sc["crash20"]["delta"], expect, delta=0.2)
        self.assertLess(sc["cost2x"]["total_return"], base)
        for k in ("drop_worst5", "vol15", "crash20"):
            self.assertIn("max_drawdown", sc[k])
            self.assertLessEqual(sc[k]["max_drawdown"], 0)

    def test_monte_carlo_shape(self):
        out = stress.analyse(make_bt(), paths=300)
        m = out["monte"]
        self.assertEqual(m["paths"], 300)
        self.assertEqual(len(m["hist"]), 9)
        self.assertLess(m["total_return_p5"], m["total_return_p50"])
        self.assertLess(m["total_return_p50"], m["total_return_p95"])
        self.assertTrue(0 <= m["loss_prob"] <= 100)
        self.assertTrue(m["dd_p50"] <= 0 and m["dd_p95"] <= m["dd_p50"])
        # 同样本量可复现
        again = stress.analyse(make_bt(), paths=300)
        self.assertEqual(again["monte"], m)


if __name__ == "__main__":
    unittest.main(verbosity=2)
