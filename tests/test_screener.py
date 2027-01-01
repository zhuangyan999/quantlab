"""组合条件筛选器（screener.py）测试：AND 过滤、单位换算、入参校验。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.market import screener

ROWS = [
    {"symbol": "A.SH", "name": "甲", "market": "CN", "sector": "行业1", "price": 10.0, "mom20": 0.08, "mom60": 0.12,
     "vol20": 0.30, "rsi14": 62.0, "volratio": 1.4, "maxdd60": -0.12, "near_high": -0.03, "ma20_dev": 0.02, "amount": 8e8},
    {"symbol": "B.SH", "name": "乙", "market": "CN", "sector": "行业2", "price": 20.0, "mom20": -0.02, "mom60": 0.05,
     "vol20": 0.45, "rsi14": 40.0, "volratio": 0.9, "maxdd60": -0.25, "near_high": -0.20, "ma20_dev": -0.03, "amount": 3e8},
    {"symbol": "C.US", "name": "丙", "market": "US", "sector": "行业3", "price": 30.0, "mom20": 0.15, "mom60": 0.20,
     "vol20": 0.38, "rsi14": 71.0, "volratio": 1.1, "maxdd60": -0.18, "near_high": -0.01, "ma20_dev": 0.05, "amount": 1.2e9},
]


class TestScreener(unittest.TestCase):
    def setUp(self):
        self.patch = mock.patch.object(screener.factors, "_raw_table", return_value=[dict(r) for r in ROWS])
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_no_filters(self):
        self.assertIn("error", screener.screen([]))
        self.assertIn("error", screener.screen([{"key": "bogus", "op": "gte", "value": 1}]))

    def test_and_filter(self):
        d = screener.screen([{"key": "mom20", "op": "gte", "value": 5}, {"key": "vol20", "op": "lte", "value": 40}])
        self.assertEqual(d["matched"], 2)                               # 甲与丙满足，乙 mom20 为负被滤掉
        self.assertEqual([r["symbol"] for r in d["rows"]], ["C.US", "A.SH"])   # 成交额更大排前面

    def test_percent_and_amount_units(self):
        d = screener.screen([{"key": "amount", "op": "gte", "value": 5}])
        self.assertEqual([r["symbol"] for r in d["rows"]], ["C.US", "A.SH"])
        self.assertEqual(d["filters"][0]["value"], 5e8)                 # 界面填 5 亿 → 5e8 元
        a = [r for r in d["rows"] if r["symbol"] == "A.SH"][0]
        self.assertAlmostEqual(a["values"]["mom20"], 8.0, places=2)     # 小数 → 百分数
        self.assertAlmostEqual(a["values"]["amount"], 8.0, places=2)    # 元 → 亿

    def test_lt_gt(self):
        d = screener.screen([{"key": "rsi14", "op": "lt", "value": 45}])
        self.assertEqual([r["symbol"] for r in d["rows"]], ["B.SH"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
