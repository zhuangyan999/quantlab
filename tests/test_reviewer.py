"""AI 复盘官（本地降级路径 + 事实汇总）测试。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.account import equity
from quantlab.ai import reviewer


class FakeAccount:
    def summary(self):
        return {"equity": 1_000_000.0, "leverage": 1.8, "positions": 0, "margin_debt": 0.0}

    def positions_list(self):
        return []


class TestReviewer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(equity, "FILE", Path(self.tmp.name) / "eq.json")
        self.patch.start()
        equity.record(SimpleNamespace(account=SimpleNamespace(summary=lambda: {"equity": 1_000_000.0, "cash": 0,
                                                                               "gross": 0, "leverage": 0, "positions": 0}),
                                      live=SimpleNamespace(date="2027-01-05")), source="day")
        equity.record(SimpleNamespace(account=SimpleNamespace(summary=lambda: {"equity": 1_020_000.0, "cash": 0,
                                                                               "gross": 0, "leverage": 0, "positions": 0}),
                                      live=SimpleNamespace(date="2027-01-06")), source="day")
        self.app = SimpleNamespace(account=FakeAccount(), live=SimpleNamespace(date="2027-01-06", prices={}),
                                   prices={}, last_backtest=None)

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_local_fallback(self):
        with mock.patch.object(reviewer, "llm") as fake_llm:
            fake_llm.available.return_value = False
            out = reviewer.review(self.app, use_ai=True)
        self.assertTrue(out["ok"])
        self.assertEqual(out["source"], "local")
        self.assertEqual(len(out["points"]), 3)
        self.assertTrue(out["advice"])
        self.assertAlmostEqual(out["facts"]["total_return_pct"], 2.0, places=2)
        self.assertIn("杠杆", out["points"][2])

    def test_facts_include_equity_and_autopilot(self):
        facts = reviewer._facts(self.app)
        self.assertEqual(facts["days"], 2)
        self.assertEqual(facts["equity"], 1_000_000.0)
        self.assertEqual(facts["leverage"], 1.8)
        self.assertIn("autopilot_runs", facts)

    def test_model_output_parsed(self):
        fake = {"ok": True, "text": '{"summary":"稳","points":["a","b","c","d"],"advice":["x"],"extra":1}', "secs": 1.2}
        with mock.patch.object(reviewer, "llm") as fake_llm:
            fake_llm.available.return_value = True
            fake_llm.ask.return_value = fake
            fake_llm.extract_json.return_value = {"summary": "稳", "points": ["a", "b", "c", "d"], "advice": ["x"]}
            out = reviewer.review(self.app)
        self.assertEqual(out["source"], "deepseek")
        self.assertEqual(len(out["points"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
