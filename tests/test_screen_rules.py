"""自选筛选规则（screen_rules.py）测试：增删启停、检查与去重事件。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.market import screen_rules, screener


def fake_screen(filters, markets=None, top=10):
    return {"rows": [{"symbol": "A.SH", "name": "甲", "score": 1}, {"symbol": "B.US", "name": "乙"}],
            "matched": 2, "scanned": 10, "secs": 0.01}


class TestScreenRules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = mock.patch.object(screen_rules, "FILE", Path(self.tmp.name) / "rules.json")
        self.q = mock.patch.object(screen_rules.screener, "screen", side_effect=fake_screen)
        self.p.start(); self.q.start()

    def tearDown(self):
        self.p.stop(); self.q.stop()
        self.tmp.cleanup()

    def test_add_requires_valid_filters(self):
        self.assertIn("error", screen_rules.add("x", []))
        self.assertIn("error", screen_rules.add("x", [{"key": "bogus", "op": "gte", "value": 1}]))
        r = screen_rules.add("强势低波", [{"key": "mom20", "op": "gte", "value": 5}], ["CN"], 10)
        self.assertTrue(r["ok"])
        self.assertEqual(r["rule"]["markets"], ["CN"])
        self.assertEqual(screen_rules.state()["total"], 1)

    def test_check_records_and_dedupes(self):
        screen_rules.add("强势低波", [{"key": "mom20", "op": "gte", "value": 5}])
        d1 = screen_rules.check()
        self.assertEqual(d1["checked"], 1)
        self.assertEqual(d1["events"], 1)
        d2 = screen_rules.check()                     # 同样的命中集合不再重复记事件
        self.assertEqual(d2["events"], 0)
        d3 = screen_rules.check(force=True)
        self.assertEqual(d3["events"], 1)
        st = screen_rules.state()
        self.assertEqual(st["rules"][0]["last"]["matched"], 2)
        self.assertEqual(st["rules"][0]["last"]["symbols"], ["A.SH", "B.US"])
        self.assertEqual(len(st["events"]), 2)

    def test_toggle_skips_disabled(self):
        r = screen_rules.add("规则", [{"key": "vol20", "op": "lte", "value": 40}])["rule"]
        screen_rules.toggle(r["id"])
        self.assertFalse(screen_rules.state()["rules"][0]["enabled"])
        self.assertEqual(screen_rules.check()["checked"], 0)

    def test_remove(self):
        r = screen_rules.add("规则", [{"key": "vol20", "op": "lte", "value": 40}])["rule"]
        self.assertTrue(screen_rules.remove(r["id"])["ok"])
        self.assertIn("error", screen_rules.remove(r["id"]))
        self.assertEqual(screen_rules.state()["total"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
