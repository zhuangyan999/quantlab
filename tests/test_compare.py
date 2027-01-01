"""模拟盘 vs 回测对照（compare.py）测试：按日期对齐与按交易日序号回退。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.account import compare, equity


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "runs").mkdir()
        self.eq_file = root / "equity.json"
        self.p1 = mock.patch.object(equity, "FILE", self.eq_file)
        self.p2 = mock.patch.object(compare, "RUNS_DIR", root / "runs")
        self.p1.start(); self.p2.start()

    def tearDown(self):
        self.p1.stop(); self.p2.stop(); self.tmp.cleanup()

    def _write_snapshots(self, values):
        rows = [{"date": d, "equity": v, "cash": 0, "gross": 0, "leverage": 1.0, "positions": 1,
                 "pnl": 0, "pnl_pct": 0, "source": "manual", "ts": "2027-01-01 00:00:00"}
                for d, v in values]
        self.eq_file.write_text(json.dumps(rows), encoding="utf-8")

    def _write_run(self, dates, values):
        p = Path(self.p2.new) / "runs" / "20270101_000000_test.json"
        p = (Path(self.tmp.name) / "runs" / "20270101_000000_test.json")
        p.write_text(json.dumps({"name": "测试策略", "metrics": {}, "equity": [
            {"date": f"{d} 00:00:00", "equity": v} for d, v in zip(dates, values)]}), encoding="utf-8")

    def test_need_two_snapshots(self):
        self._write_snapshots([("2027-01-05", 100.0)])
        self.assertIn("error", compare.compare(None, 0))

    def test_date_aligned(self):
        self._write_snapshots([("2027-01-05", 100.0), ("2027-01-06", 102.0), ("2027-01-07", 101.0)])
        self._write_run(["2027-01-02", "2027-01-05", "2027-01-06", "2027-01-07"],
                        [90.0, 100.0, 104.0, 106.0])
        d = compare.compare(None, 0)
        self.assertTrue(d["ok"])
        self.assertEqual(d["days"], 3)
        self.assertEqual(d["align"], "按日期对齐")
        self.assertAlmostEqual(d["account_return"], 1.0, places=2)
        self.assertAlmostEqual(d["backtest_return"], 6.0, places=2)
        self.assertAlmostEqual(d["excess"], -5.0, places=2)
        self.assertEqual(d["rows"][0]["account"], 100.0)

    def test_index_fallback(self):
        self._write_snapshots([("2027-01-05", 100.0), ("2027-01-06", 103.0)])
        self._write_run(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"],
                        [50.0, 51.0, 52.0, 53.0])
        d = compare.compare(None, 0)
        self.assertTrue(d["ok"])
        self.assertIn("交易日序号", d["align"])
        self.assertEqual(d["days"], 2)
        self.assertAlmostEqual(d["backtest_return"], round((53.0 / 52.0 - 1) * 100, 2), places=2)

    def test_bad_index(self):
        self._write_snapshots([("2027-01-05", 100.0), ("2027-01-06", 101.0)])
        self._write_run(["2027-01-05", "2027-01-06"], [100.0, 101.0])
        self.assertIn("error", compare.compare(None, 5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
