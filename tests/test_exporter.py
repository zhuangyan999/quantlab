"""数据导出中心（CSV / JSON / ZIP）测试：不依赖真实行情与实盘数据。"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.data import exporter


class FakeAccount:
    fill_history = [{"ts": "2027-01-01 10:00:00", "symbol": "600519.SH", "side": "BUY",
                     "qty": 100, "price": 1500.0, "fee": 5.0, "tag": "manual"},
                    {"ts": "2027-01-02 10:00:00", "symbol": "00700.HK", "side": "SELL",
                     "qty": 200, "price": 300.0, "fee": 1.2, "tag": "rebalance"}]

    def mark(self, prices):
        pass

    def summary(self):
        return {"equity": 1_000_000.0, "cash": 100.0}

    def positions_list(self):
        return [{"symbol": "600519.SH", "name": "贵州茅台", "side": "LONG", "qty": 100.0,
                 "sellable": 100.0, "avg_cost": 1400.0, "last": 1500.0, "mv": 150000.0,
                 "unrealized": 10000.0}]


class TestExporter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "runs").mkdir()
        (root / "runs" / "20270101_100000_test.json").write_text(
            '{"name":"测试策略","metrics":{"total_return":0.12,"sharpe":1.5,"start":"2026-01-01","end":"2026-12-31"}}',
            encoding="utf-8")
        self.p_data = mock.patch.object(exporter, "DATA_DIR", root)
        self.p_runs = mock.patch.object(exporter, "RUNS_DIR", root / "runs")
        self.p_data.start()
        self.p_runs.start()
        self.app = SimpleNamespace(account=FakeAccount(), prices={}, live=SimpleNamespace(date="2027-01-02"))

    def tearDown(self):
        self.p_data.stop()
        self.p_runs.stop()
        self.tmp.cleanup()

    def test_csv_has_bom_and_header(self):
        body = exporter.to_csv(["时间", "代码"], [{"时间": "2027-01-01", "代码": "600519.SH"}])
        self.assertTrue(body.startswith(b"\xef\xbb\xbf"))
        text = body.decode("utf-8-sig")
        self.assertEqual(text.splitlines()[0], "时间,代码")
        self.assertEqual(text.splitlines()[1], "2027-01-01,600519.SH")

    def test_csv_quotes_commas(self):
        body = exporter.to_csv(["备注"], [{"备注": 'a,b "c"'}])
        self.assertIn('"a,b ""c"""', body.decode("utf-8-sig"))

    def test_datasets_cover_core_tables(self):
        ids = [d["id"] for d in exporter.datasets(self.app)]
        for want in ("positions", "fills", "equity", "autopilot", "alerts", "quality", "runs"):
            self.assertIn(want, ids)
        ds = {d["id"]: d for d in exporter.datasets(self.app)}
        self.assertEqual(len(ds["fills"]["rows"]), 2)
        self.assertEqual(ds["positions"]["rows"][0]["名称"], "贵州茅台")
        self.assertEqual(len(ds["runs"]["rows"]), 1)

    def test_build_file_formats(self):
        csv_body, name = exporter.build_file(self.app, "fills", "csv")
        self.assertTrue(name.endswith(".csv"))
        self.assertIn("600519.SH", csv_body.decode("utf-8-sig"))
        json_body, name = exporter.build_file(self.app, "fills", "json")
        self.assertTrue(name.endswith(".json"))
        self.assertIn("600519.SH", json_body.decode("utf-8"))
        self.assertIsNone(exporter.build_file(self.app, "bogus", "csv"))

    def test_zip_contains_all(self):
        body, name = exporter.build_zip(self.app)
        self.assertTrue(name.endswith(".zip"))
        z = zipfile.ZipFile(io.BytesIO(body))
        names = z.namelist()
        self.assertIn("README.txt", names)
        self.assertIn("fills.csv", names)
        self.assertIn("positions.json", names)
        self.assertIn("示例数据 · 非真实收入", z.read("README.txt").decode("utf-8"))

    def test_meta_links(self):
        m = exporter.meta(self.app)
        self.assertTrue(all(x["csv"].startswith("/api/export/") for x in m["datasets"]))
        self.assertEqual(m["zip"], "/api/export/all.zip")


if __name__ == "__main__":
    unittest.main(verbosity=2)
