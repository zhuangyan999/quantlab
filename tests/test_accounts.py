"""多账户（新建 / 切换 / 删除 / 并排对比）测试，全部落临时目录，不碰真实账户。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.account import accounts


class TestAccounts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.patches = [
            mock.patch.object(accounts, "META_FILE", root / "paper_accounts.json"),
            mock.patch.object(accounts, "RUNS_DIR", root / "runs"),
            mock.patch.object(accounts, "ACCOUNT_DIR", root / "runs" / "paper_accounts"),
            mock.patch.object(accounts, "DATA_DIR", root / "data"),
        ]
        for p in self.patches:
            p.start()
        (root / "runs").mkdir(parents=True, exist_ok=True)
        self.root = root

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_default_account(self):
        meta = accounts.ensure()
        self.assertEqual(meta["active"], "main")
        self.assertEqual(meta["items"][0]["id"], "main")
        self.assertEqual(accounts.name_of("main"), "主账户")
        self.assertAlmostEqual(accounts.initial_of("main"), 1_000_000.0)

    def test_create_and_switch(self):
        item = accounts.create("激进实验", 500_000)
        self.assertEqual(item["id"], "a1")
        self.assertTrue(accounts.exists("a1"))
        self.assertAlmostEqual(accounts.initial_of("a1"), 500_000.0)
        self.assertTrue(accounts.set_active("a1"))
        self.assertEqual(accounts.ensure()["active"], "a1")
        self.assertFalse(accounts.set_active("不存在"))

    def test_create_defaults(self):
        item = accounts.create("", 0)
        self.assertEqual(item["name"], "新账户")
        self.assertAlmostEqual(item["initial"], 1_000_000.0)
        item2 = accounts.create("第二个", 0)
        self.assertEqual(item2["id"], "a2")

    def test_rename(self):
        accounts.create("甲", 0)
        self.assertTrue(accounts.rename("a1", "乙")["ok"])
        self.assertEqual(accounts.name_of("a1"), "乙")
        self.assertFalse(accounts.rename("a1", "")["ok"])
        self.assertFalse(accounts.rename("nope", "丙")["ok"])

    def test_remove_rules(self):
        self.assertFalse(accounts.remove("main")["ok"])
        accounts.create("临时", 0)
        accounts.set_active("a1")
        self.assertFalse(accounts.remove("a1")["ok"])
        accounts.set_active("main")
        self.assertTrue(accounts.remove("a1")["ok"])
        self.assertFalse(accounts.exists("a1"))
        self.assertFalse(accounts.remove("a1")["ok"])

    def test_record_point(self):
        accounts.create("甲", 0)
        accounts.record_point("a1", "2027-01-05", 1_010_000)
        accounts.record_point("a1", "2027-01-05", 1_020_000)
        accounts.record_point("a1", "2027-01-06", 1_030_000)
        series = accounts.ensure()["items"][1]["series"]
        self.assertEqual([r["date"] for r in series], ["2027-01-05", "2027-01-06"])
        self.assertAlmostEqual(series[0]["equity"], 1_020_000.0)

    def test_summary_rows(self):
        accounts.create("小账户", 500_000)
        (self.root / "runs").mkdir(parents=True, exist_ok=True)
        (self.root / "runs" / "paper_account.json").write_text(
            json.dumps({"cash": 900_000.0}), encoding="utf-8")
        (accounts.state_path("a1")).write_text(json.dumps({"cash": 550_000.0}), encoding="utf-8")
        rows = accounts.summary_rows({})
        by_id = {r["id"]: r for r in rows}
        self.assertTrue(by_id["main"]["active"])
        self.assertAlmostEqual(by_id["main"]["equity"], 900_000.0)
        self.assertAlmostEqual(by_id["main"]["ret"], -0.1, places=4)
        self.assertAlmostEqual(by_id["a1"]["equity"], 550_000.0)
        self.assertAlmostEqual(by_id["a1"]["ret"], 0.1, places=4)
        self.assertEqual(by_id["a1"]["positions"], 0)
        self.assertAlmostEqual(by_id["a1"]["pnl"], 50_000.0)

    def test_history_backfill(self):
        (self.root / "data").mkdir(parents=True, exist_ok=True)
        (self.root / "data" / "equity_history.json").write_text(json.dumps([
            {"date": "2026-12-31", "equity": 1_010_000},
            {"date": "2027-01-04", "equity": 1_020_000}]), encoding="utf-8")
        row = next(r for r in accounts.summary_rows({}) if r["id"] == "main")
        self.assertEqual([p["date"] for p in row["series"]], ["2026-12-31", "2027-01-04"])
        self.assertAlmostEqual(row["series"][-1]["equity"], 1_020_000.0)

    def test_clone_state(self):
        from quantlab.account.portfolio import Account
        from quantlab.config import SimConfig
        from quantlab.market.orders import Side

        sym = "600519.SH"
        px = 1500.0
        acc = Account(SimConfig(init_cash=1_000_000))
        acc.order(sym, Side.BUY, 200, px, "2027-01-01 00:00:00")
        acc.order("000001.SZ", Side.BUY, 2000, 12.0, "2027-01-01 00:00:00")
        prices = {sym: px, "000001.SZ": 12.0}
        state = acc.to_state()
        out = accounts.clone_state(state, 500_000, prices)
        pos = out.get("positions") or {}
        # 本金缩到一半，持仓股数也大致缩到一半（按整手取整）
        self.assertEqual(pos[sym]["qty"], 100.0)
        self.assertEqual(pos["000001.SZ"]["qty"], 1000.0)
        self.assertLess(out["cash"], 500_000)
        self.assertEqual(accounts.clone_state({}, 100_000, prices).get("positions"), {})

    def test_summary_empty_account_file(self):
        accounts.create("空账户", 200_000)
        rows = accounts.summary_rows({})
        row = next(r for r in rows if r["name"] == "空账户")
        self.assertAlmostEqual(row["equity"], 200_000.0)
        self.assertAlmostEqual(row["ret"], 0.0)


if __name__ == "__main__":
    unittest.main()
