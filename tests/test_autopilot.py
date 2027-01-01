"""自动跟单 / 权益复盘快照的持久化与配置校验测试（不联网、不依赖真实行情）。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.account import autopilot, equity


class FakeAccount:
    def __init__(self, equity_value=1_000_000.0):
        self.equity_value = equity_value
        self.cash = 0.0
        self.positions = {}

    def summary(self):
        return {"equity": self.equity_value, "cash": self.cash, "gross": self.equity_value * 0.9,
                "leverage": 0.9, "positions": len(self.positions)}


def make_app(eq=1_000_000.0, day="2027-01-05"):
    acc = FakeAccount(eq)
    return SimpleNamespace(account=acc, live=SimpleNamespace(date=day, prices={}), prices={})


class TestEquity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(equity, "FILE", Path(self.tmp.name) / "equity_history.json")
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_empty(self):
        self.assertTrue(equity.summary()["empty"])

    def test_record_and_stats(self):
        equity.record(make_app(1_000_000, "2027-01-05"), source="day")
        equity.record(make_app(1_020_000, "2027-01-06"), source="day")
        equity.record(make_app(1_010_000, "2027-01-07"), source="autopilot")
        s = equity.summary()
        st = s["stats"]
        self.assertEqual(st["days"], 2)
        self.assertEqual(st["total_pnl"], 10000.0)
        self.assertAlmostEqual(st["total_return"], 0.01, places=4)
        self.assertEqual(st["win_days"], 1)
        self.assertEqual(st["loss_days"], 1)
        self.assertAlmostEqual(st["max_drawdown"], -0.0098039, places=5)
        self.assertEqual(s["rows"][-1]["source"], "autopilot")

    def test_same_day_overwrites_and_recomputes_next(self):
        equity.record(make_app(1_000_000, "2027-01-05"), source="day")
        equity.record(make_app(1_000_000, "2027-01-06"), source="day")
        equity.record(make_app(1_050_000, "2027-01-05"), source="manual")   # 回改第一天
        rows = equity.summary()["rows"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["pnl"], -50000.0)   # 第二天的盈亏跟着重算


class TestAutopilotConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(autopilot, "FILE", Path(self.tmp.name) / "autopilot.json")
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_defaults(self):
        st = autopilot.state()
        self.assertFalse(st["config"]["enabled"])
        self.assertEqual(st["config"]["top"], 5)

    def test_configure_clamps(self):
        cfg = autopilot.configure({"enabled": True, "top": 99, "leverage": 9,
                                   "weights": {"mom20": 5, "bogus": 1, "vol20": -3}})["config"]
        self.assertTrue(cfg["enabled"])
        self.assertEqual(cfg["top"], 20)
        self.assertEqual(cfg["leverage"], 3.0)
        self.assertEqual(cfg["weights"], {"mom20": 3.0, "vol20": 0.0})

    def test_disabled_run_skips(self):
        res = autopilot.run_once(make_app())
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("skipped"))

    def test_run_closes_old_and_buys_picks(self):
        autopilot.configure({"enabled": True, "top": 2, "leverage": 1.0})
        app = make_app()
        app.account.positions = {"OLD.SH": SimpleNamespace(qty=100.0)}
        app.live.prices = {"OLD.SH": 10.0}
        scan = {"rows": [{"symbol": "A.SH", "name": "甲", "score": 80},
                         {"symbol": "B.SH", "name": "乙", "score": 70}], "secs": 0.1}
        plan = {"orders": [{"symbol": "A.SH", "side": "BUY", "qty": 100, "price": 10.0, "notional": 1000.0},
                           {"symbol": "B.SH", "side": "BUY", "qty": 100, "price": 20.0, "notional": 2000.0}],
                "buy_notional": 3000.0, "sell_notional": 0.0}
        seen = {}

        def fake_exec(_app, orders, lock=None):
            seen["orders"] = orders
            return {"ok": True, "filled": len(orders), "fills": [{"symbol": o["symbol"], "side": o["side"],
                                                                  "qty": o["qty"], "price": o["price"]} for o in orders],
                    "errors": []}

        with mock.patch.object(autopilot.factors, "screen", return_value=scan), \
                mock.patch.object(autopilot.rebalance, "plan", return_value=plan), \
                mock.patch.object(autopilot.rebalance, "execute", side_effect=fake_exec), \
                mock.patch.object(autopilot.equity, "record", return_value={}):
            res = autopilot.run_once(app, trigger="test")
        self.assertTrue(res["ok"])
        orders = seen["orders"]
        self.assertEqual(orders[0]["symbol"], "OLD.SH")        # 旧持仓先平
        self.assertEqual(orders[0]["side"], "SELL")
        self.assertTrue(orders[0].get("close"))
        self.assertEqual([o["symbol"] for o in orders[1:]], ["A.SH", "B.SH"])
        self.assertEqual(res["run"]["filled"], 3)
        self.assertEqual(autopilot.state()["runs"][0]["trigger"], "test")

    def test_all_rejected_reports_error(self):
        autopilot.configure({"enabled": True, "top": 1, "leverage": 1.0})
        scan = {"rows": [{"symbol": "A.SH", "name": "甲", "score": 80}], "secs": 0.1}
        plan = {"orders": [{"symbol": "A.SH", "side": "BUY", "qty": 100, "price": 10.0, "notional": 1000.0}]}
        bad = {"ok": False, "filled": 0, "fills": [], "errors": [{"symbol": "A.SH", "error": "LEVERAGE"}]}
        with mock.patch.object(autopilot.factors, "screen", return_value=scan), \
                mock.patch.object(autopilot.rebalance, "plan", return_value=plan), \
                mock.patch.object(autopilot.rebalance, "execute", return_value=bad), \
                mock.patch.object(autopilot.equity, "record", return_value={}):
            res = autopilot.run_once(make_app(), force=True)
        self.assertFalse(res["ok"])
        self.assertIn("LEVERAGE", res["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
