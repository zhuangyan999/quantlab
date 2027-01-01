"""每日盘后报告：新增「七、自动跟单与筛选规则」段落的拼装测试（不依赖真实行情）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.account import autopilot
from quantlab.data import quality, reports
from quantlab.market import alerts, screen_rules


class FakeAccount:
    def mark(self, prices):
        pass

    def summary(self):
        return {"equity": 1_000_000.0, "cash": 0.0, "long_mv": 900_000.0, "gross": 900_000.0,
                "leverage": 0.9, "positions": 0}

    def positions_list(self):
        return []


def make_app():
    return SimpleNamespace(account=FakeAccount(), prices={}, names={}, live=SimpleNamespace(date="2027-01-05"),
                           last_backtest=None, last_portfolio=None)


class TestReportSections(unittest.TestCase):
    def test_new_section_lists_autopilot_and_rules(self):
        day = "2027-01-05"
        ap_state = {
            "config": {"enabled": True, "top": 5, "leverage": 1.0},
            "runs": [{"ts": f"{day} 16:40:00", "trigger": "day", "filled": 2, "equity_after": 1_012_345.0,
                      "picks": [{"symbol": "A.SH", "name": "甲"}, {"symbol": "B.SH", "name": "乙"}]}],
            "last": {"ts": f"{day} 16:40:00"},
        }
        sr_state = {"rules": [{"id": "r1"}], "total": 1, "events": [
            {"ts": f"{day} 16:41:00", "rule": "强势低波", "matched": 3, "names": ["甲", "乙", "丙"]}]}
        q = {"score": 99.0, "grade": "优秀", "as_of": "2027-01-05", "issues_total": 0, "stale": 0, "gaps": 0, "jumps": 0}
        with mock.patch.object(autopilot, "state", return_value=ap_state), \
                mock.patch.object(screen_rules, "state", return_value=sr_state), \
                mock.patch.object(alerts, "state", return_value={"rules": [], "events": []}), \
                mock.patch.object(quality, "analyse", return_value=q):
            rep = reports.build(make_app(), day)
        md = rep["md"]
        self.assertIn("## 七、自动跟单与筛选规则", md)
        self.assertIn("自动跟单：已开启 · 取前 5 只 · 目标杠杆 1.0 · 今日运行 1 次", md)
        self.assertIn("成交 2 笔 · 运行后权益 1,012,345 元 · 入选 甲、乙", md)
        self.assertIn("筛选规则：1 条 · 今日命中 1 次", md)
        self.assertIn("强势低波 命中 3 只：甲、乙、丙", md)
        self.assertIn("跟单", rep["sections"])
        self.assertIn("规则", rep["sections"])
        self.assertIn("不代表真实收入", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
