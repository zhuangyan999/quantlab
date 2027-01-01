"""交易笔记（journal.py）测试：新增 / 标签过滤 / 计数 / 删除。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.account import journal


class TestJournal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(journal, "FILE", Path(self.tmp.name) / "journal.json")
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_empty(self):
        st = journal.state()
        self.assertEqual(st["total"], 0)
        self.assertEqual(st["counts"], {t: 0 for t in journal.TAGS})

    def test_add_and_counts(self):
        r = journal.add("按计划降到 1.0 倍杠杆", date="2027-01-05", tags=["纪律", "计划", "不存在"])
        self.assertTrue(r["ok"])
        self.assertEqual(r["note"]["tags"], ["纪律", "计划"])
        journal.add("追高被套了", date="2027-01-06", tags=["失误", "情绪"])
        st = journal.state()
        self.assertEqual(st["total"], 2)
        self.assertEqual(st["counts"]["纪律"], 1)
        self.assertEqual(st["counts"]["失误"], 1)
        self.assertEqual(st["notes"][0]["date"], "2027-01-06")      # 新日期在前

    def test_empty_text_rejected(self):
        self.assertIn("error", journal.add("   "))

    def test_delete(self):
        note = journal.add("一条笔记")["note"]
        self.assertTrue(journal.remove(note["id"])["ok"])
        self.assertEqual(journal.state()["total"], 0)
        self.assertIn("error", journal.remove("nope"))

    def test_text_truncated(self):
        note = journal.add("x" * 3000)["note"]
        self.assertEqual(len(note["text"]), 2000)

    def test_filter_and_export(self):
        journal.add("按计划降到 1 倍杠杆", date="2027-01-05", tags=["纪律"])
        journal.add("追高被套，情绪失控", date="2027-01-06", tags=["失误", "情绪"])
        self.assertEqual(len(journal.filter_notes(tag="纪律")), 1)
        self.assertEqual(len(journal.filter_notes(q="杠杆")), 1)
        self.assertEqual(len(journal.filter_notes(tag="失误", q="情绪")), 1)
        self.assertEqual(len(journal.filter_notes(tag="计划")), 0)
        md = journal.to_markdown(tag="纪律")
        self.assertIn("# QuantLab 交易笔记", md)
        self.assertIn("2027-01-05", md)
        self.assertIn("`#纪律`", md)
        self.assertNotIn("追高被套", md)
        self.assertIn("标签 纪律 · 1 条", md)
        self.assertIn("示例数据 · 非真实收入", md)
        self.assertIn("没有符合条件", journal.to_markdown(tag="计划"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
