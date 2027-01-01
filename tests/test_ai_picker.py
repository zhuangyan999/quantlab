"""AI 选股官（自然语言 → 因子权重）的规则与解析测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.ai import llm
from quantlab.market import ai_picker, factors


class TestJsonExtract(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(llm.extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_json(self):
        got = llm.extract_json('好的\n```json\n{"weights": {"mom20": 1}}\n```\n')
        self.assertEqual(got, {"weights": {"mom20": 1}})

    def test_surrounding_prose(self):
        got = llm.extract_json('结果是 {"markets": "CN", "top": 8} 完毕')
        self.assertEqual(got["markets"], "CN")

    def test_garbage(self):
        self.assertIsNone(llm.extract_json("no json here"))
        self.assertIsNone(llm.extract_json(""))


class TestNormalise(unittest.TestCase):
    def test_drops_unknown_and_clamps(self):
        got = ai_picker._normalise({"weights": {"mom20": 9, "bogus": 1, "vol20": -2}, "markets": "us", "top": 99}, None)
        self.assertEqual(got["weights"], {"mom20": 3.0, "vol20": 0.0})
        self.assertEqual(got["markets"], "US")
        self.assertEqual(got["top"], 30)

    def test_all_zero_rejected(self):
        self.assertIsNone(ai_picker._normalise({"weights": {"mom20": 0}}, None))

    def test_a_share_alias(self):
        got = ai_picker._normalise({"weights": {"mom20": 1}, "markets": "A股"}, None)
        self.assertEqual(got["markets"], "CN")

    def test_top_override_from_request(self):
        got = ai_picker._normalise({"weights": {"mom20": 1}, "top": 20}, 8)
        self.assertEqual(got["top"], 8)


class TestLocalRules(unittest.TestCase):
    def test_steady_keyword(self):
        got = ai_picker._local("想要几只稳健抗跌的票", None)
        self.assertGreater(got["weights"]["vol20"], got["weights"].get("mom20", 0))
        self.assertEqual(sorted(got["weights"]), sorted(set(got["weights"])))

    def test_market_and_top(self):
        got = ai_picker._local("美股里强势突破的，前 6 只", None)
        self.assertEqual(got["markets"], "US")
        self.assertEqual(got["top"], 6)

    def test_default_weights_when_no_keyword(self):
        got = ai_picker._local("随便看看", None)
        self.assertEqual(got["weights"], {k: float(m["default"]) for k, m in factors.FACTORS.items()})

    def test_all_keys_are_known_factors(self):
        for words, w, _ in ai_picker.LOCAL_RULES:
            for k in w:
                self.assertIn(k, factors.FACTORS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
