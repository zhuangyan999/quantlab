"""AI 策略：用 DeepSeek 做资产配置/择时的"慢层"，输出目标权重。

约束：
- 权重必须落在白名单标的内，总杠杆受配置限制；
- 失败或超时自动回退到动量基线，保证回测可复现；
- 每 N 个交易日才调用一次（默认 10 日），并做快照缓存。
"""
from __future__ import annotations

import json

import numpy as np

from ..strategy.base import Strategy
from .deepseek import DeepSeekClient

SYSTEM = """你是一个多市场（A股/港股/美股）量化组合经理。
根据给定的标的近期表现与波动，输出下一期目标权重。
只输出 JSON：{"weights": {"代码": 权重, ...}, "regime": "risk_on|risk_off|neutral", "note": "简短理由"}
规则：
- 权重之和的绝对值不超过 1.5（允许做空与杠杆）；
- 只能使用给定代码；
- 单标的权重绝对值不超过 0.6；
- 偏好风险调整后收益高的标的，回避波动率异常高的标的。"""


class AIDirector(Strategy):
    name = "DeepSeek 配置官"
    description = "每 N 日调用 DeepSeek，根据动量/波动快照输出多空目标权重。"

    def __init__(self, every: int = 10, gross: float = 0.9, allow_short: bool = True,
                 symbols: list[str] | None = None, client: DeepSeekClient | None = None):
        self.every = every
        self.gross = gross
        self.allow_short = allow_short
        self.symbols = symbols
        self.client = client or DeepSeekClient()
        self.online = {"calls": 0, "fallback": 0, "cache": 0}

    def setup(self, data):
        super().setup(data)
        self._last = -10**6

    def _features(self, ctx) -> dict:
        out = {}
        for s in self.symbols or ctx.symbols:
            if not ctx.has(s):
                continue
            c = ctx.close(s, 61)
            if len(c) < 61:
                continue
            r20 = c[-1] / c[-21] - 1
            r60 = c[-1] / c[0] - 1
            vol = float(np.std(np.diff(c[-61:]) / c[-61:-1]) * np.sqrt(252))
            out[s] = {"ret20": round(float(r20), 4), "ret60": round(float(r60), 4),
                      "vol": round(vol, 4)}
        return out

    def _fallback_weights(self, feats: dict) -> dict[str, float]:
        ranked = sorted(feats.items(), key=lambda kv: kv[1]["ret60"] / max(kv[1]["vol"], 1e-6), reverse=True)
        n = max(1, len(ranked))
        w = self.gross / max(1, min(len(ranked), 6))
        out = {}
        for i, (s, _) in enumerate(ranked[:6]):
            out[s] = w if i < 3 else (-w * 0.6 if self.allow_short else 0.0)
        return out

    def on_bar(self, ctx):
        if ctx.i - getattr(self, "_last", -10**6) < self.every:
            return
        self._last = ctx.i
        feats = self._features(ctx)
        if len(feats) < 3:
            return
        weights = None
        if self.client.available:
            snap = {"date": str(ctx.date.date()), "market": "CN/HK/US",
                    "universe": feats, "current_weights": {
                        s: round(ctx.weight(s), 3) for s in feats}}
            try:
                obj = self.client.ask_json(
                    SYSTEM, json.dumps(snap, ensure_ascii=False), max_tokens=700, temperature=0.2,
                    cache_key="director|" + json.dumps({k: v["ret60"] for k, v in feats.items()}, sort_keys=True))
                raw = obj.get("weights") or {}
                weights = {s: float(np.clip(v, -0.6, 0.6)) for s, v in raw.items() if s in feats}
                if len(weights) < 2:
                    weights = None
                else:
                    self.online["calls"] += 1
            except Exception:  # noqa: BLE001
                weights = None
        if weights is None:
            weights = self._fallback_weights(feats)
            self.online["fallback"] += 1
        total = sum(abs(v) for v in weights.values())
        cap = self.gross
        if total > cap:
            weights = {k: v * cap / total for k, v in weights.items()}
        ctx.log(f"AI 调仓 {len(weights)} 只，总杠杆 {sum(abs(v) for v in weights.values()):.2f}")
        for s in feats:
            ctx.target_weight(s, weights.get(s, 0.0), tag="ai_rebalance")
