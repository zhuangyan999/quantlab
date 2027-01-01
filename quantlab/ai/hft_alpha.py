"""DeepSeek 高频慢层：把微观结构快照交给大模型，输出方向倾斜与市场状态。

设计要点：
- 只做"倾斜"（tilt）不做逐笔定价，执行仍由本地微观结构 alpha 完成；
- 结果按快照哈希缓存，重复回测零额外成本；
- 任何异常都回退到本地信号，绝不阻塞撮合。
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from ..data.universe import BY_SYMBOL
from .deepseek import DeepSeekClient

SYSTEM = """你是一家中高频做市台的量化研究员，负责给出"慢层"方向倾斜。
你只能看到最近一段行情的压缩快照，任务是判断未来几分钟的微观方向与市场状态。
必须只输出 JSON，字段：
{"tilt": -1..1 的数（正=看涨，负=看跌，0=中性）,
 "confidence": 0..1,
 "regime": "trend_up"|"trend_down"|"mean_revert"|"quiet"|"volatile",
 "reason": "不超过 20 字的中文理由"}
判断原则：盘口失衡与主动买盘强 -> 正倾斜；价差扩大、波动放大 -> 降低 confidence；
库存已经很大时倾向给反向倾斜以帮助减仓。不要给出确定性承诺。"""


class DeepSeekAlpha:
    def __init__(self, client: DeepSeekClient | None = None, min_interval: float = 0.8,
                 local=None, cache: bool = True):
        self.client = client or DeepSeekClient()
        self.min_interval = min_interval
        self.local = local
        self.cache = cache
        self._last_call = 0.0
        self._fail_streak = 0

    def decide(self, snap: dict) -> dict:
        if not self.client.available or self._fail_streak >= 3:
            return self._fallback(snap, "no_client" if not self.client.available else "circuit_open")
        # 限流：两次真实调用之间至少 min_interval 秒（缓存命中不受限）
        key = self._key(snap)
        cached = self.client._cache.get(hashlib.sha1((self.client.model + "|" + key).encode()).hexdigest())
        if cached:
            self.client.stats.cached += 1
            out = dict(cached)
            out["source"] = "cache"
            return out
        now = time.time()
        if now - self._last_call < self.min_interval:
            return self._fallback(snap, "throttled")
        self._last_call = now
        user = "行情快照：\n" + json.dumps(snap, ensure_ascii=False, sort_keys=True)
        try:
            obj = self.client.ask_json(SYSTEM, user, max_tokens=180, temperature=0.1, cache_key=key)
            tilt = float(np.clip(float(obj.get("tilt", 0.0)), -1, 1))
            out = {
                "tilt": tilt,
                "confidence": float(np.clip(float(obj.get("confidence", 0.3)), 0, 1)),
                "regime": str(obj.get("regime", "quiet"))[:20],
                "reason": str(obj.get("reason", ""))[:40],
                "source": "deepseek",
            }
            self._fail_streak = 0
            return out
        except Exception:  # noqa: BLE001
            self._fail_streak += 1
            return self._fallback(snap, "api_error")

    def _fallback(self, snap: dict, why: str) -> dict:
        tilt = 0.0
        if self.local is not None:
            tilt = float(np.clip(self.local * 0.35, -1, 1))
        return {"tilt": tilt, "confidence": 0.0, "regime": "unknown",
                "reason": f"本地回退({why})", "source": "local_fallback"}

    @staticmethod
    def _key(snap: dict) -> str:
        keep = {k: round(v, 3) if isinstance(v, (int, float)) else v
                for k, v in snap.items() if k in
                ("symbol", "price", "ret_20", "spread_bps", "imbalance", "ofi", "vol_norm", "inventory")}
        return json.dumps(keep, sort_keys=True, ensure_ascii=False)
