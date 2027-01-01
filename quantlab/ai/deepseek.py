"""DeepSeek 客户端：零依赖（urllib），带重试、限流、成本统计与缓存。"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from ..config import CACHE_DIR, deepseek_key, llm_endpoint

_ENDPOINT = llm_endpoint()
API_BASE = os.environ.get("DEEPSEEK_BASE_URL", _ENDPOINT[1])
DEFAULT_MODEL = os.environ.get("DEEPSEEK_MODEL", _ENDPOINT[2])


@dataclass
class AIStats:
    calls: int = 0
    cached: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        lat = self.latency_ms[-50:]
        return {
            "calls": self.calls, "cached": self.cached, "errors": self.errors,
            "tokens_in": self.prompt_tokens, "tokens_out": self.completion_tokens,
            "avg_latency_ms": round(sum(lat) / len(lat), 1) if lat else 0,
        }


class DeepSeekClient:
    def __init__(self, key: str | None = None, model: str = DEFAULT_MODEL,
                 base: str = API_BASE, timeout: float = 90.0, cache: bool = True):
        self.key = key or llm_endpoint()[0] or deepseek_key()
        self.model = model
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.cache_enabled = cache
        self.cache_file = CACHE_DIR / "ai_cache.json"
        self._cache: dict[str, dict] = {}
        self.stats = AIStats()
        if cache and self.cache_file.exists():
            try:
                self._cache = json.loads(self.cache_file.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                self._cache = {}

    # ---------------- 基础 ----------------
    @property
    def available(self) -> bool:
        return bool(self.key)

    def ping(self) -> dict:
        if not self.available:
            return {"ok": False, "error": "未找到大模型 API Key：设置环境变量 DEEPSEEK_API_KEY，或在项目根目录建 key.txt / key.json（本地模式可不用）"}
        t0 = time.time()
        try:
            txt = self.chat([{"role": "user", "content": "只回复 OK"}], max_tokens=8, temperature=0)
            return {"ok": True, "reply": (txt or "").strip()[:40],
                    "latency_ms": round((time.time() - t0) * 1000), "model": self.model}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def chat(self, messages: list[dict], max_tokens: int = 512, temperature: float = 0.2,
             json_mode: bool = False, retries: int = 3) -> str:
        if not self.available:
            raise RuntimeError("DeepSeek API Key 缺失")
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload).encode("utf-8")
        last = None
        for i in range(retries):
            t0 = time.time()
            try:
                req = urllib.request.Request(
                    f"{self.base}/chat/completions", data=body,
                    headers={"Content-Type": "application/json",
                             "Authorization": f"Bearer {self.key}"},
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    js = json.loads(r.read().decode("utf-8"))
                self.stats.calls += 1
                self.stats.latency_ms.append((time.time() - t0) * 1000)
                usage = js.get("usage") or {}
                self.stats.prompt_tokens += usage.get("prompt_tokens", 0)
                self.stats.completion_tokens += usage.get("completion_tokens", 0)
                return js["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                last = e
                if e.code in (400, 401, 402, 403):
                    raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}")
                time.sleep(1.5 * (i + 1))
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(1.2 * (i + 1))
        self.stats.errors += 1
        raise RuntimeError(f"DeepSeek 调用失败: {last}")

    # ---------------- JSON 便捷 ----------------
    def ask_json(self, system: str, user: str, max_tokens: int = 400,
                 temperature: float = 0.1, cache_key: str | None = None) -> dict:
        key = None
        if cache_key:
            key = hashlib.sha1((self.model + "|" + cache_key).encode("utf-8")).hexdigest()
            hit = self._cache.get(key)
            if hit:
                self.stats.cached += 1
                return hit
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        obj = {}
        for extra in (500, 900):
            # 推理模型会把 token 花在思考上：不用 response_format（该模型下 content 为空），并给足预算
            txt = self.chat(msgs, max_tokens=max_tokens + extra, temperature=temperature,
                            json_mode=False)
            obj = _extract_json(txt or "")
            if any(v for v in (obj or {}).values()):
                break
        if key:
            self._cache[key] = obj
        return obj

    def save_cache(self) -> None:
        if not self.cache_enabled:
            return
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


def _extract_json(txt: str) -> dict:
    if not txt:
        return {}
    txt = txt.strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        if txt.lower().startswith("json"):
            txt = txt[4:]
    try:
        return json.loads(txt)
    except Exception:  # noqa: BLE001
        i, j = txt.find("{"), txt.rfind("}")
        if 0 <= i < j:
            try:
                return json.loads(txt[i:j + 1])
            except Exception:  # noqa: BLE001
                return {}
    return {}
