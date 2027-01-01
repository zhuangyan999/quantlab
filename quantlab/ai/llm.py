"""统一 LLM 入口：所有模型调用都走 D:\\Capy\\work\\llm\\ask.mjs（DeepSeek · effort=max）。

ask.mjs 自己管密钥（读环境变量 DEEPSEEK_API_KEY / 项目根目录 key.txt、key.json），本模块只负责
用子进程喂提示词、拿回文本，不接触也不打印任何 key。强约束：
- 默认超时 90 秒，超时返回 {ok: False}，调用方自行降级；
- 提示词走 stdin，避免 Windows 命令行长度 / 引号转义问题；
- Windows 下用 CREATE_NO_WINDOW 静默执行，不弹任何窗口。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ASK_JS = Path(os.environ.get("QUANTLAB_ASK_JS") or r"D:\Capy\work\llm\ask.mjs")
DEFAULT_TIMEOUT = 90


def available() -> bool:
    return ASK_JS.is_file() and bool(shutil.which("node"))


def ask(prompt: str, system: str | None = None, timeout: int = DEFAULT_TIMEOUT) -> dict:
    """调用 ask.mjs，返回 {"ok","text","secs","error"}。"""
    t0 = time.time()
    if not ASK_JS.is_file():
        return {"ok": False, "text": "", "secs": 0.0, "error": f"找不到 {ASK_JS}"}
    node = shutil.which("node") or "node"
    cmd = [node, str(ASK_JS), "--timeout", str(int(timeout * 1000))]
    if system:
        cmd += ["--system", system]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout + 5, creationflags=flags)
    except subprocess.TimeoutExpired:
        return {"ok": False, "text": "", "secs": round(time.time() - t0, 2),
                "error": f"模型调用超时（>{timeout}s）"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "text": "", "secs": round(time.time() - t0, 2), "error": str(exc)[:200]}
    text = (p.stdout or "").strip()
    if p.returncode != 0 or not text:
        tail = [ln for ln in (p.stderr or "").strip().splitlines() if ln.strip()][-1:]
        return {"ok": False, "text": text, "secs": round(time.time() - t0, 2),
                "error": (tail[0] if tail else f"ask.mjs 退出码 {p.returncode}")[:200]}
    return {"ok": True, "text": text, "secs": round(time.time() - t0, 2), "error": None}


def extract_json(text: str):
    """从模型输出里抠出第一个 JSON 对象（去 ``` 围栏、截取最外层花括号）。失败返回 None。"""
    if not text:
        return None
    raw = str(text).strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", raw, re.S)
    if fence:
        raw = fence.group(1).strip()
    try:
        return json.loads(raw)
    except Exception:  # noqa: BLE001
        pass
    start = raw.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(raw)):
        ch = raw[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start:i + 1])
                except Exception:  # noqa: BLE001
                    return None
    return None
