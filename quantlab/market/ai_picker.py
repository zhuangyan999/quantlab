"""AI 选股官：一句大白话 → 因子权重 → 全池排名。

- 用 ask.mjs（DeepSeek · effort=max，超时 90s）把用户描述翻成 12 个因子权重 + 市场 + 取名数；
- 模型不可用 / 超时 / 输出不合法时，退回本地关键词规则（来源标 local，页面会注明）；
- 同一句话的解释缓存到 data/ai_picker_cache.json，重复提问不再调用模型。
"""
from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime

from ..ai import llm
from ..config import DATA_DIR
from . import factors

CACHE_FILE = DATA_DIR / "ai_picker_cache.json"
LOCK = threading.Lock()
CACHE: dict | None = None

MARKETS = {
    "all": None,
    "CN": ["CN", "CN-GEM", "CN-STAR"],
    "HK": ["HK"],
    "US": ["US"],
}
MARKET_LABEL = {"all": "全部市场", "CN": "A股", "HK": "港股", "US": "美股"}

LOCAL_RULES = [
    (("稳健", "防守", "保守", "低风险", "抗跌", "安全", "稳一点"),
     {"vol20": 1.5, "maxdd60": 1.2, "mom60": 0.6, "amount": 0.5}, "偏防守：低波动 + 回撤小为主"),
    (("抄底", "超卖", "反弹", "低位", "跌多", "超跌"),
     {"rsi14": 1.2, "mom20": 0.8, "vol20": 0.6}, "偏反转：超卖 + 短期动量修复"),
    (("突破", "新高"),
     {"near_high": 1.5, "mom60": 0.8, "volratio": 0.6}, "偏突破：接近新高 + 中期动量"),
    (("放量", "量能", "资金", "活跃", "人气"),
     {"volratio": 1.5, "amount": 1.2, "mom20": 0.5}, "偏量能：量比 + 成交额"),
    (("动量", "强势", "领涨", "追涨", "趋势", "上涨", "牛"),
     {"mom20": 1.2, "mom60": 1.0, "near_high": 1.0, "ma_align": 1.0}, "偏强势：多周期动量 + 均线多头"),
    (("大盘", "龙头", "流动性", "蓝筹", "成交额"),
     {"amount": 1.5, "vol20": 0.6, "mom60": 0.4}, "偏大盘：成交额流动性优先"),
]

SYSTEM = (
    "你是 QuantLab 的因子选股翻译官。把用户的大白话投资想法翻译成量化因子权重。"
    "只输出一个 JSON 对象，不要 markdown、不要解释文字。"
)


def _prompt(query: str, top: int | None) -> str:
    lines = [f"用户需求：{query}", "", "可用因子（key · 名称 · 含义）："]
    for k, m in factors.FACTORS.items():
        lines.append(f"- {k} · {m['label']} · {m['desc']}")
    lines += [
        "",
        "输出 JSON 格式：",
        '{"weights":{"mom20":1.0,"vol20":0.8},"markets":"all","top":10,'
        '"summary":"一句话说明选股思路","reasons":["为什么给这个因子高权重", "..."]}',
        "约束：weights 的键只能取上面的 key；取值 0 到 3，至少两个因子 > 0；",
        f"markets 只能是 all / CN / HK / US；top 取 5 到 30（{('优先 ' + str(top)) if top else '默认 10'}）；",
        "reasons 给 2~3 条，用散户能看懂的中文。所有因子打分方向都是「越大越好」，不需要考虑反向。",
    ]
    return "\n".join(lines)


def _normalise(obj: dict, top: int | None) -> dict | None:
    """校验模型输出：未知因子丢弃、权重裁剪到 0~3、至少一个 > 0。"""
    if not isinstance(obj, dict):
        return None
    raw_w = obj.get("weights")
    if not isinstance(raw_w, dict):
        return None
    weights = {}
    for k, v in raw_w.items():
        if k not in factors.FACTORS:
            continue
        try:
            w = float(v)
        except (TypeError, ValueError):
            continue
        if w < 0:
            w = 0.0
        weights[k] = round(min(w, 3.0), 2)
    if not weights or not any(v > 0 for v in weights.values()):
        return None
    mk = str(obj.get("markets") or "all").upper()
    if mk.startswith("A"):
        mk = "CN"
    if mk not in MARKETS:
        mk = "all"
    try:
        n = int(top or obj.get("top") or 10)
    except (TypeError, ValueError):
        n = 10
    n = max(5, min(30, n))
    reasons = obj.get("reasons") or []
    if isinstance(reasons, str):
        reasons = [reasons]
    reasons = [str(r)[:120] for r in reasons if str(r).strip()][:3]
    return {
        "weights": weights, "markets": mk, "top": n,
        "summary": str(obj.get("summary") or "")[:160],
        "reasons": reasons,
    }


def _local(query: str, top: int | None) -> dict:
    """关键词兜底：模型不可用时仍能给出可解释的权重。"""
    q = query.lower()
    weights, summary = None, ""
    for words, w, desc in LOCAL_RULES:
        if any(kw.lower() in q for kw in words):
            weights, summary = dict(w), desc
            break
    if weights is None:
        weights = {k: float(m["default"]) for k, m in factors.FACTORS.items()}
        summary = "没有命中关键词，使用默认均衡权重"
    mk = "all"
    if "美股" in query or "纳斯达克" in query or "标普" in query:
        mk = "US"
    elif "港股" in query or "恒生" in query:
        mk = "HK"
    elif "a股" in q or "沪深" in query or "创业板" in query or "科创板" in query:
        mk = "CN"
    n = top
    if not n:
        m = re.search(r"(?:前|top)\s*(\d+)", query, re.I)
        n = int(m.group(1)) if m else 10
    enabled = [factors.FACTORS[k]["label"] for k, v in weights.items() if v > 0]
    return {"weights": weights, "markets": mk, "top": max(5, min(30, int(n))),
            "summary": summary, "reasons": ["本地关键词规则（模型未可用时降级）：命中因子 " + "、".join(enabled[:6])]}


# ---------------- 缓存 ----------------
def _load_cache() -> dict:
    global CACHE
    if CACHE is None:
        try:
            CACHE = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            CACHE = {}
    return CACHE


def _save_cache(key: str, interp: dict) -> None:
    with LOCK:
        c = _load_cache()
        c[key] = interp
        if len(c) > 60:
            for k in list(c.keys())[:-60]:
                c.pop(k, None)
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            CACHE_FILE.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


def interpret(query: str, top: int | None = None, use_ai: bool = True) -> dict:
    """一句话 → {weights, markets, top, summary, reasons, source, secs}。"""
    q = str(query or "").strip()
    key = re.sub(r"\s+", "", q).lower()
    hit = _load_cache().get(key)
    if hit and hit.get("source") == "deepseek" and (top is None or int(hit.get("top") or 0) == int(top)):
        return dict(hit, cached=True)
    t0 = time.time()
    if use_ai and llm.available():
        res = llm.ask(_prompt(q, top), system=SYSTEM, timeout=90)
        if res.get("ok"):
            got = _normalise(llm.extract_json(res.get("text") or ""), top)
            if got:
                got.update({"source": "deepseek", "model": "deepseek-v4.1-flash-1017",
                            "secs": res.get("secs"), "cached": False})
                _save_cache(key, got)
                return got
    got = _local(q, top)
    got.update({"source": "local", "model": "", "secs": round(time.time() - t0, 2), "cached": False})
    return got


def pick(query: str, top: int | None = None, use_ai: bool = True) -> dict:
    """解释 + 全池打分排名，返回给前端渲染。"""
    q = str(query or "").strip()
    if not q:
        return {"error": "先写一句你的选股想法，比如「找几只强势且波动不大的消费股」"}
    interp = interpret(q, top, use_ai=use_ai)
    scan = factors.screen(interp["weights"], MARKETS.get(interp["markets"]), interp["top"])
    if scan.get("error"):
        return {"error": scan["error"]}
    return {
        "query": q, "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "interpretation": dict(interp, market_label=MARKET_LABEL.get(interp["markets"], "全部市场")),
        "scan": scan,
    }
