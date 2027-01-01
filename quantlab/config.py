"""全局配置：路径、市场参数、密钥解析。"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DAILY_DIR = DATA_DIR / "daily"
MINUTE_DIR = DATA_DIR / "minute"
TICK_DIR = DATA_DIR / "tick"
CACHE_DIR = DATA_DIR / ".cache"
RUNS_DIR = ROOT / "runs"
WEB_DIR = ROOT / "quantlab" / "web" / "static"

for _d in (DATA_DIR, DAILY_DIR, MINUTE_DIR, TICK_DIR, CACHE_DIR, RUNS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

KEY_FILE = Path(os.environ.get("QUANTLAB_KEY_FILE", str(ROOT / "key.txt")))
KEY_JSON = ROOT / "key.json"


def read_key_file() -> dict[str, str]:
    """读取本地 key 配置（key.txt 或 key.json）。密钥不入库，谁用谁配。"""
    out: dict[str, str] = {}
    if KEY_JSON.exists():
        try:
            j = json.loads(KEY_JSON.read_text(encoding="utf-8"))
            for k, v in j.items():
                if isinstance(v, str) and v.strip():
                    out[str(k).strip().lower()] = v.strip()
        except Exception:  # noqa: BLE001
            pass
    if KEY_FILE.exists():
        text = None
        raw = KEY_FILE.read_bytes()
        for enc in ("utf-8", "utf-8-sig", "gb18030"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        for line in (text or "").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^([^:：]{1,24})\s*[:：]\s*(\S+)", line)
            if m:
                out[m.group(1).strip().lower()] = m.group(2).strip()
            elif " " not in line and "api_key" not in out:
                out["api_key"] = line
    return out


def deepseek_key() -> str:
    """解析出当前大模型 API Key（任意供应商，谁用谁配）。"""
    from .ai.providers import resolve
    return resolve(read_key_file())[1]


def llm_endpoint() -> tuple[str, str, str]:
    """大模型入口 (key, base_url, model)。

    兼容任何 OpenAI 格式的服务：显式指定 QUANTLAB_PROVIDER=openai/deepseek/moonshot/zhipu/qwen/
    siliconflow/openrouter/groq/ollama，或在 key.json 里写 provider + api_key + base_url + model。
    key 为空即本地模式（不用 API 也能跑）。
    """
    from .ai.providers import resolve
    _provider, key, base, model = resolve(read_key_file())
    return key, base or "https://api.deepseek.com", model or "deepseek-chat"


@dataclass(frozen=True)
class FeeModel:
    """单市场费用模型，全部按成交额比例（bps 或百分比）。"""
    commission: float = 0.00025      # 佣金率
    commission_min: float = 0.0      # 单笔最低佣金（本币）
    stamp_duty_sell: float = 0.0     # 卖出印花税
    stamp_duty_buy: float = 0.0
    transfer_fee: float = 0.0        # 过户费（双边）
    exchange_fee: float = 0.0        # 交易所规费（双边）
    settlement_fee: float = 0.0      # 结算费（双边）
    sec_fee_sell: float = 0.0        # 美国 SEC 费（仅卖出）
    stamp_round_up: float = 0.0      # 港股印花税向上取整单位

    def fee(self, market: str, side: str, price: float, qty: float) -> dict[str, float]:
        notional = price * qty
        comm = max(notional * self.commission, self.commission_min)
        if market == "HK":
            comm = max(notional * self.commission, 3.0)
        stamp = 0.0
        if side == "SELL":
            stamp = notional * self.stamp_duty_sell
        else:
            stamp = notional * self.stamp_duty_buy
        if self.stamp_round_up > 0 and stamp > 0:
            stamp = -(stamp // -self.stamp_round_up) * self.stamp_round_up
        transfer = notional * self.transfer_fee
        exch = notional * self.exchange_fee
        settle = notional * self.settlement_fee
        sec = notional * self.sec_fee_sell if side == "SELL" else 0.0
        total = comm + stamp + transfer + exch + settle + sec
        return {
            "commission": round(comm, 4),
            "stamp": round(stamp, 4),
            "transfer": round(transfer, 4),
            "exchange": round(exch, 4),
            "settlement": round(settle, 4),
            "sec": round(sec, 4),
            "total": round(total, 4),
        }


@dataclass(frozen=True)
class MarketSpec:
    code: str
    name: str
    currency: str
    lot: int
    t_plus: int                 # 1=A股T+1, 0=HK/US T+0
    price_limit: float          # 0.10 / 0.20 / 0（无限制）
    fee: FeeModel
    short_borrow_rate: float    # 年化融券费率
    margin_rate: float          # 初始保证金比例（融资买入）
    maintenance: float          # 维持担保比例
    session: tuple[str, str]    # 本地时间交易时段（仅展示）
    tick: float


CN_FEE = FeeModel(commission=0.00025, commission_min=5.0, stamp_duty_sell=0.0005,
                  transfer_fee=0.00001)
HK_FEE = FeeModel(commission=0.0003, stamp_duty_sell=0.001, stamp_duty_buy=0.001,
                  exchange_fee=0.0000565, settlement_fee=0.00002, stamp_round_up=1.0)
US_FEE = FeeModel(commission=0.0, sec_fee_sell=0.0000278)

MARKETS: dict[str, MarketSpec] = {
    "CN": MarketSpec("CN", "A股", "CNY", 100, 1, 0.10, CN_FEE, 0.08, 0.5, 1.30, ("09:30", "15:00"), 0.01),
    "CN-GEM": MarketSpec("CN-GEM", "创业板", "CNY", 100, 1, 0.20, CN_FEE, 0.10, 0.5, 1.30, ("09:30", "15:00"), 0.01),
    "CN-STAR": MarketSpec("CN-STAR", "科创板", "CNY", 100, 1, 0.20, CN_FEE, 0.10, 0.5, 1.30, ("09:30", "15:00"), 0.01),
    "HK": MarketSpec("HK", "港股", "HKD", 100, 0, 0.0, HK_FEE, 0.06, 0.5, 1.25, ("09:30", "16:00"), 0.01),
    "US": MarketSpec("US", "美股", "USD", 1, 0, 0.0, US_FEE, 0.03, 0.5, 1.25, ("21:30", "04:00"), 0.01),
}


@dataclass
class SimConfig:
    """仿真/回测参数。"""
    init_cash: float = 1_000_000.0
    base_currency: str = "CNY"
    fx: dict[str, float] = field(default_factory=lambda: {"CNY": 1.0, "HKD": 0.92, "USD": 7.10})
    margin_enabled: bool = True
    max_gross_leverage: float = 1.8      # 总资产/净资产上限
    margin_interest: float = 0.065       # 融资年化利率
    cash_interest: float = 0.015         # 闲置资金年化
    slippage_bps: float = 3.0            # 基础滑点
    commission_override: float | None = None   # 覆盖各市场默认佣金率（None=按市场）
    stamp_override: float | None = None        # 覆盖默认印花税（卖出，None=按市场）
    impact_coef: float = 0.12            # 冲击成本系数（√参与率）
    max_participation: float = 0.10      # 单bar最多吃掉成交量比例
    allow_short: bool = True
    allow_margin: bool = True
    allow_t0: bool = False               # A股强制T+1，此开关只影响非CN
    maintenance: float = 1.30            # 维持担保比例阈值
    liquidation_buffer: float = 0.02
    rf_rate: float = 0.02


# 货币换算
def fx_rate(cfg: SimConfig, ccy: str) -> float:
    return cfg.fx.get(ccy, 1.0)
