"""交易规则：整手、涨跌停、T+1、交易时段。"""
from __future__ import annotations

from ..config import MARKETS, MarketSpec
from ..data.universe import Instrument


def spec(inst: Instrument) -> MarketSpec:
    return MARKETS[inst.market]


def round_lot(qty: float, lot: int, side: str = "BUY") -> float:
    """买入向下取整到整手；卖出允许零股（A股零股需一次卖完，这里简化为允许）。"""
    if lot <= 1:
        return float(int(qty))
    if side == "BUY":
        return float(int(qty // lot) * lot)
    return float(int(qty))


def price_band(inst: Instrument, prev_close: float | None, is_st: bool = False) -> tuple[float | None, float | None]:
    """涨跌停价格区间。A股/港股/美股规则不同。"""
    if not prev_close or prev_close <= 0:
        return None, None
    sp = spec(inst)
    if inst.market.startswith("CN"):
        lim = 0.05 if is_st else sp.price_limit
        return round(prev_close * (1 - lim), 2), round(prev_close * (1 + lim), 2)
    if inst.market == "HK":
        return None, None  # 港股无涨跌停（有 VCM 冷静期，略）
    return None, None


def clip_to_band(price: float, lo: float | None, hi: float | None) -> tuple[float, bool]:
    if lo is not None and price < lo:
        return lo, True
    if hi is not None and price > hi:
        return hi, True
    return price, False


def is_t1(inst: Instrument) -> bool:
    return spec(inst).t_plus == 1


def session_ok(inst: Instrument, hhmm: str) -> bool:
    """粗略交易时段判断（A股含午休）。"""
    if inst.market.startswith("CN"):
        return ("09:30" <= hhmm <= "11:30") or ("13:00" <= hhmm <= "15:00")
    if inst.market == "HK":
        return ("09:30" <= hhmm <= "12:00") or ("13:00" <= hhmm <= "16:00")
    return True
