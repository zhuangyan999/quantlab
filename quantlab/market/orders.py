"""订单/成交数据结构。"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum

_seq = itertools.count(1)


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class OStatus(str, Enum):
    NEW = "NEW"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


@dataclass
class Order:
    symbol: str
    side: Side
    qty: float
    price: float | None = None
    otype: OType = OType.MARKET
    tif: str = "DAY"                 # DAY / GTC / IOC
    tag: str = ""
    id: str = field(default_factory=lambda: f"O{next(_seq):06d}")
    status: OStatus = OStatus.NEW
    filled_qty: float = 0.0
    avg_price: float = 0.0
    created: str = ""
    reason: str = ""

    @property
    def remaining(self) -> float:
        return max(0.0, self.qty - self.filled_qty)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "symbol": self.symbol, "side": self.side.value,
            "qty": self.qty, "price": self.price, "type": self.otype.value,
            "tif": self.tif, "status": self.status.value, "filled": self.filled_qty,
            "avg_price": round(self.avg_price, 4), "created": self.created,
            "tag": self.tag, "reason": self.reason,
        }


@dataclass
class Fill:
    symbol: str
    side: Side
    qty: float
    price: float
    fee: float
    fee_detail: dict
    ts: str
    order_id: str = ""
    tag: str = ""
    realized: float = 0.0
    slippage_bps: float = 0.0

    @property
    def notional(self) -> float:
        return self.price * self.qty

    def to_dict(self) -> dict:
        return {
            "ts": self.ts, "symbol": self.symbol, "side": self.side.value,
            "qty": round(self.qty, 4), "price": round(self.price, 4),
            "notional": round(self.notional, 2), "fee": round(self.fee, 2),
            "fee_detail": self.fee_detail, "realized": round(self.realized, 2),
            "tag": self.tag, "order_id": self.order_id,
            "slippage_bps": round(self.slippage_bps, 2),
        }


class TradeRejected(Exception):
    """下单被风控/规则拒绝。"""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)
