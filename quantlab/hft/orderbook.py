"""订单簿：由逐笔/分钟数据重建的 5 档盘口与微观结构指标。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Book:
    bids: list[tuple[float, float]] = field(default_factory=list)  # [(price, size)] 价格降序
    asks: list[tuple[float, float]] = field(default_factory=list)  # 价格升序
    ts: str = ""

    @property
    def best_bid(self) -> float:
        return self.bids[0][0] if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0][0] if self.asks else 0.0

    @property
    def mid(self) -> float:
        if not self.bids or not self.asks:
            return 0.0
        return (self.best_bid + self.best_ask) / 2.0

    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid if self.bids and self.asks else 0.0

    @property
    def spread_bps(self) -> float:
        m = self.mid
        return self.spread / m * 1e4 if m > 0 else 0.0

    @property
    def microprice(self) -> float:
        """成交量加权中间价：买盘厚则价格倾向下行（对手方压力）。"""
        if not self.bids or not self.asks:
            return 0.0
        bq = self.bids[0][1]
        aq = self.asks[0][1]
        if bq + aq <= 0:
            return self.mid
        return (self.best_bid * aq + self.best_ask * bq) / (aq + bq)

    @property
    def imbalance(self) -> float:
        bq = sum(s for _, s in self.bids)
        aq = sum(s for _, s in self.asks)
        return (bq - aq) / (bq + aq) if (bq + aq) > 0 else 0.0

    def depth_bid(self, n: int = 5) -> float:
        return sum(s for _, s in self.bids[:n])

    def depth_ask(self, n: int = 5) -> float:
        return sum(s for _, s in self.asks[:n])

    def to_dict(self) -> dict:
        return {
            "ts": self.ts, "mid": round(self.mid, 4),
            "bid": round(self.best_bid, 4), "ask": round(self.best_ask, 4),
            "spread_bps": round(self.spread_bps, 3),
            "imbalance": round(self.imbalance, 4),
            "bids": [[round(p, 4), round(s, 2)] for p, s in self.bids],
            "asks": [[round(p, 4), round(s, 2)] for p, s in self.asks],
        }


def build_book(mid: float, spread: float, bid_size: float, ask_size: float,
               tick: float = 0.01, levels: int = 5, ts: str = "") -> Book:
    """按指数衰减深度构造 5 档盘口（用于合成 tick 或逐笔数据缺失时）。"""
    if mid <= 0:
        return Book(ts=ts)
    half = max(spread, tick) / 2.0
    bids, asks = [], []
    for i in range(levels):
        p_b = round(mid - half - i * tick, 4)
        p_a = round(mid + half + i * tick, 4)
        decay = 1.0 + 0.65 * i
        bids.append((p_b, max(1.0, bid_size / decay)))
        asks.append((p_a, max(1.0, ask_size / decay)))
    return Book(bids=bids, asks=asks, ts=ts)
