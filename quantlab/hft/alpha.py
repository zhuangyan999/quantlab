"""本地微观结构 alpha：OFI / 微价格偏离 / 成交不平衡 / 短期反转 + 在线自适应线性模型。

纯 Python 标量实现（每 tick 约 3~5 微秒），归一化 LMS + 自适应步长，
可在几万个 tick 上即时完成，不依赖外部服务。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt

FEATURES = ["micro_dev", "ofi", "trade_imb", "rev5", "vol20", "spread_z"]


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


@dataclass
class AlphaState:
    pred: float = 0.0
    signal_ticks: float = 0.0
    features: dict = field(default_factory=dict)
    r2: float = 0.0
    n: int = 0


class LocalAlpha:
    def __init__(self, horizon: int = 3, lr: float = 0.02, scale: float = 2.0, clip: float = 3.0,
                 decay: float = 0.995):
        self.horizon = horizon
        self.lr = lr
        self.scale = scale
        self.clip = clip
        self.decay = decay
        self.w = [0.0] * 6
        self.g = [1e-4] * 6          # 梯度平方的滑动均值（自适应步长）
        self._xs: list[tuple] = []
        self._mids: list[float] = []
        self._rets: list[float] = []
        self._spreads: list[float] = []
        self._prev = None
        self._trade_ema = 0.0
        self._err_ema = 0.0
        self._var_ema = 1e-8
        self._n_updates = 0
        self.state = AlphaState()

    def observe(self, mid: float, bid: float, ask: float, bid_size: float, ask_size: float,
                trade_price: float, trade_vol: float) -> AlphaState:
        spread = ask - bid
        if spread <= 0:
            spread = 1e-9
        half = spread * 0.5
        tot = bid_size + ask_size
        micro = (bid * ask_size + ask * bid_size) / tot if tot > 0 else mid
        micro_dev = _clip((micro - mid) / half, -3, 3)

        ofi = 0.0
        if self._prev is not None:
            db = bid_size - self._prev[0]
            da = ask_size - self._prev[1]
            ofi = _clip((db - da) / tot if tot > 0 else 0.0, -3, 3)
        sign = 0.0
        if self._prev is not None:
            d = mid - self._prev[2]
            sign = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
        self._trade_ema = 0.9 * self._trade_ema + 0.1 * sign * min(trade_vol / 1000.0, 3.0)
        trade_imb = _clip(self._trade_ema, -3, 3)

        self._mids.append(mid)
        if len(self._mids) > 64:
            self._mids.pop(0)
        if len(self._mids) >= 2:
            prev = self._mids[-2]
            self._rets.append((mid - prev) / prev if prev > 0 else 0.0)
            if len(self._rets) > 64:
                self._rets.pop(0)
        self._spreads.append(spread / mid * 1e4 if mid > 0 else 0.0)
        if len(self._spreads) > 64:
            self._spreads.pop(0)

        rev5 = 0.0
        if len(self._mids) >= 6:
            base = self._mids[-6]
            if base > 0:
                rev5 = _clip(-(mid / base - 1.0) / (spread / mid), -3, 3)
        vol_norm = 0.0
        if len(self._rets) >= 15:
            r = self._rets[-15:]
            mu = sum(r) / len(r)
            var = sum((v - mu) ** 2 for v in r) / (len(r) - 1)
            vol_norm = _clip(sqrt(var) / (spread / mid) if spread > 0 else 0.0, 0, 5)
        sp_z = 0.0
        if len(self._spreads) >= 20:
            s = self._spreads[-20:]
            mu = sum(s) / len(s)
            var = sum((v - mu) ** 2 for v in s) / (len(s) - 1)
            if var > 1e-12:
                sp_z = _clip((self._spreads[-1] - mu) / sqrt(var), -3, 3)

        x = (micro_dev, ofi, trade_imb, rev5, vol_norm, sp_z)
        self._prev = (bid_size, ask_size, mid)
        self._xs.append(x)
        if len(self._xs) > 8:
            self._xs.pop(0)

        if len(self._xs) > self.horizon:
            self._learn(mid)

        pred = (self.w[0] * x[0] + self.w[1] * x[1] + self.w[2] * x[2]
                + self.w[3] * x[3] + self.w[4] * x[4] + self.w[5] * x[5])
        self.state = AlphaState(
            pred=pred,
            signal_ticks=_clip(pred * self.scale, -self.clip, self.clip),
            features={k: round(v, 4) for k, v in zip(FEATURES, x)},
            r2=self._r2(), n=self._n_updates,
        )
        return self.state

    def _learn(self, mid: float) -> None:
        x = self._xs[-1 - self.horizon]
        prev_mid = self._mids[-1 - self.horizon] if len(self._mids) > self.horizon else mid
        half = max(self._spreads[-1] / 1e4 * mid, 1e-9) * 0.5
        y = _clip((mid - prev_mid) / half, -8, 8)
        w = self.w
        pred = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3] + w[4] * x[4] + w[5] * x[5]
        err = y - pred
        norm = 1.0 + x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] + x[4] * x[4] + x[5] * x[5]
        step = self.lr * err / norm
        g = self.g
        for i in range(6):
            xi = x[i]
            if xi == 0.0:
                continue
            g[i] = 0.995 * g[i] + 0.005 * xi * xi
            w[i] = _clip(w[i] + step * xi / sqrt(g[i] + 1e-9), -5, 5)
            w[i] *= self.decay if abs(w[i]) > 0.05 else 1.0
        self._n_updates += 1
        self._err_ema = 0.98 * self._err_ema + 0.02 * err * err
        self._var_ema = 0.98 * self._var_ema + 0.02 * y * y

    def _r2(self) -> float:
        return max(0.0, 1.0 - self._err_ema / self._var_ema) if self._var_ema > 1e-12 else 0.0

    def weights(self) -> dict:
        return {k: round(v, 4) for k, v in zip(FEATURES, self.w)}
