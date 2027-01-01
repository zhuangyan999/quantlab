"""账户与持仓：现金、融资、融券做空、T+1 可卖、保证金与强平。"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import MARKETS, SimConfig, fx_rate
from ..data.universe import BY_SYMBOL, Instrument
from ..market.orders import Fill, Side, TradeRejected
from ..market.rules import is_t1, price_band, round_lot, spec


@dataclass
class Position:
    symbol: str
    qty: float = 0.0            # >0 多头，<0 空头
    avg_cost: float = 0.0       # 开仓均价（本币）
    sellable: float = 0.0       # 可卖（T+1 解冻后）
    today_buy: float = 0.0
    last_price: float = 0.0
    realized: float = 0.0       # 已实现盈亏（基准币）
    borrow_fee: float = 0.0     # 累计融券费
    opened_at: str = ""

    @property
    def is_short(self) -> bool:
        return self.qty < -1e-9

    @property
    def notional(self) -> float:
        return self.qty * self.last_price

    def to_dict(self, fx: float = 1.0) -> dict:
        return {
            "symbol": self.symbol,
            "name": BY_SYMBOL[self.symbol].name if self.symbol in BY_SYMBOL else self.symbol,
            "qty": round(self.qty, 4),
            "avg_cost": round(self.avg_cost, 4),
            "last": round(self.last_price, 4),
            "mv": round(self.qty * self.last_price * fx, 2),
            "sellable": round(self.sellable, 4),
            "unrealized": round((self.last_price - self.avg_cost) * self.qty * fx, 2),
            "realized": round(self.realized, 2),
            "borrow_fee": round(self.borrow_fee, 2),
            "side": "SHORT" if self.is_short else "LONG",
        }


@dataclass
class AccountState:
    ts: str
    equity: float
    cash: float
    margin_debt: float
    long_mv: float
    short_mv: float
    gross: float
    net: float
    ratio: float
    drawdown: float = 0.0
    accrued_interest: float = 0.0

    def to_dict(self) -> dict:
        return {
            "ts": self.ts, "equity": round(self.equity, 2), "cash": round(self.cash, 2),
            "debt": round(self.margin_debt, 2), "long_mv": round(self.long_mv, 2),
            "short_mv": round(self.short_mv, 2), "gross": round(self.gross, 2),
            "net": round(self.net, 2), "ratio": round(self.ratio, 3),
            "drawdown": round(self.drawdown, 4),
            "accrued_interest": round(self.accrued_interest, 2),
        }


class Account:
    """多币种统一折算为基准币（默认 CNY）的保证金账户。"""

    def __init__(self, cfg: SimConfig, instruments: dict[str, Instrument] | None = None):
        self.cfg = cfg
        self.instruments = instruments or dict(BY_SYMBOL)
        self.cash = float(cfg.init_cash)
        self.margin_debt = 0.0
        self.accrued_interest = 0.0
        self.fees_paid = 0.0
        self.positions: dict[str, Position] = {}
        self.fills: list[Fill] = []
        self.reject_log: list[dict] = []
        self.trades: list[dict] = []
        self.fill_history: list[dict] = []
        self.peak_equity = float(cfg.init_cash)
        self.history: list[AccountState] = []
        self.fx = cfg.fx
        self.liquidation_count = 0
        self.total_interest = 0.0
        self.total_borrow_fee = 0.0

    # ---------------- 基础量 ----------------
    def pos(self, symbol: str) -> Position:
        p = self.positions.get(symbol)
        if p is None:
            p = Position(symbol=symbol)
            self.positions[symbol] = p
        return p

    def fx_of(self, symbol: str) -> float:
        inst = self.instruments.get(symbol)
        return self.fx.get(inst.currency, 1.0) if inst else 1.0

    def mark(self, prices: dict[str, float]) -> None:
        for s, p in prices.items():
            if p and p > 0:
                self.pos(s).last_price = float(p)

    def long_mv(self) -> float:
        return sum(max(p.qty, 0) * p.last_price * self.fx_of(p.symbol)
                   for p in self.positions.values())

    def short_mv(self) -> float:
        return sum(max(-p.qty, 0) * p.last_price * self.fx_of(p.symbol)
                   for p in self.positions.values())

    def gross(self) -> float:
        return self.long_mv() + self.short_mv()

    def equity(self) -> float:
        mv = sum(p.qty * p.last_price * self.fx_of(p.symbol) for p in self.positions.values())
        return self.cash + mv - self.margin_debt - self.accrued_interest

    def net_exposure(self) -> float:
        mv = sum(p.qty * p.last_price * self.fx_of(p.symbol) for p in self.positions.values())
        return mv

    def maintenance_ratio(self) -> float:
        assets = self.cash + self.long_mv()
        liab = self.margin_debt + self.accrued_interest + self.short_mv()
        if liab <= 1e-6:
            return 99.0
        return assets / liab

    # ---------------- 下单 ----------------
    def _fee(self, inst: Instrument, side: str, price: float, qty: float) -> tuple[float, dict]:
        sp = spec(inst)
        d = sp.fee.fee(inst.market, side, price, qty)
        cc, sc = getattr(self.cfg, "commission_override", None), getattr(self.cfg, "stamp_override", None)
        if cc is not None or sc is not None:
            notional = price * qty
            if cc is not None:
                d["commission"] = round(notional * float(cc), 4)
            if sc is not None:
                d["stamp"] = round(notional * float(sc), 4) if side == "SELL" else 0.0
            d["total"] = round(sum(d[k] for k in ("commission", "stamp", "transfer",
                                                  "exchange", "settlement", "sec")), 4)
        f = self.fx.get(inst.currency, 1.0)
        detail = {k: round(v * f, 4) for k, v in d.items()}
        return d["total"] * f, detail

    def order(self, symbol: str, side: Side, qty: float, price: float, ts: str,
              tag: str = "", reason_ok: bool = True) -> list[Fill]:
        """按净持仓语义下单：SELL 先平多再开空，BUY 先平空再开多。"""
        inst = self.instruments.get(symbol)
        if inst is None:
            raise TradeRejected("UNKNOWN_SYMBOL", symbol)
        if qty <= 0:
            raise TradeRejected("BAD_QTY", f"{qty}")
        if price <= 0:
            raise TradeRejected("BAD_PRICE", f"{price}")

        if inst.market.startswith("CN"):
            qty = round_lot(qty, inst.lot, side.value)
            if qty < 1:
                raise TradeRejected("LOT_SIZE", f"少于 {inst.lot} 股")

        fills: list[Fill] = []
        pos = self.pos(symbol)

        if side == Side.BUY:
            cover = min(qty, max(-pos.qty, 0.0))
            if cover > 0:
                fills.append(self._do_fill(symbol, Side.BUY, cover, price, ts, tag, "cover"))
            rest = qty - cover
            if rest > 0:
                fills.append(self._do_fill(symbol, Side.BUY, rest, price, ts, tag, "open_long"))
        else:
            close_q = min(qty, max(pos.qty, 0.0))
            if close_q > 0:
                if is_t1(inst) and close_q > pos.sellable + 1e-9:
                    raise TradeRejected("T_PLUS_1", f"{symbol} 可卖 {pos.sellable} < {close_q}")
                fills.append(self._do_fill(symbol, Side.SELL, close_q, price, ts, tag, "close_long"))
            rest = qty - close_q
            if rest > 0:
                fills.append(self._do_fill(symbol, Side.SELL, rest, price, ts, tag, "open_short"))
        return fills

    def _do_fill(self, symbol: str, side: Side, qty: float, price: float, ts: str,
                 tag: str, kind: str) -> Fill:
        inst = self.instruments[symbol]
        fx = self.fx_of(symbol)
        pos = self.pos(symbol)
        fee, detail = self._fee(inst, side.value, price, qty)
        notional_base = price * qty * fx
        realized = 0.0

        # 快照，用于杠杆超限时精确回滚
        snap = (self.cash, self.margin_debt, self.fees_paid, pos.qty, pos.avg_cost,
                pos.sellable, pos.today_buy, pos.realized)

        if kind == "open_long":
            need = notional_base + fee
            if need > self.cash + 1e-6:
                if not (self.cfg.allow_margin and inst.market):
                    raise TradeRejected("NO_CASH", f"需 {need:.2f} 现金 {self.cash:.2f}")
                if not self.cfg.allow_margin:
                    raise TradeRejected("MARGIN_DISABLED", "")
                deficit = need - self.cash
                self.cash = 0.0
                self.margin_debt += deficit
            else:
                self.cash -= need
            old_qty = max(pos.qty, 0.0) if pos.qty > 0 else 0.0
            new_qty = old_qty + qty
            if new_qty > 0:
                pos.avg_cost = (pos.avg_cost * old_qty + price * qty) / new_qty
            pos.qty = new_qty if pos.qty >= 0 else qty  # 若原来是空头已先平掉
            if pos.qty > 0 and pos.avg_cost <= 0:
                pos.avg_cost = price
            pos.today_buy += qty
            if not is_t1(inst):
                pos.sellable += qty
            if not pos.opened_at:
                pos.opened_at = ts

        elif kind == "close_long":
            cost = pos.avg_cost if pos.avg_cost > 0 else price
            realized = (price - cost) * qty * fx - fee
            self.cash += notional_base - fee
            pos.qty -= qty
            pos.sellable = max(0.0, pos.sellable - qty)
            pos.realized += realized
            if abs(pos.qty) < 1e-9:
                pos.qty = 0.0
                pos.avg_cost = 0.0

        elif kind == "open_short":
            if not self.cfg.allow_short or not inst.shortable:
                raise TradeRejected("SHORT_DISABLED", symbol)
            if not self.cfg.allow_margin:
                raise TradeRejected("SHORT_NEEDS_MARGIN", symbol)
            self.cash += notional_base - fee
            old_short = max(-pos.qty, 0.0)
            new_short = old_short + qty
            pos.avg_cost = (pos.avg_cost * old_short + price * qty) / new_short if new_short > 0 else price
            pos.qty = -new_short
            pos.sellable = 0.0
            if not pos.opened_at:
                pos.opened_at = ts

        elif kind == "cover":
            cost = pos.avg_cost if pos.avg_cost > 0 else price
            realized = (cost - price) * qty * fx - fee
            need = notional_base + fee
            if need > self.cash + 1e-6:
                deficit = need - self.cash
                self.cash = 0.0
                self.margin_debt += deficit
            else:
                self.cash -= need
            pos.qty += qty
            pos.realized += realized
            if abs(pos.qty) < 1e-9:
                pos.qty = 0.0
                pos.avg_cost = 0.0
        else:
            raise TradeRejected("BAD_KIND", kind)

        # 杠杆约束（开仓后检查，超限回滚）
        self.fees_paid += fee
        pnl_real = realized
        fill = Fill(symbol=symbol, side=side, qty=qty, price=price, fee=fee,
                    fee_detail=detail, ts=ts, tag=tag, realized=pnl_real)
        eq = self.equity()
        lev = self.gross() / eq if eq > 1e-9 else 0.0
        if eq > 1e-9 and lev > self.cfg.max_gross_leverage + 1e-6 and kind in ("open_long", "open_short"):
            (self.cash, self.margin_debt, self.fees_paid, pos.qty, pos.avg_cost,
             pos.sellable, pos.today_buy, pos.realized) = snap
            raise TradeRejected("LEVERAGE", f"总杠杆 {lev:.2f} > {self.cfg.max_gross_leverage}")
        self.fills.append(fill)
        self.fill_history.append(fill.to_dict())
        if len(self.fill_history) > 200:
            self.fill_history = self.fill_history[-200:]
        self.trades.append({
            "ts": ts, "symbol": symbol, "side": side.value, "qty": qty,
            "price": price, "fee": round(fee, 2), "kind": kind,
            "realized": round(realized, 2), "tag": tag,
        })
        return fill

    def _rollback(self, fill: Fill, kind: str, cost_price: float, fx: float) -> None:
        """兼容旧调用：撤销一笔开仓。"""
        pos = self.pos(fill.symbol)
        notional = fill.price * fill.qty * fx
        if kind == "open_long":
            pos.qty -= fill.qty
            pos.today_buy = max(0.0, pos.today_buy - fill.qty)
            if not is_t1(self.instruments[fill.symbol]):
                pos.sellable = max(0.0, pos.sellable - fill.qty)
            self.cash += notional + fill.fee
        elif kind == "open_short":
            pos.qty += fill.qty
            self.cash -= notional - fill.fee
        self.fees_paid -= fill.fee

    # ---------------- 日终结算 ----------------
    def settle_day(self, date: str) -> dict:
        """T+1 解冻、融资利息、融券费用、现金利息、保证金检查。"""
        cfg = self.cfg
        detail = {"interest": 0.0, "borrow": 0.0, "cash_interest": 0.0, "margin_call": False}

        for p in self.positions.values():
            if p.qty > 0:
                p.sellable = min(p.qty, p.sellable + p.today_buy)
                p.today_buy = 0.0
            elif p.qty < 0:
                inst = self.instruments.get(p.symbol)
                rate = inst.borrow_rate if inst else 0.08
                fee = abs(p.qty) * p.last_price * self.fx_of(p.symbol) * rate / 252.0
                p.borrow_fee += fee
                self.total_borrow_fee += fee
                self.cash -= fee
                detail["borrow"] += fee
            else:
                p.today_buy = 0.0
                p.sellable = 0.0

        if self.margin_debt > 0 and self.cash > 0:
            repay = min(self.cash, self.margin_debt)
            self.cash -= repay
            self.margin_debt -= repay
        if self.margin_debt > 0:
            intr = self.margin_debt * cfg.margin_interest / 252.0
            self.accrued_interest += intr
            detail["interest"] = intr
            self.total_interest += intr
        if self.cash > 0:
            credit = self.cash * cfg.cash_interest / 252.0
            self.cash += credit
            detail["cash_interest"] = credit

        if self.maintenance_ratio() < cfg.maintenance:
            detail["margin_call"] = True
        return detail

    @property
    def maintenance(self) -> float:
        return MARKETS["CN"].maintenance

    def risk_liquidate(self, ts: str, reason: str = "维持担保比例不足") -> list[dict]:
        """强制平仓：先平空头，再平多头，直到担保比例回升。"""
        actions: list[dict] = []
        target = self.maintenance * 1.12
        guard = 0
        while self.maintenance_ratio() < target and guard < 32:
            guard += 1
            shorts = [p for p in self.positions.values() if p.qty < 0]
            longs = [p for p in self.positions.values() if p.qty > 0]
            if shorts:
                p = max(shorts, key=lambda x: abs(x.qty) * x.last_price)
                qty = abs(p.qty)
                try:
                    self.order(p.symbol, Side.BUY, qty, p.last_price * 1.002, ts, tag=reason)
                    actions.append({"ts": ts, "symbol": p.symbol, "qty": qty, "side": "BUY", "reason": "强平空头"})
                except TradeRejected:
                    p.qty = 0.0
                continue
            if longs:
                p = max(longs, key=lambda x: x.qty * x.last_price)
                qty = min(p.qty, max(p.sellable, 0.0))
                if qty <= 0:
                    p.qty = 0.0
                    continue
                try:
                    self.order(p.symbol, Side.SELL, qty, p.last_price * 0.998, ts, tag=reason)
                    actions.append({"ts": ts, "symbol": p.symbol, "qty": qty, "side": "SELL", "reason": "强平多头"})
                except TradeRejected:
                    p.qty -= qty
                continue
            break
        if actions:
            self.liquidation_count += 1
        return actions

    def snapshot(self, ts: str) -> AccountState:
        eq = self.equity()
        self.peak_equity = max(self.peak_equity, eq)
        dd = 0.0 if self.peak_equity <= 0 else (eq / self.peak_equity - 1.0)
        st = AccountState(
            ts=ts, equity=eq, cash=self.cash, margin_debt=self.margin_debt,
            long_mv=self.long_mv(), short_mv=self.short_mv(), gross=self.gross(),
            net=self.net_exposure(), ratio=self.maintenance_ratio(), drawdown=dd,
            accrued_interest=self.accrued_interest,
        )
        self.history.append(st)
        return st

    # ---------------- 持久化 ----------------
    def to_state(self) -> dict:
        return {
            "cash": self.cash, "margin_debt": self.margin_debt,
            "accrued_interest": self.accrued_interest, "fees_paid": self.fees_paid,
            "total_interest": self.total_interest, "total_borrow_fee": self.total_borrow_fee,
            "liquidation_count": self.liquidation_count,
            "fills": self.fill_history[-200:],
            "positions": {s: {"qty": p.qty, "avg_cost": p.avg_cost, "sellable": p.sellable,
                              "today_buy": p.today_buy, "last_price": p.last_price,
                              "realized": p.realized, "borrow_fee": p.borrow_fee,
                              "opened_at": p.opened_at}
                          for s, p in self.positions.items() if abs(p.qty) > 1e-9},
        }

    def load_state(self, d: dict) -> None:
        self.cash = float(d.get("cash", self.cash))
        self.margin_debt = float(d.get("margin_debt", 0.0))
        self.accrued_interest = float(d.get("accrued_interest", 0.0))
        self.fees_paid = float(d.get("fees_paid", 0.0))
        self.total_interest = float(d.get("total_interest", 0.0))
        self.total_borrow_fee = float(d.get("total_borrow_fee", 0.0))
        self.liquidation_count = int(d.get("liquidation_count", 0))
        self.fill_history = list(d.get("fills") or [])
        for sym, v in (d.get("positions") or {}).items():
            p = self.pos(sym)
            p.qty = float(v.get("qty", 0.0))
            p.avg_cost = float(v.get("avg_cost", 0.0))
            # 重启视为已过夜：T+1 待解冻的买单直接算可卖（否则隔天重启后永远卖不掉）
            p.sellable = max(float(v.get("sellable", 0.0)), p.qty) if p.qty > 0 else 0.0
            p.today_buy = 0.0
            p.last_price = float(v.get("last_price", 0.0))
            p.realized = float(v.get("realized", 0.0))
            p.borrow_fee = float(v.get("borrow_fee", 0.0))
            p.opened_at = v.get("opened_at", "")

    def positions_list(self) -> list[dict]:
        out = []
        for p in self.positions.values():
            if abs(p.qty) > 1e-9:
                out.append(p.to_dict(self.fx_of(p.symbol)))
        return sorted(out, key=lambda d: -abs(d["mv"]))

    def summary(self) -> dict:
        eq = self.equity()
        return {
            "equity": round(eq, 2),
            "cash": round(self.cash, 2),
            "margin_debt": round(self.margin_debt, 2),
            "accrued_interest": round(self.accrued_interest, 2),
            "long_mv": round(self.long_mv(), 2),
            "short_mv": round(self.short_mv(), 2),
            "gross": round(self.gross(), 2),
            "net": round(self.net_exposure(), 2),
            "leverage": round(self.gross() / eq, 3) if eq > 0 else 0.0,
            "ratio": round(self.maintenance_ratio(), 3),
            "fees_paid": round(self.fees_paid, 2),
            "interest": round(self.total_interest, 2),
            "borrow_fee": round(self.total_borrow_fee, 2),
            "realized": round(sum(p.realized for p in self.positions.values()), 2),
            "liquidations": self.liquidation_count,
            "positions": len([p for p in self.positions.values() if abs(p.qty) > 1e-9]),
        }
