"""一键再平衡：按目标权重算出买卖清单，并可一键执行到模拟账户。"""
from __future__ import annotations

from ..data.universe import UNIVERSE
from ..market.orders import Side, TradeRejected

BY_SYMBOL = {i.symbol: i for i in UNIVERSE}


def _lot(symbol: str) -> int:
    inst = BY_SYMBOL.get(symbol)
    return int(inst.lot) if inst and inst.lot else 100


def _price(app, symbol: str) -> float:
    live = getattr(getattr(app, "live", None), "prices", {}) or {}
    return float(live.get(symbol) or (app.prices or {}).get(symbol) or 0)


def plan(app, symbols: list[str], leverage: float = 1.0, min_order: float = 1000.0,
         lock=None) -> dict:
    symbols = [s for s in dict.fromkeys(symbols or []) if s in BY_SYMBOL]
    if not symbols:
        return {"error": "没有有效的目标标的"}
    lev = max(0.0, min(float(leverage or 1.0), 3.0))
    with_lock = lock
    if with_lock:
        with_lock.acquire()
    try:
        app.account.mark(app.prices)
        equity = float(app.account.equity())
    finally:
        if with_lock:
            with_lock.release()
    if equity <= 0:
        return {"error": "账户权益为 0，无法调仓"}
    w = 1.0 / len(symbols)
    rows, orders = [], []
    for sym in symbols:
        px = _price(app, sym)
        if px <= 0:
            rows.append({"symbol": sym, "name": BY_SYMBOL[sym].name, "error": "无行情"})
            continue
        pos = app.account.pos(sym)
        cur_qty = float(getattr(pos, "qty", 0) or 0)
        cur_notional = cur_qty * px
        target = equity * lev * w
        delta = target - cur_notional
        lot = _lot(sym)
        qty = int(round(abs(delta) / px / lot)) * lot
        row = {
            "symbol": sym, "name": BY_SYMBOL[sym].name, "price": round(px, 3),
            "cur_qty": cur_qty, "cur_notional": round(cur_notional, 2),
            "target_notional": round(target, 2), "delta": round(delta, 2),
            "lot": lot, "qty": qty,
            "side": "BUY" if delta > 0 else ("SELL" if delta < 0 else "—"),
        }
        if qty > 0 and abs(delta) >= min_order:
            orders.append({"symbol": sym, "side": row["side"], "qty": qty,
                           "price": round(px, 3), "notional": round(qty * px, 2)})
            row["action"] = f"{'买入' if delta > 0 else '卖出'} {qty} 股"
        else:
            row["action"] = "跳过（差额小于阈值）" if qty > 0 else "不动"
        rows.append(row)
    buy = sum(o["notional"] for o in orders if o["side"] == "BUY")
    sell = sum(o["notional"] for o in orders if o["side"] == "SELL")
    return {
        "equity": round(equity, 2), "leverage": lev, "targets": len(symbols),
        "cash": round(float(app.account.cash), 2),
        "rows": rows, "orders": orders,
        "buy_notional": round(buy, 2), "sell_notional": round(sell, 2),
        "note": f"等权 {len(symbols)} 只，目标总仓位 {lev:.2f} × 权益 = {equity * lev:,.0f} 元；买入 {len([o for o in orders if o['side'] == 'BUY'])} 笔 / 卖出 {len([o for o in orders if o['side'] == 'SELL'])} 笔",
    }


def execute(app, orders: list[dict], lock=None) -> dict:
    from datetime import datetime
    fills, errors = [], []
    for o in orders or []:
        sym, side, qty = str(o.get("symbol") or ""), str(o.get("side") or "").upper(), float(o.get("qty") or 0)
        px = _price(app, sym)
        if sym not in BY_SYMBOL or side not in ("BUY", "SELL") or qty <= 0 or px <= 0:
            errors.append({"symbol": sym, "error": "参数无效或无行情"})
            continue
        if lock:
            lock.acquire()
        try:
            app.account.mark(app.prices)
            got = app.account.order(sym, Side(side), qty, px,
                                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"), tag="rebalance")
            fills.extend(f.to_dict() for f in got)
        except Exception as exc:  # noqa: BLE001
            errors.append({"symbol": sym, "error": str(exc)})
        finally:
            if lock:
                lock.release()
    try:
        app.save_account_state()
    except Exception:  # noqa: BLE001
        pass
    return {"ok": not errors, "filled": len(fills), "fills": fills, "errors": errors}
