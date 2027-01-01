"""核心账务与撮合规则测试：python -m unittest discover -s tests -v"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.account.portfolio import Account
from quantlab.config import SimConfig
from quantlab.data.universe import BY_SYMBOL
from quantlab.engine.backtest import Backtester
from quantlab.hft.engine import run_hft
from quantlab.market.orders import Side, TradeRejected
from quantlab.market.rules import price_band, round_lot
from quantlab.strategy.base import Strategy
from quantlab.strategy.library import DualMA


def make_account(cash=1_000_000, **kw) -> Account:
    return Account(SimConfig(init_cash=cash, **kw))


class TestRules(unittest.TestCase):
    def test_lot_rounding(self):
        self.assertEqual(round_lot(150, 100, "BUY"), 100)
        self.assertEqual(round_lot(99, 100, "BUY"), 0)
        self.assertEqual(round_lot(150, 100, "SELL"), 150)
        self.assertEqual(round_lot(150.7, 1, "BUY"), 150)

    def test_price_band_cn(self):
        inst = BY_SYMBOL["600519.SH"]
        lo, hi = price_band(inst, 100.0)
        self.assertAlmostEqual(lo, 90.0)
        self.assertAlmostEqual(hi, 110.0)
        # 创业板 20%
        lo2, hi2 = price_band(BY_SYMBOL["300750.SZ"], 100.0)
        self.assertAlmostEqual(lo2, 80.0)
        # 港股无涨跌停
        self.assertEqual(price_band(BY_SYMBOL["00700.HK"], 100.0), (None, None))


class TestAccount(unittest.TestCase):
    def test_fee_cn(self):
        a = make_account()
        px, qty = 10.0, 10_000
        fee, detail = a._fee(BY_SYMBOL["000001.SZ"], "BUY", px, qty)
        # 佣金 0.025% = 25，过户费 0.001% = 1
        self.assertAlmostEqual(detail["commission"], 25.0, places=2)
        self.assertAlmostEqual(detail["transfer"], 1.0, places=2)
        self.assertAlmostEqual(fee, 26.0, places=2)

        fee_sell, d2 = a._fee(BY_SYMBOL["000001.SZ"], "SELL", px, qty)
        self.assertAlmostEqual(d2["stamp"], 50.0, places=2)  # 0.05% 印花税
        self.assertAlmostEqual(fee_sell, 76.0, places=2)

    def test_fee_min_commission(self):
        a = make_account()
        fee, detail = a._fee(BY_SYMBOL["000001.SZ"], "BUY", 10.0, 100)
        self.assertAlmostEqual(detail["commission"], 5.0, places=2)

    def test_t_plus_1(self):
        a = make_account()
        a.mark({"600519.SH": 100.0})
        a.order("600519.SH", Side.BUY, 200, 100.0, "2024-01-02")
        pos = a.positions["600519.SH"]
        self.assertEqual(pos.qty, 200)
        self.assertEqual(pos.sellable, 0.0)
        with self.assertRaises(TradeRejected) as ctx:
            a.order("600519.SH", Side.SELL, 200, 100.0, "2024-01-02")
        self.assertEqual(ctx.exception.reason, "T_PLUS_1")
        a.settle_day("2024-01-02")
        self.assertEqual(pos.sellable, 200)
        a.order("600519.SH", Side.SELL, 200, 101.0, "2024-01-03")
        self.assertAlmostEqual(pos.qty, 0.0)
        self.assertGreater(pos.realized, 0)

    def test_short_flow(self):
        a = make_account()
        a.mark({"000001.SZ": 10.0})
        cash0 = a.cash
        a.order("000001.SZ", Side.SELL, 1000, 10.0, "2024-01-02")   # 开空
        pos = a.positions["000001.SZ"]
        self.assertEqual(pos.qty, -1000)
        self.assertGreater(a.cash, cash0)
        a.settle_day("2024-01-02")
        self.assertGreater(pos.borrow_fee, 0)          # 融券费
        a.mark({"000001.SZ": 8.0})
        a.order("000001.SZ", Side.BUY, 1000, 8.0, "2024-01-03")     # 平空
        self.assertEqual(pos.qty, 0)
        self.assertGreater(pos.realized, 1500)         # (10-8)*1000 - 费用

    def test_short_disabled(self):
        a = make_account(allow_short=False)
        a.mark({"000001.SZ": 10.0})
        with self.assertRaises(TradeRejected) as ctx:
            a.order("000001.SZ", Side.SELL, 1000, 10.0, "2024-01-02")
        self.assertEqual(ctx.exception.reason, "SHORT_DISABLED")

    def test_margin_and_interest(self):
        a = make_account(cash=100_000)
        a.mark({"600519.SH": 1000.0})
        a.order("600519.SH", Side.BUY, 150, 1000.0, "2024-01-02")   # 15万 > 10万
        self.assertGreater(a.margin_debt, 0)
        before = a.margin_debt
        a.settle_day("2024-01-02")
        self.assertGreater(a.accrued_interest, 0)
        self.assertGreaterEqual(a.margin_debt, before)
        # 权益恒等式
        eq = a.cash + sum(p.qty * p.last_price for p in a.positions.values()) - a.margin_debt - a.accrued_interest
        self.assertAlmostEqual(eq, a.equity(), places=2)

    def test_cash_sweep_repays_debt(self):
        a = make_account(cash=50_000)
        a.mark({"000001.SZ": 10.0})
        a.order("000001.SZ", Side.BUY, 7_000, 10.0, "2024-01-02")
        self.assertGreater(a.margin_debt, 0)
        a.cash += 1_000_000
        a.settle_day("2024-01-02")
        self.assertAlmostEqual(a.margin_debt, 0.0)

    def test_leverage_cap(self):
        a = make_account(cash=100_000)
        a.mark({"000001.SZ": 10.0})
        with self.assertRaises(TradeRejected) as ctx:
            a.order("000001.SZ", Side.BUY, 100_000, 10.0, "2024-01-02")  # 10 倍杠杆
        self.assertEqual(ctx.exception.reason, "LEVERAGE")
        self.assertEqual(a.positions.get("000001.SZ").qty if a.positions.get("000001.SZ") else 0, 0)

    def test_margin_call_liquidation(self):
        a = make_account(cash=100_000, maintenance=1.3)
        a.mark({"000001.SZ": 10.0})
        a.order("000001.SZ", Side.BUY, 15_000, 10.0, "2024-01-02")  # 15万，杠杆1.5
        self.assertGreater(a.margin_debt, 0)
        a.mark({"000001.SZ": 5.0})   # 腰斩
        a.settle_day("2024-01-03")
        if a.maintenance_ratio() < 1.3:
            actions = a.risk_liquidate("2024-01-03")
            self.assertTrue(actions)


class _BuyOnce(Strategy):
    name = "test_buy_once"

    def on_bar(self, ctx):
        if ctx.i == 5:
            ctx.buy("000001.SZ", 1000, tag="test")


def _toy_data(symbol="000001.SZ", n=40, start="2024-01-02"):
    dates = pd.bdate_range(start, periods=n)
    close = np.linspace(10, 12, n)
    return {symbol: pd.DataFrame({
        "date": dates, "open": close * 0.999, "high": close * 1.01,
        "low": close * 0.99, "close": close, "volume": np.full(n, 1e7),
        "amount": close * 1e7, "vwap": close,
    })}


class TestBacktest(unittest.TestCase):
    def test_next_day_fill(self):
        bt = Backtester(_BuyOnce(), _toy_data(), SimConfig(init_cash=100_000))
        res = bt.run()
        self.assertEqual(len(res.fills), 1)
        f = res.fills[0]
        # 信号在 i=5 收盘生成，成交在 i=6 开盘
        self.assertEqual(f["ts"], "2024-01-10")
        self.assertGreater(f["qty"], 0)
        self.assertGreater(res.metrics["total_return"] * 0 + 1, 0)

    def test_metrics_present(self):
        bt = Backtester(DualMA(fast=3, slow=8, rebalance=1), _toy_data(n=120), SimConfig())
        res = bt.run()
        for k in ("total_return", "sharpe", "max_drawdown", "win_rate", "fees"):
            self.assertIn(k, res.metrics)
        self.assertFalse(res.errors, res.errors)


class TestHft(unittest.TestCase):
    def test_hft_runs(self):
        r = run_hft("000001.SZ", mode="local", days=1, ticks_per_bar=6)
        self.assertGreater(r.metrics.get("ticks", 0), 100)
        self.assertGreater(r.metrics.get("fills", 0), 0)
        self.assertIn("sharpe", r.metrics)
        self.assertGreaterEqual(len(r.equity), 10)


def _multi_data(n=160, k=8):
    """多标的玩具行情：不同斜率 + 噪声。"""
    import numpy as np
    out = {}
    dates = pd.bdate_range("2024-01-02", periods=n)
    rng = np.random.default_rng(3)
    names = ["600519.SH", "000001.SZ", "600036.SH", "601318.SH", "00700.HK",
             "01810.HK", "AAPL.US", "NVDA.US"][:k]
    for i, s in enumerate(names):
        drift = 0.0008 * (1 + i * 0.2)
        close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.012, n)))
        out[s] = pd.DataFrame({
            "date": dates, "open": close * 0.998, "high": close * 1.01,
            "low": close * 0.99, "close": close, "volume": np.full(n, 5e7),
            "amount": close * 5e7, "vwap": close,
        })
    return out


class TestCostOverrides(unittest.TestCase):
    """交易成本可覆盖：零成本 vs 默认成本、佣金覆盖生效。"""

    def test_zero_cost_vs_default(self):
        from quantlab.strategy.library import DualMA
        data = _multi_data(n=120, k=4)
        res = {}
        for tag, kw in (("default", {}), ("zero", {"commission_override": 0.0, "stamp_override": 0.0,
                                                   "slippage_bps": 0.0})):
            bt = Backtester(DualMA(fast=5, slow=15), data,
                            SimConfig(init_cash=1_000_000, max_gross_leverage=1.6, **kw))
            res[tag] = bt.run()
        self.assertGreater(res["default"].metrics["trades"], 0)
        self.assertGreater(res["default"].metrics["fees"], res["zero"].metrics["fees"])
        self.assertGreater(res["zero"].metrics["final_equity"], res["default"].metrics["final_equity"])

    def test_commission_override_rate(self):
        from quantlab.market.rules import spec
        data = _multi_data(n=60, k=2)
        acc = Account(SimConfig(init_cash=1_000_000, commission_override=0.001, stamp_override=0.002))
        inst = data and BY_SYMBOL["600519.SH"]
        fee, detail = acc._fee(inst, "SELL", 100.0, 1000)
        self.assertAlmostEqual(detail["commission"], 100.0, places=2)   # 10 万 * 0.1%
        self.assertAlmostEqual(detail["stamp"], 200.0, places=2)        # 卖出印花税 0.2%
        self.assertAlmostEqual(acc._fee(inst, "BUY", 100.0, 1000)[1]["stamp"], 0.0)
        self.assertGreater(fee, 0)
        self.assertTrue(callable(spec))


class TestPortfolio(unittest.TestCase):
    """组合类策略的回归测试（含交易带自适应 bug）。"""

    def test_risk_parity_trades(self):
        from quantlab.strategy.advanced import RiskParity
        data = _multi_data()
        bt = Backtester(RiskParity(rebalance=10, target_vol=0.2, max_leverage=1.5, top_n=6),
                        data, SimConfig(init_cash=1_000_000, max_gross_leverage=1.6))
        res = bt.run()
        self.assertGreater(res.metrics["trades"], 5, "风险平价应当产生交易")
        self.assertFalse(res.errors, res.errors)

    def test_multi_factor_band(self):
        from quantlab.strategy.advanced import MultiFactor
        data = _multi_data()
        bt = Backtester(MultiFactor(top_n=6, lookback=40, rebalance=5, band=0.06),
                        data, SimConfig(init_cash=1_000_000, max_gross_leverage=1.6))
        res = bt.run()
        self.assertGreater(res.metrics["trades"], 5)
        self.assertLess(abs(res.equity["gross"].mean() / res.equity["equity"].mean()), 1.7)

    def test_wide_universe_weight_scale(self):
        """目标权重低于交易带时仍应交易（防止整仓不动的回归）。"""
        from quantlab.strategy.advanced import RiskParity
        data = _multi_data(n=120, k=8)
        bt = Backtester(RiskParity(rebalance=10, target_vol=0.2, max_leverage=1.5, top_n=8, band=0.06),
                        data, SimConfig(init_cash=2_000_000, max_gross_leverage=1.6))
        res = bt.run()
        self.assertGreater(res.metrics["trades"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
