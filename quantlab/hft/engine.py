"""高频引擎入口：行情 → tick → 撮合 → 结果。"""
from __future__ import annotations

import pandas as pd

from ..ai.deepseek import DeepSeekClient
from ..ai.hft_alpha import DeepSeekAlpha
from ..config import MARKETS
from ..data.fetch import load_minute
from ..data.generator import synth_ticks
from ..data.universe import BY_SYMBOL
from ..hft.alpha import LocalAlpha
from ..hft.simulator import HftConfig, HftResult, HftSimulator


def prepare_ticks(symbol: str, days: int = 5, ticks_per_bar: int = 12) -> tuple[pd.DataFrame, str]:
    minute = load_minute(symbol)
    if minute.empty:
        from ..data.generator import synth_minute
        minute = synth_minute(BY_SYMBOL[symbol], days=days)
        src = "synthetic"
    else:
        src = str(minute["source"].iloc[0]) if "source" in minute.columns else "real"
        dates = sorted(minute["date"].unique())[-days:]
        minute = minute[minute["date"].isin(dates)]
    minute = minute.reset_index(drop=True)
    ticks = synth_ticks(minute, ticks_per_bar=ticks_per_bar)
    ticks["bid_size"] = ticks["bid_size"].clip(lower=1)
    ticks["ask_size"] = ticks["ask_size"].clip(lower=1)
    return ticks, src


def run_hft(symbol: str, mode: str = "local", days: int = 5, cfg: HftConfig | None = None,
            client: DeepSeekClient | None = None, ai_every: int | None = None,
            ticks_per_bar: int = 12, seed: int = 7) -> HftResult:
    if symbol not in BY_SYMBOL:
        raise KeyError(f"未知标的 {symbol}")
    inst = BY_SYMBOL[symbol]
    ticks, src = prepare_ticks(symbol, days=days, ticks_per_bar=ticks_per_bar)
    cfg = cfg or HftConfig(tick=MARKETS[inst.market].tick)
    if ai_every:
        cfg.ai_every = ai_every
    local = LocalAlpha()
    ai = None
    if mode in ("ai", "hybrid"):
        client = client or DeepSeekClient()
        ai = DeepSeekAlpha(client=client)
    sim = HftSimulator(symbol, ticks, cfg, alpha=local, ai=ai, mode=mode)
    res = sim.run()
    res.diagnostics["data_source"] = src
    res.diagnostics["bars"] = len(ticks)
    res.diagnostics["days"] = int(ticks["ts"].dt.normalize().nunique()) if len(ticks) else 0
    return res


def run_hft_multi(symbols: list[str], mode: str = "local", days: int = 5,
                  cfg: HftConfig | None = None, client: DeepSeekClient | None = None) -> dict:
    out = {"mode": mode, "symbols": {}, "aggregate": {}}
    total_pnl = 0.0
    total_fills = 0
    for s in symbols:
        try:
            r = run_hft(s, mode=mode, days=days, cfg=cfg, client=client)
            out["symbols"][s] = {
                "metrics": r.metrics, "source": r.diagnostics.get("data_source"),
                "alpha_weights": r.alpha_weights,
                "equity": r.equity[:: max(1, len(r.equity) // 240)],
            }
            total_pnl += r.metrics.get("pnl", 0.0)
            total_fills += r.metrics.get("fills", 0)
        except Exception as e:  # noqa: BLE001
            out["symbols"][s] = {"error": str(e)[:200]}
    out["aggregate"] = {"pnl": round(total_pnl, 2), "fills": total_fills, "count": len(symbols)}
    return out
