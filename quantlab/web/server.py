"""本地 Web 控制台：模拟交易 / 回测 / 高频 / AI 状态。

纯标准库 http.server，无第三方依赖。默认 http://127.0.0.1:8787
"""
from __future__ import annotations

import json
import mimetypes
import os
import threading
import time
import traceback
import re
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from ..account import accounts
from ..account.portfolio import Account
from ..ai.deepseek import DeepSeekClient
from ..config import DATA_DIR, RUNS_DIR, WEB_DIR, SimConfig
from ..data.fetch import daily_path, fetch_daily, load_daily, load_minute, load_universe_daily
from ..data.universe import BY_SYMBOL, UNIVERSE
from ..engine.backtest import Backtester
from ..hft.engine import run_hft
from ..market.orders import Side, TradeRejected
from ..strategy.library import REGISTRY
from .live import LiveBook

STATE_LOCK = threading.Lock()
RUN_FILE_RE = re.compile(r"^\d{8}_\d{6}_.+\.json$")

# ---------------- 策略实验室 · 参数网格扫描 ----------------
LAB_LOCK = threading.Lock()
LAB_STATE = {"running": False, "done": 0, "total": 0, "rows": [], "error": None,
             "strategy": "", "started": None, "finished": None, "symbols": None, "cancel": False}
LAB_MAX_COMBOS = 24


def _lab_snapshot() -> dict:
    with LAB_LOCK:
        return dict(LAB_STATE, rows=list(LAB_STATE["rows"]))


# ---------------- 多策略擂台 ----------------
ARENA_LOCK = threading.Lock()
ARENA_STATE = {"running": False, "done": 0, "total": 0, "rows": [], "error": None,
               "started": None, "finished": None, "corr": [], "symbols": None}


def _run_files(limit: int = 20) -> list[Path]:
    """runs/ 里真正属于回测/组合的结果文件（排除 paper_account.json 这类账户快照）。"""
    files = [f for f in RUNS_DIR.glob("*.json") if RUN_FILE_RE.match(f.name)]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)[:limit]


def _record_equity(source: str, date: str | None = None) -> dict:
    """权益快照：主账户写进全局 equity_history（复盘页），其他账户只记进自己的序列，避免混在一起。"""
    from ..account import equity

    if APP.account_id == accounts.DEFAULT_ID:
        rec = equity.record(APP, source=source, date=date)
    else:
        s = APP.account.summary()
        rec = {"date": str(date or getattr(APP.live, "date", ""))[:10],
               "equity": float(s.get("equity") or 0), "source": source}
    accounts.record_point(APP.account_id, rec.get("date") or "", rec.get("equity") or 0)
    return rec


def _arena_snapshot() -> dict:
    with ARENA_LOCK:
        return dict(ARENA_STATE, rows=list(ARENA_STATE["rows"]))


def _arena_worker(keys, symbols, start, init_cash, lev, allow_short):
    import inspect
    try:
        data = load_universe_daily(symbols, start="2023-01-01")
        cfg = SimConfig(init_cash=init_cash, max_gross_leverage=lev, allow_short=allow_short,
                        allow_margin=True)
        for key in keys:
            cls = REGISTRY[key]
            sig = inspect.signature(cls.__init__)
            params = {}
            if "symbols" in sig.parameters and symbols:
                params["symbols"] = symbols
            if key == "pairs":
                params.setdefault("sym_a", "600519.SH")
                params.setdefault("sym_b", "000858.SZ")
            if key in ("grid", "vol_target"):
                params.setdefault("symbol", "000001.SZ")
            t0 = time.time()
            try:
                res = Backtester(cls(**params), data, cfg, start=start).run()
                m = dict(res.metrics or {})
                eq = res.to_dict(include_series=True).get("equity") or []
                series = [[str(r.get("date") or r.get("ts") or "")[:10], round(float(r.get("equity") or 0), 2)] for r in eq]
                row = {"ok": True, "key": key, "name": getattr(cls, "name", key), "params": params,
                       "metrics": {k: m.get(k) for k in (
                           "total_return", "cagr", "sharpe", "max_drawdown", "win_rate",
                           "profit_factor", "trades", "fees", "final_equity", "turnover_x")},
                       "equity": series, "secs": round(time.time() - t0, 2)}
            except Exception as exc:  # noqa: BLE001
                row = {"ok": False, "key": key, "name": key, "error": str(exc), "secs": round(time.time() - t0, 2)}
            with ARENA_LOCK:
                ARENA_STATE["rows"].append(row)
                ARENA_STATE["done"] += 1
        rows = [r for r in ARENA_STATE["rows"] if r.get("ok") and r.get("equity")]
        with ARENA_LOCK:
            ARENA_STATE["corr"] = _arena_corr(rows)
    except Exception as exc:  # noqa: BLE001
        with ARENA_LOCK:
            ARENA_STATE["error"] = str(exc)
    finally:
        with ARENA_LOCK:
            ARENA_STATE["running"] = False
            ARENA_STATE["finished"] = datetime.now().isoformat(timespec="seconds")


def _arena_corr(rows) -> dict:
    rets = {}
    for r in rows:
        eq = r.get("equity") or []
        s = {}
        for i in range(1, len(eq)):
            try:
                a, b = float(eq[i - 1][1]), float(eq[i][1])
            except (TypeError, ValueError, IndexError):
                continue
            if a > 0:
                s[str(eq[i][0])] = b / a - 1
        rets[r["key"]] = s
    keys = list(rets)
    out = {"keys": keys, "matrix": []}
    for a in keys:
        row = []
        for b in keys:
            common = [d for d in rets[a] if d in rets[b]]
            if len(common) < 3:
                row.append(None)
                continue
            xs = [rets[a][d] for d in common]
            ys = [rets[b][d] for d in common]
            n = len(xs)
            mx, my = sum(xs) / n, sum(ys) / n
            cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            vx = sum((x - mx) ** 2 for x in xs) ** 0.5
            vy = sum((y - my) ** 2 for y in ys) ** 0.5
            row.append(round(cov / (vx * vy), 3) if vx > 0 and vy > 0 else None)
        out["matrix"].append(row)
    return out


def _lab_worker(key, base, combos, symbols, start, init_cash, lev, allow_short):
    import inspect
    try:
        cls = REGISTRY[key]
        sig = inspect.signature(cls.__init__)
        data = load_universe_daily(symbols, start="2023-01-01")
        cfg = SimConfig(init_cash=init_cash, max_gross_leverage=lev, allow_short=allow_short,
                        allow_margin=True)
        for combo in combos:
            if LAB_STATE.get("cancel"):
                break
            params = dict(base)
            params.update(combo)
            valid = {k: v for k, v in params.items() if k in sig.parameters}
            if "symbols" in sig.parameters and symbols:
                valid["symbols"] = symbols
            if key == "pairs":
                valid.setdefault("sym_a", "600519.SH")
                valid.setdefault("sym_b", "000858.SZ")
            if key in ("grid", "vol_target"):
                valid.setdefault("symbol", "000001.SZ")
            t0 = time.time()
            try:
                res = Backtester(cls(**valid), data, cfg, start=start).run()
                m = dict(res.metrics or {})
                row = {"ok": True, "params": valid,
                       "metrics": {k: m.get(k) for k in (
                           "total_return", "cagr", "sharpe", "max_drawdown", "win_rate",
                           "profit_factor", "trades", "fees", "final_equity", "turnover_x")},
                       "span": [m.get("start"), m.get("end")], "secs": round(time.time() - t0, 2)}
            except Exception as exc:  # noqa: BLE001
                row = {"ok": False, "params": valid, "error": str(exc), "secs": round(time.time() - t0, 2)}
            with LAB_LOCK:
                LAB_STATE["rows"].append(row)
                LAB_STATE["done"] += 1
    except Exception as exc:  # noqa: BLE001
        with LAB_LOCK:
            LAB_STATE["error"] = str(exc)
    finally:
        with LAB_LOCK:
            LAB_STATE["running"] = False
            LAB_STATE["finished"] = datetime.now().isoformat(timespec="seconds")


class AppState:
    def __init__(self):
        accounts.ensure()
        self.account_id = accounts.ensure().get("active") or accounts.DEFAULT_ID
        self.cfg = SimConfig(init_cash=accounts.initial_of(self.account_id))
        self.account = Account(self.cfg)
        self.prices: dict[str, float] = {}
        self.prev_close: dict[str, float] = {}
        self.names: dict[str, str] = {}
        self.last_backtest: dict | None = None
        self.last_portfolio: dict | None = None
        self.last_hft: dict | None = None
        self.client = DeepSeekClient()
        self.load_prices()
        self.load_account_state()
        last = "2026-11-06"
        for inst in UNIVERSE[:5]:
            df = load_daily(inst.symbol)
            if len(df):
                last = str(df["date"].max())[:10]
                break
        self.live = LiveBook(self.account, self.prices, last)
        self.live.snapshot()
        self.leaderboard: dict | None = None
        self.lb_ts: float = 0.0

    def load_prices(self) -> None:
        for inst in UNIVERSE:
            df = load_daily(inst.symbol)
            if len(df):
                self.prices[inst.symbol] = float(df["close"].iloc[-1])
                self.prev_close[inst.symbol] = float(df["close"].iloc[-2]) if len(df) > 1 else float(df["close"].iloc[-1])
                self.names[inst.symbol] = inst.name
                p = self.account.positions.get(inst.symbol)
                if p:
                    p.last_price = self.prices[inst.symbol]

    # ---------------- 纸面账户持久化 ----------------
    def account_file(self):
        return accounts.state_path(self.account_id)

    def switch_account(self, aid: str) -> bool:
        """切到另一个纸面账户：换账户对象 + 换行情簿（沿用同一个模拟日期）。"""
        if not accounts.set_active(aid):
            return False
        accounts.set_date(self.account_id, str(self.live.date)[:10])
        self.account_id = aid
        self.cfg = SimConfig(init_cash=accounts.initial_of(aid))
        self.account = Account(self.cfg)
        self.load_account_state()
        self.live = LiveBook(self.account, self.prices,
                             accounts.date_of(aid) or str(self.live.date)[:10])
        self.live.snapshot()
        return True

    def accounts_payload(self) -> dict:
        rows = accounts.summary_rows(self.prices)
        for r in rows:
            r["active"] = r["id"] == self.account_id
        return {"active": self.account_id, "active_name": accounts.name_of(self.account_id),
                "items": rows}

    def load_account_state(self) -> None:
        p = self.account_file()
        if not p.exists():
            return
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            self.account.load_state(d)
            for s, pos in self.account.positions.items():
                if s in self.prices:
                    pos.last_price = self.prices[s]
        except Exception:  # noqa: BLE001
            pass

    def save_account_state(self) -> None:
        try:
            self.account_file().write_text(
                json.dumps(self.account.to_state(), ensure_ascii=False), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def overview(self) -> list[dict]:
        out = []
        for inst in UNIVERSE:
            px = self.prices.get(inst.symbol, 0.0)
            prev = self.prev_close.get(inst.symbol, px)
            df = load_daily(inst.symbol, start=(datetime.now().replace(year=datetime.now().year - 1)).strftime("%Y-%m-%d"))
            spark = [round(float(x), 3) for x in df["close"].tail(60).tolist()] if "close" in df.columns and len(df) else []
            if not px and len(df):
                px = float(df["close"].iloc[-1])
                prev = float(df["close"].iloc[-2]) if len(df) > 1 else px
            pos = self.account.positions.get(inst.symbol)
            amount = 0.0
            if "volume" in df.columns and len(df):
                try:
                    amount = float(df["volume"].iloc[-1]) * float(df["close"].iloc[-1])
                except (TypeError, ValueError):
                    amount = 0.0
            out.append({
                "symbol": inst.symbol, "name": inst.name, "market": inst.market,
                "price": round(px, 3), "change_pct": round((px / prev - 1) * 100, 2) if prev else 0.0,
                "currency": inst.currency, "lot": inst.lot, "sector": inst.sector,
                "spark": spark, "amount": round(amount, 0),
                "position": round(pos.qty, 2) if pos else 0.0,
            })
        return out


CANDIDATES = [
    ("rp_steady", "稳健配置", "risk_parity", {"target_vol": 0.18, "max_leverage": 1.4}),
    ("rp_balanced", "均衡配置", "risk_parity", {"target_vol": 0.24, "max_leverage": 1.7}),
    ("rp_aggressive", "进取配置", "risk_parity", {"target_vol": 0.30, "max_leverage": 1.9}),
    ("learned", "学习型选股", "learned", {}),
    ("multi_factor", "多因子选股", "multi_factor", {}),
    ("trend_vol", "趋势波动率", "trend_vol", {}),
    ("buy_hold", "等权买入持有", "buy_hold", {}),
]

APP = AppState()

PRESETS = {
    "steady": {"name": "稳健", "strategy": "risk_parity",
               "desc": "年化约 20%，最大回撤约 -12%",
               "params": {"target_vol": 0.18, "max_leverage": 1.4}},
    "balanced": {"name": "均衡", "strategy": "risk_parity",
                 "desc": "年化约 24%，最大回撤约 -15%，推荐",
                 "params": {"target_vol": 0.24, "max_leverage": 1.7}},
    "aggressive": {"name": "进取", "strategy": "risk_parity",
                   "desc": "年化约 25%，最大回撤约 -18%",
                   "params": {"target_vol": 0.30, "max_leverage": 1.9}},
}


def _json_default(o):
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o)
    if hasattr(o, "item"):
        return o.item()
    return str(o)


# ---------------- 数据新鲜度 / 后台刷新 ----------------
_DATE_TAIL_CACHE: dict[str, tuple[int, int, str]] = {}


def _last_date(symbol: str) -> str:
    """只读 CSV 末尾几行取最后一个交易日，避免整表解析。"""
    p = daily_path(symbol)
    try:
        st = p.stat()
    except OSError:
        return ""
    hit = _DATE_TAIL_CACHE.get(symbol)
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return hit[2]
    last = ""
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 256))
            tail = f.read().decode("utf-8", "ignore").strip().splitlines()
        if tail:
            last = tail[-1].split(",")[0].strip()[:10]
    except OSError:
        last = ""
    _DATE_TAIL_CACHE[symbol] = (st.st_mtime_ns, st.st_size, last)
    return last


def data_freshness() -> dict:
    rows = []
    for inst in UNIVERSE:
        last = _last_date(inst.symbol)
        rows.append({"symbol": inst.symbol, "name": inst.name, "market": inst.market, "last": last})
    ref = max((r["last"] for r in rows), default="")
    ref_dt = None
    if ref:
        try:
            ref_dt = datetime.strptime(ref, "%Y-%m-%d")
        except ValueError:
            ref_dt = None
    markets: dict[str, dict] = {}
    for r in rows:
        r["stale"] = bool(ref) and r["last"] < ref
        r["lag_days"] = None
        if ref_dt and r["last"]:
            try:
                r["lag_days"] = (ref_dt - datetime.strptime(r["last"], "%Y-%m-%d")).days
            except ValueError:
                pass
        m = markets.setdefault(r["market"],
                               {"market": r["market"], "count": 0, "stale": 0, "since": ""})
        m["count"] += 1
        m["stale"] += 1 if r["stale"] else 0
        m["since"] = max(m["since"], r["last"])
    stale = sorted([r for r in rows if r["stale"]],
                   key=lambda r: (r["last"] or "", r["symbol"]))
    return {"as_of": ref, "total": len(rows), "fresh": len(rows) - len(stale),
            "stale": stale, "stale_count": len(stale),
            "markets": sorted(markets.values(), key=lambda m: -m["count"])}


REFRESH_LOCK = threading.Lock()
REFRESH_STATE: dict = {
    "running": False, "total": 0, "done": 0, "ok": 0, "unchanged": 0, "failed": 0,
    "current": "", "log": [], "started": "", "finished": "", "error": "",
}


def _refresh_log(line: str) -> None:
    REFRESH_STATE["log"].append(f"{datetime.now().strftime('%H:%M:%S')} {line}")
    if len(REFRESH_STATE["log"]) > 40:
        REFRESH_STATE["log"] = REFRESH_STATE["log"][-40:]


def _refresh_worker(symbols: list[str]) -> None:
    for i, sym in enumerate(symbols, 1):
        inst = BY_SYMBOL.get(sym)
        if inst is None:
            REFRESH_STATE["failed"] += 1
            continue
        REFRESH_STATE["current"] = f"{inst.name} {sym}"
        old = _last_date(sym)
        try:
            df, src = fetch_daily(inst, "2023-01-01")
            if df is None or df.empty or str(src).startswith("synthetic"):
                REFRESH_STATE["failed"] += 1
                _refresh_log(f"{sym} 抓取失败（{str(src)[:48]}）")
            else:
                last_new = str(df["date"].max())[:10]
                df.to_csv(daily_path(sym), index=False, encoding="utf-8")
                if old and last_new <= old:
                    REFRESH_STATE["unchanged"] += 1
                    _refresh_log(f"{sym} 无更新（数据源最新仍为 {last_new}）")
                else:
                    REFRESH_STATE["ok"] += 1
                    _refresh_log(f"{sym} {old or '-'} → {last_new}")
        except Exception as e:  # noqa: BLE001
            REFRESH_STATE["failed"] += 1
            _refresh_log(f"{sym} {type(e).__name__}: {str(e)[:60]}")
        REFRESH_STATE["done"] = i
    try:
        APP.load_prices()
    except Exception:  # noqa: BLE001
        pass
    REFRESH_STATE["current"] = ""
    REFRESH_STATE["finished"] = datetime.now().strftime("%H:%M:%S")
    REFRESH_STATE["running"] = False


def start_refresh(symbols: list[str] | None = None, include_us: bool = False) -> dict:
    if symbols is None:
        fresh = data_freshness()
        symbols = [r["symbol"] for r in fresh["stale"]
                   if include_us or not r["symbol"].endswith(".US")]
    symbols = [s for s in symbols if s in BY_SYMBOL][:60]
    with REFRESH_LOCK:
        if REFRESH_STATE["running"]:
            return {"ok": False, "error": "刷新已在运行", "state": dict(REFRESH_STATE)}
        if not symbols:
            return {"ok": False, "error": "没有需要刷新的标的", "state": dict(REFRESH_STATE)}
        REFRESH_STATE.update({
            "running": True, "total": len(symbols), "done": 0, "ok": 0, "unchanged": 0, "failed": 0,
            "current": "", "log": [], "error": "",
            "started": datetime.now().strftime("%H:%M:%S"), "finished": "",
        })
        threading.Thread(target=_refresh_worker, args=(symbols,), daemon=True).start()
    return {"ok": True, "symbols": symbols, "state": dict(REFRESH_STATE)}


# ---------------- 每日数据管道（增量更新 + 缺口回溯 + 质检落盘） ----------------
PIPELINE_STATE: dict = {
    "running": False, "step": "", "current": "", "done": 0, "total": 0,
    "ok": 0, "unchanged": 0, "failed": 0, "log": [], "started": "", "finished": "",
    "error": "", "report": None,
}
AUTO_PIPELINE_HOUR, AUTO_PIPELINE_MIN = 16, 30
AUTO_PIPELINE = os.environ.get("QUANTLAB_AUTO_PIPELINE", "1") != "0"
PIPELINE_STATE_FILE = DATA_DIR / "pipeline_state.json"


def _pipe_log(line: str) -> None:
    PIPELINE_STATE["log"].append(f"{datetime.now().strftime('%H:%M:%S')} {line}")
    if len(PIPELINE_STATE["log"]) > 40:
        PIPELINE_STATE["log"] = PIPELINE_STATE["log"][-40:]


def _pipeline_worker(symbols: list[str]) -> None:
    from ..data import quality
    st = PIPELINE_STATE
    try:
        st["step"] = "增量更新（落后 + 缺口回溯）"
        st["total"] = len(symbols)
        for i, sym in enumerate(symbols, 1):
            inst = BY_SYMBOL.get(sym)
            st["current"] = f"{inst.name} {sym}" if inst else sym
            old = _last_date(sym)
            try:
                before = daily_path(sym).stat().st_size
            except OSError:
                before = -1
            if inst is None:
                st["failed"] += 1
            else:
                try:
                    df, src = fetch_daily(inst, "2023-01-01")
                    if df is None or df.empty or str(src).startswith("synthetic"):
                        st["failed"] += 1
                        _pipe_log(f"{sym} 抓取失败（{str(src)[:48]}）")
                    else:
                        last_new = str(df["date"].max())[:10]
                        df.to_csv(daily_path(sym), index=False, encoding="utf-8")
                        after = daily_path(sym).stat().st_size
                        if before == after and old and last_new <= old:
                            st["unchanged"] += 1
                            _pipe_log(f"{sym} 无更新（数据源最新仍为 {last_new}）")
                        else:
                            st["ok"] += 1
                            _pipe_log(f"{sym} {old or '-'} → {last_new} · {len(df)} 行")
                except Exception as e:  # noqa: BLE001
                    st["failed"] += 1
                    _pipe_log(f"{sym} {type(e).__name__}: {str(e)[:60]}")
            st["done"] = i
        st["step"] = "重载行情"
        try:
            APP.load_prices()
        except Exception:  # noqa: BLE001
            pass
        st["step"] = "质量校验"
        rep = quality.save_report(quality.analyse(force=True))
        st["report"] = {"score": rep["score"], "grade": rep["grade"], "as_of": rep["as_of"],
                        "file": f"quality_{rep['as_of']}.json", "summary": rep["summary"]}
        st["step"] = "完成"
    except Exception as e:  # noqa: BLE001
        st["error"] = f"{type(e).__name__}: {e}"
        st["step"] = "出错"
    finally:
        st["current"] = ""
        st["finished"] = datetime.now().strftime("%H:%M:%S")
        st["running"] = False
        _pipe_log(f"管道结束 · 更新 {st['ok']} / 无更新 {st['unchanged']} / 失败 {st['failed']}")
        try:
            PIPELINE_STATE_FILE.write_text(json.dumps(
                {"date": datetime.now().strftime("%Y-%m-%d"), "finished": st["finished"],
                 "ok": st["ok"], "unchanged": st["unchanged"], "failed": st["failed"]},
                ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass


def start_pipeline(markets: list[str] | None = None) -> dict:
    from ..data import quality
    with REFRESH_LOCK:
        if PIPELINE_STATE["running"]:
            return {"ok": False, "error": "数据管道已在运行", "state": dict(PIPELINE_STATE)}
        if REFRESH_STATE["running"]:
            return {"ok": False, "error": "行情刷新正在运行，稍后再试", "state": dict(PIPELINE_STATE)}
        rep = quality.analyse()
        include_us = bool(markets and any(str(m).upper() in ("US", "美股") for m in markets))
        targets = quality.refresh_targets(rep, include_us=include_us)
        PIPELINE_STATE.update({"running": True, "step": "质量预检", "current": "", "done": 0,
                               "total": len(targets), "ok": 0, "unchanged": 0, "failed": 0,
                               "log": [], "error": "", "report": None,
                               "started": datetime.now().strftime("%H:%M:%S"), "finished": ""})
        _pipe_log(f"质量预检：落后 + 缺口 {len(targets)} 只待补（{'含美股' if include_us else 'A 股/港股'}）")
        threading.Thread(target=_pipeline_worker, args=(targets,), daemon=True).start()
    return {"ok": True, "symbols": targets, "state": dict(PIPELINE_STATE)}


def _pipeline_payload() -> dict:
    last_date = ""
    if PIPELINE_STATE_FILE.exists():
        try:
            last_date = json.loads(PIPELINE_STATE_FILE.read_text(encoding="utf-8")).get("date", "")
        except Exception:  # noqa: BLE001
            last_date = ""
    return {"state": dict(PIPELINE_STATE),
            "auto": {"enabled": AUTO_PIPELINE, "hour": AUTO_PIPELINE_HOUR, "minute": AUTO_PIPELINE_MIN,
                     "last_date": last_date, "today": datetime.now().strftime("%Y-%m-%d")}}


ALERT_SEC = int(os.environ.get("QUANTLAB_ALERT_SEC", "60") or 60)


def _report_loop() -> None:
    """盘后自动生成每日报告（QUANTLAB_REPORT_AUTO=0 关闭），每 10 分钟检查一次。"""
    import os as _os
    if _os.environ.get("QUANTLAB_REPORT_AUTO", "1") == "0":
        return
    last_day = ""
    while True:
        try:
            from ..data import reports as _reports
            name = _reports.auto_tick(APP)
            if name and name != last_day:
                last_day = name
                log(f"[report] auto saved {name}")
        except Exception as exc:  # noqa: BLE001
            log(f"[report] auto failed: {exc}")
        time.sleep(600)


def _alert_loop() -> None:
    """后台每分钟检查一次预警规则（QUANTLAB_ALERT_SEC=0 可关闭）。"""
    from ..market import alerts
    while True:
        try:
            if ALERT_SEC > 0:
                alerts.check()
                from ..market import screen_rules as _sr
                if _sr.state().get("total"):
                    _sr.check()
                    time.sleep(3)
        except Exception:  # noqa: BLE001
            pass
        time.sleep(max(5, ALERT_SEC or 60))


def _auto_pipeline_loop() -> None:
    while True:
        try:
            if AUTO_PIPELINE:
                now = datetime.now()
                today = now.strftime("%Y-%m-%d")
                done_today = False
                if PIPELINE_STATE_FILE.exists():
                    try:
                        done_today = (json.loads(PIPELINE_STATE_FILE.read_text(encoding="utf-8"))
                                      .get("date") == today)
                    except Exception:  # noqa: BLE001
                        done_today = False
                after = (now.hour, now.minute) >= (AUTO_PIPELINE_HOUR, AUTO_PIPELINE_MIN)
                if after and not done_today and not PIPELINE_STATE["running"] and not REFRESH_STATE["running"]:
                    r = start_pipeline(["A股", "港股"])
                    if r.get("ok"):
                        _pipe_log(f"定时任务 · {AUTO_PIPELINE_HOUR:02d}:{AUTO_PIPELINE_MIN:02d} 自动运行每日数据管道")
        except Exception:  # noqa: BLE001
            pass
        time.sleep(120)


class Handler(BaseHTTPRequestHandler):
    server_version = "QuantLab/1.0"

    # ---------------- 基础 ----------------
    def log_message(self, fmt, *args):  # 静默访问日志
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False, default=_json_default).encode("utf-8"))

    def _send_download(self, body: bytes, ctype: str, filename: str) -> None:
        """带 Content-Disposition 的下载响应（文件名用 RFC 5987 编码，中文也稳）。"""
        from urllib.parse import quote
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(filename)}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", 0) or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    # ---------------- 路由 ----------------
    def do_GET(self):  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        try:
            if path in ("/", "/index.html"):
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/"):])
            if path.startswith("/runs/"):
                return self._run_file(path[len("/runs/"):])
            if path == "/api/health":
                return self._json({"ok": True, "time": datetime.now().isoformat(timespec="seconds")})
            if path == "/api/data/freshness":
                return self._json(data_freshness())
            if path == "/api/data/refresh/status":
                return self._json(REFRESH_STATE)
            if path == "/api/quality":
                from ..data import quality
                return self._json(quality.analyse())
            if path == "/api/quality/history":
                from ..data import quality
                return self._json(quality.history())
            if path == "/api/pipeline/status":
                return self._json(_pipeline_payload())
            if path == "/api/sectors":
                from ..market import sectors
                return self._json(sectors.board())
            if path == "/api/alerts":
                from ..market import alerts
                return self._json(alerts.state())
            if path == "/api/reports":
                from ..data import reports
                return self._json({"reports": reports.list_reports()})
            if path == "/api/reports/read":
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                from ..data import reports
                return self._json(reports.read((q.get("name") or [""])[0]))
            if path == "/api/factors":
                from ..market import factors
                return self._json({"factors": factors.FACTORS})
            if path == "/api/export/list":
                from ..data import exporter
                return self._json(exporter.meta(APP))
            if path == "/api/export/all.zip":
                from ..data import exporter
                body, fname = exporter.build_zip(APP)
                return self._send_download(body, "application/zip", fname)
            if path.startswith("/api/export/") and (path.endswith(".csv") or path.endswith(".json")):
                from ..data import exporter
                stem = path[len("/api/export/"):]
                ds_id, fmt = stem.rsplit(".", 1)
                got = exporter.build_file(APP, ds_id, fmt)
                if not got:
                    return self._json({"error": "没有这个数据集"}, 404)
                body, fname = got
                ctype = "text/csv; charset=utf-8" if fmt == "csv" else "application/json; charset=utf-8"
                return self._send_download(body, ctype, fname)
            if path == "/api/overview":
                return self._json({"symbols": APP.overview(), "account": APP.account.summary()})
            if path == "/api/home":
                return self._json(self._home())
            if path == "/api/presets":
                return self._json(PRESETS)
            if path.startswith("/api/data/"):
                sym = path.split("/api/data/")[1]
                return self._json(self._bars(sym))
            if path == "/api/account/risk":
                return self._json(self._account_risk())
            if path == "/api/autopilot":
                from ..account import autopilot
                return self._json(autopilot.state())
            if path == "/api/equity/history":
                from ..account import equity
                return self._json(equity.summary())
            if path == "/api/journal":
                from ..account import journal
                return self._json(journal.state())
            if path == "/api/journal/export":
                from ..account import journal
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                md = journal.to_markdown((qs.get("tag") or [""])[0] or None, (qs.get("q") or [""])[0] or None)
                name = f"quantlab_journal_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
                return self._send_download(md.encode("utf-8"), "text/markdown; charset=utf-8", name)
            if path == "/api/screen/rules":
                from ..market import screen_rules
                return self._json(screen_rules.state())
            if path == "/api/account":
                return self._json(self._account_payload())
            if path == "/api/accounts":
                return self._json(APP.accounts_payload())
            if path == "/api/live/state":
                return self._json(APP.live.snapshot())
            if path == "/api/ai/status":
                return self._json(self._ai_status())
            if path == "/api/backtest/last":
                return self._json(APP.last_backtest or {"empty": True})
            if path == "/api/hft/last":
                return self._json(APP.last_hft or {"empty": True})
            if path == "/api/arena/status":
                return self._json(_arena_snapshot())
            if path == "/api/lab/status":
                return self._json(_lab_snapshot())
            if path == "/api/portfolio/last":
                return self._json(APP.last_portfolio or {"empty": True})
            if path == "/api/runs":
                files = _run_files()
                out = []
                for i, f in enumerate(files):
                    item = {"id": i, "name": f.name,
                            "mtime": datetime.fromtimestamp(f.stat().st_mtime).strftime("%m-%d %H:%M")}
                    try:
                        d = json.loads(f.read_text(encoding="utf-8"))
                        m = d.get("metrics") or {}
                        item["strategy"] = d.get("name", "")
                        item["total_return"] = m.get("total_return")
                        item["max_drawdown"] = m.get("max_drawdown")
                        item["sharpe"] = m.get("sharpe")
                        item["start"] = m.get("start")
                        item["end"] = m.get("end")
                        if d.get("kind") == "portfolio":
                            item["kind"] = "portfolio"
                            item["members"] = [
                                {"strategy": x.get("strategy"), "title": x.get("title"),
                                 "params": x.get("params")} for x in (d.get("members") or [])]
                            item["weights"] = d.get("weights") or {}
                            item["mode"] = d.get("mode")
                            item["leverage"] = d.get("leverage")
                            item["init_cash"] = d.get("init_cash")
                            item["symbols"] = d.get("symbols")
                    except Exception:  # noqa: BLE001
                        pass
                    out.append(item)
                return self._json(out)
            if path == "/api/runs/load":
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                try:
                    idx = int((q.get("id") or ["0"])[0])
                    files = _run_files()
                    if idx < 0 or idx >= len(files):
                        return self._json({"error": "没有这份历史回测"}, 404)
                    return self._json(json.loads(files[idx].read_text(encoding="utf-8")))
                except Exception as exc:  # noqa: BLE001
                    return self._json({"error": f"读取失败：{exc}"}, 400)
            if path == "/api/strategies":
                return self._json([{"key": k, "name": v.name, "desc": v.description,
                                    "params": _strategy_params(k)} for k, v in REGISTRY.items()])
            return self._json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            return self._json({"error": str(e), "trace": traceback.format_exc(limit=3)}, 500)

    def do_POST(self):  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        body = self._read_json()
        try:
            if path == "/api/trade":
                return self._json(self._trade(body))
            if path == "/api/data/refresh":
                return self._json(start_refresh(body.get("symbols"),
                                               bool(body.get("include_us", False))))
            if path == "/api/data/reload":
                APP.load_prices()
                return self._json({"ok": True, "prices": len(APP.prices)})
            if path == "/api/quality/run":
                from ..data import quality
                return self._json(quality.save_report(quality.analyse(force=True)))
            if path == "/api/pipeline/run":
                return self._json(start_pipeline(body.get("markets")))
            if path == "/api/reset":
                with STATE_LOCK:
                    APP.account = Account(APP.cfg)
                    APP.live.account = APP.account
                    APP.save_account_state()
                return self._json({"ok": True, "account": APP.account.summary()})
            if path == "/api/arena/scan":
                return self._json(self._arena_scan(body))
            if path == "/api/arena/optimize":
                return self._json(opt_optimize(body))
            if path == "/api/lab/scan":
                return self._json(self._lab_scan(body))
            if path == "/api/lab/cancel":
                with LAB_LOCK:
                    if LAB_STATE["running"]:
                        LAB_STATE["cancel"] = True
                return self._json({"ok": True, "state": _lab_snapshot()})
            if path == "/api/portfolio/report":
                from ..engine.report_export import build_portfolio_html
                pf = APP.last_portfolio
                if not pf or not pf.get("members"):
                    return self._json({"error": "还没有组合回测结果，先跑一次组合"})
                name = f"quantlab_portfolio_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                return self._json({"name": name, "html": build_portfolio_html(pf)})
            if path == "/api/rebalance/plan":
                from ..account import rebalance
                return self._json(rebalance.plan(APP, body.get("symbols") or [],
                                                 float(body.get("leverage", 1.0) or 1.0),
                                                 lock=STATE_LOCK))
            if path == "/api/rebalance/execute":
                from ..account import rebalance
                return self._json(rebalance.execute(APP, body.get("orders") or [], lock=STATE_LOCK))
            if path == "/api/backtest/report":
                from ..engine.report_export import build_backtest_html
                bt = APP.last_backtest
                if not bt:
                    return self._json({"error": "还没有回测结果，先跑一次回测"})
                name = f"quantlab_backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                return self._json({"name": name, "html": build_backtest_html(bt)})
            if path == "/api/runs/report-one":
                from ..engine.report_export import build_backtest_html, build_portfolio_html
                try:
                    idx = int(body.get("id", -1))
                except (TypeError, ValueError):
                    return self._json({"error": "id 不合法"}, 400)
                files = _run_files()
                if idx < 0 or idx >= len(files):
                    return self._json({"error": "没有这份历史回测"}, 404)
                try:
                    d = json.loads(files[idx].read_text(encoding="utf-8"))
                except Exception as exc:  # noqa: BLE001
                    return self._json({"error": f"读取失败：{exc}"}, 400)
                html = build_portfolio_html(d) if d.get("kind") == "portfolio" else build_backtest_html(d)
                name = f"quantlab_{d.get('name') or 'run'}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                return self._json({"name": name.replace(" ", "_"), "html": html})
            if path == "/api/runs/report":
                from ..engine.report_export import build_runs_html
                files = _run_files()
                items = []
                for f in files:
                    try:
                        d = json.loads(f.read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        continue
                    m = d.get("metrics") or {}
                    items.append({"name": f.name, "strategy": d.get("name") or d.get("strategy"),
                                  "kind": "组合" if d.get("kind") == "portfolio" else "",
                                  "mtime": datetime.fromtimestamp(f.stat().st_mtime).strftime("%m-%d %H:%M"),
                                  "total_return": m.get("total_return"), "sharpe": m.get("sharpe"),
                                  "max_drawdown": m.get("max_drawdown"),
                                  "start": m.get("start"), "end": m.get("end")})
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                return self._json({"name": f"quantlab_runs_{stamp}.html", "html": build_runs_html(items),
                                   "count": len(items)})
            if path == "/api/backtest/stress":
                from ..engine import stress
                return self._json(stress.analyse(APP.last_backtest, int(body.get("paths", 500) or 500)))
            if path == "/api/daily/run":
                from ..data import quality, reports
                from ..market import factors
                t0 = time.time()
                steps = []
                try:
                    APP.load_prices()
                    steps.append({"name": "重载行情", "ok": True, "detail": f"{len(APP.prices)} 只"})
                except Exception as exc:  # noqa: BLE001
                    steps.append({"name": "重载行情", "ok": False, "detail": str(exc)[:120]})
                try:
                    q = quality.save_report(quality.analyse(force=True))
                    steps.append({"name": "数据质检", "ok": True,
                                  "detail": f"评分 {q.get('score')}（{q.get('grade')}），最新交易日 {q.get('as_of')}",
                                  "score": q.get("score"), "grade": q.get("grade"), "as_of": q.get("as_of")})
                except Exception as exc:  # noqa: BLE001
                    q = {}
                    steps.append({"name": "数据质检", "ok": False, "detail": str(exc)[:120]})
                try:
                    sc = factors.screen(None, None, int(body.get("top", 10) or 10))
                    top = [{"rank": r["rank"], "symbol": r["symbol"], "name": r["name"], "score": r["score"]}
                           for r in (sc.get("rows") or [])[:10]]
                    steps.append({"name": "因子选股", "ok": True,
                                  "detail": f"扫描 {sc.get('scanned')} 只 · 用时 {sc.get('secs')}s",
                                  "top": top, "scanned": sc.get("scanned")})
                except Exception as exc:  # noqa: BLE001
                    top = []
                    steps.append({"name": "因子选股", "ok": False, "detail": str(exc)[:120]})
                try:
                    rep = reports.build(APP)
                    saved = reports.save(rep["md"], rep["date"])
                    steps.append({"name": "生成日报", "ok": True, "detail": saved})
                    report = {"name": saved, "md": rep["md"]}
                except Exception as exc:  # noqa: BLE001
                    report = None
                    steps.append({"name": "生成日报", "ok": False, "detail": str(exc)[:120]})
                return self._json({"ok": all(st["ok"] for st in steps), "steps": steps,
                                   "top": top, "report": report,
                                   "reports": reports.list_reports(),
                                   "secs": round(time.time() - t0, 2)})
            if path == "/api/reports/export":
                from ..data import reports
                name = str(body.get("name") or "")
                if not name:
                    got = reports.list_reports(1)
                    name = got[0]["name"] if got else ""
                if not name:
                    return self._json({"error": "还没有任何报告"})
                d = reports.read(name)
                if d.get("error"):
                    return self._json(d)
                return self._json({"name": name.replace(".md", ".html"),
                                   "html": reports.to_html(d["md"])})
            if path == "/api/reports/generate":
                from ..data import reports
                rep = reports.build(APP, body.get("date"))
                rep["saved"] = reports.save(rep["md"], rep["date"])
                rep["reports"] = reports.list_reports()
                return self._json(rep)
            if path == "/api/factors/ic":
                from ..market import factor_ic
                mk = body.get("markets")
                if isinstance(mk, str):
                    mk = [m for m in mk.split(",") if m]
                return self._json(factor_ic.ic_report(int(body.get("days", 240) or 240),
                                                      int(body.get("horizon", 5) or 5), mk))
            if path == "/api/factors/scan":
                from ..market import factors
                return self._json(factors.scan_cached(body.get("weights"), body.get("markets"),
                                                      int(body.get("top", 30) or 30)))
            if path == "/api/ai/pick":
                from ..market import ai_picker
                return self._json(ai_picker.pick(str(body.get("query") or ""),
                                                 body.get("top"),
                                                 bool(body.get("use_ai", True))))
            if path == "/api/screen":
                from ..market import screener
                mk = body.get("markets")
                if isinstance(mk, str):
                    mk = [m for m in mk.split(",") if m]
                return self._json(screener.screen(body.get("filters") or [], mk,
                                                  int(body.get("top", 50) or 50)))
            if path == "/api/review/vs":
                from ..account import compare
                try:
                    idx = int(body.get("id", -1))
                except (TypeError, ValueError):
                    idx = -1
                return self._json(compare.compare(APP, idx))
            if path == "/api/review/ai":
                from ..ai import reviewer
                return self._json(reviewer.review(APP, int(body.get("days", 30) or 30),
                                                  bool(body.get("use_ai", True))))
            if path == "/api/alerts/add":
                from ..market import alerts
                return self._json(alerts.add_rule(body))
            if path == "/api/alerts/delete":
                from ..market import alerts
                return self._json(alerts.delete_rule(str(body.get("id") or "")))
            if path == "/api/alerts/toggle":
                from ..market import alerts
                return self._json(alerts.toggle_rule(str(body.get("id") or "")))
            if path == "/api/alerts/check":
                from ..market import alerts
                return self._json(alerts.check(force=True))
            if path == "/api/alerts/read":
                from ..market import alerts
                return self._json(alerts.mark_read(body.get("id")))
            if path == "/api/alerts/clear":
                from ..market import alerts
                return self._json(alerts.clear_events())
            if path == "/api/portfolio":
                return self._json(self._portfolio(body))
            if path == "/api/runs/delete":
                try:
                    idx = int(body.get("id", -1))
                except (TypeError, ValueError):
                    return self._json({"error": "id 不合法"}, 400)
                files = _run_files()
                if idx < 0 or idx >= len(files):
                    return self._json({"error": "没有这份历史回测"}, 404)
                f = files[idx]
                if not RUN_FILE_RE.match(f.name):
                    return self._json({"error": "这份文件不是回测结果，拒绝删除"}, 400)
                try:
                    f.unlink()
                except OSError as exc:
                    return self._json({"error": f"删除失败：{exc}"}, 500)
                return self._json({"ok": True, "name": f.name})
            if path == "/api/backtest":
                return self._json(self._backtest(body))
            if path == "/api/hft":
                return self._json(self._hft(body))
            if path == "/api/hft/batch":
                return self._json(self._hft_batch(body))
            if path == "/api/ai/ping":
                return self._json(APP.client.ping())
            if path == "/api/live/tick":
                n = int(body.get("n", 1) or 1)
                with STATE_LOCK:
                    APP.live.advance(n)
                return self._json(APP.live.snapshot())
            if path == "/api/live/day":
                from ..account import autopilot, equity
                with STATE_LOCK:
                    closed_day = str(APP.live.date)[:10]
                    events = APP.live.new_day()
                    APP.save_account_state()
                try:
                    _record_equity("day", closed_day)
                except Exception:  # noqa: BLE001
                    pass
                auto = None
                try:
                    st = autopilot.state().get("config") or {}
                    if st.get("enabled"):
                        auto = autopilot.run_once(APP, lock=STATE_LOCK, trigger="day")
                except Exception as exc:  # noqa: BLE001
                    auto = {"ok": False, "error": str(exc)[:160]}
                snap = APP.live.snapshot()
                snap["events"] = events
                snap["autopilot"] = auto
                return self._json(snap)
            if path == "/api/autopilot/config":
                from ..account import autopilot
                return self._json(autopilot.configure(body))
            if path == "/api/autopilot/run":
                from ..account import autopilot
                return self._json(autopilot.run_once(APP, lock=STATE_LOCK, trigger="manual", force=True))
            if path == "/api/equity/record":
                return self._json(_record_equity("manual"))
            if path == "/api/screen/rules/add":
                from ..market import screen_rules
                mk = body.get("markets")
                if isinstance(mk, str):
                    mk = [m for m in mk.split(",") if m]
                return self._json(screen_rules.add(str(body.get("name") or ""), body.get("filters") or [], mk,
                                                    int(body.get("top", 10) or 10)))
            if path == "/api/screen/rules/delete":
                from ..market import screen_rules
                return self._json(screen_rules.remove(str(body.get("id") or "")))
            if path == "/api/screen/rules/toggle":
                from ..market import screen_rules
                return self._json(screen_rules.toggle(str(body.get("id") or "")))
            if path == "/api/screen/rules/check":
                from ..market import screen_rules
                return self._json(screen_rules.check(force=bool(body.get("force", False))))
            if path == "/api/journal/add":
                from ..account import journal
                return self._json(journal.add(str(body.get("text") or ""), body.get("date"),
                                              body.get("tags") if isinstance(body.get("tags"), list) else None))
            if path == "/api/journal/delete":
                from ..account import journal
                return self._json(journal.remove(str(body.get("id") or "")))
            if path == "/api/live/reset":
                with STATE_LOCK:
                    APP.account = Account(APP.cfg)
                    APP.live = LiveBook(APP.account, APP.prices, "2026-11-06")
                    APP.save_account_state()
                return self._json(APP.live.snapshot())
            if path == "/api/accounts/create":
                item = accounts.create(str(body.get("name") or ""), float(body.get("initial") or 0))
                copied = None
                if body.get("copy"):
                    with STATE_LOCK:
                        APP.account.mark(APP.prices)
                        st = accounts.clone_state(APP.account.to_state(), item["initial"],
                                                  dict(APP.live.prices) or APP.prices)
                    accounts.save_state(item["id"], st)
                    copied = len(st.get("positions") or {})
                payload = APP.accounts_payload()
                payload["created"] = item
                payload["copied"] = copied
                return self._json(payload)
            if path == "/api/accounts/switch":
                with STATE_LOCK:
                    ok = APP.switch_account(str(body.get("id") or ""))
                if not ok:
                    return self._json({"ok": False, "error": "账户不存在"})
                payload = APP.accounts_payload()
                payload["ok"] = True
                payload["account"] = self._account_payload()
                return self._json(payload)
            if path == "/api/accounts/rename":
                res = accounts.rename(str(body.get("id") or ""), str(body.get("name") or ""))
                res.update({"active": APP.account_id})
                return self._json(res)
            if path == "/api/accounts/delete":
                res = accounts.remove(str(body.get("id") or ""))
                if res.get("ok"):
                    res.update(APP.accounts_payload())
                return self._json(res)
            if path == "/api/ai/strategy":
                return self._json(self._ai_strategy(body))
            if path == "/api/leaderboard":
                return self._json(self._leaderboard(body))
            if path == "/api/ai/chat":
                return self._json(self._chat(body))
            if path == "/api/ai/review":
                return self._json(self._review(body))
            if path == "/api/portfolio/ai":
                return self._json(self._portfolio_ai(body))
            return self._json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            return self._json({"error": str(e), "trace": traceback.format_exc(limit=4)}, 500)

    # ---------------- 静态 ----------------
    def _run_file(self, name: str) -> None:
        p = (RUNS_DIR / name).resolve()
        if not str(p).startswith(str(RUNS_DIR.resolve())) or not p.is_file():
            return self._send(404, b"404", "text/plain")
        ctype = mimetypes.guess_type(str(p))[0] or "text/plain"
        if ctype.startswith("text/") or ctype == "application/json":
            ctype += "; charset=utf-8"
        self._send(200, p.read_bytes(), ctype)

    def _static(self, rel: str) -> None:
        p = (WEB_DIR / rel).resolve()
        if not str(p).startswith(str(WEB_DIR.resolve())) or not p.exists():
            return self._send(404, b"404", "text/plain")
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, p.read_bytes(), ctype)

    # ---------------- 业务 ----------------
    def _bars(self, symbol: str) -> dict:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        n = int(qs.get("n", ["180"])[0])
        freq = qs.get("freq", ["day"])[0]
        if freq == "min":
            df = load_minute(symbol)
            if df.empty:
                return {"symbol": symbol, "freq": "min", "bars": []}
            df = df.tail(n)
            return {
                "symbol": symbol, "freq": "min",
                "name": BY_SYMBOL[symbol].name if symbol in BY_SYMBOL else symbol,
                "bars": [{"date": str(r["dt"])[:16], "open": round(float(r["open"]), 4),
                          "high": round(float(r["high"]), 4), "low": round(float(r["low"]), 4),
                          "close": round(float(r["close"]), 4), "volume": float(r["volume"])}
                         for _, r in df.iterrows()],
            }
        df = load_daily(symbol)
        if df.empty:
            return {"symbol": symbol, "bars": []}
        df = df.tail(n)
        return {
            "symbol": symbol, "freq": "day",
            "name": BY_SYMBOL[symbol].name if symbol in BY_SYMBOL else symbol,
            "bars": [{"date": str(r["date"])[:10], "open": round(float(r["open"]), 4),
                      "high": round(float(r["high"]), 4), "low": round(float(r["low"]), 4),
                      "close": round(float(r["close"]), 4), "volume": float(r["volume"])}
                     for _, r in df.iterrows()],
        }

    def _account_risk(self) -> dict:
        a = APP.account
        a.mark(APP.prices)
        s = a.summary()
        eq = float(s.get("equity") or 0)
        gross = float(s.get("gross") or 0)
        rows = []
        for p in a.positions_list():
            sym = p.get("symbol", "")
            inst = BY_SYMBOL.get(sym)
            mv = abs(float(p.get("mv") or 0))
            rows.append({"symbol": sym, "name": inst.name if inst else sym,
                         "sector": inst.sector if inst else "其他",
                         "mv": round(mv, 2), "qty": p.get("qty"),
                         "unrealized": p.get("unrealized"),
                         "weight": round(mv / gross, 4) if gross > 0 else 0.0,
                         "side": "多头" if float(p.get("qty") or 0) >= 0 else "空头"})
        rows.sort(key=lambda r: -r["weight"])
        hhi = round(sum(r["weight"] ** 2 for r in rows), 4)
        sectors: dict[str, float] = {}
        for r in rows:
            sectors[r["sector"]] = sectors.get(r["sector"], 0.0) + r["mv"]
        sec_rows = [{"sector": k, "mv": round(v, 2),
                     "weight": round(v / gross, 4) if gross > 0 else 0.0}
                    for k, v in sorted(sectors.items(), key=lambda kv: -kv[1])]
        flags = []
        lev = float(s.get("leverage") or 0)
        if lev > 2.0:
            flags.append(f"杠杆 {lev:.2f}x 超过 2x，回撤放大风险")
        if float(s.get("ratio") or 0) and float(s.get("ratio") or 0) < 1.5:
            flags.append(f"维持担保比例 {float(s.get('ratio') or 0):.2f} 偏低（<1.5 有强平风险）")
        if rows and rows[0]["weight"] > 0.4:
            flags.append(f"第一大持仓 {rows[0]['name']} 占 {rows[0]['weight'] * 100:.0f}%（>40% 集中度偏高）")
        if len(sec_rows) == 1 and len(rows) > 1:
            flags.append(f"全部持仓集中在 {sec_rows[0]['sector']} 一个行业")
        if not rows:
            flags.append("当前空仓")
        return {"summary": s, "positions": rows, "sectors": sec_rows,
                "concentration": {"top1": rows[0]["weight"] if rows else 0.0,
                                  "top3": round(sum(r["weight"] for r in rows[:3]), 4),
                                  "hhi": hhi, "count": len(rows)},
                "flags": flags,
                "note": "集中度 = 单票市值绝对值 ÷ 总敞口；HHI 越高越集中（>0.25 视为集中）"}

    def _account_payload(self) -> dict:
        a = APP.account
        a.mark(APP.prices)
        return {
            "summary": a.summary(),
            "account_id": APP.account_id,
            "account_name": accounts.name_of(APP.account_id),
            "positions": a.positions_list(),
            "fills": [f.to_dict() for f in a.fills[-50:]] if a.fills else list(a.fill_history[-50:]),
            "rejects": a.reject_log[-20:],
        }

    def _trade(self, body: dict) -> dict:
        symbol = body.get("symbol", "")
        side = body.get("side", "BUY").upper()
        qty = float(body.get("qty", 0) or 0)
        if symbol not in BY_SYMBOL or qty <= 0:
            return {"error": "参数无效"}
        px = float(APP.live.prices.get(symbol, APP.prices.get(symbol, 0)) or 0)
        if px <= 0:
            return {"error": "无行情"}
        with STATE_LOCK:
            APP.account.mark(APP.prices)
            try:
                fills = APP.account.order(symbol, Side(side), qty, px,
                                          datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                          tag="manual", )
                APP.save_account_state()
                return {"ok": True, "fills": [f.to_dict() for f in fills],
                        "account": self._account_payload()}
            except TradeRejected as e:
                APP.account.reject_log.append({
                    "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "symbol": symbol, "side": side, "qty": qty, "reason": str(e)})
                return {"error": f"{e.reason}: {e.detail}", "account": self._account_payload()}

    def _backtest(self, body: dict) -> dict:
        key = body.get("strategy", "multi_factor")
        params = dict(body.get("params") or {})
        preset = body.get("preset")
        if preset and preset in PRESETS:
            # 预设模式：忽略前端残留的高级参数，避免跨策略污染
            key = PRESETS[preset]["strategy"]
            params = dict(PRESETS[preset]["params"])
        symbols = body.get("symbols") or None
        start = body.get("start") or "2023-01-01"
        init_cash = float(body.get("init_cash", 1_000_000) or 1_000_000)
        lev = float(body.get("leverage", 1.9) or 1.9)
        allow_short = bool(body.get("allow_short", True))
        if key not in REGISTRY:
            return {"error": f"未知策略 {key}"}
        cls = REGISTRY[key]
        # 只透传构造函数支持的参数
        import inspect
        sig = inspect.signature(cls.__init__)
        valid = {k: v for k, v in params.items() if k in sig.parameters}
        if "symbols" in sig.parameters and symbols:
            valid["symbols"] = symbols
        if key == "pairs":
            valid.setdefault("sym_a", "600519.SH")
            valid.setdefault("sym_b", "000858.SZ")
        if key == "grid":
            valid.setdefault("symbol", "000001.SZ")
        if key == "vol_target":
            valid.setdefault("symbol", "600519.SH")
        strat = cls(**valid)
        data = load_universe_daily(symbols, start="2023-01-01")
        cost = _cost_cfg(body)
        cfg = SimConfig(init_cash=init_cash, max_gross_leverage=lev, allow_short=allow_short,
                        allow_margin=True, **cost)
        bt = Backtester(strat, data, cfg, start=start)
        res = bt.run()
        payload = res.to_dict(include_series=True)
        payload["strategy"] = key
        payload["params"] = valid
        payload["cost"] = {"commission": cost.get("commission_override"),
                           "stamp_duty": cost.get("stamp_override"),
                           "slippage_bps": cost.get("slippage_bps")}
        with STATE_LOCK:
            APP.last_backtest = payload
        res.save(tag=key, extra={"strategy": key, "params": valid})
        return payload

    def _portfolio(self, body: dict) -> dict:
        from ..engine.portfolio import run_portfolio
        try:
            payload = run_portfolio(body)
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}
        if payload.get("error"):
            return payload
        with STATE_LOCK:
            APP.last_portfolio = payload
        return payload

    def _lab_scan(self, body: dict) -> dict:
        import itertools
        key = body.get("strategy") or "risk_parity"
        if key not in REGISTRY:
            return {"error": f"未知策略 {key}"}
        grid = body.get("grid") or {}
        if not isinstance(grid, dict) or not grid:
            return {"error": "请至少选一个要扫描的参数"}
        names = list(grid.keys())
        vals = []
        for n in names:
            v = grid[n]
            if not isinstance(v, list) or not v:
                return {"error": f"参数 {n} 没有可选值"}
            vals.append(v)
        combos = [dict(zip(names, c)) for c in itertools.product(*vals)]
        if len(combos) > LAB_MAX_COMBOS:
            return {"error": f"组合数 {len(combos)} 超过上限 {LAB_MAX_COMBOS}，请减少取值"}
        base = {k: v for k, v in (body.get("params") or {}).items() if k not in names}
        symbols = body.get("symbols") or None
        start = body.get("start") or "2023-01-01"
        init_cash = float(body.get("init_cash", 1_000_000) or 1_000_000)
        lev = float(body.get("leverage", 1.9) or 1.9)
        allow_short = bool(body.get("allow_short", True))
        with LAB_LOCK:
            if LAB_STATE["running"]:
                return {"error": "已有扫描在运行，请等它跑完"}
            LAB_STATE.update({"running": True, "done": 0, "total": len(combos), "rows": [],
                              "error": None, "strategy": key, "symbols": symbols, "cancel": False,
                              "started": datetime.now().isoformat(timespec="seconds"),
                              "finished": None})
        threading.Thread(target=_lab_worker,
                         args=(key, base, combos, symbols, start, init_cash, lev, allow_short),
                         daemon=True).start()
        return {"ok": True, "total": len(combos), "strategy": key}

    def _arena_scan(self, body: dict) -> dict:
        keys = body.get("strategies") or []
        if not isinstance(keys, list) or len(keys) < 2:
            return {"error": "至少选两个策略才能对比"}
        if len(keys) > 5:
            return {"error": "最多同时对比 5 个策略"}
        bad = [k for k in keys if k not in REGISTRY]
        if bad:
            return {"error": f"未知策略 {'、'.join(bad)}"}
        symbols = body.get("symbols") or None
        start = body.get("start") or "2023-01-01"
        init_cash = float(body.get("init_cash", 1_000_000) or 1_000_000)
        lev = float(body.get("leverage", 1.9) or 1.9)
        allow_short = bool(body.get("allow_short", True))
        with ARENA_LOCK:
            if ARENA_STATE["running"]:
                return {"error": "擂台正在比，等它跑完"}
            ARENA_STATE.update({"running": True, "done": 0, "total": len(keys), "rows": [],
                                "error": None, "started": datetime.now().isoformat(timespec="seconds"),
                                "finished": None})
        threading.Thread(target=_arena_worker,
                         args=(keys, symbols, start, init_cash, lev, allow_short),
                         daemon=True).start()
        return {"ok": True, "total": len(keys)}

    def _hft_cfg(self, body: dict):
        from ..hft.simulator import HftConfig
        style = (body.get("style") or "maker").lower()
        thr = {"maker": 99.0, "hybrid": 2.6, "taker": 0.8}.get(style, 99.0)
        return HftConfig(
            order_size=float(body.get("order_size", 500) or 500),
            max_inventory=float(body.get("max_inventory", 5000) or 5000),
            edge_ticks=float(body.get("edge_ticks", 0.0) or 0.0),
            participation=float(body.get("participation", 0.2) or 0.2),
            stop_drawdown=float(body.get("stop_drawdown", 0.03) or 0.03),
            ai_every=int(body.get("ai_every", 900) or 900),
            taker_threshold=thr,
            maker_fee_bps=float(body.get("maker_fee_bps", 0.3) or 0.3),
            taker_fee_bps=float(body.get("taker_fee_bps", 2.5) or 2.5),
            tick=float(body.get("tick", 0.01) or 0.01),
        )

    def _hft(self, body: dict) -> dict:
        symbol = body.get("symbol", "000001.SZ")
        mode = body.get("mode", "local")
        days = int(body.get("days", 3))
        cfg = self._hft_cfg(body)
        client = APP.client if mode in ("ai", "hybrid") else None
        res = run_hft(symbol, mode=mode, days=days, cfg=cfg, client=client)
        payload = res.to_dict()
        payload["mode"] = mode
        payload["style"] = body.get("style", "maker")
        with STATE_LOCK:
            APP.last_hft = payload
        if client is not None:
            client.save_cache()
        return payload

    def _hft_batch(self, body: dict) -> dict:
        symbols = body.get("symbols") or ["000001.SZ", "600030.SH", "601899.SH", "01810.HK", "NVDA.US"]
        mode = body.get("mode", "local")
        days = int(body.get("days", 3))
        cfg = self._hft_cfg(body)
        client = APP.client if mode in ("ai", "hybrid") else None
        rows, total_pnl, total_fills = [], 0.0, 0
        for sym in symbols[:8]:
            try:
                r = run_hft(sym, mode=mode, days=days, cfg=cfg, client=client)
                m = r.metrics
                total_pnl += m.get("pnl", 0.0)
                total_fills += m.get("fills", 0)
                rows.append({"symbol": sym, "pnl": m.get("pnl"), "annual": m.get("annual_return"),
                             "sharpe": m.get("sharpe"), "edge": m.get("edge_bps"),
                             "fills": m.get("fills"), "dd": m.get("max_drawdown"),
                             "source": r.diagnostics.get("data_source")})
            except Exception as e:  # noqa: BLE001
                rows.append({"symbol": sym, "error": str(e)[:120]})
        return {"mode": mode, "rows": rows, "total_pnl": round(total_pnl, 2),
                "total_fills": total_fills, "symbols": len(rows)}

    # ---------------- 策略榜单 / AI 选策略 ----------------
    def _leaderboard(self, body: dict | None = None) -> dict:
        import time as _t
        body = body or {}
        days = int(body.get("days", 200) or 200)
        if APP.leaderboard and (_t.time() - APP.lb_ts) < 600 and APP.leaderboard.get("days") == days:
            return APP.leaderboard
        from datetime import datetime, timedelta
        start = (datetime.now() - timedelta(days=int(days * 1.6) + 30)).strftime("%Y-%m-%d")
        data_all = load_universe_daily(start=start)
        # 只取流动性最好的 40 只，控制榜单计算时间
        try:
            ranked = sorted(data_all.items(),
                            key=lambda kv: float(kv[1]["amount"].tail(20).mean()), reverse=True)
            data = dict(ranked[:40])
        except Exception:  # noqa: BLE001
            data = data_all
        cfg = SimConfig(init_cash=1_000_000, max_gross_leverage=1.95)
        rows = []
        for key, label, strat_key, params in CANDIDATES:
            try:
                cls = REGISTRY[strat_key]
                strat = cls(**params)
                res = Backtester(strat, data, cfg, start=start).run()
                m = res.metrics
                rows.append({
                    "key": key, "label": label, "strategy": strat_key, "params": params,
                    "total_return": round(m.get("total_return", 0), 4),
                    "cagr": round(m.get("cagr", 0), 4),
                    "sharpe": round(m.get("sharpe", 0), 3),
                    "max_drawdown": round(m.get("max_drawdown", 0), 4),
                    "calmar": round(m.get("calmar", 0), 3),
                    "win_rate": round(m.get("win_rate", 0), 3),
                })
            except Exception as e:  # noqa: BLE001
                rows.append({"key": key, "label": label, "error": str(e)[:120]})
        out = {"days": days, "start": start, "rows": rows,
               "generated": datetime.now().strftime("%Y-%m-%d %H:%M")}
        APP.leaderboard, APP.lb_ts = out, _t.time()
        return out

    def _ai_strategy(self, body: dict) -> dict:
        risk = (body.get("risk") or "balanced").lower()
        lb = self._leaderboard({"days": int(body.get("days", 250) or 250)})
        rows = [r for r in lb["rows"] if "error" not in r]
        if not rows:
            return {"error": "榜单为空"}
        fallback = {"steady": "rp_steady", "balanced": "rp_balanced", "aggressive": "rp_aggressive"}.get(risk, "rp_balanced")
        pick = next((r for r in rows if r["key"] == fallback), rows[0])
        if not APP.client.available:
            return {"key": pick["key"], "label": pick["label"], "strategy": pick["strategy"],
                    "params": pick["params"], "reason": "未接入 AI，按你的风险偏好直接给了默认档位。",
                    "source": "rules"}
        table = [{k: r[k] for k in ("key", "label", "total_return", "cagr", "sharpe", "max_drawdown", "calmar")} for r in rows]
        system = ("你是量化投资顾问，用户是新手。根据下面的策略成绩表和用户风险偏好，选一个最合适的策略。\n"
                  "只输出 JSON：{\"key\":\"表中某key\",\"reason\":\"40字内中文理由\",\"expect\":\"一句话预期\"}\n"
                  "原则：稳健优先回撤小，均衡看夏普与卡玛，进取看收益；涨幅特别极端但回撤大的要谨慎。")
        user = (f"用户风险偏好：{risk}\n统计区间：近 {lb['days']} 交易日\n"
                f"策略成绩表：{json.dumps(table, ensure_ascii=False)}")
        try:
            obj = APP.client.ask_json(system, user, max_tokens=200, temperature=0.2)
            key = str(obj.get("key", "")).strip()
            chosen = next((r for r in rows if r["key"] == key), None)
            if not chosen:
                raise ValueError("模型返回了不存在的 key")
            return {"key": chosen["key"], "label": chosen["label"], "strategy": chosen["strategy"],
                    "params": chosen["params"], "reason": obj.get("reason", ""),
                    "expect": obj.get("expect", ""), "source": "deepseek",
                    "table": table}
        except Exception as e:  # noqa: BLE001
            return {"key": pick["key"], "label": pick["label"], "strategy": pick["strategy"],
                    "params": pick["params"], "reason": f"AI 调用失败，已按偏好回退（{type(e).__name__}）。",
                    "source": "rules", "table": table}

    # ---------------- 首页 / AI 助手 ----------------
    def _home(self) -> dict:
        moves = []
        for inst in UNIVERSE:
            px = APP.prices.get(inst.symbol, 0.0)
            prev = APP.prev_close.get(inst.symbol, px)
            if px <= 0 or prev <= 0:
                continue
            moves.append({"symbol": inst.symbol, "name": inst.name,
                          "chg": (px / prev - 1) * 100, "price": px,
                          "market": inst.market})
        moves.sort(key=lambda d: d["chg"], reverse=True)
        up = sum(1 for m in moves if m["chg"] > 0)
        avg = sum(m["chg"] for m in moves) / max(len(moves), 1)
        bt = APP.last_backtest
        return {
            "account": APP.account.summary(),
            "positions": APP.account.positions_list()[:6],
            "market": {"count": len(moves), "up": up, "down": len(moves) - up,
                       "avg": round(avg, 2), "top": moves[:3], "bottom": moves[-3:][::-1]},
            "last_backtest": ({"name": bt.get("name"), **{k: bt["metrics"].get(k) for k in
                               ("total_return", "sharpe", "max_drawdown", "cagr")}}
                              if bt else None),
            "ai": {"available": APP.client.available},
            "universe": len(UNIVERSE),
        }

    def _ai_context(self, symbol: str | None = None) -> dict:
        a = APP.account
        a.mark(APP.prices)
        positions = []
        for p in a.positions.values():
            if abs(p.qty) < 1e-9:
                continue
            positions.append({"symbol": p.symbol,
                              "name": BY_SYMBOL[p.symbol].name if p.symbol in BY_SYMBOL else p.symbol,
                              "qty": round(p.qty, 2), "avg_cost": round(p.avg_cost, 3),
                              "last": round(p.last_price, 3),
                              "pnl": round((p.last_price - p.avg_cost) * p.qty, 2)})
        ctx: dict = {
            "账户": {"总资产": round(a.equity(), 2), "现金": round(a.cash, 2),
                     "融资负债": round(a.margin_debt, 2), "杠杆": round(a.gross() / max(a.equity(), 1e-9), 2),
                     "维持担保比例": round(a.maintenance_ratio(), 2)},
            "持仓": positions[:8],
        }
        if symbol and symbol in BY_SYMBOL:
            df = load_daily(symbol)
            if len(df) > 30:
                c = df["close"]
                ret20 = float(c.iloc[-1] / c.iloc[-21] - 1)
                ret60 = float(c.iloc[-1] / c.iloc[-61] - 1) if len(c) > 61 else ret20
                vol = float(c.pct_change().tail(60).std() * (252 ** 0.5))
                ma20 = float(c.tail(20).mean())
                ma60 = float(c.tail(60).mean())
                ctx["标的"] = {
                    "代码": symbol, "名称": BY_SYMBOL[symbol].name,
                    "最新价": round(float(c.iloc[-1]), 3),
                    "20日涨跌": round(ret20 * 100, 2), "60日涨跌": round(ret60 * 100, 2),
                    "年化波动": round(vol * 100, 1),
                    "20日均线": round(ma20, 3), "60日均线": round(ma60, 3),
                    "站上20日线": bool(c.iloc[-1] > ma20),
                    "最近8日收盘": [round(float(x), 3) for x in c.tail(8)],
                }
        if APP.last_backtest:
            m = APP.last_backtest.get("metrics", {})
            ctx["最近回测"] = {k: m.get(k) for k in ("total_return", "cagr", "sharpe", "max_drawdown", "win_rate")}
        return ctx

    def _chat(self, body: dict) -> dict:
        q = (body.get("question") or "").strip()[:300]
        symbol = body.get("symbol")
        if not q and not symbol:
            return {"error": "请输入问题"}
        if not q:
            q = "这只股票现在能不能买？"
        ctx = self._ai_context(symbol)
        if not APP.client.available:
            return {"answer": self._rule_based_reply(ctx, symbol), "source": "local_rules",
                    "action": "watch", "reasons": [], "risk": "未接入 AI，结论来自本地规则"}
        system = (
            "你是 QuantLab 的交易助手，用户是量化新手。用简体中文、大白话回答，不超过 120 字。\n"
            "先给结论（买入/卖出/持有/观望之一），conclusion 用 1-2 句口语化的话（40-70 字），再给 1-2 条理由，最后一句风险提示。\n"
            "只能依据提供的数据，不要编造数字，不要承诺收益。\n"
            "只输出 JSON：{\"conclusion\":\"...\",\"action\":\"buy|sell|hold|watch\","
            "\"reasons\":[\"...\"],\"risk\":\"...\"}"
        )
        user = "行情与账户数据：\n" + json.dumps(ctx, ensure_ascii=False, default=str) + "\n\n用户问题：" + q
        try:
            obj = APP.client.ask_json(system, user, max_tokens=320, temperature=0.3)
            answer = obj.get("conclusion") or ""
            return {"answer": answer, "action": obj.get("action", "watch"),
                    "reasons": obj.get("reasons", []), "risk": obj.get("risk", ""),
                    "source": "deepseek", "context": ctx}
        except Exception as e:  # noqa: BLE001
            return {"answer": self._rule_based_reply(ctx, symbol), "source": "local_rules",
                    "error": str(e)[:120], "action": "watch", "reasons": [], "risk": "AI 调用失败，已回退本地规则"}

    def _rule_based_reply(self, ctx: dict, symbol: str | None) -> str:
        s = ctx.get("标的")
        if not s:
            return "先从行情页选一只股票，我再帮你判断。"
        r20, r60 = s["20日涨跌"], s["60日涨跌"]
        above = s["站上20日线"]
        if r20 > 3 and above and r60 > 0:
            return f"{s['名称']}近20日涨 {r20:.1f}%、站上20日线，趋势偏强，可小仓位试多；跌破20日线就走。"
        if r20 < -5 and not above:
            return f"{s['名称']}近20日跌 {r20:.1f}%、跌破20日线，趋势偏弱，建议观望，别急着抄底。"
        return f"{s['名称']}近20日 {r20:+.1f}%，方向不明，先观望；等站上20日线或放量突破再考虑。"

    def _review(self, body: dict) -> dict:
        kind = body.get("kind", "backtest")
        data = body.get("data") or {}
        if not APP.client.available:
            return {"text": "未接入 AI，无法点评。", "source": "none"}
        system = ("你是量化研究助理，用户是新手。用 3 条中文要点点评这次结果，每条不超过 30 字，"
                  "说人话，指出风险和可改进处。只输出 JSON：{\"points\":[\"...\",\"...\",\"...\"]}")
        user = f"类型：{kind}\n数据：{json.dumps(data, ensure_ascii=False, default=str)[:1800]}"
        try:
            obj = APP.client.ask_json(system, user, max_tokens=260, temperature=0.3)
            return {"points": obj.get("points", [])[:4], "source": "deepseek"}
        except Exception as e:  # noqa: BLE001
            return {"points": [], "error": str(e)[:120], "source": "error"}

    def _portfolio_ai(self, body: dict) -> dict:
        d = body.get("result") or APP.last_portfolio or {}
        if not d or d.get("empty") or not d.get("members"):
            return {"points": [], "source": "none", "error": "还没有组合结果"}
        pm = (d.get("portfolio") or {}).get("metrics") or {}
        facts = {
            "mode": d.get("mode"), "span": d.get("span"), "days": d.get("days"),
            "portfolio": {k: pm.get(k) for k in ("total_return", "cagr", "sharpe",
                                                 "max_drawdown", "volatility", "alpha_vs_bench")},
            "members": [{"label": c.get("label"), "weight": c.get("weight"),
                         "total_return": c.get("total_return"), "sharpe": c.get("sharpe"),
                         "max_drawdown": c.get("max_drawdown"),
                         "contribution": c.get("contribution")}
                        for c in (d.get("contribution") or [])],
            "correlation": d.get("correlation") or {},
        }
        fallback = _portfolio_points(facts)
        if not APP.client.available:
            return {"points": fallback, "source": "local"}
        system = ("你是量化组合研究助理，用户是新手。基于这份多策略组合回测事实，用 3–4 条中文要点点评："
                  "集中度与相关性风险、收益贡献来源、值不值得采用、下一步怎么调。每条不超过 34 字。"
                  '只输出 JSON：{"points":["...","...","..."]}')
        user = "组合回测事实：" + json.dumps(facts, ensure_ascii=False, default=str)[:1800]
        try:
            obj = APP.client.ask_json(system, user, max_tokens=320, temperature=0.3)
            pts = [str(p)[:90] for p in (obj.get("points") or [])][:4]
            if pts:
                return {"points": pts, "source": "deepseek"}
            return {"points": fallback, "source": "local"}
        except Exception as e:  # noqa: BLE001
            return {"points": fallback, "source": "local", "error": str(e)[:140]}

    def _ai_status(self) -> dict:
        c = APP.client
        return {
            "available": c.available,
            "model": c.model,
            "key_prefix": (c.key[:7] + "..." if c.key else ""),
            "stats": c.stats.to_dict(),
            "cache_size": len(c._cache),
            "last": c.ping() if c.available else {"ok": False},
        }


def _cost_cfg(body: dict) -> dict:
    """回测表单的交易成本覆盖：佣金率 / 印花税 / 滑点（留空则用市场默认）。"""
    out: dict = {}
    c = body.get("commission")
    if c not in (None, "", "default"):
        try:
            out["commission_override"] = max(0.0, float(c))
        except (TypeError, ValueError):
            pass
    s = body.get("stamp_duty")
    if s not in (None, "", "default"):
        try:
            out["stamp_override"] = max(0.0, float(s))
        except (TypeError, ValueError):
            pass
    sl = body.get("slippage_bps")
    if sl not in (None, ""):
        try:
            out["slippage_bps"] = max(0.0, float(sl))
        except (TypeError, ValueError):
            pass
    return out


def _portfolio_points(facts: dict) -> list[str]:
    members = facts.get("members") or []
    pm = facts.get("portfolio") or {}
    out = []
    if members:
        top = max(members, key=lambda m: m.get("weight") or 0)
        if (top.get("weight") or 0) >= 0.6:
            out.append(f"「{top['label']}」占 {(top['weight'] * 100):.0f}%，集中度偏高，建议拆到 3 个以上成员")
        else:
            out.append(f"最大权重是「{top['label']}」{(top['weight'] * 100):.0f}%，分散度还算均衡")
        best = max(members, key=lambda m: m.get("contribution") or 0)
        out.append(f"收益主要来自「{best['label']}」，加权贡献 {(best.get('contribution') or 0) * 100:+.1f}%")
    corr = facts.get("correlation") or {}
    mx = corr.get("matrix") or []
    if len(mx) > 1:
        hi = max((row[j] for i, row in enumerate(mx) for j in range(len(row)) if i != j), default=0)
        if hi >= 0.8:
            out.append(f"成员最高相关系数 {hi:.2f}，同涨同跌明显，分散效果有限")
        else:
            out.append(f"成员最高相关系数 {hi:.2f}，互补性还可以")
    out.append(f"组合夏普 {(pm.get('sharpe') or 0):.2f} / 最大回撤 {(pm.get('max_drawdown') or 0) * 100:.1f}%，"
               f"相对等权基准 {(pm.get('alpha_vs_bench') or 0) * 100:+.1f}%")
    return out[:4]


def _strategy_params(key: str) -> list[dict]:
    import inspect
    cls = REGISTRY[key]
    out = []
    hidden = {"w_mom", "w_vol", "w_trend", "vol_weight", "core", "dd_guard", "per_name_cap"}
    defaults = {
        "fast": {"label": "快线", "value": 20, "min": 2, "max": 120},
        "slow": {"label": "慢线", "value": 60, "min": 5, "max": 250},
        "lookback": {"label": "动量回看(日)", "value": 120, "min": 20, "max": 250},
        "skip": {"label": "跳过近端(日)", "value": 10, "min": 0, "max": 40},
        "top_n": {"label": "持仓数", "value": 6, "min": 2, "max": 12},
        "trend_window": {"label": "择时均线(日)", "value": 200, "min": 50, "max": 300},
        "target_vol": {"label": "目标波动", "value": 0.28, "min": 0.08, "max": 0.5, "step": 0.02},
        "max_leverage": {"label": "杠杆上限", "value": 1.7, "min": 0.5, "max": 1.9, "step": 0.1},
        "band": {"label": "无交易带", "value": 0.05, "min": 0.0, "max": 0.2, "step": 0.01},
        "regime": {"label": "市场择时", "value": True},
        "regime_scale": {"label": "择时降仓系数", "value": 0.7, "min": 0.2, "max": 1.0, "step": 0.1},
        "top": {"label": "多头数", "value": 3, "min": 1, "max": 10},
        "bottom": {"label": "空头数", "value": 0, "min": 0, "max": 10},
        "gross": {"label": "总仓位", "value": 0.9, "min": 0.1, "max": 1.5, "step": 0.05},
        "entry_z": {"label": "入场Z", "value": 2.0, "min": 0.5, "max": 4.0, "step": 0.1},
        "exit_z": {"label": "离场Z", "value": 0.5, "min": 0.0, "max": 2.0, "step": 0.1},
        "weight": {"label": "单标权重", "value": 0.35, "min": 0.05, "max": 1.0, "step": 0.05},
        "grid_pct": {"label": "网格间距", "value": 0.025, "min": 0.005, "max": 0.1, "step": 0.005},
        "levels": {"label": "网格层数", "value": 6, "min": 1, "max": 12},
        "per_level": {"label": "每格权重", "value": 0.08, "min": 0.02, "max": 0.3, "step": 0.02},
        "rebalance": {"label": "调仓间隔", "value": 10, "min": 1, "max": 30},
        "every": {"label": "AI间隔(日)", "value": 10, "min": 1, "max": 60},
        "allow_short": {"label": "允许做空", "value": False},
    }
    for name, p in inspect.signature(cls.__init__).parameters.items():
        if name in ("self", "symbols", "client") or name in hidden:
            continue
        d = dict(defaults.get(name, {"label": name, "value": 1}))
        if p.default is not inspect._empty:
            d["value"] = p.default if not isinstance(p.default, bool) else bool(p.default)
        out.append({"name": name, **d})
    return out


def _warm_quality() -> None:
    try:
        from ..data import quality
        quality.analyse()
    except Exception:  # noqa: BLE001
        pass


def serve(host: str = "127.0.0.1", port: int = 8787) -> None:
    try:
        httpd = ThreadingHTTPServer((host, port), Handler)
    except OSError as e:
        print(f"[!] 端口 {port} 无法绑定：{e}")
        print(f"    可能服务已经在运行，直接打开 http://{host}:{port} 即可；")
        print("    或者用 --port 换一个端口。")
        return
    print(f"QuantLab 控制台: http://{host}:{port}")
    threading.Thread(target=_auto_pipeline_loop, daemon=True).start()
    if ALERT_SEC > 0:
        threading.Thread(target=_alert_loop, daemon=True).start()
        threading.Thread(target=_report_loop, daemon=True).start()
    threading.Thread(target=lambda: _warm_quality(), daemon=True).start()
    print("Ctrl+C 停止")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    serve()


# ---------------- 组合权重优化器 ----------------
def _opt_series(rows):
    rets, names = {}, {}
    for r in rows:
        eq = r.get("equity") or []
        s = {}
        for i in range(1, len(eq)):
            try:
                a, b = float(eq[i - 1][1]), float(eq[i][1])
            except (TypeError, ValueError, IndexError):
                continue
            if a > 0:
                s[str(eq[i][0])] = b / a - 1
        rets[r["key"]] = s
        names[r["key"]] = r.get("name") or r["key"]
    dates = sorted(set().union(*[set(v) for v in rets.values()])) if rets else []
    return rets, names, dates


def _opt_metrics(curve):
    if len(curve) < 3:
        return {}
    vals = [p[1] for p in curve]
    rets = [vals[i] / vals[i - 1] - 1 for i in range(1, len(vals)) if vals[i - 1] > 0]
    n = len(rets)
    total = vals[-1] / vals[0] - 1
    mean = sum(rets) / n if n else 0.0
    var = sum((x - mean) ** 2 for x in rets) / n if n else 0.0
    std = var ** 0.5
    peak, mdd = vals[0], 0.0
    for v in vals:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    return {
        "total_return": round(total, 4),
        "cagr": round((1 + total) ** (252 / max(1, n)) - 1, 4) if total > -1 else -1.0,
        "sharpe": round((mean / std) * (252 ** 0.5), 3) if std > 0 else None,
        "max_drawdown": round(mdd, 4),
    }


def _opt_blend(weights, rets, dates):
    lvl = 1.0
    curve = []
    for i, d in enumerate(dates):
        if i == 0:
            curve.append([d, 100.0])
            continue
        r = 0.0
        for k, w in weights.items():
            v = rets.get(k, {}).get(d)
            if v is not None:
                r += w * v
        lvl *= (1 + r)
        curve.append([d, round(lvl * 100, 2)])
    return curve


def opt_optimize(body=None):
    with ARENA_LOCK:
        rows = [r for r in ARENA_STATE["rows"] if r.get("ok") and r.get("equity")]
        corr = dict(ARENA_STATE.get("corr") or {})
    if len(rows) < 2:
        return {"ok": False, "error": "先在擂台上跑至少 2 个策略，再做权重优化"}
    rets, names, dates = _opt_series(rows)
    keys = [r["key"] for r in rows]
    vols = {}
    for k in keys:
        vals = list(rets[k].values())
        if len(vals) > 1:
            m = sum(vals) / len(vals)
            vols[k] = (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5
        else:
            vols[k] = 0.0

    def norm(w):
        tot = sum(w.values()) or 1.0
        return {k: round(v / tot, 4) for k, v in w.items()}

    schemes = [("equal", "等权", norm({k: 1.0 for k in keys}))]
    inv = {k: (1.0 / vols[k]) if vols[k] > 0 else 1.0 for k in keys}
    schemes.append(("inv_vol", "逆波动", norm(inv)))
    cm = corr.get("matrix") or []
    ckeys = corr.get("keys") or []
    if cm and ckeys:
        cw = {}
        for i, k in enumerate(ckeys):
            others = [abs(v) for j, v in enumerate(cm[i]) if j != i and v is not None]
            avg = sum(others) / len(others) if others else 1.0
            cw[k] = 1.0 / max(0.05, avg)
        for k in keys:
            cw.setdefault(k, 1.0)
        schemes.append(("min_corr", "最小相关", norm(cw)))

    out = []
    for key, name, w in schemes:
        curve = _opt_blend(w, rets, dates)
        out.append({"key": key, "name": name, "weights": w, "metrics": _opt_metrics(curve), "equity": curve})
    singles = [{"key": k, "name": names[k], "metrics": r.get("metrics") or {}} for k, r in zip(keys, rows)]
    return {"ok": True, "keys": keys, "names": names, "methods": out, "singles": singles,
            "days": len(dates), "generated": datetime.now().isoformat(timespec="seconds")}
