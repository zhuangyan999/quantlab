"""行情抓取（多源回退）：东方财富 → 腾讯 → Nasdaq → 合成。

- A股/港股 日线：腾讯 fqkline（前复权，自动分段拼接）
- 美股 日线：Nasdaq 公开接口
- A股/港股 分钟线：腾讯 day/query（最近 5 个交易日逐分钟）
- 全部失败时使用合成行情，保证系统离线可跑
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timedelta

import pandas as pd

from ..config import DAILY_DIR, MINUTE_DIR, DATA_DIR
from .universe import UNIVERSE, BY_SYMBOL, Instrument

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://finance.sina.com.cn/",
}

DAILY_COLS = ["date", "open", "high", "low", "close", "volume", "amount", "vwap",
              "pct_chg", "turnover", "amplitude", "symbol", "source"]


# ----------------------------------------------------------------------------- http
def _http(url: str, timeout: float = 20.0, retries: int = 3) -> str:
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "ignore")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(0.8 * (i + 1))
    raise RuntimeError(f"{type(last).__name__}: {last}")


def _json(url: str, timeout: float = 20.0) -> dict:
    return json.loads(_http(url, timeout))


# ----------------------------------------------------------------------------- 腾讯
def _tencent_code(inst: Instrument) -> str:
    if inst.market.startswith("CN"):
        return ("sh" if inst.symbol.endswith(".SH") else "sz") + inst.symbol.split(".")[0]
    if inst.market == "HK":
        return "hk" + inst.symbol.split(".")[0]
    return "us" + inst.symbol.split(".")[0]


def tencent_daily(inst: Instrument, start: str = "2023-01-01", end: str | None = None) -> pd.DataFrame:
    code = _tencent_code(inst)
    end = end or datetime.now().strftime("%Y-%m-%d")
    frames: list[list] = []
    cur_end = end
    for _ in range(6):
        url = (f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?"
               f"param={code},day,{start},{cur_end},1200,qfq")
        js = _json(url)
        node = (js.get("data") or {}).get(code) or {}
        rows = node.get("qfqday") or node.get("day") or []
        if not rows:
            break
        frames = rows + frames
        first = pd.to_datetime(rows[0][0])
        if first <= pd.to_datetime(start) + pd.Timedelta(days=3) or len(rows) < 600:
            break
        cur_end = (first - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        time.sleep(0.3)
    if not frames:
        return pd.DataFrame(columns=DAILY_COLS)
    # 去重排序
    seen = {}
    for r in frames:
        seen[r[0]] = r
    rows = [seen[k] for k in sorted(seen)]
    recs = []
    for r in rows:
        d, o, c, h, low, v = r[0], float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])
        vol = v * 100.0 if inst.market.startswith("CN") else v
        recs.append([d, o, h, low, c, vol])
    df = pd.DataFrame(recs, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    df["vwap"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    df["amount"] = df["volume"] * df["vwap"]
    df["pct_chg"] = df["close"].pct_change() * 100
    df["turnover"] = float("nan")
    df["amplitude"] = (df["high"] - df["low"]) / df["close"].shift(1) * 100
    df["symbol"] = inst.symbol
    df["source"] = "tencent"
    return df[DAILY_COLS].reset_index(drop=True)


def tencent_minute(inst: Instrument) -> pd.DataFrame:
    code = _tencent_code(inst)
    js = _json(f"https://web.ifzq.gtimg.cn/appstock/app/day/query?code={code}")
    node = ((js.get("data") or {}).get(code) or {}).get("data") or []
    if not node:
        return pd.DataFrame()
    out = []
    for day in node:
        date = day.get("date", "")
        prev_close = None
        prev_vol = 0.0
        for line in day.get("data", []):
            p = line.split()
            if len(p) < 4:
                continue
            hhmm, price, cum_vol, cum_amt = p[0], float(p[1]), float(p[2]), float(p[3])
            mm = f"{hhmm[:2]}:{hhmm[2:]}"
            vol = max(0.0, cum_vol - prev_vol)
            prev_vol = cum_vol
            o = prev_close if prev_close is not None else price
            out.append([f"{date[:4]}-{date[4:6]}-{date[6:]} {mm}", o, max(o, price),
                        min(o, price), price, vol, max(0.0, cum_amt), price])
            prev_close = price
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out, columns=["dt", "open", "high", "low", "close", "volume", "amount", "vwap"])
    df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    if inst.market.startswith("CN"):
        df["volume"] *= 100.0
        df["amount"] *= 1.0
    df = df.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    df["date"] = df["dt"].dt.normalize()
    df["time"] = df["dt"].dt.strftime("%H:%M")
    df["symbol"] = inst.symbol
    df["source"] = "tencent"
    return df[["dt", "date", "time", "open", "high", "low", "close", "volume", "amount", "symbol", "source"]]


# ----------------------------------------------------------------------------- Nasdaq
def nasdaq_daily(inst: Instrument, start: str = "2023-01-01") -> pd.DataFrame:
    sym = inst.symbol.split(".")[0]
    end = datetime.now().strftime("%Y-%m-%d")
    url = (f"https://api.nasdaq.com/api/quote/{sym}/historical?assetclass=stocks"
           f"&fromdate={start}&limit=5000&todate={end}")
    js = _json(url)
    rows = (((js.get("data") or {}).get("tradesTable") or {}).get("rows") or [])
    if not rows:
        return pd.DataFrame(columns=DAILY_COLS)
    recs = []
    for r in rows:
        try:
            d = datetime.strptime(r["date"], "%m/%d/%Y")
        except Exception:  # noqa: BLE001
            continue
        def num(x):
            return float(str(x).replace("$", "").replace(",", "").strip() or 0)
        recs.append([d, num(r["open"]), num(r["high"]), num(r["low"]), num(r["close"]), num(r["volume"])])
    df = pd.DataFrame(recs, columns=["date", "open", "high", "low", "close", "volume"]).sort_values("date")
    df = df.drop_duplicates("date").reset_index(drop=True)
    df["vwap"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    df["amount"] = df["volume"] * df["vwap"]
    df["pct_chg"] = df["close"].pct_change() * 100
    df["turnover"] = float("nan")
    df["amplitude"] = (df["high"] - df["low"]) / df["close"].shift(1) * 100
    df["symbol"] = inst.symbol
    df["source"] = "nasdaq"
    return df[DAILY_COLS].reset_index(drop=True)


# ----------------------------------------------------------------------------- 东方财富（可选，常被限流）
def eastmoney_daily(inst: Instrument, start: str = "2023-01-01") -> pd.DataFrame:
    u = (f"https://push2his.eastmoney.com/api/qt/stock/kline/get?secid={inst.secid}"
         f"&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
         f"&klt=101&fqt=1&beg={start.replace('-', '')}&end=20500101&lmt=100000"
         f"&ut=fa5fd1943c7b386f172d6893dbfba10b")
    js = _json(u, timeout=8)
    kl = (js.get("data") or {}).get("klines") or []
    if not kl:
        return pd.DataFrame(columns=DAILY_COLS)
    rows = [x.split(",")[:11] for x in kl]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume",
                                     "amount", "amplitude", "pct_chg", "change", "turnover"])
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    if inst.market.startswith("CN"):
        df["volume"] *= 100.0
    df["vwap"] = (df["amount"] / df["volume"].replace(0, pd.NA)).astype(float)
    df["vwap"] = df["vwap"].fillna((df["high"] + df["low"] + df["close"]) / 3)
    df["symbol"] = inst.symbol
    df["source"] = "eastmoney"
    return df[DAILY_COLS].sort_values("date").reset_index(drop=True)


# ----------------------------------------------------------------------------- 统一入口
def fetch_daily(inst: Instrument, start: str = "2023-01-01") -> tuple[pd.DataFrame, str]:
    providers = []
    if inst.market == "US":
        providers = [("nasdaq", lambda: nasdaq_daily(inst, start)),
                     ("eastmoney", lambda: eastmoney_daily(inst, start)),
                     ("tencent", lambda: tencent_daily(inst, start))]
    else:
        providers = [("tencent", lambda: tencent_daily(inst, start)),
                     ("eastmoney", lambda: eastmoney_daily(inst, start))]
    errors = []
    for name, fn in providers:
        try:
            df = fn()
            if df is not None and len(df) > 20:
                return df, name
            errors.append(f"{name}: too few rows")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {type(e).__name__}")
        time.sleep(0.3)
    from .generator import synth_daily
    df = synth_daily(inst, start=start)
    return df, f"synthetic ({'; '.join(errors)})"


def fetch_minute(inst: Instrument) -> tuple[pd.DataFrame, str]:
    if inst.market in ("CN", "CN-GEM", "CN-STAR", "HK"):
        try:
            df = tencent_minute(inst)
            if df is not None and len(df) > 60:
                return df, "tencent"
        except Exception:  # noqa: BLE001
            pass
    from .generator import synth_minute
    return synth_minute(inst), "synthetic"


def daily_path(symbol: str):
    return DAILY_DIR / f"{symbol.replace('.', '_')}.csv"


def minute_path(symbol: str):
    return MINUTE_DIR / f"{symbol.replace('.', '_')}.csv"


def meta_path():
    return DATA_DIR / "meta.json"


_DAILY_CACHE: dict[tuple[str, int, int], pd.DataFrame] = {}


def load_daily(symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    p = daily_path(symbol)
    if not p.exists():
        return pd.DataFrame()
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    base = _DAILY_CACHE.get(key)
    if base is None:
        base = pd.read_csv(p, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        if len(_DAILY_CACHE) > 400:
            _DAILY_CACHE.clear()
        _DAILY_CACHE[key] = base
    df = base
    if start:
        df = df[df["date"] >= pd.to_datetime(start)]
    if end:
        df = df[df["date"] <= pd.to_datetime(end)]
    if df is not base:
        df = df.reset_index(drop=True)
    return df.copy()


def load_minute(symbol: str) -> pd.DataFrame:
    p = minute_path(symbol)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, parse_dates=["dt"])
    return df.sort_values("dt").reset_index(drop=True)


_UNIVERSE_CACHE: dict[tuple, tuple[tuple, dict]] = {}


def _universe_fingerprint(syms: list[str]) -> tuple:
    parts = []
    for s in syms:
        p = daily_path(s)
        try:
            st = p.stat()
            parts.append((st.st_mtime_ns, st.st_size))
        except OSError:
            parts.append((0, 0))
    return tuple(parts)


def load_universe_daily(symbols: list[str] | None = None, start: str | None = None) -> dict[str, pd.DataFrame]:
    syms = list(symbols or [i.symbol for i in UNIVERSE])
    key = (tuple(syms), start)
    fp = _universe_fingerprint(syms)
    hit = _UNIVERSE_CACHE.get(key)
    if hit is not None and hit[0] == fp:
        return dict(hit[1])
    out = {}
    for s in syms:
        df = load_daily(s, start=start)
        if len(df) > 1:
            out[s] = df
    if len(_UNIVERSE_CACHE) > 8:
        _UNIVERSE_CACHE.clear()
    _UNIVERSE_CACHE[key] = (fp, out)
    return dict(out)


def update_all(start: str = "2023-01-01", with_minute: bool = True, verbose: bool = True) -> dict:
    report = {"daily": {}, "minute": {}, "errors": []}
    for i, inst in enumerate(UNIVERSE):
        try:
            df, src = fetch_daily(inst, start=start)
            if df.empty:
                report["errors"].append(f"{inst.symbol}: empty")
                continue
            df.to_csv(daily_path(inst.symbol), index=False, encoding="utf-8")
            report["daily"][inst.symbol] = {
                "rows": len(df), "source": src,
                "from": str(df["date"].min().date()), "to": str(df["date"].max().date()),
                "last": float(df["close"].iloc[-1]),
            }
            mrows = 0
            if with_minute:
                m, msrc = fetch_minute(inst)
                if not m.empty:
                    m.to_csv(minute_path(inst.symbol), index=False, encoding="utf-8")
                    mrows = len(m)
                    report["minute"][inst.symbol] = {"rows": mrows, "source": msrc,
                                                     "days": int(m["date"].nunique())}
            if verbose:
                d = report["daily"][inst.symbol]
                print(f"[{i+1:02d}/{len(UNIVERSE)}] {inst.symbol:<11} {inst.name:<7} "
                      f"{d['rows']:>4}日线/{mrows:>5}分钟 {src:<9} {d['from']}→{d['to']}", flush=True)
        except Exception as e:  # noqa: BLE001
            report["errors"].append(f"{inst.symbol}: {e}")
            if verbose:
                print(f"[{i+1:02d}/{len(UNIVERSE)}] {inst.symbol:<11} ERROR {e}", flush=True)
        time.sleep(0.35)
    meta_path().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="抓取行情（多源）")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--symbols", default="")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--no-minute", action="store_true")
    args = ap.parse_args(argv)

    insts = ([BY_SYMBOL[s.strip()] for s in args.symbols.split(",") if s.strip() in BY_SYMBOL]
             if args.symbols else UNIVERSE)
    rep = {"daily": {}, "minute": {}, "errors": []}
    for inst in insts:
        df, src = fetch_daily(inst, args.start)
        df.to_csv(daily_path(inst.symbol), index=False, encoding="utf-8")
        rep["daily"][inst.symbol] = {"rows": len(df), "source": src}
        print(f"{inst.symbol:<11} {len(df):>4} bars  {src:<28} {df['date'].max().date() if len(df) else '-'}")
        if not args.no_minute:
            m, msrc = fetch_minute(inst)
            if not m.empty:
                m.to_csv(minute_path(inst.symbol), index=False, encoding="utf-8")
                rep["minute"][inst.symbol] = {"rows": len(m), "source": msrc}
                print(f"{'':<11} {len(m):>4} min-bars {msrc}")
        time.sleep(0.3)
    print(json.dumps({"ok": len(rep["daily"]), "errors": rep["errors"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
