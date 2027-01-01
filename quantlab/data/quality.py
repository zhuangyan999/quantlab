"""数据质检中心：交易日历 / 缺口 / 涨跌异动 / 落后标的 / 覆盖度。

输出 `data/quality_YYYY-MM-DD.json` + `data/quality_latest.json`，供「数据」tab 与数据管道使用。
"""
from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime

from ..config import DATA_DIR
from .fetch import daily_path, load_daily
from .universe import UNIVERSE

LATEST = DATA_DIR / "quality_latest.json"
_CACHE: dict = {"fp": None, "report": None}


def group_of(market: str) -> str:
    if market.startswith("CN"):
        return "A股"
    if market == "HK":
        return "港股"
    return "美股"


def move_limit(symbol: str, market: str) -> float:
    if market.startswith("CN"):
        return 0.20 if symbol[:3] in ("300", "301", "688") else 0.10
    return 0.25


def _fingerprint():
    parts = []
    for inst in UNIVERSE:
        p = daily_path(inst.symbol)
        try:
            st = p.stat()
            parts.append((st.st_mtime_ns, st.st_size))
        except OSError:
            parts.append((0, 0))
    return tuple(parts)


def analyse(force: bool = False) -> dict:
    fp = _fingerprint()
    if not force and _CACHE["fp"] == fp and _CACHE["report"] is not None:
        return _CACHE["report"]
    frames = []
    for inst in UNIVERSE:
        try:
            df = load_daily(inst.symbol)
        except Exception:  # noqa: BLE001
            df = None
        frames.append((inst, df))

    # 1) 每组交易日历：出现在 >=40% 有数据标的上的日期
    by_group: dict[str, list] = {"A股": [], "港股": [], "美股": []}
    for inst, df in frames:
        by_group[group_of(inst.market)].append((inst, df))
    cal: dict[str, list[str]] = {}
    for g, items in by_group.items():
        cnt: dict[str, int] = defaultdict(int)
        with_data = [df for _, df in items if df is not None and len(df)]
        for df in with_data:
            for d in df["date"].dt.strftime("%Y-%m-%d"):
                cnt[d] += 1
        thr = max(1, int(len(with_data) * 0.4))
        cal[g] = sorted(d for d, c in cnt.items() if c >= thr)

    as_of = max((max(c) for c in cal.values() if c), default="")
    as_of_dt = datetime.strptime(as_of, "%Y-%m-%d") if as_of else None

    mk = {g: {"key": g, "symbols": len(items), "with_data": 0, "stale": 0, "missing": 0,
              "gaps": 0, "bad": 0, "latest": "", "rows": 0, "expected": 0, "present": 0}
          for g, items in by_group.items()}
    issues: list[dict] = []
    anomalies: list[dict] = []

    for inst, df in frames:
        g = group_of(inst.market)
        st = mk[g]
        sym = inst.symbol
        if df is None or not len(df):
            st["bad"] += 1
            issues.append({"symbol": sym, "name": inst.name, "group": g, "last": "",
                           "lag_days": None, "missing_days": None, "missing_sample": [],
                           "gaps": 0, "bad_rows": 1, "dup": 0, "rows": 0, "coverage": 0.0,
                           "issues": ["无数据"]})
            continue
        st["with_data"] += 1
        st["rows"] += len(df)
        dates = df["date"].dt.strftime("%Y-%m-%d").tolist()
        n = len(dates)
        first, last = dates[0], dates[-1]
        if last > st["latest"]:
            st["latest"] = last
        dset = set(dates)
        dup = n - len(dset)
        c = cal[g]
        lo, hi = bisect_left(c, first), bisect_right(c, last)
        exp = hi - lo
        missing_sample = [d for d in c[lo:hi] if d not in dset]
        missing_days = len(missing_sample)
        st["expected"] += exp
        st["present"] += max(0, exp - missing_days)

        close = df["close"].astype(float).to_numpy()
        open_ = df["open"].astype(float).to_numpy()
        high = df["high"].astype(float).to_numpy()
        low = df["low"].astype(float).to_numpy()
        bad_rows = int(((close <= 0) | (high <= 0) | (high < low)).sum())
        thr = move_limit(sym, inst.market) * 1.05
        gaps = 0
        for i in range(1, n):
            prev = close[i - 1]
            if prev <= 0:
                continue
            chg = close[i] / prev - 1
            gap = open_[i] / prev - 1
            if abs(chg) > thr or abs(gap) > thr:
                gaps += 1
                anomalies.append({"symbol": sym, "name": inst.name, "group": g, "date": dates[i],
                                  "chg": round(float(chg), 4), "gap": round(float(gap), 4),
                                  "kind": "涨跌异动" if abs(chg) > thr else "跳空"})
        if gaps:
            st["gaps"] += 1
        if bad_rows:
            st["bad"] += 1

        lag_days = None
        if as_of_dt and last:
            lag_days = (as_of_dt - datetime.strptime(last, "%Y-%m-%d")).days
        stale = bool(last and last < as_of)
        if stale:
            st["stale"] += 1
        if missing_days:
            st["missing"] += 1

        tags = []
        if stale:
            tags.append(f"落后 {lag_days} 天")
        if missing_days:
            tags.append(f"缺失 {missing_days} 个交易日")
        if gaps:
            tags.append(f"异动 {gaps} 次")
        if bad_rows:
            tags.append(f"坏行 {bad_rows}")
        if dup:
            tags.append(f"重复日期 {dup}")
        if tags:
            issues.append({"symbol": sym, "name": inst.name, "group": g, "last": last,
                           "lag_days": lag_days, "missing_days": missing_days,
                           "missing_sample": missing_sample[:5], "gaps": gaps,
                           "bad_rows": bad_rows, "dup": dup, "rows": n,
                           "coverage": round((exp - missing_days) / exp, 4) if exp else 1.0,
                           "issues": tags})

    markets = []
    for g in ("A股", "港股", "美股"):
        s = mk[g]
        s["coverage"] = round(s["present"] / s["expected"], 4) if s["expected"] else 1.0
        s["rows_avg"] = int(s["rows"] / s["with_data"]) if s["with_data"] else 0
        markets.append(s)

    total_expected = sum(s["expected"] for s in markets)
    total_present = sum(s["present"] for s in markets)
    coverage = total_present / total_expected if total_expected else 1.0
    ah = [s for s in markets if s["key"] in ("A股", "港股")]
    ah_total = sum(s["symbols"] for s in ah)
    ah_stale = sum(s["stale"] for s in ah)
    fresh = 1 - ah_stale / ah_total if ah_total else 1.0
    bad_syms = sum(1 for it in issues if it["bad_rows"])
    integrity = 1 - bad_syms / max(1, len(UNIVERSE))
    score = round(100 * (0.4 * fresh + 0.4 * coverage + 0.2 * integrity), 1)
    grade = "优秀" if score >= 90 else "良好" if score >= 75 else "注意" if score >= 60 else "风险"

    issues.sort(key=lambda it: (-(it["missing_days"] or 0) * 2 - (it["lag_days"] or 0), it["symbol"]))
    anomalies.sort(key=lambda a: -max(abs(a["chg"]), abs(a["gap"])))
    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of": as_of,
        "score": score,
        "grade": grade,
        "score_note": "A股/港股新鲜度 40% + 全市场覆盖度 40% + 完整性 20%（美股数据源受限，不计入新鲜度）",
        "summary": {
            "symbols": len(UNIVERSE), "with_data": sum(s["with_data"] for s in markets),
            "stale": sum(s["stale"] for s in markets),
            "missing": sum(s["missing"] for s in markets),
            "gaps": sum(s["gaps"] for s in markets),
            "bad": sum(s["bad"] for s in markets),
            "coverage": round(coverage, 4),
            "anomalies": len(anomalies),
            "ah_stale": ah_stale,
            "targets": sum(1 for it in issues
                           if it["group"] != "美股" and ((it["lag_days"] or 0) > 0 or (it["missing_days"] or 0) > 0)),
        },
        "markets": markets,
        "issues": issues[:200],
        "anomalies": anomalies[:60],
    }
    _CACHE["fp"] = fp
    _CACHE["report"] = report
    return report


def refresh_targets(report: dict | None = None, include_us: bool = False) -> list[str]:
    """数据管道要补的标的：落后 + 有缺口的（默认只补 A股/港股）。"""
    rep = report or analyse()
    out = []
    for it in rep.get("issues", []):
        if it["group"] == "美股" and not include_us:
            continue
        if (it["lag_days"] or 0) > 0 or (it["missing_days"] or 0) > 0 or it["bad_rows"]:
            out.append(it["symbol"])
    return out[:60]


def save_report(rep: dict | None = None) -> dict:
    rep = dict(rep or analyse(force=True))
    rep["saved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = json.dumps(rep, ensure_ascii=False)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    day = (rep.get("as_of") or datetime.now().strftime("%Y-%m-%d"))[:10]
    (DATA_DIR / f"quality_{day}.json").write_text(text, encoding="utf-8")
    LATEST.write_text(text, encoding="utf-8")
    _CACHE["fp"] = _fingerprint()
    _CACHE["report"] = rep
    files = sorted(DATA_DIR.glob("quality_????-??-??.json"))
    for f in files[:-30]:
        try:
            f.unlink()
        except OSError:
            pass
    return rep


def load_latest() -> dict | None:
    for p in (LATEST, ):
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return None
    return None


def history(limit: int = 20) -> list[dict]:
    out = []
    for f in sorted(DATA_DIR.glob("quality_????-??-??.json"), reverse=True)[:limit]:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        out.append({"date": d.get("as_of") or f.stem[8:], "score": d.get("score"),
                    "grade": d.get("grade"),
                    "generated_at": d.get("saved_at") or d.get("generated_at"),
                    "summary": d.get("summary")})
    return out
