"""补齐股票池中缺失的日线数据。用法: python -m tools.fetch_missing [--force]"""
from __future__ import annotations

import sys
import time
import json

from quantlab.data.fetch import fetch_daily, daily_path
from quantlab.data.universe import UNIVERSE


def main() -> None:
    force = "--force" in sys.argv
    todo = [i for i in UNIVERSE if force or not daily_path(i.symbol).exists()]
    print(f"missing {len(todo)} / {len(UNIVERSE)}", flush=True)
    rep = {}
    for n, inst in enumerate(todo, 1):
        try:
            df, src = fetch_daily(inst, "2023-01-01")
            df.to_csv(daily_path(inst.symbol), index=False, encoding="utf-8")
            rep[inst.symbol] = {"rows": len(df), "source": src}
            print(f"[{n}/{len(todo)}] {inst.symbol:<11} {len(df):>4} {src}", flush=True)
        except Exception as e:  # noqa: BLE001
            rep[inst.symbol] = {"error": str(e)}
            print(f"[{n}/{len(todo)}] {inst.symbol} FAILED {e}", flush=True)
        time.sleep(0.15)
    synth = [k for k, v in rep.items() if str(v.get("source", "")).startswith("synthetic")]
    print("done, synthetic:", len(synth), synth, flush=True)
    with open("data/_fetch_missing.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
