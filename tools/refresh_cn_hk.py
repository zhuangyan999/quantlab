"""刷新 A股/港股 日线到最新（跳过美股，本机网络被拦）。"""
from __future__ import annotations
import io, time
import pandas as pd
from quantlab.data.fetch import fetch_daily, daily_path
from quantlab.data.universe import UNIVERSE

def last_date(sym):
    p = daily_path(sym)
    if not p.exists():
        return ''
    try:
        df = pd.read_csv(p, usecols=['date'])
        return str(df['date'].iloc[-1])
    except Exception:
        return ''

todo = [i for i in UNIVERSE if i.market in ('CN', 'CN-GEM', 'CN-STAR', 'HK') and last_date(i.symbol) < '2026-12-25']
print('refresh', len(todo), flush=True)
for n, inst in enumerate(todo, 1):
    try:
        df, src = fetch_daily(inst, '2023-01-01')
        if str(src).startswith('synthetic'):
            print(f'[{n}] {inst.symbol} kept synthetic, skip', flush=True)
            continue
        df.to_csv(daily_path(inst.symbol), index=False, encoding='utf-8')
        print(f'[{n}/{len(todo)}] {inst.symbol} -> {df["date"].max().date()}', flush=True)
    except Exception as e:
        print(f'[{n}] {inst.symbol} FAIL {type(e).__name__}', flush=True)
    time.sleep(0.1)
print('done', flush=True)
