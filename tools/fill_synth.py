import sys
from quantlab.data.universe import UNIVERSE
from quantlab.data.fetch import daily_path
from quantlab.data.generator import synth_daily

missing = [i for i in UNIVERSE if not daily_path(i.symbol).exists()]
print('missing', len(missing), [i.symbol for i in missing])
for inst in missing:
    df = synth_daily(inst, start='2023-01-01')
    df.to_csv(daily_path(inst.symbol), index=False, encoding='utf-8')
    print('synth', inst.symbol, len(df))
