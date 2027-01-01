"""命令行入口。

    python -m quantlab fetch --all
    python -m quantlab list
    python -m quantlab backtest --strategy dual_ma --start 2023-01-01
    python -m quantlab hft --symbol 000001.SZ --mode ai --days 2
    python -m quantlab serve --port 8787
    python -m quantlab ai-test
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from .config import RUNS_DIR, SimConfig, deepseek_key
from .data.fetch import load_daily, load_universe_daily, update_all
from .data.universe import UNIVERSE, BY_SYMBOL


def _utf8() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def cmd_doctor(args) -> None:
    """环境自检：依赖、数据覆盖、密钥、目录、磁盘。"""
    import platform
    import shutil
    from pathlib import Path

    from .config import DAILY_DIR, MINUTE_DIR, ROOT, RUNS_DIR, WEB_DIR

    results: list[tuple[str, str, str]] = []

    def check(name: str, level: str, detail: str) -> None:
        results.append((name, level, detail))

    py = platform.python_version()
    check("Python", "OK" if sys.version_info >= (3, 9) else "FAIL",
          f"{py} @ {sys.executable}")

    for mod, min_ver in (("pandas", "2.0"), ("numpy", "1.26")):
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            check(mod, "OK", f"{ver}")
        except Exception as exc:  # noqa: BLE001
            check(mod, "FAIL", f"未安装：{exc}（pip install -r requirements.txt）")

    daily = sorted(DAILY_DIR.glob("*.csv"))
    minute = sorted(MINUTE_DIR.glob("*.csv"))
    if not daily:
        check("日线数据", "FAIL", f"{DAILY_DIR} 为空，先运行 python -m quantlab fetch")
    else:
        latest = ""
        for f in daily:
            try:
                with open(f, "rb") as fh:
                    size = fh.seek(0, 2)
                    fh.seek(max(0, size - 4096))
                    tail = fh.read().decode("utf-8", "ignore").strip().splitlines()
                if tail:
                    d = tail[-1].split(",")[0]
                    latest = max(latest, d)
            except Exception:  # noqa: BLE001
                continue
        covered = len(daily)
        miss = max(0, len(UNIVERSE) - covered)
        lvl = "OK" if covered >= len(UNIVERSE) * 0.9 else "WARN"
        check("日线数据", lvl, f"{covered}/{len(UNIVERSE)} 只，最新 {latest or '?'}"
              + (f"，缺 {miss} 只" if miss else ""))
    lvl = "OK" if minute else "WARN"
    check("分钟数据", lvl, f"{len(minute)} 只（可选，仅高频仿真需要）")

    key = deepseek_key()
    check("DeepSeek 密钥", "OK" if key else "WARN",
          f"{key[:7]}…{key[-4:]} (长度 {len(key)})" if key else "未配置（AI 功能降级为本地模式）")

    for label, d in (("数据目录", ROOT / "data"), ("回测结果", RUNS_DIR), ("Web 静态资源", WEB_DIR)):
        lvl = "OK" if d.exists() and any(d.iterdir()) else ("WARN" if d.exists() else "FAIL")
        check(label, lvl, str(d))
    runs = len(list(RUNS_DIR.glob("*.json")))
    check("历史回测", "OK", f"{runs} 份 JSON / {len(list(RUNS_DIR.glob('*.html')))} 份 HTML")

    try:
        du = shutil.disk_usage(ROOT)
        gb_free, gb_total = du.free / 1e9, du.total / 1e9
        lvl = "OK" if gb_free > 1.0 else "WARN"
        check("磁盘", lvl, f"可用 {gb_free:.1f}G / 总 {gb_total:.1f}G ({ROOT.anchor})")
    except Exception as exc:  # noqa: BLE001
        check("磁盘", "WARN", str(exc))

    width = max(len(n) for n, _, _ in results)
    icon = {"OK": "✓", "WARN": "!", "FAIL": "✗"}
    print("QuantLab 环境自检")
    print("-" * 60)
    for name, level, detail in results:
        print(f"{icon[level]} {name:<{width}}  {detail}")
    fails = sum(1 for _, l, _ in results if l == "FAIL")
    warns = sum(1 for _, l, _ in results if l == "WARN")
    print("-" * 60)
    print(f"结论：{len(results) - fails - warns} 项正常 / {warns} 项注意 / {fails} 项失败")
    if fails:
        sys.exit(1)


def cmd_list(args) -> None:
    print(f"{'代码':<12}{'名称':<10}{'市场':<8}{'日线':>6}{'起':>12}{'止':>12}{'最新':>10}  分钟")
    for inst in UNIVERSE:
        df = load_daily(inst.symbol)
        if df.empty:
            print(f"{inst.symbol:<12}{inst.name:<10}{inst.market:<8}{'--':>6}")
            continue
        print(f"{inst.symbol:<12}{inst.name:<10}{inst.market:<8}{len(df):>6}"
              f"{str(df['date'].min().date()):>12}{str(df['date'].max().date()):>12}"
              f"{df['close'].iloc[-1]:>10.2f}  {inst.currency}")
    print(f"\n共 {len(UNIVERSE)} 只；数据目录 data/daily, data/minute")


def cmd_fetch(args) -> None:
    rep = update_all(start=args.start, with_minute=not args.no_minute)
    print(json.dumps({"daily": len(rep["daily"]), "minute": len(rep["minute"]),
                      "errors": rep["errors"]}, ensure_ascii=False))


def cmd_backtest(args) -> None:
    from .engine.backtest import Backtester
    from .engine.report import build_report
    from .strategy.library import REGISTRY, build

    params = json.loads(args.params) if args.params else {}
    if args.fast or args.slow:
        params.update({k: v for k, v in (("fast", args.fast), ("slow", args.slow)) if v})
    if args.strategy not in REGISTRY:
        print(f"未知策略：{args.strategy}，可选 {list(REGISTRY)}")
        return
    if args.symbols:
        params["symbols"] = [s.strip() for s in args.symbols.split(",") if s.strip() in BY_SYMBOL]
    strat = build(args.strategy, **params)
    data = load_universe_daily(params.get("symbols"), start="2023-01-01")
    cfg = SimConfig(init_cash=args.cash, max_gross_leverage=args.leverage,
                    allow_short=not args.no_short)
    t0 = time.time()
    res = Backtester(strat, data, cfg, start=args.start).run()
    m = res.metrics
    print(f"\n=== {res.name} ===  ({time.time()-t0:.1f}s, {len(data)} 只标的)")
    print(f"区间        {m.get('start')} → {m.get('end')}  ({m.get('days')} 交易日)")
    print(f"总收益      {m.get('total_return',0)*100:>8.2f}%     年化 {m.get('cagr',0)*100:>7.2f}%")
    print(f"夏普/索提诺 {m.get('sharpe',0):>8.2f} / {m.get('sortino',0):.2f}   卡玛 {m.get('calmar',0):.2f}")
    print(f"最大回撤    {m.get('max_drawdown',0)*100:>8.2f}%     {m.get('max_dd_peak')} → {m.get('max_dd_trough')}")
    print(f"胜率/盈亏比 {m.get('win_rate',0)*100:>7.1f}% / {m.get('profit_factor',0):.2f}   成交 {m.get('trades')} 笔")
    print(f"费用/利息   {m.get('fees',0):>10.0f} / {m.get('interest',0):.0f}   换手 {m.get('turnover_x',0):.1f}x")
    print(f"期末权益    {m.get('final_equity',0):>10.0f}   杠杆 {m.get('leverage',0):.2f}x   担保比例 {m.get('ratio',0):.2f}")
    print(f"相对基准    {m.get('alpha_vs_bench',0)*100:.2f}%   Beta {m.get('beta',0):.2f}   信息比 {m.get('info_ratio',0):.2f}")
    if res.rejects:
        print(f"拒单 {len(res.rejects)} 笔，示例：{res.rejects[-1]['reason']}")
    if res.errors:
        print("策略异常：", res.errors[:1])
    path = res.save(tag=args.strategy)
    print(f"结果已保存 {path}")
    if args.report:
        print(f"报告已生成 {build_report(res)}")
    print("\n期末持仓：")
    for p in res.positions[:10]:
        print(f"  {p['symbol']:<11}{p['name']:<7}{'空' if p['side']=='SHORT' else '多'} {p['qty']:>9.0f} "
              f"成本 {p['avg_cost']:>9.3f} 现价 {p['last']:>9.3f} 浮盈 {p['unrealized']:>10.0f}")


def cmd_hft(args) -> None:
    from .ai.deepseek import DeepSeekClient
    from .hft.engine import run_hft
    client = DeepSeekClient() if args.mode in ("ai", "hybrid") else None
    t0 = time.time()
    r = run_hft(args.symbol, mode=args.mode, days=args.days, client=client,
                ai_every=args.ai_every)
    m = r.metrics
    print(f"\n=== 高频仿真 {args.symbol} [{args.mode}] === ({time.time()-t0:.1f}s, "
          f"{r.diagnostics.get('bars')} ticks, 数据源 {r.diagnostics.get('data_source')})")
    print(f"净盈亏      {m.get('pnl',0):>10.0f}   ({m.get('return',0)*100:.4f}%)")
    print(f"成交        {m.get('fills',0):>10} 笔   成交额 {m.get('traded_notional',0):,.0f}")
    print(f"费用        {m.get('fees',0):>10.0f}   净 edge {m.get('edge_bps',0):.2f} bps")
    print(f"每笔胜率    {m.get('win_rate',0)*100:.1f}%    最大回撤 {m.get('max_drawdown',0)*100:.2f}%")
    print(f"夏普(年化)  {m.get('sharpe',0):.2f}    alpha R² {m.get('alpha_r2',0):.3f}    "
          f"熔断 {'是' if m.get('halted') else '否'}")
    print("alpha 权重：", r.alpha_weights)
    if r.ai:
        print(f"AI 决策 {len(r.ai)} 次，最后：{r.ai[-1]}")
    print(f"每日：{json.dumps(r.diagnostics.get('daily', []), ensure_ascii=False)}")
    if client:
        print("AI 统计：", client.stats.to_dict())
        client.save_cache()


def cmd_serve(args) -> None:
    from .web.server import serve
    serve(host=args.host, port=args.port)


def cmd_ai_test(args) -> None:
    from .ai.deepseek import DeepSeekClient
    key = deepseek_key()
    print(f"读取到密钥：{key[:7]}...{key[-4:] if len(key)>11 else ''} (长度 {len(key)})")
    c = DeepSeekClient()
    print("连通性：", c.ping())
    out = c.ask_json(
        "你是量化交易助手，只输出 JSON。",
        '返回 {"ok": true, "model_role": "hft"} 这个结构本身。',
        max_tokens=60)
    print("JSON 输出：", out)
    print("统计：", c.stats.to_dict())


def main(argv=None) -> None:
    _utf8()
    ap = argparse.ArgumentParser(prog="quantlab", description="本地股票模拟 / 量化回测 / 高频研究")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch", help="抓取行情")
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--no-minute", action="store_true")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("list", help="查看标的与数据状态")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("doctor", help="环境自检（依赖/数据/密钥/磁盘）")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("backtest", help="运行回测")
    p.add_argument("--strategy", default="dual_ma")
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--cash", type=float, default=1_000_000)
    p.add_argument("--leverage", type=float, default=1.9)
    p.add_argument("--no-short", action="store_true")
    p.add_argument("--symbols", default="")
    p.add_argument("--params", default="", help='JSON，如 {"fast":10,"slow":40}')
    p.add_argument("--fast", type=int, default=0)
    p.add_argument("--slow", type=int, default=0)
    p.add_argument("--report", action="store_true", help="生成 HTML 报告")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("hft", help="高频仿真")
    p.add_argument("--symbol", default="000001.SZ")
    p.add_argument("--mode", default="local", choices=["local", "ai", "hybrid"])
    p.add_argument("--days", type=int, default=3)
    p.add_argument("--ai-every", type=int, default=900)
    p.set_defaults(func=cmd_hft)

    p = sub.add_parser("serve", help="启动 Web 控制台")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("ai-test", help="测试 DeepSeek 接入")
    p.set_defaults(func=cmd_ai_test)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
