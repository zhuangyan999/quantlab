<p align="center"><img src="docs/avatar.jpg" width="160" alt="avatar" /></p>

# QuantLab


A local-first quantitative trading sandbox for A-shares, Hong Kong and US equities: realistic simulation, backtesting, a high-frequency research harness, and an optional AI assistant.

> Author: **KE** · License: **MIT**
>
> Note: the web console UI and most code comments are currently written in Simplified Chinese. An English UI is a welcome contribution.

## Features

- **Data**: 283 symbols (A-shares 221, HK, US) with daily/minute/tick bars; offline-capable with synthetic fallback.
- **Market simulation**: order books, lots, price bands, fees, margin/short rules per market.
- **Backtesting**: strategy library, risk-parity, metrics (CAGR, Sharpe, drawdown, turnover), equity-curve export.
- **HFT lab**: microstructure tick generator, matching engine, batch experiments.
- **AI assistant (optional)**: bring your own key — works with DeepSeek, OpenAI, Moonshot, Zhipu, Qwen, SiliconFlow, OpenRouter, Groq, Ollama or any OpenAI-compatible endpoint. **No key required**: everything except AI commentary runs locally.

## Quick start

```bash
# Python 3.10+, pandas, numpy
pip install -r requirements.txt
python -m quantlab list            # universe & data status
python -m quantlab serve --port 8787
# or double-click start.bat on Windows
```

Web console: http://127.0.0.1:8787 — Home, Market, Paper Trading, Backtest, HFT, AI.

## LLM configuration (optional)

Set `QUANTLAB_PROVIDER` (one of `deepseek`, `openai`, `moonshot`, `zhipu`, `qwen`, `siliconflow`, `openrouter`, `groq`, `ollama`) plus the matching API-key environment variable, or drop a `key.json` in the repo root:

```json
{ "provider": "deepseek", "api_key": "sk-...", "base_url": "https://api.deepseek.com", "model": "deepseek-chat" }
```

Keys are never committed (`.gitignore` excludes `key.txt` / `key.json`).

## Tests

```bash
python -m unittest discover -s tests
```

## Disclaimer

For research and education only. Not investment advice. Simulated results do not reflect real trading.
