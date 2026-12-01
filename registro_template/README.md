# NEXUS Flow · public signal registry

A tamper-evident, append-only log of the daily signals produced by **NEXUS Flow**, the market-bottom research module of [NEXUS](https://github.com/simobalbi).

Every US trading evening, the signals of the day are written to a CSV file, hashed with SHA-256, and chained to the previous day's hash. The result is pushed here automatically. GitHub records the push time, so a signal cannot be added after the fact. And because of the chain, changing any past value breaks every later hash.

## Why this exists

Backtests are easy to overfit, so the only evidence that really counts is out-of-sample evidence recorded *before* the outcome is known. This repository is that record. In the original research (6 pre-registered phases, out-of-sample tests, Fama-French factor regressions, Deflated Sharpe Ratio), **these signals showed no alpha after controlling for market and factor exposure**. The calibrated drawdown zone is a risk tool, not a return predictor. The registry exists to keep measuring this honestly, going forward.

## Contents

| Path | What it is |
|---|---|
| `segnali/YYYY/YYYY-MM-DD.csv` | Signals of that day: ticker, signal type, close, market fear score (0–5), stock fear score, drawdown in volatility units, NEXUS fundamental score of that day |
| `catena.csv` | One line per day: number of signals, SHA-256 of the file, chained hash, publication time (UTC) |
| `verifica.py` | Independent verification script (standard library only) |

Signal types: `trigger` (healthy stock enters a retracement of −1σ), `forte` / `incerto` (volume absorption with or without fear confluence), `paura3` (stock in retracement with combined fear score ≥ 3).

## Verify it yourself

```bash
git clone https://github.com/OWNER/REPO.git && cd REPO
python3 verifica.py
```

Chain rule: `hash_d = SHA256(hash_{d-1} | date | SHA256(file_d))`, starting from 64 zeros.

Days published later than their date (e.g. the initial backfill) have a `pubblicato_utc` timestamp after the signal date. Only signals pushed before the following session count as out-of-sample.

*Not investment advice. Research log only.*
