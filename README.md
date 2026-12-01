# NEXUS · Equity Research Platform

A personal equity-research workstation in Python and Streamlit: valuation, risk and portfolio analytics for single stocks and portfolios, with every metric explained on a flip card (formula on the front, plain-language explanation on the back).

> Built as a learning project by an economics student. Research tool only: nothing here is investment advice.

## What it does

| Area | Highlights |
|---|---|
| **Single stock** | Factor scores (quality, value, profitability, momentum, low vol) · Monte Carlo DCF with reverse DCF, sensitivity grid and 3D value surface · data-coherence checks (one-off gains, adjusted-vs-GAAP EPS) |
| **Forecast & options** | Calibrated price cone (HAR-X volatility + conformal correction) with 3D probability surface · implied-volatility surface fitted with arbitrage-free **SSVI** · risk-neutral density (**Breeden-Litzenberger**) · variance risk premium · first-passage probabilities from block bootstrap · random-walk tests (Lo-MacKinlay variance ratio, DFA Hurst) |
| **Risk** | Historical / normal / Cornish-Fisher VaR and CVaR, drawdowns, stress tests on real crises |
| **Portfolio** | Real portfolio from trade history (average cost, FX, splits, XIRR vs TWR) · risk parity with shrunk covariance and CVaR-based cash · efficient frontier with shrunk expected returns |
| **NEXUS Flow** | Market-fear thermometer, calibrated pullback zones, VIX term structure, average market correlation, 3D US Treasury curve since 1990, walk-forward logistic model for deep drawdowns |
| **Reports** | 4-page research note, one-page tear sheet, portfolio report and weekly note (ReportLab, vector charts, formula appendix) |

## Research, honestly

NEXUS Flow started as a search for statistical edges near market bottoms. After six pre-registered research phases (out-of-sample tests, Benjamini-Hochberg FDR, clustered errors, placebo tests, Fama-French factor regressions, Deflated Sharpe Ratio) the conclusion was **negative**: no alpha from price/volume, fear or analog signals once factor exposure is controlled for. What survived are calibrated *risk* tools (pullback zones, probability cones). Daily signals are published to a tamper-evident public registry: [nexus-flow-registro](https://github.com/simobalbi/nexus-flow-registro).

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```
On first launch `config/settings.py` is created from `config/settings_example.py`; edit it with your own universe and weights (it is git-ignored).

Data: Yahoo Finance, US Treasury, FRED, Kenneth French Data Library.
