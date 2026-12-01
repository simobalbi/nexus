# ============================================================
#  NEXUS — Factor Screener
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import (
    FACTOR_WEIGHTS_DEFAULT, FACTOR_WEIGHTS_BY_SECTOR,
    QUALITY_METRIC_WEIGHTS, VALUE_METRIC_WEIGHTS,
    PROFITABILITY_METRIC_WEIGHTS, MOMENTUM_METRIC_WEIGHTS,
    LOW_VOL_METRIC_WEIGHTS
)


def compute_factor_scores(universe_data: dict) -> pd.DataFrame:
    rows = []
    for ticker, data in universe_data.items():
        if not data:
            continue
        row = _extract_row(ticker, data)
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("ticker")
    df = _normalize_by_sector(df)
    df = _compute_pillar_scores(df)
    df = _compute_final_score(df)
    return df.sort_values("final_score", ascending=False)


def _extract_row(ticker, data):
    info    = data.get("info", {})
    metrics = data.get("metrics", {})
    prices  = data.get("prices", {})

    return {
        "ticker":            ticker,
        "name":              info.get("name", ticker),
        "sector":            info.get("sector", "Unknown"),
        "industry":          info.get("industry", "Unknown"),
        "market_cap":        info.get("market_cap"),
        "current_price":     info.get("current_price"),
        # VALUE
        "pe_trailing":       info.get("pe_trailing"),
        "pe_forward":        info.get("pe_forward"),
        "ev_ebitda":         info.get("ev_ebitda"),
        "ev_sales":          info.get("ev_revenue"),
        "price_to_sales":    info.get("price_to_sales"),
        "price_to_book":     info.get("price_to_book"),
        "p_fcf":             metrics.get("p_fcf"),
        "earnings_yield":    metrics.get("earnings_yield"),
        "fcf_yield":         metrics.get("fcf_yield"),
        # QUALITY
        "roic":              metrics.get("roic"),
        "roe":               metrics.get("roe"),
        "roa":               metrics.get("roa"),
        "debt_to_equity":    metrics.get("debt_to_equity"),
        "interest_coverage": metrics.get("interest_coverage"),
        "current_ratio":     metrics.get("current_ratio"),
        "fcf_margin":        metrics.get("fcf_margin"),
        "altman_z":          metrics.get("altman_z"),
        "piotroski_f":       metrics.get("piotroski_f"),
        # PROFITABILITY
        "gross_margin":      metrics.get("gross_margin"),
        "operating_margin":  metrics.get("operating_margin"),
        "net_margin":        metrics.get("net_margin"),
        "ebitda_margin":     metrics.get("ebitda_margin"),
        "asset_turnover":    metrics.get("asset_turnover"),
        # MOMENTUM
        "return_12_1m":      prices.get("return_12_1m"),
        "return_6m":         prices.get("return_6m"),
        "return_3m":         prices.get("return_3m"),
        "return_1m":         prices.get("return_1m"),
        "ytd_return":        prices.get("ytd_return"),
        # LOW VOL
        "volatility_252d":   prices.get("volatility_252d"),
        "beta":              info.get("beta"),
        "max_drawdown_1y":   prices.get("max_drawdown_1y"),
        "sharpe_1y":         prices.get("sharpe_1y"),
        # EXTRA
        "dividend_yield":    info.get("dividend_yield"),
        "revenue_growth":    info.get("revenue_growth"),
        "earnings_growth":   info.get("earnings_growth"),
        "target_mean_price": info.get("target_mean_price"),
        "recommendation":    info.get("recommendation"),
        "analyst_upside":    metrics.get("analyst_upside"),
        "net_debt_ebitda":   metrics.get("net_debt_ebitda"),
        "shareholder_yield": metrics.get("shareholder_yield"),
        "graham_number":     metrics.get("graham_number"),
        "rule_of_40":        metrics.get("rule_of_40"),
        "revenue_cagr_3y":   metrics.get("revenue_cagr_3y"),
        "revenue_cagr_5y":   metrics.get("revenue_cagr_5y"),
        "sortino_1y":        prices.get("sortino_1y"),
        "net_margin":        metrics.get("net_margin"),
    }


def _normalize_by_sector(df):
    higher_is_better = [
        "roic", "roe", "roa", "interest_coverage", "current_ratio",
        "fcf_margin", "gross_margin", "operating_margin", "net_margin",
        "ebitda_margin", "asset_turnover", "earnings_yield", "fcf_yield",
        "return_12_1m", "return_6m", "return_3m", "return_1m", "ytd_return",
        "sharpe_1y", "piotroski_f", "altman_z",
    ]
    lower_is_better = [
        "pe_trailing", "pe_forward", "ev_ebitda", "ev_sales",
        "price_to_sales", "price_to_book", "p_fcf",
        "debt_to_equity", "volatility_252d", "beta", "max_drawdown_1y",
    ]

    for metric in higher_is_better + lower_is_better:
        if metric not in df.columns:
            continue
        col_pct = f"{metric}_pct"
        df[col_pct] = np.nan

        for sector in df["sector"].unique():
            mask = df["sector"] == sector
            sector_vals = df.loc[mask, metric].dropna()
            if len(sector_vals) < 2:
                df.loc[mask, col_pct] = 50.0
                continue
            for idx in df[mask].index:
                val = df.loc[idx, metric]
                if pd.isna(val):
                    continue
                pct = (sector_vals < val).sum() / len(sector_vals) * 100
                if metric in lower_is_better:
                    pct = 100 - pct
                df.loc[idx, col_pct] = round(pct, 1)

    return df


def _weighted_score(df, metric_weights):
    scores = pd.Series(np.nan, index=df.index)
    for idx in df.index:
        total_w = 0
        w_sum   = 0
        for metric, weight in metric_weights.items():
            col = f"{metric}_pct"
            if col in df.columns:
                val = df.loc[idx, col]
                if not pd.isna(val):
                    w_sum   += val * weight
                    total_w += weight
        if total_w > 0:
            scores[idx] = round(w_sum / total_w, 1)
    return scores


def _compute_pillar_scores(df):
    df["quality_score"]       = _weighted_score(df, {
        "roic": QUALITY_METRIC_WEIGHTS["roic"],
        "roe":  QUALITY_METRIC_WEIGHTS["roe"],
        "roa":  QUALITY_METRIC_WEIGHTS["roa"],
        "debt_to_equity":    QUALITY_METRIC_WEIGHTS["debt_to_equity"],
        "interest_coverage": QUALITY_METRIC_WEIGHTS["interest_coverage"],
        "current_ratio":     QUALITY_METRIC_WEIGHTS["current_ratio"],
        "fcf_margin":        QUALITY_METRIC_WEIGHTS["fcf_margin"],
    })
    df["value_score"]         = _weighted_score(df, {
        "pe_trailing":   VALUE_METRIC_WEIGHTS["pe_trailing"],
        "pe_forward":    VALUE_METRIC_WEIGHTS["pe_forward"],
        "ev_ebitda":     VALUE_METRIC_WEIGHTS["ev_ebitda"],
        "ev_sales":      VALUE_METRIC_WEIGHTS["ev_sales"],
        "p_fcf":         VALUE_METRIC_WEIGHTS["p_fcf"],
        "price_to_book": VALUE_METRIC_WEIGHTS["p_book"],
        "earnings_yield":VALUE_METRIC_WEIGHTS["earnings_yield"],
    })
    df["profitability_score"] = _weighted_score(df, {
        "gross_margin":     PROFITABILITY_METRIC_WEIGHTS["gross_margin"],
        "operating_margin": PROFITABILITY_METRIC_WEIGHTS["operating_margin"],
        "net_margin":       PROFITABILITY_METRIC_WEIGHTS["net_margin"],
        "fcf_margin":       PROFITABILITY_METRIC_WEIGHTS["fcf_margin"],
        "asset_turnover":   PROFITABILITY_METRIC_WEIGHTS["asset_turnover"],
    })
    df["momentum_score"]      = _weighted_score(df, {
        "return_12_1m": MOMENTUM_METRIC_WEIGHTS["return_12_1m"],
        "return_6m":    MOMENTUM_METRIC_WEIGHTS["return_6m"],
        "return_3m":    MOMENTUM_METRIC_WEIGHTS["return_3m"],
        "return_1m":    MOMENTUM_METRIC_WEIGHTS["return_1m"],
        "ytd_return":   MOMENTUM_METRIC_WEIGHTS["ytd_return"],
    })
    df["low_vol_score"]       = _weighted_score(df, {
        "volatility_252d": LOW_VOL_METRIC_WEIGHTS["volatility_252d"],
        "beta":            LOW_VOL_METRIC_WEIGHTS["beta"],
        "max_drawdown_1y": LOW_VOL_METRIC_WEIGHTS["max_drawdown_1y"],
        "sharpe_1y":       LOW_VOL_METRIC_WEIGHTS["sharpe_1y"],
    })
    return df


def _compute_final_score(df):
    df["final_score"] = np.nan
    for idx in df.index:
        sector  = df.loc[idx, "sector"]
        weights = FACTOR_WEIGHTS_BY_SECTOR.get(sector, FACTOR_WEIGHTS_DEFAULT)
        pillars = {
            "quality":       df.loc[idx, "quality_score"],
            "value":         df.loc[idx, "value_score"],
            "profitability": df.loc[idx, "profitability_score"],
            "momentum":      df.loc[idx, "momentum_score"],
            "low_vol":       df.loc[idx, "low_vol_score"],
        }
        total_w = 0
        w_sum   = 0
        for pillar, score in pillars.items():
            if not pd.isna(score):
                w = weights.get(pillar, 0)
                w_sum   += score * w
                total_w += w
        if total_w > 0:
            df.loc[idx, "final_score"] = round(w_sum / total_w, 1)
    return df


def get_signal_label(score):
    if score is None or pd.isna(score):
        return "N/A", "#888888"
    if score >= 75:
        return "FORTE BUY", "#7C9BFF"
    elif score >= 60:
        return "BUY", "#A9BCFF"
    elif score >= 45:
        return "NEUTRALE", "#E3A857"
    elif score >= 30:
        return "DEBOLE", "#FF9F43"
    else:
        return "EVITA", "#8C96A8"


def get_top_n(df, n=10, sector=None):
    if sector:
        df = df[df["sector"] == sector]
    return df.nlargest(n, "final_score")

# ══════════════════════════════════════════════════════════════
#  SCORE ASSOLUTO — Basato su soglie settoriali (no peer needed)
# ══════════════════════════════════════════════════════════════

# Soglie per settore: (eccellente, buono, medio, scarso)
# Ogni tupla = (100pts, 75pts, 50pts, 25pts) — sotto = 0pts
SECTOR_THRESHOLDS = {
    "Technology": {
        "roic":             (25, 15, 8, 3),
        "roe":              (30, 20, 12, 5),
        "roa":              (15, 8, 4, 1),
        "gross_margin":     (70, 55, 40, 25),
        "operating_margin": (30, 20, 12, 5),
        "net_margin":       (25, 15, 8, 3),
        "fcf_margin":       (25, 15, 8, 2),
        "revenue_growth":   (25, 15, 8, 2),
        "pe_trailing":      (15, 25, 35, 50),   # invertito: meno = meglio
        "pe_forward":       (12, 20, 30, 45),   # invertito
        "ev_ebitda":        (10, 18, 28, 40),   # invertito
        "p_fcf":            (12, 20, 35, 55),   # invertito
        "debt_to_equity":   (0.1, 0.4, 0.8, 1.5), # invertito
        "current_ratio":    (3, 2, 1.5, 1),
        "interest_coverage":(20, 10, 5, 2),
        "altman_z":         (4, 3, 2.5, 1.8),
        "piotroski_f":      (8, 6, 4, 2),
        "sharpe_1y":        (1.5, 1, 0.5, 0),
        "return_12m":       (30, 15, 5, -10),
        "fcf_yield":        (5, 3, 1.5, 0.5),
    },
    "Financials": {
        "roic":             (15, 10, 6, 2),
        "roe":              (18, 12, 8, 4),
        "roa":              (2, 1.2, 0.8, 0.3),
        "gross_margin":     (60, 45, 30, 15),
        "operating_margin": (35, 25, 15, 5),
        "net_margin":       (25, 15, 8, 3),
        "fcf_margin":       (20, 12, 6, 1),
        "revenue_growth":   (15, 8, 4, 0),
        "pe_trailing":      (8, 12, 18, 25),    # invertito
        "pe_forward":       (7, 10, 15, 22),    # invertito
        "ev_ebitda":        (6, 10, 15, 22),    # invertito
        "p_fcf":            (8, 15, 25, 40),    # invertito
        "debt_to_equity":   (2, 5, 8, 12),      # invertito (banche hanno D/E alto per natura)
        "current_ratio":    (1.2, 1.0, 0.9, 0.8),
        "interest_coverage":(5, 3, 2, 1.2),
        "altman_z":         (3, 2.5, 2, 1.5),
        "piotroski_f":      (7, 5, 3, 1),
        "sharpe_1y":        (1.2, 0.8, 0.4, 0),
        "return_12m":       (20, 10, 3, -8),
        "fcf_yield":        (6, 4, 2, 0.5),
    },
    "Healthcare": {
        "roic":             (20, 13, 7, 2),
        "roe":              (25, 15, 8, 3),
        "roa":              (12, 7, 3, 1),
        "gross_margin":     (75, 60, 45, 30),
        "operating_margin": (25, 15, 8, 2),
        "net_margin":       (20, 12, 6, 1),
        "fcf_margin":       (20, 12, 6, 1),
        "revenue_growth":   (15, 8, 4, 0),
        "pe_trailing":      (18, 28, 40, 60),   # invertito
        "pe_forward":       (15, 22, 35, 50),   # invertito
        "ev_ebitda":        (12, 20, 30, 45),   # invertito
        "p_fcf":            (15, 25, 40, 60),   # invertito
        "debt_to_equity":   (0.2, 0.5, 1, 2),  # invertito
        "current_ratio":    (2.5, 1.8, 1.3, 1),
        "interest_coverage":(15, 8, 4, 2),
        "altman_z":         (4, 3, 2.5, 1.8),
        "piotroski_f":      (7, 5, 3, 1),
        "sharpe_1y":        (1.3, 0.9, 0.4, 0),
        "return_12m":       (25, 12, 3, -8),
        "fcf_yield":        (4, 2.5, 1, 0.3),
    },
    "Energy": {
        "roic":             (15, 10, 5, 1),
        "roe":              (20, 12, 6, 2),
        "roa":              (10, 6, 3, 0.5),
        "gross_margin":     (50, 35, 22, 10),
        "operating_margin": (20, 13, 7, 2),
        "net_margin":       (15, 8, 4, 0),
        "fcf_margin":       (15, 8, 3, 0),
        "revenue_growth":   (15, 8, 2, -5),
        "pe_trailing":      (8, 12, 18, 28),    # invertito
        "pe_forward":       (7, 10, 15, 22),    # invertito
        "ev_ebitda":        (4, 7, 10, 15),     # invertito
        "p_fcf":            (6, 10, 18, 30),    # invertito
        "debt_to_equity":   (0.3, 0.6, 1.2, 2),# invertito
        "current_ratio":    (2, 1.5, 1.1, 0.9),
        "interest_coverage":(10, 5, 3, 1.5),
        "altman_z":         (3.5, 2.5, 2, 1.5),
        "piotroski_f":      (7, 5, 3, 1),
        "sharpe_1y":        (1.2, 0.7, 0.3, 0),
        "return_12m":       (25, 12, 3, -10),
        "fcf_yield":        (8, 5, 2.5, 0.5),
    },
    "Consumer Cyclical": {
        "roic":             (20, 13, 7, 2),
        "roe":              (25, 15, 8, 3),
        "roa":              (12, 7, 3, 0.5),
        "gross_margin":     (50, 38, 25, 12),
        "operating_margin": (18, 11, 6, 2),
        "net_margin":       (12, 7, 3, 0.5),
        "fcf_margin":       (12, 7, 3, 0),
        "revenue_growth":   (15, 8, 3, -2),
        "pe_trailing":      (12, 20, 30, 45),   # invertito
        "pe_forward":       (10, 17, 25, 38),   # invertito
        "ev_ebitda":        (8, 13, 20, 30),    # invertito
        "p_fcf":            (10, 18, 30, 50),   # invertito
        "debt_to_equity":   (0.3, 0.7, 1.3, 2.5),# invertito
        "current_ratio":    (2.5, 1.8, 1.3, 1),
        "interest_coverage":(12, 7, 4, 2),
        "altman_z":         (4, 3, 2.5, 1.8),
        "piotroski_f":      (7, 5, 3, 1),
        "sharpe_1y":        (1.3, 0.8, 0.3, 0),
        "return_12m":       (25, 12, 3, -8),
        "fcf_yield":        (5, 3, 1.5, 0.3),
    },
    "Consumer Defensive": {
        "roic":             (18, 12, 7, 2),
        "roe":              (25, 15, 10, 5),
        "roa":              (10, 6, 3, 1),
        "gross_margin":     (45, 35, 25, 15),
        "operating_margin": (18, 12, 7, 3),
        "net_margin":       (12, 8, 4, 1),
        "fcf_margin":       (12, 7, 3, 0),
        "revenue_growth":   (10, 5, 2, -1),
        "pe_trailing":      (15, 22, 30, 40),   # invertito
        "pe_forward":       (13, 18, 25, 35),   # invertito
        "ev_ebitda":        (10, 15, 22, 30),   # invertito
        "p_fcf":            (12, 20, 32, 50),   # invertito
        "debt_to_equity":   (0.3, 0.7, 1.2, 2),# invertito
        "current_ratio":    (2, 1.5, 1.1, 0.9),
        "interest_coverage":(12, 7, 4, 2),
        "altman_z":         (4, 3, 2.5, 1.8),
        "piotroski_f":      (7, 5, 3, 1),
        "sharpe_1y":        (1.2, 0.8, 0.4, 0),
        "return_12m":       (15, 8, 2, -5),
        "fcf_yield":        (4, 2.5, 1.5, 0.5),
    },
    "Industrials": {
        "roic":             (18, 12, 7, 2),
        "roe":              (22, 14, 8, 3),
        "roa":              (10, 6, 3, 0.5),
        "gross_margin":     (40, 30, 20, 10),
        "operating_margin": (18, 12, 7, 2),
        "net_margin":       (12, 7, 3, 0.5),
        "fcf_margin":       (10, 6, 2, 0),
        "revenue_growth":   (12, 6, 2, -2),
        "pe_trailing":      (13, 20, 28, 40),   # invertito
        "pe_forward":       (11, 17, 24, 35),   # invertito
        "ev_ebitda":        (9, 14, 20, 28),    # invertito
        "p_fcf":            (12, 20, 32, 50),   # invertito
        "debt_to_equity":   (0.3, 0.7, 1.3, 2.5),# invertito
        "current_ratio":    (2.5, 1.8, 1.3, 1),
        "interest_coverage":(12, 7, 4, 2),
        "altman_z":         (4, 3, 2.5, 1.8),
        "piotroski_f":      (7, 5, 3, 1),
        "sharpe_1y":        (1.2, 0.8, 0.3, 0),
        "return_12m":       (20, 10, 3, -8),
        "fcf_yield":        (5, 3, 1.5, 0.3),
    },
    "Utilities": {
        "roic":             (12, 8, 5, 2),
        "roe":              (14, 10, 6, 3),
        "roa":              (6, 4, 2, 0.5),
        "gross_margin":     (35, 25, 15, 5),
        "operating_margin": (22, 15, 10, 5),
        "net_margin":       (15, 10, 5, 1),
        "fcf_margin":       (10, 6, 2, -2),
        "revenue_growth":   (8, 4, 1, -2),
        "pe_trailing":      (12, 17, 22, 30),   # invertito
        "pe_forward":       (11, 15, 20, 27),   # invertito
        "ev_ebitda":        (8, 12, 16, 22),    # invertito
        "p_fcf":            (10, 16, 25, 38),   # invertito
        "debt_to_equity":   (0.8, 1.5, 2.5, 4),# invertito
        "current_ratio":    (1.5, 1.2, 0.9, 0.7),
        "interest_coverage":(5, 3.5, 2.5, 1.5),
        "altman_z":         (3, 2.5, 2, 1.5),
        "piotroski_f":      (6, 4, 2, 1),
        "sharpe_1y":        (1, 0.7, 0.3, 0),
        "return_12m":       (15, 8, 2, -5),
        "fcf_yield":        (4, 2.5, 1, 0),
    },
    "Real Estate": {
        "roic":             (10, 7, 4, 1),
        "roe":              (12, 8, 5, 2),
        "roa":              (5, 3, 1.5, 0.3),
        "gross_margin":     (55, 42, 30, 18),
        "operating_margin": (30, 22, 14, 6),
        "net_margin":       (20, 13, 7, 2),
        "fcf_margin":       (15, 8, 2, -5),
        "revenue_growth":   (10, 5, 2, -2),
        "pe_trailing":      (15, 22, 32, 50),   # invertito
        "pe_forward":       (12, 18, 28, 42),   # invertito
        "ev_ebitda":        (12, 18, 26, 36),   # invertito
        "p_fcf":            (12, 20, 32, 50),   # invertito
        "debt_to_equity":   (0.5, 1, 2, 3.5),  # invertito
        "current_ratio":    (2, 1.5, 1, 0.8),
        "interest_coverage":(4, 2.5, 1.8, 1.2),
        "altman_z":         (3, 2.5, 2, 1.5),
        "piotroski_f":      (6, 4, 2, 1),
        "sharpe_1y":        (1, 0.7, 0.3, 0),
        "return_12m":       (18, 8, 2, -8),
        "fcf_yield":        (5, 3, 1.5, 0),
    },
    "Communication Services": {
        "roic":             (22, 14, 7, 2),
        "roe":              (28, 18, 10, 4),
        "roa":              (12, 7, 3, 0.5),
        "gross_margin":     (60, 48, 35, 20),
        "operating_margin": (25, 16, 8, 2),
        "net_margin":       (20, 12, 5, 0),
        "fcf_margin":       (22, 14, 7, 1),
        "revenue_growth":   (20, 12, 5, 0),
        "pe_trailing":      (15, 25, 38, 55),   # invertito
        "pe_forward":       (12, 20, 32, 48),   # invertito
        "ev_ebitda":        (10, 18, 28, 42),   # invertito
        "p_fcf":            (12, 22, 35, 55),   # invertito
        "debt_to_equity":   (0.2, 0.5, 1, 2),  # invertito
        "current_ratio":    (2.5, 1.8, 1.3, 1),
        "interest_coverage":(15, 8, 4, 2),
        "altman_z":         (4, 3, 2.5, 1.8),
        "piotroski_f":      (7, 5, 3, 1),
        "sharpe_1y":        (1.3, 0.8, 0.3, 0),
        "return_12m":       (25, 12, 3, -8),
        "fcf_yield":        (4, 2.5, 1, 0.3),
    },
    "Basic Materials": {
        "roic":             (15, 10, 5, 1),
        "roe":              (18, 12, 6, 2),
        "roa":              (8, 5, 2, 0.3),
        "gross_margin":     (40, 28, 18, 8),
        "operating_margin": (18, 12, 6, 1),
        "net_margin":       (12, 7, 3, 0),
        "fcf_margin":       (12, 6, 2, -2),
        "revenue_growth":   (15, 7, 2, -5),
        "pe_trailing":      (8, 13, 20, 30),    # invertito
        "pe_forward":       (7, 11, 17, 25),    # invertito
        "ev_ebitda":        (5, 8, 12, 18),     # invertito
        "p_fcf":            (8, 14, 22, 35),    # invertito
        "debt_to_equity":   (0.3, 0.6, 1.2, 2),# invertito
        "current_ratio":    (2.5, 1.8, 1.3, 1),
        "interest_coverage":(10, 6, 3, 1.5),
        "altman_z":         (3.5, 2.5, 2, 1.5),
        "piotroski_f":      (7, 5, 3, 1),
        "sharpe_1y":        (1.2, 0.7, 0.3, 0),
        "return_12m":       (22, 10, 2, -10),
        "fcf_yield":        (7, 4, 2, 0.3),
    },
}

# Default per settori non mappati
SECTOR_THRESHOLDS["default"] = SECTOR_THRESHOLDS["Industrials"]

# Pesi per ogni metrica nel calcolo del punteggio assoluto
ABSOLUTE_METRIC_WEIGHTS = {
    "roic":             0.12,
    "roe":              0.06,
    "roa":              0.04,
    "gross_margin":     0.07,
    "operating_margin": 0.08,
    "net_margin":       0.06,
    "fcf_margin":       0.08,
    "revenue_growth":   0.06,
    "pe_trailing":      0.06,
    "pe_forward":       0.07,
    "ev_ebitda":        0.07,
    "p_fcf":            0.06,
    "debt_to_equity":   0.05,
    "current_ratio":    0.03,
    "interest_coverage":0.04,
    "altman_z":         0.04,
    "piotroski_f":      0.04,
    "sharpe_1y":        0.03,
    "return_12m":       0.02,
    "fcf_yield":        0.02,
}

# Metriche invertite (meno = meglio)
INVERTED_METRICS = {
    "pe_trailing", "pe_forward", "ev_ebitda", "p_fcf", "debt_to_equity"
}


def _score_metric_absolute(value, thresholds, inverted=False):
    """
    Converte un valore numerico in score 0-100
    basandosi sulle soglie settoriali.
    thresholds = (eccellente, buono, medio, scarso)
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None

    e, b, m, s = thresholds

    if not inverted:
        if value >= e:   return 100
        if value >= b:   return 75 + (value - b) / (e - b) * 25
        if value >= m:   return 50 + (value - m) / (b - m) * 25
        if value >= s:   return 25 + (value - s) / (m - s) * 25
        return max(0, 25 * value / s) if s != 0 else 0
    else:
        # Invertito: meno è meglio
        if value <= e:   return 100
        if value <= b:   return 75 + (b - value) / (b - e) * 25
        if value <= m:   return 50 + (m - value) / (m - b) * 25
        if value <= s:   return 25 + (s - value) / (s - m) * 25
        return max(0, 25 - (value - s) / s * 10) if s != 0 else 0


def compute_absolute_score(data: dict) -> dict:
    """
    Calcola lo score assoluto per un singolo titolo
    basandosi su soglie settoriali calibrate.
    Restituisce score per pilastro e score finale.
    """
    info    = data.get("info", {})
    metrics = data.get("metrics", {})
    prices  = data.get("prices", {})

    sector = info.get("sector", "default")
    thresholds = SECTOR_THRESHOLDS.get(sector, SECTOR_THRESHOLDS["default"])

    # Valori da usare
    values = {
        "roic":             metrics.get("roic"),
        "roe":              metrics.get("roe"),
        "roa":              metrics.get("roa"),
        "gross_margin":     metrics.get("gross_margin"),
        "operating_margin": metrics.get("operating_margin"),
        "net_margin":       metrics.get("net_margin"),
        "fcf_margin":       metrics.get("fcf_margin"),
        "revenue_growth":   (info.get("revenue_growth") or 0) * 100,
        "pe_trailing":      info.get("pe_trailing"),
        "pe_forward":       info.get("pe_forward"),
        "ev_ebitda":        info.get("ev_ebitda"),
        "p_fcf":            metrics.get("p_fcf"),
        "debt_to_equity":   metrics.get("debt_to_equity"),
        "current_ratio":    metrics.get("current_ratio"),
        "interest_coverage":metrics.get("interest_coverage"),
        "altman_z":         metrics.get("altman_z"),
        "piotroski_f":      metrics.get("piotroski_f"),
        "sharpe_1y":        prices.get("sharpe_1y"),
        "return_12m":       prices.get("return_12m"),
        "fcf_yield":        metrics.get("fcf_yield"),
    }

    # Calcola score per ogni metrica
    metric_scores = {}
    for metric, value in values.items():
        if metric not in thresholds:
            continue
        inverted = metric in INVERTED_METRICS
        score = _score_metric_absolute(value, thresholds[metric], inverted)
        metric_scores[metric] = score

    # Pilastri
    quality_metrics      = ["roic","roe","roa","debt_to_equity","interest_coverage","current_ratio","altman_z","piotroski_f"]
    value_metrics        = ["pe_trailing","pe_forward","ev_ebitda","p_fcf","fcf_yield"]
    profitability_metrics= ["gross_margin","operating_margin","net_margin","fcf_margin"]
    growth_metrics       = ["revenue_growth"]
    momentum_metrics     = ["sharpe_1y","return_12m"]

    def pillar_score(metric_list):
        scores = [metric_scores[m] for m in metric_list if m in metric_scores and metric_scores[m] is not None]
        weights_list = [ABSOLUTE_METRIC_WEIGHTS.get(m, 1) for m in metric_list if m in metric_scores and metric_scores[m] is not None]
        if not scores:
            return None
        total_w = sum(weights_list)
        return round(sum(s*w for s,w in zip(scores, weights_list)) / total_w, 1) if total_w > 0 else None

    quality_score       = pillar_score(quality_metrics)
    value_score         = pillar_score(value_metrics)
    profitability_score = pillar_score(profitability_metrics)
    growth_score        = pillar_score(growth_metrics)
    momentum_score      = pillar_score(momentum_metrics)

    # Score finale pesato
    pillar_weights = {
        "quality":       0.30,
        "value":         0.25,
        "profitability": 0.20,
        "growth":        0.15,
        "momentum":      0.10,
    }
    pillar_values = {
        "quality":       quality_score,
        "value":         value_score,
        "profitability": profitability_score,
        "growth":        growth_score,
        "momentum":      momentum_score,
    }

    total_w = 0
    weighted_sum = 0
    for pillar, score in pillar_values.items():
        if score is not None:
            w = pillar_weights[pillar]
            weighted_sum += score * w
            total_w += w

    final_score = round(weighted_sum / total_w, 1) if total_w > 0 else None

    return {
        "final_score":        final_score,
        "quality_score":      quality_score,
        "value_score":        value_score,
        "profitability_score":profitability_score,
        "growth_score":       growth_score,
        "momentum_score":     momentum_score,
        "metric_scores":      metric_scores,
        "sector":             sector,
    }