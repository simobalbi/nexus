"""Impostazioni di esempio di NEXUS. Al primo avvio, se config/settings.py non esiste, viene copiato da qui."""
# ============================================================
#  NEXUS — Configurazione Globale
# ============================================================

# --- UNIVERSO TITOLI DEFAULT ---
DEFAULT_UNIVERSE = [
    # US Tech
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AVGO", "ORCL",
    "ADBE", "CRM", "PANW", "AMD", "QCOM", "TXN", "INTC",
    # US Finance
    "JPM", "BAC", "GS", "MS", "V", "MA", "SPGI", "BLK",
    # US Other
    "WMT", "MNST", "UNH", "JNJ", "PG", "XOM", "CVX",
    # Europa
    "ASML", "SAP",
    # Italia
    "ENI.MI", "ISP.MI", "UCG.MI", "RACE.MI", "LDO.MI", "FBK.MI",
]

# Il tuo portafoglio personale (ticker: peso %)
MY_PORTFOLIO = {
    # Esempio: sostituisci con i tuoi titoli e pesi (il file vero, config/settings.py, non va mai pubblicato)
    "AAPL": 0.25,
    "MSFT": 0.25,
    "SWDA.MI": 0.50,
}

# --- PARAMETRI DCF ---
DCF = {
    "years_projection": 10,
    "terminal_growth_rate": 0.025,
    "margin_of_safety": 0.20,
    "wacc_by_sector": {
        "Technology":             0.10,
        "Communication Services": 0.09,
        "Consumer Cyclical":      0.09,
        "Consumer Defensive":     0.08,
        "Healthcare":             0.09,
        "Financials":             0.08,
        "Industrials":            0.09,
        "Energy":                 0.10,
        "Utilities":              0.07,
        "Real Estate":            0.08,
        "Basic Materials":        0.09,
        "default":                0.09,
    },
}

# --- PESI FATTORI (livello 1) ---
FACTOR_WEIGHTS_DEFAULT = {
    "quality":       0.30,
    "value":         0.25,
    "profitability": 0.20,
    "momentum":      0.15,
    "low_vol":       0.10,
}

FACTOR_WEIGHTS_BY_SECTOR = {
    "Technology": {
        "quality":       0.25,
        "value":         0.15,
        "profitability": 0.30,
        "momentum":      0.20,
        "low_vol":       0.10,
    },
    "Financials": {
        "quality":       0.30,
        "value":         0.35,
        "profitability": 0.15,
        "momentum":      0.10,
        "low_vol":       0.10,
    },
    "Healthcare": {
        "quality":       0.40,
        "value":         0.15,
        "profitability": 0.25,
        "momentum":      0.15,
        "low_vol":       0.05,
    },
    "Energy": {
        "quality":       0.25,
        "value":         0.35,
        "profitability": 0.20,
        "momentum":      0.15,
        "low_vol":       0.05,
    },
    "Utilities": {
        "quality":       0.25,
        "value":         0.30,
        "profitability": 0.15,
        "momentum":      0.05,
        "low_vol":       0.25,
    },
    "Real Estate": {
        "quality":       0.25,
        "value":         0.35,
        "profitability": 0.15,
        "momentum":      0.10,
        "low_vol":       0.15,
    },
    "Industrials": {
        "quality":       0.30,
        "value":         0.28,
        "profitability": 0.20,
        "momentum":      0.12,
        "low_vol":       0.10,
    },
}

# --- PESI METRICHE DENTRO OGNI FATTORE ---

QUALITY_METRIC_WEIGHTS = {
    "roic":              0.28,
    "roe":               0.18,
    "roa":               0.10,
    "debt_to_equity":    0.18,
    "interest_coverage": 0.12,
    "current_ratio":     0.07,
    "fcf_margin":        0.07,
}

VALUE_METRIC_WEIGHTS = {
    "pe_trailing":   0.18,
    "pe_forward":    0.18,
    "ev_ebitda":     0.20,
    "ev_sales":      0.10,
    "p_fcf":         0.15,
    "p_book":        0.10,
    "earnings_yield":0.09,
}

PROFITABILITY_METRIC_WEIGHTS = {
    "gross_margin":     0.20,
    "operating_margin": 0.25,
    "net_margin":       0.20,
    "fcf_margin":       0.20,
    "asset_turnover":   0.15,
}

MOMENTUM_METRIC_WEIGHTS = {
    "return_12_1m": 0.35,
    "return_6m":    0.25,
    "return_3m":    0.20,
    "return_1m":    0.10,
    "ytd_return":   0.10,
}

LOW_VOL_METRIC_WEIGHTS = {
    "volatility_252d": 0.35,
    "beta":            0.25,
    "max_drawdown_1y": 0.25,
    "sharpe_1y":       0.15,
}

# --- CACHE ---
CACHE_DIR = "dataengine/cache"
CACHE_EXPIRY_HOURS = 24

# --- UI ---
APP_NAME    = "NEXUS"
APP_SUBTITLE = "Professional Equity Research Platform"
ACCENT_COLOR   = "#00D4FF"
POSITIVE_COLOR = "#10B981"
NEGATIVE_COLOR = "#EF4444"
WARNING_COLOR  = "#F59E0B"