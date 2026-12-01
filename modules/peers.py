"""
NEXUS — peer automatici
Trova i concorrenti di un titolo usando la classificazione di Yahoo (industria → principali società),
con ripiego sul settore e, se Yahoo non risponde, su una piccola mappa di industrie comuni.
"""

import pandas as pd
import streamlit as st
import yfinance as yf

FALLBACK = {
    "Semiconductors": ["NVDA", "AVGO", "AMD", "QCOM", "TXN", "INTC", "MU", "ADI"],
    "Semiconductor Equipment & Materials": ["ASML", "AMAT", "LRCX", "KLAC", "TER", "ENTG"],
    "Software - Infrastructure": ["MSFT", "ORCL", "PANW", "CRWD", "SNPS", "FTNT"],
    "Software - Application": ["CRM", "SAP", "INTU", "ADBE", "NOW", "UBER"],
    "Consumer Electronics": ["AAPL", "SONY", "GRMN", "LOGI"],
    "Internet Content & Information": ["GOOGL", "META", "BIDU", "PINS", "SNAP"],
    "Internet Retail": ["AMZN", "BABA", "PDD", "MELI", "EBAY", "JD"],
    "Auto Manufacturers": ["TSLA", "TM", "RACE", "GM", "F", "STLA"],
    "Banks - Diversified": ["JPM", "BAC", "WFC", "C", "HSBC"],
    "Drug Manufacturers - General": ["LLY", "JNJ", "NVO", "ABBV", "MRK", "PFE", "AZN"],
    "Oil & Gas Integrated": ["XOM", "CVX", "SHEL", "TTE", "BP", "E"],
    "Credit Services": ["V", "MA", "AXP", "PYPL", "COF"],
    "Aerospace & Defense": ["RTX", "BA", "LMT", "GE", "NOC", "GD"],
    "Beverages - Non-Alcoholic": ["KO", "PEP", "MNST", "KDP"],
    "Discount Stores": ["WMT", "COST", "TGT", "DG"],
    "Luxury Goods": ["MC.PA", "RMS.PA", "CFR.SW", "KER.PA", "MONC.MI"],
}


def _syms(df):
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    if "symbol" in df.columns:
        return [str(s) for s in df["symbol"]]
    return [str(s) for s in df.index]


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def auto_peers(ticker, n=6):
    """Restituisce (lista di ticker, fonte)."""
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}
    ind_key, sec_key, ind = info.get("industryKey"), info.get("sectorKey"), info.get("industry")
    me = ticker.upper()
    out, src = [], ""
    if ind_key:
        try:
            out = [s for s in _syms(yf.Industry(ind_key).top_companies) if s.upper() != me]
            src = f"principali società dell'industria «{ind or ind_key}» (Yahoo)"
        except Exception:
            out = []
    if len(out) < 3 and ind in FALLBACK:
        out = [s for s in FALLBACK[ind] if s.upper() != me]
        src = f"industria «{ind}»"
    if len(out) < 3 and sec_key:
        try:
            out = [s for s in _syms(yf.Sector(sec_key).top_companies) if s.upper() != me]
            src = f"principali società del settore «{info.get('sector') or sec_key}» (Yahoo)"
        except Exception:
            pass
    return out[:n], src
