"""
NEXUS — strumenti per i ticker
- simbolo della valuta giusta (niente più "$" su titoli coreani, europei, giapponesi…)
- ricerca per NOME ("SK Hynix" → 000660.KS) quando il ticker scritto non esiste
- controllo di qualità e coerenza dei dati Yahoo, con indicatore di completezza
"""

import math
import re
from datetime import datetime

import streamlit as st
import yfinance as yf

SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "GBp": "GBp ", "GBX": "GBp ", "JPY": "¥", "CNY": "¥", "CHF": "CHF ",
           "CAD": "C$", "AUD": "A$", "NZD": "NZ$", "HKD": "HK$", "SGD": "S$", "KRW": "₩", "TWD": "NT$", "INR": "₹",
           "BRL": "R$", "MXN": "MX$", "SEK": "kr ", "NOK": "kr ", "DKK": "kr ", "PLN": "zł ", "ZAR": "R ", "ILS": "₪",
           "TRY": "₺", "ILA": "ILA "}

# borse che Yahoo identifica con un suffisso: servono per capire se l'utente ha scritto un ticker estero
EXCHANGE_NAMES = {"NMS": "Nasdaq", "NGM": "Nasdaq", "NCM": "Nasdaq", "NYQ": "NYSE", "ASE": "NYSE American", "PCX": "NYSE Arca",
                  "MIL": "Borsa Italiana", "GER": "Xetra", "FRA": "Francoforte", "PAR": "Euronext Parigi", "AMS": "Euronext Amsterdam",
                  "LSE": "Londra", "KSC": "Corea (KOSPI)", "KOE": "Corea (KOSDAQ)", "JPX": "Tokyo", "HKG": "Hong Kong",
                  "TAI": "Taiwan", "SHH": "Shanghai", "SHZ": "Shenzhen", "TOR": "Toronto", "ASX": "Australia", "EBS": "Svizzera",
                  "STO": "Stoccolma", "CPH": "Copenaghen", "OSL": "Oslo", "MCE": "Madrid", "BRU": "Bruxelles", "NSI": "India (NSE)"}


def cur_symbol(cur):
    if not cur:
        return "$"
    return SYMBOLS.get(cur, SYMBOLS.get(cur.upper(), cur + " "))


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════
#  RICERCA PER NOME
# ══════════════════════════════════════════════════════════════════
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def search(query, n=8):
    """Restituisce [(simbolo, nome, borsa, tipo)] cercando su Yahoo per nome o ticker."""
    q = (query or "").strip()
    if len(q) < 2:
        return []
    try:
        res = yf.Search(q, max_results=n)
        quotes = getattr(res, "quotes", None) or []
    except Exception:
        return []
    out = []
    for r in quotes:
        sym = r.get("symbol")
        if not sym:
            continue
        typ = (r.get("quoteType") or "").upper()
        if typ not in ("EQUITY", "ETF", "MUTUALFUND", "INDEX", ""):
            continue
        name = r.get("shortname") or r.get("longname") or sym
        exch = r.get("exchange") or ""
        out.append((sym, name, EXCHANGE_NAMES.get(exch, exch), typ or "EQUITY"))
    return out


def looks_like_name(q):
    """'sk hynix', 'ferrari', 'micron technology' → è un nome, non un ticker."""
    q = (q or "").strip()
    return " " in q or (len(q) > 6 and not re.search(r"[.\-=^0-9]", q))


# ══════════════════════════════════════════════════════════════════
#  QUALITÀ E COERENZA DEI DATI
# ══════════════════════════════════════════════════════════════════
FIELDS = [  # (sezione, chiave, peso) — cosa serve a NEXUS per un'analisi completa
    ("info", "current_price", 3), ("info", "market_cap", 2), ("info", "sector", 1), ("info", "pe_trailing", 1),
    ("info", "pe_forward", 1), ("info", "ev_ebitda", 1), ("info", "gross_margin", 1), ("info", "operating_margin", 1),
    ("info", "profit_margin", 1), ("info", "return_on_equity", 1), ("info", "revenue_growth", 1), ("info", "free_cashflow", 1),
    ("info", "beta", 1), ("info", "target_mean_price", 1), ("info", "total_debt", 1), ("info", "total_cash", 1),
    ("financials", "revenue_annual", 2), ("financials", "net_income_annual", 2), ("financials", "operating_cf_annual", 2),
    ("financials", "total_assets_annual", 1), ("financials", "total_equity_annual", 1), ("financials", "revenue_quarterly", 1),
    ("prices", "closes", 3),
]


def _has(v):
    if v is None:
        return False
    if isinstance(v, (list, tuple, dict)):
        return len(v) > 0
    if isinstance(v, str):
        return v not in ("", "N/A")
    return _f(v) is not None


def data_quality(data):
    """Ritorna dict(score 0-100, missing=[...], issues=[(livello, testo)])."""
    info = data.get("info") or {}
    fin = data.get("financials") or {}
    px = data.get("prices") or {}
    secs = {"info": info, "financials": fin, "prices": px}
    tot = got = 0
    missing = []
    for sec, k, w in FIELDS:
        tot += w
        if _has(secs[sec].get(k)):
            got += w
        else:
            missing.append(k)
    score = round(100 * got / tot)
    issues = []

    gm, om, pm = _f(info.get("gross_margin")), _f(info.get("operating_margin")), _f(info.get("profit_margin"))
    if gm is not None and om is not None and om > gm + 0.005:
        issues.append(("warn", f"Margine operativo ({om*100:.1f}%) maggiore del margine lordo ({gm*100:.1f}%): "
                               "impossibile contabilmente. Yahoo ha un errore nel bilancio; il DCF lo ricalcola da utile lordo − spese."))
    em = _f(info.get("ebitda_margin"))
    if em is not None and gm is not None and em > gm + 0.02 and not (om is not None and om > gm):
        issues.append(("info", "EBITDA margin superiore al margine lordo: possibile se gli ammortamenti stanno nel costo del venduto "
                               "(tipico di semiconduttori e industria pesante). Non è un errore."))
    dy = _f(info.get("dividend_yield"))
    if dy is not None and dy > 0.25:
        issues.append(("info", f"Dividend yield riportato come {dy:.2f}: Yahoo lo dà già in percentuale (= {dy:.2f}%), non in decimale. "
                               "NEXUS lo converte."))
    price, prev = _f(info.get("current_price")), _f(info.get("previous_close"))
    last_close = (px.get("closes") or [None])[-1]
    if price and last_close and abs(price / last_close - 1) > 0.15:
        issues.append(("warn", f"Prezzo corrente ({price:,.2f}) e ultima chiusura dello storico ({last_close:,.2f}) differiscono "
                               f"del {abs(price/last_close-1)*100:.0f}%: possibile split o dato non aggiornato."))
    cur, fcur = info.get("currency"), info.get("financial_currency")
    if cur and fcur and cur != fcur:
        issues.append(("info", f"Prezzo in {cur}, bilanci in {fcur} (tipico di ADR e titoli quotati all'estero): i multipli di Yahoo "
                               "possono essere incoerenti; il DCF converte al cambio corrente."))
    if cur in ("GBp", "GBX", "ILA"):
        issues.append(("info", "Prezzo quotato in pence (GBp): 100 GBp = 1 £. Attenzione ai confronti con i bilanci in sterline."))
    dates = fin.get("dates_annual") or []
    if dates:
        try:
            last = datetime.strptime(dates[0][:10], "%Y-%m-%d")
            age = (datetime.now() - last).days
            if age > 500:
                issues.append(("warn", f"Ultimo bilancio annuale del {last.strftime('%d/%m/%Y')}: dati vecchi di oltre un anno."))
        except Exception:
            pass
    pe, eps = _f(info.get("pe_trailing")), _f(info.get("earnings_per_share"))
    if pe and eps and price and abs(price / eps / pe - 1) > 0.3:
        issues.append(("info", f"P/E di Yahoo ({pe:.1f}) diverso da prezzo / EPS ({price/eps:.1f}): EPS in valuta diversa "
                               "o aggiornamento non allineato."))
    mc, sh = _f(info.get("market_cap")), _f(info.get("shares_outstanding"))
    if mc and sh and price and abs(mc / (sh * price) - 1) > 0.25:
        issues.append(("info", "Capitalizzazione non coerente con azioni × prezzo (più classi di azioni o valuta diversa)."))
    rev = fin.get("revenue_annual") or []
    if len(rev) >= 2 and rev[0] and rev[1] and (rev[0] / rev[1] > 4 or rev[0] / rev[1] < 0.25):
        issues.append(("warn", "Ricavi annuali con variazione anomala (>4× o <¼): verifica acquisizioni, scorpori o errori di scala."))
    n_years = len(rev)
    if 0 < n_years < 4:
        issues.append(("info", f"Solo {n_years} anni di bilancio disponibili: trend e indicatori pluriennali meno affidabili."))
    if len(px.get("closes") or []) < 252:
        issues.append(("warn", "Meno di un anno di prezzi: rischio, momentum e previsioni sono poco affidabili."))
    return dict(score=score, missing=missing, issues=issues)


def quality_badge(q):
    s = q["score"]
    col = "#7C9BFF" if s >= 85 else "#E3A857" if s >= 65 else "#8C96A8"
    lbl = "Dati completi" if s >= 85 else "Dati parziali" if s >= 65 else "Dati scarsi"
    nw = sum(1 for lv, _ in q["issues"] if lv == "warn")
    extra = f" · {nw} avvis{'o' if nw == 1 else 'i'}" if nw else ""
    return (f"<span style='display:inline-flex;align-items:center;gap:6px;background:rgba(15,23,42,0.6);border:1px solid {col}55;"
            f"color:{col};border-radius:999px;padding:3px 10px;font-size:0.72rem;font-weight:600;white-space:nowrap'>"
            f"<span style='width:7px;height:7px;border-radius:50%;background:{col};display:inline-block'></span>"
            f"{lbl} {s}%{extra}</span>")


def render_quality_details(q):
    if not q["issues"] and not q["missing"]:
        st.caption("Tutti i dati principali sono presenti e coerenti.")
        return
    for lv, txt in q["issues"]:
        (st.warning if lv == "warn" else st.info)(txt)
    if q["missing"]:
        nomi = {"pe_forward": "P/E forward", "ev_ebitda": "EV/EBITDA", "target_mean_price": "target analisti", "beta": "beta",
                "free_cashflow": "free cash flow", "revenue_quarterly": "ricavi trimestrali", "total_debt": "debito",
                "total_cash": "cassa", "pe_trailing": "P/E", "return_on_equity": "ROE", "revenue_growth": "crescita ricavi",
                "gross_margin": "margine lordo", "operating_margin": "margine operativo", "profit_margin": "margine netto",
                "market_cap": "capitalizzazione", "sector": "settore", "current_price": "prezzo",
                "revenue_annual": "ricavi annuali", "net_income_annual": "utile annuale", "operating_cf_annual": "cash flow operativo",
                "total_assets_annual": "attivo", "total_equity_annual": "patrimonio netto", "closes": "storico prezzi"}
        st.caption("Mancano: " + ", ".join(nomi.get(m, m) for m in q["missing"]))


def fix_dividend_yield(info):
    """Yahoo (versioni recenti) dà dividendYield già in percentuale (0.45 = 0,45%). Normalizza in decimale."""
    dy = _f(info.get("dividend_yield"))
    rate, price = _f(info.get("dividend_rate")), _f(info.get("current_price"))
    if dy is None:
        return info
    if rate and price:
        implied = rate / price
        if dy > 0 and abs(dy / 100 - implied) < abs(dy - implied):
            info["dividend_yield"] = dy / 100
    elif dy > 0.25:
        info["dividend_yield"] = dy / 100
    return info


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def currency_of(ticker):
    """Valuta di quotazione di un ticker (per i moduli che non ricevono già i dati)."""
    try:
        c = yf.Ticker(ticker).fast_info["currency"]
        if c:
            return c
    except Exception:
        pass
    try:
        return (yf.Ticker(ticker).info or {}).get("currency") or "USD"
    except Exception:
        return "USD"
