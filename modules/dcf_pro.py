"""
NEXUS — DCF Pro
Valutazione intrinseca guidata dai driver (stile Damodaran) + Monte Carlo correlato.

Modello (FCFF, 10 anni + terminale):
  Ricavi_t     = Ricavi_TTM * Π(1 + g_t)
                 g_1, g_2 = consenso analisti (fallback: storico)
                 anni 3-10: l'extra-crescita decade con persistenza φ e converge a g_T entro l'anno 10
  Margine_t    = margine attuale → margine obiettivo in 5 anni (normalizzato se l'azienda è ciclica)
  NOPAT_t      = EBIT_t * (1 - tax_t)       tax: effettiva → marginale (25%) in 10 anni
  Reinvest_t   = ΔRicavi_t / (Sales-to-Capital)
  FCFF_t       = NOPAT_t - Reinvest_t       (le SBC sono già un costo nell'EBIT GAAP: nessun add-back)
  Terminale    = NOPAT_11 * (1 - g_T / ROIC_T) / (WACC - g_T)
  Sconto       = convenzione di metà anno
  Equity       = EV - debito + cassa - minoranze ; per azione = Equity / azioni (da market cap)

WACC: risk-free (10Y USA) + beta corretto (Blume) × ERP; costo del debito da interessi/debito.
Monte Carlo: 5.000 scenari su 7 driver correlati (copula gaussiana).
"""

import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf

# ── PARAMETRI ─────────────────────────────────────────────────────
ERP          = 0.045      # equity risk premium (implicito S&P 500, area Damodaran)
MARGINAL_TAX = 0.25       # aliquota marginale USA (federale + statale)
YEARS        = 10
N_SIM        = 5000
SEED         = 7
CONV_YEARS   = 5          # anni per far convergere il margine all'obiettivo
HALF_LIFE    = 2.5        # anni in cui lo scarto prezzo-valore si dimezza (mean reversion della mispricing)
LAMBDA       = math.log(2) / HALF_LIFE
# Rendimento dei titoli di Stato a 10 anni per valuta del bilancio (dati di fine ottobre 2026,
# fonti: banche centrali e OCSE via thetrading.tools). USD/HKD usano il Treasury in tempo reale (^TNX).
RF_DATE = "ottobre 2026"
RF_BY_CCY = {
    "EUR": (0.0336, "Bund tedesco"), "GBP": (0.0537, "Gilt UK"), "JPY": (0.0291, "JGB Giappone"),
    "CHF": (0.0059, "Confederazione svizzera"), "CAD": (0.0378, "Canada"), "AUD": (0.0528, "Australia"),
    "KRW": (0.0445, "Corea del Sud"), "SEK": (0.0319, "Svezia"), "NOK": (0.0441, "Norvegia"),
    "DKK": (0.0301, "Danimarca"), "MXN": (0.0935, "Messico"),
}
USD_LIKE = {"USD", "HKD", "AED", "SAR"}
MESI_IT = ["gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"]

SECTOR_MARGIN = {         # margine operativo "maturo" tipico, usato solo se l'azienda è in perdita
    "Technology": 0.22, "Communication Services": 0.18, "Healthcare": 0.15,
    "Consumer Cyclical": 0.10, "Consumer Defensive": 0.09, "Industrials": 0.12,
    "Energy": 0.12, "Basic Materials": 0.12, "Utilities": 0.18, "Real Estate": 0.30,
}
FINANCIAL_SECTORS = {"Financial Services", "Financials"}

C = dict(card="#0A0F1A", card2="#0B101C", border="#131B2C", text="#E2E8F0", muted="#94A3B8",
         dim="#64748B", accent="#6384FF", green="#7C9BFF", red="#8C96A8", amber="#E3A857",
         violet="#9DB2FF")

SCEN = [  # (nome, percentile, colore)
    ("Bear estremo",  5, "#6B7689"),
    ("Bear",         15, "#8C96A8"),
    ("Bear moderato",30, "#FF9F43"),
    ("Base",         50, "#E3A857"),
    ("Bull moderato",70, "#A9BCFF"),
    ("Bull",         85, "#7C9BFF"),
    ("Bull estremo", 95, "#5E80F0"),
]


# ══════════════════════════════════════════════════════════════════
#  UTILITY
# ══════════════════════════════════════════════════════════════════
def _f(x, default=None):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _row(df, names):
    """Serie (vecchio → recente) della prima riga trovata tra i nomi possibili."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    for n in names:
        if n in df.index:
            s = df.loc[n]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[0]
            s = pd.to_numeric(s, errors="coerce").dropna()
            if len(s):
                try:
                    s.index = pd.to_datetime(s.index)
                except Exception:
                    pass
                return s.sort_index()
    return None


def _ttm(qdf, names):
    s = _row(qdf, names) if not isinstance(names, pd.Series) else names
    if s is None or len(s) < 4:
        return None
    return float(s.iloc[-4:].sum())


def _ebit(df):
    """EBIT con controllo di coerenza: se Yahoo riporta un utile operativo superiore all'utile lordo
    (errore noto, es. MU), lo ricalcola come utile lordo − spese operative."""
    oi = _row(df, ["Operating Income", "EBIT"])
    if oi is None:
        return None
    gp = _row(df, ["Gross Profit"])
    opex = _row(df, ["Operating Expense"])
    if opex is None:
        sga, rnd = _row(df, ["Selling General And Administration"]), _row(df, ["Research And Development"])
        if sga is not None:
            opex = sga.add(rnd, fill_value=0) if rnd is not None else sga
    if gp is None or opex is None:
        return oi
    oi = oi.copy()
    for d in oi.index:
        if d in gp.index and d in opex.index and oi[d] > gp[d] + 1:
            oi[d] = gp[d] - opex[d]
    return oi


def _last(s):
    return float(s.iloc[-1]) if s is not None and len(s) else None


def _cur_symbol(cur):
    try:
        from modules.ticker_tools import cur_symbol
        return cur_symbol(cur or "USD")
    except Exception:
        return {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "CHF": "CHF ", "CAD": "C$",
                "HKD": "HK$", "KRW": "₩", "DKK": "kr ", "SEK": "kr "}.get(cur or "USD", (cur or "") + " ")


def _it(x, d=2):
    """Numero in formato italiano."""
    if x is None or not math.isfinite(x):
        return "—"
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _pct(x, d=1, sign=False):
    if x is None or not math.isfinite(x):
        return "—"
    s = _it(x * 100, d) + "%"
    return ("+" + s) if sign and x > 0 else s


def _big(x, sym):
    if x is None or not math.isfinite(x):
        return "—"
    a = abs(x)
    if a >= 1e12:
        return f"{sym}{_it(x/1e12, 2)} T"
    if a >= 1e9:
        return f"{sym}{_it(x/1e9, 1)} mld"
    if a >= 1e6:
        return f"{sym}{_it(x/1e6, 0)} mln"
    return f"{sym}{_it(x, 0)}"


def _hex_rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a})"


def _grad(t):
    """Colore su scala ardesia → ambra → blu, t in [0,1]."""
    stops = [(0.0, (110, 120, 140)), (0.5, (227, 168, 87)), (1.0, (99, 132, 255))]
    t = min(max(t, 0.0), 1.0)
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
        if t <= t1:
            w = (t - t0) / (t1 - t0)
            return tuple(int(c0[i] + (c1[i] - c0[i]) * w) for i in range(3))
    return stops[-1][1]


# ══════════════════════════════════════════════════════════════════
#  DATI
# ══════════════════════════════════════════════════════════════════
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_raw(ticker):
    t = yf.Ticker(ticker)

    def g(attr):
        try:
            v = getattr(t, attr)
            return v if isinstance(v, pd.DataFrame) else None
        except Exception:
            return None

    try:
        info = dict(t.info or {})
    except Exception:
        info = {}
    raw = dict(info=info,
               inc=g("income_stmt"), qinc=g("quarterly_income_stmt"),
               cf=g("cashflow"), qcf=g("quarterly_cashflow"),
               bs=g("balance_sheet"), qbs=g("quarterly_balance_sheet"),
               rev_est=g("revenue_estimate"))
    # risk-free 10Y USA
    rf = None
    try:
        h = yf.Ticker("^TNX").history(period="1mo")["Close"].dropna()
        if len(h):
            rf = float(h.iloc[-1]) / 100
    except Exception:
        pass
    us_rf = rf if rf and 0.005 < rf < 0.12 else 0.042
    # risk-free nella valuta del BILANCIO (i flussi di cassa sono in quella valuta)
    fcur0 = (info.get("financialCurrency") or info.get("currency") or "USD")
    fcur0 = "GBP" if fcur0 in ("GBp", "GBX") else fcur0
    if fcur0 in USD_LIKE:
        raw["rf"], raw["rf_src"], raw["rf_flag"] = us_rf, "Treasury USA 10 anni", None
    elif fcur0 in RF_BY_CCY:
        v, src = RF_BY_CCY[fcur0]
        raw["rf"], raw["rf_src"], raw["rf_flag"] = v, f"{src} 10 anni", None
    else:
        raw["rf"], raw["rf_src"] = us_rf, "Treasury USA 10 anni"
        raw["rf_flag"] = (f"Bilancio in {fcur0}: tasso privo di rischio locale non in tabella, usato il Treasury USA. "
                          f"Se l'inflazione di quel paese è molto diversa da quella USA, il fair value è meno affidabile.")
    try:
        ph = t.history(period="2y")["Close"].dropna()
        ph.index = pd.to_datetime(ph.index).tz_localize(None) if getattr(ph.index, "tz", None) else pd.to_datetime(ph.index)
        raw["price_hist"] = ph
    except Exception:
        raw["price_hist"] = None
    # cambio se il bilancio è in una valuta diversa dal prezzo (es. ADR)
    cur, fcur = info.get("currency") or "USD", info.get("financialCurrency") or info.get("currency") or "USD"
    fx = 1.0
    if cur != fcur:
        try:
            h = yf.Ticker(f"{fcur}{cur}=X").history(period="5d")["Close"].dropna()
            if len(h):
                fx = float(h.iloc[-1])
        except Exception:
            fx = None
    raw["fx"] = fx
    return raw


def build_fundamentals(raw):
    info = raw.get("info") or {}
    inc, qinc, cf, qcf, bs, qbs = (raw.get(k) for k in ("inc", "qinc", "cf", "qcf", "bs", "qbs"))
    f = dict(flags=[])

    f["name"] = info.get("shortName") or info.get("longName") or ""
    f["sector"] = info.get("sector") or ""
    f["industry"] = info.get("industry") or ""
    f["currency"] = info.get("currency") or "USD"
    f["fin_currency"] = info.get("financialCurrency") or f["currency"]
    f["sym"] = _cur_symbol(f["currency"])
    f["fsym"] = _cur_symbol(f["fin_currency"])
    fx = raw.get("fx")
    if fx is None:
        f["flags"].append(("red", f"Cambio {f['fin_currency']}/{f['currency']} non disponibile: valori non convertiti."))
        fx = 1.0
    elif f["currency"] != f["fin_currency"]:
        f["flags"].append(("info", f"Bilancio in {f['fin_currency']}, prezzo in {f['currency']}: convertito al cambio {_it(fx, 4)}."))
    f["fx"] = fx

    price = _f(info.get("currentPrice")) or _f(info.get("regularMarketPrice")) or _f(info.get("previousClose"))
    f["price"] = price
    mcap = _f(info.get("marketCap"))
    shares = (mcap / price) if (mcap and price) else (_f(info.get("impliedSharesOutstanding")) or _f(info.get("sharesOutstanding")))
    f["shares"] = shares
    f["mcap"] = mcap if mcap else ((shares or 0) * (price or 0))
    f["target"] = _f(info.get("targetMeanPrice"))
    f["rf"] = raw.get("rf", 0.042)
    f["rf_src"] = raw.get("rf_src", "Treasury USA 10 anni")
    if raw.get("rf_flag"):
        f["flags"].append(("amber", raw["rf_flag"]))
    elif f["rf_src"] != "Treasury USA 10 anni":
        f["flags"].append(("info", f"Bilancio in {f['fin_currency']}: tasso privo di rischio = {f['rf_src']} "
                                   f"({_pct(f['rf'], 2)}, {RF_DATE}), coerente con la valuta dei flussi di cassa."))
    f["price_hist"] = raw.get("price_hist")

    # ── conto economico storico
    rev_a = _row(inc, ["Total Revenue", "Operating Revenue"])
    ebit_a = _ebit(inc)
    f["rev_hist"] = rev_a
    f["ebit_hist"] = ebit_a

    R0 = _ttm(qinc, ["Total Revenue", "Operating Revenue"]) or _last(rev_a)
    E0 = _ttm(qinc, _ebit(qinc)) if _ebit(qinc) is not None else None
    if E0 is None:
        E0 = _last(ebit_a)
    if not R0 or R0 <= 0:
        f["R0"], f["EBIT0"] = R0, E0
        f["error"] = "Ricavi non disponibili: impossibile costruire il DCF."
        return f
    # ammortamento delle attività immateriali acquisite (marchi, brevetti, clienti comprati con le acquisizioni):
    # è un costo contabile di un acquisto già pagato, non un costo operativo che si ripete. Lo togliamo dai margini (EBITA).
    AM_N = ["Amortization Of Intangibles Income Statement", "Amortization Of Intangibles"]
    am_a = _row(inc, AM_N)
    if am_a is None:
        am_a = _row(cf, ["Amortization Of Intangibles"])
    am0 = _ttm(qinc, AM_N) or _ttm(qcf, ["Amortization Of Intangibles"]) or _last(am_a)
    f["amort0"] = abs(am0) if am0 else 0.0
    if E0 is not None and f["amort0"] and f["amort0"] < 0.5 * R0:
        E0 = E0 + f["amort0"]
        if ebit_a is not None and am_a is not None:
            j = ebit_a.index.intersection(am_a.index)
            ebit_a = ebit_a.copy()
            ebit_a.loc[j] = ebit_a.loc[j] + am_a.loc[j].abs()
        if f["amort0"] / R0 > 0.02:
            f["flags"].append(("info", f"Margini calcolati prima dell'ammortamento delle acquisizioni ({_pct(f['amort0'] / R0, 1)} dei ricavi): "
                                       "è un costo contabile di acquisti già fatti, non si ripete come i costi operativi."))
    f["R0"], f["EBIT0"] = R0, E0
    f["m0"] = (E0 / R0) if E0 is not None else None

    # date per il grafico
    q_rev = _row(qinc, ["Total Revenue", "Operating Revenue"])
    if q_rev is not None and len(q_rev) >= 4:
        f["t0"] = pd.Timestamp(q_rev.index[-1])
    elif rev_a is not None:
        f["t0"] = pd.Timestamp(rev_a.index[-1])
    else:
        f["t0"] = pd.Timestamp.today().normalize()

    # margini storici
    hist_m = []
    if rev_a is not None and ebit_a is not None:
        j = rev_a.index.intersection(ebit_a.index)
        hist_m = [float(ebit_a[d] / rev_a[d]) for d in j if rev_a[d] > 0]
    f["hist_margins"] = hist_m

    # tasse effettive
    tax_s = _row(inc, ["Tax Provision", "Income Tax Expense"])
    pre_s = _row(inc, ["Pretax Income"])
    eff = []
    if tax_s is not None and pre_s is not None:
        for d in tax_s.index.intersection(pre_s.index):
            if pre_s[d] > 0:
                eff.append(tax_s[d] / pre_s[d])
    f["tax_eff"] = float(np.clip(np.median(eff), 0.05, 0.35)) if eff else 0.21

    # flussi
    da_s = _row(cf, ["Depreciation And Amortization", "Depreciation Amortization Depletion", "Reconciled Depreciation"])
    capex_s = _row(cf, ["Capital Expenditure", "Purchase Of PPE"])
    cwc_s = _row(cf, ["Change In Working Capital"])
    sbc_s = _row(cf, ["Stock Based Compensation"])
    fcf_s = _row(cf, ["Free Cash Flow"])
    f["da_pct"] = None
    da0 = _ttm(qcf, ["Depreciation And Amortization", "Depreciation Amortization Depletion", "Reconciled Depreciation"]) or _last(da_s)
    if da0:
        f["da_pct"] = da0 / R0
    sbc0 = _ttm(qcf, ["Stock Based Compensation"]) or _last(sbc_s)
    f["sbc_pct"] = (sbc0 / R0) if sbc0 else None
    f["fcf_hist"] = fcf_s

    # reinvestimento storico e sales-to-capital
    reinv = {}
    if capex_s is not None and da_s is not None:
        for d in capex_s.index.intersection(da_s.index):
            w = float(cwc_s[d]) if (cwc_s is not None and d in cwc_s.index) else 0.0
            am_d = float(abs(am_a[d])) if (am_a is not None and d in am_a.index) else 0.0
            reinv[d] = abs(float(capex_s[d])) - (float(da_s[d]) - am_d) - w
    f["reinv_hist"] = pd.Series(reinv).sort_index() if reinv else None

    s2c = None
    if rev_a is not None and len(rev_a) >= 2 and reinv:
        d_rev = rev_a.diff().dropna()
        common = [d for d in d_rev.index if d in reinv][-3:]
        if common:
            num = sum(d_rev[d] for d in common)
            den = sum(reinv[d] for d in common)
            if num > 0 and den > 0:
                s2c = num / den
    ic = _last(_row(bs, ["Invested Capital"]))
    gw = _last(_row(bs, ["Goodwill And Other Intangible Assets"])) or (
        (_last(_row(bs, ["Goodwill"])) or 0.0) + (_last(_row(bs, ["Other Intangible Assets"])) or 0.0))
    ic_t = (ic - gw) if (ic and gw and ic - gw > 0.05 * ic) else ic
    # la crescita futura richiede impianti e capitale circolante, non nuovo avviamento: si usa il capitale "tangibile"
    if s2c is None and ic_t and ic_t > 0:
        s2c = R0 / ic_t
    f["s2c_raw"] = s2c
    if s2c and ic_t and ic_t > 0:
        s2c = max(s2c, R0 / ic_t)      # la crescita marginale non costa più del capitale medio attuale
    f["s2c"] = float(np.clip(s2c, 0.4, 6.0)) if s2c else 1.5
    if s2c is None:
        f["flags"].append(("amber", "Sales-to-capital non stimabile dai dati: usato 1,5 (valore medio di mercato)."))

    # ROIC attuale
    f["ic"] = ic
    f["roic0"] = (E0 * (1 - f["tax_eff"]) / ic) if (E0 and ic and ic > 0) else None

    # stato patrimoniale
    debt = _last(_row(bs, ["Total Debt"])) or _f(info.get("totalDebt")) or 0.0
    cash = _last(_row(bs, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])) \
        or _f(info.get("totalCash")) or 0.0
    mino = _last(_row(bs, ["Minority Interest"])) or 0.0
    f["debt"], f["cash"], f["minority"] = float(debt), float(cash), float(mino)
    f["interest"] = abs(_ttm(qinc, ["Interest Expense", "Interest Expense Non Operating"]) or
                        _last(_row(inc, ["Interest Expense", "Interest Expense Non Operating"])) or 0.0)

    # crescita storica
    f["cagr3"] = None
    if rev_a is not None and len(rev_a) >= 4 and rev_a.iloc[-4] > 0:
        f["cagr3"] = (rev_a.iloc[-1] / rev_a.iloc[-4]) ** (1 / 3) - 1
    elif rev_a is not None and len(rev_a) >= 2 and rev_a.iloc[0] > 0:
        n = len(rev_a) - 1
        f["cagr3"] = (rev_a.iloc[-1] / rev_a.iloc[0]) ** (1 / n) - 1

    # consenso analisti sui ricavi
    f["g_cons1"] = f["g_cons2"] = f["cons_disp"] = None
    f["n_analysts"] = None
    re = raw.get("rev_est")
    if isinstance(re, pd.DataFrame) and not re.empty:
        try:
            if "0y" in re.index and "growth" in re.columns:
                f["g_cons1"] = _f(re.loc["0y", "growth"])
                if "low" in re.columns and "high" in re.columns and _f(re.loc["0y", "avg"]):
                    f["cons_disp"] = (_f(re.loc["0y", "high"], 0) - _f(re.loc["0y", "low"], 0)) / _f(re.loc["0y", "avg"])
                if "numberOfAnalysts" in re.columns:
                    f["n_analysts"] = _f(re.loc["0y", "numberOfAnalysts"])
            if "+1y" in re.index and "growth" in re.columns:
                f["g_cons2"] = _f(re.loc["+1y", "growth"])
        except Exception:
            pass

    f["beta_raw"] = _f(info.get("beta"))
    f["is_financial"] = f["sector"] in FINANCIAL_SECTORS
    return f


def compute_wacc(f):
    rf = f["rf"]
    b_raw = f["beta_raw"] if f["beta_raw"] is not None else 1.0
    b_adj = float(np.clip(0.67 * np.clip(b_raw, 0.2, 3.0) + 0.33, 0.6, 2.2))
    ke = rf + b_adj * ERP
    debt = f["debt"] or 0.0
    if debt > 0 and f["interest"] > 0:
        kd = float(np.clip(f["interest"] / debt, rf + 0.005, rf + 0.06))
        kd_src = "interessi / debito"
    else:
        kd = rf + 0.015
        kd_src = "risk-free + 1,5%"
    E = (f["mcap"] or 0.0) / (f["fx"] or 1.0)     # in valuta di bilancio
    D = debt
    we = E / (E + D) if (E + D) > 0 else 1.0
    wacc_raw = we * ke + (1 - we) * kd * (1 - MARGINAL_TAX)
    wacc = float(np.clip(wacc_raw, 0.06, 0.15))
    f["kd"] = kd
    f["wacc_mature"] = we * (rf + ERP) + (1 - we) * kd * (1 - MARGINAL_TAX)
    return dict(rf=rf, beta_raw=b_raw, beta=b_adj, erp=ERP, ke=ke, kd=kd, kd_src=kd_src, wacc_mature=f["wacc_mature"],
                we=we, wd=1 - we, wacc=wacc, wacc_raw=wacc_raw)


def default_assumptions(f, w):
    flags = []
    # crescita anni 1-2
    hist_g = f["cagr3"]
    if f["g_cons1"] is not None:
        g1 = f["g_cons1"]
        src = f"consenso analisti ({int(f['n_analysts'])} analisti)" if f.get("n_analysts") else "consenso analisti"
    else:
        g1 = hist_g if hist_g is not None else 0.05
        src = "storico 3 anni (consenso non disponibile)"
        flags.append(("amber", "Stime degli analisti sui ricavi non disponibili: crescita iniziale dallo storico."))
    g2 = f["g_cons2"] if f["g_cons2"] is not None else g1 * 0.8
    g1 = float(np.clip(g1, -0.4, 1.0))
    g2 = float(np.clip(g2, -0.4, 1.0))

    # margine obiettivo
    m0 = f["m0"] if f["m0"] is not None else 0.0
    hm = f["hist_margins"] + [m0]
    med = float(np.median(hm)) if hm else m0
    cyc = False
    if len(hm) >= 3:
        mu_abs = np.mean(np.abs(hm))
        cyc = (np.std(hm) / mu_abs > 0.45 if mu_abs > 0 else False) or (med > 0 and m0 > 1.4 * med) or min(hm) < 0 < m0
    if m0 <= 0:
        mt = max(med, SECTOR_MARGIN.get(f["sector"], 0.12) * 0.8)
        flags.append(("red", "Azienda in perdita operativa: il margine obiettivo è un'ipotesi di settore, la valutazione è molto incerta."))
    elif cyc:
        mt = 0.5 * m0 + 0.5 * med
        flags.append(("amber", f"Margini ciclici (attuale {_pct(m0)}, mediana storica {_pct(med)}): "
                               f"il modello li normalizza verso la media del ciclo ({_pct(mt)})."))
    else:
        mt = 0.8 * m0 + 0.2 * med
    mt = float(np.clip(mt, -0.2, 0.7))

    wacc = w["wacc"]
    # crescita perpetua: 2,5% (inflazione + crescita reale di lungo periodo), mai sopra il risk-free della valuta
    gT = float(min(0.025, max(f["rf"] - 0.005, 0.005)))
    if gT < 0.025:
        flags.append(("info", f"Crescita perpetua ridotta a {_pct(gT, 1)}: non può superare il tasso privo di rischio "
                              f"della valuta del bilancio ({_pct(f['rf'], 2)})."))
    roic0 = f["roic0"]
    if roic0 is not None and roic0 > wacc:
        roicT = wacc + 0.5 * (min(roic0, 0.40) - wacc)
    else:
        roicT = wacc
    a = dict(g1=g1, g2=g2, phi=0.80, mt=mt, s2c=f["s2c"], wacc=wacc, gT=gT, roicT=float(roicT))
    return a, dict(g_src=src, m_med=med, cyclical=cyc, flags=flags)


# ══════════════════════════════════════════════════════════════════
#  MODELLO (vettorizzato)
# ══════════════════════════════════════════════════════════════════
def run_model(f, g1, g2, phi, mt, s2c, wacc, gT, roicT):
    g1, g2, phi, mt, s2c, wacc, gT, roicT = (np.atleast_1d(np.asarray(x, dtype=float))
                                              for x in (g1, g2, phi, mt, s2c, wacc, gT, roicT))
    n = max(len(x) for x in (g1, g2, phi, mt, s2c, wacc, gT, roicT))
    b = lambda x: np.broadcast_to(x, (n,)).astype(float)
    g1, g2, phi, mt, s2c, wacc, gT, roicT = map(b, (g1, g2, phi, mt, s2c, wacc, gT, roicT))
    gT = np.minimum(gT, wacc - 0.01)
    roicT = np.maximum(roicT, wacc * 0.999)
    s2c = np.maximum(s2c, 0.1)

    t = np.arange(1, YEARS + 1)
    g = np.empty((n, YEARS))
    g[:, 0], g[:, 1] = g1, g2
    for k in range(2, YEARS):
        yr = k + 1
        fade = 1.0 if yr <= 5 else (YEARS - yr) / 5.0
        g[:, k] = gT + (g2 - gT) * phi ** (yr - 2) * fade

    R0 = f["R0"]
    rev = R0 * np.cumprod(1 + g, axis=1)
    m0 = f["m0"] if f["m0"] is not None else 0.0
    w = np.minimum(t / CONV_YEARS, 1.0)
    marg = m0 + (mt[:, None] - m0) * w[None, :]
    ebit = rev * marg
    tax = f["tax_eff"] + (MARGINAL_TAX - f["tax_eff"]) * t / YEARS
    nopat = ebit - np.maximum(ebit, 0) * tax[None, :]
    prev = np.concatenate([np.full((n, 1), R0), rev[:, :-1]], axis=1)
    # il capitale si investe prima che arrivino i ricavi: reinvestimento = media della crescita di quest'anno e del prossimo
    d_rev = rev - prev
    d_next = np.concatenate([d_rev[:, 1:], (rev[:, -1] * gT)[:, None]], axis=1)
    reinv = 0.5 * (d_rev + d_next) / s2c[:, None]
    fcff = nopat - reinv
    # WACC: anni 1-5 quello attuale, anni 6-10 converge a metà strada verso un'azienda matura (beta 1)
    waccT = wacc + 0.5 * (f["wacc_mature"] - wacc)
    conv = np.clip((t - 5) / 5.0, 0, 1)
    w_path = wacc[:, None] + (waccT - wacc)[:, None] * conv[None, :]
    gT = np.minimum(gT, waccT - 0.01)
    roicT = np.maximum(roicT, waccT * 0.999)
    cum = np.cumprod(1 + w_path, axis=1)
    prev_cum = np.concatenate([np.ones((n, 1)), cum[:, :-1]], axis=1)
    df = 1.0 / (prev_cum * (1 + w_path) ** 0.5)          # convenzione di metà anno
    pv = fcff * df

    nopat_T = rev[:, -1] * (1 + gT) * mt * (1 - MARGINAL_TAX)
    fcff_T = nopat_T * (1 - gT / roicT)
    tv = fcff_T / (waccT - gT)
    pv_tv = tv / cum[:, -1]
    ev = pv.sum(axis=1) + pv_tv
    eq = ev - f["debt"] + f["cash"] - f["minority"]
    fv = eq * f["fx"] / f["shares"]
    da_pct = f["da_pct"] or 0.05
    ebitda_10 = ebit[:, -1] + rev[:, -1] * da_pct
    with np.errstate(divide="ignore", invalid="ignore"):
        exit_mult = np.where(ebitda_10 > 0, tv / ebitda_10, np.nan)
        tv_share = np.where(ev > 0, pv_tv / ev, np.nan)
    cagr = (rev[:, -1] / R0) ** (1 / YEARS) - 1

    # valore intrinseco per azione alla fine di ogni anno N (0 = oggi):
    # EV_N = valore in N dei flussi successivi + terminale; la cassa generata fino a N resta all'azienda
    # (o finanzia riacquisti), al netto degli interessi sul debito.
    cum0 = np.concatenate([np.ones((n, 1)), cum], axis=1)
    suff = np.concatenate([np.cumsum(pv[:, ::-1], axis=1)[:, ::-1], np.zeros((n, 1))], axis=1)
    ev_path = cum0 * (suff + pv_tv[:, None])
    cash_acc = np.concatenate([np.zeros((n, 1)), np.cumsum(fcff, axis=1)], axis=1)
    interest = f["debt"] * f.get("kd", 0.05) * (1 - MARGINAL_TAX) * np.arange(0, YEARS + 1)[None, :]
    eq_path = ev_path - f["debt"] + f["cash"] - f["minority"] + cash_acc - interest
    val = eq_path * f["fx"] / f["shares"]
    return dict(fv=fv, val=val, ev=ev, eq=eq, rev=rev, g=g, marg=marg, ebit=ebit, nopat=nopat, reinv=reinv,
                fcff=fcff, df=df, pv=pv, tv=tv, pv_tv=pv_tv, tv_share=tv_share, exit_mult=exit_mult,
                cagr=cagr, tax=tax, gT=gT, waccT=waccT)


DRIVERS = ["g", "phi", "mt", "s2c", "wacc", "gT", "roic"]
CORR = np.array([
    # g    phi   mt    s2c   wacc  gT    roic
    [1.0, 0.30, 0.40, 0.00, 0.00, 0.00, 0.20],
    [0.30, 1.0, 0.20, 0.00, 0.00, 0.00, 0.10],
    [0.40, 0.20, 1.0, 0.00, 0.00, 0.00, 0.35],
    [0.00, 0.00, 0.00, 1.0, 0.00, 0.00, 0.00],
    [0.00, 0.00, 0.00, 0.00, 1.0, 0.50, 0.00],
    [0.00, 0.00, 0.00, 0.00, 0.50, 1.0, 0.00],
    [0.20, 0.10, 0.35, 0.00, 0.00, 0.00, 1.0],
])


def sample_drivers(f, a, cyclical, n=N_SIM, seed=SEED):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, len(DRIVERS))) @ np.linalg.cholesky(CORR).T
    zg, zp, zm, zs, zw, zt, zr = z.T

    sd_g = max(0.04, 0.30 * abs(a["g1"]), (f.get("cons_disp") or 0) / 2)
    g1 = a["g1"] + sd_g * zg
    sd_g2 = max(0.03, 0.35 * abs(a["g2"]), 0.5 * sd_g)
    g2 = a["g2"] + sd_g2 * zg
    phi = np.clip(a["phi"] + 0.08 * zp, 0.50, 0.95)
    sd_m = max(0.025, (0.25 if cyclical else 0.15) * abs(a["mt"]))
    mt = np.clip(a["mt"] + sd_m * zm, -0.3, 0.75)
    s2c = a["s2c"] * np.exp(0.25 * zs)
    wacc = np.clip(a["wacc"] + 0.0075 * zw, 0.05, 0.17)
    gT = np.clip(a["gT"] + 0.005 * zt, 0.005, 0.04)
    gT = np.minimum(gT, wacc - 0.015)
    spread = max(a["roicT"] - a["wacc"], 0.0)
    roicT = wacc + np.maximum(spread * (1 + 0.5 * zr), 0.0)
    return dict(g1=g1, g2=g2, phi=phi, mt=mt, s2c=s2c, wacc=wacc, gT=gT, roicT=roicT)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def simulate(ticker, a_tuple):
    raw = load_raw(ticker)
    f = build_fundamentals(raw)
    a = dict(zip(["g1", "g2", "phi", "mt", "s2c", "wacc", "gT", "roicT"], a_tuple))
    _, meta = default_assumptions(f, compute_wacc(f))
    return _simulate_core(f, a, meta["cyclical"])


HORIZONS = [0, 1, 3, 5, 10]


def _horizon_block(vals, d, mc):
    """Percentili, rango e 7 scenari rappresentativi per un vettore di valori (un orizzonte)."""
    ok = np.isfinite(vals)
    pct = {p: float(np.nanpercentile(vals[ok], p)) for p in (1, 5, 10, 15, 25, 30, 50, 70, 75, 85, 90, 95, 99)}
    Z = np.column_stack([(d[k] - np.mean(d[k])) / (np.std(d[k]) + 1e-12) for k in ("g1", "phi", "mt", "s2c", "wacc", "gT")])
    rank = np.argsort(np.argsort(np.where(ok, vals, -np.inf))) / max(len(vals) - 1, 1) * 100
    named = []
    for name, p, col in SCEN:
        band = np.where(ok & (np.abs(rank - p) <= 1.5))[0]
        if not len(band):
            band = np.array([int(np.nanargmin(np.abs(np.where(ok, vals, np.inf) - pct[p])))])
        centre = Z[band].mean(axis=0)
        i = int(band[np.argmin(((Z[band] - centre) ** 2).sum(axis=1))])
        named.append(dict(name=name, p=p, color=col, idx=i, fv=float(vals[i]),
                          g1=float(d["g1"][i]), cagr=float(mc["cagr"][i]), mt=float(d["mt"][i]),
                          wacc=float(d["wacc"][i]), gT=float(d["gT"][i]), s2c=float(d["s2c"][i])))
    return dict(fv=vals, rank=rank, pct=pct, named=named)


def _simulate_core(f, a, cyclical):
    base = run_model(f, **a)
    d = sample_drivers(f, a, cyclical)
    mc = run_model(f, **d)
    # prezzo atteso: parte dal prezzo di mercato di oggi e converge al valore intrinseco
    # (lo scarto prezzo-valore si dimezza ogni HALF_LIFE anni)
    gap = f["price"] - mc["val"][:, 0]
    H = {0: _horizon_block(mc["val"][:, 0], d, mc)}
    for h in HORIZONS[1:]:
        H[h] = _horizon_block(np.maximum(mc["val"][:, h] + gap * math.exp(-LAMBDA * h), 0.0), d, mc)
    fv, rank, pct, named = H[0]["fv"], H[0]["rank"], H[0]["pct"], H[0]["named"]
    base1 = {}
    for key, v in base.items():
        if key == "tax":
            base1[key] = v                      # già per anno, non per scenario
        elif isinstance(v, np.ndarray) and v.ndim >= 1:
            base1[key] = v[0]
        else:
            base1[key] = v
    return dict(base=base1,
                fv=fv, rank=rank, pct=pct, drivers=d, rev=mc["rev"], fcff=mc["fcff"], cagr=mc["cagr"],
                tv_share=mc["tv_share"], named=named, val=mc["val"], H=H, gap=gap)


def reverse_dcf(f, a):
    price = f["price"]
    out = {}
    # 1) crescita implicita (spostamento parallelo di g1 e g2)
    s = np.linspace(-0.6, 1.2, 721)
    r = run_model(f, a["g1"] + s, a["g2"] + s, a["phi"], a["mt"], a["s2c"], a["wacc"], a["gT"], a["roicT"])
    out["growth"] = _crossing(s, r["fv"], price, r["cagr"])
    out["growth_monotone"] = "up" if r["fv"][-1] > r["fv"][0] else "down"
    # 2) margine implicito
    m = np.linspace(-0.3, 0.85, 461)
    r2 = run_model(f, a["g1"], a["g2"], a["phi"], m, a["s2c"], a["wacc"], a["gT"], a["roicT"])
    out["margin"] = _crossing(m, r2["fv"], price, m)
    # 3) WACC implicito
    w = np.linspace(0.04, 0.20, 321)
    r3 = run_model(f, a["g1"], a["g2"], a["phi"], a["mt"], a["s2c"], w, a["gT"], np.maximum(a["roicT"], w))
    out["wacc"] = _crossing(w, r3["fv"], price, w)
    return out


def _crossing(x, y, target, report):
    diff = y - target
    idx = np.where(np.sign(diff[:-1]) * np.sign(diff[1:]) <= 0)[0]
    if not len(idx):
        return None
    j = idx[np.argmin(np.abs(x[idx]))] if len(idx) > 1 else idx[0]
    y0, y1 = diff[j], diff[j + 1]
    w = 0.0 if y1 == y0 else -y0 / (y1 - y0)
    return float(report[j] + (report[j + 1] - report[j]) * w)


def tornado(f, a, d):
    base = float(run_model(f, **a)["fv"][0])
    items = [
        ("Crescita ricavi (anni 1-2)", ("g1", "g2"), lambda v: _pct(v)),
        ("Persistenza crescita", ("phi",), lambda v: _it(v, 2)),
        ("Margine operativo obiettivo", ("mt",), lambda v: _pct(v)),
        ("Sales-to-capital", ("s2c",), lambda v: _it(v, 2)),
        ("WACC", ("wacc",), lambda v: _pct(v)),
        ("Crescita terminale", ("gT",), lambda v: _pct(v)),
        ("ROIC terminale", ("roicT",), lambda v: _pct(v)),
    ]
    rows = []
    for label, keys, fmtf in items:
        vals = {}
        for side, p in (("lo", 10), ("hi", 90)):
            aa = dict(a)
            for k in keys:
                aa[k] = float(np.percentile(d[k], p))
            vals[side] = (float(run_model(f, **aa)["fv"][0]), aa[keys[0]])
        rows.append(dict(label=label, lo=vals["lo"][0], hi=vals["hi"][0],
                         lo_v=fmtf(vals["lo"][1]), hi_v=fmtf(vals["hi"][1]),
                         span=abs(vals["hi"][0] - vals["lo"][0])))
    rows.sort(key=lambda r: r["span"])
    return base, rows


def sensitivity(f, a):
    ws = [a["wacc"] + x for x in (-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02)]
    gs = [0.015, 0.02, 0.025, 0.03, 0.035]
    Z = np.full((len(gs), len(ws)), np.nan)
    for i, gt in enumerate(gs):
        for j, w in enumerate(ws):
            if w - gt < 0.01:
                continue
            Z[i, j] = float(run_model(f, a["g1"], a["g2"], a["phi"], a["mt"], a["s2c"], w, gt,
                                      max(a["roicT"], w))["fv"][0])
    return ws, gs, Z


# ══════════════════════════════════════════════════════════════════
#  GRAFICI
# ══════════════════════════════════════════════════════════════════
def _layout(fig, h, title=None, legend=False):
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, sans-serif", color=C["muted"], size=12),
        margin=dict(l=10, r=10, t=56 if title else 16, b=10),
        title=dict(text=title, font=dict(size=15, color=C["text"]), x=0.01, y=0.97) if title else None,
        hoverlabel=dict(bgcolor="#0A0F1A", bordercolor=C["border"], font=dict(color=C["text"], size=12)),
        showlegend=legend,
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.07)", zeroline=False, linecolor=C["border"],
                     tickfont=dict(color=C["muted"]))
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.07)", zeroline=False, tickfont=dict(color=C["muted"]), automargin=True)
    fig.update_xaxes(automargin=True)
    return fig


def chart_paths(f, sim, metric, scale, unit_label):
    """Ventaglio di scenari Monte Carlo (linee colorate per fair value) + 7 scenari nominati."""
    sym = f["fsym"]
    t0 = f["t0"]
    xs = [t0 + pd.DateOffset(years=k) for k in range(0, YEARS + 1)]
    data = sim["rev"] if metric == "rev" else sim["fcff"]
    start = f["R0"] if metric == "rev" else None

    # storico
    if metric == "rev":
        hist = f["rev_hist"]
        hx = list(hist.index) if hist is not None else []
        hy = list(hist.values) if hist is not None else []
        hx, hy = hx + [t0], hy + [f["R0"]]
    else:
        hx, hy = [], []
        e, r = f["ebit_hist"], f["reinv_hist"]
        if e is not None and r is not None:
            for d in e.index:
                near = [x for x in r.index if abs((x - d).days) < 40]
                if near:
                    hx.append(d)
                    hy.append(float(e[d]) * (1 - f["tax_eff"]) - float(r[near[0]]))
        r_last = float(r.iloc[-1]) if (r is not None and len(r)) else 0.0
        start = (f["EBIT0"] or 0) * (1 - f["tax_eff"]) - r_last      # FCFF TTM (reinvestimento dell'ultimo anno)
        if hx and hx[-1] != t0:
            hx.append(t0); hy.append(start)

    fig = go.Figure()
    rank = sim["rank"]
    ok = np.isfinite(sim["fv"])
    rng = np.random.default_rng(1)
    pool = np.where(ok)[0]
    pick = rng.choice(pool, size=min(450, len(pool)), replace=False)
    nb = 18
    for b in range(nb):
        lo, hi = b * 100 / nb, (b + 1) * 100 / nb
        ids = [i for i in pick if lo <= rank[i] < hi or (b == nb - 1 and rank[i] == 100)]
        if not ids:
            continue
        X, Y = [], []
        for i in ids:
            X += xs + [None]
            Y += [start / scale] + list(data[i] / scale) + [None]
        r_, g_, b_ = _grad((lo + hi) / 200)
        fig.add_trace(go.Scatter(x=X, y=Y, mode="lines", line=dict(width=1, color=f"rgba({r_},{g_},{b_},0.28)"),
                                 hoverinfo="skip", showlegend=False))
    # storico
    if hx:
        fig.add_trace(go.Scatter(x=hx, y=[v / scale for v in hy], mode="lines+markers",
                                 line=dict(width=3, color=C["text"]), marker=dict(size=7, color=C["text"]),
                                 name="Storico", hovertemplate="%{x|%Y}: " + sym + "%{y:,.2f}" + unit_label + "<extra>Storico</extra>"))
    # scenari nominati
    ends = []
    for s in sim["named"]:
        y = [start / scale] + list(data[s["idx"]] / scale)
        fig.add_trace(go.Scatter(x=xs, y=y, mode="lines", line=dict(width=3 if s["name"] == "Base" else 2.2, color=s["color"]),
                                 name=s["name"],
                                 hovertemplate="%{x|%Y}: " + sym + "%{y:,.2f}" + unit_label + f"<extra>{s['name']}</extra>"))
        ends.append((y[-1], s))
    # etichette a destra, distanziate
    ends.sort(key=lambda e: e[0])
    allv = np.concatenate([data[pick].ravel() / scale, np.array(hy) / scale if hy else np.array([])])
    lo_y, hi_y = np.nanpercentile(allv, 1), np.nanpercentile(allv, 99)
    if hy:
        lo_y, hi_y = min(lo_y, min(hy) / scale), max(hi_y, max(hy) / scale)
    span = (hi_y - lo_y) or 1
    min_gap = span * 0.065
    placed = []
    for yv, s in ends:
        yl = yv if not placed else max(yv, placed[-1] + min_gap)
        placed.append(yl)
        fig.add_annotation(x=xs[-1], y=yl, xanchor="left", yanchor="middle", showarrow=False, xshift=8,
                           text=f"<b style='color:{s['color']}'>{s['name']}</b> <span style='color:{C['muted']}'>"
                                f"{f['sym']}{_it(s['fv'], 0)}</span>", font=dict(size=11))
    # colorbar (fair value per azione)
    fig.add_trace(go.Scatter(x=[xs[0]], y=[start / scale], mode="markers", hoverinfo="skip", showlegend=False,
                             marker=dict(size=0.1, color=[sim["pct"][5]], cmin=sim["pct"][5], cmax=sim["pct"][95],
                                         colorscale=[[0, "#8C96A8"], [0.5, "#E3A857"], [1, "#7C9BFF"]],
                                         colorbar=dict(title=dict(text="Fair value", font=dict(size=11, color=C["muted"])),
                                                       thickness=10, len=0.8, x=1.0, xanchor="left", xpad=14,
                                                       tickfont=dict(size=10, color=C["muted"]),
                                                       tickprefix=f["sym"]))))
    fig.add_vline(x=t0, line=dict(color=C["dim"], width=1, dash="dot"))
    fig.add_annotation(x=t0, y=1.0, yref="paper", text="OGGI", showarrow=False, yanchor="bottom",
                       font=dict(size=10, color=C["muted"]))
    pad = span * 0.12
    fig.update_yaxes(range=[lo_y - pad, hi_y + pad], side="left", tickprefix=sym, ticksuffix=unit_label, automargin=True)
    x_start = (hx[0] if hx else xs[0]) - pd.DateOffset(months=3)
    fig.update_xaxes(range=[x_start, xs[-1] + pd.DateOffset(months=34)])
    _layout(fig, 520)
    fig.update_layout(margin=dict(l=10, r=90, t=24, b=10))
    return fig



def _hz_date(h):
    return pd.Timestamp.today().normalize() + pd.DateOffset(years=h)


def _hz_name(h):
    if h == 0:
        return "oggi"
    return f"al {_hz_date(h).strftime('%d/%m/%Y')}"


def chart_value_paths(f, sim, h):
    """Prezzo atteso mese per mese da oggi a 10 anni: ogni scenario parte dal prezzo di mercato attuale
    e converge verso il proprio valore intrinseco."""
    sym = f["sym"]
    P0 = f["price"]
    blk = sim["H"][h]
    val, gap = sim["val"], sim["gap"]
    today = pd.Timestamp.today().normalize()
    months = np.arange(0, YEARS * 12 + 1)
    tau = months / 12.0
    xs = [today + pd.DateOffset(months=int(m)) for m in months]
    i0 = np.minimum(np.floor(tau).astype(int), YEARS - 1)
    w = tau - i0
    decay = np.exp(-LAMBDA * tau)

    def path(rows):
        V = val[rows][:, i0] * (1 - w) + val[rows][:, i0 + 1] * w
        return np.maximum(V + gap[rows][:, None] * decay[None, :], 0.0)

    fig = go.Figure()
    rank = blk["rank"]
    ok = np.isfinite(val).all(axis=1)
    pool = np.where(ok)[0]
    pick = np.random.default_rng(1).choice(pool, size=min(450, len(pool)), replace=False)
    P_pick = path(pick)
    nb = 18
    for b in range(nb):
        lo, hi = b * 100 / nb, (b + 1) * 100 / nb
        sel = [j for j, i in enumerate(pick) if lo <= rank[i] < hi or (b == nb - 1 and rank[i] == 100)]
        if not sel:
            continue
        X, Y = [], []
        for j in sel:
            X += xs + [None]
            Y += list(P_pick[j]) + [None]
        r_, g_, b_ = _grad((lo + hi) / 200)
        fig.add_trace(go.Scatter(x=X, y=Y, mode="lines", line=dict(width=1, color=f"rgba({r_},{g_},{b_},0.26)"),
                                 hoverinfo="skip", showlegend=False))

    # prezzo storico (2 anni) che si collega al punto di partenza
    ph = f.get("price_hist")
    if ph is not None and len(ph):
        ph = ph[ph.index >= today - pd.DateOffset(years=2)]
        fig.add_trace(go.Scatter(x=list(ph.index) + [today], y=list(ph.values) + [P0], mode="lines",
                                 line=dict(width=2, color=C["text"]), name="Prezzo",
                                 hovertemplate="%{x|%d/%m/%Y}: " + sym + "%{y:,.2f}<extra>Prezzo</extra>"))
    fig.add_hline(y=P0, line=dict(color="rgba(226,232,240,0.35)", width=1, dash="dot"))
    fig.add_trace(go.Scatter(x=[today], y=[P0], mode="markers", marker=dict(size=10, color=C["text"], line=dict(width=2, color="#070B14")),
                             hovertemplate=f"Oggi: {sym}{_it(P0, 2)}<extra>Prezzo di mercato</extra>", showlegend=False))

    # 7 scenari rappresentativi, con marcatori alle scadenze
    named = blk["named"]
    P_named = path(np.array([s_["idx"] for s_ in named]))
    mk = [12, 36, 60, 120]
    ends = []
    for s_, y in zip(named, P_named):
        fig.add_trace(go.Scatter(x=xs, y=y, mode="lines", line=dict(width=3 if s_["name"] == "Base" else 2.2, color=s_["color"]),
                                 name=s_["name"], hovertemplate="%{x|%d/%m/%Y}: " + sym + "%{y:,.0f}" + f"<extra>{s_['name']}</extra>"))
        fig.add_trace(go.Scatter(x=[xs[m] for m in mk], y=[y[m] for m in mk], mode="markers", showlegend=False,
                                 marker=dict(size=7, color=s_["color"], line=dict(width=1, color="#070B14")), hoverinfo="skip"))
        m_lab = h * 12 if h else YEARS * 12
        ends.append((y[m_lab], s_))

    # zoom sull'orizzonte scelto (1, 3, 5 anni); "Oggi" e "10 anni" mostrano tutto
    m_end = {1: 12, 3: 36, 5: 60}.get(h, YEARS * 12)
    x_lab = xs[m_end]
    x_max = x_lab + pd.DateOffset(months={12: 7, 36: 12, 60: 16}.get(m_end, 34))
    allv = P_pick[:, :m_end + 1].ravel()
    lo_y, hi_y = np.nanpercentile(allv, 2), np.nanpercentile(allv, 97)
    if ph is not None and len(ph):
        lo_y, hi_y = min(lo_y, float(ph.min())), max(hi_y, float(ph.max()))
    lo_y = min(lo_y, P0)
    span = (hi_y - lo_y) or 1
    ends.sort(key=lambda e: e[0])
    placed = []
    for y_end, s_ in ends:
        placed.append(y_end if not placed else max(y_end, placed[-1] + span * 0.065))
    top = hi_y + span * 0.08
    if placed and placed[-1] > top:                     # nessuna etichetta fuori dal grafico
        shift = placed[-1] - top
        placed = [v - shift for v in placed]
    for (y_end, s_), yl in zip(ends, placed):
        fig.add_annotation(x=x_lab, y=yl, xanchor="left", yanchor="middle", showarrow=False, xshift=8,
                           text=f"<b style='color:{s_['color']}'>{s_['name']}</b> <span style='color:{C['muted']}'>"
                                f"{sym}{_it(y_end, 0)}</span>", font=dict(size=11), bgcolor="rgba(11,17,32,0.75)")

    # scadenze: esattamente 1, 3, 5, 10 anni da oggi
    for m in (1, 3, 5, 10):
        dt = _hz_date(m)
        if dt > x_max:
            continue
        sel = (m == h)
        fig.add_vline(x=dt, line=dict(color=C["accent"] if sel else "rgba(148,163,184,0.25)", width=2 if sel else 1,
                                      dash="solid" if sel else "dot"))
        fig.add_annotation(x=dt, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                           text=f"<b>{m} {'ANNO' if m == 1 else 'ANNI'}</b><br>{MESI_IT[dt.month - 1]} {dt.year}",
                           font=dict(size=10, color=C["accent"] if sel else C["muted"]))
    fig.add_vline(x=today, line=dict(color=C["accent"] if h == 0 else C["dim"], width=2 if h == 0 else 1,
                                     dash="solid" if h == 0 else "dot"))
    fig.add_annotation(x=today, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                       text=f"<b>OGGI</b><br>{today.strftime('%d/%m/%Y')}", font=dict(size=10, color=C["accent"] if h == 0 else C["muted"]))

    p = blk["pct"]
    fig.add_trace(go.Scatter(x=[today], y=[P0], mode="markers", hoverinfo="skip", showlegend=False,
                             marker=dict(size=0.1, color=[p[5]], cmin=p[5], cmax=p[95],
                                         colorscale=[[0, "#8C96A8"], [0.5, "#E3A857"], [1, "#7C9BFF"]],
                                         colorbar=dict(title=dict(text="Fair value<br>oggi" if h == 0 else f"Prezzo atteso<br>{_hz_date(h).strftime('%m/%Y')}",
                                                                  font=dict(size=11, color=C["muted"])),
                                                       thickness=10, len=0.8, x=1.0, xanchor="left", xpad=14,
                                                       tickfont=dict(size=10, color=C["muted"]), tickprefix=sym))))
    pad = span * 0.10
    fig.update_yaxes(range=[max(lo_y - pad, 0), hi_y + pad], tickprefix=sym, automargin=True)
    back = {12: 1, 36: 2, 60: 2}.get(m_end, 2)
    fig.update_xaxes(range=[today - pd.DateOffset(years=back, months=1), x_max])
    _layout(fig, 560)
    fig.update_layout(margin=dict(l=10, r=90, t=44, b=10))
    return fig


def chart_distribution(f, sim, h=0):
    blk = sim["H"][h]
    fv = blk["fv"][np.isfinite(blk["fv"])]
    p = blk["pct"]
    price = f["price"]
    lo, hi = p[1], p[99]
    lo = min(lo, price * 0.9) if price else lo
    hi = max(hi, price * 1.1) if price else hi
    edges = np.linspace(lo, hi, 61)
    cnt, _ = np.histogram(fv[(fv >= lo) & (fv <= hi)], bins=edges)
    ctr = (edges[:-1] + edges[1:]) / 2
    dens = cnt / len(fv) * 100
    cols = [_hex_rgba(C["green"] if c >= price else C["red"], 0.75) for c in ctr]
    fig = go.Figure(go.Bar(x=ctr, y=dens, marker=dict(color=cols, line=dict(width=0)), width=(edges[1] - edges[0]) * 0.92,
                           hovertemplate=f"{f['sym']}%{{x:,.0f}}<br>%{{y:.1f}}% degli scenari<extra></extra>"))
    ymax = dens.max() * 1.25
    fig.add_shape(type="rect", x0=p[10], x1=p[90], y0=0, y1=ymax, fillcolor="rgba(99,132,255,0.05)", line_width=0, layer="below")
    marks = [(price, "Prezzo di oggi", C["text"], "solid"), (p[50], "Mediana", C["amber"], "dash")]
    if f.get("target") and h in (0, 1):
        marks.append((f["target"], "Target analisti", C["accent"], "dot"))
    for i, (x, lab, col, dash) in enumerate(marks):
        if x is None or not (lo <= x <= hi):
            continue
        fig.add_vline(x=x, line=dict(color=col, width=2, dash=dash))
        fig.add_annotation(x=x, y=ymax * (0.97 - 0.11 * i), text=f"<b>{lab}</b> {f['sym']}{_it(x, 0)}", showarrow=False,
                           xanchor="left", xshift=5, font=dict(size=11, color=col), bgcolor="rgba(15,23,42,0.85)")
    fig.update_yaxes(title=None, ticksuffix="%", range=[0, ymax])
    fig.update_xaxes(tickprefix=f["sym"])
    titolo = "Distribuzione del fair value di oggi" if h == 0 else f"Distribuzione del prezzo atteso {_hz_name(h)}"
    return _layout(fig, 360, titolo + " · 5.000 scenari "
                             "<span style='font-size:11px;color:#6384FF'>· banda azzurra = 80% centrale</span>")


def chart_tornado(f, base, rows):
    fig = go.Figure()
    labels = [r["label"] for r in rows]
    for r in rows:
        for side, val, txt in (("lo", r["lo"], r["lo_v"]), ("hi", r["hi"], r["hi_v"])):
            d = val - base
            col = C["green"] if d >= 0 else C["red"]
            fig.add_trace(go.Bar(y=[r["label"]], x=[d], base=[base], orientation="h",
                                 marker=dict(color=_hex_rgba(col, 0.8)), width=0.6,
                                 text=[txt], textposition="outside", textfont=dict(size=10, color=C["muted"]),
                                 hovertemplate=f"{r['label']}: {txt}<br>Fair value {f['sym']}%{{x:,.0f}}<extra></extra>",
                                 showlegend=False, cliponaxis=False))
    fig.add_vline(x=base, line=dict(color=C["amber"], width=2))
    lo = min(min(r["lo"], r["hi"]) for r in rows)
    hi = max(max(r["lo"], r["hi"]) for r in rows)
    pad = (hi - lo) * 0.22 or 1
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(range=[lo - pad, hi + pad], tickprefix=f["sym"])
    fig.update_yaxes(categoryorder="array", categoryarray=labels)
    return _layout(fig, 380, "Cosa muove il fair value (p10 ↔ p90 di ogni ipotesi)")


def chart_sensitivity(f, ws, gs, Z):
    price = f["price"]
    up = (Z / price - 1) * 100 if price else Z * 0
    text = [[("—" if not np.isfinite(Z[i, j]) else f"{f['sym']}{_it(Z[i, j], 0)}<br>{'+' if up[i, j] > 0 else ''}{_it(up[i, j], 0)}%")
             for j in range(len(ws))] for i in range(len(gs))]
    lim = np.nanmax(np.abs(up)) if np.isfinite(up).any() else 50
    lim = min(max(lim, 20), 100)
    fig = go.Figure(go.Heatmap(
        z=up, x=[_pct(w) for w in ws], y=[_pct(g) for g in gs], text=text, texttemplate="%{text}",
        textfont=dict(size=11, color="#DCE3EE"), colorscale=[[0, "#0B1222"], [0.5, "#24366B"], [1, "#5E80F0"]],
        zmin=-lim, zmax=lim, zmid=0, showscale=False, xgap=2, ygap=2,
        hovertemplate="WACC %{x} · g terminale %{y}<br>%{text}<extra></extra>"))
    fig.update_xaxes(title=dict(text="WACC (anni 1-5)", font=dict(size=11)), side="bottom", type="category")
    fig.update_yaxes(title=dict(text="Crescita terminale", font=dict(size=11)), type="category")
    return _layout(fig, 330, "Sensitività · fair value e upside per WACC × crescita terminale")


def chart_value_surface(f, a):
    """Valore per azione al variare di WACC e margine operativo obiettivo, con il piano del prezzo di oggi."""
    ws = np.linspace(max(0.05, a["wacc"] - 0.03), a["wacc"] + 0.03, 13)
    ms = np.linspace(max(0.02, a["mt"] * 0.6), a["mt"] * 1.4, 13)
    W, M = np.meshgrid(ws, ms)
    r = run_model(f, a["g1"], a["g2"], a["phi"], M.ravel(), a["s2c"], W.ravel(), a["gT"], np.maximum(a["roicT"], W.ravel()))
    Z = np.asarray(r["fv"], float).reshape(W.shape)
    price = f["price"]
    blues = [[0, "#0E1A3A"], [0.35, "#22357A"], [0.7, "#4E6FE0"], [1, "#A9BCFF"]]
    fig = go.Figure(go.Surface(x=W * 100, y=M * 100, z=Z, colorscale=blues, showscale=False, opacity=0.97,
                               contours=dict(x=dict(show=True, color="rgba(220,227,238,0.16)", width=1),
                                             y=dict(show=True, color="rgba(220,227,238,0.16)", width=1),
                                             z=dict(show=True, start=price, end=price, size=1, color="rgba(255,255,255,0.9)", width=3)),
                               lighting=dict(ambient=0.75, diffuse=0.55, specular=0.15, roughness=0.9),
                               hovertemplate="WACC %{x:.1f}%<br>margine %{y:.1f}%<br>valore " + f["sym"] + "%{z:,.0f}<extra></extra>"))
    fig.add_trace(go.Surface(x=W * 100, y=M * 100, z=np.full_like(Z, price), showscale=False, opacity=0.13,
                             colorscale=[[0, "#E3A857"], [1, "#E3A857"]], hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=[a["wacc"] * 100], y=[a["mt"] * 100], z=[float(np.interp(a["wacc"], ws, Z[len(ms) // 2]))],
                               mode="markers", marker=dict(size=5, color="#FFFFFF"), hoverinfo="skip", showlegend=False))
    from modules.nexus_style import MATH, INK, SOFT
    ax = lambda t: dict(title=dict(text=t, font=dict(family=MATH, size=14, color=INK)), showbackground=False,
                        gridcolor="rgba(140,160,210,0.08)", zeroline=False, tickfont=dict(size=9, color=SOFT))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      scene=dict(xaxis=ax("WACC (%)"), yaxis=ax("margine obiettivo (%)"), zaxis=ax("valore per azione"),
                                 camera=dict(eye=dict(x=1.45, y=-1.45, z=0.7)), aspectratio=dict(x=1.2, y=1.2, z=0.75), bgcolor="rgba(0,0,0,0)"))
    return fig, Z, ws, ms


# ══════════════════════════════════════════════════════════════════
#  HTML
# ══════════════════════════════════════════════════════════════════
def _card(inner, border=None, pad="18px 20px"):
    return (f"<div style='background:{C['card']};border:1px solid {border or C['border']};border-radius:14px;"
            f"padding:{pad};height:100%'>{inner}</div>")


def _lbl(t):
    return f"<div style='font-size:0.68rem;color:{C['dim']};text-transform:uppercase;letter-spacing:1.4px;margin-bottom:6px'>{t}</div>"


def _verdict(prob):
    if prob >= 0.70:
        return "SOTTOVALUTATO", C["green"]
    if prob >= 0.55:
        return "LEGGERMENTE SOTTOVALUTATO", "#A9BCFF"
    if prob > 0.45:
        return "IN LINEA COL VALORE", C["amber"]
    if prob > 0.30:
        return "LEGGERMENTE SOPRAVVALUTATO", "#FF9F43"
    return "SOPRAVVALUTATO", C["red"]


def _hero(f, sim, w, a, base_fv, h=0):
    price = f["price"]
    sym = f["sym"]
    # verdetto: sempre sul valore di OGGI (è la valutazione vera e propria)
    fv0 = sim["H"][0]["fv"]
    fv0 = fv0[np.isfinite(fv0)]
    prob0 = float((fv0 > price).mean()) if price else float("nan")
    verdict, vc = _verdict(prob0)
    if len(fv0) and float(np.median(fv0)) <= 0:
        # un valore per azione negativo non è una valutazione: il modello non è adatto a questa azienda (es. crescita
        # altissima con margini ancora bassi, o dati di bilancio incompleti). Meglio dirlo che dare un verdetto falso.
        verdict, vc = "MODELLO NON ADATTO", C["amber"]

    blk = sim["H"][h]
    p = blk["pct"]
    vals = blk["fv"][np.isfinite(blk["fv"])]
    prob = float((vals > price).mean()) if price else float("nan")
    med = p[50]
    up = med / price - 1 if price else float("nan")
    ann = ((med / price) ** (1 / h) - 1) if (h > 0 and price and med > 0) else None

    lo, hi = p[5], p[95]
    rngv = (hi - lo) or 1
    pos = lambda x: max(0.0, min(100.0, (x - lo) / rngv * 100))
    bar = (f"<div style='position:relative;height:10px;border-radius:6px;margin:26px 0 8px;"
           f"background:linear-gradient(90deg,#8C96A8,#E3A857 50%,#7C9BFF)'>"
           f"<div style='position:absolute;left:{pos(price)}%;top:-20px;transform:translateX(-50%);font-size:0.7rem;color:{C['text']};white-space:nowrap'>Prezzo oggi ▼</div>"
           f"<div style='position:absolute;left:{pos(price)}%;top:-3px;width:3px;height:16px;background:{C['text']};transform:translateX(-50%)'></div>"
           f"<div style='position:absolute;left:{pos(med)}%;top:-3px;width:3px;height:16px;background:#070B14;transform:translateX(-50%)'></div>"
           f"</div><div style='display:flex;justify-content:space-between;font-size:0.72rem;color:{C['dim']}'>"
           f"<span>p5 {sym}{_it(lo, 0)}</span><span>mediana {sym}{_it(med, 0)}</span><span>p95 {sym}{_it(hi, 0)}</span></div>")

    val_lbl = "Fair value oggi (mediana)" if h == 0 else f"Prezzo atteso {_hz_name(h)} (mediana)"
    sub = f"{_pct(up, 1, True)} vs prezzo di oggi {sym}{_it(price, 2)}"
    if ann is not None:
        sub += f" · <b>{_pct(ann, 1, True)} l'anno</b>"
    prob_lbl = "Probabilità sottovalutato" if h == 0 else f"Probabilità di guadagno {_hz_name(h)}"
    left = (_lbl("Verdetto DCF Monte Carlo · valore di oggi")
            + f"<div style='font-size:1.55rem;font-weight:800;color:{vc};letter-spacing:0.5px'>{verdict}</div>"
            + f"<div style='font-size:0.78rem;color:{C['dim']};margin-top:2px'>Il {_it(prob0 * 100, 0)}% degli scenari dà un valore di oggi superiore al prezzo</div>"
            + f"<div style='display:flex;gap:28px;margin-top:16px;flex-wrap:wrap'>"
            + f"<div>{_lbl(val_lbl)}<div style='font-family:JetBrains Mono,monospace;font-size:2.1rem;font-weight:700;color:{C['text']}'>{sym}{_it(med, 2)}</div>"
            + f"<div style='font-size:0.92rem;font-weight:600;color:{C['green'] if up >= 0 else C['red']}'>{sub}</div></div>"
            + f"<div>{_lbl('Range 80% (p10 – p90)')}<div style='font-family:JetBrains Mono,monospace;font-size:1.3rem;font-weight:600;color:{C['accent']};margin-top:8px'>{sym}{_it(p[10], 0)} – {sym}{_it(p[90], 0)}</div></div>"
            + f"<div>{_lbl(prob_lbl)}<div style='font-family:JetBrains Mono,monospace;font-size:1.3rem;font-weight:700;color:{_verdict(prob)[1]};margin-top:8px'>{_it(prob * 100, 0)}%</div></div>"
            + "</div>" + bar)

    b = sim["base"]
    exit_m, tv_sh = float(b["exit_mult"]), float(b["tv_share"])
    tiles = [
        ("WACC anni 1-5", _pct(a["wacc"]), f"beta {_it(w['beta'], 2)} · risk-free {_pct(w['rf'])}"),
        ("WACC a regime", _pct(float(b["waccT"])), "anni 6-10 e terminale"),
        ("Crescita terminale", _pct(a["gT"]), "per sempre, dopo l'anno 10"),
        ("ROIC terminale", _pct(a["roicT"]), "rendimento sul capitale a regime"),
        ("CAGR ricavi 10 anni", _pct(float(b["cagr"])), f"anno 1: {_pct(a['g1'], 1, True)} · anno 2: {_pct(a['g2'], 1, True)}"),
        ("Margine operativo obiettivo", _pct(a["mt"]), f"oggi {_pct(f['m0'])}"),
        ("Peso del terminale", _pct(tv_sh, 0) if np.isfinite(tv_sh) else "—", "quota del valore oltre l'anno 10"),
        ("EV/EBITDA in uscita", (_it(exit_m, 1) + "x") if np.isfinite(exit_m) else "—", "multiplo implicito all'anno 10"),
    ]
    tiles_html = "".join(
        f"<div style='background:{C['card2']};border:1px solid {C['border']};border-radius:10px;padding:9px 12px'>"
        f"{_lbl(t)}<div style='font-family:JetBrains Mono,monospace;font-size:1.08rem;font-weight:700;color:{C['text']}'>{v}</div>"
        f"<div style='font-size:0.7rem;color:{C['dim']};margin-top:2px'>{s}</div></div>" for t, v, s in tiles)
    right = (_lbl(f"Ipotesi dello scenario base · DCF singolo: {sym}{_it(base_fv, 2)}")
             + f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:7px'>{tiles_html}</div>")
    return (f"<div style='display:grid;grid-template-columns:1.25fr 1fr;gap:14px;margin:6px 0 14px'>"
            f"{_card(left, vc + '55')}{_card(right)}</div>")


def _scen_table(f, sim, h=0):
    sym = f["sym"]
    price = f["price"]
    vlab = "Fair value oggi" if h == 0 else f"Prezzo atteso {_hz_name(h)}"
    head = ["Scenario", "Percentile", vlab, "vs prezzo oggi"] + (["Rendimento annuo"] if h else []) + \
           ["Crescita anno 1", "CAGR ricavi 10a", "Margine obiettivo", "WACC", "g terminale"]
    th = "".join(f"<th style='padding:8px 10px;text-align:{'left' if i == 0 else 'right'};font-size:0.68rem;"
                 f"color:{C['dim']};text-transform:uppercase;letter-spacing:1px;font-weight:600'>{x}</th>"
                 for i, x in enumerate(head))
    rows = ""
    for s in reversed(sim["H"][h]["named"]):
        up = s["fv"] / price - 1 if price else float("nan")
        bold = "font-weight:700;" if s["name"] == "Base" else ""
        bg = "background:rgba(227,168,87,0.07);" if s["name"] == "Base" else ""
        cells = [
            f"<span style='display:inline-block;width:9px;height:9px;border-radius:2px;background:{s['color']};margin-right:8px'></span>{s['name']}",
            f"p{s['p']}", f"{sym}{_it(s['fv'], 2)}",
            f"<span style='color:{C['green'] if up >= 0 else C['red']}'>{_pct(up, 1, True)}</span>",
        ]
        if h:
            ann = (s["fv"] / price) ** (1 / h) - 1 if (price and s["fv"] > 0) else float("nan")
            cells.append(f"<span style='color:{C['green'] if ann >= 0 else C['red']}'>{_pct(ann, 1, True)}</span>")
        cells += [_pct(s["g1"], 1, True), _pct(s["cagr"], 1, True), _pct(s["mt"]), _pct(s["wacc"]), _pct(s["gT"])]
        rows += (f"<tr style='border-top:1px solid {C['border']};{bg}'>" + "".join(
            f"<td style='padding:8px 10px;{bold}text-align:{'left' if i == 0 else 'right'};"
            f"font-family:{'inherit' if i == 0 else 'JetBrains Mono,monospace'};font-size:0.84rem;color:{C['text']}'>{c}</td>"
            for i, c in enumerate(cells)) + "</tr>")
    return (f"<div style='overflow-x:auto;background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:6px 8px'>"
            f"<table style='width:100%;border-collapse:collapse'><thead><tr>{th}</tr></thead><tbody>{rows}</tbody></table></div>")


def _reverse_html(f, a, rev, sim):
    sym = f["sym"]
    rows = []
    g_imp = rev.get("growth")
    base_cagr = float(sim["base"]["cagr"])
    hist = f["cagr3"]
    if g_imp is not None:
        rows.append(("CAGR ricavi 10 anni", _pct(g_imp, 1), _pct(base_cagr, 1), _pct(hist, 1) if hist is not None else "—",
                     g_imp - base_cagr))
    m_imp = rev.get("margin")
    if m_imp is not None:
        rows.append(("Margine operativo a regime", _pct(m_imp, 1), _pct(a["mt"], 1), _pct(float(np.median(f['hist_margins'])), 1)
                     if f["hist_margins"] else "—", m_imp - a["mt"]))
    w_imp = rev.get("wacc")
    if w_imp is not None:
        rows.append(("WACC (rendimento implicito)", _pct(w_imp, 1), _pct(a["wacc"], 1), "—", -(w_imp - a["wacc"])))
    th = "".join(f"<th style='padding:7px 8px;text-align:{'left' if i == 0 else 'right'};font-size:0.66rem;color:{C['dim']};"
                 f"text-transform:uppercase;letter-spacing:1px'>{h}</th>"
                 for i, h in enumerate(["Ipotesi", "Prezzata dal mercato", "Modello", "Storico"]))
    body = ""
    for lab, imp, mod, his, gap in rows:
        col = C["red"] if gap > 0.005 else (C["green"] if gap < -0.005 else C["amber"])
        body += (f"<tr style='border-top:1px solid {C['border']}'><td style='padding:8px;font-size:0.84rem;color:{C['text']}'>{lab}</td>"
                 f"<td style='padding:8px;text-align:right;font-family:JetBrains Mono,monospace;font-weight:700;color:{col}'>{imp}</td>"
                 f"<td style='padding:8px;text-align:right;font-family:JetBrains Mono,monospace;color:{C['text']}'>{mod}</td>"
                 f"<td style='padding:8px;text-align:right;font-family:JetBrains Mono,monospace;color:{C['muted']}'>{his}</td></tr>")
    if g_imp is not None:
        if g_imp > base_cagr + 0.01:
            msg = (f"A {sym}{_it(f['price'], 2)} il mercato chiede una crescita dei ricavi del <b>{_pct(g_imp)}</b> annuo per 10 anni, "
                   f"sopra il {_pct(base_cagr)} del modello: il prezzo sconta già un futuro più ottimista dello scenario base.")
        elif g_imp < base_cagr - 0.01:
            msg = (f"A {sym}{_it(f['price'], 2)} basta una crescita dei ricavi del <b>{_pct(g_imp)}</b> annuo per 10 anni per giustificare il prezzo, "
                   f"sotto il {_pct(base_cagr)} del modello: il mercato è più prudente dello scenario base.")
        else:
            msg = "Il prezzo attuale è coerente con le ipotesi dello scenario base."
    else:
        msg = "Con le ipotesi attuali nessun livello di crescita ragionevole porta il fair value al prezzo di mercato."
    if g_imp is not None and rev.get("growth_monotone") == "down":
        msg += (" <b>Attenzione:</b> con questo ROIC la crescita distrugge valore (rendimento sul capitale sotto il WACC): "
                "più cresce, meno vale.")
    inner = (_lbl("Reverse DCF · cosa sta prezzando il mercato")
             + f"<table style='width:100%;border-collapse:collapse;margin-top:4px'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"
             + f"<div style='font-size:0.84rem;color:{C['muted']};line-height:1.6;margin-top:12px'>{msg}</div>")
    return _card(inner)


def _model_table(f, sim, a):
    b = sim["base"]
    fs = f["fsym"]
    t0 = f["t0"]
    years = [str((t0 + pd.DateOffset(years=k)).year) + "E" for k in range(1, YEARS + 1)]
    cols = ["TTM"] + years + ["Terminale"]
    R0, m0 = f["R0"], f["m0"] or 0
    nT = b["rev"][-1] * (1 + a["gT"])
    ebitT = nT * a["mt"]
    nopT = ebitT * (1 - MARGINAL_TAX)
    reinvT = nopT * a["gT"] / max(a["roicT"], 1e-9)
    fcffT = nopT - reinvT

    def bn(x):
        return _it(x / 1e9, 2)

    lines = [
        ("Ricavi", [bn(R0)] + [bn(x) for x in b["rev"]] + [bn(nT)], True),
        ("Crescita", ["—"] + [_pct(x, 1) for x in b["g"]] + [_pct(a["gT"], 1)], False),
        ("Margine EBIT", [_pct(m0, 1)] + [_pct(x, 1) for x in b["marg"]] + [_pct(a["mt"], 1)], False),
        ("EBIT", [bn(f["EBIT0"] or 0)] + [bn(x) for x in b["ebit"]] + [bn(ebitT)], False),
        ("Aliquota fiscale", [_pct(f["tax_eff"], 1)] + [_pct(x, 1) for x in b["tax"]] + [_pct(MARGINAL_TAX, 1)], False),
        ("NOPAT", ["—"] + [bn(x) for x in b["nopat"]] + [bn(nopT)], False),
        ("– Reinvestimento", ["—"] + [bn(x) for x in b["reinv"]] + [bn(reinvT)], False),
        ("FCFF", ["—"] + [bn(x) for x in b["fcff"]] + [bn(fcffT)], True),
        ("Fattore di sconto", ["—"] + [_it(x, 3) for x in b["df"]] + ["—"], False),
        ("Valore attuale", ["—"] + [bn(x) for x in b["pv"]] + [bn(b["pv_tv"])], True),
    ]
    th = "".join(f"<th style='padding:7px 9px;text-align:right;font-size:0.68rem;color:{C['accent'] if c == 'Terminale' else C['dim']};"
                 f"font-weight:600;white-space:nowrap'>{c}</th>" for c in cols)
    body = ""
    for lab, vals, strong in lines:
        w = "font-weight:700;color:" + C["text"] if strong else "color:" + C["muted"]
        body += (f"<tr style='border-top:1px solid {C['border']}'><td style='padding:7px 9px;font-size:0.8rem;{w};white-space:nowrap'>{lab}</td>"
                 + "".join(f"<td style='padding:7px 9px;text-align:right;font-family:JetBrains Mono,monospace;font-size:0.78rem;{w}'>{v}</td>"
                           for v in vals) + "</tr>")
    ev, eq = b["ev"], b["eq"]
    bridge = [
        ("Somma VA flussi 10 anni", b["pv"].sum()), ("VA valore terminale", b["pv_tv"]), ("= Valore d'impresa (EV)", ev),
        ("– Debito finanziario", -f["debt"]), ("+ Cassa e investimenti", f["cash"]), ("– Minoranze", -f["minority"]),
        ("= Valore dell'equity", eq),
    ]
    br = "".join(f"<div style='display:flex;justify-content:space-between;padding:5px 0;border-top:1px solid {C['border']};"
                 f"font-size:0.84rem;color:{C['text'] if lab.startswith('=') else C['muted']};{'font-weight:700' if lab.startswith('=') else ''}'>"
                 f"<span>{lab}</span><span style='font-family:JetBrains Mono,monospace'>{'–' if v < 0 else ''}{fs}{bn(abs(v))} mld</span></div>"
                 for lab, v in bridge if not (lab.startswith("– Minoranze") and abs(v) < 1))
    br += (f"<div style='display:flex;justify-content:space-between;padding:8px 0 0;border-top:2px solid {C['amber']};font-size:0.95rem;"
           f"color:{C['amber']};font-weight:800'><span>Fair value per azione</span>"
           f"<span style='font-family:JetBrains Mono,monospace'>{f['sym']}{_it(float(b['fv']), 2)}</span></div>"
           f"<div style='font-size:0.72rem;color:{C['dim']};margin-top:4px'>{_it(f['shares'] / 1e6, 0)} mln azioni (da capitalizzazione)"
           f"{' · cambio ' + _it(f['fx'], 4) if f['fx'] != 1 else ''}</div>")
    return (f"<div style='font-size:0.72rem;color:{C['dim']};margin-bottom:6px'>Valori in miliardi di {f['fin_currency']}</div>"
            f"<div style='overflow-x:auto;background:{C['card']};border:1px solid {C['border']};border-radius:12px;padding:4px 6px'>"
            f"<table style='width:100%;border-collapse:collapse'><thead><tr><th></th>{th}</tr></thead><tbody>{body}</tbody></table></div>"
            f"<div style='max-width:520px;margin-top:14px'>{_card(br, pad='12px 16px')}</div>")


def _wacc_html(f, w, a):
    rows = [
        (f"Risk-free ({f.get('rf_src', 'Treasury USA 10 anni')})", _pct(w["rf"], 2)),
        ("Beta di mercato (5 anni)", _it(w["beta_raw"], 2)),
        ("Beta corretto (Blume: 0,67·β + 0,33)", _it(w["beta"], 2)),
        ("Equity risk premium", _pct(w["erp"], 1)),
        ("Costo dell'equity", _pct(w["ke"], 2)),
        (f"Costo del debito ({w['kd_src']})", _pct(w["kd"], 2)),
        ("Costo del debito al netto delle tasse", _pct(w["kd"] * (1 - MARGINAL_TAX), 2)),
        ("Peso equity / debito", f"{_pct(w['we'], 0)} / {_pct(w['wd'], 0)}"),
        ("WACC calcolato", _pct(w["wacc_raw"], 2)),
        ("WACC a regime (azienda matura, anni 6-10 e terminale)", _pct(a["wacc"] + 0.5 * (w["wacc_mature"] - a["wacc"]), 2)),
        ("WACC usato nel modello (anni 1-5)", _pct(a["wacc"], 2)),
    ]
    return _card("".join(
        f"<div style='display:flex;justify-content:space-between;padding:6px 0;border-top:{'0' if i == 0 else '1px solid ' + C['border']};"
        f"font-size:0.84rem;color:{C['amber'] if i == len(rows) - 1 else C['muted']};{'font-weight:700' if i >= len(rows) - 2 else ''}'>"
        f"<span>{k}</span><span style='font-family:JetBrains Mono,monospace;color:{C['text'] if i < len(rows) - 1 else C['amber']}'>{v}</span></div>"
        for i, (k, v) in enumerate(rows)), pad="12px 16px")


def _flags_html(flags):
    if not flags:
        return ""
    col = {"red": C["red"], "amber": C["amber"], "info": C["accent"]}
    return "".join(
        f"<div style='border-left:3px solid {col.get(k, C['amber'])};background:{_hex_rgba(col.get(k, C['amber']), 0.06)};"
        f"padding:8px 12px;border-radius:6px;margin:4px 0;font-size:0.82rem;color:{C['text']}'>{m}</div>" for k, m in flags)


# ══════════════════════════════════════════════════════════════════
#  RENDER
# ══════════════════════════════════════════════════════════════════
def _block_translation_safe():
    try:
        from modules.rangeforecast import _block_translation
    except Exception:
        try:
            from rangeforecast import _block_translation
        except Exception:
            return
    _block_translation()


def render_dcf_tab(ticker, data=None):
    _block_translation_safe()
    st.markdown("#### 🎯 DCF Pro · Valore intrinseco e 5.000 scenari")

    with st.spinner("Scarico bilanci, stime e tassi..."):
        try:
            raw = load_raw(ticker)
        except Exception as e:
            st.error(f"Errore nel recupero dati: {e}")
            return
    f = build_fundamentals(raw)
    if f.get("error"):
        st.warning(f["error"])
        return
    if f["is_financial"]:
        st.warning("Per banche, assicurazioni e società finanziarie il DCF sui flussi di cassa operativi non è appropriato: "
                   "il debito è materia prima, non finanziamento. Per questi titoli usa P/B rapportato al ROE e il "
                   "confronto dei multipli di settore.")
        return
    if not f["price"] or not f["shares"]:
        st.warning("Prezzo o numero di azioni non disponibili.")
        return

    w = compute_wacc(f)
    a0, meta = default_assumptions(f, w)

    # ── ipotesi modificabili (un set di cursori per titolo)
    k = lambda n: f"dcf_{ticker}_{n}"
    spec = [  # nome, etichetta, min, max, step, scala, formato
        ("g1", "Crescita ricavi anno 1 (%)", -40.0, 100.0, 0.5, 100),
        ("g2", "Crescita ricavi anno 2 (%)", -40.0, 100.0, 0.5, 100),
        ("phi", "Persistenza della crescita (anni 3-10)", 0.50, 0.95, 0.01, 1),
        ("mt", "Margine operativo obiettivo (%)", -20.0, 70.0, 0.5, 100),
        ("s2c", "Sales-to-capital (ricavi per $ investito)", 0.3, 8.0, 0.05, 1),
        ("wacc", "WACC (%)", 5.0, 16.0, 0.1, 100),
        ("gT", "Crescita terminale (%)", 0.0, 4.0, 0.1, 100),
        ("roicT", "ROIC terminale (%)", 5.0, 60.0, 0.5, 100),
    ]
    with st.expander("⚙️ Ipotesi del modello · modificabili", expanded=False):
        st.markdown(f"<div style='font-size:0.8rem;color:{C['muted']};margin-bottom:8px'>Valori iniziali calcolati da NEXUS. "
                    f"Crescita anni 1-2: {meta['g_src']}. Il Monte Carlo genera gli scenari attorno a queste ipotesi.</div>",
                    unsafe_allow_html=True)
        cols = st.columns(4)
        for i, (n, lab, lo, hi, stp, sc) in enumerate(spec):
            dv = float(np.clip(round(a0[n] * sc / stp) * stp, lo, hi))
            with cols[i % 4]:
                st.slider(lab, lo, hi, dv, stp, key=k(n))
        if st.button("↺ Ripristina ipotesi NEXUS", key=k("reset")):
            for n, *_ in spec:
                st.session_state.pop(k(n), None)
            st.rerun()
    a = {n: float(st.session_state.get(k(n), a0[n] * sc)) / sc for n, _, _, _, _, sc in spec}
    a["gT"] = min(a["gT"], a["wacc"] - 0.01)
    a["roicT"] = max(a["roicT"], a["wacc"])

    with st.spinner("Simulo 5.000 scenari..."):
        sim = simulate(ticker, tuple(round(a[n], 6) for n in ["g1", "g2", "phi", "mt", "s2c", "wacc", "gT", "roicT"]))
    base_fv = float(sim["base"]["fv"])

    flags = list(f["flags"]) + list(meta["flags"])
    tv_sh = float(sim["base"]["tv_share"])
    if np.isfinite(tv_sh) and tv_sh > 0.80:
        flags.append(("amber", f"Il valore terminale pesa il {_pct(tv_sh, 0)} del totale: il risultato dipende molto da WACC e crescita di lungo periodo."))
    em = float(sim["base"]["exit_mult"])
    if np.isfinite(em) and (em > 30 or em < 5):
        flags.append(("amber", f"EV/EBITDA implicito in uscita di {_it(em, 1)}x: {'molto alto' if em > 30 else 'molto basso'} per un'azienda matura, rivedi le ipotesi."))
    if f["sbc_pct"] and f["sbc_pct"] > 0.05:
        flags.append(("info", f"Stock-based compensation pari al {_pct(f['sbc_pct'])} dei ricavi: già trattate come costo (nessun add-back), "
                              "per questo il fair value è più prudente di un DCF sul free cash flow riportato."))

    # ── orizzonte temporale
    hz_opts = ["Oggi"] + [f"{m} {'anno' if m == 1 else 'anni'} · {MESI_IT[_hz_date(m).month - 1]} {_hz_date(m).year}"
                          for m in HORIZONS[1:]]
    hz_map = dict(zip(hz_opts, HORIZONS))
    st.markdown(f"<div style='font-size:0.68rem;color:{C['dim']};text-transform:uppercase;letter-spacing:1.4px;margin:6px 0 4px'>"
                f"Orizzonte di valutazione</div>", unsafe_allow_html=True)
    if hasattr(st, "segmented_control"):
        hz_lbl = st.segmented_control("Orizzonte", hz_opts, default="Oggi", key=k("hz"), label_visibility="collapsed")
    else:
        hz_lbl = st.radio("Orizzonte", hz_opts, horizontal=True, key=k("hz"), label_visibility="collapsed")
    h = hz_map.get(hz_lbl or "Oggi", 0)

    st.markdown(_hero(f, sim, w, a, base_fv, h), unsafe_allow_html=True)
    if flags:
        st.markdown(_flags_html(flags), unsafe_allow_html=True)

    # ── ventaglio scenari
    st.markdown(f"<div style='font-size:1rem;font-weight:700;color:{C['text']};margin:18px 0 2px'>Scenari Monte Carlo · da oggi a 10 anni</div>",
                unsafe_allow_html=True)
    mode = st.radio("Mostra", ["Prezzo atteso", "Free cash flow (FCFF)", "Ricavi"], horizontal=True, key=k("paths"),
                    label_visibility="collapsed")
    if mode == "Prezzo atteso":
        st.plotly_chart(chart_value_paths(f, sim, h), use_container_width=True, key=k("paths_chart"))
    else:
        metric = "rev" if mode == "Ricavi" else "fcff"
        st.plotly_chart(chart_paths(f, sim, metric, 1e9, " mld"), use_container_width=True, key=k("paths_chart"))

    try:
        from modules.nexus_formule import card_dcf
        card_dcf(f, sim, a)
    except Exception:
        pass
    st.plotly_chart(chart_distribution(f, sim, h), use_container_width=True, key=k("dist"))
    st.markdown(_scen_table(f, sim, h), unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.1, 1])
    with c1:
        base_t, rows_t = tornado(f, a, sim["drivers"])
        st.plotly_chart(chart_tornado(f, base_t, rows_t), use_container_width=True, key=k("tornado"))
    with c2:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown(_reverse_html(f, a, reverse_dcf(f, a), sim), unsafe_allow_html=True)

    ws, gs, Z = sensitivity(f, a)
    st.plotly_chart(chart_sensitivity(f, ws, gs, Z), use_container_width=True, key=k("sens"))
    try:
        fig3, Z3, ws3, ms3 = chart_value_surface(f, a)
        from modules.macro_quant import CFG3D, HINT3D
        st.plotly_chart(fig3, use_container_width=True, config=CFG3D, key=k("surf3d"))
        st.markdown(HINT3D, unsafe_allow_html=True)
        from modules.nexus_formule import card_superficie_dcf
        card_superficie_dcf(f, a, Z3, ws3, ms3)
    except Exception as ex:
        st.caption(f"Superficie del valore non disponibile: {ex}")

    with st.expander("📋 Modello completo · proiezione 10 anni (scenario base)"):
        st.markdown(_model_table(f, sim, a), unsafe_allow_html=True)
    with st.expander("🧮 Costruzione del WACC"):
        st.markdown(_wacc_html(f, w, a), unsafe_allow_html=True)
    with st.expander("🧠 Metodo e limiti"):
        st.markdown(
            "- **Driver, non estrapolazione.** Il free cash flow nasce da ricavi × margine − tasse − reinvestimento, "
            "quindi crescere costa capitale (sales-to-capital) e i margini ciclici vengono normalizzati.\n"
            "- **Crescita.** Anni 1-2 dal consenso degli analisti; dal 3° anno l'extra-crescita decade e converge "
            "alla crescita terminale entro il 10°, senza salti.\n"
            "- **Terminale coerente.** Il reinvestimento a regime è g/ROIC: crescere nel lungo periodo richiede investimenti.\n"
            "- **Monte Carlo correlato.** 5.000 scenari su 7 ipotesi: crescita, margini e ROIC si muovono insieme "
            "(i buoni scenari tendono ad arrivare insieme), WACC e crescita terminale sono legati ai tassi.\n"
            "- **Prezzo atteso nel tempo.** Ogni scenario parte dal prezzo di mercato di oggi e si avvicina al proprio "
            "valore intrinseco: lo scarto tra prezzo e valore si dimezza ogni 2,5 anni (ordine di grandezza osservato "
            "negli studi sulla mean reversion delle valutazioni). Le scadenze sono calcolate dal giorno in cui apri la pagina.\n"
            "- **Limiti.** Il fair value è un valore intrinseco, non una previsione di prezzo: il mercato può "
            "restare lontano dal valore per anni. Il risultato è buono quanto le ipotesi, per questo conviene "
            "guardare il reverse DCF e la sensitività prima del singolo numero.")
