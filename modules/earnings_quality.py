"""
NEXUS — Qualità degli utili
Gli utili contabili si possono "aggiustare"; la cassa molto meno. Questa scheda controlla:
- Beneish M-score (8 indici): probabilità che i conti siano gonfiati
- accruals di Sloan: quanto dell'utile non è ancora diventato cassa
- conversione in cassa: cash flow operativo e free cash flow rispetto all'utile netto
- compensi in azioni (SBC): costo reale per gli azionisti, FCF "vero" al netto delle SBC
- diluizione: andamento del numero di azioni
- capitale circolante: giorni di incasso (DSO) e di magazzino (DIO) — crediti e scorte che crescono più dei ricavi sono un campanello
- voci straordinarie e aliquota fiscale
"""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from modules.dcf_pro import C, _it, _pct, _lbl, _layout, _hex_rgba, _f, _big
from modules.ticker_tools import cur_symbol

FIN_SECTORS = {"Financial Services", "Financials"}


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def load_statements(ticker):
    t = yf.Ticker(ticker)
    out = {}
    for k, attr in (("inc", "income_stmt"), ("bs", "balance_sheet"), ("cf", "cashflow"),
                    ("qinc", "quarterly_income_stmt"), ("qcf", "quarterly_cashflow")):
        try:
            v = getattr(t, attr)
            out[k] = v if isinstance(v, pd.DataFrame) and not v.empty else None
        except Exception:
            out[k] = None
    try:
        d = t.dividends
        out["div"] = d if isinstance(d, pd.Series) and len(d) else None
    except Exception:
        out["div"] = None
    return out


def row(df, names):
    """Serie annuale (vecchio → recente) della prima voce trovata; None se assente."""
    if df is None:
        return None
    for n in names:
        if n in df.index:
            s = df.loc[n]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[0]
            s = pd.to_numeric(s, errors="coerce")
            try:
                s.index = pd.to_datetime(s.index)
            except Exception:
                pass
            s = s.sort_index().dropna()
            if len(s):
                return s
    return None


def years_of(*series):
    idx = None
    for s in series:
        if s is None:
            continue
        idx = s.index if idx is None else idx.union(s.index)
    return sorted(idx) if idx is not None else []


def _v(s, d):
    if s is None or d not in s.index:
        return None
    return _f(s[d])


def _div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


# ══════════════════════════════════════════════════════════════════
#  CALCOLI
# ══════════════════════════════════════════════════════════════════
def extract(S):
    inc, bs, cf = S.get("inc"), S.get("bs"), S.get("cf")
    X = dict(
        rev=row(inc, ["Total Revenue", "Operating Revenue"]),
        cogs=row(inc, ["Cost Of Revenue", "Reconciled Cost Of Revenue"]),
        gp=row(inc, ["Gross Profit"]),
        sga=row(inc, ["Selling General And Administration", "Selling General Administrative"]),
        ni=row(inc, ["Net Income Common Stockholders", "Net Income", "Net Income From Continuing Operation Net Minority Interest"]),
        pretax=row(inc, ["Pretax Income"]),
        tax=row(inc, ["Tax Provision"]),
        unusual=row(inc, ["Total Unusual Items", "Total Unusual Items Excluding Goodwill"]),
        dil_sh=row(inc, ["Diluted Average Shares"]),
        ar=row(bs, ["Accounts Receivable", "Receivables", "Gross Accounts Receivable"]),
        inv=row(bs, ["Inventory"]),
        ap=row(bs, ["Accounts Payable", "Payables"]),
        ca=row(bs, ["Current Assets"]),
        cl=row(bs, ["Current Liabilities"]),
        ppe=row(bs, ["Net PPE"]),
        ta=row(bs, ["Total Assets"]),
        ltd=row(bs, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"]),
        sh=row(bs, ["Ordinary Shares Number", "Share Issued"]),
        cfo=row(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]),
        capex=row(cf, ["Capital Expenditure"]),
        dep=row(cf, ["Depreciation And Amortization", "Depreciation Amortization Depletion", "Reconciled Depreciation"]),
        sbc=row(cf, ["Stock Based Compensation"]),
    )
    if X["dep"] is None:
        X["dep"] = row(inc, ["Reconciled Depreciation"])
    if X["gp"] is None and X["rev"] is not None and X["cogs"] is not None:
        X["gp"] = (X["rev"] - X["cogs"]).dropna()
    if X["cogs"] is None and X["rev"] is not None and X["gp"] is not None:
        X["cogs"] = (X["rev"] - X["gp"]).dropna()
    return X


BENEISH_W = dict(DSRI=0.920, GMI=0.528, AQI=0.404, SGI=0.892, DEPI=0.115, SGAI=-0.172, TATA=4.679, LVGI=-0.327)
BENEISH_DESC = {
    "DSRI": ("Crediti / ricavi", "crediti che crescono più delle vendite: ricavi registrati ma non incassati"),
    "GMI": ("Margine lordo", ">1 = margine in calo: pressione a 'sistemare' i numeri"),
    "AQI": ("Qualità degli attivi", "più costi capitalizzati come attivi immateriali invece che spesati"),
    "SGI": ("Crescita ricavi", "crescere forte non è manipolare, ma crea pressione a mantenere il ritmo"),
    "DEPI": ("Ammortamenti", ">1 = ammortamenti rallentati per gonfiare l'utile"),
    "SGAI": ("Spese commerciali e generali", "spese che crescono più dei ricavi"),
    "TATA": ("Accruals totali", "utile non sostenuto da cassa (l'indice più pesante)"),
    "LVGI": ("Leva", "più debito: covenant più vicini"),
}


def beneish(X, d1, d0):
    """M-score per l'anno d1 rispetto a d0. Componenti mancanti = 1 (neutro, segnalati)."""
    v = lambda k, d: _v(X[k], d)
    comp, imputed = {}, []
    rev1, rev0 = v("rev", d1), v("rev", d0)
    if not rev1 or not rev0:
        return None
    ar1, ar0 = v("ar", d1), v("ar", d0)
    comp["DSRI"] = _div(_div(ar1, rev1), _div(ar0, rev0))
    gm1, gm0 = _div(v("gp", d1), rev1), _div(v("gp", d0), rev0)
    comp["GMI"] = _div(gm0, gm1) if gm1 and gm1 > 0 and gm0 and gm0 > 0 else None
    ta1, ta0 = v("ta", d1), v("ta", d0)
    ca1, ca0, pp1, pp0 = v("ca", d1), v("ca", d0), v("ppe", d1), v("ppe", d0)
    if None not in (ta1, ta0, ca1, ca0, pp1, pp0) and ta1 and ta0:
        q1, q0 = 1 - (ca1 + pp1) / ta1, 1 - (ca0 + pp0) / ta0
        comp["AQI"] = q1 / q0 if q0 > 0.01 else None
    else:
        comp["AQI"] = None
    comp["SGI"] = rev1 / rev0
    dp1, dp0 = v("dep", d1), v("dep", d0)
    if None not in (dp1, dp0, pp1, pp0) and (dp1 + pp1) > 0 and (dp0 + pp0) > 0 and dp1 > 0:
        comp["DEPI"] = (dp0 / (dp0 + pp0)) / (dp1 / (dp1 + pp1))
    else:
        comp["DEPI"] = None
    comp["SGAI"] = _div(_div(v("sga", d1), rev1), _div(v("sga", d0), rev0))
    ni1, cfo1 = v("ni", d1), v("cfo", d1)
    comp["TATA"] = (ni1 - cfo1) / ta1 if None not in (ni1, cfo1, ta1) and ta1 else None
    cl1, cl0 = v("cl", d1), v("cl", d0)
    lt1, lt0 = v("ltd", d1) or 0.0, v("ltd", d0) or 0.0
    if None not in (cl1, cl0, ta1, ta0) and ta1 and ta0 and (cl0 + lt0) > 0:
        comp["LVGI"] = ((cl1 + lt1) / ta1) / ((cl0 + lt0) / ta0)
    else:
        comp["LVGI"] = None
    for k in list(comp):
        x = comp[k]
        if x is None or not math.isfinite(x):
            imputed.append(k)
            comp[k] = 0.0 if k == "TATA" else 1.0
        else:
            comp[k] = float(np.clip(x, -5, 5) if k == "TATA" else np.clip(x, 0, 5))
    m = -4.84 + sum(BENEISH_W[k] * comp[k] for k in BENEISH_W)
    return dict(m=m, comp=comp, imputed=imputed, year=d1)


def analyse(S):
    X = extract(S)
    yrs = years_of(X["rev"], X["ni"], X["cfo"])
    rows = []
    for i, d in enumerate(yrs):
        g = lambda k: _v(X[k], d)
        rev, ni, cfo, capex, sbc, ta = g("rev"), g("ni"), g("cfo"), g("capex"), g("sbc"), g("ta")
        fcf = cfo + capex if cfo is not None and capex is not None else None
        prev = yrs[i - 1] if i else None
        ta0 = _v(X["ta"], prev) if prev else None
        avg_ta = (ta + ta0) / 2 if ta and ta0 else ta
        cogs = g("cogs")
        r = dict(date=d, rev=rev, ni=ni, cfo=cfo, fcf=fcf, sbc=sbc,
                 accruals=(ni - cfo) / avg_ta if None not in (ni, cfo) and avg_ta else None,
                 cfo_ni=cfo / ni if cfo is not None and ni and ni > 0 else None,
                 fcf_ni=fcf / ni if fcf is not None and ni and ni > 0 else None,
                 sbc_rev=sbc / rev if sbc is not None and rev else None,
                 sbc_fcf=sbc / fcf if sbc is not None and fcf and fcf > 0 else None,
                 fcf_ex_sbc=(fcf - sbc) if fcf is not None and sbc is not None else fcf,
                 dso=g("ar") / rev * 365 if g("ar") is not None and rev else None,
                 dio=g("inv") / cogs * 365 if g("inv") is not None and cogs and cogs > 0 else None,
                 dpo=g("ap") / cogs * 365 if g("ap") is not None and cogs and cogs > 0 else None,
                 shares=g("sh") or g("dil_sh"),
                 unusual=g("unusual") / g("pretax") if g("unusual") is not None and g("pretax") and g("pretax") > 0 else None,
                 tax_rate=g("tax") / g("pretax") if g("tax") is not None and g("pretax") and g("pretax") > 0 else None)
        rows.append(r)
    df = pd.DataFrame(rows).set_index("date").apply(pd.to_numeric, errors="coerce") if rows else pd.DataFrame()
    ms = []
    for d0, d1 in zip(yrs[:-1], yrs[1:]):
        b = beneish(X, d1, d0)
        if b:
            ms.append(b)
    return X, df, ms


def checks(df, ms):
    """Semafori: (titolo, valore, stato 'ok'/'warn'/'bad'/'na', spiegazione)."""
    out = []
    if df.empty:
        return out
    last = df.iloc[-1]
    # Beneish
    if ms:
        m = ms[-1]["m"]
        st_ = "bad" if m > -1.78 else "warn" if m > -2.22 else "ok"
        out.append(("Beneish M-score", _it(m, 2), st_, "sotto −2,22 tranquillo · tra −2,22 e −1,78 zona grigia · sopra −1,78 profilo da manipolatore"))
    # accruals
    a = last.get("accruals")
    if a is not None and np.isfinite(a):
        st_ = "bad" if a > 0.10 else "warn" if a > 0.05 else "ok"
        out.append(("Accruals di Sloan", _pct(a, 1), st_, "utile − cassa operativa, su attivo medio: oltre +10% l'utile è poco 'cassa'"))
    # conversione 3 anni
    tail = df.tail(3)
    ni3, cfo3, fcf3 = tail["ni"].sum(), tail["cfo"].sum(), tail["fcf"].sum(min_count=1)
    if ni3 and ni3 > 0 and np.isfinite(cfo3):
        c = cfo3 / ni3
        out.append(("Cassa operativa / utile (3 anni)", _it(c, 2) + "×", "ok" if c >= 1 else "warn" if c >= 0.8 else "bad",
                    "sopra 1× l'utile si trasforma in cassa; sotto 0,8× l'utile 'esiste solo sulla carta'"))
    if ni3 and ni3 > 0 and fcf3 is not None and np.isfinite(fcf3):
        c = fcf3 / ni3
        out.append(("Free cash flow / utile (3 anni)", _it(c, 2) + "×", "ok" if c >= 0.8 else "warn" if c >= 0.4 else "bad",
                    "quanto resta dopo gli investimenti: basso nelle fasi di forte espansione (capex), non per forza un male"))
    s = last.get("sbc_rev")
    if s is not None and np.isfinite(s):
        out.append(("Compensi in azioni / ricavi", _pct(s, 1), "ok" if s < 0.03 else "warn" if s < 0.08 else "bad",
                    "costo vero per gli azionisti, spesso escluso dagli utili 'adjusted'"))
    sh = df["shares"].dropna()
    if len(sh) >= 2 and sh.iloc[0] > 0:
        n = (sh.index[-1] - sh.index[0]).days / 365.25
        if n > 0.8:
            g = (sh.iloc[-1] / sh.iloc[0]) ** (1 / n) - 1
            out.append(("Variazione azioni / anno", _pct(g, 1, True), "ok" if g <= 0.005 else "warn" if g <= 0.025 else "bad",
                        "positiva = diluizione (la tua fetta si riduce) · negativa = riacquisti"))
    for k, lab in (("dso", "Giorni di incasso (DSO)"), ("dio", "Giorni di magazzino (DIO)")):
        x = df[k].dropna()
        if len(x) >= 2 and x.iloc[-2] > 0:
            ch = x.iloc[-1] / x.iloc[-2] - 1
            out.append((lab, f"{_it(x.iloc[-1], 0)} gg", "ok" if ch < 0.10 else "warn" if ch < 0.25 else "bad",
                        f"{'+' if ch >= 0 else ''}{_it(ch * 100, 0)}% sull'anno prima: se sale molto, crediti o scorte crescono più delle vendite"))
    u = last.get("unusual")
    if u is not None and np.isfinite(u):
        out.append(("Voci straordinarie / utile ante imposte", _pct(u, 1, True), "ok" if abs(u) < 0.05 else "warn" if abs(u) < 0.15 else "bad",
                    "utili o perdite una tantum: più pesano, meno l'utile è ripetibile"))
    t = last.get("tax_rate")
    if t is not None and np.isfinite(t):
        out.append(("Aliquota fiscale effettiva", _pct(t, 1), "ok" if 0.1 <= t <= 0.32 else "warn",
                    "molto bassa = utile gonfiato da benefici fiscali che possono sparire"))
    return out


def quality_score(chk):
    pts = {"ok": 1.0, "warn": 0.5, "bad": 0.0}
    v = [pts[s] for _, _, s, _ in chk if s in pts]
    return round(100 * np.mean(v)) if v else None


# ══════════════════════════════════════════════════════════════════
#  GRAFICI
# ══════════════════════════════════════════════════════════════════
def chart_cash(df, sym):
    x = [d.strftime("%Y") for d in df.index]
    fig = go.Figure()
    for k, lab, col in (("ni", "Utile netto", C["accent"]), ("cfo", "Cash flow operativo", C["green"]),
                        ("fcf", "Free cash flow", C["violet"]), ("fcf_ex_sbc", "FCF al netto delle SBC", C["amber"])):
        y = df[k].values / 1e9
        fig.add_trace(go.Bar(x=x, y=y, name=lab, marker=dict(color=col, line=dict(width=0)),
                             hovertemplate=f"{lab} %{{x}}: {sym}%{{y:,.2f}} mld<extra></extra>"))
    _layout(fig, 360, "Utile contabile contro cassa vera (miliardi)", legend=True)
    fig.update_layout(barmode="group", bargap=0.25, legend=dict(orientation="h", yanchor="top", y=-0.1, x=0), margin_b=50)
    fig.update_xaxes(type="category")
    return fig


def chart_beneish(ms):
    last = ms[-1]
    ks = list(BENEISH_W)
    contrib = [BENEISH_W[k] * (last["comp"][k] - (0 if k == "TATA" else 1)) for k in ks]
    cols = [C["red"] if c > 0 else C["green"] for c in contrib]
    labels = [f"{k} · {BENEISH_DESC[k][0]}" + (" (n.d.)" if k in last["imputed"] else "") for k in ks]
    fig = go.Figure(go.Bar(y=labels, x=contrib, orientation="h", marker=dict(color=cols),
                           text=[f"{last['comp'][k]:.2f}" for k in ks], textposition="outside", cliponaxis=False,
                           textfont=dict(color=C["muted"], size=11),
                           hovertemplate="%{y}<br>spinta sull'M-score: %{x:+.3f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=C["dim"], width=1))
    lo, hi = min(min(contrib), 0), max(max(contrib), 0)
    pad = (hi - lo) * 0.28 + 0.02
    fig.update_xaxes(range=[lo - pad, hi + pad])
    _layout(fig, 340, f"M-score {last['year'].year}: cosa lo spinge (rosso = verso il rischio)")
    fig.update_yaxes(autorange="reversed")
    return fig


def chart_wc(df):
    x = [d.strftime("%Y") for d in df.index]
    fig = go.Figure()
    for k, lab, col in (("dso", "Giorni di incasso (DSO)", C["accent"]), ("dio", "Giorni di magazzino (DIO)", C["amber"]),
                        ("dpo", "Giorni di pagamento (DPO)", C["violet"])):
        y = df[k]
        if y.notna().sum() >= 2:
            fig.add_trace(go.Scatter(x=x, y=y.values, name=lab, mode="lines+markers", line=dict(color=col, width=2),
                                     hovertemplate=f"{lab} %{{x}}: %{{y:.0f}} gg<extra></extra>"))
    if not fig.data:
        return None
    _layout(fig, 320, "Capitale circolante in giorni", legend=True)
    fig.update_xaxes(type="category")
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.12, x=0), margin_b=50)
    return fig


def chart_shares(df):
    sh = df["shares"].dropna()
    if len(sh) < 2:
        return None
    x = [d.strftime("%Y") for d in sh.index]
    ch = sh.pct_change() * 100
    fig = go.Figure(go.Bar(x=x, y=sh.values / 1e6, marker=dict(color=C["accent"]), name="Azioni (milioni)",
                           text=[("" if not np.isfinite(c) else f"{c:+.1f}%") for c in ch.values], textposition="outside",
                           cliponaxis=False, textfont=dict(color=C["muted"], size=11),
                           hovertemplate="%{x}: %{y:,.0f} mln di azioni<extra></extra>"))
    lo = float(sh.min() / 1e6)
    fig.update_yaxes(range=[lo * 0.9, float(sh.max() / 1e6) * 1.06])
    _layout(fig, 320, "Numero di azioni (milioni) e variazione annua")
    fig.update_xaxes(type="category")
    return fig


def _light(stt):
    return {"ok": C["green"], "warn": C["amber"], "bad": C["red"]}.get(stt, C["dim"])


# ══════════════════════════════════════════════════════════════════
#  PAGINA
# ══════════════════════════════════════════════════════════════════
def render_quality_tab(ticker, data):
    info = data.get("info") or {}
    sym = cur_symbol(info.get("financial_currency") or info.get("currency"))
    with st.spinner("Analisi dei bilanci…"):
        S = load_statements(ticker)
    X, df, ms = analyse(S)
    if df.empty or df["ni"].notna().sum() < 2:
        st.warning("Bilanci insufficienti per valutare la qualità degli utili (servono almeno 2 anni di conto economico e cash flow).")
        return
    if info.get("sector") in FIN_SECTORS:
        st.info("Banche e assicurazioni hanno bilanci diversi (niente margine lordo, il 'circolante' è il loro mestiere): "
                "M-score, accruals e giorni di incasso qui non sono significativi. Guarda soprattutto diluizione e voci straordinarie.")
    chk = checks(df, ms)
    score = quality_score(chk)
    col = C["green"] if score and score >= 70 else C["amber"] if score and score >= 45 else C["red"]
    verdict = "UTILI DI BUONA QUALITÀ" if score and score >= 70 else "QUALITÀ MISTA" if score and score >= 45 else "UTILI DA VERIFICARE"
    m_last = ms[-1] if ms else None

    c1, c2 = st.columns([1, 2.2])
    with c1:
        m_txt = (f"<div style='margin-top:12px;font-size:0.8rem;color:{C['muted']}'>Beneish M-score {m_last['year'].year}: "
                 f"<b style='color:{_light('bad' if m_last['m'] > -1.78 else 'warn' if m_last['m'] > -2.22 else 'ok')}'>{_it(m_last['m'], 2)}</b>"
                 + (f"<br><span style='font-size:0.7rem;color:{C['dim']}'>indici non disponibili (messi neutri): {', '.join(m_last['imputed'])}</span>"
                    if m_last["imputed"] else "") + "</div>") if m_last else ""
        st.markdown(f"<div style='background:{C['card']};border:1px solid {col}55;border-radius:14px;padding:18px 20px;height:100%'>"
                    f"{_lbl('Punteggio qualità utili')}"
                    f"<div style='font-family:JetBrains Mono,monospace;font-size:2.4rem;font-weight:800;color:{col};line-height:1.1'>"
                    f"{score if score is not None else '—'}<span style='font-size:1rem;color:{C['dim']}'>/100</span></div>"
                    f"<div style='font-size:0.82rem;font-weight:700;letter-spacing:1px;color:{col};margin-top:4px'>{verdict}</div>"
                    f"{m_txt}</div>", unsafe_allow_html=True)
    with c2:
        rows = "".join(
            f"<div style='display:grid;grid-template-columns:14px 1.3fr 0.6fr 2.2fr;gap:10px;align-items:center;padding:7px 4px;"
            f"border-top:1px solid {C['border']}'>"
            f"<span style='width:10px;height:10px;border-radius:50%;background:{_light(s_)};display:inline-block'></span>"
            f"<span style='font-size:0.82rem;color:{C['text']}'>{t}</span>"
            f"<span style='font-family:JetBrains Mono,monospace;font-size:0.84rem;font-weight:700;color:{_light(s_)};text-align:right'>{v}</span>"
            f"<span style='font-size:0.72rem;color:{C['dim']}'>{d}</span></div>"
            for t, v, s_, d in chk)
        st.markdown(f"<div style='background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:10px 14px'>{rows}</div>",
                    unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_cash(df, sym), use_container_width=True, config={"displayModeBar": False})
    with c2:
        if m_last:
            st.plotly_chart(chart_beneish(ms), use_container_width=True, config={"displayModeBar": False})
    c1, c2 = st.columns(2)
    with c1:
        f = chart_wc(df)
        if f is not None:
            st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})
    with c2:
        f = chart_shares(df)
        if f is not None:
            st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})

    with st.expander("📋 Tabella anno per anno"):
        show = pd.DataFrame({
            "Ricavi": df["rev"].map(lambda v: _big(v, sym)),
            "Utile netto": df["ni"].map(lambda v: _big(v, sym)),
            "Cash flow operativo": df["cfo"].map(lambda v: _big(v, sym)),
            "Free cash flow": df["fcf"].map(lambda v: _big(v, sym)),
            "SBC": df["sbc"].map(lambda v: _big(v, sym)),
            "Accruals": df["accruals"].map(lambda v: _pct(v, 1)),
            "CFO / utile": df["cfo_ni"].map(lambda v: "—" if v is None or not np.isfinite(v) else _it(v, 2) + "×"),
            "DSO": df["dso"].map(lambda v: "—" if v is None or not np.isfinite(v) else _it(v, 0)),
            "DIO": df["dio"].map(lambda v: "—" if v is None or not np.isfinite(v) else _it(v, 0)),
        })
        show.index = [d.strftime("%Y") for d in df.index]
        st.dataframe(show.T, use_container_width=True)
        if ms:
            mt = pd.DataFrame({str(b["year"].year): {**{k: round(b["comp"][k], 3) for k in BENEISH_W}, "M-score": round(b["m"], 2)} for b in ms})
            st.markdown("**Beneish M-score — componenti per anno** (1 = neutro; TATA 0 = neutro)")
            st.dataframe(mt, use_container_width=True)
