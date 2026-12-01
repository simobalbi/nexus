"""
NEXUS — Allocazione del capitale
Dove finisce la cassa che l'azienda genera? Investimenti, acquisizioni, dividendi, riacquisti, rimborso del debito.
- shareholder yield (dividendi + riacquisti netti, e opzionalmente riduzione del debito) e FCF yield
- sostenibilità del dividendo: payout su utile e su free cash flow, crescita, anni consecutivi di aumenti
- capex rispetto agli ammortamenti: sta investendo per crescere o solo per mantenere?
- riacquisti contro compensi in azioni: i buyback riducono davvero le azioni o compensano solo le SBC?
- leva: debito netto / EBITDA nel tempo
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.dcf_pro import C, _it, _pct, _lbl, _layout, _hex_rgba, _f, _big
from modules.portfolio_risk import _kpi, _group
from modules.earnings_quality import load_statements, row, years_of, _v
from modules.ticker_tools import cur_symbol


def extract(S):
    inc, bs, cf = S.get("inc"), S.get("bs"), S.get("cf")
    neg = lambda s: (-s) if s is not None else None
    X = dict(
        cfo=row(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]),
        capex=neg(row(cf, ["Capital Expenditure"])),
        acq=neg(row(cf, ["Net Business Purchase And Sale", "Purchase Of Business"])),
        div=neg(row(cf, ["Cash Dividends Paid", "Common Stock Dividend Paid", "Payment Of Dividends"])),
        rep=neg(row(cf, ["Repurchase Of Capital Stock", "Common Stock Payments"])),
        iss=row(cf, ["Issuance Of Capital Stock", "Common Stock Issuance"]),
        debt_iss=row(cf, ["Issuance Of Debt", "Long Term Debt Issuance"]),
        debt_rep=neg(row(cf, ["Repayment Of Debt", "Long Term Debt Payments"])),
        net_debt_flow=row(cf, ["Net Issuance Payments Of Debt"]),
        dep=row(cf, ["Depreciation And Amortization", "Depreciation Amortization Depletion"]),
        sbc=row(cf, ["Stock Based Compensation"]),
        rev=row(inc, ["Total Revenue"]),
        ni=row(inc, ["Net Income Common Stockholders", "Net Income"]),
        ebitda=row(inc, ["EBITDA", "Normalized EBITDA"]),
        debt=row(bs, ["Total Debt"]),
        cash=row(bs, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"]),
        sh=row(bs, ["Ordinary Shares Number", "Share Issued"]),
    )
    yrs = years_of(X["cfo"], X["capex"], X["rev"])
    rows = []
    for d in yrs:
        g = lambda k: _v(X[k], d)
        cfo, capex = g("cfo"), g("capex")
        rep, iss = g("rep") or 0.0, g("iss") or 0.0
        ndf = g("net_debt_flow")
        if ndf is None and (g("debt_iss") is not None or g("debt_rep") is not None):
            ndf = (g("debt_iss") or 0.0) - (g("debt_rep") or 0.0)
        debt, cash, ebitda = g("debt"), g("cash"), g("ebitda")
        rows.append(dict(date=d, cfo=cfo, capex=capex, fcf=(cfo - capex) if cfo is not None and capex is not None else None,
                         acq=g("acq") or 0.0, div=g("div") or 0.0, buyback=rep - iss, rep=rep, iss=iss,
                         debt_paydown=-(ndf or 0.0), dep=g("dep"), sbc=g("sbc"), rev=g("rev"), ni=g("ni"),
                         nd_ebitda=(debt - cash) / ebitda if None not in (debt, cash, ebitda) and ebitda and ebitda > 0 else None,
                         net_debt=(debt - cash) if None not in (debt, cash) else None, shares=g("sh")))
    df = pd.DataFrame(rows).set_index("date").apply(pd.to_numeric, errors="coerce") if rows else pd.DataFrame()
    return df


def dividend_stats(divs, price):
    if divs is None or len(divs) == 0:
        return None
    d = divs.copy()
    idx = pd.to_datetime(d.index)
    d.index = idx.tz_localize(None) if getattr(idx, "tz", None) is not None else idx
    today = pd.Timestamp.today().normalize()
    ttm = float(d[d.index > today - pd.Timedelta(days=365)].sum())
    ann = d.groupby(d.index.year).sum()
    ann = ann[ann.index < today.year]          # anni completi
    out = dict(ttm=ttm, yld=ttm / price if price else None, annual=ann)
    if len(ann) >= 2:
        streak = 0
        for a, b in zip(ann.values[::-1][1:], ann.values[::-1][:-1]):
            if b > a * 1.001:
                streak += 1
            else:
                break
        out["streak"] = streak
        cuts = [(y, b / a - 1) for (y, b), a in zip(list(ann.items())[1:], ann.values[:-1]) if b < a * 0.95]
        out["cuts"] = cuts
        for n in (5, 10):
            if len(ann) > n and ann.iloc[-1 - n] > 0:
                out[f"cagr{n}"] = (ann.iloc[-1] / ann.iloc[-1 - n]) ** (1 / n) - 1
    return out


# ══════════════════════════════════════════════════════════════════
#  GRAFICI
# ══════════════════════════════════════════════════════════════════
def chart_uses(df, sym):
    x = [d.strftime("%Y") for d in df.index]
    fig = go.Figure()
    for k, lab, col in (("capex", "Investimenti (capex)", "#7C9BFF"), ("acq", "Acquisizioni", C["violet"]),
                        ("div", "Dividendi", C["green"]), ("buyback", "Riacquisti netti", C["amber"]),
                        ("debt_paydown", "Riduzione debito netto", "#F472B6")):
        y = df[k].fillna(0).values / 1e9
        if np.abs(y).sum() == 0:
            continue
        fig.add_trace(go.Bar(x=x, y=y, name=lab, marker=dict(color=col, line=dict(width=0)),
                             hovertemplate=f"{lab} %{{x}}: {sym}%{{y:,.2f}} mld<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=df["cfo"].values / 1e9, name="Cash flow operativo", mode="lines+markers",
                             line=dict(color="#F8FAFC", width=2.5), marker=dict(size=8),
                             hovertemplate=f"Cash flow operativo %{{x}}: {sym}%{{y:,.2f}} mld<extra></extra>"))
    _layout(fig, 380, "Dove va la cassa: usi anno per anno contro cash flow operativo (miliardi)", legend=True)
    fig.update_layout(barmode="relative", bargap=0.3, legend=dict(orientation="h", yanchor="top", y=-0.1, x=0), margin_b=60)
    fig.update_xaxes(type="category")
    return fig


def chart_waterfall(df, sym):
    t = df.tail(4).fillna(0)
    n = len(t)
    items = [("Cash flow<br>operativo", t["cfo"].sum()), ("Capex", -t["capex"].sum()), ("Acquisi-<br>zioni", -t["acq"].sum()),
             ("Dividendi", -t["div"].sum()), ("Riacquisti<br>netti", -t["buyback"].sum()), ("Debito<br>netto", -t["debt_paydown"].sum())]
    items = [(a, b) for a, b in items if abs(b) > 1e6 or a.startswith("Cash flow")]
    rest = sum(b for _, b in items)
    fig = go.Figure(go.Waterfall(
        x=[a for a, _ in items] + ["Resta in<br>cassa"], y=[b / 1e9 for _, b in items] + [rest / 1e9],
        measure=["absolute"] + ["relative"] * (len(items) - 1) + ["total"],
        increasing=dict(marker=dict(color=C["green"])), decreasing=dict(marker=dict(color=C["red"])),
        totals=dict(marker=dict(color=C["accent"])), connector=dict(line=dict(color=C["border"])),
        text=[f"{b / 1e9:+,.1f}" for _, b in items] + [f"{rest / 1e9:,.1f}"], textposition="outside", cliponaxis=False,
        textfont=dict(color=C["text"], size=11),
        hovertemplate=f"%{{x}}: {sym}%{{y:,.2f}} mld<extra></extra>"))
    _layout(fig, 380, f"Ultimi {n} anni sommati: da dove viene e dove va la cassa (miliardi)")
    fig.update_xaxes(tickangle=0, tickfont=dict(size=10))
    return fig


def chart_dividend(ds, sym):
    a = ds["annual"]
    if a is None or len(a) < 2:
        return None
    g = a.pct_change() * 100
    fig = go.Figure(go.Bar(x=[str(y) for y in a.index], y=a.values, marker=dict(color=[C["red"] if (v is not None and v < -5) else C["green"] for v in g.values]),
                           text=[("" if not np.isfinite(v) else f"{v:+.0f}%") for v in g.values], textposition="outside", cliponaxis=False,
                           textfont=dict(color=C["muted"], size=10),
                           hovertemplate=f"%{{x}}: {sym}%{{y:.3f}} per azione<extra></extra>"))
    fig.update_yaxes(range=[0, float(a.max()) * 1.18])
    _layout(fig, 320, "Dividendo per azione (anni completi) e crescita annua")
    fig.update_xaxes(type="category")
    return fig


def chart_leverage(df):
    s = df["nd_ebitda"].dropna()
    if len(s) < 2:
        return None
    x = [d.strftime("%Y") for d in s.index]
    fig = go.Figure(go.Scatter(x=x, y=s.values, mode="lines+markers+text", line=dict(color=C["amber"], width=2.4), marker=dict(size=8),
                               text=[f"{v:.1f}×" for v in s.values], textposition="top center", textfont=dict(color=C["text"], size=11),
                               hovertemplate="%{x}: %{y:.2f}× EBITDA<extra></extra>"))
    for y, lab, col in ((0, "cassa netta sotto lo zero", C["green"]), (2.5, "soglia di attenzione 2,5×", C["red"])):
        fig.add_hline(y=y, line=dict(color=col, width=1, dash="dot"), annotation_text=lab, annotation_position="bottom right",
                      annotation_font=dict(color=col, size=10))
    lo, hi = float(min(s.min(), 0)), float(max(s.max(), 2.8))
    fig.update_yaxes(range=[lo - 0.4, hi + 0.5], ticksuffix="×")
    _layout(fig, 320, "Debito netto / EBITDA")
    fig.update_xaxes(type="category")
    return fig


# ══════════════════════════════════════════════════════════════════
#  PAGINA
# ══════════════════════════════════════════════════════════════════
def render_capital_tab(ticker, data):
    info = data.get("info") or {}
    sym_f = cur_symbol(info.get("financial_currency") or info.get("currency"))
    sym = cur_symbol(info.get("currency"))
    price, mcap = _f(info.get("current_price")), _f(info.get("market_cap"))
    with st.spinner("Analisi dei flussi di cassa…"):
        S = load_statements(ticker)
    df = extract(S)
    if df.empty or df["cfo"].notna().sum() < 2:
        st.warning("Rendiconto finanziario insufficiente per analizzare l'allocazione del capitale.")
        return
    ds = dividend_stats(S.get("div"), price)
    fx_ok = (info.get("financial_currency") or info.get("currency")) == info.get("currency")
    last = df.iloc[-1]
    t3 = df.tail(3)

    def y_(v):
        return v / mcap if v is not None and np.isfinite(v) and mcap and fx_ok else None

    div_y = ds["yld"] if ds and ds.get("yld") is not None else y_(last["div"])
    bb_y = y_(t3["buyback"].mean())
    dp_y = y_(t3["debt_paydown"].mean())
    fcf_y = y_(last["fcf"])
    sh_y = (div_y or 0) + (bb_y or 0) if (div_y is not None or bb_y is not None) else None
    payout_fcf = t3["div"].sum() / t3["fcf"].sum() if t3["fcf"].sum() > 0 else None
    payout_ni = t3["div"].sum() / t3["ni"].sum() if t3["ni"].sum() > 0 else None
    total_payout = (t3["div"].sum() + t3["buyback"].sum()) / t3["fcf"].sum() if t3["fcf"].sum() > 0 else None
    capex_da = t3["capex"].sum() / t3["dep"].sum() if t3["dep"].sum() > 0 else None
    capex_rev = t3["capex"].sum() / t3["rev"].sum() if t3["rev"].sum() > 0 else None
    sbc3, rep3 = t3["sbc"].sum(), t3["rep"].sum()
    sh = df["shares"].dropna()
    sh_ch = (sh.iloc[-1] / sh.iloc[0]) ** (1 / max((sh.index[-1] - sh.index[0]).days / 365.25, 0.5)) - 1 if len(sh) >= 2 else None

    G, R_, A, B = C["green"], C["red"], C["accent"], C["amber"]
    ret = [
        _kpi("Shareholder yield", _pct(sh_y, 2), "dividendi + riacquisti netti (media 3 anni) / capitalizzazione", G if sh_y and sh_y > 0.03 else C["text"]),
        _kpi("Dividend yield", _pct(div_y, 2), f"ultimi 12 mesi {sym}{_it(ds['ttm'], 2)} per azione" if ds and ds.get("ttm") else ""),
        _kpi("Buyback yield netto", _pct(bb_y, 2), "riacquisti − nuove emissioni, media 3 anni", G if bb_y and bb_y > 0 else R_ if bb_y and bb_y < 0 else C["text"]),
        _kpi("Riduzione debito / cap.", _pct(dp_y, 2), "debito rimborsato netto (media 3 anni)", G if dp_y and dp_y > 0 else C["text"]),
        _kpi("FCF yield", _pct(fcf_y, 2), "free cash flow ultimo anno / capitalizzazione", G if fcf_y and fcf_y > 0.04 else C["text"]),
    ]
    sust = [
        _kpi("Payout su free cash flow", _pct(payout_fcf, 0), "dividendi / FCF (3 anni) · sotto 70% = sostenibile",
             G if payout_fcf is not None and payout_fcf < 0.7 else B if payout_fcf is not None and payout_fcf < 1 else R_ if payout_fcf else C["text"]),
        _kpi("Payout su utile", _pct(payout_ni, 0), "dividendi / utile netto (3 anni)"),
        _kpi("Distribuzione totale / FCF", _pct(total_payout, 0), "dividendi + riacquisti su FCF · >100% = si indebita o usa cassa",
             R_ if total_payout and total_payout > 1.1 else C["text"]),
        _kpi("Anni di aumenti consecutivi", str(ds.get("streak", 0)) if ds and "streak" in ds else "—",
             ("tagli: " + ", ".join(f"{y} ({c * 100:.0f}%)" for y, c in ds["cuts"][-3:])) if ds and ds.get("cuts") else "nessun taglio nello storico",
             G if ds and ds.get("streak", 0) >= 5 else C["text"]),
        _kpi("Crescita dividendo 5 / 10 anni", f"{_pct(ds.get('cagr5') if ds else None, 1)} / {_pct(ds.get('cagr10') if ds else None, 1)}", "tasso annuo composto"),
    ]
    inv = [
        _kpi("Capex / ammortamenti", (_it(capex_da, 2) + "×") if capex_da else "—", ">1,2× investe per crescere · ≈1× mantiene · <0,8× sotto-investe",
             A if capex_da and capex_da > 1.2 else R_ if capex_da and capex_da < 0.8 else C["text"]),
        _kpi("Capex / ricavi", _pct(capex_rev, 1), "intensità di capitale (media 3 anni)"),
        _kpi("Riacquisti vs compensi in azioni", f"{_big(rep3, sym_f).replace(' mld', '')} / {_big(sbc3, sym_f)}", "3 anni: se simili, i buyback compensano solo le SBC",
             G if rep3 and sbc3 and rep3 > sbc3 * 1.5 else B if rep3 and sbc3 and rep3 > 0 else C["text"]),
        _kpi("Variazione azioni / anno", _pct(sh_ch, 1, True), "negativa = la tua quota cresce", G if sh_ch is not None and sh_ch < -0.005 else R_ if sh_ch and sh_ch > 0.02 else C["text"]),
        _kpi("Debito netto / EBITDA", (_it(last["nd_ebitda"], 2) + "×") if np.isfinite(last["nd_ebitda"]) else "—",
             "negativo = più cassa che debito", R_ if np.isfinite(last["nd_ebitda"]) and last["nd_ebitda"] > 2.5 else G if np.isfinite(last["nd_ebitda"]) and last["nd_ebitda"] < 1 else C["text"]),
    ]
    st.markdown(_group("Quanto restituisce agli azionisti", "💰", ret, G) + _group("Sostenibilità del dividendo", "🧱", sust, B)
                + _group("Investimenti, diluizione e leva", "🏗️", inv, A), unsafe_allow_html=True)
    if not fx_ok:
        st.caption(f"Bilanci in {info.get('financial_currency')} e prezzo in {info.get('currency')}: i rendimenti su capitalizzazione "
                   "sono calcolati solo dove le valute coincidono.")

    # verdetto sintetico
    notes = []
    if payout_fcf is not None:
        notes.append("dividendo ben coperto dalla cassa" if payout_fcf < 0.7 else
                     "dividendo coperto ma con poco margine" if payout_fcf < 1 else "dividendo superiore al free cash flow: a rischio se non migliora")
    if capex_da:
        notes.append("fase di investimento per crescere" if capex_da > 1.2 else "investimenti di solo mantenimento" if capex_da > 0.8 else "investimenti sotto gli ammortamenti")
    if rep3 and sbc3:
        notes.append("riacquisti che riducono davvero le azioni" if (sh_ch is not None and sh_ch < -0.005) else "riacquisti che servono soprattutto a compensare i compensi in azioni")
    if notes:
        st.markdown(f"<div style='margin:10px 0 2px;font-size:0.86rem;color:{C['muted']}'>In sintesi: " + " · ".join(notes) + ".</div>",
                    unsafe_allow_html=True)

    c1, c2 = st.columns([1.5, 1])
    with c1:
        st.plotly_chart(chart_uses(df, sym_f), use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.plotly_chart(chart_waterfall(df, sym_f), use_container_width=True, config={"displayModeBar": False})
    c1, c2 = st.columns(2)
    with c1:
        f = chart_dividend(ds, sym) if ds else None
        if f is not None:
            st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Il titolo non paga dividendi (o lo storico non è disponibile).")
    with c2:
        f = chart_leverage(df)
        if f is not None:
            st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})
