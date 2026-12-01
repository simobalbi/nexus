"""
NEXUS · IL MIO PORTAFOGLIO REALE
=================================
Dalle operazioni vere (data, quantità, prezzo, commissioni) NEXUS ricostruisce giorno per giorno il portafoglio in EURO:
  · pesi attuali sul valore di mercato, prezzo medio di carico, guadagno latente e realizzato, dividendi, tasse 26%
  · due rendimenti: ponderato per il tempo (bravura nella scelta dei titoli) e ponderato per il denaro (XIRR: il tuo vero risultato)
  · portafoglio ombra: stessi soldi nelle stesse date in un ETF di riferimento
  · effetto cambio separato dal rendimento del titolo
  · rischio con i pesi veri: volatilità, perdita nel 5% dei casi peggiori, massima discesa, contributo al rischio, correlazioni
Il file delle operazioni resta solo sul Mac (data/portafoglio_operazioni.csv): non va mai su GitHub.
"""
import math
import os
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modules.nexus_flow as NF

ROOT = NF.ROOT
OPS = os.path.join(ROOT, "data", "portafoglio_operazioni.csv")
COLS = ["data", "ticker", "tipo", "quantità", "prezzo", "commissioni"]
BENCH = {"MSCI World in euro (SWDA.MI)": "SWDA.MI", "S&P 500 in euro (CSSPX.MI)": "CSSPX.MI", "FTSE MIB (ETFMIB.MI)": "ETFMIB.MI",
         "STOXX Europe 600 (MEUD.PA)": "MEUD.PA"}
FX_OF = {"USD": "EURUSD=X", "GBP": "EURGBP=X", "GBp": "EURGBP=X", "CHF": "EURCHF=X", "SEK": "EURSEK=X", "DKK": "EURDKK=X", "NOK": "EURNOK=X",
         "JPY": "EURJPY=X", "CAD": "EURCAD=X", "HKD": "EURHKD=X"}
PAL = ["#6384FF", "#8FA7FF", "#B7C6FF", "#4C6B92", "#9AA6B8", "#D9E2EC", "#7A8FB8", "#A3B8D9", "#5E78C4", "#C9D4E8", "#3E5A86", "#E5E9F0"]


# ════════════════════════════ dati ════════════════════════════
def load_ops():
    try:
        df = pd.read_csv(OPS, parse_dates=["data"])
        return df[COLS]
    except Exception:
        return pd.DataFrame([dict(data=pd.Timestamp("2025-01-15"), ticker="V", tipo="Acquisto", quantità=10.0, prezzo=290.0, commissioni=5.0)])[COLS]


def save_ops(df):
    os.makedirs(os.path.dirname(OPS), exist_ok=True)
    df = df.dropna(subset=["ticker", "data", "quantità", "prezzo"]).copy()
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df.sort_values("data").to_csv(OPS, index=False)


def currency_of(t):
    suf = t.split(".")[-1] if "." in t else ""
    return {"MI": "EUR", "DE": "EUR", "F": "EUR", "PA": "EUR", "AS": "EUR", "MC": "EUR", "BR": "EUR", "LS": "EUR", "VI": "EUR", "HE": "EUR", "IR": "EUR",
            "L": "GBp", "SW": "CHF", "ST": "SEK", "CO": "DKK", "OL": "NOK", "T": "JPY", "TO": "CAD", "HK": "HKD"}.get(suf, "USD")


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def prices(tickers, start):
    import yfinance as yf
    raw = yf.download(list(tickers), start=start, auto_adjust=False, progress=False, group_by="ticker", threads=True)
    out = {}
    for t in tickers:
        try:
            s = (raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw)["Close"].dropna()
            s.index = pd.DatetimeIndex(s.index).tz_localize(None)
            if len(s):
                out[t] = s
        except Exception:
            pass
    return out


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def corp_actions(t):
    try:
        import yfinance as yf
        tk = yf.Ticker(t)
        dv, sp = tk.dividends, tk.splits
        for x in (dv, sp):
            x.index = pd.DatetimeIndex(x.index).tz_localize(None)
        return dv, sp
    except Exception:
        return pd.Series(dtype=float), pd.Series(dtype=float)


# ════════════════════════════ ricostruzione ════════════════════════════
def xirr(dates, flows):
    """Rendimento annuo ponderato per il denaro: il tasso che azzera il valore attuale di tutti i flussi."""
    t0 = dates[0]
    yrs = np.array([(d - t0).days / 365.25 for d in dates])
    f = np.array(flows, float)
    npv = lambda r: np.sum(f / (1 + r) ** yrs)
    lo, hi = -0.99, 10.0
    if npv(lo) * npv(hi) > 0:
        return np.nan
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def rebuild(ops, bench):
    ops = ops.dropna(subset=["ticker", "data", "quantità", "prezzo"]).copy()
    ops["data"] = pd.to_datetime(ops["data"]).dt.normalize()
    ops["ticker"] = ops["ticker"].str.upper().str.strip()
    for c_ in ("quantità", "prezzo", "commissioni"):
        ops[c_] = pd.to_numeric(ops[c_], errors="coerce").astype(float)
    ops["commissioni"] = ops["commissioni"].fillna(0.0)
    ops["segno"] = np.where(ops["tipo"].astype(str).str.lower().str.startswith("v"), -1.0, 1.0)
    tick = sorted(ops["ticker"].unique())
    ccy = {t: currency_of(t) for t in tick}
    fxs = sorted({FX_OF[c] for c in ccy.values() if c in FX_OF})
    start = (ops["data"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    hist_start = min(pd.Timestamp(start), pd.Timestamp.today() - pd.Timedelta(days=800)).strftime("%Y-%m-%d")
    P = prices(tuple(tick + fxs + [bench]), hist_start)
    missing = [t for t in tick if t not in P]
    idx = pd.bdate_range(pd.Timestamp(start), pd.Timestamp.today().normalize())
    fx = {}
    for t in tick:
        c = ccy[t]
        if c == "EUR":
            fx[t] = pd.Series(1.0, index=idx)
        elif c in FX_OF and FX_OF[c] in P:
            r = P[FX_OF[c]].reindex(idx).ffill().bfill()
            fx[t] = (1 / r) / (100 if c == "GBp" else 1)
        else:
            fx[t] = pd.Series(np.nan, index=idx)
    # frazionamenti: porto quantità e prezzi delle operazioni passate sulla scala di oggi
    for t in tick:
        _, sp = corp_actions(t)
        if len(sp):
            for dt, ratio in sp.items():
                m = (ops["ticker"] == t) & (ops["data"] < dt)
                ops.loc[m, "quantità"] *= ratio; ops.loc[m, "prezzo"] /= ratio
    Q = pd.DataFrame(0.0, index=idx, columns=tick)
    flows = pd.Series(0.0, index=idx)           # soldi che entrano (+) o escono (−) dal portafoglio, in euro
    xdates, xflows = [], []
    lots = {t: [0.0, 0.0] for t in tick}       # quantità, costo totale in euro (metodo del prezzo medio di carico, come le banche italiane)
    realized = {t: 0.0 for t in tick}
    for _, o in ops.sort_values("data").iterrows():
        t, d = o["ticker"], o["data"]
        d_ = idx[idx.searchsorted(d)] if d <= idx[-1] else idx[-1]
        fxd = float(fx[t].get(d_, np.nan)) if t in fx else np.nan
        amt = o["quantità"] * o["prezzo"] * fxd
        fee = o["commissioni"]
        Q.loc[d_:, t] += o["segno"] * o["quantità"]
        if o["segno"] > 0:
            lots[t][0] += o["quantità"]; lots[t][1] += amt + fee
            flows[d_] += amt + fee; xdates.append(d); xflows.append(-(amt + fee))
        else:
            q0, c0 = lots[t]
            avg = c0 / q0 if q0 else 0
            realized[t] += amt - fee - avg * o["quantità"]
            lots[t][0] -= o["quantità"]; lots[t][1] -= avg * o["quantità"]
            flows[d_] -= amt - fee; xdates.append(d); xflows.append(amt - fee)
    PX = pd.DataFrame({t: P[t].reindex(idx).ffill() for t in tick if t in P}).reindex(columns=tick)
    FXM = pd.DataFrame(fx).reindex(columns=tick)
    V_pos = (Q * PX * FXM)
    # dividendi lordi, tenuti come liquidità nel portafoglio
    div_cash = pd.Series(0.0, index=idx)
    div_by = {t: 0.0 for t in tick}
    for t in tick:
        dv, _ = corp_actions(t)
        for dt, a in dv.items():
            if dt < idx[0] or dt > idx[-1]:
                continue
            d_ = idx[min(idx.searchsorted(dt), len(idx) - 1)]
            q = float(Q[t].shift(1).fillna(0).get(d_, 0))
            if q > 0:
                v = q * a * float(FXM[t].get(d_, np.nan))
                if not np.isnan(v):
                    div_cash[d_] += v; div_by[t] += v
    V = V_pos.sum(axis=1, min_count=1).fillna(0) + div_cash.cumsum()
    # rendimento ponderato per il tempo (i flussi entrano a fine giornata)
    prevV = V.shift(1)
    r = ((V - flows) / prevV - 1).where(prevV > 0)
    twr = (1 + r.fillna(0)).cumprod()
    # portafoglio ombra: stessi flussi nell'ETF di riferimento
    B = P[bench].reindex(idx).ffill().bfill() if bench in P else None
    shadow = None
    if B is not None:
        units = (flows / B).cumsum()
        shadow = units * B
    invested = flows.cumsum()
    today = idx[-1]
    xd, xf = xdates + [today], xflows + [float(V.iloc[-1])]
    irr = xirr(xd, xf)
    irr_sh = xirr(xd, xflows + [float(shadow.iloc[-1])]) if shadow is not None else np.nan
    # posizioni
    rows = []
    last = {t: (float(PX[t].dropna().iloc[-1]) if t in PX and PX[t].notna().any() else np.nan) for t in tick}
    for t in tick:
        q, c = lots[t]
        if q <= 1e-9 and abs(realized[t]) < 1e-9:
            continue
        mv = q * last[t] * float(FXM[t].iloc[-1])
        avg_eur = c / q if q > 1e-9 else np.nan
        tops = ops[(ops["ticker"] == t) & (ops["segno"] > 0)]
        avg_loc = (tops["quantità"] * tops["prezzo"]).sum() / tops["quantità"].sum() if len(tops) else np.nan
        r_loc = last[t] / avg_loc - 1 if avg_loc else np.nan
        r_eur = mv / c - 1 if c > 0 and q > 1e-9 else np.nan
        rows.append(dict(titolo=t, valuta=ccy[t], quantità=q, **{"prezzo medio": avg_loc, "prezzo oggi": last[t], "valore €": mv, "costo €": c,
                         "guadagno latente €": mv - c if q > 1e-9 else 0.0, "rendimento in valuta": r_loc, "rendimento in €": r_eur,
                         "effetto cambio": (r_eur - r_loc) if ccy[t] != "EUR" else 0.0, "realizzato €": realized[t], "dividendi €": div_by[t]}))
    POS = pd.DataFrame(rows)
    if len(POS):
        tot = POS["valore €"].sum()
        POS["peso"] = POS["valore €"] / tot if tot else np.nan
    return dict(V=V, invested=invested, flows=flows, twr=twr, shadow=shadow, irr=irr, irr_sh=irr_sh, POS=POS, PX=PX, FXM=FXM, P=P, tick=tick,
                missing=missing, div=div_cash.sum(), bench=bench)


def risk(res, years=2):
    POS = res["POS"]
    live = POS[POS["quantità"] > 1e-9]
    if live.empty:
        return None
    tk = list(live["titolo"])
    PE = pd.DataFrame({t: res["P"][t] for t in tk if t in res["P"]})
    FX = {}
    for t in tk:
        c = currency_of(t)
        if c == "EUR":
            FX[t] = 1.0
        elif c in FX_OF and FX_OF[c] in res["P"]:
            FX[t] = (1 / res["P"][FX_OF[c]].reindex(PE.index).ffill()) / (100 if c == "GBp" else 1)
    PE = pd.DataFrame({t: PE[t] * FX.get(t, np.nan) for t in PE.columns}).dropna(how="all").ffill()
    PE = PE.iloc[-int(252 * years):]
    R = PE.pct_change().dropna(how="all").fillna(0)
    w = live.set_index("titolo")["peso"].reindex(R.columns).fillna(0).values
    w = w / w.sum()
    rp = R.values @ w
    cov = np.atleast_2d(np.cov(R.values.T)) * 252          # con un solo titolo np.cov dà un numero, non una matrice
    vol = float(np.sqrt(w @ cov @ w))
    rc = w * (cov @ w) / (vol ** 2) if vol > 0 else w * 0
    q5 = np.percentile(rp, 5)
    m = pd.Series(rp).rolling(21).sum().dropna()
    bR = res["P"].get(res["bench"])
    beta = np.nan
    if bR is not None:
        b = bR.reindex(R.index).ffill().pct_change().fillna(0).values
        beta = float(np.cov(rp, b)[0, 1] / np.var(b)) if np.var(b) > 0 else np.nan
    eq = (1 + pd.Series(rp, index=R.index)).cumprod()
    return dict(vol=vol, var_d=q5, cvar_d=float(rp[rp <= q5].mean()), cvar_m=float(m[m <= m.quantile(.05)].mean()) if len(m) > 20 else np.nan,
                mdd=float((eq / eq.cummax() - 1).min()), rc=pd.Series(rc, index=R.columns), corr=R.corr(), beta=beta, n=len(R), R=R, w=w)


# ════════════════════════════ grafica ════════════════════════════
def _fig(h, title):
    fig = go.Figure()
    NF._base(fig, h)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", font=dict(size=10.5, color="#CBD5E1"), bgcolor="rgba(0,0,0,0)"),
                      margin=dict(l=60, r=24, t=56, b=30), title=dict(text=title, x=0.005, y=0.97, font=dict(size=12.5, color=NF.TXT)), hovermode="x unified")
    return fig


def value_chart(res):
    V, inv, sh = res["V"], res["invested"], res["shadow"]
    m = V > 0
    fig = _fig(380, "Valore del portafoglio in euro · contro i soldi investiti e il portafoglio ombra")
    fig.add_trace(go.Scatter(x=inv.index[m], y=inv[m], mode="lines", line=dict(color="rgba(148,163,184,.6)", width=1.2, shape="hv", dash="dot"), name="soldi investiti",
                             hovertemplate="investiti %{y:,.0f} €<extra></extra>"))
    if sh is not None:
        fig.add_trace(go.Scatter(x=sh.index[m], y=sh[m], mode="lines", line=dict(color="rgba(203,213,225,.55)", width=1.3), name=f"ombra · {res['bench']}",
                                 hovertemplate="ombra %{y:,.0f} €<extra></extra>"))
    fig.add_trace(go.Scatter(x=V.index[m], y=V[m], mode="lines", line=dict(color=f"rgba({NF.ZONE},1)", width=2), name="il tuo portafoglio",
                             fill="tonexty" if sh is None else None, hovertemplate="portafoglio %{y:,.0f} €<extra></extra>"))
    fig.update_yaxes(tickformat=",.0f", ticksuffix=" €")
    return fig


def weights_risk_chart(POS, rk):
    live = POS[POS["quantità"] > 1e-9].sort_values("peso")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=live["titolo"], x=live["peso"] * 100, orientation="h", name="peso sul valore", marker=dict(color=f"rgba({NF.ZONE},.85)", line=dict(width=0)),
                         text=[f"{v:.1%}" for v in live["peso"]], textposition="outside", textfont=dict(size=10, color=NF.TXT), width=0.38, offset=0.02))
    if rk is not None:
        rc = rk["rc"].reindex(live["titolo"]).fillna(0) * 100
        fig.add_trace(go.Bar(y=live["titolo"], x=rc, orientation="h", name="contributo al rischio", marker=dict(color="rgba(255,159,67,.8)", line=dict(width=0)),
                             width=0.38, offset=-0.40, text=[f"{v:.0f}%" for v in rc], textposition="outside", textfont=dict(size=10, color=NF.MUTED)))
    NF._base(fig, max(300, 34 * len(live) + 90))
    fig.update_layout(barmode="overlay", showlegend=True, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", font=dict(size=10.5, color="#CBD5E1")),
                      margin=dict(l=80, r=50, t=56, b=30), title=dict(text="Peso e contributo al rischio · se l'arancione supera il blu, quel titolo pesa sul rischio più che sul valore",
                                                                     x=0.005, y=0.98, font=dict(size=12.5, color=NF.TXT)))
    fig.update_yaxes(side="left", showgrid=False, tickfont=dict(size=11, color="#CBD5E1"))
    fig.update_xaxes(ticksuffix="%", rangebreaks=[], showspikes=False)
    return fig


def pnl_chart(POS):
    live = POS[POS["quantità"] > 1e-9].sort_values("rendimento in €")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=live["titolo"], x=live["rendimento in valuta"] * 100, orientation="h", name="rendimento del titolo (in valuta)",
                         marker=dict(color=f"rgba({NF.ZONE},.85)", line=dict(width=0)), width=0.55))
    fig.add_trace(go.Bar(y=live["titolo"], x=live["effetto cambio"] * 100, orientation="h", name="effetto cambio",
                         marker=dict(color="rgba(154,166,184,.75)", line=dict(width=0)), width=0.55))
    fig.add_trace(go.Scatter(y=live["titolo"], x=live["rendimento in €"] * 100, mode="markers", name="totale in euro",
                             marker=dict(symbol="line-ns", size=18, line=dict(color=NF.TXT, width=2)), hovertemplate="%{y}: %{x:+.1f}% in euro<extra></extra>"))
    NF._base(fig, max(300, 34 * len(live) + 90))
    fig.update_layout(barmode="relative", showlegend=True, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", font=dict(size=10.5, color="#CBD5E1")),
                      margin=dict(l=80, r=30, t=56, b=30), title=dict(text="Da dove viene il guadagno di ogni titolo: il titolo stesso o il cambio", x=0.005, y=0.98, font=dict(size=12.5, color=NF.TXT)))
    fig.update_yaxes(side="left", showgrid=False, tickfont=dict(size=11, color="#CBD5E1"))
    fig.update_xaxes(ticksuffix="%", rangebreaks=[], showspikes=False, zeroline=True, zerolinecolor="rgba(148,163,184,.35)")
    return fig


def drawdown_chart(res):
    tw = res["twr"][res["V"] > 0]
    dd = (tw / tw.cummax() - 1) * 100
    fig = _fig(240, "Discesa dal massimo del portafoglio (rendimento ponderato per il tempo)")
    fig.add_trace(go.Scatter(x=dd.index, y=dd, fill="tozeroy", mode="lines", line=dict(color="rgba(154,166,184,.9)", width=1), fillcolor="rgba(76,107,146,.35)",
                             name="discesa", hovertemplate="%{y:.1f}%<extra></extra>"))
    fig.update_layout(showlegend=False)
    fig.update_yaxes(ticksuffix="%")
    return fig


def corr_chart(C):
    fig = go.Figure(go.Heatmap(z=C.values, x=C.columns, y=C.index, zmin=-1, zmax=1, colorscale=[[0, "#D9E2EC"], [0.5, "#0B1222"], [1, "#6384FF"]],
                               text=np.round(C.values, 2), texttemplate="%{text}", textfont=dict(size=9, color=NF.TXT), showscale=False,
                               hovertemplate="%{x} · %{y}: %{z:.2f}<extra></extra>"))
    NF._base(fig, max(300, 30 * len(C) + 80))
    fig.update_layout(margin=dict(l=70, r=20, t=44, b=50), title=dict(text="Correlazioni (ultimi 2 anni, in euro): più blu = si muovono insieme", x=0.005, y=0.97, font=dict(size=12.5, color=NF.TXT)))
    fig.update_xaxes(rangebreaks=[], showspikes=False, tickfont=dict(size=10, color="#CBD5E1"))
    fig.update_yaxes(side="left", showgrid=False, autorange="reversed", tickfont=dict(size=10, color="#CBD5E1"))
    return fig


# ════════════════════════════ pagina ════════════════════════════
def render_portafoglio_reale():
    st.markdown(f"""<div style="padding:4px 0 10px 0"><div style="font-size:1.5rem;font-weight:700;color:{NF.CYAN};letter-spacing:2px">IL MIO PORTAFOGLIO</div>
    <div style="color:{NF.MUTED};font-size:.85rem">Dalle tue operazioni vere: pesi, guadagni, rendimento reale, confronto con un ETF e rischio, tutto in euro.
    Le operazioni restano solo su questo Mac.</div></div>""", unsafe_allow_html=True)
    ops = load_ops()
    with st.expander("✏️ Le tue operazioni (aggiungi righe in fondo; vendite con tipo «Vendita»)", expanded=not os.path.exists(OPS)):
        ed = st.data_editor(ops, num_rows="dynamic", width="stretch", key="pf_ed",
                            column_config={"data": st.column_config.DateColumn("data", format="DD/MM/YYYY"),
                                           "ticker": st.column_config.TextColumn("ticker", help="Come su Yahoo: AAPL, V, ENI.MI, ASML.AS, NESN.SW"),
                                           "tipo": st.column_config.SelectboxColumn("tipo", options=["Acquisto", "Vendita"], default="Acquisto"),
                                           "quantità": st.column_config.NumberColumn("quantità", min_value=0.0, step=1.0, format="%.4g"),
                                           "prezzo": st.column_config.NumberColumn("prezzo (in valuta del titolo)", min_value=0.0, format="%.4f"),
                                           "commissioni": st.column_config.NumberColumn("commissioni €", min_value=0.0, format="%.2f")})
        c1, c2 = st.columns([1, 4])
        if c1.button("💾 Salva operazioni", key="pf_save"):
            save_ops(ed); st.success("Salvate."); st.cache_data.clear(); st.rerun()
        c2.caption("Il prezzo va nella valuta del titolo (dollari per i titoli USA, euro per Milano…). Il cambio lo prende NEXUS dalla data dell'operazione. "
                   "Metodo del prezzo medio di carico, come le banche italiane. Frazionamenti gestiti in automatico.")
    bname = st.selectbox("Confronto con", list(BENCH), key="pf_bench")
    with st.spinner("Ricostruisco il portafoglio giorno per giorno…"):
        res = rebuild(ed if len(ed) else ops, BENCH[bname])
    if res["missing"]:
        st.warning(f"Nessun prezzo per: {', '.join(res['missing'])}. Controlla il ticker (formato Yahoo).")
    POS = res["POS"]
    if POS.empty:
        st.info("Nessuna posizione."); return
    V, inv = res["V"], res["invested"]
    live = POS[POS["quantità"] > 1e-9]
    lat = float(live["guadagno latente €"].sum()); rea = float(POS["realizzato €"].sum()); dv = float(res["div"])
    tot_gain = float(V.iloc[-1] - inv.iloc[-1])
    tax = 0.26 * max(0.0, lat)
    rk = risk(res)
    a, b, c, d = st.columns(4)
    with a:
        NF._card("Valore oggi", f"{V.iloc[-1]:,.0f} €".replace(",", "."), f"investiti netti {inv.iloc[-1]:,.0f} €".replace(",", "."), NF.TXT)
    with b:
        NF._card("Guadagno totale", f"{tot_gain:+,.0f} €".replace(",", "."), f"latente {lat:+,.0f} · realizzato {rea:+,.0f} · dividendi {dv:,.0f}".replace(",", "."), NF.CYAN if tot_gain >= 0 else NF.AMBER)
    with c:
        NF._card("Il tuo rendimento annuo (XIRR)", f"{res['irr']:+.1%}" if not np.isnan(res['irr']) else "—",
                 f"ombra {bname.split(' (')[0]}: {res['irr_sh']:+.1%}" if not np.isnan(res['irr_sh']) else "", NF.CYAN if (res['irr'] or 0) >= (res['irr_sh'] or 0) else NF.AMBER)
    with d:
        tw = res["twr"].iloc[-1] - 1
        NF._card("Rendimento delle scelte (TWR)", f"{tw:+.1%}", f"netto tasse sul latente: guadagno {tot_gain - tax:+,.0f} €".replace(",", "."), NF.TXT)
    e, f, g, h = st.columns(4)
    if rk:
        with e:
            NF._card("Volatilità annua", f"{rk['vol']:.1%}", f"beta vs riferimento {rk['beta']:.2f}" if not np.isnan(rk["beta"]) else "", NF.TXT)
        with f:
            NF._card("Giorno nero (5% peggiori)", f"{rk['cvar_d'] * V.iloc[-1]:,.0f} €".replace(",", "."), f"perdita media in quei giorni: {rk['cvar_d']:.1%}", NF.AMBER)
        with g:
            NF._card("Mese nero (5% peggiori)", f"{rk['cvar_m'] * V.iloc[-1]:,.0f} €".replace(",", ".") if not np.isnan(rk["cvar_m"]) else "—",
                     f"perdita media: {rk['cvar_m']:.1%}" if not np.isnan(rk["cvar_m"]) else "", NF.AMBER)
        with h:
            NF._card("Massima discesa (pesi di oggi, 2 anni)", f"{rk['mdd']:.1%}", f"su {rk['n']} giorni di storia", NF.AMBER)
    cfg = dict(displayModeBar=False)
    st.plotly_chart(value_chart(res), width="stretch", config=cfg)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(weights_risk_chart(POS, rk), width="stretch", config=cfg)
    with c2:
        st.plotly_chart(pnl_chart(POS), width="stretch", config=cfg)
    st.plotly_chart(drawdown_chart(res), width="stretch", config=cfg)
    fm = {"quantità": "{:.4g}", "prezzo medio": "{:.2f}", "prezzo oggi": "{:.2f}", "valore €": "{:,.0f}", "costo €": "{:,.0f}", "guadagno latente €": "{:+,.0f}",
          "rendimento in valuta": "{:+.1%}", "rendimento in €": "{:+.1%}", "effetto cambio": "{:+.1%}", "realizzato €": "{:+,.0f}", "dividendi €": "{:,.0f}", "peso": "{:.1%}"}
    st.dataframe(POS.sort_values("peso", ascending=False).style.format(fm, na_rep="—"), width="stretch", hide_index=True)
    if rk is not None and len(rk["corr"]) > 1:
        st.plotly_chart(corr_chart(rk["corr"]), width="stretch", config=cfg)
    if rk is not None and "R" in rk:
        try:
            from modules.frontiera import render as _frontiera
            _frontiera(rk["R"], rk["w"])
        except Exception as e:
            st.caption(f"Frontiera efficiente non disponibile: {e}")
    st.caption("XIRR = rendimento annuo che hai ottenuto tu, tenendo conto di quando e quanto hai investito. TWR = rendimento delle scelte, come se i soldi fossero stati "
               "tutti dentro dall'inizio (è quello con cui si confrontano i gestori). Ombra = gli stessi versamenti e prelievi, nelle stesse date, nell'ETF scelto. "
               "Rischio calcolato con i pesi di oggi sugli ultimi 2 anni, in euro. Dividendi lordi; tasse stimate al 26% sul guadagno latente positivo (senza compensazione minusvalenze).")
