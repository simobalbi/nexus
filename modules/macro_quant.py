"""NEXUS · Macro: struttura a termine del VIX, correlazione media del mercato, curva dei tassi USA in 3D."""
import math
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.nexus_style import BLUE, BLUE_RGB, BLUE_LIGHT, INK, SOFT, AMBER, MATH

CFG3D = dict(displayModeBar=True, displaylogo=False, modeBarButtonsToRemove=["toImage", "hoverClosest3d", "resetCameraLastSave3d"])
HINT3D = ("<div style='font-size:.72rem;color:#56627A;margin:-6px 0 6px'>Trascina per ruotare · rotella per lo zoom · tasto destro per spostare · "
          "icona della casetta in alto a destra per tornare alla vista iniziale</div>")
VIX_T = [("^VIX9D", 9), ("^VIX", 30), ("^VIX3M", 93), ("^VIX6M", 186)]
FRED_T = [("DGS1MO", 1 / 12), ("DGS3MO", 0.25), ("DGS6MO", 0.5), ("DGS1", 1), ("DGS2", 2), ("DGS3", 3), ("DGS5", 5), ("DGS7", 7), ("DGS10", 10), ("DGS20", 20), ("DGS30", 30)]


# ════════════════════════════ struttura del VIX ════════════════════════════
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_vix():
    import yfinance as yf
    out = {}
    for t, _ in VIX_T:
        try:
            h = yf.Ticker(t).history(period="2y")["Close"].dropna()
            h.index = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
            out[t] = h
        except Exception:
            pass
    return out


def vix_term_fig(V):
    fig = go.Figure()
    have = [(t, d) for t, d in VIX_T if t in V and len(V[t])]
    if len(have) < 3:
        return None
    last = V["^VIX"].index[-1]
    for lab, when, col, wd, dash in (("1 anno fa", last - pd.Timedelta(days=365), "rgba(140,150,168,.7)", 1.2, "dot"),
                                     ("1 mese fa", last - pd.Timedelta(days=30), BLUE_LIGHT, 1.2, "dash"),
                                     ("oggi", last, BLUE, 2.4, "solid")):
        ys = [float(V[t].loc[:when].iloc[-1]) if len(V[t].loc[:when]) else np.nan for t, _ in have]
        fig.add_trace(go.Scatter(x=[d for _, d in have], y=ys, mode="lines+markers", name=lab, line=dict(color=col, width=wd, dash=dash),
                                 marker=dict(size=6 if lab == "oggi" else 4), hovertemplate="%{x} giorni: %{y:.1f}<extra>" + lab + "</extra>"))
    fig.update_layout(height=320, margin=dict(l=40, r=10, t=44, b=36), legend=dict(orientation="h", y=1.08, x=1, xanchor="right"),
                      title=dict(text="Struttura a termine del VIX · paura attesa a 9, 30, 93 e 186 giorni", x=0.01))
    fig.update_xaxes(title="giorni", tickvals=[d for _, d in have])
    return fig


# ════════════════════════════ correlazione media ════════════════════════════
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def avg_corr(_closes, key, win=21):
    """Correlazione media tra i titoli, ricavata dalle varianze: se i titoli si muovono insieme, la varianza del paniere
    è vicina alla media delle varianze; se sono indipendenti, si diversificano e la varianza del paniere crolla."""
    R = _closes.pct_change().iloc[-560:]
    R = R.loc[:, R.notna().mean() > 0.9].fillna(0)
    n = R.shape[1]
    p = R.mean(axis=1)
    vp = p.rolling(win).var()
    sd = R.rolling(win).std()
    s2 = (sd ** 2).sum(axis=1) / n ** 2
    s1 = (sd.sum(axis=1) / n) ** 2
    rho = (vp - s2) / (s1 - s2)
    return rho.clip(-0.2, 1).dropna()


def corr_fig(rho):
    fig = go.Figure(go.Scatter(x=rho.index, y=rho * 100, mode="lines", line=dict(color=BLUE_LIGHT, width=1.4), fill="tozeroy",
                               fillcolor=f"rgba({BLUE_RGB},0.08)", hovertemplate="%{x|%d/%m/%Y}: %{y:.0f}%<extra></extra>"))
    q = float(rho.quantile(0.9) * 100)
    fig.add_hline(y=q, line=dict(color=AMBER, width=1, dash="dot"))
    fig.add_annotation(x=1, xref="paper", y=q, text="10% dei giorni più correlati", showarrow=False, xanchor="right", yanchor="bottom",
                       font=dict(size=10, color=AMBER))
    fig.update_layout(height=300, margin=dict(l=40, r=10, t=44, b=30), showlegend=False,
                      title=dict(text="Correlazione media tra i titoli dell'S&P 500 · finestra di 21 giorni", x=0.01))
    fig.update_yaxes(ticksuffix="%")
    return fig


# ════════════════════════════ curva dei tassi in 3D ════════════════════════════
TES_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tesoro_curva.pkl")
TES_COLS = {"1 Mo": "DGS1MO", "3 Mo": "DGS3MO", "6 Mo": "DGS6MO", "1 Yr": "DGS1", "2 Yr": "DGS2", "3 Yr": "DGS3", "5 Yr": "DGS5",
            "7 Yr": "DGS7", "10 Yr": "DGS10", "20 Yr": "DGS20", "30 Yr": "DGS30"}


def _tesoro_anno(y):
    import io
    import requests
    url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
           f"{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv")
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    r.raise_for_status()
    f = pd.read_csv(io.BytesIO(r.content))
    f.index = pd.to_datetime(f["Date"], format="%m/%d/%Y")
    return f[[c for c in TES_COLS if c in f.columns]].rename(columns=TES_COLS).apply(pd.to_numeric, errors="coerce")


def tesoro_daily():
    """Curva ufficiale del Tesoro USA (da 1 mese a 30 anni), giornaliera dal 1990. Salvata sul Mac:
    la prima volta scarica 37 anni in parallelo, poi aggiorna solo l'anno in corso una volta al giorno."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    old = None
    try:
        old = pd.read_pickle(TES_FILE)
        if time.time() - os.path.getmtime(TES_FILE) < 20 * 3600:
            return old
    except Exception:
        pass
    y1 = pd.Timestamp.today().year
    anni = [y1 - 1, y1] if old is not None and len(old) else list(range(1990, y1 + 1))

    def one(y):
        try:
            return _tesoro_anno(y)
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=8) as ex:
        parts = [x for x in ex.map(one, anni) if x is not None and len(x)]
    if not parts:
        return old
    D = pd.concat(([old] if old is not None else []) + parts)
    D = D[~D.index.duplicated(keep="last")].sort_index()
    try:
        os.makedirs(os.path.dirname(TES_FILE), exist_ok=True)
        D.to_pickle(TES_FILE)
    except Exception:
        pass
    return D


CURVE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "curva_tassi.pkl")


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_curve():
    """11 serie FRED scaricate in parallelo, solo dal 1990, con 20 secondi massimi ciascuna.
    Il risultato si salva su disco: le volte successive la curva compare subito e si aggiorna una volta al giorno."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from modules.nexus_flow_macro import _fred
    try:
        if os.path.exists(CURVE_FILE) and time.time() - os.path.getmtime(CURVE_FILE) < 20 * 3600:
            return pd.read_pickle(CURVE_FILE)
    except Exception:
        pass

    try:                                                  # 1ª scelta: Tesoro USA (FRED dal tuo Mac non risponde)
        T = tesoro_daily()
        if T is not None and T.shape[1] >= 6:
            D = T[T.index >= "1990-01-01"].resample("ME").last()
            try:
                os.makedirs(os.path.dirname(CURVE_FILE), exist_ok=True)
                D.to_pickle(CURVE_FILE)
            except Exception:
                pass
            return D
    except Exception:
        pass

    def one(sid):
        try:
            return sid, _fred(sid, start="1990-01-01", timeout=20)
        except Exception:
            return sid, None
    with ThreadPoolExecutor(max_workers=6) as ex:
        cols = {sid: x for sid, x in ex.map(one, [s for s, _ in FRED_T]) if x is not None}
    if len(cols) < 6:
        try:
            return pd.read_pickle(CURVE_FILE)               # meglio la curva di ieri che niente
        except Exception:
            pass
        cols = _yahoo_curve()                               # ripiego: 4 scadenze da Yahoo (3 mesi, 5, 10, 30 anni)
        if len(cols) < 3:
            return None
    D = pd.DataFrame(cols).sort_index()
    D = D[D.index >= "1990-01-01"].resample("ME").last()
    try:
        os.makedirs(os.path.dirname(CURVE_FILE), exist_ok=True)
        D.to_pickle(CURVE_FILE)
    except Exception:
        pass
    return D


def _yahoo_curve():
    """Se FRED non risponde: rendimenti dei titoli di Stato USA da Yahoo (in % come FRED)."""
    import yfinance as yf
    out = {}
    for sid, t in (("DGS3MO", "^IRX"), ("DGS5", "^FVX"), ("DGS10", "^TNX"), ("DGS30", "^TYX")):
        try:
            h = yf.Ticker(t).history(start="1990-01-01")["Close"].dropna()
            h.index = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
            if len(h):
                out[sid] = h
        except Exception:
            pass
    return out


def curve_fig(D):
    mats = [(s, m) for s, m in FRED_T if s in D.columns]
    D = D[[s for s, _ in mats]].interpolate(axis=1, limit_direction="both").dropna(how="all")
    x = np.array([m for _, m in mats])
    xs = np.log1p(x * 12)                                  # scala logaritmica delle scadenze: 1 mese e 30 anni leggibili insieme
    Z = D.values
    blues = [[0, "#0E1A3A"], [0.35, "#22357A"], [0.7, "#4E6FE0"], [1, "#A9BCFF"]]
    lab = ["1m", "3m", "6m", "1a", "2a", "3a", "5a", "7a", "10a", "20a", "30a"][:len(x)]
    fig = go.Figure(go.Surface(x=xs, y=D.index, z=Z, colorscale=blues, showscale=False, opacity=0.97,
                               contours=dict(x=dict(show=True, color="rgba(220,227,238,0.15)", width=1)),
                               lighting=dict(ambient=0.75, diffuse=0.55, specular=0.12, roughness=0.9),
                               customdata=np.tile(np.array(lab), (len(D), 1)),
                               hovertemplate="%{y|%m/%Y} · %{customdata}: %{z:.2f}%<extra></extra>"))
    last = D.iloc[-1].values
    fig.add_trace(go.Scatter3d(x=xs, y=[D.index[-1]] * len(xs), z=last, mode="lines", line=dict(color="white", width=4), hoverinfo="skip", showlegend=False))
    ax = lambda t, **k: dict(title=dict(text=t, font=dict(family=MATH, size=14, color=INK)), showbackground=False,
                             gridcolor="rgba(140,160,210,0.08)", zeroline=False, tickfont=dict(size=9, color=SOFT), **k)
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      scene=dict(xaxis=ax("scadenza", tickvals=list(xs), ticktext=lab), yaxis=ax("anno"), zaxis=ax("rendimento (%)"),
                                 camera=dict(eye=dict(x=1.6, y=-1.35, z=0.65)), aspectratio=dict(x=0.9, y=1.7, z=0.6), bgcolor="rgba(0,0,0,0)"))
    return fig


# ════════════════════════════ pagina ════════════════════════════
def render_market(px):
    """Nel termometro della paura: struttura del VIX e correlazione media."""
    from modules.nexus_formule import card_vix_term, card_corr
    c1, c2 = st.columns(2)
    V = load_vix()
    with c1:
        f = vix_term_fig(V)
        if f is not None:
            st.plotly_chart(f, width="stretch", config=dict(displayModeBar=False), key="mq_vix")
            try:
                ratio = V["^VIX"] / V["^VIX3M"].reindex(V["^VIX"].index).ffill()
                card_vix_term(float(V["^VIX9D"].iloc[-1]) if "^VIX9D" in V else float("nan"), float(V["^VIX"].iloc[-1]),
                              float(V["^VIX3M"].iloc[-1]), float(ratio.iloc[-1]), float((ratio.iloc[-504:] > 1).mean()))
            except Exception:
                pass
    with c2:
        closes = pd.DataFrame({t: d["Close"] for t, d in px.items() if not t.startswith("^") and len(d) > 300})
        if closes.shape[1] >= 30:
            rho = avg_corr(closes, f"{closes.shape}{closes.index[-1]:%Y%m%d}")
            st.plotly_chart(corr_fig(rho), width="stretch", config=dict(displayModeBar=False), key="mq_corr")
            card_corr(float(rho.iloc[-1]), float(rho.median()), float(rho.quantile(0.9)), closes.shape[1])


def render_curve():
    from modules.nexus_formule import card_curva
    st.markdown("<div style='font-size:.64rem;letter-spacing:1.6px;color:#56627A;margin:22px 0 2px;text-transform:uppercase'>"
                "Curva dei rendimenti USA dal 1990</div>", unsafe_allow_html=True)
    if not st.toggle("Mostra la curva dei tassi in 3D", False, key="mq_curve_on"):
        return
    with st.spinner("Scarico la curva ufficiale del Tesoro USA (solo la prima volta, 10-30 secondi)…"):
        D = load_curve()
    if D is None or D.empty:
        st.warning("Non riesco a scaricare la curva dei tassi (Tesoro USA, FRED e Yahoo) in questo momento. Riprova tra qualche minuto.")
        return
    st.caption(f"{D.shape[1]} scadenze su {len(FRED_T)} · {len(D)} mesi, dal {D.index[0]:%m/%Y} al {D.index[-1]:%m/%Y}")
    try:
        st.plotly_chart(curve_fig(D), width="stretch", config=CFG3D, key="mq_curve")
    except Exception as e:
        st.error(f"Errore nel disegnare la curva: {e}")
        return
    st.markdown(HINT3D, unsafe_allow_html=True)
    last = D.iloc[-1]
    s10, s3m, s2 = last.get("DGS10"), last.get("DGS3MO"), last.get("DGS2")
    inv = (D["DGS10"] - D["DGS3MO"]).dropna() if "DGS10" in D and "DGS3MO" in D else None
    card_curva(D.index[-1], s3m, s2, s10, inv)
