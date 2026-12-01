"""NEXUS · Opzioni: cosa prezza il mercato.
1. Superficie di volatilità implicita, lisciata con SSVI (Gatheral & Jacquier, 2014), senza arbitraggio statico.
2. Sorriso per scadenza: punti di mercato contro curva SSVI.
3. Distribuzione neutrale al rischio dalla superficie (Breeden & Litzenberger, 1978), con la zona del minimo sopra.
4. Premio per la paura: volatilità implicita contro volatilità realizzata (variance risk premium).
Dati: catene di opzioni Yahoo (solo titoli quotati negli USA), fotografia di oggi."""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.nexus_style import BLUE, BLUE_RGB, BLUE_LIGHT, INK, SOFT, AMBER, MATH

RF = 0.04
N = lambda x: 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2)))


# ════════════════════════════ dati ════════════════════════════
@st.cache_data(ttl=3600, show_spinner=False)
def load_chain(ticker, max_exp=12):
    import yfinance as yf
    tk = yf.Ticker(ticker)
    try:
        exps = list(tk.options)
    except Exception:
        return None
    h = tk.history(period="2y", auto_adjust=True)
    if h is None or h.empty or not exps:
        return None
    spot = float(h["Close"].iloc[-1])
    today = pd.Timestamp.today().normalize()
    ed = [(e, (pd.Timestamp(e) - today).days) for e in exps]
    ed = [x for x in ed if 7 <= x[1] <= 420]
    if len(ed) > max_exp:                                   # scadenze ben distribuite, non solo le settimanali
        idx = np.unique(np.linspace(0, len(ed) - 1, max_exp).round().astype(int))
        ed = [ed[i] for i in idx]
    rows = []
    for e, dd in ed:
        try:
            ch = tk.option_chain(e)
        except Exception:
            continue
        T = dd / 365.0
        F = spot * math.exp(RF * T)
        for side, df in (("put", ch.puts), ("call", ch.calls)):
            d = df.copy()
            d = d[(d["strike"] < F) if side == "put" else (d["strike"] >= F)]       # solo opzioni fuori dal denaro: le più liquide
            if "bid" in d and "ask" in d:
                mid = (d["bid"] + d["ask"]) / 2
                d = d[(d["bid"] > 0) & ((d["ask"] - d["bid"]) / mid.replace(0, np.nan) < 0.6)]
            d = d[(d["impliedVolatility"] > 0.03) & (d["impliedVolatility"] < 3)]
            for K, iv in zip(d["strike"], d["impliedVolatility"]):
                rows.append((e, dd, T, F, float(K), float(iv)))
    if not rows:
        return None
    D = pd.DataFrame(rows, columns=["exp", "days", "T", "F", "K", "iv"])
    D["k"] = np.log(D["K"] / D["F"])
    D["w"] = D["iv"] ** 2 * D["T"]
    # via i punti assurdi: troppo lontani dal denaro per la loro scadenza
    D = D[np.abs(D["k"]) <= 3.5 * D.groupby("exp")["iv"].transform("median") * np.sqrt(D["T"])]
    D = D.groupby("exp").filter(lambda g: len(g) >= 6)
    r = np.log(h["Close"]).diff().dropna()
    return dict(D=D, spot=spot, rv21=float(r.iloc[-21:].std() * math.sqrt(252)), rv63=float(r.iloc[-63:].std() * math.sqrt(252)),
                rv252=float(r.iloc[-252:].std() * math.sqrt(252)), close=h["Close"])


# ════════════════════════════ SSVI ════════════════════════════
def ssvi_w(k, theta, rho, eta):
    phi = eta / np.sqrt(np.maximum(theta, 1e-8))
    return theta / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))


@st.cache_data(ttl=3600, show_spinner=False)
def fit_ssvi(_D, key):
    """θ_T = varianza totale ATM per scadenza (crescente nel tempo = niente arbitraggio di calendario);
    ρ, η unici per tutta la superficie, con η²(1+|ρ|) ≤ 4 (condizione di Gatheral-Jacquier contro l'arbitraggio a farfalla)."""
    from scipy.optimize import minimize
    D = _D
    exps = sorted(D["exp"].unique(), key=lambda e: D.loc[D["exp"] == e, "T"].iloc[0])
    th = []
    for e in exps:
        g = D[D["exp"] == e].sort_values("k")
        th.append(max(float(np.interp(0.0, g["k"], g["w"])), 1e-5))
    th = np.maximum.accumulate(th)                                   # varianza totale non decrescente
    tmap = dict(zip(exps, th))
    TH = D["exp"].map(tmap).values
    k, w = D["k"].values, D["w"].values
    wt = 1 / np.maximum(w, 1e-4)                                     # errori relativi: pesano allo stesso modo scadenze corte e lunghe

    def loss(p):
        rho, eta = p
        pen = 1e3 * max(0.0, eta ** 2 * (1 + abs(rho)) - 4) ** 2
        return float(np.mean(wt * (ssvi_w(k, TH, rho, eta) - w) ** 2)) + pen

    best = None
    for r0 in (-0.7, -0.3, 0.1):
        res = minimize(loss, [r0, 1.0], bounds=[(-0.99, 0.99), (0.01, 4.0)], method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    rho, eta = map(float, best.x)
    fit = ssvi_w(k, TH, rho, eta)
    rmse_vol = float(np.sqrt(np.mean((np.sqrt(fit / D["T"].values) - D["iv"].values) ** 2)))
    Ts = np.array([float(D.loc[D["exp"] == e, "T"].iloc[0]) for e in exps])
    return dict(rho=rho, eta=eta, exps=exps, theta=th, T=Ts, rmse=rmse_vol)


def theta_at(S, T):
    return float(np.interp(T, S["T"], S["theta"], left=S["theta"][0] * T / S["T"][0]))


def rn_density(S, spot, T, n=600):
    """Prezzi delle call da Black con la volatilità SSVI, poi derivata seconda rispetto allo strike (Breeden-Litzenberger)."""
    F = spot * math.exp(RF * T)
    th = theta_at(S, T)
    sd = math.sqrt(th)
    K = F * np.exp(np.linspace(-4.5 * sd, 4.5 * sd, n))
    k = np.log(K / F)
    w = ssvi_w(k, th, S["rho"], S["eta"])
    s = np.sqrt(w)
    d1 = (-k + w / 2) / s
    d2 = d1 - s
    C = math.exp(-RF * T) * (F * N(d1) - K * N(d2))
    dens = np.gradient(np.gradient(C, K), K) * math.exp(RF * T)
    dens = np.clip(dens, 0, None)
    dens /= np.trapezoid(dens, K) if hasattr(np, "trapezoid") else np.trapz(dens, K)
    cdf = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(K))])
    return K, dens, cdf / cdf[-1]


# ════════════════════════════ grafici ════════════════════════════
def _blues():
    return [[0, "#0E1A3A"], [0.35, "#22357A"], [0.7, "#4E6FE0"], [1, "#A9BCFF"]]


def surface_fig(S, ticker):
    t_lo = max(S["T"][0], 30 / 365)
    t_mid = 0.5 * (t_lo + S["T"][-1])
    kmax = min(0.6, 1.5 * math.sqrt(theta_at(S, t_mid)))
    ks = np.linspace(-kmax, kmax, 41)
    Ts = np.linspace(t_lo, S["T"][-1], 30)
    Z = np.array([[math.sqrt(ssvi_w(k, theta_at(S, T), S["rho"], S["eta"]) / T) * 100 for k in ks] for T in Ts])
    fig = go.Figure(go.Surface(x=ks, y=Ts * 365, z=Z, colorscale=_blues(), showscale=False, opacity=0.96,
                               contours=dict(x=dict(show=True, color="rgba(220,227,238,0.18)", width=1, start=-kmax, end=kmax, size=kmax / 5),
                                             y=dict(show=True, color="rgba(220,227,238,0.18)", width=1)),
                               lighting=dict(ambient=0.75, diffuse=0.55, specular=0.15, roughness=0.9),
                               hovertemplate="k = %{x:.2f}<br>%{y:.0f} giorni<br>σ = %{z:.1f}%<extra></extra>"))
    atm = [math.sqrt(theta_at(S, T) / T) * 100 for T in Ts]
    fig.add_trace(go.Scatter3d(x=[0] * len(Ts), y=Ts * 365, z=atm, mode="lines", line=dict(color="rgba(255,255,255,0.85)", width=3, dash="dot"),
                               hoverinfo="skip", showlegend=False))
    ax = lambda t: dict(title=dict(text=t, font=dict(family=MATH, size=14, color=INK)), showbackground=False,
                        gridcolor="rgba(140,160,210,0.10)", zeroline=False, tickfont=dict(size=9, color=SOFT))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      scene=dict(xaxis=ax("k = ln(K/F)"), yaxis=ax("T (giorni)"), zaxis=ax("σ imp (%)"),
                                 camera=dict(eye=dict(x=-1.35, y=-1.45, z=0.72), center=dict(x=0, y=0, z=-0.02)), aspectratio=dict(x=1.3, y=1.15, z=0.8),
                                 bgcolor="rgba(0,0,0,0)"))
    return fig


def smile_fig(D, S, exp):
    g = D[D["exp"] == exp].sort_values("k")
    T = float(g["T"].iloc[0])
    th = theta_at(S, T)
    kk = np.linspace(g["k"].min() * 1.1, g["k"].max() * 1.1, 200)
    fit = np.sqrt(ssvi_w(kk, th, S["rho"], S["eta"]) / T) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["K"], y=g["iv"] * 100, mode="markers", marker=dict(size=5, color=f"rgba({BLUE_RGB},0.55)"), name="mercato",
                             hovertemplate="strike %{x:.2f}<br>σ %{y:.1f}%<extra>mercato</extra>"))
    F = float(g["F"].iloc[0])
    fig.add_trace(go.Scatter(x=F * np.exp(kk), y=fit, mode="lines", line=dict(color=BLUE_LIGHT, width=2), name="SSVI",
                             hovertemplate="strike %{x:.2f}<br>σ %{y:.1f}%<extra>SSVI</extra>"))
    fig.add_vline(x=F, line=dict(color="rgba(220,227,238,0.35)", width=1, dash="dot"))
    fig.update_layout(height=330, margin=dict(l=46, r=10, t=36, b=36), showlegend=True,
                      legend=dict(orientation="h", y=1.08, x=1, xanchor="right"),
                      title=dict(text=f"Sorriso di volatilità · scadenza {exp}", x=0.01))
    fig.update_yaxes(ticksuffix="%")
    return fig


def density_fig(K, dens, spot, levels, rv_dens=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=K, y=dens, mode="lines", line=dict(color=BLUE_LIGHT, width=2), fill="tozeroy",
                             fillcolor=f"rgba({BLUE_RGB},0.10)", name="prezzata dal mercato (Q)", hovertemplate="%{x:.2f}<extra></extra>"))
    if rv_dens is not None:
        fig.add_trace(go.Scatter(x=rv_dens[0], y=rv_dens[1], mode="lines", line=dict(color="rgba(220,227,238,0.55)", width=1.4, dash="dot"),
                                 name="volatilità realizzata (P)", hoverinfo="skip"))
    fig.add_vline(x=spot, line=dict(color="rgba(220,227,238,0.5)", width=1))
    for lab, x, col in levels:
        fig.add_vline(x=x, line=dict(color=col, width=1, dash="dot"))
        fig.add_annotation(x=x, y=1, yref="paper", text=lab, showarrow=False, xanchor="right", xshift=-3, yanchor="top",
                           font=dict(size=10, color=col), bgcolor="rgba(5,8,15,.7)")
    fig.update_layout(height=330, margin=dict(l=40, r=10, t=36, b=36), showlegend=True, legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
    fig.update_yaxes(showticklabels=False)
    return fig


# ════════════════════════════ pagina ════════════════════════════
def render(ticker):
    st.markdown("<div style='font-size:.64rem;letter-spacing:1.6px;color:#56627A;margin:22px 0 2px;text-transform:uppercase'>Opzioni · cosa prezza il mercato</div>",
                unsafe_allow_html=True)
    with st.spinner("Scarico le catene di opzioni e costruisco la superficie…"):
        try:
            C = load_chain(ticker)
        except Exception as e:
            C = None
            st.caption(f"Opzioni non disponibili: {e}")
    if not C or C["D"]["exp"].nunique() < 3:
        st.caption("Opzioni non disponibili o troppo poco scambiate per questo titolo (succede per quasi tutti i titoli non USA).")
        return
    D, spot = C["D"], C["spot"]
    S = fit_ssvi(D, f"{ticker}{len(D)}{pd.Timestamp.today():%Y%m%d%H}")
    from modules.nexus_formule import card_ssvi, card_bl, card_vrp

    from modules.macro_quant import CFG3D, HINT3D
    st.plotly_chart(surface_fig(S, ticker), width="stretch", config=CFG3D, key=f"oq_surf_{ticker}")
    st.markdown(HINT3D, unsafe_allow_html=True)
    card_ssvi(ticker, S, D["exp"].nunique(), len(D))

    c1, c2 = st.columns(2)
    exps = S["exps"]
    pick = c1.selectbox("Scadenza", exps, index=min(len(exps) - 1, max(0, int(np.searchsorted(S["T"] * 365, 30)))), key=f"oq_exp_{ticker}")
    with c1:
        st.plotly_chart(smile_fig(D, S, pick), width="stretch", config=dict(displayModeBar=False), key=f"oq_smile_{ticker}")
    with c1:
        try:
            from modules.spiegazioni_extra import SORRISO
            from modules.nexus_formula import guide_cards
            guide_cards([("Il sorriso di volatilità", SORRISO)], "Come leggere il sorriso", cols=1, height=230)
        except Exception:
            pass
    T = float(D.loc[D["exp"] == pick, "T"].iloc[0])
    K, dens, cdf = rn_density(S, spot, T)
    # livelli: zona del minimo di NEXUS Flow se il titolo è in ritracciamento, altrimenti −10% / −20%
    levels = []
    try:
        import modules.nexus_flow as NF
        hh = C["close"]
        Sd = NF.stock_state(pd.DataFrame({"Close": hh, "High": hh, "Low": hh}))
        s = Sd.iloc[-1]
        if s["dd"] <= -1 and s["trig_c"] == s["trig_c"]:
            Z = NF.zone_levels(s["trig_c"], s["trig_sm"])
            levels = [("zona mediana", Z[50], BLUE_LIGHT), ("zona 80%", Z[80], AMBER)]
    except Exception:
        pass
    if not levels:
        levels = [("−10%", spot * 0.9, BLUE_LIGHT), ("−20%", spot * 0.8, AMBER)]
    probs = [(lab, x, float(np.interp(x, K, cdf))) for lab, x, _ in levels]
    # stessa scadenza con la volatilità realizzata: distribuzione "reale" lognormale a confronto
    sr = C["rv63"] * math.sqrt(T)
    Kr = np.linspace(K.min(), K.max(), 400)
    dr = np.exp(-(np.log(Kr / spot) + 0.5 * sr ** 2) ** 2 / (2 * sr ** 2)) / (Kr * sr * math.sqrt(2 * math.pi))
    with c2:
        st.markdown("<div style='height:38px'></div>", unsafe_allow_html=True)
        st.plotly_chart(density_fig(K, dens, spot, levels, (Kr, dr)).update_layout(title=dict(text=f"Distribuzione prezzata · {pick}", x=0.01)),
                        width="stretch", config=dict(displayModeBar=False), key=f"oq_dens_{ticker}")
    card_bl(ticker, pick, spot, probs, float(np.interp(0.5, cdf, K)))
    th30 = theta_at(S, 30 / 365)
    iv30 = math.sqrt(th30 / (30 / 365))
    card_vrp(ticker, iv30, C["rv21"], C["rv63"], C["rv252"])
