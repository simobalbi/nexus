"""NEXUS · Frontiera efficiente del portafoglio reale (Markowitz, 1952).
Nuvola di portafogli casuali con gli stessi titoli, frontiera senza vendite allo scoperto, e dove stai tu.
I rendimenti attesi storici sono molto rumorosi: vengono ristretti a metà verso la media comune (shrinkage)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.nexus_style import BLUE, BLUE_RGB, BLUE_LIGHT, INK, SOFT, AMBER, ORANGE

RF = 0.025


def _stats(w, mu, cov):
    r = float(w @ mu)
    v = float(np.sqrt(w @ cov @ w))
    return r, v


def compute(R, w_now, n_rand=4000):
    from scipy.optimize import minimize
    X = R.values
    mu_h = X.mean(0) * 252
    mu = 0.5 * mu_h + 0.5 * mu_h.mean()                      # metà storia, metà media comune
    S = np.cov(X.T) * 252
    cov = 0.7 * S + 0.3 * np.diag(np.diag(S))                 # covarianza ristretta verso la diagonale
    n = len(mu)
    rng = np.random.default_rng(3)
    W = rng.dirichlet(np.ones(n) * 0.7, n_rand)
    cloud = np.array([[w @ mu, np.sqrt(w @ cov @ w)] for w in W])
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    bnd = [(0, 1)] * n
    x0 = np.ones(n) / n
    mv = minimize(lambda w: w @ cov @ w, x0, bounds=bnd, constraints=cons, method="SLSQP").x
    ms = minimize(lambda w: -(w @ mu - RF) / np.sqrt(w @ cov @ w), x0, bounds=bnd, constraints=cons, method="SLSQP").x
    r_lo, r_hi = float(mv @ mu), float(mu.max())
    front = []
    for tr in np.linspace(r_lo, r_hi, 28):
        res = minimize(lambda w: w @ cov @ w, x0, bounds=bnd, method="SLSQP",
                       constraints=cons + [{"type": "eq", "fun": lambda w, tr=tr: w @ mu - tr}])
        if res.success:
            front.append((tr, float(np.sqrt(res.x @ cov @ res.x))))
    try:
        from modules.portfolio_rischio import risk_parity
        rp = np.asarray(risk_parity(cov), float)
    except Exception:
        iv = 1 / np.sqrt(np.diag(cov))
        rp = iv / iv.sum()
    pts = {"Il tuo portafoglio": np.asarray(w_now, float), "Pesi uguali": x0, "Parità di rischio": rp,
           "Varianza minima": mv, "Massimo Sharpe": ms}
    P = {k: (*_stats(v, mu, cov), v) for k, v in pts.items()}
    return dict(cloud=cloud, front=np.array(front), P=P, mu=mu, cols=list(R.columns))


def fig(F):
    c = F["cloud"]
    sh = (c[:, 0] - RF) / c[:, 1]
    g = go.Figure()
    g.add_trace(go.Scattergl(x=c[:, 1] * 100, y=c[:, 0] * 100, mode="markers",
                             marker=dict(size=3, color=sh, colorscale=[[0, "rgba(86,98,122,0.35)"], [1, f"rgba({BLUE_RGB},0.55)"]], line=dict(width=0)),
                             hoverinfo="skip", showlegend=False))
    if len(F["front"]):
        fr = F["front"]
        g.add_trace(go.Scatter(x=fr[:, 1] * 100, y=fr[:, 0] * 100, mode="lines", line=dict(color=BLUE_LIGHT, width=2), name="frontiera efficiente",
                               hovertemplate="volatilità %{x:.1f}%<br>rendimento atteso %{y:.1f}%<extra>frontiera</extra>"))
    style = {"Il tuo portafoglio": (ORANGE, "circle", 13), "Pesi uguali": (SOFT, "square", 9), "Parità di rischio": (BLUE_LIGHT, "diamond", 10),
             "Varianza minima": (INK, "triangle-down", 10), "Massimo Sharpe": (BLUE, "star", 13)}
    for k, (r, v, w) in F["P"].items():
        col, sym, sz = style[k]
        g.add_trace(go.Scatter(x=[v * 100], y=[r * 100], mode="markers+text", marker=dict(color=col, symbol=sym, size=sz, line=dict(width=1, color="#05080F")),
                               text=[k], textposition="middle right", textfont=dict(size=10.5, color=col), name=k,
                               hovertemplate=f"{k}<br>volatilità %{{x:.1f}}%<br>rendimento atteso %{{y:.1f}}%<extra></extra>"))
    g.update_layout(height=470, showlegend=False, margin=dict(l=50, r=20, t=44, b=40),
                    title=dict(text="Frontiera efficiente · 4.000 portafogli casuali con i tuoi stessi titoli", x=0.01))
    g.update_xaxes(title="volatilità annua", ticksuffix="%")
    g.update_yaxes(title="rendimento atteso (ristretto)", ticksuffix="%")
    return g


def render(R, w_now):
    if R is None or R.shape[1] < 2 or len(R) < 120:
        return
    st.markdown("<div style='font-size:.64rem;letter-spacing:1.6px;color:#56627A;margin:22px 0 2px;text-transform:uppercase'>Frontiera efficiente</div>",
                unsafe_allow_html=True)
    F = compute(R, w_now)
    st.plotly_chart(fig(F), width="stretch", config=dict(displayModeBar=False), key="pf_frontiera")
    rows = []
    for k, (r, v, w) in F["P"].items():
        top = sorted(zip(F["cols"], w), key=lambda z: -z[1])[:3]
        rows.append({"portafoglio": k, "rendimento atteso": r, "volatilità": v, "Sharpe": (r - RF) / v if v else np.nan,
                     "pesi principali": ", ".join(f"{t} {x:.0%}" for t, x in top if x > 0.005)})
    st.dataframe(pd.DataFrame(rows).style.format({"rendimento atteso": "{:.1%}", "volatilità": "{:.1%}", "Sharpe": "{:.2f}"}), width="stretch", hide_index=True)
    from modules.nexus_formule import card_markowitz
    me, ms = F["P"]["Il tuo portafoglio"], F["P"]["Massimo Sharpe"]
    card_markowitz(me[0], me[1], ms[0], ms[1], RF)
