"""NEXUS · Probabilità sul singolo titolo.
1. Ventaglio dei futuri: bootstrap a blocchi dei rendimenti veri (code grasse e grappoli di volatilità inclusi).
2. Probabilità di toccare un obiettivo prima di un livello di discesa (tempo di primo passaggio).
3. Test di casualità: variance ratio di Lo e MacKinlay (1988) con errori robusti, ed esponente di Hurst (DFA)."""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.nexus_style import BLUE, BLUE_RGB, BLUE_LIGHT, INK, SOFT, AMBER, SLATE

N_SIM, BLOCK = 4000, 10


@st.cache_data(ttl=3600, show_spinner=False)
def load(ticker):
    import yfinance as yf
    h = yf.Ticker(ticker).history(period="10y", auto_adjust=True)
    return None if h is None or h.empty else h["Close"].dropna()


@st.cache_data(ttl=3600, show_spinner=False)
def simulate(_r, key, H, drift_mode, seed=7):
    """Bootstrap stazionario a blocchi (Politis-Romano): pezzi di storia vera di lunghezza media BLOCK giorni, ricuciti a caso."""
    r = np.asarray(_r, float)
    if drift_mode == "neutro":
        r = r - r.mean()                                  # nessuna direzione presunta: solo l'ampiezza dei movimenti
    n = len(r)
    rng = np.random.default_rng(seed)
    idx = np.empty((N_SIM, H), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, N_SIM)
    new = rng.random((N_SIM, H)) < 1 / BLOCK
    jump = rng.integers(0, n, (N_SIM, H))
    for t in range(1, H):
        idx[:, t] = np.where(new[:, t], jump[:, t], (idx[:, t - 1] + 1) % n)
    return np.cumsum(r[idx], axis=1)                      # log-rendimenti cumulati


def first_passage(L, up, dn):
    """Per ogni scenario: quale livello viene toccato per primo e quando."""
    hit_u = L >= math.log(up)
    hit_d = L <= math.log(dn)
    H = L.shape[1]
    tu = np.where(hit_u.any(1), hit_u.argmax(1), H + 1)
    td = np.where(hit_d.any(1), hit_d.argmax(1), H + 1)
    return tu, td


def variance_ratio(r, q):
    r = np.asarray(r, float)
    n = len(r)
    mu = r.mean()
    v1 = np.sum((r - mu) ** 2) / (n - 1)
    rq = np.convolve(r, np.ones(q), "valid")
    m = q * (n - q + 1) * (1 - q / n)
    vq = np.sum((rq - q * mu) ** 2) / m
    vr = vq / v1
    a = (r - mu) ** 2
    den = np.sum(a) ** 2
    th = sum((2 * (q - j) / q) ** 2 * (np.sum(a[j:] * a[:-j]) * n / den) for j in range(1, q))
    z = (vr - 1) / math.sqrt(th / n) if th > 0 else float("nan")
    return float(vr), float(z)


def hurst_dfa(r, scales=(8, 16, 32, 64, 128, 256)):
    y = np.cumsum(np.asarray(r, float) - np.mean(r))
    F = []
    for s in scales:
        m = len(y) // s
        if m < 4:
            continue
        seg = y[: m * s].reshape(m, s)
        x = np.arange(s)
        res = []
        for row in seg:
            c = np.polyfit(x, row, 1)
            res.append(np.mean((row - np.polyval(c, x)) ** 2))
        F.append((s, math.sqrt(np.mean(res))))
    if len(F) < 3:
        return float("nan")
    s, f = np.log([a for a, _ in F]), np.log([b for _, b in F])
    return float(np.polyfit(s, f, 1)[0])


# ════════════════════════════ grafici ════════════════════════════
def fan_fig(close, L, up, dn, H, sym):
    spot = float(close.iloc[-1])
    hist = close.iloc[-252:]
    fut = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=H)
    fig = go.Figure()
    pick = np.random.default_rng(1).choice(L.shape[0], 260, replace=False)
    X, Y = [], []
    for i in pick:
        X += list(fut) + [None]
        Y += list(spot * np.exp(L[i])) + [None]
    fig.add_trace(go.Scattergl(x=X, y=Y, mode="lines", line=dict(width=0.6, color=f"rgba({BLUE_RGB},0.10)"), hoverinfo="skip", showlegend=False))
    P = spot * np.exp(np.percentile(L, [5, 50, 95], axis=0))
    for row, dash, nm in ((P[0], "dot", "5%"), (P[1], "solid", "mediana"), (P[2], "dot", "95%")):
        fig.add_trace(go.Scatter(x=fut, y=row, mode="lines", line=dict(color=BLUE_LIGHT, width=1.4 if nm == "mediana" else 1, dash=dash), name=nm,
                                 hovertemplate="%{x|%d/%m/%Y}: " + sym + "%{y:,.2f}<extra>" + nm + "</extra>"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines", line=dict(color=INK, width=1.4), name="prezzo", showlegend=False,
                             hovertemplate="%{x|%d/%m/%Y}: " + sym + "%{y:,.2f}<extra></extra>"))
    for lv, lab, col in ((up, "obiettivo", BLUE), (dn, "discesa", AMBER)):
        fig.add_hline(y=lv, line=dict(color=col, width=1, dash="dash"))
        fig.add_annotation(x=1, xref="paper", y=lv, text=f"{lab} {sym}{lv:,.2f}", showarrow=False, xanchor="right", yanchor="bottom",
                           font=dict(size=10, color=col), bgcolor="rgba(5,8,15,.7)")
    lo, hi = np.percentile(spot * np.exp(L[:, -1]), [1, 99])
    fig.update_yaxes(range=[min(dn, hist.min(), lo) * 0.95, max(up, hist.max(), hi) * 1.03], tickprefix=sym)
    fig.update_layout(height=430, margin=dict(l=50, r=10, t=40, b=30), showlegend=False,
                      title=dict(text=f"Ventaglio dei futuri · {N_SIM:,} scenari ricuciti dalla storia vera".replace(",", "."), x=0.01))
    return fig


def vr_fig(rows):
    q = [f"{r[0]} g" for r in rows]
    vr = [r[1] for r in rows]
    err = [1.96 * (r[1] - 1) / r[2] if r[2] and abs(r[2]) > 1e-9 else 0 for r in rows]
    fig = go.Figure(go.Scatter(x=q, y=vr, mode="markers+lines", line=dict(color=BLUE_LIGHT, width=1.4),
                               marker=dict(size=8, color=[BLUE if abs(r[2]) > 1.96 else SLATE for r in rows]),
                               error_y=dict(type="data", array=[abs(e) for e in err], color="rgba(169,188,255,.35)", thickness=1, width=4),
                               hovertemplate="%{x}: VR %{y:.2f}<extra></extra>"))
    fig.add_hline(y=1, line=dict(color="rgba(220,227,238,.45)", width=1, dash="dot"))
    fig.add_annotation(x=1, xref="paper", y=1, text="passeggiata casuale", showarrow=False, xanchor="right", yanchor="bottom",
                       font=dict(size=10, color=SOFT))
    fig.update_layout(height=300, margin=dict(l=46, r=10, t=40, b=30), showlegend=False,
                      title=dict(text="Variance ratio per orizzonte · sopra 1 = i movimenti proseguono, sotto 1 = tornano indietro", x=0.01))
    return fig


# ════════════════════════════ pagina ════════════════════════════
def render(ticker, sym="$", target=None):
    st.markdown("<div style='font-size:.64rem;letter-spacing:1.6px;color:#56627A;margin:22px 0 2px;text-transform:uppercase'>Probabilità · obiettivo, discesa, casualità</div>",
                unsafe_allow_html=True)
    close = load(ticker)
    if close is None or len(close) < 500:
        st.caption("Storico troppo corto per le simulazioni (servono almeno 2 anni).")
        return
    spot = float(close.iloc[-1])
    r = np.log(close).diff().dropna().values
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1.2])
    up = c1.number_input(f"Obiettivo ({sym})", value=round(float(target if target and target > spot else spot * 1.25), 2), step=1.0, key=f"pb_up_{ticker}")
    dn = c2.number_input(f"Livello di discesa ({sym})", value=round(spot * 0.8, 2), step=1.0, key=f"pb_dn_{ticker}")
    hz = c3.selectbox("Orizzonte", ["3 mesi", "6 mesi", "1 anno", "2 anni"], index=2, key=f"pb_hz_{ticker}")
    dm = c4.radio("Direzione", ["neutra", "storica del titolo"], horizontal=True, key=f"pb_dm_{ticker}",
                  help="Neutra: nessuna tendenza presunta, solo l'ampiezza dei movimenti. Storica: ripete anche la crescita media passata (ottimistico per i titoli saliti molto).")
    H = {"3 mesi": 63, "6 mesi": 126, "1 anno": 252, "2 anni": 504}[hz]
    if not (dn < spot < up):
        st.caption("L'obiettivo deve stare sopra il prezzo di oggi e il livello di discesa sotto.")
        return
    L = simulate(r, f"{ticker}{len(r)}{close.index[-1]:%Y%m%d}", H, "neutro" if dm == "neutra" else "storica")
    tu, td = first_passage(L, up / spot, dn / spot)
    p_up_first = float(np.mean(tu < td))
    p_dn_first = float(np.mean(td < tu))
    p_none = 1 - p_up_first - p_dn_first
    med_t = float(np.median(tu[tu < td])) if (tu < td).any() else float("nan")
    p_end_up = float(np.mean(L[:, -1] >= math.log(up / spot)))
    st.plotly_chart(fan_fig(close, L, up, dn, H, sym), width="stretch", config=dict(displayModeBar=False), key=f"pb_fan_{ticker}")
    k = st.columns(4)
    cards = [("Obiettivo prima della discesa", f"{p_up_first:.0%}", f"tempo mediano {med_t / 21:.1f} mesi" if med_t == med_t else "—"),
             ("Discesa prima dell'obiettivo", f"{p_dn_first:.0%}", f"{(dn / spot - 1):+.0%} dal prezzo"),
             ("Nessuno dei due entro " + hz, f"{p_none:.0%}", "il prezzo resta in mezzo"),
             ("Sopra l'obiettivo alla fine", f"{p_end_up:.0%}", "anche toccarlo e ripassarci sotto conta come no")]
    for col, (a, b, c) in zip(k, cards):
        col.markdown(f"<div class='metric-box' style='text-align:left;padding:12px 14px'><div class='metric-label'>{a}</div><div class='metric-value'>{b}</div>"
                     f"<div class='metric-sub'>{c}</div></div>", unsafe_allow_html=True)
    from modules.nexus_formule import card_passaggio, card_casualita
    card_passaggio(ticker, sym, spot, up, dn, hz, p_up_first, p_dn_first, dm)

    rows = []
    for q in (2, 5, 10, 21, 63):
        vr, z = variance_ratio(r[-2520:], q)
        rows.append((q, vr, z))
    Hh = hurst_dfa(r[-2520:])
    st.plotly_chart(vr_fig(rows), width="stretch", config=dict(displayModeBar=False), key=f"pb_vr_{ticker}")
    card_casualita(ticker, rows, Hh)
