"""
NEXUS — Portfolio Lab Pro · blocchi 2 e 3
- Analisi NEXUS di ogni titolo (score assoluto + DCF Pro con Monte Carlo)
- Pannello pesi con grafici in tempo reale e pesi pronti (parti uguali, risk parity, minima volatilità, ottimale NEXUS)
- Proiezione completa: DCF + consenso + CAPM + contesto macro, rischio con code spesse, in euro
- Proiezione solo DCF: i 5.000 scenari DCF di ogni titolo combinati con shock correlati tra i titoli
"""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf
from scipy.optimize import minimize

try:
    from modules import dcf_pro as D
except Exception:
    import dcf_pro as D

C, _it, _pct, _lbl, _card, _layout, _hex_rgba = D.C, D._it, D._pct, D._lbl, D._card, D._layout, D._hex_rgba

ERP = 0.045
N_PATHS = 5000
MONTHS = D.YEARS * 12
W_DCF, W_CAPM, W_ANALYST = 0.40, 0.40, 0.20
ANALYST_HAIRCUT = 0.5          # i target degli analisti sono storicamente ottimisti: ne usiamo metà
MAX_W = 0.30                   # peso massimo per titolo nei pesi automatici


# ══════════════════════════════════════════════════════════════════
#  ANALISI DEI SINGOLI TITOLI
# ══════════════════════════════════════════════════════════════════
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def analyze_one(t):
    out = dict(ticker=t, kind="nodata", name=t, sector="—", score=None)
    try:
        raw = D.load_raw(t)
    except Exception:
        return out
    info = raw.get("info") or {}
    qt = (info.get("quoteType") or "").upper()
    price = D._f(info.get("currentPrice")) or D._f(info.get("regularMarketPrice")) or D._f(info.get("previousClose"))
    out.update(name=info.get("shortName") or info.get("longName") or t, sector=info.get("sector") or ("ETF" if qt == "ETF" else "—"),
               price=price, currency=info.get("currency") or "USD", target=D._f(info.get("targetMeanPrice")),
               n_an=D._f(info.get("numberOfAnalystOpinions")), qtype=qt)
    # score NEXUS (lo stesso della pagina del singolo titolo)
    try:
        from dataengine.fetcher import fetch_all
        from modules.factor_screener import compute_absolute_score
        sc = compute_absolute_score(fetch_all(t))
        out["score"] = sc.get("final_score")
    except Exception:
        pass
    if qt in ("ETF", "MUTUALFUND"):
        out["kind"] = "etf"
        return out
    f = D.build_fundamentals(raw)
    if f.get("error") or not f.get("price") or not f.get("shares"):
        return out
    if f["is_financial"]:
        out["kind"] = "fin"
        return out
    w = D.compute_wacc(f)
    a, meta = D.default_assumptions(f, w)
    sim = D._simulate_core(f, a, meta["cyclical"])
    p0, p1, p3 = sim["H"][0]["pct"], sim["H"][1]["pct"], sim["H"][3]["pct"]
    fv0 = sim["H"][0]["fv"]
    out.update(kind="dcf", f=f, a=a, cyc=meta["cyclical"], wacc=w["wacc"],
               fv_med=p0[50], fv_p10=p0[10], fv_p90=p0[90],
               prob_under=float(np.mean(fv0[np.isfinite(fv0)] > f["price"])),
               exp1=p1[50] / f["price"] - 1, exp3=(p3[50] / f["price"]) ** (1 / 3) - 1)
    return out


def analyze_all(tickers):
    """Analizza tutti i titoli in parallelo, con barra di avanzamento."""
    res = {}
    bar = st.progress(0.0, text="Analisi NEXUS dei titoli (score + DCF)...")
    with ThreadPoolExecutor(max_workers=min(6, len(tickers))) as ex:
        futs = {t: ex.submit(analyze_one, t) for t in tickers}
        for i, t in enumerate(tickers):
            try:
                res[t] = futs[t].result()
            except Exception:
                res[t] = dict(ticker=t, kind="nodata", name=t, sector="—", score=None)
            bar.progress((i + 1) / len(tickers), text=f"Analisi NEXUS: {t} ({i + 1}/{len(tickers)})")
    bar.empty()
    return res


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def macro_context():
    """VIX attuale vs mediana 10 anni → regime di volatilità."""
    out = dict(vix=None, vix_med=19.5, scale=1.0, regime="normale")
    try:
        h = yf.Ticker("^VIX").history(period="10y")["Close"].dropna()
        if len(h) > 250:
            out["vix"], out["vix_med"] = float(h.iloc[-1]), float(h.median())
            out["scale"] = float(np.clip(out["vix"] / out["vix_med"], 0.8, 1.6))
            out["regime"] = "teso" if out["scale"] > 1.2 else ("calmo" if out["scale"] < 0.9 else "normale")
    except Exception:
        pass
    return out


def expected_returns(H, tickers, betas, rf):
    """Rendimento atteso annuo in euro per titolo: media pesata di DCF, CAPM e consenso analisti."""
    rows = []
    for t in tickers:
        h = H[t]
        beta = betas.get(t, 1.0)
        capm = rf + beta * ERP
        dcf = h.get("exp3") if h.get("kind") == "dcf" else None
        ana = None
        if h.get("target") and h.get("price") and (h.get("n_an") or 0) >= 3:
            ana = ANALYST_HAIRCUT * (h["target"] / h["price"] - 1)
        parts = [(W_DCF, dcf), (W_CAPM, capm), (W_ANALYST, ana)]
        parts = [(wt, v) for wt, v in parts if v is not None and np.isfinite(v)]
        tot = sum(wt for wt, _ in parts)
        mu = sum(wt * v for wt, v in parts) / tot if tot else capm
        rows.append(dict(ticker=t, mu=float(np.clip(mu, -0.25, 0.40)), capm=capm, dcf=dcf, ana=ana, beta=beta))
    return pd.DataFrame(rows).set_index("ticker")


# ══════════════════════════════════════════════════════════════════
#  PESI AUTOMATICI
# ══════════════════════════════════════════════════════════════════
def _bounded(fun, n, cap=MAX_W):
    cap = max(cap, 1.0 / n + 1e-6)
    res = minimize(fun, np.ones(n) / n, method="SLSQP", bounds=[(0.0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options=dict(maxiter=300))
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def preset_weights(kind, cov, mu):
    n = len(mu)
    if kind == "equal" or n == 1:
        return np.ones(n) / n
    if kind == "riskparity":
        w = np.ones(n) / n
        for _ in range(500):
            rc = w * (cov @ w)
            w = w * (rc.mean() / np.maximum(rc, 1e-12)) ** 0.5
            w /= w.sum()
        return w
    if kind == "minvol":
        return _bounded(lambda w: w @ cov @ w, n)
    if kind == "nexus":          # massima utilità media-varianza (avversione al rischio 2,5), pesi max 30%
        return _bounded(lambda w: -(w @ mu - 1.25 * w @ cov @ w), n)
    return np.ones(n) / n


# ══════════════════════════════════════════════════════════════════
#  SIMULAZIONI
# ══════════════════════════════════════════════════════════════════
def simulate_full(mu, cov, w, vol_scale, n=N_PATHS, seed=11, df=5):
    """Monte Carlo mensile su 10 anni, ribilanciamento mensile, code spesse (t di Student a 5 gradi)
    con shock comuni (i crolli arrivano insieme) e volatilità del primo anno scalata col VIX."""
    rng = np.random.default_rng(seed)
    k = len(mu)
    L = np.linalg.cholesky(cov / 12 + np.eye(k) * 1e-10)
    drift = np.log1p(mu) / 12 - np.diag(cov) / 24
    m = np.arange(1, MONTHS + 1)
    sched = np.where(m <= 12, vol_scale, np.where(m <= 24, vol_scale + (1 - vol_scale) * (m - 12) / 12, 1.0))
    nav = np.ones((n, MONTHS + 1), dtype=np.float32)
    v = np.ones(n)
    for j in range(MONTHS):
        z = rng.standard_normal((n, k)) @ L.T
        g = np.sqrt((df - 2) / rng.chisquare(df, size=(n, 1)))
        r = np.exp(drift + sched[j] * g * z) - 1
        v = v * (1 + r @ w)
        nav[:, j + 1] = v
    return nav


@st.cache_data(max_entries=30, show_spinner=False)
def simulate_historical(X, w, n=N_PATHS, seed=31, block=20):
    """Block bootstrap stazionario (Politis-Romano) sui rendimenti giornalieri REALI in euro dei titoli.
    Si pescano blocchi di giorni consecutivi (lunghezza media 20 giorni), le stesse date per tutti i titoli:
    restano intatti i crolli veri, i periodi agitati che si susseguono e le correlazioni reali."""
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    rp = np.log1p(X @ w)                       # rendimento giornaliero del portafoglio ai pesi obiettivo
    T = len(rp)
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, T, n)
    nav = np.ones((n, MONTHS + 1), dtype=np.float32)
    acc = np.zeros(n)
    for m in range(MONTHS):
        for _ in range(21):
            jump = rng.random(n) < 1.0 / block
            pos = np.where(jump, rng.integers(0, T, n), (pos + 1) % T)
            acc += rp[pos]
        nav[:, m + 1] = np.exp(acc)
    return nav


@st.cache_data(max_entries=30, show_spinner=False)
def simulate_full_cached(mu, cov, w, vol_scale):
    return simulate_full(np.asarray(mu), np.asarray(cov), np.asarray(w), vol_scale)


def _drivers_from_z(f, a, cyclical, z):
    """Stessa logica di dcf_pro.sample_drivers, ma con shock forniti dall'esterno (correlati tra titoli)."""
    zg, zp, zm, zs, zw, zt, zr = z.T
    sd_g = max(0.04, 0.30 * abs(a["g1"]), (f.get("cons_disp") or 0) / 2)
    sd_g2 = max(0.03, 0.35 * abs(a["g2"]), 0.5 * sd_g)
    sd_m = max(0.025, (0.25 if cyclical else 0.15) * abs(a["mt"]))
    wacc = np.clip(a["wacc"] + 0.0075 * zw, 0.05, 0.17)
    gT = np.minimum(np.clip(a["gT"] + 0.005 * zt, 0.005, 0.04), wacc - 0.015)
    spread = max(a["roicT"] - a["wacc"], 0.0)
    return dict(g1=a["g1"] + sd_g * zg, g2=a["g2"] + sd_g2 * zg, phi=np.clip(a["phi"] + 0.08 * zp, 0.5, 0.95),
                mt=np.clip(a["mt"] + sd_m * zm, -0.3, 0.75), s2c=a["s2c"] * np.exp(0.25 * zs), wacc=wacc, gT=gT,
                roicT=wacc + np.maximum(spread * (1 + 0.5 * zr), 0.0))


def simulate_dcf_portfolio(H, tickers, w, corr, mu_capm, vol, n=N_PATHS, seed=23):
    """Prezzo atteso mese per mese di ogni titolo (scenari DCF con convergenza prezzo→valore),
    con shock correlati: i driver di business seguono le correlazioni storiche tra i titoli,
    WACC e crescita terminale sono quasi comuni a tutti (dipendono dai tassi).
    Titoli senza DCF (ETF, banche): modello di mercato con lo stesso shock correlato."""
    rng = np.random.default_rng(seed)
    k = len(tickers)
    Lb = np.linalg.cholesky(corr + np.eye(k) * 1e-8)
    rate_corr = np.full((k, k), 0.8)
    np.fill_diagonal(rate_corr, 1.0)
    Lr = np.linalg.cholesky(rate_corr)
    E = rng.standard_normal((n, 7, k))
    for d in range(7):
        E[:, d, :] = E[:, d, :] @ (Lr if d in (4, 5) else Lb).T
    Lw = np.linalg.cholesky(D.CORR)
    tau = np.arange(0, MONTHS + 1) / 12.0
    i0 = np.minimum(np.floor(tau).astype(int), D.YEARS - 1)
    fr = tau - i0
    decay = np.exp(-D.LAMBDA * tau)
    ratio = np.zeros((n, MONTHS + 1), dtype=np.float32)
    v0 = np.zeros(n)
    for j, t in enumerate(tickers):
        h = H[t]
        if h.get("kind") == "dcf":
            z = E[:, :, j] @ Lw.T
            d = _drivers_from_z(h["f"], h["a"], h["cyc"], z)
            val = D.run_model(h["f"], **d)["val"]
            p0 = h["f"]["price"]
            V = val[:, i0] * (1 - fr) + val[:, i0 + 1] * fr
            P = np.maximum(V + (p0 - val[:, [0]]) * decay[None, :], 0.0)
            r_j = P / p0
            v0_j = np.clip(val[:, 0] / p0, 0, None)
        else:
            m, s = mu_capm[j], vol[j]
            zz = E[:, 0, j][:, None]
            r_j = np.exp((math.log1p(m) - s * s / 2) * tau[None, :] + s * np.sqrt(tau)[None, :] * zz)
            v0_j = np.ones(n)
        r_j = np.where(np.isfinite(r_j), r_j, 1.0)
        ratio += (w[j] * r_j).astype(np.float32)
        v0 += w[j] * np.where(np.isfinite(v0_j), v0_j, 1.0)
    return ratio, v0


def horizon_stats(paths, v0=None):
    """Percentili e rango a oggi (valore DCF) e alle scadenze 1/3/5/10 anni."""
    out = {}
    for h in D.HORIZONS:
        x = v0 if (h == 0 and v0 is not None) else paths[:, h * 12].astype(float)
        if x is None:
            continue
        ok = np.isfinite(x)
        pct = {p: float(np.nanpercentile(x[ok], p)) for p in (1, 5, 10, 15, 25, 30, 50, 70, 75, 85, 90, 95, 99)}
        rank = np.argsort(np.argsort(np.where(ok, x, -np.inf))) / max(len(x) - 1, 1) * 100
        named = []
        for name, p, col in D.SCEN:
            band = np.where(ok & (np.abs(rank - p) <= 1.0))[0]
            i = int(band[np.argmin(np.abs(x[band] - pct[p]))]) if len(band) else int(np.nanargmin(np.abs(x - pct[p])))
            named.append(dict(name=name, p=p, color=col, idx=i, v=float(x[i])))
        out[h] = dict(x=x, pct=pct, rank=rank, named=named, prob=float(np.mean(x[ok] > 1.0)))
    return out


# ══════════════════════════════════════════════════════════════════
#  GRAFICI
# ══════════════════════════════════════════════════════════════════
def chart_treemap(tickers, w, H, sector_of):
    labels, parents, values, colors, texts, ids = [], [], [], [], [], []
    sec_w = {}
    for t, wt in zip(tickers, w):
        sec_w[sector_of[t]] = sec_w.get(sector_of[t], 0) + wt
    ids.append("ROOT"); labels.append(f"Portafoglio · {len(tickers)} titoli · {len(sec_w)} settori"); parents.append("")
    values.append(float(sum(sec_w.values()))); colors.append(0.0); texts.append("")
    for s, sw in sec_w.items():
        ids.append("S:" + s); labels.append(s); parents.append("ROOT"); values.append(sw)
        colors.append(0.0); texts.append(f"{sw * 100:.1f}%")
    for t, wt in zip(tickers, w):
        h = H[t]
        up = (h["fv_med"] / h["price"] - 1) if h.get("kind") == "dcf" else None
        ids.append("T:" + t); labels.append(t); parents.append("S:" + sector_of[t]); values.append(max(wt, 1e-6))
        colors.append(float(np.clip(up, -0.6, 0.6)) if up is not None else 0.0)
        sub = f"DCF {up * 100:+.0f}%" if up is not None else {"etf": "ETF", "fin": "finanziaria"}.get(h.get("kind"), "n/d")
        sc = f" · score {h['score']:.0f}" if h.get("score") is not None else ""
        texts.append(f"{wt * 100:.1f}%<br>{sub}{sc}")
    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total", text=texts,
        texttemplate="<b>%{label}</b><br>%{text}", textfont=dict(size=15, color="#F8FAFC"),
        marker=dict(colors=colors, colorscale=[[0, "#6B7689"], [0.35, "#3A4356"], [0.5, "#131B2C"], [0.65, "#2A3D7A"], [1, "#7C9BFF"]],
                    cmid=0, cmin=-0.6, cmax=0.6, line=dict(width=2, color="#070B14"), pad=dict(t=26, l=4, r=4, b=4)),
        hovertemplate="<b>%{label}</b><br>%{text}<extra></extra>", tiling=dict(packing="squarify", pad=3),
        root_color="#070B14", pathbar=dict(visible=False)))
    _layout(fig, 470)
    fig.update_layout(margin=dict(l=0, r=0, t=6, b=0))
    return fig


def chart_sector_ring(tickers, w, sector_of):
    sec = {}
    for t, wt in zip(tickers, w):
        sec[sector_of[t]] = sec.get(sector_of[t], 0) + wt
    items = sorted(sec.items(), key=lambda x: -x[1])
    pal = ["#6384FF", "#9DB2FF", "#7C9BFF", "#E3A857", "#8C96A8", "#C5D2FF", "#8FA8FF", "#A9BCFF", "#FF9F43", "#64748B", "#9DB2FF"]
    fig = go.Figure(go.Pie(labels=[i[0] for i in items], values=[i[1] for i in items], hole=0.62, sort=False,
                           marker=dict(colors=pal[:len(items)], line=dict(color="#070B14", width=3)),
                           textinfo="percent", textfont=dict(size=12, color="#F8FAFC"),
                           hovertemplate="%{label}: %{percent}<extra></extra>"))
    hhi = sum(v * v for _, v in items)
    fig.add_annotation(text=f"<b>{len(items)}</b><br><span style='font-size:11px;color:{C['muted']}'>settori</span>",
                       showarrow=False, font=dict(size=22, color=C["text"]))
    _layout(fig, 300, "Settori", legend=True)
    fig.update_layout(legend=dict(font=dict(size=11, color=C["muted"]), x=1.0, y=0.5), margin=dict(l=0, r=0, t=40, b=0))
    return fig, hhi


def chart_weight_risk(tickers, w, rc):
    order = np.argsort(w)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[tickers[i] for i in order], x=[w[i] * 100 for i in order], orientation="h", name="Peso",
                         marker_color=_hex_rgba(C["accent"], 0.8), hovertemplate="%{y}: %{x:.1f}%<extra>Peso</extra>"))
    fig.add_trace(go.Bar(y=[tickers[i] for i in order], x=[rc[i] * 100 for i in order], orientation="h", name="Rischio",
                         marker_color=_hex_rgba(C["red"], 0.75), hovertemplate="%{y}: %{x:.1f}%<extra>Rischio</extra>"))
    fig.update_layout(barmode="group", bargap=0.3)
    _layout(fig, 300, "Peso vs rischio", legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11, color=C["muted"])), margin=dict(l=0, r=0, t=40, b=0))
    fig.update_xaxes(ticksuffix="%")
    return fig


def chart_fan(paths, hs, h, capital, title_val, envelope=False):
    today = pd.Timestamp.today().normalize()
    xs = [today + pd.DateOffset(months=int(m)) for m in range(MONTHS + 1)]
    blk = hs[h] if h in hs else hs[1]
    rank = blk["rank"]
    n = paths.shape[0]
    pick = np.random.default_rng(3).choice(n, size=min(320, n), replace=False)
    m_end = {1: 12, 3: 36, 5: 60}.get(h, MONTHS)
    x_max = xs[m_end] + pd.DateOffset(months={12: 7, 36: 12, 60: 16}.get(m_end, 34))
    fig = go.Figure()
    nb = 18
    xs_arr = np.append(np.array(xs, dtype="datetime64[ns]"), np.datetime64("NaT"))
    rk = rank[pick]
    for b in range(nb):
        lo, hi = b * 100 / nb, (b + 1) * 100 / nb
        ids = pick[(rk >= lo) & ((rk < hi) | ((b == nb - 1) & (rk >= hi)))]
        if not len(ids):
            continue
        Y = np.hstack([np.round(paths[ids].astype(float) * capital), np.full((len(ids), 1), np.nan)]).ravel()
        X = np.tile(xs_arr, len(ids))
        r_, g_, b_ = D._grad((lo + hi) / 200)
        fig.add_trace(go.Scatter(x=X, y=Y, mode="lines", line=dict(width=0.9, color=f"rgba({r_},{g_},{b_},0.17)"),
                                 hoverinfo="skip", showlegend=False, connectgaps=False))
    fig.add_hline(y=capital, line=dict(color="rgba(226,232,240,0.35)", width=1, dash="dot"))
    fig.add_trace(go.Scatter(x=[today], y=[capital], mode="markers", showlegend=False,
                             marker=dict(size=11, color=C["text"], line=dict(width=2, color="#070B14")),
                             hovertemplate=f"Oggi: € {_it(capital, 0)}<extra></extra>"))
    lab_m = h * 12 if h else MONTHS
    ends = []
    qs = np.percentile(paths, [s_["p"] for s_ in blk["named"]], axis=0) if envelope else None
    for qi, s in enumerate(blk["named"]):
        y = (qs[qi] if envelope else paths[s["idx"]]) * capital
        fig.add_trace(go.Scatter(x=xs, y=y, mode="lines", line=dict(width=3 if s["name"] == "Base" else 2.2, color=s["color"]),
                                 name=s["name"], hovertemplate="%{x|%d/%m/%Y}: € %{y:,.0f}" + f"<extra>{s['name']}</extra>"))
        fig.add_trace(go.Scatter(x=[xs[m] for m in (12, 36, 60, 120)], y=[y[m] for m in (12, 36, 60, 120)], mode="markers",
                                 marker=dict(size=7, color=s["color"], line=dict(width=1, color="#070B14")),
                                 hoverinfo="skip", showlegend=False))
        ends.append((float(y[lab_m]), s))
    sub = paths[pick][:, :m_end + 1] * capital
    lo_y, hi_y = np.nanpercentile(sub, 2), np.nanpercentile(sub, 97)
    lo_y = min(lo_y, capital)
    span = (hi_y - lo_y) or 1
    ends.sort(key=lambda e: e[0])
    gap, top, bot = span * 0.065, hi_y + span * 0.08, max(lo_y - span * 0.08, 0)
    placed = [min(max(y_, bot), top) for y_, _ in ends]
    for i in range(1, len(placed)):                       # spingi in su chi si sovrappone
        placed[i] = max(placed[i], placed[i - 1] + gap)
    if placed and placed[-1] > top:                       # se si esce in alto, ricompatta dall'alto verso il basso
        placed[-1] = top
        for i in range(len(placed) - 2, -1, -1):
            placed[i] = min(placed[i], placed[i + 1] - gap)
    for (y_, s), yl in zip(ends, placed):
        fig.add_annotation(x=xs[lab_m], y=yl, xanchor="left", xshift=8, showarrow=False, bgcolor="rgba(11,17,32,0.75)",
                           text=f"<b style='color:{s['color']}'>{s['name']}</b> <span style='color:{C['muted']}'>€ {_it(y_, 0)}</span>",
                           font=dict(size=11))
    for mm in (1, 3, 5, 10):
        dt = D._hz_date(mm)
        if dt > x_max:
            continue
        sel = mm == h
        fig.add_vline(x=dt, line=dict(color=C["accent"] if sel else "rgba(148,163,184,0.25)", width=2 if sel else 1,
                                      dash="solid" if sel else "dot"))
        fig.add_annotation(x=dt, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                           text=f"<b>{mm} {'ANNO' if mm == 1 else 'ANNI'}</b><br>{D.MESI_IT[dt.month - 1]} {dt.year}",
                           font=dict(size=10, color=C["accent"] if sel else C["muted"]))
    fig.add_vline(x=today, line=dict(color=C["dim"], width=1, dash="dot"))
    fig.add_annotation(x=today, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                       text=f"<b>OGGI</b><br>{today.strftime('%d/%m/%Y')}", font=dict(size=10, color=C["muted"]))
    fig.update_yaxes(range=[max(lo_y - span * 0.1, 0), hi_y + span * 0.1], tickprefix="€ ", automargin=True)
    fig.update_xaxes(range=[today - pd.DateOffset(months=2), x_max])
    _layout(fig, 540)
    fig.update_layout(margin=dict(l=10, r=20, t=46, b=10), title=dict(text=""))
    return fig


def chart_dist(hs, h, capital, label):
    blk = hs[h]
    x = blk["x"][np.isfinite(blk["x"])] * capital
    p = {k: v * capital for k, v in blk["pct"].items()}
    lo, hi = min(p[1], capital * 0.9), max(p[99], capital * 1.1)
    edges = np.linspace(lo, hi, 61)
    cnt, _ = np.histogram(x[(x >= lo) & (x <= hi)], bins=edges)
    ctr = (edges[:-1] + edges[1:]) / 2
    dens = cnt / len(x) * 100
    fig = go.Figure(go.Bar(x=ctr, y=dens, width=(edges[1] - edges[0]) * 0.92,
                           marker=dict(color=[_hex_rgba(C["green"] if c >= capital else C["red"], 0.78) for c in ctr], line=dict(width=0)),
                           hovertemplate="€ %{x:,.0f}<br>%{y:.1f}% degli scenari<extra></extra>"))
    ymax = dens.max() * 1.25
    fig.add_shape(type="rect", x0=p[10], x1=p[90], y0=0, y1=ymax, fillcolor="rgba(99,132,255,0.05)", line_width=0, layer="below")
    for i, (xv, lab, col, dash) in enumerate([(capital, "Capitale di oggi", C["text"], "solid"), (p[50], "Mediana", C["amber"], "dash")]):
        fig.add_vline(x=xv, line=dict(color=col, width=2, dash=dash))
        fig.add_annotation(x=xv, y=ymax * (0.97 - 0.11 * i), text=f"<b>{lab}</b> € {_it(xv, 0)}", showarrow=False, xanchor="left",
                           xshift=5, font=dict(size=11, color=col), bgcolor="rgba(15,23,42,0.85)")
    fig.update_yaxes(ticksuffix="%", range=[0, ymax])
    fig.update_xaxes(tickprefix="€ ")
    return _layout(fig, 340, f"{label} · 5.000 scenari <span style='font-size:11px;color:#6384FF'>· banda azzurra = 80% centrale</span>")


# ══════════════════════════════════════════════════════════════════
#  HTML
# ══════════════════════════════════════════════════════════════════
def _kpi(label, value, sub="", color=None, big=False):
    fs = "1.6rem" if big else "1.25rem"
    return (f"<div style='background:{C['card2']};border:1px solid {C['border']};border-radius:12px;padding:12px 14px'>"
            f"{_lbl(label)}<div style='font-family:JetBrains Mono,monospace;font-size:{fs};font-weight:700;color:{color or C['text']}'>{value}</div>"
            f"<div style='font-size:0.72rem;color:{C['dim']};margin-top:2px'>{sub}</div></div>")


def _verdict(prob):
    return D._verdict(prob)


def proj_hero(hs, h, capital, title, value_label_today, note, accent=None):
    blk = hs[h]
    p = blk["pct"]
    med = p[50]
    vc = _verdict(blk["prob"])[1]
    accent = accent or vc
    if h == 0:
        main = f"€ {_it(med * capital, 0)}"
        sub = f"{_pct(med - 1, 1, True)} rispetto al prezzo di mercato"
        prob_l = "Probabilità che valga più del prezzo"
    else:
        main = f"€ {_it(med * capital, 0)}"
        ann = med ** (1 / h) - 1 if med > 0 else float("nan")
        sub = f"{_pct(med - 1, 1, True)} totale · <b>{_pct(ann, 1, True)} l'anno</b>"
        prob_l = f"Probabilità di guadagno {D._hz_name(h)}"
    p10 = p[10] * capital
    p90 = p[90] * capital
    lab = value_label_today if h == 0 else f"Valore atteso {D._hz_name(h)} (mediana)"
    left = (_lbl(title)
            + f"<div style='display:flex;gap:30px;flex-wrap:wrap;margin-top:6px'>"
            + f"<div>{_lbl(lab)}<div style='font-family:JetBrains Mono,monospace;font-size:2.1rem;font-weight:700;color:{C['text']}'>{main}</div>"
            + f"<div style='font-size:0.92rem;font-weight:600;color:{C['green'] if med >= 1 else C['red']}'>{sub}</div></div>"
            + f"<div>{_lbl('Range 80% (p10 – p90)')}<div style='font-family:JetBrains Mono,monospace;font-size:1.3rem;font-weight:600;color:{C['accent']};margin-top:8px'>€ {_it(p10, 0)} – € {_it(p90, 0)}</div></div>"
            + f"<div>{_lbl(prob_l)}<div style='font-family:JetBrains Mono,monospace;font-size:1.3rem;font-weight:700;color:{vc};margin-top:8px'>{_it(blk['prob'] * 100, 0)}%</div></div>"
            + f"<div>{_lbl('Scenario peggiore 5%')}<div style='font-family:JetBrains Mono,monospace;font-size:1.3rem;font-weight:600;color:{C['red']};margin-top:8px'>€ {_it(p[5] * capital, 0)}</div></div>"
            + "</div>"
            + f"<div style='font-size:0.78rem;color:{C['dim']};margin-top:10px'>{note}</div>")
    return f"<div style='margin:6px 0 10px'>{_card(left, accent + '77')}</div>"


def scen_table(hs, h, capital):
    head = ["Scenario", "Percentile", "Valore" if h else "Valore DCF oggi", "Variazione"] + (["Rendimento annuo"] if h else [])
    th = "".join(f"<th style='padding:8px 10px;text-align:{'left' if i == 0 else 'right'};font-size:0.68rem;color:{C['dim']};"
                 f"text-transform:uppercase;letter-spacing:1px'>{x}</th>" for i, x in enumerate(head))
    rows = ""
    for s in reversed(hs[h]["named"]):
        v = s["v"]
        cells = [f"<span style='display:inline-block;width:9px;height:9px;border-radius:2px;background:{s['color']};margin-right:8px'></span>{s['name']}",
                 f"p{s['p']}", f"€ {_it(v * capital, 0)}",
                 f"<span style='color:{C['green'] if v >= 1 else C['red']}'>{_pct(v - 1, 1, True)}</span>"]
        if h:
            a = v ** (1 / h) - 1 if v > 0 else float("nan")
            cells.append(f"<span style='color:{C['green'] if a >= 0 else C['red']}'>{_pct(a, 1, True)}</span>")
        bold = "font-weight:700;" if s["name"] == "Base" else ""
        bg = "background:rgba(227,168,87,0.07);" if s["name"] == "Base" else ""
        rows += f"<tr style='border-top:1px solid {C['border']};{bg}'>" + "".join(
            f"<td style='padding:8px 10px;{bold}text-align:{'left' if i == 0 else 'right'};font-family:{'inherit' if i == 0 else 'JetBrains Mono,monospace'};"
            f"font-size:0.84rem;color:{C['text']}'>{c}</td>" for i, c in enumerate(cells)) + "</tr>"
    return (f"<div style='overflow-x:auto;background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:6px 8px;margin-top:6px'>"
            f"<table style='width:100%;border-collapse:collapse'><thead><tr>{th}</tr></thead><tbody>{rows}</tbody></table></div>")


def holdings_table(tickers, w, H, ER):
    head = ["Titolo", "Peso", "Score NEXUS", "Prezzo", "Fair value DCF", "Sconto/premio", "Prob. sottovalutato",
            "Atteso DCF/anno", "Atteso CAPM", "Analisti (½)", "Rend. atteso usato"]
    th = "".join(f"<th style='padding:8px 9px;text-align:{'left' if i == 0 else 'right'};font-size:0.66rem;color:{C['dim']};"
                 f"text-transform:uppercase;letter-spacing:1px;white-space:nowrap'>{x}</th>" for i, x in enumerate(head))
    rows = ""
    for t, wt in sorted(zip(tickers, w), key=lambda x: -x[1]):
        h, e = H[t], ER.loc[t]
        cur = D._cur_symbol(h.get("currency"))
        dcf = h.get("kind") == "dcf"
        up = h["fv_med"] / h["price"] - 1 if dcf else None
        sc = h.get("score")
        scol = C["green"] if (sc or 0) >= 65 else (C["amber"] if (sc or 0) >= 45 else C["red"])
        kind_txt = {"etf": "ETF · niente DCF", "fin": "finanziaria · niente DCF", "nodata": "dati insufficienti"}.get(h.get("kind"), "")
        cells = [
            f"<b>{t}</b><div style='font-size:0.7rem;color:{C['dim']}'>{(h.get('name') or '')[:26]}</div>",
            f"{wt * 100:.1f}%",
            f"<span style='color:{scol}'>{_it(sc, 0)}</span>" if sc is not None else "—",
            f"{cur}{_it(h.get('price'), 2)}" if h.get("price") else "—",
            f"{cur}{_it(h['fv_med'], 2)}" if dcf else f"<span style='color:{C['dim']};font-size:0.75rem'>{kind_txt}</span>",
            f"<span style='color:{C['green'] if (up or 0) >= 0 else C['red']}'>{_pct(up, 0, True)}</span>" if dcf else "—",
            f"<span style='color:{_verdict(h['prob_under'])[1]}'>{_it(h['prob_under'] * 100, 0)}%</span>" if dcf else "—",
            _pct(e["dcf"], 1, True) if e["dcf"] is not None and np.isfinite(e["dcf"]) else "—",
            _pct(e["capm"], 1, True),
            _pct(e["ana"], 1, True) if e["ana"] is not None and np.isfinite(e["ana"]) else "—",
            f"<b style='color:{C['green'] if e['mu'] >= 0 else C['red']}'>{_pct(e['mu'], 1, True)}</b>",
        ]
        rows += f"<tr style='border-top:1px solid {C['border']}'>" + "".join(
            f"<td style='padding:8px 9px;text-align:{'left' if i == 0 else 'right'};font-family:{'inherit' if i == 0 else 'JetBrains Mono,monospace'};"
            f"font-size:0.82rem;color:{C['text']};white-space:nowrap'>{c}</td>" for i, c in enumerate(cells)) + "</tr>"
    return (f"<div style='overflow-x:auto;background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:6px 8px'>"
            f"<table style='width:100%;border-collapse:collapse'><thead><tr>{th}</tr></thead><tbody>{rows}</tbody></table></div>")


# ══════════════════════════════════════════════════════════════════
#  CONFRONTO TRA I TRE METODI
# ══════════════════════════════════════════════════════════════════
METHODS = {
    "storica": dict(name="Storica", title="Proiezione storica", color="#A78BFA", icon="📜", q="Se il futuro somiglia al passato?"),
    "completa": dict(name="Completa", title="Proiezione completa", color="#6384FF", icon="🔮", q="Cosa è ragionevole aspettarsi da oggi?"),
    "dcf": dict(name="Solo DCF", title="Proiezione solo DCF", color="#E3A857", icon="🎯", q="Se il mercato riconosce il valore delle aziende?"),
}


def compare_panel(items, h, capital):
    """items: lista di (chiave_metodo, hs). h >= 1."""
    cards, ann = [], []
    for key, hs in items:
        m = METHODS[key]
        p = hs[h]["pct"]
        a = p[50] ** (1 / h) - 1 if p[50] > 0 else float("nan")
        ann.append(a)
        cards.append(
            f"<div style='background:{C['card2']};border:1px solid {C['border']};border-top:3px solid {m['color']};border-radius:12px;padding:14px 16px'>"
            f"<div style='font-size:0.95rem;font-weight:800;color:{m['color']}'>{m['icon']} {m['name']}</div>"
            f"<div style='font-size:0.74rem;color:{C['dim']};margin:2px 0 10px'>{m['q']}</div>"
            f"<div style='font-family:JetBrains Mono,monospace;font-size:1.6rem;font-weight:700;color:{C['text']}'>€ {_it(p[50] * capital, 0)}</div>"
            f"<div style='font-size:0.85rem;font-weight:600;color:{C['green'] if a >= 0 else C['red']}'>{_pct(a, 1, True)} l'anno · {_pct(p[50] - 1, 1, True)} totale</div>"
            f"<div style='display:flex;justify-content:space-between;margin-top:10px;font-size:0.76rem;color:{C['muted']}'>"
            f"<span>range 80%<br><b style='color:{C['accent']};font-family:JetBrains Mono,monospace'>€ {_it(p[10] * capital, 0)} – {_it(p[90] * capital, 0)}</b></span>"
            f"<span style='text-align:right'>prob. guadagno<br><b style='color:{_verdict(hs[h]['prob'])[1]};font-family:JetBrains Mono,monospace'>{_it(hs[h]['prob'] * 100, 0)}%</b></span></div></div>")
    ok = [x for x in ann if np.isfinite(x)]
    spread = (max(ok) - min(ok)) if len(ok) > 1 else 0.0
    if spread < 0.03:
        agr, ac, txt = "ALTA", C["green"], "i metodi arrivano a conclusioni simili: il segnale è robusto"
    elif spread < 0.07:
        agr, ac, txt = "MEDIA", C["amber"], "i metodi divergono in modo moderato: la stima centrale è ragionevole ma incerta"
    else:
        agr, ac, txt = "BASSA", C["red"], "i metodi danno risposte molto diverse: guarda quale ipotesi spiega la differenza"
    cons = float(np.median([hs[h]["pct"][50] for _, hs in items]))   # mediana: un metodo estremo non trascina la sintesi
    cons_a = cons ** (1 / h) - 1 if cons > 0 else float("nan")
    head = (f"<div style='display:grid;grid-template-columns:1.1fr 1fr;gap:12px;margin-bottom:10px'>"
            f"<div style='background:{C['card']};border:1px solid {C['border']};border-radius:12px;padding:14px 16px'>"
            f"{_lbl('Sintesi NEXUS · mediana dei metodi ' + D._hz_name(h))}"
            f"<div style='font-family:JetBrains Mono,monospace;font-size:2rem;font-weight:800;color:{C['text']}'>€ {_it(cons * capital, 0)}</div>"
            f"<div style='font-size:0.9rem;font-weight:600;color:{C['green'] if cons_a >= 0 else C['red']}'>{_pct(cons_a, 1, True)} l'anno · "
            f"{_pct(cons - 1, 1, True)} totale</div></div>"
            f"<div style='background:{C['card']};border:1px solid {C['border']};border-radius:12px;padding:14px 16px'>"
            f"{_lbl('Concordanza tra i metodi')}<div style='font-size:1.5rem;font-weight:800;color:{ac}'>{agr}</div>"
            f"<div style='font-size:0.8rem;color:{C['muted']};margin-top:2px'>differenza tra i rendimenti annui mediani: "
            f"{_it(spread * 100, 1)} punti · {txt}</div></div></div>")
    body = f"<div style='display:grid;grid-template-columns:repeat({len(cards)},1fr);gap:12px'>{''.join(cards)}</div>"
    return head + body


def chart_compare(items, h, capital):
    """Mediana e fasce (25-75 e 10-90) dei metodi sovrapposte."""
    today = pd.Timestamp.today().normalize()
    m_end = {1: 12, 3: 36, 5: 60}.get(h, MONTHS)
    xs = [today + pd.DateOffset(months=int(m)) for m in range(m_end + 1)]
    fig = go.Figure()
    ends, lo_all, hi_all = [], [], []
    for key, paths in items:
        m = METHODS[key]
        P = paths[:, :m_end + 1].astype(float) * capital
        q = {k: np.percentile(P, k, axis=0) for k in (10, 25, 50, 75, 90)}
        lo_all.append(q[10].min())
        hi_all.append(q[90].max())
        for a_, b_, al in ((10, 90, 0.07), (25, 75, 0.15)):
            fig.add_trace(go.Scatter(x=xs + xs[::-1], y=list(q[b_]) + list(q[a_][::-1]), fill="toself",
                                     fillcolor=_hex_rgba(m["color"], al), line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=xs, y=q[50], mode="lines", line=dict(color=m["color"], width=3.2), name=m["name"],
                                 hovertemplate="%{x|%d/%m/%Y}: € %{y:,.0f}" + f"<extra>{m['name']} · mediana</extra>"))
        ends.append((float(q[50][-1]), m))
    fig.add_hline(y=capital, line=dict(color="rgba(226,232,240,0.35)", width=1, dash="dot"))
    fig.add_trace(go.Scatter(x=[today], y=[capital], mode="markers", showlegend=False,
                             marker=dict(size=11, color=C["text"], line=dict(width=2, color="#070B14")), hoverinfo="skip"))
    lo_y, hi_y = min(lo_all + [capital]), max(hi_all)
    span = (hi_y - lo_y) or 1
    ends.sort(key=lambda e: e[0])
    placed = []
    for y_, _ in ends:
        placed.append(y_ if not placed else max(y_, placed[-1] + span * 0.07))
    for (y_, m), yl in zip(ends, placed):
        fig.add_annotation(x=xs[-1], y=yl, xanchor="left", xshift=8, showarrow=False, bgcolor="rgba(11,17,32,0.75)",
                           text=f"<b style='color:{m['color']}'>{m['name']}</b> <span style='color:{C['muted']}'>€ {_it(y_, 0)}</span>",
                           font=dict(size=12))
    for mm in (1, 3, 5, 10):
        if mm * 12 > m_end:
            continue
        dt = D._hz_date(mm)
        fig.add_vline(x=dt, line=dict(color="rgba(148,163,184,0.25)", width=1, dash="dot"))
        fig.add_annotation(x=dt, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                           text=f"<b>{mm} {'ANNO' if mm == 1 else 'ANNI'}</b><br>{D.MESI_IT[dt.month - 1]} {dt.year}",
                           font=dict(size=10, color=C["muted"]))
    fig.update_yaxes(range=[max(lo_y - span * 0.08, 0), hi_y + span * 0.08], tickprefix="€ ", automargin=True)
    fig.update_xaxes(range=[today - pd.DateOffset(months=1), xs[-1] + pd.DateOffset(months=max(4, m_end // 6))])
    _layout(fig, 440, legend=True)
    fig.update_layout(margin=dict(l=10, r=20, t=46, b=10), title=dict(text=""),
                      legend=dict(orientation="h", y=-0.1, x=0, font=dict(color=C["muted"], size=12)))
    return fig


def method_header(key, extra=""):
    m = METHODS[key]
    return (f"<div style='display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin:34px 0 6px;padding-bottom:8px;"
            f"border-bottom:2px solid {m['color']}55'>"
            f"<span style='font-size:1.3rem;font-weight:800;color:{m['color']}'>{m['icon']} {m['title']}</span>"
            f"<span style='font-size:0.88rem;color:{C['muted']}'>{m['q']}</span>"
            f"<span style='font-size:0.75rem;color:{C['dim']};margin-left:auto'>{extra}</span></div>")
