"""
NEXUS Flow · TERMOMETRO DEL RISCHIO DI CALO PROFONDO e STRATEGIE DI RISPARMIO
==============================================================================
1) Termometro: probabilità che l'S&P 500 scenda di almeno il 10% sotto il prezzo di oggi nei 6 mesi successivi.
   Ingredienti noti ogni giorno: avidità/paura ricostruita (momentum sulla media a 125 giorni, VIX rispetto all'anno e alla sua
   media, struttura del VIX, volatilità realizzata), stress del credito (spread Baa e sua variazione), curva dei rendimenti
   (10 anni − 3 mesi). Regressione logistica con verifica in avanti anno per anno: ogni anno è previsto con un modello allenato
   SOLO sugli anni precedenti (con 6 mesi di distacco). Si misura calibrazione e capacità di distinguere.
2) Strategie di risparmio (1.000 al mese, S&P 500 con dividendi, la liquidità rende il tasso a 3 mesi):
   a) investo subito ogni mese   b) 70% subito, 30% alla paura con scadenza 3 mesi   c) aspetto la paura senza scadenza
   d) investo ogni mese ma tengo il 30% in liquidità quando il termometro segna rischio alto
   Confronto su tutti i periodi di 5 anni possibili, non su uno solo.
"""
import io
import math
import ssl
import urllib.request

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modules.nexus_flow as NF

FEAT = ["momentum125", "vix_pct", "vix_ma50", "vix_term", "vol21_pct", "baa", "baa_d63", "curva", "curva_inv12", "dd_spx"]
FEAT_IT = {"momentum125": "S&P sopra la media 125 g (avidità)", "vix_pct": "VIX rispetto all'ultimo anno", "vix_ma50": "VIX rispetto alla sua media",
           "vix_term": "struttura del VIX (rovesciata = stress)", "vol21_pct": "volatilità realizzata", "baa": "spread del credito Baa",
           "baa_d63": "spread del credito: variazione 3 mesi", "curva": "curva 10 anni − 3 mesi", "curva_inv12": "mesi di curva invertita (ultimo anno)",
           "dd_spx": "calo dell'S&P dal massimo"}


def _fred(sid, start=None, timeout=60):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}" + (f"&cosd={start}" if start else "")
    hdr = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
    raw, errs = None, []
    try:
        import requests
        r = requests.get(url, headers=hdr, timeout=timeout); r.raise_for_status(); raw = r.content
    except Exception as e:
        errs.append(f"requests: {e}")
    if raw is None:
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            ctx = None
        try:
            raw = urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=timeout, context=ctx).read()
        except Exception as e:
            errs.append(f"urllib: {e}")
    if raw is None:
        raise RuntimeError("; ".join(errs))
    f = pd.read_csv(io.BytesIO(raw))
    s = pd.Series(pd.to_numeric(f.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(f.iloc[:, 0]))
    return s.dropna()


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_macro():
    import yfinance as yf
    out = {}
    for t in ("^GSPC", "^VIX", "^VIX3M", "SPY"):
        h = yf.Ticker(t).history(period="max", auto_adjust=(t == "SPY"))
        if len(h):
            h.index = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
            out[t] = h
    fred, err = {}, {}
    for sid in ("BAA10Y", "T10Y3M", "DTB3"):
        try:
            fred[sid] = _fred(sid)
        except Exception as e:
            err[sid] = str(e)[:160]
    if "T10Y3M" not in fred or "DTB3" not in fred:             # FRED non raggiungibile: prima il Tesoro USA
        try:
            from modules.macro_quant import tesoro_daily
            T = tesoro_daily()
            if T is not None and "DGS10" in T and "DGS3MO" in T:
                if "DTB3" not in fred:
                    fred["DTB3"] = T["DGS3MO"].dropna()
                if "T10Y3M" not in fred:
                    fred["T10Y3M"] = (T["DGS10"] - T["DGS3MO"]).dropna()
                    err["T10Y3M"] = err.get("T10Y3M", "") + " → sostituita con la curva del Tesoro USA"
        except Exception:
            pass
    if "T10Y3M" not in fred or "DTB3" not in fred:             # poi Yahoo
        try:
            irx = yf.Ticker("^IRX").history(period="max")["Close"].dropna()
            tnx = yf.Ticker("^TNX").history(period="max")["Close"].dropna()
            for x in (irx, tnx):
                x.index = pd.DatetimeIndex(x.index).tz_localize(None).normalize()
            if "DTB3" not in fred and len(irx):
                fred["DTB3"] = irx
            if "T10Y3M" not in fred and len(irx) and len(tnx):
                fred["T10Y3M"] = (tnx - irx.reindex(tnx.index).ffill()).dropna()
                err["T10Y3M"] = err.get("T10Y3M", "") + " → sostituita con Yahoo (^TNX − ^IRX)"
        except Exception:
            pass
    fred["_err"] = err
    return out, fred


def features(mk, fred):
    S = mk["^GSPC"]
    c = S["Close"]
    idx = c.index[c.index >= "1990-01-02"]
    F = pd.DataFrame(index=idx)
    F["momentum125"] = (c / c.rolling(125).mean() - 1).reindex(idx)
    v = mk["^VIX"]["Close"].reindex(idx).ffill()
    F["vix_pct"] = v.rolling(252, min_periods=120).rank(pct=True)
    F["vix_ma50"] = v / v.rolling(50).mean() - 1
    v3 = mk["^VIX3M"]["Close"].reindex(idx).ffill() if "^VIX3M" in mk else None
    F["vix_term"] = (v / v3 - 1) if v3 is not None else np.nan
    F["vix_term"] = F["vix_term"].fillna(0.0)                       # prima del 2006 non esiste: neutro
    lr = np.log(c).diff()
    rv = lr.rolling(21).std().reindex(idx)
    F["vol21_pct"] = rv.rolling(252, min_periods=120).rank(pct=True)
    b = fred.get("BAA10Y", pd.Series(dtype=float)).reindex(idx).ffill()
    F["baa"] = b
    F["baa_d63"] = b - b.shift(63)
    cu = fred.get("T10Y3M", pd.Series(dtype=float)).reindex(idx).ffill()
    F["curva"] = cu
    F["curva_inv12"] = (cu < 0).astype(float).where(cu.notna()).rolling(252, min_periods=60).mean()
    F["dd_spx"] = (c / c.cummax() - 1).reindex(idx)
    # esito: nei 126 giorni successivi il minimo scende almeno del 10% sotto la chiusura di oggi
    cc = c.reindex(idx)
    fmin = cc[::-1].rolling(126, min_periods=126).min()[::-1].shift(-1)
    F["y10"] = (fmin / cc - 1 <= -0.10).astype(float).where(fmin.notna())
    F["y20"] = ((cc[::-1].rolling(252, min_periods=252).min()[::-1].shift(-1)) / cc - 1 <= -0.20).astype(float)
    return F


def _logit(X, y, lam=1.0, it=60):
    X1 = np.c_[np.ones(len(X)), X]
    w = np.zeros(X1.shape[1])
    R = lam * np.eye(X1.shape[1]); R[0, 0] = 0
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X1 @ w, -30, 30)))
        g = X1.T @ (y - p) - R @ w
        H = (X1 * (p * (1 - p))[:, None]).T @ X1 + R
        st_ = np.linalg.solve(H, g)
        w += st_
        if np.abs(st_).max() < 1e-7:
            break
    return w


def active_feats(F):
    """Usa solo gli ingredienti scaricati davvero: se una serie FRED manca, il termometro gira senza invece di fermarsi."""
    return [f for f in FEAT if F[f].notna().sum() > 2500]


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def thermometer(_F, key):
    """Verifica in avanti: per ogni anno dal 2000, modello allenato solo sugli anni precedenti, con 126 giorni di distacco."""
    FEAT = active_feats(_F)
    F = _F.dropna(subset=FEAT)
    if F.empty:
        raise RuntimeError("nessun dato valido per il termometro")
    probs = pd.Series(np.nan, index=F.index)
    for y in range(2000, F.index[-1].year + 1):
        tr = F[(F.index < pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=190))].dropna(subset=["y10"])
        te = F[F.index.year == y]
        if len(tr) < 1500 or te.empty:
            continue
        mu, sd = tr[FEAT].mean(), tr[FEAT].std().replace(0, 1)
        w = _logit(((tr[FEAT] - mu) / sd).clip(-5, 5).values, tr["y10"].values, lam=5.0)
        probs[te.index] = 1 / (1 + np.exp(-(np.c_[np.ones(len(te)), ((te[FEAT] - mu) / sd).clip(-5, 5).values] @ w)))
    full = F.dropna(subset=["y10"])
    mu, sd = full[FEAT].mean(), full[FEAT].std().replace(0, 1)
    w_all = _logit(((full[FEAT] - mu) / sd).clip(-5, 5).values, full["y10"].values, lam=5.0)
    p_today = float(1 / (1 + np.exp(-(np.r_[1, ((F[FEAT].iloc[-1] - mu) / sd).clip(-5, 5).values] @ w_all))))
    ev = pd.DataFrame({"p": probs, "y": F["y10"]}).dropna()
    base = float(ev["y"].mean()) if len(ev) else np.nan
    brier = 1 - np.mean((ev["p"] - ev["y"]) ** 2) / np.mean((base - ev["y"]) ** 2) if len(ev) else np.nan
    # capacità di distinguere (AUC) senza librerie
    pos, neg = ev[ev.y == 1]["p"].values, ev[ev.y == 0]["p"].values
    auc = float((pos[:, None] > neg[None, ::max(1, len(neg) // 4000)]).mean()) if len(pos) and len(neg) else np.nan
    dec = pd.qcut(ev["p"], 5, labels=False, duplicates="drop")
    cal = ev.groupby(dec).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return dict(probs=probs, p_today=p_today, base=base, brier=brier, auc=auc, cal=cal, w=dict(zip(FEAT, w_all[1:])), last=F.index[-1], feats=FEAT)


def savings(mk, fred, probs, start, years=5, monthly=1000.0):
    """Quattro modi di investire gli stessi risparmi mensili. Ritorna il valore finale e la discesa peggiore di ciascuno."""
    px = mk["SPY"]["Close"]
    v = mk["^VIX"]["Close"].reindex(px.index).ffill()
    c = mk["^GSPC"]["Close"].reindex(px.index).ffill()
    fear = ((v / v.shift(5) - 1 >= 0.243).astype(int) + (v / v.rolling(20).mean() - 1 >= 0.272).astype(int) + (c.pct_change(5) <= -0.037).astype(int))
    if "^VIX3M" in mk:
        fear = fear + (v > mk["^VIX3M"]["Close"].reindex(px.index).ffill()).astype(int)
    rf = fred.get("DTB3", pd.Series(dtype=float)).reindex(px.index).ffill().fillna(2.0) / 100 / 252
    end = pd.Timestamp(start) + pd.DateOffset(years=years)
    P = px[(px.index >= start) & (px.index < end)]
    if len(P) < 200:
        return None
    pr = probs.reindex(P.index).ffill()
    hi = pr > 2 * np.nanmean(probs) if pr.notna().any() else pd.Series(False, index=P.index)
    ms = set(P.index.to_series().groupby(P.index.to_period("M")).first().values)
    dates = list(P.index)
    pv = P.values
    rfa = rf.reindex(P.index).fillna(0).values
    fa = fear.reindex(P.index).fillna(0).values
    ha = hi.reindex(P.index).fillna(False).values.astype(bool)
    isms = np.array([d in ms for d in dates])
    res = {}
    for strat in ("a", "b", "c", "d"):
        units, cash, path, buf = 0.0, 0.0, np.empty(len(pv)), []
        for i in range(len(pv)):
            p, d = pv[i], dates[i]
            cash *= 1 + rfa[i]
            buf = [[bd, amt * (1 + rfa[i])] for bd, amt in buf]
            if isms[i]:
                if strat in ("a", "d"):
                    cash += monthly
                elif strat == "b":
                    units += 0.7 * monthly / p; buf.append([d, 0.3 * monthly])
                else:
                    buf.append([d, monthly])
            if strat in ("b", "c") and buf:
                f = fa[i] >= 2
                keep = []
                for bd, amt in buf:
                    if f or (strat == "b" and (d - bd).days >= 92):
                        units += amt / p
                    else:
                        keep.append([bd, amt])
                buf = keep
            if strat == "a":
                units += cash / p; cash = 0.0
            if strat == "d" and isms[i]:
                tot = units * p + cash
                target = 0.7 if ha[i] else 1.0
                units, cash = target * tot / p, (1 - target) * tot
            path[i] = units * p + cash + sum(a_ for _, a_ in buf)
        sr = pd.Series(path, index=P.index)
        contrib = monthly * int(isms.sum())
        res[strat] = dict(fin=float(sr.iloc[-1]), contrib=contrib, mdd=float((sr / sr.cummax() - 1).min()), path=sr)
    return res


NAMES = {"a": "Investo subito ogni mese", "b": "70% subito, 30% alla paura (scadenza 3 mesi)", "c": "Aspetto la paura senza scadenza",
         "d": "Ogni mese, 30% liquido con rischio alto"}
COLS = {"a": "rgba(203,213,225,.85)", "b": f"rgba({NF.ZONE},.95)", "c": "rgba(255,159,67,.9)", "d": "rgba(154,166,184,.8)"}


def render_macro():
    NF._section("Termometro del rischio di calo profondo · e: conviene aspettare la paura per investire?")
    st.markdown(f"<div style='color:{NF.MUTED};font-size:.85rem;margin-bottom:6px'>Livello di mercato (S&P 500), dati dal 1990: avidità e paura ricostruite, VIX, credito, curva dei "
                f"rendimenti. Poi quattro modi di investire gli stessi risparmi mensili, su tutti i periodi di 5 anni possibili.</div>", unsafe_allow_html=True)
    try:
        from modules.macro_quant import render_curve
        render_curve()
    except Exception as ex:
        st.caption(f"Curva dei tassi non disponibile: {ex}")
    if st.button("🌡️ Calcola termometro e strategie di risparmio (1-2 minuti)", key="mc_btn"):
        with st.spinner("Scarico S&P 500, VIX, spread del credito, curva dei rendimenti e tassi…"):
            mk, fred = load_macro()
            F = features(mk, fred)
            T = thermometer(F, str(F.index[-1].date()))
            st.session_state["mc_res"] = (mk, fred, F, T)
    if "mc_res" not in st.session_state:
        return
    mk, fred, F, T = st.session_state["mc_res"]
    miss = [f for f in FEAT if f not in T.get("feats", FEAT)]
    if miss:
        st.caption("Calcolato senza: " + ", ".join(FEAT_IT[m] for m in miss) + ". Dati FRED non scaricati — " +
                   "; ".join(f"{k}: {v}" for k, v in fred.get("_err", {}).items()))
    a, b, c, d = st.columns(4)
    lvl = T["p_today"] / T["base"] if T["base"] else np.nan
    with a:
        NF._card("Probabilità di un calo ≥ 10% entro 6 mesi", f"{T['p_today']:.0%}", f"media storica {T['base']:.0%} · {lvl:.1f}× la media", NF.AMBER if lvl > 1.5 else NF.CYAN)
    with b:
        NF._card("Capacità di distinguere (AUC)", f"{T['auc']:.2f}", "0,50 = caso · 1 = perfetto (verifica in avanti)", NF.TXT)
    with c:
        NF._card("Precisione contro la media", f"{T['brier']:+.1%}", "punteggio di Brier, anni mai visti", NF.CYAN if T["brier"] > 0 else NF.MUTED)
    with d:
        top = sorted(T["w"].items(), key=lambda z: -abs(z[1]))[0]
        NF._card("Ingrediente più forte", FEAT_IT[top[0]].split(" (")[0], f"peso {top[1]:+.2f} (positivo = più rischio)", NF.TXT)
    pr = T["probs"].dropna()
    spx = mk["^GSPC"]["Close"].reindex(pr.index)
    fig = go.Figure()
    y10 = F["y10"].reindex(pr.index).fillna(0)
    grp = (y10.diff() != 0).cumsum()
    for _, g in pr[y10 == 1].groupby(grp[y10 == 1]):
        fig.add_vrect(x0=g.index[0], x1=g.index[-1], fillcolor="rgba(255,159,67,.10)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=pr.index, y=pr * 100, mode="lines", line=dict(color=f"rgba({NF.ZONE},.95)", width=1.3), name="probabilità prevista (in avanti)",
                             hovertemplate="%{y:.0f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=spx.index, y=spx, mode="lines", line=dict(color="rgba(203,213,225,.45)", width=1), name="S&P 500", yaxis="y2", hovertemplate="%{y:,.0f}<extra></extra>"))
    NF._base(fig, 360)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", font=dict(size=10.5, color="#CBD5E1")),
                      margin=dict(l=52, r=60, t=56, b=30), title=dict(text="Probabilità prevista di un calo ≥ 10% · in arancio i periodi in cui il calo è arrivato davvero", x=0.005, y=0.98, font=dict(size=12.5, color=NF.TXT)),
                      yaxis=dict(ticksuffix="%"), yaxis2=dict(overlaying="y", side="right", type="log", showgrid=False, tickfont=dict(size=9, color=NF.MUTED)))
    fig.update_xaxes(rangebreaks=[])
    st.plotly_chart(fig, width="stretch", config=dict(displayModeBar=False))
    try:
        from modules.nexus_formule import card_termometro
        card_termometro(T, [FEAT_IT[f] for f in T.get("feats", FEAT)])
    except Exception as ex:
        st.caption(f"Formula non disponibile: {ex}")
    cal = T["cal"]
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color="rgba(148,163,184,.35)", dash="dot"), hoverinfo="skip"))
    f2.add_trace(go.Scatter(x=cal["p"] * 100, y=cal["y"] * 100, mode="lines+markers", line=dict(color=f"rgba({NF.ZONE},.95)", width=1.6), marker=dict(size=7),
                            hovertemplate="prevista %{x:.0f}% → vera %{y:.0f}%<extra></extra>"))
    NF._base(f2, 290)
    f2.update_layout(showlegend=False, margin=dict(l=52, r=20, t=44, b=36), title=dict(text="Quando dice X%, succede davvero X%?", x=0.005, y=0.96, font=dict(size=12.5, color=NF.TXT)))
    f2.update_xaxes(rangebreaks=[], ticksuffix="%", showspikes=False)
    f2.update_yaxes(ticksuffix="%")
    w = pd.Series(T["w"]).sort_values()
    f3 = go.Figure(go.Bar(y=[FEAT_IT[k] for k in w.index], x=w.values, orientation="h", marker=dict(color=[f"rgba({NF.ZONE},.85)" if v > 0 else "rgba(154,166,184,.7)" for v in w.values], line=dict(width=0)), width=0.6))
    NF._base(f3, 290)
    f3.update_layout(margin=dict(l=250, r=20, t=44, b=30), title=dict(text="Cosa alza (+) o abbassa (−) il rischio di calo", x=0.005, y=0.96, font=dict(size=12.5, color=NF.TXT)))
    f3.update_yaxes(side="left", showgrid=False, tickfont=dict(size=10, color="#CBD5E1"))
    f3.update_xaxes(rangebreaks=[], showspikes=False, zeroline=True, zerolinecolor="rgba(148,163,184,.35)")
    g1, g2 = st.columns(2)
    g1.plotly_chart(f2, width="stretch", config=dict(displayModeBar=False))
    g2.plotly_chart(f3, width="stretch", config=dict(displayModeBar=False))

    # strategie di risparmio su tutti i periodi di 5 anni
    starts = pd.date_range("1994-01-01", mk["SPY"].index[-1] - pd.DateOffset(years=5), freq="6MS")
    rows, examples = [], None
    for s0 in starts:
        r = savings(mk, fred, T["probs"], s0)
        if r is None:
            continue
        examples = r if s0 >= pd.Timestamp("2019-01-01") and examples is None else examples
        rows.append({k: v["fin"] / v["contrib"] - 1 for k, v in r.items()} | {f"dd_{k}": v["mdd"] for k, v in r.items()} | {"inizio": s0})
    if rows:
        Rr = pd.DataFrame(rows)
        tab = []
        for k in "abcd":
            diff = (Rr[k] - Rr["a"]) * 100
            tab.append({"strategia": NAMES[k], "guadagno medio sui versamenti (5 anni)": Rr[k].mean(), "batte 'investo subito'": (Rr[k] > Rr["a"] + 1e-9).mean() if k != "a" else np.nan,
                        "differenza media (punti)": diff.mean() if k != "a" else np.nan, "peggior periodo": Rr[k].min(), "discesa peggiore (media)": Rr[f"dd_{k}"].mean()})
        st.markdown(f"<div style='color:{NF.TXT};font-size:.9rem;margin:10px 0 4px'><b>Conviene aspettare la paura?</b> <span style='color:{NF.MUTED}'>(1.000 al mese nell'S&P 500 con dividendi, "
                    f"{len(Rr)} periodi di 5 anni dal 1994, la liquidità rende il tasso a 3 mesi; tasse non incluse)</span></div>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(tab).style.format({"guadagno medio sui versamenti (5 anni)": "{:+.1%}", "batte 'investo subito'": "{:.0%}", "differenza media (punti)": "{:+.1f}",
                                                     "peggior periodo": "{:+.1%}", "discesa peggiore (media)": "{:.1%}"}, na_rep="—"), width="stretch", hide_index=True)
        try:
            from modules.spiegazioni_extra import STRATEGIE
            from modules.nexus_formula import guide_cards
            guide_cards([("Le quattro strategie di risparmio", STRATEGIE)], "Come leggere la tabella delle strategie", cols=1, height=260, open_=True)
        except Exception:
            pass
        f4 = go.Figure()
        for k in "bcd":
            f4.add_trace(go.Bar(x=Rr["inizio"].dt.strftime("%Y-%m"), y=(Rr[k] - Rr["a"]) * 100, name=NAMES[k], marker=dict(color=COLS[k], line=dict(width=0))))
        NF._base(f4, 320)
        f4.update_layout(barmode="group", showlegend=True, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", font=dict(size=10, color="#CBD5E1")),
                         margin=dict(l=52, r=20, t=60, b=40), title=dict(text="Punti in più (+) o in meno (−) rispetto a 'investo subito', per anno di inizio", x=0.005, y=0.98, font=dict(size=12.5, color=NF.TXT)))
        f4.update_xaxes(rangebreaks=[], type="category", showspikes=False, tickangle=-60, tickfont=dict(size=9))
        f4.update_yaxes(ticksuffix=" pt", zeroline=True, zerolinecolor="rgba(148,163,184,.35)")
        st.plotly_chart(f4, width="stretch", config=dict(displayModeBar=False))
        st.caption("Paura = almeno 2 tra: VIX +24% in 5 giorni, VIX +27% sopra la media 20, S&P −3,7% in 5 giorni, struttura del VIX rovesciata. Rischio alto = probabilità "
                   "del termometro oltre il doppio della media (prevista in avanti). Se 'investo subito' vince quasi sempre, aspettare costa più di quanto rende.")
