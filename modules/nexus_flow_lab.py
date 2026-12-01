"""
NEXUS Flow · LABORATORIO DELLE PROVE
=====================================
Misura dal vivo, su ~10 anni di dati e su tutto l'universo, quanto valgono economicamente i segnali della pagina:
  · studio d'evento (percorso medio da 20 giorni prima a 3 mesi dopo, con fascia di confidenza al 95%)
  · distribuzione dei rendimenti a 3 mesi (le "campane"), orizzonti di detenzione, stabilità anno per anno
  · Monte Carlo: un anno di operazioni campionate dai segnali contro operazioni a caso, tasse 26% e costi inclusi
  · calibrazione della zona sull'intero universo
Statistica: confronto con i giorni di ritracciamento dello STESSO mese (toglie l'effetto del mercato) e grezzo;
errori raggruppati per mese, perché i titoli si muovono insieme. Bootstrap per mesi, non per singolo evento.
Limiti dichiarati: titoli oggi nell'indice (chi è uscito manca); il periodo coincide in parte con l'esame del 2026.
"""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modules.nexus_flow as NF

PRE, POST = 20, 63
CLASSES = [("base", "Tutti i giorni di ritracciamento sano", "rgba(203,213,225,.55)", "dot"),
           ("trigger", "Inizio ritracciamento (−1 oscillazione)", "rgba(148,163,184,.95)", "solid"),
           ("paura3", "Punteggio paura ≥ 3 (primo giorno)", f"rgba({NF.ZONE},.95)", "solid"),
           ("forte", "Assorbimento forte", "rgba(255,159,67,.95)", "solid"),
           ("incerto", "Assorbimento incerto", "rgba(154,166,184,.9)", "dash")]
LAB = {k: n for k, n, _, _ in CLASSES}
COL = {k: c for k, _, c, _ in CLASSES}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def compute(tickers):
    px = NF._download(tuple(list(tickers) + ["^GSPC", "^VIX", "^VIX3M"]), "10y")
    if "^GSPC" not in px or "^VIX" not in px:
        return None
    stocks = {t: d for t, d in px.items() if not t.startswith("^")}
    states = {t: NF.stock_state(d) for t, d in stocks.items()}
    ab = pd.concat({t: (S["c"] > S["c"].rolling(50).mean()).where(S["c"].rolling(50).mean().notna()) for t, S in states.items()}, axis=1)
    breadth = ab.mean(axis=1).where(ab.notna().sum(axis=1) >= 20)
    M = NF.market_state(px["^GSPC"], px["^VIX"]["Close"], px["^VIX3M"]["Close"] if "^VIX3M" in px else None, breadth)
    rows, paths, zone_rows = [], [], []
    libX, libY, libD, libT = [], [], [], []
    for t, d in stocks.items():
        S = states[t]
        Fa = analog_features(S, M)
        ok = np.where(Fa.notna().all(axis=1).values)[0]
        ok = ok[(ok % 5 == 0) & (ok + POST < len(S))]
        if len(ok):
            lc, smv = np.log(S["c"].values), S["sm"].values
            libX.append(Fa.values[ok].astype("float32"))
            libY.append(np.stack([(lc[i + 1:i + POST + 1] - lc[i]) / smv[i] for i in ok]).astype("float16"))
            libD.append(S.index.values[ok]); libT += [t] * len(ok)
        F = NF.flow_signals(d, M)
        C, L = S["c"].values, S["l"].values
        sm = S["sm"].values
        n = len(C)
        adm = (S["sano"] & (S["dd"] <= -1)).values
        pa = M["paura"].reindex(S.index).ffill().fillna(0).values
        stsc = ((S["stoc"] <= NF.TH["stoc"]).astype(int) + (S["dmin20"] <= NF.TH["dmin20"]).astype(int)).values
        score = pa + stsc
        ep = np.cumsum(S["cross"].values)
        first3 = np.zeros(n, bool)
        seen = set()
        for i in np.where(adm & (score >= 3))[0]:
            if ep[i] not in seen:
                first3[i] = True; seen.add(ep[i])
        base = adm.copy(); base[np.arange(n) % 5 != 0] = False
        ev = {"base": base, "trigger": (S["cross"] & S["sano"]).values, "paura3": first3,
              "forte": (F["forte"] & S["sano"]).values if "forte" in F else np.zeros(n, bool),
              "incerto": (F["incerto"] & S["sano"]).values if "incerto" in F else np.zeros(n, bool)}
        for cls, mask in ev.items():
            for i in np.where(mask)[0]:
                if i < PRE or i + POST >= n or np.isnan(sm[i]):
                    continue
                path = C[i - PRE:i + POST + 1] / C[i] - 1
                fmin = np.nanmin(L[i + 1:i + POST + 1])
                rows.append((cls, S.index[i], t, C[i + 21] / C[i] - 1, C[i + 63] / C[i] - 1,
                             C[i + 126] / C[i] - 1 if i + 126 < n else np.nan, fmin / C[i] - 1,
                             float(math.log(C[i] / min(fmin, L[i])) / sm[i] <= 0.5),
                             *[C[min(i + h, n - 1)] / C[i] - 1 if i + h < n else np.nan for h in (5, 10, 42)]))
                paths.append(path)
        E = NF.past_episodes(S, "D")
        if len(E):
            zone_rows += list(E.loc[E["concluso"] & E["sano"], "fascia"].values)
    R = pd.DataFrame(rows, columns=["cls", "data", "ticker", "r21", "r63", "r126", "mae", "vicino", "r5", "r10", "r42"])
    R["mese"] = R["data"].dt.to_period("M").astype(str)
    P = np.array(paths, dtype="float32")
    lib = dict(X=np.concatenate(libX), Y=np.concatenate(libY), D=np.concatenate(libD), T=np.array(libT)) if libX else None
    ret = pd.DataFrame({t: d["Close"].pct_change() for t, d in stocks.items()}).astype("float32")
    return dict(R=R, P=P, zone=np.array(zone_rows), n_titoli=len(stocks), da=str(min(d.index[0] for d in stocks.values()).date()), lib=lib, ret=ret)


# ════════════════════════════ MOTORE DEGLI ANALOGHI v2 · metrica appresa + calibrazione conforme ════════════════════════════
AF = ["dd", "durata", "mom12", "pendenza", "vol_rel", "paura4", "stoc", "dmin20", "sano", "spx_dd", "vix_pct", "idio21"]
AF_IT = {"dd": "profondità del calo", "durata": "durata del calo", "mom12": "trend 12 mesi", "pendenza": "pendenza media lunga", "vol_rel": "volatilità vs sua storia",
         "paura4": "paura di mercato", "stoc": "ipervenduto (stocastico)", "dmin20": "distanza dal minimo 20g", "sano": "salute del titolo",
         "spx_dd": "calo dell'S&P 500", "vix_pct": "VIX vs ultimo anno", "idio21": "calo proprio vs mercato"}
AW0 = np.array([1.5, 0.8, 0.8, 0.8, 1.0, 1.0, 0.7, 0.7, 1.5, 0.8, 0.8, 0.8], dtype="float32")
QS = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
BASE_P = dict(w=AW0, k=250, shrink=0.0, kern=False, s=1.0)


def analog_features(S, M):
    """Lo 'stato' di un titolo in un giorno, con dati noti quel giorno, in unità confrontabili tra titoli."""
    at_hi = (S["h"] >= S["peak"]).astype(int)
    F = pd.DataFrame(index=S.index)
    F["dd"] = S["dd"].clip(-6, 0.5)
    F["durata"] = at_hi.groupby(at_hi.cumsum()).cumcount().clip(0, 63) / 63
    F["mom12"] = S["mom12"].clip(-0.6, 1.5)
    F["pendenza"] = ((S["ma"] / S["ma"].shift(21) - 1) / S["sm"]).clip(-3, 3)
    F["vol_rel"] = (S["sm"] / S["sm"].rolling(252, min_periods=120).median()).clip(0.4, 3)
    mk = M.reindex(S.index).ffill() if M is not None else None
    F["paura4"] = mk["paura4"] if mk is not None else 0.0
    F["stoc"] = S["stoc"].clip(0, 1)
    F["dmin20"] = S["dmin20"].clip(-4, 4)
    F["sano"] = S["sano"].astype(float)
    F["spx_dd"] = mk["spx_dd"].clip(0, 0.5) if mk is not None else 0.0
    F["vix_pct"] = (mk["vix_pr"] / 100) if mk is not None else 0.5
    if mk is not None:
        spx = mk["spx"]
        F["idio21"] = ((np.log(S["c"]) - np.log(S["c"].shift(21))) - (np.log(spx) - np.log(spx.shift(21)))) / S["sm"]
        F["idio21"] = F["idio21"].clip(-4, 4)
    else:
        F["idio21"] = 0.0
    return F[AF]


def prepare_lib(lib):
    if lib is not None and "mu" not in lib:
        lib["mu"] = lib["X"].mean(axis=0); lib["sd"] = lib["X"].std(axis=0) + 1e-6
        lib["Dd"] = lib["D"].astype("datetime64[D]")
    return lib


def _wq(v, w, qs):
    """Quantili pesati (i casi più vicini contano di più)."""
    o = np.argsort(v, axis=0)
    if v.ndim == 1:
        vs, ws = v[o], w[o]
        c = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
        return np.interp(qs, c, vs)
    out = np.empty((len(qs), v.shape[1]))
    for j in range(v.shape[1]):
        out[:, j] = _wq(v[:, j], w, qs)
    return out


def _neighbors(lib, x, p, mask=None):
    X = lib["X"] if mask is None else lib["X"][mask]
    d = (((X - x) / lib["sd"]) ** 2 * p["w"]).sum(axis=1)
    k = int(min(p["k"], len(d)))
    idx = np.argpartition(d, k - 1)[:k]
    dd = d[idx]
    w = np.exp(-dd / (np.median(dd) + 1e-9)) if p["kern"] else np.ones(k)
    return (np.where(mask)[0][idx] if mask is not None else idx), dd, w


def _predict(Yn, w, Yall, p, qs=QS):
    """Quantili degli analoghi, avvicinati a quelli di 'nessuna informazione' (shrink) e allargati/stretti dal fattore conforme s."""
    qa = _wq(Yn, w, qs)
    qu = np.quantile(Yall, qs, axis=0)
    q = (1 - p["shrink"]) * qa + p["shrink"] * qu
    med = q[3:4]
    return med + p["s"] * (q - med), qu


def analog_query(lib, x, p=None):
    p = p or BASE_P
    idx, dist, w = _neighbors(lib, x, p)
    Y = lib["Y"][idx].astype("float32")
    allY = lib["Y"][::7].astype("float32")
    q, qu = _predict(Y, w, allY, p)
    sm5 = lambda Q: np.array([np.r_[r[:1], np.convolve(r, np.ones(5) / 5, mode="same")[1:-2], r[-2:]] if len(r) > 6 else r for r in Q])
    return dict(idx=idx, dist=dist, Y=Y, q=sm5(q), q_all=sm5(qu), up=float(np.average(Y[:, -1] > 0, weights=w)), up_all=float((allY[:, -1] > 0).mean()),
                mae=float(np.median(Y.min(axis=1))), mae_all=float(np.median(allY.min(axis=1))))


def _evaluate(lib, p, qidx):
    """Previsioni rigorose: per ogni giorno di prova solo casi di ALTRI titoli con futuro già chiuso da 95 giorni."""
    D, T = lib["Dd"], lib["T"]
    cov50 = cov80 = 0
    lm, lu, pu, yu, pin = [], [], [], [], []
    for i in qidx:
        mask = (D <= D[i] - np.timedelta64(95, "D")) & (T != T[i])
        if mask.sum() < 1500:
            continue
        idx, _, w = _neighbors(lib, lib["X"][i], p, mask)
        e = lib["Y"][idx, -1].astype("float32")
        u = lib["Y"][np.where(mask)[0][::11], -1].astype("float32")
        q, qu = _predict(e, w, u, p)
        y = float(lib["Y"][i, -1])
        cov50 += q[2] <= y <= q[4]; cov80 += q[1] <= y <= q[5]
        ql = lambda qq: float(np.mean(np.maximum(QS * (y - qq), (QS - 1) * (y - qq))))
        lm.append(ql(q)); lu.append(ql(qu))
        pu.append(float(np.average(e > 0, weights=w))); yu.append(float(y > 0)); pin.append(float(np.average(e < y, weights=w)))
    m = len(lm)
    if m < 40:
        return None
    pu, yu = np.array(pu), np.array(yu)
    bins = np.clip((pu * 5).astype(int), 0, 4)
    rel = [(float(pu[bins == b].mean()), float(yu[bins == b].mean()), int((bins == b).sum())) for b in range(5) if (bins == b).sum() >= 15]
    brier_m, brier_u = float(np.mean((pu - yu) ** 2)), float(np.mean((yu.mean() - yu) ** 2))
    return dict(n=m, cov50=cov50 / m, cov80=cov80 / m, skill=1 - np.mean(lm) / np.mean(lu), rel=rel, brier=1 - brier_m / brier_u, pit=np.array(pin))


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def tune_and_test(_lib, key, n_val=450, n_test=900, n_cand=36, seed=11):
    """1) APPRENDE la metrica (pesi degli ingredienti, numero di casi, peso ai più vicini, prudenza verso la media) sul 2013-2018;
    2) CALIBRA le fasce in modo conforme sullo stesso periodo (allarga o stringe finché l'80% contiene davvero l'80%);
    3) VERIFICA una sola volta sul 2019-oggi, mai usato per scegliere nulla. Confronto con la versione di base e con 'nessuna informazione'."""
    lib = prepare_lib(_lib)
    rng = np.random.default_rng(seed)
    D = lib["Dd"]
    val = np.where((D >= np.datetime64("2013-01-01")) & (D <= np.datetime64("2018-09-30")))[0]
    tst = np.where(D >= np.datetime64("2019-01-01"))[0]
    if len(val) < 200 or len(tst) < 200:
        return None
    qv = rng.choice(val, min(n_val, len(val)), replace=False)
    qt = rng.choice(tst, min(n_test, len(tst)), replace=False)
    best, best_sk, tried = dict(BASE_P), -9, []
    cands = [dict(BASE_P)]
    for _ in range(n_cand):
        w = np.exp(rng.normal(0, 0.8, len(AF))).astype("float32") * AW0
        cands.append(dict(w=w, k=int(rng.choice([80, 150, 250, 400, 700])), shrink=float(rng.choice([0, .15, .3, .5])), kern=bool(rng.integers(2)), s=1.0))
    for p in cands:
        r = _evaluate(lib, p, qv)
        if r is None:
            continue
        tried.append(r["skill"])
        if r["skill"] > best_sk:
            best, best_sk = p, r["skill"]
    # calibrazione conforme sul periodo di sviluppo
    best_s, gap = 1.0, 9
    for s_ in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5):
        r = _evaluate(lib, dict(best, s=s_), qv[:250])
        if r and abs(r["cov80"] - 0.80) < gap:
            best_s, gap = s_, abs(r["cov80"] - 0.80)
    best = dict(best, s=best_s)
    base_t, tuned_t = _evaluate(lib, BASE_P, qt), _evaluate(lib, best, qt)
    return dict(params=best, base=base_t, tuned=tuned_t, val_skill=best_sk, n_cand=len(tried))


def cone_chart(t, dD, S, A, tuned=False):
    x = dD.iloc[-130:]
    c0, sm = float(S["c"].iloc[-1]), float(S["sm"].iloc[-1])
    fut = pd.bdate_range(x.index[-1] + pd.Timedelta(days=1), periods=POST)
    px_ = lambda q: c0 * np.exp(q * sm)
    fig = go.Figure()
    for (a, b), op in (((0, 6), .08), ((1, 5), .12), ((2, 4), .20)):
        fig.add_trace(go.Scatter(x=list(fut) + list(fut[::-1]), y=list(px_(A["q"][b])) + list(px_(A["q"][a])[::-1]), fill="toself", mode="none",
                                 fillcolor=f"rgba({NF.ZONE},{op})", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fut, y=px_(A["q"][3]), mode="lines", line=dict(color=f"rgba({NF.ZONE},.95)", width=1.6), hovertemplate="mediana %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=fut, y=px_(A["q_all"][3]), mode="lines", line=dict(color="rgba(203,213,225,.45)", width=1, dash="dot"), hovertemplate="senza informazione %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Candlestick(x=x.index, open=x["Open"], high=x["High"], low=x["Low"], close=x["Close"],
                                 increasing=dict(line=dict(color=NF.UP, width=1), fillcolor=NF.BG if NF.HOLLOW else NF.UP),
                                 decreasing=dict(line=dict(color=NF.DOWN, width=1), fillcolor=NF.DOWN), whiskerwidth=0))
    for qi, lab, a in ((6, "95%", .4), (5, "90%", .55), (3, "mediana", .95), (1, "10%", .55), (0, "5%", .4)):
        NF._tag(fig, float(px_(A["q"][qi][-1])), f"{lab} {px_(A['q'][qi][-1]):.2f}", f"rgba({NF.ZONE},{a})")
    NF._base(fig, 460)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x",
                      title=dict(text=f"<b>{t}</b>  <span style='color:{NF.MUTED}'>· cono di probabilità a 3 mesi dai casi storici più simili"
                                      f"{' · metrica appresa e fasce calibrate' if tuned else ''} (50 · 80 · 90%)</span>", x=0.005, y=0.985, font=dict(size=14, color=NF.TXT)))
    return fig


def calib_chart(B, Tn):
    fig = go.Figure()
    xs = ["fascia 50%", "fascia 80%"]
    fig.add_trace(go.Bar(x=xs, y=[50, 80], name="promessa", marker=dict(color="rgba(148,163,184,.22)", line=dict(width=0)), width=0.62))
    if B:
        fig.add_trace(go.Bar(x=xs, y=[B["cov50"] * 100, B["cov80"] * 100], name="versione di base", width=0.22, offset=-0.24,
                             marker=dict(color="rgba(154,166,184,.75)", line=dict(width=0)), text=[f"{B['cov50']:.0%}", f"{B['cov80']:.0%}"], textposition="outside", textfont=dict(color=NF.MUTED, size=10)))
    if Tn:
        fig.add_trace(go.Bar(x=xs, y=[Tn["cov50"] * 100, Tn["cov80"] * 100], name="appresa + conforme", width=0.22, offset=0.02,
                             marker=dict(color=f"rgba({NF.ZONE},.9)", line=dict(width=0)), text=[f"{Tn['cov50']:.0%}", f"{Tn['cov80']:.0%}"], textposition="outside", textfont=dict(color=NF.TXT, size=10)))
    NF._base(fig, 290)
    fig.update_layout(barmode="overlay", showlegend=True, legend=dict(orientation="h", y=-0.22, font=dict(size=10.5, color="#CBD5E1")), margin=dict(l=52, r=20, t=44, b=56),
                      title=dict(text="Le fasce mantengono la promessa? (2019-oggi, mai usato per scegliere)", x=0.005, y=0.96, font=dict(size=12.5, color=NF.TXT)))
    fig.update_xaxes(rangebreaks=[], type="category", showspikes=False)
    fig.update_yaxes(ticksuffix="%", range=[0, 100])
    return fig


def reliab_chart(B, Tn):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color="rgba(148,163,184,.35)", dash="dot"), hoverinfo="skip", showlegend=False))
    for C, nm, col in ((B, "base", "rgba(154,166,184,.8)"), (Tn, "appresa", f"rgba({NF.ZONE},.95)")):
        if C and C["rel"]:
            a, b, n = zip(*C["rel"])
            fig.add_trace(go.Scatter(x=np.array(a) * 100, y=np.array(b) * 100, mode="lines+markers", name=nm, line=dict(color=col, width=1.6), marker=dict(size=7),
                                     hovertemplate="prevista %{x:.0f}% → vera %{y:.0f}%<extra></extra>"))
    NF._base(fig, 290)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.22, font=dict(size=10.5, color="#CBD5E1")), margin=dict(l=52, r=20, t=44, b=56),
                      title=dict(text="Probabilità di salire a 3 mesi: prevista contro vera", x=0.005, y=0.96, font=dict(size=12.5, color=NF.TXT)))
    fig.update_xaxes(rangebreaks=[], ticksuffix="%", range=[0, 100], showspikes=False)
    fig.update_yaxes(ticksuffix="%", range=[0, 100])
    return fig


def weights_chart(p):
    w = p["w"] / p["w"].sum() * 100
    o = np.argsort(w)
    fig = go.Figure(go.Bar(y=[AF_IT[AF[i]] for i in o], x=w[o], orientation="h", marker=dict(color=f"rgba({NF.ZONE},.85)", line=dict(width=0)), width=0.6,
                           text=[f"{v:.0f}%" for v in w[o]], textposition="outside", textfont=dict(size=10, color=NF.TXT)))
    NF._base(fig, 330)
    fig.update_layout(margin=dict(l=170, r=40, t=44, b=28), title=dict(text=f"Cosa conta per somigliarsi (pesi appresi · {p['k']} casi · prudenza {p['shrink']:.0%} · fasce ×{p['s']:.2f})",
                                                                      x=0.005, y=0.96, font=dict(size=12.5, color=NF.TXT)))
    fig.update_yaxes(side="left", showgrid=False, tickfont=dict(size=10.5, color="#CBD5E1"))
    fig.update_xaxes(rangebreaks=[], ticksuffix="%", showspikes=False)
    return fig


def render_analogs(t, dD, S, M10, lib, tuned=None):
    NF._section("Motore degli analoghi · cosa è successo dopo nei casi storici più simili")
    if lib is None:
        st.caption("Serve la libreria storica: si costruisce con il bottone del Laboratorio in fondo alla pagina (una volta al giorno).")
        return
    lib = prepare_lib(lib)
    x = analog_features(S, M10).iloc[-1]
    if x.isna().any():
        st.caption("Storia troppo corta per descrivere lo stato del titolo."); return
    p = tuned["params"] if tuned else BASE_P
    A = analog_query(lib, x.values.astype("float32"), p)
    st.plotly_chart(cone_chart(t, dD, S, A, bool(tuned)), width="stretch", config=dict(displayModeBar=False))
    c0, sm = float(S["c"].iloc[-1]), float(S["sm"].iloc[-1])
    informative = bool(tuned and tuned.get("tuned") and tuned["tuned"]["brier"] > 0.01)
    if tuned and not informative:
        st.markdown(f"<div style='color:{NF.AMBER};font-size:.85rem;margin:2px 0 8px'>Verifica in avanti: il cono è calibrato (le fasce contengono davvero il 50% e l'80% dei casi) "
                    f"ma non è più informativo della media. Usalo per l'ampiezza del rischio, non per la direzione.</div>", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        if tuned and not informative:
            lo50, hi50 = math.exp(A["q"][2][-1] * float(S["sm"].iloc[-1])) - 1, math.exp(A["q"][4][-1] * float(S["sm"].iloc[-1])) - 1
            NF._card("Fascia 50% a 3 mesi", f"{lo50:+.0%} / {hi50:+.0%}", "metà dei casi è finita qui", f"rgba({NF.ZONE},1)")
        else:
            NF._card("Probabilità di salire a 3 mesi", f"{A['up']:.0%}", f"tutti i giorni: {A['up_all']:.0%} · direzione non verificata", NF.CYAN if A["up"] >= A["up_all"] else NF.MUTED)
    with k2:
        NF._card("Rendimento mediano a 3 mesi", f"{math.exp(A['q'][3][-1] * sm) - 1:+.1%}", f"tutti i giorni: {math.exp(A['q_all'][3][-1] * sm) - 1:+.1%}", NF.CYAN)
    with k3:
        NF._card("Discesa massima mediana", f"{math.exp(A['mae'] * sm) - 1:+.1%}", f"tutti i giorni: {math.exp(A['mae_all'] * sm) - 1:+.1%}", NF.AMBER)
    with k4:
        lo, hi = math.exp(A["q"][1][-1] * sm) - 1, math.exp(A["q"][5][-1] * sm) - 1
        NF._card("Fascia 80% a 3 mesi", f"{lo:+.0%} / {hi:+.0%}", f"prezzi {c0 * (1 + lo):.2f} – {c0 * (1 + hi):.2f}", f"rgba({NF.ZONE},1)")
    o = np.argsort(A["dist"])[:8]
    an = pd.DataFrame({"titolo": lib["T"][A["idx"][o]], "data": pd.to_datetime(lib["D"][A["idx"][o]]).strftime("%d/%m/%Y"),
                       "dopo 1 mese": [math.exp(float(lib["Y"][j, 20]) * sm) - 1 for j in A["idx"][o]],
                       "dopo 3 mesi": [math.exp(float(lib["Y"][j, -1]) * sm) - 1 for j in A["idx"][o]],
                       "discesa max": [math.exp(float(lib["Y"][j].astype("float32").min()) * sm) - 1 for j in A["idx"][o]]})
    st.markdown(f"<div style='color:{NF.TXT};font-size:.86rem;margin:8px 0 4px'><b>Gli 8 casi più simili</b> <span style='color:{NF.MUTED}'>(rendimenti riportati alla volatilità di {t})</span></div>", unsafe_allow_html=True)
    st.dataframe(an.style.format({"dopo 1 mese": "{:+.1%}", "dopo 3 mesi": "{:+.1%}", "discesa max": "{:+.1%}"}), width="stretch", hide_index=True)
    st.caption(("Metrica appresa sul 2013-2018 e fasce calibrate in modo conforme; verificata sul 2019-oggi (vedi Laboratorio). " if tuned else
                "Versione di base: nel Laboratorio puoi apprendere la metrica e calibrare le fasce. ") +
               "I percorsi dei casi simili sono misurati in oscillazioni e riportati alla volatilità attuale.")


def render_calibration(lib, key):
    lib = prepare_lib(lib)
    NF._section("Motore degli analoghi · apprendimento e verifica in avanti")
    tk = f"{key}_tuned"
    if st.button("🧠 Apprendi la metrica e verifica (2013-2018 → 2019-oggi, 2-5 minuti)", key="nf_tune"):
        with st.spinner("Provo decine di metriche sul 2013-2018, calibro le fasce, poi verifico una volta sola sul 2019-oggi…"):
            st.session_state[tk] = tune_and_test(lib, key)
        st.rerun()
    R = st.session_state.get(tk)
    if not R:
        st.caption("La versione di base è già attiva nel dettaglio titolo. L'apprendimento sceglie la metrica migliore sui dati vecchi e la mette alla prova su quelli nuovi.")
        return
    B, Tn = R["base"], R["tuned"]
    rows = [dict(metodo="nessuna informazione (tutti i giorni)", **{"copertura 50%": float("nan"), "copertura 80%": float("nan"), "precisione del cono": 0.0, "precisione probabilità di salire": 0.0})]
    for nm, C in (("analoghi · versione di base", B), ("analoghi · metrica appresa + fasce conformi", Tn)):
        if C:
            rows.append(dict(metodo=nm, **{"copertura 50%": C["cov50"], "copertura 80%": C["cov80"], "precisione del cono": C["skill"], "precisione probabilità di salire": C["brier"]}))
    st.dataframe(pd.DataFrame(rows).astype({"copertura 50%": float, "copertura 80%": float}).style.format({"copertura 50%": "{:.0%}", "copertura 80%": "{:.0%}", "precisione del cono": "{:+.1%}", "precisione probabilità di salire": "{:+.1%}"}, na_rep="—"),
                 width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(calib_chart(B, Tn), width="stretch", config=dict(displayModeBar=False))
    with c2:
        st.plotly_chart(reliab_chart(B, Tn), width="stretch", config=dict(displayModeBar=False))
    st.plotly_chart(weights_chart(R["params"]), width="stretch", config=dict(displayModeBar=False))
    g = (Tn["skill"] - B["skill"]) if (Tn and B) else np.nan
    st.caption(f"Precisione = quanto il cono (perdita quantilica) e la probabilità di salire (punteggio di Brier) sono migliori di «nessuna informazione»; positivo = meglio. "
               f"Metriche provate: {R['n_cand']}; scelta solo sul 2013-2018 (precisione lì {R['val_skill']:+.1%}); il 2019-oggi è stato usato una volta sola. "
               f"Guadagno della versione appresa sulla base, su dati nuovi: {g:+.1%}. " + ("Se è vicino a zero, la metrica appresa non generalizza: si usa comunque quella più calibrata." if not (g > 0.005) else ""))


# ════════════════════════════ 1 · È SOLO BETA? attribuzione ai fattori di Fama-French ════════════════════════════
FF_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FF_FILES = {"USA": [["F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"], ["F-F_Momentum_Factor_daily_CSV.zip"], ["F-F_ST_Reversal_Factor_daily_CSV.zip"]],
            "Europa": [["Europe_5_Factors_Daily_CSV.zip"], ["Europe_MOM_Factor_Daily_CSV.zip", "Europe_Mom_Factor_Daily_CSV.zip"]]}
FF_IT = {"Mkt-RF": "mercato", "SMB": "piccole vs grandi", "HML": "valore", "RMW": "redditività (qualità)", "CMA": "investimenti prudenti",
         "Mom": "momentum", "WML": "momentum", "ST_Rev": "inversione breve"}


def _ff_get(name):
    import io, ssl, urllib.request, zipfile
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = None
    req = urllib.request.Request(FF_BASE + name, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=60, context=ctx).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    txt = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    head, rows = None, []
    for ln in txt:
        parts = [x.strip() for x in ln.split(",")]
        if head is None and len(parts) > 1 and parts[0] == "" and any(c.isalpha() for c in parts[1]):
            head = parts[1:]; continue
        if head and len(parts) == len(head) + 1 and parts[0].isdigit() and len(parts[0]) == 8:
            rows.append([parts[0]] + parts[1:])
        elif head and rows and (not parts[0].isdigit() or len(parts[0]) != 8):
            break
    df = pd.DataFrame(rows, columns=["d"] + head)
    df.index = pd.to_datetime(df.pop("d"), format="%Y%m%d")
    return df.apply(pd.to_numeric, errors="coerce") / 100


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def load_ff(region):
    parts, errs = [], []
    for alts in FF_FILES[region]:
        for nm in alts:
            try:
                parts.append(_ff_get(nm)); break
            except Exception as e:
                errs.append(f"{nm}: {e}")
    if not parts:
        return None, errs
    F = pd.concat(parts, axis=1).dropna()
    F.columns = [c.strip() for c in F.columns]
    return F, errs


def signal_portfolio(R, ret, cls, hold=POST):
    """Portafoglio del segnale, giorno per giorno: pesi uguali su tutti i titoli comprati al segnale nei 3 mesi precedenti."""
    ev = R[R.cls == cls]
    idx = ret.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    H = np.zeros(ret.shape, dtype="float32")
    col = {t: j for j, t in enumerate(ret.columns)}
    for t, d in zip(ev["ticker"], ev["data"]):
        if t not in col or d not in pos.index:
            continue
        i = int(pos[d])
        H[i + 1:min(i + 1 + hold, len(idx)), col[t]] += 1
    Rv = np.nan_to_num(ret.values)
    w = H.sum(axis=1)
    rp = np.where(w > 0, (H * Rv).sum(axis=1) / np.maximum(w, 1), np.nan)
    return pd.Series(rp, index=idx), pd.Series(w, index=idx)


def ols_nw(y, X, lags=21):
    """Regressione con errori standard di Newey-West (le posizioni durano 3 mesi: i giorni non sono indipendenti)."""
    X1 = np.c_[np.ones(len(X)), X]
    b = np.linalg.lstsq(X1, y, rcond=None)[0]
    e = y - X1 @ b
    n = len(y)
    XtX_inv = np.linalg.inv(X1.T @ X1)
    S = (X1 * e[:, None]).T @ (X1 * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X1[L:] * e[L:, None]).T @ (X1[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    r2 = 1 - e.var() / y.var()
    return b, b / se, r2, n


def factor_table(L, region):
    F, errs = load_ff(region)
    if F is None:
        return None, errs, None
    R, ret = L["R"], L["ret"]
    facs = [c for c in F.columns if c != "RF"]
    rows, series = [], {}
    for k, nm, _, _ in CLASSES:
        rp, w = signal_portfolio(R, ret, k)
        df = pd.concat([rp.rename("rp"), F], axis=1, join="inner").dropna()
        df = df[w.reindex(df.index) >= 5]
        if len(df) < 250:
            continue
        y = (df["rp"] - df["RF"]).values
        b, t, r2, n = ols_nw(y, df[facs].values)
        series[k] = df["rp"] - df["RF"]
        row = {"segnale": nm, "giorni": n, "alfa annuo": b[0] * 252, "t alfa": t[0], "R²": r2}
        for f, bi, ti in zip(facs, b[1:], t[1:]):
            row[FF_IT.get(f, f)] = bi
        rows.append(row)
    # differenza segnale meno ritracciamenti qualsiasi: il valore aggiunto del segnale, al netto dei fattori
    if "base" in series:
        for k in ("paura3", "forte", "incerto", "trigger"):
            if k in series:
                dd = pd.concat([(series[k] - series["base"]).rename("d"), F[facs]], axis=1, join="inner").dropna()
                if len(dd) >= 250:
                    b, t, r2, n = ols_nw(dd["d"].values, dd[facs].values)
                    row = {"segnale": f"{LAB[k]} − tutti i ritracciamenti", "giorni": n, "alfa annuo": b[0] * 252, "t alfa": t[0], "R²": r2}
                    for f, bi in zip(facs, b[1:]):
                        row[FF_IT.get(f, f)] = bi
                    rows.append(row)
    return pd.DataFrame(rows), errs, series


def loadings_chart(T):
    T = T[~T["segnale"].str.contains(" − tutti", regex=False)]
    facs = [c for c in T.columns if c not in ("segnale", "giorni", "alfa annuo", "t alfa", "R²")]
    fig = go.Figure()
    for _, r in T.iterrows():
        k = [kk for kk, nm, _, _ in CLASSES if nm == r["segnale"]]
        col = COL[k[0]] if k else "rgba(203,213,225,.6)"
        fig.add_trace(go.Bar(x=facs, y=[r[f] for f in facs], name=r["segnale"], marker=dict(color=col, line=dict(width=0))))
    NF._base(fig, 320)
    fig.update_layout(barmode="group", showlegend=True, legend=dict(orientation="h", y=-0.25, font=dict(size=10.5, color="#CBD5E1")), margin=dict(l=52, r=20, t=44, b=70),
                      title=dict(text="Esposizione ai fattori (beta): da dove viene il rendimento dei segnali", x=0.005, y=0.96, font=dict(size=12.5, color=NF.TXT)))
    fig.update_xaxes(rangebreaks=[], type="category", showspikes=False)
    fig.update_yaxes(zeroline=True, zerolinecolor="rgba(148,163,184,.35)")
    return fig


# ════════════════════════════ 2 · QUANTO È PROBABILE CHE SIA FORTUNA? Sharpe deflazionato ════════════════════════════
N_TRIALS = 4000   # condizioni, incroci e modelli provati in tutta la ricerca NEXUS Flow (fasi 1-6)


def _phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _phinv(p):
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


def deflated_sharpe(x, n_trials):
    """Bailey e López de Prado (2014): probabilità che lo Sharpe vero sia > 0, tenendo conto di asimmetria, code grasse
    e soprattutto di QUANTI tentativi sono serviti per trovarlo (il migliore di tanti tentativi è gonfiato dalla fortuna)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    T = len(x)
    if T < 100 or x.std() == 0:
        return None
    sr = x.mean() / x.std()
    g3 = float(((x - x.mean()) ** 3).mean() / x.std() ** 3)
    g4 = float(((x - x.mean()) ** 4).mean() / x.std() ** 4)
    den = math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    psr = _phi(sr * math.sqrt(T - 1) / den)
    out = dict(sr_ann=sr * math.sqrt(252), psr=psr, T=T, skew=g3, kurt=g4)
    em = 0.5772156649
    v = (1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (T - 1)
    for N in (10, 100, 1000, n_trials):
        sr0 = math.sqrt(v) * ((1 - em) * _phinv(1 - 1 / N) + em * _phinv(1 - 1 / (N * math.e)))
        out[f"dsr_{N}"] = _phi((sr - sr0) * math.sqrt(T - 1) / den)
    return out


def render_factors(L, universe_name):
    region = "Europa" if universe_name == "Europa" else "USA"
    NF._section("Il segnale è solo beta? · attribuzione ai fattori di Fama-French")
    with st.spinner("Scarico i fattori di Fama-French (Kenneth French Data Library)…"):
        T, errs, series = factor_table(L, region)
    if T is None or T.empty:
        st.warning("Non riesco a scaricare i fattori di Fama-French dal sito di Kenneth French. " + (" · ".join(errs[:2]) if errs else ""))
        return
    facs = [c for c in T.columns if c not in ("segnale", "giorni", "alfa annuo", "t alfa", "R²")]
    fmt = {"alfa annuo": "{:+.1%}", "t alfa": "{:+.1f}", "R²": "{:.0%}", "giorni": "{:,.0f}"}
    fmt.update({f: "{:+.2f}" for f in facs})
    st.dataframe(T.style.format(fmt, na_rep="—"), width="stretch", hide_index=True)
    st.plotly_chart(loadings_chart(T), width="stretch", config=dict(displayModeBar=False))
    best = T[T["segnale"].str.contains(" − tutti", regex=False)].sort_values("t alfa", ascending=False)
    msg = ""
    if len(best):
        r = best.iloc[0]
        msg = (f"Il valore aggiunto più forte è «{r['segnale']}»: {r['alfa annuo']:+.1%} l'anno dopo aver tolto tutti i fattori (t {r['t alfa']:+.1f}). "
               + ("Resta dopo i fattori: non è solo beta." if r["t alfa"] >= 2 else "Dopo i fattori non resta un vantaggio dimostrato: il rendimento si spiega con le esposizioni note."))
    st.caption(f"Fattori {region} di Fama-French (mercato, dimensione, valore, redditività, investimenti, momentum" + (", inversione di breve" if region == "USA" else "") +
               f"). Alfa = rendimento che i fattori non spiegano; t con errori di Newey-West (21 giorni). Righe «− tutti i ritracciamenti» = quanto il segnale aggiunge "
               f"rispetto a comprare un ritracciamento qualsiasi. {msg}")

    NF._section("Quanto è probabile che sia fortuna? · Sharpe deflazionato (Bailey e López de Prado)")
    rows = []
    for k in ("paura3", "forte", "incerto", "trigger", "base"):
        if k not in series:
            continue
        for lab_, x in ((LAB[k], series[k]), (f"{LAB[k]} − tutti i ritracciamenti", series[k] - series["base"]) if k != "base" and "base" in series else (None, None)):
            if lab_ is None:
                continue
            d = deflated_sharpe(x.dropna().values, N_TRIALS)
            if d:
                rows.append({"strategia": lab_, "Sharpe annuo": d["sr_ann"], "prob. Sharpe > 0 (1 solo tentativo)": d["psr"], "dopo 10 tentativi": d["dsr_10"],
                             "dopo 100": d["dsr_100"], "dopo 1.000": d["dsr_1000"], f"dopo {N_TRIALS:,} (i nostri)".replace(",", "."): d[f"dsr_{N_TRIALS}"],
                             "asimmetria": d["skew"], "curtosi": d["kurt"]})
    if rows:
        D = pd.DataFrame(rows)
        pc = [c for c in D.columns if c.startswith(("prob.", "dopo"))]
        fm = {c: "{:.0%}" for c in pc}; fm.update({"Sharpe annuo": "{:+.2f}", "asimmetria": "{:+.2f}", "curtosi": "{:.1f}"})
        sty = D.style.format(fm)
        try:
            sty = sty.background_gradient(subset=pc, cmap="Blues", vmin=0, vmax=1)
        except Exception:
            pass
        st.dataframe(sty, width="stretch", hide_index=True)
        lastc = pc[-1]
        top = D.sort_values(lastc, ascending=False).iloc[0]
        st.caption(f"Ogni colonna risponde: «se avessi provato N strategie e tenuto la migliore, quanto è probabile che questa sia vera?». In tutta la ricerca abbiamo provato "
                   f"circa {format(N_TRIALS, ',').replace(',', '.')} condizioni: l'ultima colonna è quella onesta. La più robusta è «{top['strategia']}» con {top[lastc]:.0%}. "
                   + ("Sopra il 95%: regge anche alla correzione per i tentativi." if top[lastc] >= 0.95 else
                      "Sotto il 95%: con così tanti tentativi non si può escludere che sia fortuna. È il risultato onesto, e saperlo vale quanto un segnale."))



# ─────────── statistica ───────────
def stats(R):
    base = R[R.cls == "base"]
    bm = base.groupby("mese")["r63"].mean()
    out = []
    for k, nm, _, _ in CLASSES:
        g = R[R.cls == k]
        if len(g) < 30:
            continue
        mm = g.groupby("mese")["r63"].mean()
        dm = (mm - bm.reindex(mm.index)).dropna()
        t = dm.mean() / (dm.std(ddof=1) / math.sqrt(len(dm))) if len(dm) > 5 and dm.std(ddof=1) > 0 else np.nan
        out.append({"segnale": nm, "eventi": len(g), "mesi": g["mese"].nunique(), "1 mese": g.r21.mean(), "3 mesi": g.r63.mean(),
                    "mediana 3 mesi": g.r63.median(), "6 mesi": g.r126.mean(), "positivi a 3 mesi": (g.r63 > 0).mean(),
                    "discesa dopo (mediana)": g.mae.median(), "vicino al minimo": g.vicino.mean(),
                    "Δ grezzo 3m": g.r63.mean() - base.r63.mean(), "Δ stesso mese 3m": dm.mean() if k != "base" else np.nan, "t": t if k != "base" else np.nan})
    return pd.DataFrame(out)


def cluster_boot(vals, months, reps=300, seed=0):
    """Bootstrap per mesi: ricampiono mesi interi (con tutti i loro eventi), non eventi singoli."""
    rng = np.random.default_rng(seed)
    um = np.unique(months)
    idx = {m: np.where(months == m)[0] for m in um}
    out = []
    for _ in range(reps):
        pick = rng.choice(um, len(um))
        sel = np.concatenate([idx[m] for m in pick])
        out.append(np.nanmean(vals[sel], axis=0))
    return np.percentile(np.array(out), [2.5, 97.5], axis=0)


# ─────────── grafici ───────────
def _fig(h, title):
    fig = go.Figure()
    NF._base(fig, h)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=10.5, color="#CBD5E1"), bgcolor="rgba(0,0,0,0)"),
                      margin=dict(l=52, r=24, t=44, b=60), title=dict(text=title, x=0.005, y=0.97, font=dict(size=12.5, color=NF.TXT)), hovermode="x unified")
    fig.update_xaxes(rangebreaks=[])
    return fig


def event_study(L):
    R, P = L["R"], L["P"]
    x = np.arange(-PRE, POST + 1)
    fig = _fig(380, "Studio d'evento · rendimento medio cumulato attorno al segnale (fascia = 95%, bootstrap per mesi)")
    for k, nm, col, dash in CLASSES:
        m = (R.cls == k).values
        if m.sum() < 30:
            continue
        mu = np.nanmean(P[m], axis=0) * 100
        if k in ("paura3", "forte", "base"):
            lo, hi = cluster_boot(P[m] * 100, R.loc[m, "mese"].values, reps=200)
            fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", mode="none", fillcolor=col.replace(".95)", ".12)").replace(".55)", ".10)"),
                                     hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=mu, mode="lines", name=f"{nm} ({m.sum():,})".replace(",", "."), line=dict(color=col, width=1.8, dash=dash),
                                 hovertemplate="%{y:+.1f}%"))
    fig.add_vline(x=0, line=dict(color="rgba(148,163,184,.4)", width=1, dash="dot"))
    fig.update_xaxes(title=dict(text="giorni di borsa dal segnale", font=dict(size=10)), showspikes=False)
    fig.update_yaxes(ticksuffix="%")
    return fig


def bells(R):
    fig = _fig(360, "Distribuzione dei rendimenti a 3 mesi · la linea interna è la mediana")
    for k, nm, col, _ in CLASSES:
        g = R[R.cls == k]["r63"].dropna() * 100
        if len(g) < 30:
            continue
        g = g.clip(g.quantile(.01), g.quantile(.99))
        fig.add_trace(go.Violin(x=g, name=nm, orientation="h", side="positive", line=dict(color=col, width=1.2), fillcolor=col.replace(".95)", ".25)").replace(".9)", ".2)").replace(".55)", ".18)"),
                                meanline=dict(visible=False), box=dict(visible=False), points=False, spanmode="hard", width=1.6,
                                hoveron="kde"))
        fig.add_trace(go.Scatter(x=[g.median()] * 2, y=[nm, nm], mode="markers", marker=dict(symbol="line-ns", size=16, line=dict(color=col, width=2)), showlegend=False, hoverinfo="skip"))
    fig.update_layout(showlegend=False, margin=dict(l=240, r=24, t=44, b=36), violingap=0.15)
    fig.update_yaxes(side="left", showgrid=False, tickfont=dict(size=10.5, color="#CBD5E1"))
    fig.update_xaxes(ticksuffix="%", showspikes=False, zeroline=True, zerolinecolor="rgba(148,163,184,.3)")
    return fig


def horizons(R):
    H = [("r5", 5), ("r10", 10), ("r21", 21), ("r42", 42), ("r63", 63), ("r126", 126)]
    base = R[R.cls == "base"]
    fig = _fig(320, "Vantaggio rispetto ai ritracciamenti dello stesso mese, per orizzonte di detenzione (barre = 95%)")
    for k, nm, col, dash in CLASSES[1:]:
        g = R[R.cls == k]
        if len(g) < 30:
            continue
        mu, er = [], []
        for c_, h in H:
            dm = (g.groupby("mese")[c_].mean() - base.groupby("mese")[c_].mean()).dropna()
            mu.append(dm.mean() * 100); er.append(1.96 * dm.std(ddof=1) / math.sqrt(max(len(dm), 2)) * 100)
        fig.add_trace(go.Scatter(x=[h for _, h in H], y=mu, mode="lines+markers", name=nm, line=dict(color=col, width=1.6, dash=dash),
                                 error_y=dict(type="data", array=er, color=col, thickness=1, width=4), marker=dict(size=6)))
    fig.add_hline(y=0, line=dict(color="rgba(148,163,184,.4)", width=1))
    fig.update_xaxes(type="log", tickvals=[5, 10, 21, 42, 63, 126], ticktext=["1 sett.", "2 sett.", "1 mese", "2 mesi", "3 mesi", "6 mesi"], showspikes=False)
    fig.update_yaxes(ticksuffix=" pt")
    return fig


def by_year(R, cls="paura3"):
    base = R[R.cls == "base"]
    g = R[R.cls == cls]
    yrs = sorted(set(g["data"].dt.year))
    vals, ns = [], []
    for y in yrs:
        a, b = g[g["data"].dt.year == y].r63, base[base["data"].dt.year == y].r63
        vals.append((a.mean() - b.mean()) * 100 if len(a) >= 10 else np.nan); ns.append(len(a))
    fig = go.Figure(go.Bar(x=[str(y) for y in yrs], y=vals, marker=dict(color=[COL[cls] if (v or 0) >= 0 else "rgba(154,166,184,.6)" for v in vals], line=dict(width=0)),
                           text=[f"{n}" for n in ns], textposition="outside", textfont=dict(size=9, color=NF.MUTED), hovertemplate="%{x}: %{y:+.1f} punti<extra></extra>"))
    NF._base(fig, 280)
    fig.update_layout(margin=dict(l=52, r=24, t=44, b=30), title=dict(text=f"Stabilità anno per anno · {LAB[cls]} contro tutti i ritracciamenti (numero = eventi)", x=0.005, y=0.96, font=dict(size=12.5, color=NF.TXT)))
    fig.update_xaxes(rangebreaks=[], type="category", showspikes=False)
    fig.update_yaxes(ticksuffix=" pt", zeroline=True, zerolinecolor="rgba(148,163,184,.35)")
    return fig


def monte_carlo(R, cls="paura3", sims=10000, seed=1):
    """Un anno = 4 operazioni da 3 mesi in sequenza. Ogni operazione: scelgo un mese a caso, poi un evento di quel mese
    (rispetta il fatto che i segnali arrivano a grappoli). Tasse 26% sui guadagni, costi 0,2% a operazione."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in ("base", cls):
        g = R[R.cls == k].dropna(subset=["r63"])
        mon = g.groupby("mese")["r63"].apply(lambda s: s.values).to_dict()
        keys = list(mon)
        q = np.ones((sims, 5))
        for j in range(1, 5):
            pk = rng.choice(len(keys), sims)
            r = np.array([mon[keys[p]][rng.integers(len(mon[keys[p]]))] for p in pk])
            r = np.where(r > 0, r * 0.74, r) - 0.002
            q[:, j] = q[:, j - 1] * (1 + r)
        out[k] = q
    return out


def mc_chart(mc, cls="paura3"):
    fig = _fig(340, f"Monte Carlo · 10.000 anni simulati: 100 investiti con 4 operazioni da 3 mesi (netto tasse e costi)")
    xs = ["inizio", "3 mesi", "6 mesi", "9 mesi", "12 mesi"]
    for k, col in (("base", "rgba(203,213,225,"), (cls, COL[cls].rsplit(",", 1)[0] + ",")):
        q = mc[k] * 100
        p = np.percentile(q, [5, 25, 50, 75, 95], axis=0)
        fig.add_trace(go.Scatter(x=xs + xs[::-1], y=np.r_[p[4], p[0][::-1]], fill="toself", mode="none", fillcolor=col + ".08)", hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=xs + xs[::-1], y=np.r_[p[3], p[1][::-1]], fill="toself", mode="none", fillcolor=col + ".16)", hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=xs, y=p[2], mode="lines+markers", name=f"{LAB[k]} · mediana {p[2][-1]:.0f}", line=dict(color=col + ".95)", width=1.8), marker=dict(size=5)))
    fig.update_xaxes(type="category", showspikes=False)
    return fig


def zone_calib(zone):
    cnt = np.bincount(zone.astype(int), minlength=5)[:5] if len(zone) else np.zeros(5)
    real = cnt / max(1, cnt.sum()) * 100
    exp = [20, 30, 30, 10, 10]
    labs = ["sopra la zona", "20–50%", "50–80%", "80–90%", "oltre 90%"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labs, y=exp, name="atteso (validazione 2015-18)", marker=dict(color="rgba(148,163,184,.25)", line=dict(width=0)), width=0.6))
    fig.add_trace(go.Bar(x=labs, y=real, name=f"vero, tutto l'universo ({int(cnt.sum()):,} ritracciamenti)".replace(",", "."), marker=dict(color=f"rgba({NF.ZONE},.85)", line=dict(width=0)), width=0.3,
                         text=[f"{v:.0f}%" for v in real], textposition="outside", textfont=dict(size=10, color=NF.TXT)))
    NF._base(fig, 300)
    fig.update_layout(barmode="overlay", showlegend=True, legend=dict(orientation="h", y=-0.2, font=dict(size=10.5, color="#CBD5E1")),
                      margin=dict(l=52, r=24, t=44, b=56), title=dict(text="Calibrazione della zona · dove è caduto il minimo vero, su tutti i titoli", x=0.005, y=0.96, font=dict(size=12.5, color=NF.TXT)))
    fig.update_xaxes(rangebreaks=[], type="category", showspikes=False)
    fig.update_yaxes(ticksuffix="%")
    return fig


def verdict(T):
    def row(nm):
        r = T[T["segnale"] == nm]
        return r.iloc[0] if len(r) else None
    lines = []
    for k in ("paura3", "forte", "incerto", "trigger"):
        r = row(LAB[k])
        if r is None:
            continue
        t = r["t"]
        if np.isnan(t):
            continue
        tag = "vantaggio solido" if t >= 3 else ("vantaggio probabile" if t >= 2 else ("nessun vantaggio dimostrato" if t > -2 else "SVANTAGGIO"))
        lines.append(f"<b>{LAB[k]}</b>: {r['Δ stesso mese 3m'] * 100:+.1f} punti a 3 mesi rispetto ai ritracciamenti dello stesso mese (t {t:+.1f}, {int(r['mesi'])} mesi) → <b>{tag}</b>.")
    return "<br>".join(lines)


def html_report(figs, T, verdict_html, meta):
    parts = [f"""<html><head><meta charset="utf-8"><title>NEXUS Flow · Laboratorio delle prove</title>
<style>body{{background:{NF.BG};color:{NF.TXT};font-family:Inter,-apple-system,Helvetica,Arial,sans-serif;max-width:1180px;margin:30px auto;padding:0 20px}}
h1{{color:{NF.CYAN};letter-spacing:2px;font-size:22px}} .sub{{color:{NF.MUTED};font-size:13px}} table{{border-collapse:collapse;width:100%;font-size:12px;margin:14px 0}}
th,td{{border-bottom:1px solid {NF.BORDER};padding:6px 8px;text-align:right}} th:first-child,td:first-child{{text-align:left}} .box{{background:{NF.PANEL};border:1px solid {NF.BORDER};border-radius:10px;padding:14px 18px;margin:14px 0;line-height:1.6}}</style></head><body>
<h1>NEXUS FLOW · LABORATORIO DELLE PROVE</h1><div class="sub">{meta}</div><div class="box">{verdict_html}</div>""", T.to_html(index=False, float_format=lambda v: f"{v:.3f}")]
    for i, f in enumerate(figs):
        parts.append(f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
    parts.append(f"<div class='sub' style='margin:20px 0'>Metodo: eventi su titoli sani (media lunga crescente, 12 mesi positivi). Confronto con i giorni di ritracciamento dello stesso mese; "
                 "errori raggruppati per mese; bootstrap per mesi. Limiti: titoli oggi nell'indice (chi è uscito manca); periodo in parte già usato nell'esame del 2026. "
                 "Documento informativo, non una raccomandazione d'investimento.</div></body></html>")
    return "\n".join(parts).encode("utf-8")


def forward_test():
    """Prova in avanti per fasce di score NEXUS. Lo score di oggi non si può usare sul passato (i fondamentali di oggi
    riflettono già come è andata: sarebbe senno di poi). Quindi l'avviso serale registra ogni segnale con lo score DI QUEL
    GIORNO, e qui si misura come va a 1 e a 3 mesi."""
    import os
    reg = os.path.join(NF.ROOT, "data", "nexus_flow_registro.csv")
    NF._section("Prova in avanti per fasce di score NEXUS (dati registrati ogni sera, senza senno di poi)")
    if not os.path.exists(reg):
        st.caption("Il registro parte con l'avviso serale attivo (installa_avviso.py): ogni sera salva i segnali con lo score NEXUS di quel giorno. "
                   "Dopo qualche settimana compariranno qui i primi risultati, dopo 3 mesi quelli completi.")
        return
    G = pd.read_csv(reg)
    if G.empty:
        st.caption("Registro ancora vuoto."); return
    px = NF._download(tuple(sorted(G["ticker"].unique())), "1y")
    r_now, r21, r63 = [], [], []
    for _, r in G.iterrows():
        h = px.get(r["ticker"])
        if h is None:
            r_now.append(np.nan); r21.append(np.nan); r63.append(np.nan); continue
        after = h[h.index >= pd.Timestamp(r["data"])]
        r_now.append(float(h["Close"].iloc[-1]) / r["prezzo"] - 1)
        r21.append(float(after["Close"].iloc[21]) / r["prezzo"] - 1 if len(after) > 21 else np.nan)
        r63.append(float(after["Close"].iloc[63]) / r["prezzo"] - 1 if len(after) > 63 else np.nan)
    G["a oggi"], G["a 1 mese"], G["a 3 mesi"] = r_now, r21, r63
    G["fascia"] = [NF.fascia_of(x) for x in G["score"]]
    T = G.groupby(["fascia", "segnale"]).agg(segnali=("ticker", "size"), **{"a oggi": ("a oggi", "mean"), "conclusi 1 mese": ("a 1 mese", "count"),
                                                 "medio a 1 mese": ("a 1 mese", "mean"), "conclusi 3 mesi": ("a 3 mesi", "count"), "medio a 3 mesi": ("a 3 mesi", "mean")}).reset_index()
    T["segnale"] = T["segnale"].map(LAB).fillna(T["segnale"])
    st.dataframe(T.style.format({"a oggi": "{:+.1%}", "medio a 1 mese": "{:+.1%}", "medio a 3 mesi": "{:+.1%}"}, na_rep="—"), width="stretch", hide_index=True)
    st.caption(f"{len(G)} segnali registrati dal {G['data'].min()}. Servono decine di segnali conclusi per fascia prima di trarre conclusioni.")


def render_lab(universe_name, tickers):
    NF._section("7 · Laboratorio delle prove · quanto valgono davvero questi segnali")
    st.markdown(f"<div style='color:{NF.MUTED};font-size:.85rem;margin-bottom:8px'>Studio d'evento, distribuzioni, orizzonti, stabilità anno per anno, Monte Carlo e calibrazione, "
                f"calcolati dal vivo su 10 anni di {universe_name}. La prima volta 3-6 minuti, poi resta in memoria 24 ore.</div>", unsafe_allow_html=True)
    try:
        from modules.spiegazioni_extra import GUIDA_LAB
        from modules.nexus_formula import guide_cards
        guide_cards(GUIDA_LAB, "Guida al laboratorio")
    except Exception:
        pass
    key = f"nf_lab_{universe_name}"
    if st.button(f"🔬 Calcola il laboratorio su {universe_name} ({len(tickers)} titoli)", key="nf_labbtn"):
        with st.spinner("Scarico 10 anni di dati e ricalcolo tutti i segnali su ogni titolo…"):
            st.session_state[key] = compute(tuple(tickers))
        st.rerun()
    forward_test()
    try:
        from modules.nexus_flow_macro import render_macro
        render_macro()
    except Exception as ex:
        st.caption(f"Termometro del rischio non disponibile: {ex}")
    L = st.session_state.get(key)
    if not L:
        return
    R = L["R"]
    T = stats(R)
    meta = f"{universe_name} · {L['n_titoli']} titoli · dati dal {L['da']} · {len(R[R.cls != 'base']):,} eventi".replace(",", ".")
    vh = verdict(T)
    st.markdown(f"""<div style="background:{NF.PANEL};border:1px solid {NF.BORDER};border-radius:12px;padding:14px 18px;color:{NF.TXT};font-size:.9rem;line-height:1.7">
    <div style="font-size:.68rem;color:{NF.MUTED};text-transform:uppercase;letter-spacing:1.2px;margin-bottom:6px">Verdetto · {meta}</div>{vh}</div>""", unsafe_allow_html=True)
    fmt = {c: "{:+.1%}" for c in ("1 mese", "3 mesi", "mediana 3 mesi", "6 mesi", "discesa dopo (mediana)", "Δ grezzo 3m", "Δ stesso mese 3m")}
    fmt.update({"positivi a 3 mesi": "{:.0%}", "vicino al minimo": "{:.0%}", "t": "{:+.1f}", "eventi": "{:,.0f}", "mesi": "{:.0f}"})
    st.dataframe(T.style.format(fmt, na_rep="—"), width="stretch", hide_index=True)
    st.caption("Δ stesso mese = rendimento in più rispetto a tutti i ritracciamenti sani dello stesso mese (toglie l'effetto del mercato). "
               "t raggruppato per mese: ≥ 2 probabile, ≥ 3 solido. Vicino al minimo = entrata entro mezza oscillazione dal minimo dei 3 mesi dopo.")
    cfg = dict(displayModeBar=False)
    f1, f2, f3 = event_study(L), bells(R), horizons(R)
    st.plotly_chart(f1, width="stretch", config=cfg)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(f2, width="stretch", config=cfg)
    with c2:
        st.plotly_chart(f3, width="stretch", config=cfg)
    cls = st.radio("Segnale per stabilità e Monte Carlo", ["paura3", "forte", "incerto", "trigger"], format_func=lambda k: LAB[k], horizontal=True, key="nf_labcls")
    mc = monte_carlo(R, cls)
    f4, f5, f6 = by_year(R, cls), mc_chart(mc, cls), zone_calib(L["zone"])
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(f4, width="stretch", config=cfg)
    with c4:
        st.plotly_chart(f5, width="stretch", config=cfg)
    pw = float((mc[cls][:, -1] > mc["base"][:, -1]).mean())
    st.caption(f"Nel {pw:.0%} degli anni simulati la strategia «{LAB[cls]}» ha chiuso sopra la strategia a caso (anni indipendenti, stesse tasse e costi). "
               f"Peggior 5% degli anni: {np.percentile(mc[cls][:, -1], 5) * 100 - 100:+.0f}% contro {np.percentile(mc['base'][:, -1], 5) * 100 - 100:+.0f}%.")
    st.plotly_chart(f6, width="stretch", config=cfg)
    if L.get("ret") is not None:
        render_factors(L, universe_name)
    if L.get("lib") is not None:
        render_calibration(L["lib"], key)
    st.download_button("⬇️ Scarica il rapporto del laboratorio (HTML interattivo, da presentare)", html_report([f1, f2, f3, f4, f5, f6], T, vh, meta),
                       file_name=f"NEXUS_Flow_laboratorio_{universe_name.replace(' ', '_')}.html", mime="text/html", key="nf_labdl")
