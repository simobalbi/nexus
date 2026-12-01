"""
NEXUS · COSTRUTTORE DI PORTAFOGLIO A RISCHIO CONTROLLATO
=========================================================
La ricerca ha mostrato che nessun segnale prevede la direzione meglio del mercato, mentre il rischio (volatilità,
correlazioni, profondità dei cali) si misura bene. Quindi qui NON si scommette su chi salirà di più: si decide QUANTO
mettere su ciascun titolo perché ognuno contribuisca allo stesso rischio, e quanta liquidità tenere perché la perdita
in un mese nero resti entro il limite scelto.
  · pesi a contributo di rischio uguale (risk parity) su covarianze in euro, ristrette verso la diagonale (più stabili)
  · tetto per titolo, liquidità calcolata per rispettare la perdita massima nel 5% dei mesi peggiori (CVaR storico)
  · confronto con pesi uguali, diversificazione effettiva, stress test sui crolli veri (COVID, 2022, aprile 2025)
  · opzionale: effetto dei nuovi acquisti sul TUO portafoglio reale
"""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modules.nexus_flow as NF

SCEN = [("Crollo COVID", "2020-02-19", "2020-03-23"), ("Orso 2022", "2022-01-03", "2022-10-12"),
        ("Dazi aprile 2025", "2025-04-02", "2025-04-08"), ("Agosto 2024 (yen)", "2024-07-16", "2024-08-05")]


def eur_returns(tickers, years=6):
    import modules.portfolio_reale as PR
    start = (pd.Timestamp.today() - pd.Timedelta(days=int(365 * years) + 10)).strftime("%Y-%m-%d")
    ccy = {t: PR.currency_of(t) for t in tickers}
    fxs = sorted({PR.FX_OF[c] for c in ccy.values() if c in PR.FX_OF})
    P = PR.prices(tuple(list(tickers) + fxs), start)
    cols = {}
    for t in tickers:
        if t not in P:
            continue
        s = P[t]
        c = ccy[t]
        if c != "EUR":
            fx = P.get(PR.FX_OF.get(c, ""), None)
            if fx is None:
                continue
            s = s / fx.reindex(s.index).ffill() / (100 if c == "GBp" else 1)
        cols[t] = s
    PE = pd.DataFrame(cols).sort_index().ffill()
    return PE.pct_change().iloc[1:], PE


def shrink_cov(R, a=0.3):
    S = np.cov(R.T)
    return (1 - a) * S + a * np.diag(np.diag(S))


def risk_parity(C, cap=1.0, it=500):
    n = len(C)
    w = np.ones(n) / n
    for _ in range(it):
        m = C @ w
        rc = w * m
        target = rc.sum() / n
        w = w * (target / np.maximum(rc, 1e-18)) ** 0.5
        w = np.minimum(w / w.sum(), cap)
        w = w / w.sum()
    return w


def month_pnl(R, w, block=21):
    """Rendimenti a 1 mese sovrapposti, dalla storia vera (niente ipotesi di normalità)."""
    rp = (R.fillna(0).values @ w)
    s = pd.Series(np.log1p(rp)).rolling(block).sum().dropna()
    return np.expm1(s.values)


def cvar(x, q=0.05):
    t = np.quantile(x, q)
    return float(x[x <= t].mean())


def stats(R, w, C):
    m = month_pnl(R, w)
    rp = R.fillna(0).values @ w
    eq = np.cumprod(1 + rp)
    vol = float(np.sqrt(w @ C @ w) * math.sqrt(252))
    rc = w * (C @ w) / (w @ C @ w)
    dr = float((w @ np.sqrt(np.diag(C))) / math.sqrt(w @ C @ w))      # diversificazione: >1 = le correlazioni lavorano per te
    return dict(vol=vol, cvar_m=cvar(m), var_m=float(np.quantile(m, .05)), mdd=float((eq / np.maximum.accumulate(eq) - 1).min()),
                n_eff=float(1 / np.sum(rc ** 2)), dr=dr, rc=rc, m=m)


def scenario_pnl(PE, w, cols):
    out = []
    for nm, a, b in SCEN:
        A, B = PE.loc[:a].iloc[-1:] if len(PE.loc[:a]) else None, PE.loc[:b].iloc[-1:] if len(PE.loc[:b]) else None
        if A is None or B is None or A.empty or B.empty or PE.index[0] > pd.Timestamp(a):
            out.append((nm, np.nan, 0)); continue
        r = (B.values[0] / A.values[0] - 1)
        ok = ~np.isnan(r)
        out.append((nm, float(np.nansum(r[ok] * w[ok]) / max(w[ok].sum(), 1e-9)) if ok.any() else np.nan, int(ok.sum())))
    return out


def render_builder(candidates, default_pick):
    NF._section("Costruttore di portafoglio a rischio controllato")
    st.markdown(f"<div style='color:{NF.MUTED};font-size:.85rem;margin-bottom:6px'>Nessun segnale prevede chi salirà di più: qui si decide <i>quanto</i> mettere su ciascun titolo "
                f"perché ognuno pesi allo stesso modo sul rischio, e quanta liquidità tenere perché un mese nero non superi il limite che scegli.</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns([2.6, 1, 1, 1])
    pick = c1.multiselect("Titoli", sorted(set(candidates) | set(default_pick)), default=default_pick[:10], key="rb_pick",
                          placeholder="Scegli dallo scanner o scrivi un ticker…")
    cap = c2.number_input("Capitale €", min_value=0.0, value=10000.0, step=1000.0, key="rb_cap")
    lim = c3.slider("Mese nero massimo", 3, 25, 10, key="rb_lim", help="Perdita media accettata nel 5% dei mesi peggiori (CVaR a 1 mese)") / 100
    wmax = c4.slider("Peso massimo per titolo", 5, 50, 20, key="rb_wmax") / 100
    mine = st.toggle("Considera anche il mio portafoglio reale", False, key="rb_mine")
    if len(pick) < 2:
        st.caption("Scegli almeno 2 titoli."); return
    with st.spinner("Scarico 6 anni di prezzi in euro e calcolo i rischi…"):
        R, PE = eur_returns(tuple(pick))
    pick = [t for t in pick if t in R.columns]
    if len(pick) < 2:
        st.warning("Dati insufficienti per i titoli scelti."); return
    R2 = R[pick].iloc[-504:].dropna(how="all")
    C = shrink_cov(R2.fillna(0).values)
    w_rp = risk_parity(C, cap=max(wmax, 1 / len(pick) + 1e-9))
    w_eq = np.ones(len(pick)) / len(pick)
    s_rp, s_eq = stats(R2, w_rp, C), stats(R2, w_eq, C)
    k = min(1.0, lim / abs(s_rp["cvar_m"])) if s_rp["cvar_m"] < 0 else 1.0     # quota investita per rispettare il limite
    inv = cap * k
    last = PE[pick].iloc[-1]
    D = pd.DataFrame({"titolo": pick, "peso": w_rp * k, "importo €": w_rp * inv, "prezzo €": last.values, "azioni (circa)": w_rp * inv / last.values,
                      "contributo al rischio": s_rp["rc"], "volatilità annua": np.sqrt(np.diag(C)) * math.sqrt(252), "peso a pesi uguali": w_eq * k})
    a, b, c, d = st.columns(4)
    with a:
        NF._card("Da investire", f"{inv:,.0f} €".replace(",", "."), f"liquidità {cap - inv:,.0f} € ({1 - k:.0%})".replace(",", "."), NF.TXT)
    with b:
        NF._card("Mese nero atteso (5% peggiori)", f"{s_rp['cvar_m'] * k:.1%}", f"{s_rp['cvar_m'] * inv:,.0f} € · limite {-lim:.0%}".replace(",", "."), NF.AMBER)
    with c:
        NF._card("Volatilità annua", f"{s_rp['vol'] * k:.1%}", f"pesi uguali: {s_eq['vol'] * k:.1%}", NF.TXT)
    with d:
        NF._card("Titoli 'effettivi'", f"{s_rp['n_eff']:.1f} su {len(pick)}", f"diversificazione ×{s_rp['dr']:.2f} (pesi uguali {s_eq['n_eff']:.1f})", f"rgba({NF.ZONE},1)")
    fm = {"peso": "{:.1%}", "importo €": "{:,.0f}", "prezzo €": "{:.2f}", "azioni (circa)": "{:.1f}", "contributo al rischio": "{:.0%}", "volatilità annua": "{:.0%}", "peso a pesi uguali": "{:.1%}"}
    st.dataframe(D.sort_values("peso", ascending=False).style.format(fm), width="stretch", hide_index=True)
    # grafici: pesi vs rischio (risk parity vs pesi uguali) e distribuzione dei mesi
    g1, g2 = st.columns(2)
    o = np.argsort(w_rp)
    f1 = go.Figure()
    f1.add_trace(go.Bar(y=np.array(pick)[o], x=(s_eq["rc"][o]) * 100, orientation="h", name="rischio con pesi uguali", marker=dict(color="rgba(154,166,184,.6)", line=dict(width=0)), width=0.36, offset=-0.38))
    f1.add_trace(go.Bar(y=np.array(pick)[o], x=(s_rp["rc"][o]) * 100, orientation="h", name="rischio con questi pesi", marker=dict(color=f"rgba({NF.ZONE},.9)", line=dict(width=0)), width=0.36, offset=0.02))
    NF._base(f1, max(300, 30 * len(pick) + 100))
    f1.update_layout(barmode="overlay", showlegend=True, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", font=dict(size=10.5, color="#CBD5E1")),
                     margin=dict(l=80, r=20, t=56, b=30), title=dict(text="Contributo al rischio: con pesi uguali pochi titoli dominano, qui è livellato", x=0.005, y=0.98, font=dict(size=12.5, color=NF.TXT)))
    f1.update_yaxes(side="left", showgrid=False, tickfont=dict(size=10.5, color="#CBD5E1"))
    f1.update_xaxes(ticksuffix="%", rangebreaks=[], showspikes=False)
    g1.plotly_chart(f1, width="stretch", config=dict(displayModeBar=False))
    m = s_rp["m"] * k * 100
    f2 = go.Figure()
    f2.add_trace(go.Histogram(x=m, nbinsx=60, marker=dict(color=f"rgba({NF.ZONE},.55)", line=dict(width=0)), hovertemplate="%{x:.1f}%: %{y} mesi<extra></extra>"))
    for (xv, lab, col), yy in zip(((s_rp["var_m"] * k * 100, "5% peggiore", "rgba(203,213,225,.75)"), (s_rp["cvar_m"] * k * 100, "media dei mesi neri", NF.AMBER),
                                   (-lim * 100, "il tuo limite", "#C5D2FF")), (1.0, 0.80, 0.60)):
        f2.add_vline(x=xv, line=dict(color=col, width=1.2, dash="dot"))
        f2.add_annotation(x=xv, y=yy, yref="paper", text=lab, showarrow=False, xanchor="right", yanchor="top", xshift=-3,
                          font=dict(size=10, color=col), bgcolor="rgba(5,8,15,.75)")
    NF._base(f2, max(300, 30 * len(pick) + 100))
    f2.update_layout(showlegend=False, bargap=0.05, margin=dict(l=52, r=20, t=56, b=30),
                     title=dict(text="Tutti i mesi degli ultimi 2 anni con questi pesi e questa liquidità", x=0.005, y=0.98, font=dict(size=12.5, color=NF.TXT)))
    f2.update_xaxes(ticksuffix="%", rangebreaks=[], showspikes=False)
    g2.plotly_chart(f2, width="stretch", config=dict(displayModeBar=False))
    try:
        from modules.nexus_formule import card_parity
        card_parity(len(pick), float(k), float(lim))
    except Exception:
        pass
    # stress test sui crolli veri
    sc = scenario_pnl(PE[pick], w_rp, pick)
    se = scenario_pnl(PE[pick], w_eq, pick)
    S = pd.DataFrame([dict(scenario=n, **{"con questi pesi": r * k if not np.isnan(r) else np.nan, "in euro": r * inv if not np.isnan(r) else np.nan,
                                          "pesi uguali": e * k if not np.isnan(e) else np.nan, "titoli con dati": c}) for (n, r, c), (_, e, _) in zip(sc, se)])
    for col in ("con questi pesi", "in euro", "pesi uguali"):
        S[col] = pd.to_numeric(S[col], errors="coerce").astype(float)
    S = S[S["titoli con dati"] > 0]                      # scenario prima della quotazione di tutti i titoli: non si mostra
    st.markdown(f"<div style='color:{NF.TXT};font-size:.88rem;margin:8px 0 4px'><b>Stress test sui crolli veri</b> <span style='color:{NF.MUTED}'>(quanto avrebbe perso questo portafoglio, liquidità inclusa)</span></div>", unsafe_allow_html=True)
    st.dataframe(S.style.format({"con questi pesi": "{:+.1%}", "in euro": "{:+,.0f}", "pesi uguali": "{:+.1%}"}, na_rep="—"), width="stretch", hide_index=True)
    # effetto sul portafoglio reale
    if mine:
        try:
            import modules.portfolio_reale as PR
            res = PR.rebuild(PR.load_ops(), "SWDA.MI")
            live = res["POS"][res["POS"]["quantità"] > 1e-9]
            cur = dict(zip(live["titolo"], live["valore €"]))
            allt = sorted(set(cur) | set(pick))
            Ra, _ = eur_returns(tuple(allt))
            Ra = Ra[[t for t in allt if t in Ra.columns]].iloc[-504:].fillna(0)
            Ca = shrink_cov(Ra.values)
            v0 = np.array([cur.get(t, 0.0) for t in Ra.columns])
            add = dict(zip(pick, w_rp * inv))
            v1 = v0 + np.array([add.get(t, 0.0) for t in Ra.columns])
            s0 = stats(Ra, v0 / v0.sum(), Ca) if v0.sum() > 0 else None
            s1 = stats(Ra, v1 / v1.sum(), Ca)
            if s0:
                st.markdown(f"<div style='background:{NF.PANEL};border:1px solid {NF.BORDER};border-radius:12px;padding:12px 16px;color:{NF.TXT};font-size:.88rem;line-height:1.6'>"
                            f"<b>Sul tuo portafoglio reale</b> ({v0.sum():,.0f} € oggi → {v1.sum():,.0f} € con i nuovi acquisti): ".replace(",", ".") +
                            f"volatilità {s0['vol']:.1%} → {s1['vol']:.1%} · mese nero {s0['cvar_m']:.1%} → {s1['cvar_m']:.1%} · titoli effettivi {s0['n_eff']:.1f} → {s1['n_eff']:.1f} · "
                            f"diversificazione ×{s0['dr']:.2f} → ×{s1['dr']:.2f}.</div>", unsafe_allow_html=True)
        except Exception as ex:
            st.caption(f"Portafoglio reale non disponibile: {ex}")
    st.caption("Pesi a contributo di rischio uguale (risk parity) su 2 anni di rendimenti giornalieri in euro, covarianze ristrette del 30% verso la diagonale. "
               "Mese nero = perdita media nel 5% dei mesi peggiori, dalla storia vera. La liquidità è calcolata per stare dentro il limite. "
               "Titoli effettivi = quanti titoli 'indipendenti' vale davvero il portafoglio. Non è una raccomandazione d'investimento.")
