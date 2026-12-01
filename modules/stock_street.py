"""
NEXUS — Analisti, eventi e posizionamento
- eventi in arrivo: prossima trimestrale, movimento atteso dalle opzioni (straddle ATM), stacco dividendo
- stime e revisioni: come sono cambiate le stime di utile negli ultimi 90 giorni e quanti analisti alzano/abbassano
- storico delle sorprese sugli utili e reazione del prezzo alle trimestrali
- target price e raccomandazioni, upgrade e downgrade recenti
- posizionamento: short interest, giorni per ricoprire, istituzionali, insider
"""

import math
from datetime import datetime, date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from modules.dcf_pro import C, _it, _pct, _lbl, _layout, _hex_rgba, _f, _big, MESI_IT
from modules.portfolio_risk import _kpi, _group
from modules.ticker_tools import cur_symbol

PERIODS = {"0q": "Trimestre in corso", "+1q": "Prossimo trimestre", "0y": "Anno fiscale in corso", "+1y": "Prossimo anno fiscale"}


def _df(t, attr):
    try:
        v = getattr(t, attr)
        return v if isinstance(v, pd.DataFrame) and not v.empty else None
    except Exception:
        return None


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def load_street(ticker):
    t = yf.Ticker(ticker)
    out = {k: _df(t, k) for k in ("eps_trend", "eps_revisions", "earnings_estimate", "revenue_estimate", "earnings_history",
                                   "institutional_holders", "insider_transactions", "upgrades_downgrades", "recommendations")}
    try:
        out["info"] = dict(t.info or {})
    except Exception:
        out["info"] = {}
    try:
        cal = t.calendar
        out["calendar"] = dict(cal) if isinstance(cal, dict) else (cal.to_dict() if isinstance(cal, pd.DataFrame) else {})
    except Exception:
        out["calendar"] = {}
    # opzioni: scadenza subito dopo la trimestrale (o la più vicina ≥ 7 giorni)
    out["opt"] = None
    try:
        exps = list(t.options or [])
        if exps:
            earn = _next_earnings(out["calendar"])
            today = pd.Timestamp.today().normalize()
            cands = [pd.Timestamp(e) for e in exps]
            pick = None
            if earn is not None and (earn - today).days <= 75:
                after = [e for e in cands if e >= earn]
                pick = after[0] if after else None
            if pick is None:
                later = [e for e in cands if (e - today).days >= 7]
                pick = later[0] if later else cands[0]
            oc = t.option_chain(pick.strftime("%Y-%m-%d"))
            out["opt"] = dict(expiry=pick, calls=oc.calls, puts=oc.puts, around_earnings=earn is not None and pick >= earn)
    except Exception:
        pass
    return out


def _next_earnings(cal):
    v = (cal or {}).get("Earnings Date")
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        v = v[0] if v else None
    try:
        d = pd.Timestamp(v).tz_localize(None) if getattr(pd.Timestamp(v), "tz", None) else pd.Timestamp(v)
        return d.normalize()
    except Exception:
        return None


def _d(v):
    if v is None:
        return None
    try:
        return pd.Timestamp(v).normalize()
    except Exception:
        return None


def _date_it(d):
    return f"{d.day} {MESI_IT[d.month - 1]} {d.year}" if d is not None else "—"


def _mid(row):
    b, a, l = _f(row.get("bid")), _f(row.get("ask")), _f(row.get("lastPrice"))
    if b and a and a >= b > 0:
        return (a + b) / 2
    return l


def expected_move(opt, spot):
    if not opt or not spot:
        return None
    calls, puts = opt["calls"], opt["puts"]
    if calls is None or puts is None or calls.empty or puts.empty:
        return None
    k = calls.iloc[(calls["strike"] - spot).abs().argsort()[:1]]["strike"].iloc[0]
    c = calls[calls["strike"] == k].iloc[0]
    p = puts[puts["strike"] == k]
    if p.empty:
        return None
    p = p.iloc[0]
    cm, pm = _mid(c), _mid(p)
    if not cm or not pm:
        return None
    straddle = cm + pm
    iv = np.nanmean([_f(c.get("impliedVolatility")) or np.nan, _f(p.get("impliedVolatility")) or np.nan])
    days = max((opt["expiry"] - pd.Timestamp.today().normalize()).days, 1)
    return dict(straddle=straddle, pct=straddle / spot, strike=k, iv=iv if np.isfinite(iv) else None, days=days,
                expiry=opt["expiry"], around=opt["around_earnings"])


def earnings_reactions(data, eh):
    """Reazione del prezzo a ogni trimestrale: chiusura del giorno dopo / chiusura del giorno prima − 1."""
    px = data.get("prices") or {}
    if eh is None or not px.get("dates"):
        return []
    s = pd.Series(px["closes"], index=pd.to_datetime(px["dates"]))
    out = []
    for d in eh.index:
        try:
            d = pd.Timestamp(d)
            d = d.tz_localize(None) if d.tz is not None else d
            d = d.normalize()
            before = s[s.index < d]
            after = s[s.index > d]
            if len(before) and len(after):
                out.append((d, after.iloc[0] / before.iloc[-1] - 1))
        except Exception:
            continue
    return out


# ══════════════════════════════════════════════════════════════════
#  GRAFICI
# ══════════════════════════════════════════════════════════════════
def chart_trend(et):
    cols = [c for c in ("90daysAgo", "60daysAgo", "30daysAgo", "7daysAgo", "current") if c in et.columns]
    xl = {"90daysAgo": "90 gg fa", "60daysAgo": "60 gg fa", "30daysAgo": "30 gg fa", "7daysAgo": "7 gg fa", "current": "Oggi"}
    pal = {"0q": C["accent"], "+1q": "#7C9BFF", "0y": C["amber"], "+1y": C["green"]}
    fig = go.Figure()
    for p in [p for p in PERIODS if p in et.index]:
        v = pd.to_numeric(et.loc[p, cols], errors="coerce").values.astype(float)
        if not np.isfinite(v[0]) or v[0] == 0:
            continue
        rel = (v / v[0] - 1) * 100
        fig.add_trace(go.Scatter(x=[xl[c] for c in cols], y=rel, mode="lines+markers", name=PERIODS[p],
                                 line=dict(color=pal[p], width=2.2), marker=dict(size=6),
                                 customdata=v, hovertemplate=PERIODS[p] + "<br>%{x}: EPS stimato %{customdata:.2f} (%{y:+.1f}%)<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=C["dim"], width=1, dash="dot"))
    _layout(fig, 330, "Stime di utile per azione: variazione da 90 giorni fa", legend=True)
    fig.update_yaxes(ticksuffix="%")
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.12, x=0), margin_b=50)
    return fig


def chart_surprises(eh, reacts):
    eh = eh.copy()
    idx = []
    for d in eh.index:
        d = pd.Timestamp(d)
        idx.append(d.tz_localize(None) if d.tz is not None else d)
    eh.index = idx
    eh = eh.sort_index().tail(8)
    x = [f"{MESI_IT[d.month - 1]} {str(d.year)[2:]}" for d in eh.index]
    est = pd.to_numeric(eh.get("epsEstimate"), errors="coerce")
    act = pd.to_numeric(eh.get("epsActual"), errors="coerce")
    sp = pd.to_numeric(eh.get("surprisePercent"), errors="coerce")
    if sp is not None and sp.abs().max() > 3:   # alcune versioni lo danno già in %
        sp = sp / 100
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=est, name="Stima", marker=dict(color=_hex_rgba("#94A3B8", 0.45)),
                         hovertemplate="Stima %{x}: %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Bar(x=x, y=act, name="Effettivo", marker=dict(color=[C["green"] if (a or 0) >= (e or 0) else C["red"] for a, e in zip(act, est)]),
                         text=[("" if not np.isfinite(s_) else f"{s_ * 100:+.1f}%") for s_ in sp], textposition="outside", cliponaxis=False,
                         textfont=dict(size=11, color=C["text"]), hovertemplate="Effettivo %{x}: %{y:.2f}<extra></extra>"))
    rm = {d: r for d, r in reacts}
    rx = [rm.get(d) for d in eh.index]
    if any(v is not None for v in rx):
        fig.add_trace(go.Scatter(x=x, y=[(v * 100 if v is not None else None) for v in rx], yaxis="y2", mode="markers",
                                 name="Reazione del prezzo", marker=dict(symbol="diamond", size=10, color=C["amber"],
                                                                         line=dict(color="#0A0F1A", width=1)),
                                 hovertemplate="Reazione %{x}: %{y:+.1f}%<extra></extra>"))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", ticksuffix="%", showgrid=False, zeroline=True,
                                      zerolinecolor=_hex_rgba(C["amber"], 0.4), tickfont=dict(color=C["amber"])))
    _layout(fig, 340, "Utili per azione: stima contro effettivo e reazione del prezzo", legend=True)
    fig.update_layout(barmode="group", bargap=0.3, legend=dict(orientation="h", yanchor="top", y=-0.12, x=0), margin_b=50)
    return fig


def chart_targets(info, price, sym):
    lo, mean, hi = (_f(info.get(k)) for k in ("targetLowPrice", "targetMeanPrice", "targetHighPrice"))
    med = _f(info.get("targetMedianPrice"))
    if not (lo and hi and mean and price):
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[0, 0], mode="lines", line=dict(color=_hex_rgba(C["accent"], 0.35), width=16),
                             hoverinfo="skip", showlegend=False))
    pts = [(lo, "Minimo", C["red"]), (mean, "Media", C["accent"]), (hi, "Massimo", C["green"])]
    if med and abs(med - mean) > (hi - lo) * 0.08:      # se coincide quasi con la media non la disegniamo (etichette sovrapposte)
        pts.append((med, "Mediana", "#7C9BFF"))
    for v, lab, col in pts:
        fig.add_trace(go.Scatter(x=[v], y=[0], mode="markers+text", marker=dict(size=13, color=col, line=dict(color="#0A0F1A", width=2)),
                                 text=[f"{lab}<br><b>{sym}{_it(v, 2)}</b><br>{(v / price - 1) * 100:+.0f}%"],
                                 textposition="bottom center", textfont=dict(size=11, color=C["text"]), showlegend=False,
                                 hovertemplate=f"{lab}: {sym}%{{x:,.2f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[price], y=[0], mode="markers+text", marker=dict(symbol="line-ns", size=34, color="#F8FAFC",
                                                                                line=dict(color="#F8FAFC", width=3)),
                             text=[f"Prezzo {sym}{_it(price, 2)}"], textposition="top center",
                             textfont=dict(size=11, color="#F8FAFC"), showlegend=False, hoverinfo="skip"))
    pad = (max(hi, price) - min(lo, price)) * 0.1
    fig.update_xaxes(range=[min(lo, price) - pad, max(hi, price) + pad], showgrid=False, showticklabels=False)
    fig.update_yaxes(range=[-1.6, 1], showticklabels=False, showgrid=False)
    _layout(fig, 220, "Target price degli analisti a 12 mesi")
    return fig


def chart_recs(rec):
    if rec is None or rec.empty or "strongBuy" not in rec.columns:
        return None
    rec = rec.head(4).iloc[::-1]
    lab = {"0m": "Questo mese", "-1m": "1 mese fa", "-2m": "2 mesi fa", "-3m": "3 mesi fa"}
    y = [lab.get(p, str(p)) for p in rec.get("period", rec.index)]
    fig = go.Figure()
    for k, name, col in (("strongBuy", "Strong buy", "#5E80F0"), ("buy", "Buy", "#7C9BFF"), ("hold", "Hold", "#E3A857"),
                         ("sell", "Sell", "#FF9F43"), ("strongSell", "Strong sell", "#6B7689")):
        if k in rec.columns:
            fig.add_trace(go.Bar(y=y, x=rec[k], name=name, orientation="h", marker=dict(color=col),
                                 text=rec[k], textposition="inside", insidetextanchor="middle",
                                 hovertemplate=f"{name}: %{{x}}<extra></extra>"))
    _layout(fig, 240, "Raccomandazioni degli analisti", legend=True)
    fig.update_layout(barmode="stack", legend=dict(orientation="h", yanchor="top", y=-0.15, x=0, traceorder="normal"), margin_b=50)
    return fig


# ══════════════════════════════════════════════════════════════════
#  PAGINA
# ══════════════════════════════════════════════════════════════════
def _h(t, sub=""):
    st.markdown(f"<div style='margin:22px 0 8px;font-size:0.95rem;font-weight:700;color:{C['text']}'>{t}"
                + (f"<span style='font-weight:400;font-size:0.78rem;color:{C['dim']}'> · {sub}</span>" if sub else "") + "</div>",
                unsafe_allow_html=True)


def render_street_tab(ticker, data):
    info0 = data.get("info") or {}
    sym = cur_symbol(info0.get("currency"))
    with st.spinner("Scarico stime, opzioni e posizionamento…"):
        D = load_street(ticker)
    info = D.get("info") or {}
    price = _f(info0.get("current_price")) or _f(info.get("currentPrice")) or _f(info.get("regularMarketPrice"))
    today = pd.Timestamp.today().normalize()

    # ── EVENTI ─────────────────────────────────────────────────
    _h("📅 Eventi in arrivo")
    cal = D.get("calendar") or {}
    earn = _next_earnings(cal)
    em = expected_move(D.get("opt"), price)
    reacts = earnings_reactions(data, D.get("earnings_history"))
    avg_react = float(np.mean([abs(r) for _, r in reacts])) if reacts else None
    exd, payd = _d(cal.get("Ex-Dividend Date")), _d(cal.get("Dividend Date"))
    cards = []
    if earn is not None:
        dd = (earn - today).days
        cards.append(_kpi("Prossima trimestrale", _date_it(earn), f"tra {dd} giorni" if dd >= 0 else "data passata, in attesa di aggiornamento",
                          C["accent"]))
    else:
        cards.append(_kpi("Prossima trimestrale", "—", "data non comunicata"))
    if em:
        cards.append(_kpi("Movimento atteso dalle opzioni", f"±{_pct(em['pct'], 1)}",
                          f"±{sym}{_it(em['straddle'], 2)} entro il {_date_it(em['expiry'])}"
                          + (" (include la trimestrale)" if em["around"] else ""), C["amber"]))
        if em["iv"]:
            cards.append(_kpi("Volatilità implicita ATM", _pct(em["iv"], 0), f"1σ a scadenza ±{_pct(em['iv'] * math.sqrt(em['days'] / 365), 1)}"))
    if avg_react is not None:
        cards.append(_kpi("Reazione media alle trimestrali", f"±{_pct(avg_react, 1)}", f"ultime {len(reacts)} · massima ±{_pct(max(abs(r) for _, r in reacts), 1)}"))
    if exd is not None:
        rate = _f(info.get("dividendRate")) or _f(info0.get("dividend_rate"))
        cards.append(_kpi("Stacco dividendo (ex-date)", _date_it(exd),
                          (f"tra {(exd - today).days} giorni · " if exd >= today else "ultimo · ")
                          + (f"{sym}{_it(rate / 4, 3)} a trimestre (stima)" if rate else ""), C["green"]))
    if payd is not None:
        cards.append(_kpi("Pagamento dividendo", _date_it(payd), ""))
    ea, ra = _f(cal.get("Earnings Average")), _f(cal.get("Revenue Average"))
    if ea:
        cards.append(_kpi("Attese per la trimestrale", f"EPS {_it(ea, 2)}", f"ricavi {_big(ra, sym)}" if ra else ""))
    st.markdown(f"<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:8px'>{''.join(cards)}</div>",
                unsafe_allow_html=True)
    if em and avg_react and em["around"]:
        ratio = em["pct"] / avg_react
        msg = ("Le opzioni prezzano un movimento più ampio del solito: il mercato si aspetta una trimestrale 'calda'." if ratio > 1.25 else
               "Le opzioni prezzano un movimento più piccolo del solito: se la trimestrale sorprende, la reazione potrebbe essere più forte del previsto."
               if ratio < 0.75 else "Le opzioni prezzano un movimento in linea con le reazioni passate.")
        st.caption(f"{msg} (atteso ±{_pct(em['pct'], 1)} contro ±{_pct(avg_react, 1)} medio storico)")

    # ── STIME E REVISIONI ──────────────────────────────────────
    et, er, ee = D.get("eps_trend"), D.get("eps_revisions"), D.get("earnings_estimate")
    if et is not None:
        _h("✏️ Stime e revisioni", "il motore più affidabile del prezzo nel breve è la direzione delle stime")
        rows = ""
        breadth = []
        for p in [p for p in PERIODS if p in et.index]:
            cur_ = _f(et.loc[p].get("current"))
            d30, d90 = _f(et.loc[p].get("30daysAgo")), _f(et.loc[p].get("90daysAgo"))
            ch30 = cur_ / d30 - 1 if cur_ and d30 else None
            ch90 = cur_ / d90 - 1 if cur_ and d90 else None
            up = _f(er.loc[p].get("upLast30days")) if er is not None and p in er.index else None
            dn = _f(er.loc[p].get("downLast30days")) if er is not None and p in er.index else None
            n = _f(ee.loc[p].get("numberOfAnalysts")) if ee is not None and p in ee.index else None
            lo = _f(ee.loc[p].get("low")) if ee is not None and p in ee.index else None
            hi = _f(ee.loc[p].get("high")) if ee is not None and p in ee.index else None
            gr = _f(ee.loc[p].get("growth")) if ee is not None and p in ee.index else None
            if up is not None and dn is not None and (up + dn) > 0:
                breadth.append((up - dn) / (up + dn))
            colr = lambda x: C["green"] if x and x > 0.005 else C["red"] if x and x < -0.005 else C["muted"]
            td = "padding:8px 10px;text-align:right;font-family:JetBrains Mono,monospace;font-size:0.82rem"
            rows += (f"<tr style='border-top:1px solid {C['border']}'><td style='padding:8px 10px;font-size:0.84rem;color:{C['text']}'>{PERIODS[p]}</td>"
                     f"<td style='{td};color:{C['text']};font-weight:700'>{_it(cur_, 2)}</td>"
                     f"<td style='{td};color:{C['dim']}'>{_it(lo, 2)} – {_it(hi, 2)}</td>"
                     f"<td style='{td};color:{colr(ch30)}'>{_pct(ch30, 1, True)}</td>"
                     f"<td style='{td};color:{colr(ch90)}'>{_pct(ch90, 1, True)}</td>"
                     f"<td style='{td}'><span style='color:{C['green']}'>▲ {int(up) if up is not None else '—'}</span> "
                     f"<span style='color:{C['red']}'>▼ {int(dn) if dn is not None else '—'}</span></td>"
                     f"<td style='{td};color:{C['muted']}'>{int(n) if n else '—'}</td>"
                     f"<td style='{td};color:{colr(gr)}'>{_pct(gr, 0, True)}</td></tr>")
        hd = "".join(f"<th style='padding:8px 10px;text-align:{'left' if i == 0 else 'right'};font-size:0.66rem;color:{C['dim']};"
                     f"text-transform:uppercase;letter-spacing:1px;white-space:nowrap'>{h}</th>"
                     for i, h in enumerate(["Periodo", "EPS stimato", "Forchetta", "Δ 30 gg", "Δ 90 gg", "Revisioni 30 gg", "Analisti", "Crescita a/a"]))
        c1, c2 = st.columns([1.55, 1])
        with c1:
            st.markdown(f"<div style='overflow-x:auto;background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:6px 8px'>"
                        f"<table style='width:100%;border-collapse:collapse'><thead><tr>{hd}</tr></thead><tbody>{rows}</tbody></table></div>",
                        unsafe_allow_html=True)
            if breadth:
                b = float(np.mean(breadth))
                col = C["green"] if b > 0.2 else C["red"] if b < -0.2 else C["amber"]
                txt = ("Gli analisti stanno alzando le stime: momentum degli utili positivo." if b > 0.2 else
                       "Gli analisti stanno tagliando le stime: momentum degli utili negativo." if b < -0.2 else "Revisioni miste: nessuna direzione chiara.")
                st.markdown(f"<div style='margin-top:8px;font-size:0.82rem;color:{C['muted']}'>Indice di revisione (alzate − abbassate) / totale: "
                            f"<b style='color:{col}'>{b * 100:+.0f}%</b> · {txt}</div>", unsafe_allow_html=True)
        with c2:
            st.plotly_chart(chart_trend(et), use_container_width=True, config={"displayModeBar": False})

    # ── SORPRESE ───────────────────────────────────────────────
    eh = D.get("earnings_history")
    if eh is not None and "epsActual" in eh.columns:
        _h("🎯 Sorprese sugli utili")
        c1, c2 = st.columns([1.6, 1])
        with c1:
            st.plotly_chart(chart_surprises(eh, reacts), use_container_width=True, config={"displayModeBar": False})
        with c2:
            est = pd.to_numeric(eh["epsEstimate"], errors="coerce")
            act = pd.to_numeric(eh["epsActual"], errors="coerce")
            ok = (act >= est).dropna()
            sp = pd.to_numeric(eh.get("surprisePercent"), errors="coerce").dropna()
            if len(sp) and sp.abs().max() > 3:
                sp = sp / 100
            pos = [r for _, r in reacts]
            items = [
                _kpi("Battute le stime", f"{int(ok.sum())} su {len(ok)}", "trimestrali con utile ≥ stima", C["green"] if ok.mean() >= 0.75 else C["text"]),
                _kpi("Sorpresa media", _pct(sp.mean(), 1, True) if len(sp) else "—", "di quanto ha superato le attese"),
                _kpi("Reazione media", _pct(np.mean(pos), 1, True) if pos else "—",
                     f"positiva {sum(1 for x in pos if x > 0)} volte su {len(pos)}" if pos else ""),
            ]
            st.markdown(f"<div style='display:grid;grid-template-columns:1fr;gap:8px'>{''.join(items)}</div>", unsafe_allow_html=True)
            if pos and ok.mean() >= 0.75 and np.mean(pos) < 0:
                st.caption("Batte quasi sempre le stime ma il prezzo scende lo stesso: il mercato si aspetta già la sorpresa ('whisper number').")

    # ── TARGET E RACCOMANDAZIONI ───────────────────────────────
    _h("🏦 Target price e raccomandazioni")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        f = chart_targets(info, price, sym)
        if f is not None:
            st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})
            n = _f(info.get("numberOfAnalystOpinions"))
            rm = _f(info.get("recommendationMean"))
            md = _f(info.get("targetMedianPrice"))
            st.caption((f"Target mediano {sym}{_it(md, 2)} · " if md else "") + f"{int(n) if n else '—'} analisti · giudizio medio "
                       + (f"{_it(rm, 2)} (1 = strong buy, 5 = strong sell)" if rm else (info.get("recommendationKey") or "—").replace("_", " ")))
        else:
            st.caption("Target degli analisti non disponibili.")
    with c2:
        f = chart_recs(D.get("recommendations"))
        if f is not None:
            st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})
    ud = D.get("upgrades_downgrades")
    if ud is not None and not ud.empty:
        u = ud.copy()
        try:
            u.index = pd.to_datetime(u.index).tz_localize(None) if getattr(pd.to_datetime(u.index), "tz", None) else pd.to_datetime(u.index)
        except Exception:
            pass
        u = u[u.index >= today - pd.Timedelta(days=120)].head(12)
        if not u.empty:
            act = {"up": ("▲ Upgrade", C["green"]), "down": ("▼ Downgrade", C["red"]), "main": ("● Confermato", C["muted"]),
                   "init": ("✚ Inizio copertura", C["accent"]), "reit": ("● Ribadito", C["muted"])}
            rows = ""
            for d, r in u.iterrows():
                a, col = act.get(str(r.get("Action", "")).lower(), (str(r.get("Action", "")), C["muted"]))
                pt = _f(r.get("currentPriceTarget"))
                rows += (f"<div style='display:grid;grid-template-columns:90px 1.4fr 1.2fr 1.4fr 0.8fr;gap:8px;padding:6px 4px;"
                         f"border-top:1px solid {C['border']};font-size:0.8rem'>"
                         f"<span style='color:{C['dim']}'>{d.strftime('%d/%m/%Y') if hasattr(d, 'strftime') else d}</span>"
                         f"<span style='color:{C['text']}'>{r.get('Firm', '')}</span><span style='color:{col}'>{a}</span>"
                         f"<span style='color:{C['muted']}'>{r.get('FromGrade', '') or '—'} → <b style='color:{C['text']}'>{r.get('ToGrade', '')}</b></span>"
                         f"<span style='color:{C['muted']};text-align:right'>{(sym + _it(pt, 0)) if pt else ''}</span></div>")
            st.markdown(f"<div style='background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:8px 12px'>"
                        f"{_lbl('Upgrade e downgrade degli ultimi 4 mesi')}{rows}</div>", unsafe_allow_html=True)

    # ── POSIZIONAMENTO ─────────────────────────────────────────
    _h("🧲 Posizionamento", "chi possiede il titolo e chi scommette contro")
    spf, sr = _f(info.get("shortPercentOfFloat")), _f(info.get("shortRatio"))
    ss, ssp = _f(info.get("sharesShort")), _f(info.get("sharesShortPriorMonth"))
    inst, ins = _f(info.get("heldPercentInstitutions")), _f(info.get("heldPercentInsiders"))
    items = [
        _kpi("Short interest / flottante", _pct(spf, 1), "quota di azioni vendute allo scoperto",
             C["red"] if spf and spf > 0.10 else C["amber"] if spf and spf > 0.05 else C["text"]),
        _kpi("Giorni per ricoprire", _it(sr, 1) if sr else "—", "short / volume medio giornaliero · >5 = rischio short squeeze",
             C["red"] if sr and sr > 5 else C["text"]),
        _kpi("Variazione short sul mese", _pct(ss / ssp - 1, 1, True) if ss and ssp else "—", "in calo = i ribassisti si ritirano",
             C["green"] if ss and ssp and ss < ssp else C["red"] if ss and ssp and ss > ssp * 1.05 else C["text"]),
        _kpi("Istituzionali", _pct(inst, 0), "fondi, ETF, banche"),
        _kpi("Insider", _pct(ins, 1), "management e consiglio"),
    ]
    st.markdown(f"<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:8px'>{''.join(items)}</div>",
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    ih = D.get("institutional_holders")
    with c1:
        if ih is not None:
            rows = ""
            for _, r in ih.head(10).iterrows():
                pc = _f(r.get("pctChange"))
                rows += (f"<div style='display:grid;grid-template-columns:2fr 0.8fr 0.8fr;gap:8px;padding:6px 4px;border-top:1px solid {C['border']};"
                         f"font-size:0.8rem'><span style='color:{C['text']}'>{r.get('Holder', '')}</span>"
                         f"<span style='color:{C['muted']};text-align:right;font-family:JetBrains Mono,monospace'>{_pct(_f(r.get('pctHeld')), 2)}</span>"
                         f"<span style='text-align:right;font-family:JetBrains Mono,monospace;color:{C['green'] if pc and pc > 0 else C['red'] if pc and pc < 0 else C['muted']}'>"
                         f"{_pct(pc, 1, True) if pc is not None else '—'}</span></div>")
            st.markdown(f"<div style='background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:8px 12px'>"
                        f"{_lbl('Primi azionisti istituzionali · quota · variazione ultimo trimestre')}{rows}</div>", unsafe_allow_html=True)
    tr = D.get("insider_transactions")
    with c2:
        if tr is not None:
            t = tr.copy()
            dcol = "Start Date" if "Start Date" in t.columns else None
            if dcol:
                t[dcol] = pd.to_datetime(t[dcol], errors="coerce")
                t = t[t[dcol] >= today - pd.Timedelta(days=183)]
            txt = t.get("Text", pd.Series("", index=t.index)).astype(str).str.lower() + " " + \
                t.get("Transaction", pd.Series("", index=t.index)).astype(str).str.lower()
            buy = txt.str.contains("purchase|buy|acquisto")
            sell = txt.str.contains("sale|sell|vendita")
            val = pd.to_numeric(t.get("Value"), errors="coerce").fillna(0)
            vb, vs = float(val[buy].sum()), float(val[sell].sum())
            col = C["green"] if vb > vs else C["red"] if vs > vb else C["muted"]
            rows = ""
            for i, r in t.head(8).iterrows():
                kind = "Acquisto" if buy.loc[i] else "Vendita" if sell.loc[i] else (str(r.get("Transaction") or "") or "Altro")
                kc = C["green"] if buy.loc[i] else C["red"] if sell.loc[i] else C["muted"]
                dt = r.get(dcol) if dcol else None
                rows += (f"<div style='display:grid;grid-template-columns:80px 1.6fr 0.9fr 0.9fr;gap:8px;padding:6px 4px;border-top:1px solid {C['border']};"
                         f"font-size:0.78rem'><span style='color:{C['dim']}'>{dt.strftime('%d/%m/%y') if isinstance(dt, pd.Timestamp) and not pd.isna(dt) else ''}</span>"
                         f"<span style='color:{C['text']}'>{str(r.get('Insider', '')).title()} <span style='color:{C['dim']}'>· {r.get('Position', '')}</span></span>"
                         f"<span style='color:{kc}'>{kind}</span>"
                         f"<span style='color:{C['muted']};text-align:right;font-family:JetBrains Mono,monospace'>{_big(_f(r.get('Value')), sym) if _f(r.get('Value')) else '—'}</span></div>")
            st.markdown(f"<div style='background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:8px 12px'>"
                        f"{_lbl('Insider · ultimi 6 mesi')}"
                        f"<div style='font-size:0.82rem;color:{C['muted']};margin-bottom:4px'>Acquisti {_big(vb, sym)} · vendite {_big(vs, sym)} · "
                        f"saldo <b style='color:{col}'>{_big(vb - vs, sym)}</b></div>{rows}</div>", unsafe_allow_html=True)
            st.caption("Le vendite degli insider sono spesso programmate (piani 10b5-1, tasse sulle stock option): pesano poco. "
                       "Gli acquisti con soldi propri, specie di più dirigenti insieme, sono il segnale che conta.")
