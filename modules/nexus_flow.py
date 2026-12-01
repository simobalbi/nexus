"""
NEXUS Flow — pagina NEXUS costruita su ciò che ha superato la ricerca (6 fasi, 2007-2026, S&P 500/400, Europa)
più gli strumenti dell'indicatore TradingView portati qui (assorbimento, puntino sul minimo, DNA, fine panico).

VERIFICATO nella ricerca 2026 (esame su dati mai visti):
  · TERMOMETRO DELLA PAURA: titoli sani in ritracciamento comprati con paura ≥ 3 hanno reso 2-3 punti in più a 3 mesi
    in tutti e 5 i campioni. NON indica il minimo: di solito si scende ancora.
  · ZONA CALIBRATA: dal segnale (−1 oscillazione dal massimo dei 3 mesi) la discesa successiva ha quantili stabili.
DALL'INDICATORE TRADINGVIEW (ricerca precedente, numeri dalla sua guida):
  · PUNTINO ARANCIONE: da solo non è più vicino al minimo di un giorno a caso; vale come informazione.
  · TRIANGOLO FINE PANICO: nei test dell'indicatore batteva il caso su zona del minimo e anticipo (6 test su 6).
"""
import glob
import io
import json
import math
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ── palette (coerente con NEXUS) ──
BG, PANEL, BORDER = "#070B14", "#0B1222", "#162038"
TXT, MUTED = "#E2E8F0", "#64748B"
CYAN, BLUE, VIOLET, GREEN, RED, AMBER, ORANGE = "#6384FF", "#3B82F6", "#9DB2FF", "#7C9BFF", "#8C96A8", "#E3A857", "#FF9F43"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WATCH = os.path.join(ROOT, "data", "nexus_flow_watchlist.json")

# ── soglie congelate (sviluppo 2007-2014, S&P 500) ──
TH = dict(vix5=0.243, vixma=0.272, spx5=-0.037, ampiezza=0.316, stoc=0.048, dmin20=-0.134)
# ── quantili della discesa EXTRA dopo il segnale, in oscillazioni mensili (fase 4, validazione 2015-2018) ──
ZQ = {"D": {20: 0.26, 50: 0.95, 80: 2.79, 90: 3.82}, "W": {20: 0.36, 50: 1.15, 80: 3.04, 90: 4.07}}
PAR = {"D": dict(sd=504, sdmin=252, k=21, pk=63, ma=200, ma_up=21, mom=252, ep=126),
       "W": dict(sd=101, sdmin=50, k=21 / 5, pk=13, ma=40, ma_up=4, mom=52, ep=26)}
EXAM = pd.DataFrame([
    ("tutti i ritracciamenti sani", "39,2%", "+5,3%", "−0,95"),
    ("punteggio ≥ 2", "40,4%", "+8,7%", "−0,97"),
    ("punteggio ≥ 3", "37,7%", "+8,2%", "−1,20"),
    ("punteggio ≥ 4", "34,5%", "+7,7%", "−1,38"),
    ("punteggio ≥ 5", "29,3%", "+8,0%", "−1,89"),
], columns=["situazione", "zona riuscita", "rendimento medio a 3 mesi", "discesa mediana ancora (osc.)"])
FIVE = pd.DataFrame([
    ("S&P 500 2007-14 (sviluppo)", "+5,0%", "+3,2%"), ("S&P 500 2015-18 (validazione)", "+6,1%", "+3,2%"),
    ("S&P 500 2019-oggi ★", "+8,2%", "+5,3%"), ("S&P 400 ★", "+6,6%", "+3,7%"), ("Europa ★", "+5,5%", "+2,7%"),
], columns=["campione", "con paura ≥ 3", "tutti i ritracciamenti"])
DEFAULT = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "JPM", "V", "MA", "UNH", "LLY", "XOM", "WMT",
           "PG", "JNJ", "HD", "COST", "MU", "AMD", "ORCL", "CRM", "ADBE", "NFLX", "KO", "PEP", "MCD", "CAT", "GE", "UNP",
           "BAC", "GS", "MS", "NKE", "DIS", "INTC", "QCOM", "TXN"]


# ════════════════════════════ dati ════════════════════════════
def _universe():
    for p in glob.glob(os.path.join(ROOT, "ricerca", "**", "prezzi_*.pkl"), recursive=True):
        try:
            d = pickle.load(open(p, "rb"))
            sp = d.get("sp") if isinstance(d, dict) else None
            if sp:
                return sorted(set(sp))
        except Exception:
            pass
    return DEFAULT


def _portfolio():
    try:
        from config.settings import MY_PORTFOLIO
        if isinstance(MY_PORTFOLIO, dict):
            return [str(k).upper() for k in MY_PORTFOLIO]
        return [str(x[0] if isinstance(x, (list, tuple)) else x).upper() for x in MY_PORTFOLIO]
    except Exception:
        return []


def _watch_load():
    try:
        return json.load(open(WATCH))
    except Exception:
        return []


def _watch_save(lst):
    os.makedirs(os.path.dirname(WATCH), exist_ok=True)
    json.dump(sorted(set(lst)), open(WATCH, "w"))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _download(tickers, period="3y"):
    import yfinance as yf
    out = {}
    raw = yf.download(list(tickers), period=period, auto_adjust=True, group_by="ticker", threads=True, progress=False)
    for t in tickers:
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(df) > 260:
                df.index = pd.DatetimeIndex(df.index).tz_localize(None)
                out[t] = df
        except Exception:
            pass
    return out


def weekly(d):
    return d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])


# ════════════════════════════ calcoli (identici alla ricerca) ════════════════════════════
def stock_state(d, tf="D"):
    p = PAR[tf]
    c, h, l = d["Close"], d["High"], d["Low"]
    lr = np.log(c).diff()
    sd = lr.rolling(p["sd"], min_periods=p["sdmin"]).std()
    sm = sd * math.sqrt(p["k"])
    peak = h.rolling(p["pk"], min_periods=1).max()
    dd = (np.log(c) - np.log(peak)) / sm
    ma = c.rolling(p["ma"]).mean()
    mom12 = c / c.shift(p["mom"]) - 1
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    stoc = (c - lo14) / (hi14 - lo14).replace(0, np.nan)
    pmin20 = l.shift(1).rolling(20, min_periods=1).min()
    dmin20 = (np.log(c) - np.log(pmin20)) / sd
    sano = (ma > ma.shift(p["ma_up"])) & (mom12 > 0)
    S = pd.DataFrame(dict(c=c, h=h, l=l, sd=sd, sm=sm, dd=dd, peak=peak, ma=ma, mom12=mom12, stoc=stoc, dmin20=dmin20, sano=sano))
    cross = (S["dd"] <= -1) & (S["dd"].shift(1) > -1)
    S["cross"] = cross
    S["trig_c"] = S["c"].where(cross).ffill()
    S["trig_sm"] = S["sm"].where(cross).ffill()
    S["trig_d"] = pd.Series(S.index.where(cross), index=S.index).ffill()
    return S


def market_state(spx, vix, vix3m, breadth):
    M = pd.DataFrame(index=spx.index)
    v = vix.reindex(M.index).ffill()
    M["vix"] = v
    M["vix5"] = v / v.shift(5) - 1
    M["vixma"] = v / v.rolling(20).mean() - 1
    M["spx5"] = spx["Close"].pct_change(5)
    M["rov"] = (v > vix3m.reindex(M.index).ffill()).astype(float) if vix3m is not None else np.nan
    M["ampiezza"] = breadth.reindex(M.index)
    M["f1"] = (M["vix5"] >= TH["vix5"]).astype(int)
    M["f2"] = (M["vixma"] >= TH["vixma"]).astype(int)
    M["f3"] = (M["spx5"] <= TH["spx5"]).astype(int)
    M["f4"] = (M["rov"] == 1).astype(int)
    M["f5"] = (M["ampiezza"] <= TH["ampiezza"]).astype(int)
    M["paura"] = M[["f1", "f2", "f3", "f4", "f5"]].sum(axis=1)
    M["paura4"] = M[["f1", "f2", "f3", "f4"]].sum(axis=1)
    M["spx"] = spx["Close"]
    M["spx_dd"] = 1 - spx["Close"] / spx["High"].rolling(63, min_periods=1).max()
    M["vix_pr"] = v.rolling(252, min_periods=126).rank(pct=True) * 100
    return M


def zone_levels(trig_c, trig_sm, tf="D"):
    return {q: trig_c * math.exp(-z * trig_sm) for q, z in ZQ[tf].items()}


def zone_band(price, Z):
    if price > Z[20]:
        return 0
    if price > Z[50]:
        return 1
    if price > Z[80]:
        return 2
    if price > Z[90]:
        return 3
    return 4


BANDS = [("sopra la zona", MUTED), ("inizio zona (20-50%)", CYAN), ("cuore della zona (50-80%)", BLUE),
         ("zona profonda (80-90%)", VIOLET), ("oltre la zona (<10% dei casi)", RED)]


# ════════════════════════════ strumenti dell'indicatore TradingView (portati 1:1, flusso stimato giornaliero) ════════
def _normc(x, n):
    m = x.ewm(span=n, adjust=False).mean()
    s = x.rolling(n).std()
    return (x - m) / s.replace(0, np.nan)


def flow_signals(d, M=None):
    """Barrette CVD (TFlab), oscillatore di assorbimento (colicoid, con il flusso stimato dalla candela giornaliera),
    puntino 'sul minimo', DNA del minimo e triangolo FINE PANICO, con le stesse regole e soglie dell'indicatore."""
    o, h, l, c, v = d["Open"], d["High"], d["Low"], d["Close"], d["Volume"]
    rng = (h - l)
    buy = np.where(rng > 0, v * (c - l) / rng, 0.0)
    sell = np.where(rng > 0, v * (h - c) / rng, 0.0)
    flow = pd.Series(buy - sell, index=d.index)
    hist = flow.rolling(21).sum()
    histZ = hist / hist.rolling(100).std()
    osc = (_normc(flow.ewm(span=14, adjust=False).mean(), 14) - _normc(c.ewm(span=14, adjust=False).mean(), 14)) * (v / v.ewm(span=50, adjust=False).mean())
    oscSd = osc.rolling(50).std()
    sig = (c / c.shift() - 1).rolling(504, min_periods=252).std()
    pull = (1 - c / h.rolling(63).max()) >= sig * math.sqrt(21)
    tol = 0.10 * oscSd.fillna(0)
    o1 = osc.shift().fillna(0)
    condA = (osc < 0) & (osc >= o1 - tol)
    condB = ((o1 < 0) & (osc > o1)) | (osc >= 0)
    absC = (hist < 0) & (condA | condB)
    pL20 = l.rolling(20).min().shift()
    clv = ((c - l) / rng.replace(0, np.nan)).fillna(0.5)
    sigD = pull & (l < pL20) & (c > pL20) & (clv >= 0.5) & absC
    # ritorno sul minimo con assorbimento PIÙ FORTE (senza nuovo minimo): volume alto e oscillatore al minimo delle ultime 10 candele
    atr14 = rng.rolling(14).mean()
    v50 = v.rolling(50).mean()
    retest = pull & absC & ((l - pL20).abs() <= 0.35 * atr14) & (clv >= 0.5) & (v >= 1.3 * v50) & (osc <= osc.rolling(10).min() + 1e-12)
    dot = np.zeros(len(d), bool)
    lastD, lastL, lastO, lastV = -1000, np.nan, np.nan, np.nan
    sD, rT, lv, ov, vv, sdv = sigD.values, retest.values, l.values, osc.values, v.values, oscSd.fillna(0).values
    for i in range(len(d)):
        if not (sD[i] or rT[i]):
            continue
        cool = i - lastD < 10
        stronger = (not np.isnan(lastO) and ov[i] < lastO - 0.5 * sdv[i]) or (not np.isnan(lastV) and vv[i] > 1.3 * lastV)
        if not cool or np.isnan(lastL) or lv[i] < lastL or stronger:
            dot[i] = True; lastD, lastL, lastO, lastV = i, lv[i], ov[i], vv[i]
    # puntino CLASSICO dell'indicatore: qualsiasi assorbimento nel calo (barrette rosse + oscillatore che sale o si stabilizza),
    # uno per assorbimento; nuovo puntino dopo 5 candele senza assorbimento o con un minimo nettamente più basso (2 movimenti tipici)
    absorb = (pull & absC).values
    classic = np.zeros(len(d), bool)
    armed, off, dLow = True, 0, np.nan
    pv_, sgv = pull.values, sig.values
    for i in range(len(d)):
        if not pv_[i]:
            armed, dLow = True, np.nan
        if absorb[i]:
            off = 0
            newLow = not np.isnan(dLow) and not np.isnan(sgv[i]) and lv[i] < dLow * (1 - 2 * sgv[i])
            if armed or newLow:
                classic[i] = True; armed = False; dLow = lv[i]
        else:
            off += 1
            if off >= 5:
                armed = True
    out = pd.DataFrame(dict(hist=histZ * oscSd.fillna(1) * 1.6, osc=osc, dot=dot, classico=classic, pull=pull), index=d.index)
    if M is not None:
        spx = M["spx"].reindex(d.index).ffill()
        rD, sD_ = c.pct_change(), spx.pct_change()
        beta = rD.rolling(252).corr(sD_) * rD.rolling(252).std() / sD_.rolling(252).std()
        r10, s10 = c / c.shift(10) - 1, spx / spx.shift(10) - 1
        msh = (beta * s10 / r10).where(r10 < 0)
        atrR = rng.rolling(5).mean() / rng.rolling(50).mean()
        v50 = v.rolling(50).mean()
        dna = ((msh >= 0.31).astype(int) + (M["vix_pr"].reindex(d.index).ffill() >= 86.9).astype(int) + (atrR >= 1.15).astype(int)
               + (v / v50 >= 0.961).astype(int) + (M["spx_dd"].reindex(d.index).ffill() >= 0.025).astype(int) + (v.rolling(5).max() / v50 >= 1.31).astype(int))
        vix = M["vix"].reindex(d.index).ffill()
        panRec = (dna >= 4).astype(int).rolling(10).max() >= 1
        fpC = (pull & panRec & (vix <= 0.90 * vix.rolling(5).max()) & (c > h.shift())).values
        fp = np.zeros(len(d), bool)
        armed, fpLow = True, np.nan
        pv, sg = pull.values, sig.values
        for i in range(len(d)):
            if not pv[i]:
                armed, fpLow = True, np.nan
            if fpC[i] and (armed or (not np.isnan(fpLow) and not np.isnan(sg[i]) and lv[i] < fpLow * (1 - 2 * sg[i]))):
                fp[i] = True; armed = False; fpLow = lv[i]
        out["dna"], out["fp"] = dna, fp
        pa = M["paura4"].reindex(d.index).ffill().fillna(0) if "paura4" in M else pd.Series(0, index=d.index)
        ctx = (pa.rolling(5, min_periods=1).max() >= 2) | (dna.rolling(10, min_periods=1).max() >= 4)
        out["forte"] = (out["dot"] & ctx.values) | out["fp"]
        out["incerto"] = (out["dot"] | out["classico"]) & ~out["forte"]
    else:
        out["forte"] = False
        out["incerto"] = out["dot"] | out["classico"]
    return out


# ════════════════════════════ storico dei ritracciamenti del titolo ════════════════════════════
def past_episodes(S, tf="D"):
    """Per ogni ritracciamento passato: zona disegnata il giorno del segnale e dove è caduto davvero il minimo."""
    ep = PAR[tf]["ep"]
    idx = np.where(S["cross"].values)[0]
    rows = []
    C, L, P = S["c"].values, S["l"].values, S["peak"].values
    for i in idx:
        if np.isnan(S["sm"].values[i]) or i + 2 >= len(S):
            continue
        end = min(i + ep, len(S) - 1)
        for k in range(i + 1, end + 1):
            if C[k] >= P[i]:
                end = k; break
        j = i + int(np.nanargmin(L[i:end + 1]))
        Z = zone_levels(C[i], S["sm"].values[i], tf)
        done = end < len(S) - 1 or (end - i) >= ep
        rows.append(dict(segnale=S.index[i], prezzo=C[i], minimo=L[j], data_min=S.index[j], fascia=zone_band(L[j], Z), concluso=done,
                         sano=bool(S["sano"].values[i]), z20=Z[20], z50=Z[50], z80=Z[80], z90=Z[90]))
    return pd.DataFrame(rows)


# ════════════════════════════ grafica ════════════════════════════
def _card(title, value, sub="", color=CYAN):
    try:
        from modules.spiegazioni_extra import CARTE
        if title in CARTE:
            import html as _h
            import streamlit.components.v1 as _cmp
            from modules.nexus_formula import flip_html, _md_html, _split_title
            tex, tip = CARTE[title]
            t2, body = _split_title(tip)
            front = (f"<div class='lab'>{title}</div><div class='val' style='color:{color};font-size:20px'>{value}</div>"
                     + (f"<div class='sub'>{sub}</div>" if sub else ""))
            _cmp.html(flip_html(front, t2 or title, _md_html(body), tex), height=128)
            return
    except Exception:
        pass
    st.markdown(f"""<div style="background:{PANEL};border:1px solid {BORDER};border-radius:12px;padding:14px 16px;height:100%">
    <div style="font-size:.68rem;color:{MUTED};text-transform:uppercase;letter-spacing:1.2px">{title}</div>
    <div style="font-size:1.45rem;font-weight:700;color:{color};margin-top:4px">{value}</div>
    <div style="font-size:.78rem;color:{TXT};opacity:.75;margin-top:2px">{sub}</div></div>""", unsafe_allow_html=True)


def _chip(label, on, val):
    col = AMBER if on else BORDER
    fg = "#070B14" if on else MUTED
    return (f'<span style="display:inline-block;margin:3px 6px 3px 0;padding:5px 11px;border-radius:999px;'
            f'background:{col};color:{fg};font-size:.78rem;font-weight:600">{"● " if on else "○ "}{label} · {val}</span>')


def _section(txt):
    st.markdown(f"<div style='font-size:.72rem;color:{MUTED};text-transform:uppercase;letter-spacing:1.4px;margin:20px 0 6px'>{txt}</div>", unsafe_allow_html=True)


def fear_gauge(n):
    cols = ["#131B2C", "#243049", AMBER, "#FF9F43", RED, "#7A8599"]
    segs = "".join(f'<div style="flex:1;height:14px;margin-right:4px;border-radius:4px;background:{cols[i] if 0 < i <= n else "#131B2C"}"></div>' for i in range(1, 6))
    lab = ["calma", "lieve", "paura", "paura forte", "panico", "panico estremo"][n]
    return f'<div style="display:flex;align-items:center;gap:10px"><div style="display:flex;flex:1">{segs}</div><div style="color:{TXT};font-weight:700;min-width:120px">{n}/5 · {lab}</div></div>'


FONT = "Inter, -apple-system, Segoe UI, Helvetica Neue, Arial, sans-serif"
GRID = "rgba(148,163,184,0.07)"
PALETTES = {   # nome: (rialzo, ribasso, rialzo vuoto?, colore assorbimento)
    "Grafite e champagne": ("#D8C3A0", "#3B4454", False, "#7FD1E8"),
    "Petrolio e sabbia": ("#E6D8BC", "#1E7480", False, "#FF9F43"),
    "Istituzionale (vuote/piene)": ("#E5E9F0", "#6B7689", True, "#FF9F43"),
    "Notte e ghiaccio": ("#D9E2EC", "#4C6B92", False, "#FF9F43"),
}
UP, DOWN, HOLLOW, ABS = PALETTES["Istituzionale (vuote/piene)"]


def set_palette(name):
    global UP, DOWN, HOLLOW, ABS
    UP, DOWN, HOLLOW, ABS = PALETTES.get(name, PALETTES["Grafite e champagne"])
ZONE = "99,132,255"                         # una sola famiglia di colore per la zona (indaco)


def _rgba(hexc, a):
    h = hexc.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def _base(fig, h, rows=1):
    fig.update_layout(height=h, paper_bgcolor=BG, plot_bgcolor=BG, showlegend=False, hovermode="x unified",
                      font=dict(family=FONT, color="#94A3B8", size=11), margin=dict(l=52, r=118, t=40, b=28),
                      hoverlabel=dict(bgcolor=PANEL, bordercolor=BORDER, font=dict(family=FONT, color=TXT, size=11)))
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False, ticks="", tickfont=dict(size=10, color=MUTED),
                     showspikes=True, spikemode="across", spikecolor="rgba(148,163,184,.35)", spikethickness=1, spikedash="solid",
                     rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, showline=False, ticks="", side="left", automargin=True,
                     tickfont=dict(size=10, color=MUTED))
    return fig


def _tag(fig, y, text, color, row=1, filled=False):
    fig.add_annotation(xref="paper", x=1.0, y=y, yref="y" if row == 1 else f"y{row}", text=text, showarrow=False, xanchor="left", xshift=4,
                       font=dict(family=FONT, size=10, color=BG if filled else color),
                       bgcolor=color if filled else "rgba(0,0,0,0)", bordercolor=color, borderwidth=1, borderpad=3)


def fear_history(M, dots=False, bands=True):
    m = M.dropna(subset=["spx"]).iloc[-504:]
    fig = go.Figure()
    # paura come fasce verticali tenui dietro la linea: si vede il "quando", senza coriandoli
    hot = (m["paura"] >= 2).astype(int)
    grp = (hot.diff() != 0).cumsum()
    for _, g in (m[hot == 1].groupby(grp[hot == 1]) if bands else []):
        lvl = int(g["paura"].max())
        op = {2: .10, 3: .17, 4: .25, 5: .32}.get(lvl, .1)
        fig.add_vrect(x0=g.index[0] - pd.Timedelta(hours=12), x1=g.index[-1] + pd.Timedelta(hours=12), fillcolor=f"rgba(227,168,87,{op})", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=m.index, y=m["spx"], mode="lines", line=dict(color="#CBD5E1", width=1.3), name="S&P 500",
                             customdata=m["paura"], hovertemplate="%{y:,.0f} · paura %{customdata}/5<extra></extra>"))
    if dots:
        for k, a in ((2, .55), (3, .75), (4, .9), (5, 1.0)):
            g = m[m["paura"] == k]
            if len(g):
                fig.add_trace(go.Scatter(x=g.index, y=g["spx"], mode="markers", hoverinfo="skip",
                                         marker=dict(size=4 + 2 * k, color=f"rgba(255,159,67,{a})", line=dict(color=BG, width=1))))
    _base(fig, 260)
    fig.update_layout(margin=dict(l=52, r=20, t=34, b=28),
                      title=dict(text="S&P 500 · ultimi 2 anni · periodi di paura (più intenso o più grande = più paura)", x=0.005, y=0.97, font=dict(size=12, color=TXT)))
    return fig


def detail_chart(t, d, S, tf, F=None, show=None, bars=None):
    """Un solo asse orizzontale per prezzo e pannello: la linea verticale del cursore attraversa tutto il grafico."""
    show = show or {}
    bars = bars or (260 if tf == "D" else 156)
    x = d.iloc[-bars:]
    s = S.loc[x.index]
    last = S.iloc[-1]
    panel = F is not None and show.get("pannello")
    yP, yF = ("y", "y2")
    fig = go.Figure()
    add = lambda tr, pan=False: fig.add_trace(tr.update(xaxis="x", yaxis=yF if pan else yP))
    Z = None
    if last["dd"] <= -1 and not pd.isna(last["trig_c"]):
        Z = zone_levels(last["trig_c"], last["trig_sm"], tf)
        start = pd.Timestamp(last["trig_d"])
        fut = pd.bdate_range(x.index[-1] + pd.Timedelta(days=1), periods=40) if tf == "D" else pd.date_range(x.index[-1] + pd.Timedelta(days=7), periods=10, freq="W-FRI")
        xs = list(x.index[x.index >= start]) + list(fut)
        for (hi, lo), op in (((Z[20], Z[90]), .07), ((Z[20], Z[80]), .08), ((Z[50], Z[80]), .10)):
            add(go.Scatter(x=xs + xs[::-1], y=[hi] * len(xs) + [lo] * len(xs), fill="toself", mode="none", fillcolor=f"rgba({ZONE},{op})", hoverinfo="skip"))
        add(go.Scatter(x=[xs[0], xs[-1]], y=[Z[50], Z[50]], mode="lines", line=dict(color=f"rgba({ZONE},.75)", width=1), hoverinfo="skip"))
        for q in (20, 80, 90):
            add(go.Scatter(x=[xs[0], xs[-1]], y=[Z[q], Z[q]], mode="lines", line=dict(color=f"rgba({ZONE},.35)", width=0.8, dash="dot"), hoverinfo="skip"))
        fig.add_shape(type="line", xref="x", yref="paper", x0=start, x1=start, y0=0, y1=1, line=dict(color="rgba(148,163,184,.30)", width=1, dash="dot"))
        fig.add_annotation(x=start, y=1, yref="paper", text="inizio ritracciamento", showarrow=False, xanchor="left", yanchor="top", xshift=4, font=dict(size=10, color=MUTED))
    add(go.Scatter(x=s.index, y=s["ma"], mode="lines", line=dict(color="rgba(203,213,225,.45)", width=1), hovertemplate="media lunga %{y:.2f}<extra></extra>"))
    add(go.Candlestick(x=x.index, open=x["Open"], high=x["High"], low=x["Low"], close=x["Close"], name=t,
                       increasing=dict(line=dict(color=UP, width=1), fillcolor=BG if HOLLOW else UP), decreasing=dict(line=dict(color=DOWN, width=1), fillcolor=DOWN), whiskerwidth=0))
    if F is not None and show.get("assorbimenti"):
        f = F.loc[F.index.isin(x.index)]
        atr = (x["High"] - x["Low"]).rolling(14).mean().reindex(f.index).bfill()
        for col, lab, size, fill in (("incerto", "assorbimento incerto", 7, False), ("forte", "assorbimento forte (con paura di mercato)", 9, True)):
            if col in f:
                p = f[f[col]]
                if len(p):
                    add(go.Scatter(x=p.index, y=x.loc[p.index, "Low"] - 0.55 * atr.loc[p.index], mode="markers", name=lab,
                                   marker=dict(symbol="circle" if fill else "circle-open", size=size, color=ABS if fill else "#9AA6B8",
                                               line=dict(color=BG if fill else "#9AA6B8", width=1.4 if fill else 1.6)),
                                   hovertemplate=f"{lab} · %{{x|%d/%m/%Y}}<extra></extra>"))
    lc = float(x["Close"].iloc[-1])
    _tag(fig, lc, f"{lc:.2f}", UP if x["Close"].iloc[-1] >= x["Close"].iloc[-2] else DOWN, filled=True)
    if Z:
        for q, lab, a in ((20, "20%", .55), (50, "mediana", .95), (80, "80%", .55), (90, "90%", .4)):
            _tag(fig, Z[q], f"{lab} {Z[q]:.2f}", f"rgba({ZONE},{a})")
    if panel:
        f = F.loc[F.index.isin(x.index)]
        add(go.Bar(x=f.index, y=f["hist"], marker=dict(color=np.where(f["hist"] >= 0, _rgba(UP, .30), _rgba(DOWN, .65)), line=dict(width=0)), hoverinfo="skip"), True)
        add(go.Scatter(x=f.index, y=f["osc"].clip(upper=0), fill="tozeroy", mode="none", fillcolor=_rgba(ABS, .16), hoverinfo="skip"), True)
        add(go.Scatter(x=f.index, y=f["osc"], mode="lines", line=dict(color="rgba(226,232,240,.8)", width=1), hovertemplate="assorbimento %{y:.2f}<extra></extra>"), True)
        for col, fill in (("incerto", False), ("forte", True)):
            if col in f:
                p = f[f[col]]
                add(go.Scatter(x=p.index, y=p["osc"], mode="markers", hoverinfo="skip",
                               marker=dict(symbol="circle" if fill else "circle-open", size=6, color=ABS if fill else "#9AA6B8", line=dict(color=BG if fill else "#9AA6B8", width=1.2))), True)
        fig.add_annotation(xref="paper", yref="paper", x=0, y=0.235, text="FLUSSO E ASSORBIMENTO · area colorata = venditori assorbiti",
                           showarrow=False, xanchor="left", yanchor="top", font=dict(size=9.5, color=MUTED))
    _base(fig, 640 if panel else 540)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x",
                      title=dict(text=f"<b>{t}</b>  <span style='color:{MUTED}'>· {'giornaliero' if tf == 'D' else 'settimanale'} · zona calibrata del minimo</span>",
                                 x=0.005, y=0.985, font=dict(size=14, color=TXT)),
                      yaxis=dict(domain=[0.28, 1.0] if panel else [0, 1]),
                      yaxis2=dict(domain=[0.0, 0.22], showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor="rgba(148,163,184,.18)", side="left",
                                  tickfont=dict(size=9, color=MUTED), visible=bool(panel)))
    fig.update_xaxes(spikemode="across", spikesnap="cursor")
    if panel:
        fig.update_layout(xaxis=dict(anchor="y2"))
    if tf == "W":
        fig.update_xaxes(rangebreaks=[])
    return fig


def history_chart(E, t):
    Ec = E[E["concluso"]]
    cnt = Ec["fascia"].value_counts().reindex(range(5), fill_value=0)
    real = (cnt / max(1, len(Ec)) * 100).values
    exp = np.array([20, 30, 30, 10, 10])
    labs = ["sopra la zona", "20–50%", "50–80%", "80–90%", "oltre 90%"]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labs, x=exp, orientation="h", marker=dict(color="rgba(148,163,184,.18)", line=dict(width=0)), width=0.62,
                         hovertemplate="atteso %{x}%<extra></extra>"))
    fig.add_trace(go.Bar(y=labs, x=real, orientation="h", marker=dict(color=f"rgba({ZONE},.85)", line=dict(width=0)), width=0.32,
                         text=[f"{v:.0f}%  ({n})" for v, n in zip(real, cnt.values)], textposition="outside", textfont=dict(size=10, color=TXT),
                         hovertemplate="%{x:.0f}% dei casi<extra></extra>"))
    _base(fig, 240)
    fig.update_layout(barmode="overlay", margin=dict(l=110, r=40, t=34, b=28),
                      title=dict(text=f"Dove è caduto davvero il minimo · {t} · {len(Ec)} ritracciamenti in 10 anni  <span style='color:{MUTED}'>(barra grigia = atteso)</span>",
                                 x=0.005, y=0.96, font=dict(size=12, color=TXT)))
    fig.update_yaxes(side="left", showgrid=False, autorange="reversed", tickfont=dict(size=10.5, color="#CBD5E1"))
    fig.update_xaxes(showgrid=True, gridcolor=GRID, ticksuffix="%", rangebreaks=[], showspikes=False)
    return fig



# ════════════════════════════ universi, settori, valutazione, prova storica, diario ════════════════════════════
ETF_LIST = ["SPY", "QQQ", "IWM", "MDY", "DIA", "RSP", "VTI", "EFA", "VGK", "EWJ", "EEM", "EWG", "EWQ", "EWI", "EWU", "EWL", "INDA", "FXI",
            "XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC", "SMH", "SOXX", "IBB", "ITA", "KRE", "XHB", "MTUM", "QUAL", "USMV"]
SECTORS = {"XLK": "Tecnologia", "XLC": "Comunicazione", "XLY": "Consumi ciclici", "XLP": "Consumi difensivi", "XLV": "Salute", "XLF": "Finanza",
           "XLI": "Industria", "XLB": "Materiali", "XLE": "Energia", "XLU": "Utility", "XLRE": "Immobiliare"}
DIARY = os.path.join(ROOT, "data", "nexus_flow_diario.json")


def universe_named(name):
    if name == "S&P 500":
        return _universe()
    if name == "Tutti":
        return sorted(set(_universe()) | set(universe_named("S&P 400")) | set(universe_named("Europa")))
    if name == "ETF":
        return ETF_LIST
    key = {"S&P 400": "sp400", "Europa": "europa"}[name]
    for p in glob.glob(os.path.join(ROOT, "ricerca", "**", f"allarga_{key}.pkl"), recursive=True):
        try:
            d = pickle.load(open(p, "rb"))
            return sorted(k for k, v in d.items() if isinstance(v, pd.DataFrame) and not str(k).startswith("^"))
        except Exception:
            pass
    return []


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def valuation_one(t):
    try:
        from modules.portfolio_forward import analyze_one
        r = analyze_one(t)
    except Exception:
        return dict(kind="errore")
    out = dict(kind=r.get("kind"), score=r.get("score"))
    if r.get("kind") == "dcf" and r.get("price"):
        out.update(fv=r["fv_med"], sconto=r["fv_med"] / r["price"] - 1, prob=r.get("prob_under"))
    return out


def ticker_backtest(dD, M10):
    """Prova storica sul titolo: compro al segnale (inizio ritracciamento di un titolo sano), tengo 3 mesi, poi liquidità.
    Tasse 26% sui guadagni di ogni operazione (le perdite non compensano: prudente). Confronto con comprare e tenere."""
    S = stock_state(dD, "D")
    C = S["c"].values
    n, H = len(C), 63
    pa = M10["paura4"].reindex(S.index).fillna(0).values if M10 is not None else np.zeros(n)
    sig = (S["cross"] & S["sano"]).values
    res = {}
    for lab, cond in (("ai segnali", sig), ("ai segnali con paura ≥ 2", sig & (pa >= 2))):
        eq = np.ones(n); cash, i, trades, days = 1.0, 0, [], 0
        while i < n:
            if cond[i] and i + 1 < n:
                j = min(i + H, n - 1)
                path = C[i:j + 1] / C[i]
                eq[i:j + 1] = cash * path
                g = path[-1] - 1
                cash *= 1 + (g * (1 - 0.26) if g > 0 else g) - 0.002
                trades.append(g); days += j - i
                eq[j] = cash
                i = j + 1
                continue
            eq[i] = cash
            i += 1
        res[lab] = dict(eq=pd.Series(eq, index=S.index), n=len(trades), pos=np.mean([x > 0 for x in trades]) if trades else np.nan,
                        avg=np.mean(trades) if trades else np.nan, tot=cash - 1, inv=days / n)
    bh = C / C[0]
    g = bh[-1] - 1
    res["compra e tieni"] = dict(eq=pd.Series(bh, index=S.index), n=1, pos=np.nan, avg=np.nan, tot=g * (1 - 0.26) if g > 0 else g, inv=1.0)
    r3 = pd.Series(C).shift(-H) / pd.Series(C) - 1
    base = float(r3[S["sano"].values].mean())
    yrs = (S.index[-1] - S.index[0]).days / 365.25
    for k, v in res.items():
        e = v["eq"]
        v["cagr"] = (1 + v["tot"]) ** (1 / yrs) - 1 if yrs > 0 and v["tot"] > -1 else np.nan
        v["maxdd"] = float((e / e.cummax() - 1).min())
    return res, base


def backtest_chart(res, t):
    fig = go.Figure()
    sty = {"compra e tieni": ("rgba(203,213,225,.55)", 1.2), "ai segnali": (f"rgba({ZONE},.95)", 1.6), "ai segnali con paura ≥ 2": ("rgba(255,159,67,.9)", 1.4)}
    for k, v in res.items():
        col, w = sty[k]
        fig.add_trace(go.Scatter(x=v["eq"].index, y=v["eq"].values * 100, mode="lines", line=dict(color=col, width=w), name=k,
                                 hovertemplate=f"{k}: %{{y:.0f}}<extra></extra>"))
    _base(fig, 300)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", font=dict(size=10.5, color="#CBD5E1"), bgcolor="rgba(0,0,0,0)"),
                      margin=dict(l=52, r=20, t=56, b=28), yaxis_type="log",
                      title=dict(text=f"{t} · 100 investiti 10 anni fa (prima delle tasse sul compra e tieni)", x=0.005, y=0.97, font=dict(size=12, color=TXT)))
    return fig


def sector_chart(px):
    rows = []
    for etf, nm in SECTORS.items():
        if etf in px:
            S = stock_state(px[etf]); s = S.iloc[-1]
            rows.append((nm, float(s["dd"]), bool(s["sano"]), float(s["c"] / s["peak"] - 1)))
    if not rows:
        return None
    R = pd.DataFrame(rows, columns=["settore", "dd", "sano", "calo"]).sort_values("dd")
    col = [f"rgba({ZONE},{min(.95, .35 + .2 * abs(d))})" if d <= -1 else "rgba(148,163,184,.35)" for d in R["dd"]]
    fig = go.Figure(go.Bar(y=R["settore"], x=R["dd"], orientation="h", marker=dict(color=col, line=dict(width=0)), width=0.6,
                           text=[f"{c:.1%}{'' if s else ' · non sano'}" for c, s in zip(R["calo"], R["sano"])], textposition="outside",
                           textfont=dict(size=10, color="#CBD5E1"), hovertemplate="%{y}: %{x:.2f} oscillazioni<extra></extra>"))
    fig.add_vline(x=-1, line=dict(color="rgba(148,163,184,.4)", width=1, dash="dot"))
    _base(fig, 330)
    fig.update_layout(margin=dict(l=120, r=60, t=34, b=28),
                      title=dict(text="Settori USA · calo dal massimo dei 3 mesi in oscillazioni (oltre la linea = ritracciamento)", x=0.005, y=0.97, font=dict(size=12, color=TXT)))
    fig.update_yaxes(side="left", showgrid=False, tickfont=dict(size=10.5, color="#CBD5E1"))
    fig.update_xaxes(showgrid=True, gridcolor=GRID, rangebreaks=[], showspikes=False)
    return fig


def diary_load():
    try:
        return json.load(open(DIARY))
    except Exception:
        return []


def diary_save(rows):
    os.makedirs(os.path.dirname(DIARY), exist_ok=True)
    json.dump(rows, open(DIARY, "w"), indent=1, default=str)


SCORE_FILE = os.path.join(ROOT, "data", "nexus_flow_score.json")
FASCE = [("≥ 80 · eccellente", 80, 101), ("60–80 · buono", 60, 80), ("50–60 · discreto", 50, 60), ("< 50 · scartato", -1, 50)]


def fascia_of(sc):
    if sc is None or (isinstance(sc, float) and np.isnan(sc)):
        return "—"
    for nm, lo, hi in FASCE:
        if lo <= sc < hi:
            return nm
    return "—"


def nexus_score_one(t):
    """Lo stesso score assoluto della pagina Analisi Singolo Titolo (soglie settoriali calibrate)."""
    try:
        from dataengine.fetcher import fetch_all
        from modules.factor_screener import compute_absolute_score
        return compute_absolute_score(fetch_all(t)).get("final_score")
    except Exception:
        return None


def nexus_scores(tickers, progress=None):
    """Score per molti titoli in parallelo, con memoria su disco valida per la giornata (riusata anche dall'avviso serale)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        cache = json.load(open(SCORE_FILE))
    except Exception:
        cache = {}
    fresh = {t: v["s"] for t, v in cache.items() if v.get("d") == today}
    todo = [t for t in tickers if t not in fresh]
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(nexus_score_one, t): t for t in todo}
        for f in as_completed(futs):
            t = futs[f]
            fresh[t] = f.result()
            cache[t] = {"d": today, "s": fresh[t]}
            done += 1
            if progress:
                progress(done, len(todo), t)
    os.makedirs(os.path.dirname(SCORE_FILE), exist_ok=True)
    json.dump(cache, open(SCORE_FILE, "w"))
    return {t: fresh.get(t) for t in tickers}



def ticker_signal_stats(dD, S, F):
    """Come la tabella dell'indicatore TradingView, ma su tutta la storia ricostruibile del titolo:
    per ogni tipo di segnale, cosa è successo dopo. Confronto con un giorno sano qualsiasi dello stesso titolo."""
    C, L = S["c"].values, S["l"].values
    sm = S["sm"].values
    n = len(C)
    adm = (S["sano"] & (S["dd"] <= -1)).values
    kinds = {"Assorbimento forte": F["forte"].values if "forte" in F else np.zeros(n, bool),
             "Assorbimento incerto": F["incerto"].values if "incerto" in F else np.zeros(n, bool),
             "Inizio ritracciamento": S["cross"].values,
             "Giorno di ritracciamento qualsiasi": adm}
    rows, dist = [], {}
    for nm, m in kinds.items():
        r21, r63, mae, near, low2 = [], [], [], [], []
        for i in np.where(m)[0]:
            if i + 63 >= n or np.isnan(sm[i]):
                continue
            fmin = np.nanmin(L[i + 1:i + 64])
            r21.append(C[i + 21] / C[i] - 1); r63.append(C[i + 63] / C[i] - 1); mae.append(fmin / C[i] - 1)
            near.append(math.log(C[i] / min(fmin, L[i])) / sm[i] <= 0.5)
            j = i + int(np.nanargmin(L[i:i + 43]))
            low2.append(j - i <= 3)
        if len(r63) < 3:
            continue
        dist[nm] = np.array(r63)
        rows.append({"segnale": nm, "casi": len(r63), "minimo dei 2 mesi (entro 3 giorni)": np.mean(low2), "vicino al minimo dei 3 mesi": np.mean(near),
                     "a 1 mese": np.mean(r21), "a 3 mesi": np.mean(r63), "mediana 3 mesi": np.median(r63), "positivi a 3 mesi": np.mean(np.array(r63) > 0),
                     "discesa dopo (mediana)": np.median(mae), "discesa dopo (peggior 10%)": np.percentile(mae, 10)})
    return pd.DataFrame(rows), dist


def ticker_bells(dist, t):
    cols = {"Assorbimento forte": ABS, "Assorbimento incerto": "#9AA6B8", "Inizio ritracciamento": "#CBD5E1", "Giorno di ritracciamento qualsiasi": "#64748B"}
    fig = go.Figure()
    for nm, v in dist.items():
        v = v * 100
        if len(v) < 5:
            continue
        fig.add_trace(go.Violin(x=v, name=nm, orientation="h", side="positive", line=dict(color=cols.get(nm, TXT), width=1.2),
                                fillcolor=_rgba(cols.get(nm, "#94A3B8"), .22), points="all" if len(v) < 40 else False, pointpos=-0.15, jitter=0.1,
                                marker=dict(size=4, color=cols.get(nm, TXT), opacity=.7), meanline=dict(visible=False), box=dict(visible=False), spanmode="hard", width=1.7))
        fig.add_trace(go.Scatter(x=[np.median(v)] * 2, y=[nm, nm], mode="markers", marker=dict(symbol="line-ns", size=16, line=dict(color=cols.get(nm, TXT), width=2)),
                                 showlegend=False, hoverinfo="skip"))
    _base(fig, 300)
    fig.update_layout(showlegend=False, margin=dict(l=220, r=24, t=44, b=36), violingap=0.12,
                      title=dict(text=f"{t} · distribuzione dei rendimenti a 3 mesi dopo ogni segnale (linea = mediana; punti = singoli casi se pochi)", x=0.005, y=0.96, font=dict(size=12.5, color=TXT)))
    fig.update_yaxes(side="left", showgrid=False, tickfont=dict(size=10.5, color="#CBD5E1"))
    fig.update_xaxes(ticksuffix="%", showspikes=False, zeroline=True, zerolinecolor="rgba(148,163,184,.3)", rangebreaks=[])
    return fig


# ════════════════════════════ report PDF ════════════════════════════
def build_pdf(t, S, tf, Z, score, mpaura, plan, E):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.colors import HexColor
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.graphics.shapes import Drawing, Rect, PolyLine, String, Line
    try:
        from modules.tearsheet import _fonts
        FN, FB, _ = _fonts()
    except Exception:
        FN, FB = "Helvetica", "Helvetica-Bold"
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=34, bottomMargin=34)
    H = ParagraphStyle("h", fontName=FB, fontSize=17, leading=22, textColor=HexColor("#0B1F3A"), spaceAfter=2)
    SUB = ParagraphStyle("s", fontName=FN, fontSize=9, textColor=HexColor("#64748B"), spaceAfter=10)
    B = ParagraphStyle("b", fontName=FN, fontSize=9.2, leading=13, textColor=HexColor("#131B2C"))
    H2 = ParagraphStyle("h2", fontName=FB, fontSize=11, textColor=HexColor("#0B1F3A"), spaceBefore=10, spaceAfter=4)
    s = S.iloc[-1]
    el = [Paragraph(f"NEXUS Flow · {t}", H),
          Paragraph(f"Zona calibrata del minimo e termometro della paura · {'giornaliero' if tf == 'D' else 'settimanale'} · {datetime.now():%d/%m/%Y}", SUB)]
    kpi = [["Stato", "Calo dal massimo 3 mesi", "Punteggio paura", "Posizione"],
           ["sano" if bool(s["sano"]) else "non sano", f"{s['c'] / s['peak'] - 1:.1%} · {s['dd']:.2f} osc.", f"{score}/7 (mercato {mpaura}/5)",
            BANDS[zone_band(s["c"], Z)][0] if Z else "nessun ritracciamento"]]
    tb = Table(kpi, colWidths=[130] * 4)
    tb.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), FN), ("FONTNAME", (0, 1), (-1, 1), FB), ("FONTSIZE", (0, 0), (-1, 0), 7.5),
                            ("FONTSIZE", (0, 1), (-1, 1), 10), ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#64748B")),
                            ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F1F5F9")), ("BOX", (0, 0), (-1, -1), 0.5, HexColor("#CBD5E1")),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    el += [tb, Spacer(1, 10)]
    # grafico vettoriale: prezzo ultimo anno + zona
    x = S.iloc[-260:] if tf == "D" else S.iloc[-104:]
    W, Hh = 523, 220
    dr = Drawing(W, Hh)
    vals = list(x["c"].values) + ([Z[90], Z[20]] if Z else [])
    lo, hi = np.nanmin(vals) * 0.98, np.nanmax(vals) * 1.02
    nf = 45 if tf == "D" else 12
    sx = lambda i: 30 + (W - 120) * i / max(1, len(x) - 1 + nf)
    sy = lambda v: 10 + (Hh - 20) * (v - lo) / (hi - lo)
    if Z:
        i0 = int(np.searchsorted(x.index.values, np.datetime64(pd.Timestamp(s["trig_d"])))) if not pd.isna(s["trig_d"]) else len(x) - 40
        for (a, b), col in (((Z[20], Z[50]), "#CFFAFE"), ((Z[50], Z[80]), "#DBEAFE"), ((Z[80], Z[90]), "#EDE9FE")):
            dr.add(Rect(sx(i0), sy(b), sx(len(x) - 1 + nf) - sx(i0), sy(a) - sy(b), fillColor=HexColor(col), strokeColor=None))
        for q, col in ((20, "#4C6FE0"), (50, "#4C6FE0"), (80, "#9DB2FF"), (90, "#9DB2FF")):
            dr.add(Line(sx(i0), sy(Z[q]), sx(len(x) - 1 + nf), sy(Z[q]), strokeColor=HexColor(col), strokeWidth=0.6, strokeDashArray=[3, 2]))
            dr.add(String(sx(len(x) - 1 + nf) + 4, sy(Z[q]) - 3, f"{q}% {Z[q]:.2f}", fontName=FN, fontSize=7, fillColor=HexColor(col)))
    pts = []
    for i, v in enumerate(x["c"].values):
        if not np.isnan(v):
            pts += [sx(i), sy(v)]
    dr.add(PolyLine(pts, strokeColor=HexColor("#0A0F1A"), strokeWidth=1))
    ma = [p for i, v in enumerate(x["ma"].values) if not np.isnan(v) for p in (sx(i), sy(v))]
    if ma:
        dr.add(PolyLine(ma, strokeColor=HexColor("#E3A857"), strokeWidth=0.8, strokeDashArray=[2, 2]))
    el += [dr, Spacer(1, 6)]
    if Z:
        el.append(Paragraph("Come leggere la zona", H2))
        el.append(Paragraph(f"Dal giorno del segnale ({pd.Timestamp(s['trig_d']):%d/%m/%Y}, prezzo {s['trig_c']:.2f}) il minimo dei mesi successivi è stato, "
                            f"nei casi storici, sopra {Z[20]:.2f} 1 volta su 5, sopra {Z[50]:.2f} metà delle volte, sopra {Z[80]:.2f} 8 volte su 10, "
                            f"sopra {Z[90]:.2f} 9 volte su 10. La zona dice dove, non quando.", B))
    if plan is not None:
        el.append(Paragraph("Piano di ingresso a tranche (acquisti a mercato quando la chiusura entra nel livello)", H2))
        data = [["tranche", "livello", "quota", "importo", "azioni"]] + [[r["tranche"], f"{r['livello']:.2f}", f"{r['quota']:.0%}", f"{r['importo']:,.0f}", f"{r['azioni']:.1f}"] for r in plan]
        t2 = Table(data, colWidths=[160, 80, 60, 90, 70])
        t2.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), FN), ("FONTNAME", (0, 0), (-1, 0), FB), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                                ("LINEBELOW", (0, 0), (-1, 0), 0.6, HexColor("#94A3B8")), ("ALIGN", (1, 0), (-1, -1), "RIGHT")]))
        el.append(t2)
    if E is not None and len(E):
        Ec = E[E["concluso"]]
        if len(Ec):
            cnt = Ec["fascia"].value_counts().reindex(range(5), fill_value=0)
            el.append(Paragraph(f"Storico del titolo: dove è caduto davvero il minimo ({len(Ec)} ritracciamenti conclusi)", H2))
            el.append(Paragraph(" · ".join(f"{BANDS[i][0]}: {cnt[i]}" for i in range(5)) + ". Atteso in media: 20% · 30% · 30% · 10% · 10%.", B))
    el.append(Paragraph("Le prove (esame su dati mai visti, S&amp;P 500 2019-oggi)", H2))
    data = [list(EXAM.columns)] + EXAM.values.tolist()
    t3 = Table(data, colWidths=[150, 80, 140, 150])
    t3.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), FN), ("FONTNAME", (0, 0), (-1, 0), FB), ("FONTSIZE", (0, 0), (-1, -1), 8),
                            ("LINEBELOW", (0, 0), (-1, 0), 0.6, HexColor("#94A3B8"))]))
    el += [t3, Spacer(1, 8), Paragraph("Con paura di mercato alta la discesa tende a essere più profonda e il rendimento a 3 mesi più alto. "
                                       "I momenti di panico indipendenti sono poche decine: direzione coerente, entità incerta. "
                                       "Documento informativo, non una raccomandazione d'investimento.", SUB)]
    doc.build(el)
    return buf.getvalue()


# ════════════════════════════ pagina ════════════════════════════
def _no_translate():
    import streamlit.components.v1 as components
    components.html("<script>try{const d=window.parent.document;d.documentElement.setAttribute('lang','it');d.documentElement.setAttribute('translate','no');"
                    "d.documentElement.classList.add('notranslate');if(!d.querySelector('meta[name=google]')){const m=d.createElement('meta');m.name='google';m.content='notranslate';d.head.appendChild(m);}}catch(e){}</script>", height=0)


def render_nexus_flow():
    _no_translate()
    st.markdown(f"""<div style="padding:4px 0 10px 0"><div style="font-size:1.55rem;font-weight:300;color:#DCE3EE;letter-spacing:.5px">NEXUS Flow</div>
    <div style="color:{MUTED};font-size:.85rem">Quando conviene comprare e quanto può scendere ancora · le regole principali hanno superato
    l'esame su dati mai visti. Non indica il minimo esatto: nessun indicatore testato ci riesce.</div></div>""", unsafe_allow_html=True)

    uni = _universe()
    allt = sorted(set(uni))
    with st.spinner(f"Scarico {len(allt)} titoli e il mercato (la prima volta 1-3 minuti, poi resta in memoria 6 ore)…"):
        px = _download(tuple(allt + list(SECTORS) + ["^GSPC", "^VIX", "^VIX3M"]))
    if "^GSPC" not in px or "^VIX" not in px:
        st.error("Non riesco a scaricare S&P 500 / VIX da Yahoo. Riprova tra poco.")
        return
    stocks = {t: d for t, d in px.items() if not t.startswith("^") and t in uni}
    states = {t: stock_state(d) for t, d in stocks.items()}
    above = pd.concat({t: (S["c"] > S["c"].rolling(50).mean()).where(S["c"].rolling(50).mean().notna()) for t, S in states.items() if t in uni}, axis=1)
    breadth = above.mean(axis=1).where(above.notna().sum(axis=1) >= 20)
    M = market_state(px["^GSPC"], px["^VIX"]["Close"], px["^VIX3M"]["Close"] if "^VIX3M" in px else None, breadth)
    m = M.dropna(subset=["vix5"]).iloc[-1]
    mp = int(m["paura"])

    # ── 1 · termometro ──
    _section(f"1 · Termometro della paura · chiusura del {m.name:%d/%m/%Y}")
    st.markdown(fear_gauge(mp), unsafe_allow_html=True)
    st.markdown(_chip("VIX su in 5 giorni", m.f1, f"{m.vix5 * 100:+.0f}% (soglia +24%)") + _chip("VIX sopra media 20", m.f2, f"{m.vixma * 100:+.0f}% (+27%)")
                + _chip("S&P giù in 5 giorni", m.f3, f"{m.spx5 * 100:+.1f}% (−3,7%)") + _chip("VIX rovesciato", m.f4, "sì" if m.f4 else "no")
                + _chip("ampiezza bassa", m.f5, f"{m.ampiezza * 100:.0f}% sopra media 50 (≤32%)"), unsafe_allow_html=True)
    g1, g2, _ = st.columns([1, 1, 3])
    fb = g1.toggle("Fasce di paura", True, key="nf_fb")
    fd = g2.toggle("Pallini di paura", False, key="nf_fd")
    st.plotly_chart(fear_history(M, dots=fd, bands=fb), width="stretch", config=dict(displayModeBar=False))
    try:
        from modules.nexus_formule import card_paura
        card_paura(m, TH)
    except Exception as ex:
        st.caption(f"Formula non disponibile: {ex}")
    try:
        from modules.macro_quant import render_market
        render_market(px)
    except Exception as ex:
        st.caption(f"Struttura del VIX e correlazioni non disponibili: {ex}")
    n1, n2, n3 = st.columns([1.2, 2, 1])
    try:
        from modules.nexus_flow_nota import build_note, list_notes, NOTE_DIR
        if n1.button("📰 Crea la nota settimanale", key="nf_note", help="PDF in stile nota di ricerca: sintesi, paura, termometro del rischio, settori, titoli da guardare. Ogni venerdì sera la crea anche l'avviso."):
            with st.spinner("Preparo la nota settimanale…"):
                build_note()
        notes = list_notes()
        if notes:
            sel = n2.selectbox("Note salvate", notes, key="nf_note_sel", label_visibility="collapsed")
            n3.download_button("⬇️ Scarica", open(os.path.join(NOTE_DIR, sel), "rb").read(), file_name=sel, mime="application/pdf", key="nf_note_dl")
    except Exception as ex:
        n2.caption(f"Nota non disponibile: {ex}")

    def row_for(t):
        S = states[t]; s = S.iloc[-1]
        st_sc = int(s["stoc"] <= TH["stoc"]) + int(s["dmin20"] <= TH["dmin20"])
        inpull = s["dd"] <= -1 and not pd.isna(s["trig_c"])
        Z = zone_levels(s["trig_c"], s["trig_sm"]) if inpull else None
        return dict(titolo=t, prezzo=s["c"], **{"calo dal massimo": s["c"] / s["peak"] - 1},
                    oscillazioni=s["dd"], sano="sì" if bool(s["sano"]) else "no", punteggio=mp + st_sc,
                    posizione=BANDS[zone_band(s["c"], Z)][0] if Z else "nessun ritracciamento",
                    **{"mediana zona": Z[50] if Z else np.nan, "80%": Z[80] if Z else np.nan})

    fmt = {"calo dal massimo": "{:.1%}", "prezzo": "{:.2f}", "oscillazioni": "{:.2f}", "mediana zona": "{:.2f}", "80%": "{:.2f}"}

    def show_table(R, h):
        sty = R.style.format(fmt, na_rep="—")
        try:
            from matplotlib.colors import LinearSegmentedColormap as _LSC
            sty = sty.background_gradient(subset=["punteggio"], cmap=_LSC.from_list("nx", ["#0B1222", "#2E4384", "#8FA8FF"]), vmin=0, vmax=7)
        except Exception:
            pass
        st.dataframe(sty, width="stretch", height=h, hide_index=True)

    # ── settori ──
    sc_fig = sector_chart(px)
    if sc_fig is not None:
        st.plotly_chart(sc_fig, width="stretch", config=dict(displayModeBar=False))

    # ── 2 · scanner ──
    _section("2 · Scanner")
    u1, u2, u3 = st.columns([1.4, 1.2, 1.4])
    uname = u1.radio("Universo", ["S&P 500", "S&P 400", "Europa", "Tutti", "ETF"], horizontal=True, key="nf_uni", label_visibility="collapsed")
    if uname != "S&P 500":
        lst = universe_named(uname)
        if not lst:
            st.warning(f"Non trovo la lista {uname} (serve il file della ricerca allarga_*.pkl): uso l'S&P 500.")
        else:
            with st.spinner(f"Scarico {len(lst)} titoli ({uname})…"):
                pu = _download(tuple(lst))
            for k, v in pu.items():
                if k not in states:
                    states[k] = stock_state(v)
            scan_uni = [k for k in lst if k in states]
    if uname == "S&P 500" or not universe_named(uname):
        scan_uni = [t for t in states if t in uni]
    rows = [row_for(t) for t in scan_uni if bool(states[t].iloc[-1]["sano"]) and states[t].iloc[-1]["dd"] <= -1 and not pd.isna(states[t].iloc[-1]["trig_c"])]
    st.caption(f"Titoli sani in ritracciamento adesso: {len(rows)} su {len(scan_uni)} · la paura è sempre misurata sul mercato USA"
               + (" · fuori dagli USA i numeri delle prove valgono per Europa e S&P 400 (esame superato), per gli ETF non sono stati testati" if uname != "S&P 500" else ""))
    if rows:
        R = pd.DataFrame(rows).sort_values(["punteggio", "oscillazioni"], ascending=[False, True]).drop(columns=["sano"])
        sk = f"nf_score_{uname}"
        if u2.button("🎯 Calcola score NEXUS", key="nf_scorebtn", help="Lo score della pagina Analisi Singolo Titolo per ogni titolo dello scanner (in parallelo; memorizzato per la giornata)"):
            bar = st.progress(0.0, text="Calcolo gli score NEXUS…")
            st.session_state[sk] = nexus_scores(list(R["titolo"]), lambda i, n, tk: bar.progress(i / max(n, 1), text=f"Score {tk} ({i}/{n})"))
            bar.empty()
        scs = st.session_state.get(sk)
        if scs:
            R["score NEXUS"] = [scs.get(tk) if scs.get(tk) is not None else np.nan for tk in R["titolo"]]
            R["fascia NEXUS"] = [fascia_of(x) for x in R["score NEXUS"]]
            fmt.update({"score NEXUS": "{:.0f}"})
            fsel = u3.radio("Fascia NEXUS", ["≥ 50 (tutte le buone)", "≥ 80", "60–80", "50–60", "tutte"], horizontal=True, key="nf_fascia", label_visibility="collapsed")
            lo, hi = {"≥ 50 (tutte le buone)": (50, 101), "≥ 80": (80, 101), "60–80": (60, 80), "50–60": (50, 60), "tutte": (-1, 101)}[fsel]
            nscart = int((R["score NEXUS"] < 50).sum())
            R = R[(R["score NEXUS"] >= lo) & (R["score NEXUS"] < hi)] if fsel != "tutte" else R
            cnt = {nm: int((np.array([fascia_of(x) for x in R["score NEXUS"]]) == nm).sum()) for nm, _, _ in FASCE[:3]}
            st.caption(" · ".join(f"{k}: {v}" for k, v in cnt.items()) + f" · scartati (< 50): {nscart}. Score = lo stesso della pagina Analisi Singolo Titolo.")
            vk = f"nf_val_{uname}"
            if st.button("➕ Aggiungi anche il DCF ai titoli filtrati", key="nf_valbtn"):
                bar = st.progress(0.0, text="Calcolo i DCF…")
                vals = {}
                for i, tk in enumerate(R["titolo"]):
                    vals[tk] = valuation_one(tk)
                    bar.progress((i + 1) / max(1, len(R)), text=f"DCF {tk} ({i + 1}/{len(R)})")
                bar.empty()
                st.session_state[vk] = vals
            vals = st.session_state.get(vk)
            if vals:
                R["sconto DCF"] = [vals.get(tk, {}).get("sconto", np.nan) for tk in R["titolo"]]
                R["prob. sottovalutato"] = [vals.get(tk, {}).get("prob", np.nan) for tk in R["titolo"]]
                fmt.update({"sconto DCF": "{:+.0%}", "prob. sottovalutato": "{:.0%}"})
                if st.toggle("Solo sottovalutati (prob. ≥ 60%)", False, key="nf_under"):
                    R = R[R["prob. sottovalutato"] >= 0.60]
        show_table(R, 380)
    else:
        st.info("Nessun titolo sano è in ritracciamento oggi in questo universo.")

    # ── costruttore di portafoglio ──
    try:
        from modules.portfolio_rischio import render_builder
        cand = [r["titolo"] for r in rows]
        dflt = list(R["titolo"]) if rows and "R" in locals() else cand
        render_builder(cand, dflt[:10])
    except Exception as ex:
        st.caption(f"Costruttore non disponibile: {ex}")

    # ── 4 · dettaglio ──
    _section("3 · Dettaglio titolo")
    c1, c2, c3, c4 = st.columns([1.3, 1.6, 1.3, 1])
    with c1:
        src = st.selectbox("Da dove", ["Scanner (in ritracciamento)", "S&P 500", "S&P 400", "Europa", "ETF"], key="nf_src")
    with c2:
        lst = [r["titolo"] for r in rows] if src.startswith("Scanner") else universe_named(src)
        pick = st.selectbox("Titolo", lst, index=None, placeholder=f"Scegli tra {len(lst)} titoli…", key=f"nf_pick_{src}")
    with c3:
        other = st.text_input("…oppure scrivi un ticker", "", key="nf_free", placeholder="es. PRY.MI, AAPL").strip().upper()
    with c4:
        tfl = st.radio("Candele", ["Giornaliere", "Settimanali"], horizontal=True, key="nf_tf")
    tf = "D" if tfl == "Giornaliere" else "W"
    t = other or pick

    def _detail():
        with st.spinner(f"Scarico la storia lunga di {t}…"):
            got = _download((t,), "10y")
        if t not in got:
            st.warning(f"Nessun dato per {t}.")
            return
        dD = got[t]
        d = dD if tf == "D" else weekly(dD)
        S = stock_state(d, tf)
        SD = stock_state(dD, "D")
        s = S.iloc[-1]
        st_sc = int(SD.iloc[-1]["stoc"] <= TH["stoc"]) + int(SD.iloc[-1]["dmin20"] <= TH["dmin20"])
        score = mp + st_sc
        inpull = s["dd"] <= -1 and not pd.isna(s["trig_c"])
        Z = zone_levels(s["trig_c"], s["trig_sm"], tf) if inpull else None
        a, b, c, e = st.columns(4)
        with a:
            sotto = s["c"] < s["ma"]
            _card("Stato", "sano" if bool(s["sano"]) else "non sano",
                  (f"media lunga crescente, 12 mesi {s['mom12']:+.0%}" + (" · ora sotto la media" if sotto else "")) if bool(s["sano"]) else "fuori dalle regole: statistiche non valide",
                  (AMBER if sotto else GREEN) if bool(s["sano"]) else RED)
        with b:
            pkd = S["h"].iloc[-63:].idxmax()
            h52 = float(S["h"].iloc[-252:].max()) if tf == "D" else float(S["h"].iloc[-52:].max())
            _card("Calo dal massimo dei 3 mesi", f"{s['c'] / s['peak'] - 1:.1%}",
                  f"massimo {s['peak']:.2f} del {pkd:%d/%m/%Y} · {s['dd']:.2f} osc. · dal massimo di 1 anno {s['c'] / h52 - 1:.1%}", AMBER if inpull else MUTED)
        with c:
            _card("Punteggio paura (0-7)", f"{score}", f"mercato {mp}/5 · titolo {st_sc}/2", RED if score >= 3 else CYAN)
        with e:
            if Z:
                bnd = zone_band(s["c"], Z)
                _card("Posizione nella zona", BANDS[bnd][0].split(" (")[0], f"mediana {Z[50]:.2f} · 80% {Z[80]:.2f}", BANDS[bnd][1])
            else:
                _card("Posizione nella zona", "nessun ritracciamento", "serve un calo di almeno 1 oscillazione", MUTED)
        k1, k2, k3 = st.columns([1, 1, 2.2])
        show = dict(assorbimenti=k1.toggle("Assorbimenti", True, disabled=tf != "D"), pannello=k2.toggle("Pannello flusso", True, disabled=tf != "D"))
        per = k3.radio("Periodo", ["6 mesi", "1 anno", "2 anni", "5 anni", "10 anni"], index=1, horizontal=True, key="nf_per", label_visibility="collapsed")
        nb = {"6 mesi": 126, "1 anno": 252, "2 anni": 504, "5 anni": 1260, "10 anni": 2600}[per]
        nb = nb if tf == "D" else max(26, nb // 5)
        mk10 = _download(("^GSPC", "^VIX", "^VIX3M"), "10y")
        M10 = market_state(mk10["^GSPC"], mk10["^VIX"]["Close"], mk10["^VIX3M"]["Close"] if "^VIX3M" in mk10 else None,
                           pd.Series(np.nan, index=mk10["^GSPC"].index)) if "^GSPC" in mk10 and "^VIX" in mk10 else None
        F = flow_signals(dD, M10 if M10 is not None else M) if tf == "D" else None
        E = past_episodes(S, tf)
        with st.container(key=f"nf_det_box_{t}_{tf}"):
            st.plotly_chart(detail_chart(t, d, S, tf, F, show, nb), width="stretch", config=dict(displayModeBar=False, scrollZoom=True), key=f"nf_det_{t}_{tf}_{nb}")
        try:
            from modules.nexus_formule import card_zona
            card_zona(t, s, Z, tf)
        except Exception as ex:
            st.caption(f"Formula non disponibile: {ex}")
        if tf == "D" and F is not None:
            TS, dist = ticker_signal_stats(dD, SD, F)
            if len(TS):
                st.markdown(f"<div style='color:{TXT};font-size:.9rem;margin:10px 0 4px'><b>I segnali su {t} in tutta la storia disponibile</b> "
                            f"<span style='color:{MUTED}'>({dD.index[0]:%Y}-oggi · come la tabella dell'indicatore TradingView)</span></div>", unsafe_allow_html=True)
                fm = {c: "{:.0%}" for c in ("minimo dei 2 mesi (entro 3 giorni)", "vicino al minimo dei 3 mesi", "positivi a 3 mesi")}
                fm.update({c: "{:+.1%}" for c in ("a 1 mese", "a 3 mesi", "mediana 3 mesi", "discesa dopo (mediana)", "discesa dopo (peggior 10%)")})
                st.dataframe(TS.style.format(fm), width="stretch", hide_index=True)
                st.plotly_chart(ticker_bells(dist, t), width="stretch", config=dict(displayModeBar=False), key=f"nf_bells_{t}")
                st.caption("Minimo dei 2 mesi = il segnale cade entro 3 giorni dal prezzo più basso dei 2 mesi successivi (stessa definizione dell'indicatore). "
                           "Un solo titolo: pochi casi, numeri molto variabili. Le prove serie su tutto l'universo sono nel Laboratorio in fondo.")
        if tf == "D" and (show["assorbimenti"] or show["pannello"]):
            st.caption("Assorbimento: presa di liquidità sotto il minimo delle 20 candele (o ritorno sul minimo con assorbimento più forte), richiusura nella metà alta "
                       "e venditori assorbiti, come nell'indicatore TradingView (flusso stimato dalla candela giornaliera). Pieno arancione = FORTE: avviene con paura "
                       "di mercato o panico recente (come il triangolo, che nei test batteva il caso). Cerchio vuoto grigio = INCERTO: senza quel contesto. "
                       "Quanto valgono davvero lo misura il Laboratorio in fondo alla pagina.")
        if Z:
            st.markdown(f"""<div style="background:{PANEL};border:1px solid {BORDER};border-radius:12px;padding:14px 18px;color:{TXT};font-size:.9rem;line-height:1.6">
            <b>Come leggerla.</b> Dal giorno del segnale ({pd.Timestamp(s['trig_d']):%d/%m/%Y}, prezzo {s['trig_c']:.2f}) il minimo dei mesi successivi è stato,
            nei casi storici, sopra <b>{Z[20]:.2f}</b> solo 1 volta su 5, sopra <b>{Z[50]:.2f}</b> metà delle volte, sopra <b>{Z[80]:.2f}</b> 8 volte su 10
            e sopra <b>{Z[90]:.2f}</b> 9 volte su 10. La zona dice <i>dove</i>, non <i>quando</i>.</div>""", unsafe_allow_html=True)

        # motore degli analoghi (in un contenitore fisso: evita errori di aggiornamento della pagina quando cambia il titolo)
        try:
            from modules.nexus_flow_lab import render_analogs
            labs = [(k, v) for k, v in st.session_state.items() if str(k).startswith("nf_lab_") and not str(k).endswith("_tuned") and isinstance(v, dict) and v.get("lib") is not None]
            lk, lv = labs[0] if labs else (None, None)
            with st.container(key=f"nf_an_box_{t}"):
                render_analogs(t, dD, SD, M10, lv.get("lib") if lv else None, st.session_state.get(f"{lk}_tuned") if lk else None)
        except Exception as ex:
            st.caption(f"Motore degli analoghi non disponibile: {ex}")

        # storico
        if len(E) and E["concluso"].sum() >= 3:
            st.plotly_chart(history_chart(E, t), width="stretch", config=dict(displayModeBar=False))

        # prova storica sul titolo
        _section(f"Prova storica su {t} · ultimi 10 anni")
        res, base = ticker_backtest(dD, M10)
        st.plotly_chart(backtest_chart(res, t), width="stretch", config=dict(displayModeBar=False))
        tb = pd.DataFrame([dict(strategia=k, operazioni=v["n"] if k != "compra e tieni" else np.nan,
                                **{"positive a 3 mesi": v["pos"], "media per operazione": v["avg"], "totale netto tasse": v["tot"],
                                   "annuo": v["cagr"], "peggior discesa": v["maxdd"], "tempo investito": v["inv"]}) for k, v in res.items()])
        st.dataframe(tb.style.format({"positive a 3 mesi": "{:.0%}", "media per operazione": "{:+.1%}", "totale netto tasse": "{:+.0%}", "annuo": "{:+.1%}",
                                      "peggior discesa": "{:.0%}", "tempo investito": "{:.0%}", "operazioni": "{:.0f}"}, na_rep="—"), width="stretch", hide_index=True)
        st.caption(f"Ai segnali = compro a mercato quando il titolo sano inizia un ritracciamento (−1 oscillazione), tengo 3 mesi, poi liquidità. "
                   f"Tasse 26% su ogni guadagno, costi 0,2% a operazione. Paura ≥ 2 qui usa 4 condizioni su 5 (l'ampiezza non c'è per 10 anni). "
                   f"Un giorno sano qualsiasi di {t} ha reso in media {base:+.1%} a 3 mesi: confronta con la media per operazione. Il totale dei segnali è più basso "
                   f"del compra e tieni anche quando i segnali sono buoni, perché il capitale resta investito solo una parte del tempo. Un solo titolo e pochi segnali: è un controllo, non una prova statistica.")

        # piano a tranche
        plan = None
        if Z:
            _section("4 · Piano di ingresso a tranche (a mercato)")
            p1, p2 = st.columns([1, 2])
            with p1:
                cap = st.number_input("Capitale da investire", min_value=0.0, value=3000.0, step=500.0)
                stile = st.radio("Distribuzione", ["Prudente 30/35/35", "Bilanciata 40/30/30", "Tutto al segnale"], index=1)
            q = {"Prudente 30/35/35": [0.30, 0.35, 0.35], "Bilanciata 40/30/30": [0.40, 0.30, 0.30], "Tutto al segnale": [1.0, 0, 0]}[stile]
            lv = [min(s["c"], Z[20]), Z[50], Z[80]]
            names = ["1 · ora (o appena entra nella zona)", "2 · alla mediana della zona", "3 · all'80% della zona"]
            plan = [dict(tranche=names[i], livello=lv[i], quota=q[i], importo=cap * q[i], azioni=cap * q[i] / lv[i]) for i in range(3) if q[i] > 0]
            with p2:
                P = pd.DataFrame(plan)
                st.dataframe(P.style.format({"livello": "{:.2f}", "quota": "{:.0%}", "importo": "{:,.0f}", "azioni": "{:.1f}"}), width="stretch", hide_index=True)
                tot_sh = sum(r["azioni"] for r in plan)
                st.markdown(f"<div style='color:{TXT};font-size:.86rem;line-height:1.55'>Se tutte le tranche vengono eseguite, prezzo medio <b>{cap / tot_sh:.2f}</b>. "
                            f"La tranche 2 storicamente viene raggiunta circa metà delle volte, la 3 circa 2 volte su 10. Compri a mercato quando la chiusura entra nel livello.<br>"
                            f"<span style='color:{AMBER}'>Da sapere:</span> nella ricerca, comprare tutto al segnale ha reso in media circa 1-1,5 punti in più a 9 mesi "
                            f"rispetto a 3 tranche nella zona (gli acquisti bassi a volte non arrivano e si compra più in alto). Le tranche servono a ridurre il rischio "
                            f"se il calo è profondo, non ad aumentare il rendimento medio.</div>", unsafe_allow_html=True)

        # PDF
        _section("5 · Report PDF")
        if st.button("📄 Crea il report PDF di questo titolo", key="nf_pdf"):
            try:
                pdf = build_pdf(t, S, tf, Z, score, mp, plan, E)
                st.download_button("⬇️ Scarica il PDF", pdf, file_name=f"NEXUS_Flow_{t}.pdf", mime="application/pdf", key="nf_pdf_dl")
            except Exception as ex:
                st.error(f"Errore nel PDF: {ex}")

        # ── diario ──
        _section("6 · Diario delle entrate")
        rows_d = diary_load()
        with st.expander("➕ Registra un acquisto", expanded=False):
            f1, f2, f3, f4 = st.columns(4)
            dt_ = f1.date_input("Data", value=pd.Timestamp.today().date(), key="nf_dd")
            tk_ = f2.text_input("Ticker", t, key="nf_dt").strip().upper()
            pr_ = f3.number_input("Prezzo", min_value=0.0, value=float(round(s["c"], 2)), key="nf_dp")
            im_ = f4.number_input("Importo", min_value=0.0, value=1000.0, step=100.0, key="nf_di")
            nota = st.text_input("Nota (perché sono entrato)", "", key="nf_dn")
            if st.button("Salva nel diario", key="nf_dsave"):
                snap = dict(punteggio=score if tk_ == t else None, oscillazioni=round(float(s["dd"]), 2) if tk_ == t else None,
                            fascia=BANDS[zone_band(s["c"], Z)][0] if (Z and tk_ == t) else None)
                rows_d.append(dict(data=str(dt_), ticker=tk_, prezzo=pr_, importo=im_, nota=nota, **snap))
                diary_save(rows_d); st.success("Registrato."); st.rerun()
        if rows_d:
            D = pd.DataFrame(rows_d)
            lastp = {}
            need = tuple(sorted(set(D["ticker"])))
            lp = _download(need, "1y")
            out = []
            for _, r in D.iterrows():
                h = lp.get(r["ticker"])
                cur = float(h["Close"].iloc[-1]) if h is not None else np.nan
                d0 = pd.Timestamp(r["data"])
                r3 = np.nan
                if h is not None:
                    after = h[h.index >= d0]
                    if len(after) > 63:
                        r3 = float(after["Close"].iloc[63]) / r["prezzo"] - 1
                out.append(dict(data=r["data"], ticker=r["ticker"], prezzo=r["prezzo"], importo=r["importo"], punteggio=r.get("punteggio"),
                                fascia=r.get("fascia"), **{"oggi": cur, "da allora": cur / r["prezzo"] - 1 if r["prezzo"] else np.nan, "a 3 mesi": r3}, nota=r.get("nota", "")))
            O = pd.DataFrame(out)
            st.dataframe(O.style.format({"prezzo": "{:.2f}", "importo": "{:,.0f}", "oggi": "{:.2f}", "da allora": "{:+.1%}", "a 3 mesi": "{:+.1%}", "punteggio": "{:.0f}"}, na_rep="—"),
                         width="stretch", hide_index=True)
            done = O.dropna(subset=["a 3 mesi"])
            if len(done) >= 3:
                g = done.groupby(done["punteggio"].fillna(-1) >= 3)["a 3 mesi"].agg(["mean", "count"])
                txt = " · ".join(f"{'punteggio ≥ 3' if k else 'punteggio < 3'}: {v['mean']:+.1%} su {int(v['count'])}" for k, v in g.iterrows())
                st.caption(f"Le tue entrate concluse, a 3 mesi: {txt}")
            rm = st.selectbox("Elimina una riga", ["—"] + [f"{i} · {r['data']} {r['ticker']}" for i, r in enumerate(rows_d)], key="nf_drm")
            if rm != "—" and st.button("Elimina", key="nf_drmb"):
                rows_d.pop(int(rm.split(" · ")[0])); diary_save(rows_d); st.rerun()
        else:
            st.caption("Nessun acquisto registrato.")

    if t:
        _detail()
    else:
        st.markdown(f"<div style='color:{MUTED};font-size:.88rem;padding:18px 0'>Scegli un titolo dall'elenco (scanner o indice) oppure scrivine uno: qui compariranno grafico, zona, analoghi, prova storica e piano.</div>", unsafe_allow_html=True)

    # ── 7 · laboratorio ──
    try:
        from modules.nexus_flow_lab import render_lab
        render_lab(uname, scan_uni)
    except Exception as ex:
        st.error(f"Laboratorio non disponibile: {ex}")

    # ── le prove dell'esame ──
    with st.expander("📊 Le prove: cosa è successo storicamente (esame su dati mai visti)", expanded=False):
        st.markdown("**S&P 500, 2019-oggi** — titoli sani in ritracciamento, comprati a mercato alla chiusura, tenuti 3 mesi:")
        st.dataframe(EXAM, width="stretch", hide_index=True)
        st.markdown("**Rendimento medio a 3 mesi con punteggio ≥ 3, in tutti i campioni** (★ = mai visti prima dell'esame):")
        st.dataframe(FIVE, width="stretch", hide_index=True)
        st.caption("Zona riuscita = sale di 1 oscillazione mensile prima di scendere di mezza. Zona settimanale: quantili misurati sulle candele settimanali "
                   "(validazione 2015-2018). I momenti di panico indipendenti sono poche decine: direzione coerente, entità incerta. "
                   "Universo: titoli oggi negli indici. Non è una raccomandazione d'investimento.")
