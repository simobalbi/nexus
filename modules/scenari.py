# ============================================================
#  NEXUS — modules/scenari.py
#  Scheda "Scenari": stima probabilistica a 12 mesi sui PERCORSI + timing di NEXUS Flow
#
#   · 10.000 futuri possibili del titolo (modules/probengine.py): mercato + rischio specifico, volatilità che cambia,
#     giorni veri rimescolati con le loro ombre, salti sulle trimestrali
#   · domande a cui risponde: dove sarà il prezzo, quali livelli tocca e quando, cosa arriva prima, quanto vale
#     un'operazione con stop e obiettivo, si potrà comprare più in basso, cosa succede se il mercato scende
#   · affidabilità: il modello è fatto girare su decine di date passate di QUESTO titolo e dichiara quante volte ci ha preso
#   · timing: ritracciamento, DNA del minimo e triangolo di fine panico (modules/timing.py)
# ============================================================

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from modules import probengine as pe
from modules import timing as tm
from modules.ticker_tools import cur_symbol

try:
    from modules.dcf_pro import C, _it, _pct, _lbl, _layout, _hex_rgba
except Exception:                                     # pragma: no cover
    C = dict(card="#0A0F1A", card2="#0B101C", border="#131B2C", text="#E2E8F0", muted="#94A3B8", dim="#64748B",
             accent="#6384FF", green="#7C9BFF", red="#8C96A8", amber="#E3A857", violet="#9DB2FF")

    def _it(x, d=2):
        if x is None or not math.isfinite(x):
            return "—"
        return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")

    def _pct(x, d=1, sign=False):
        if x is None or not math.isfinite(x):
            return "—"
        s = _it(x * 100, d) + "%"
        return ("+" + s) if sign and x > 0 else s

    def _lbl(t):
        return f"<div style='font-size:0.68rem;color:{C['dim']};text-transform:uppercase;letter-spacing:1.4px;margin-bottom:6px'>{t}</div>"

    def _hex_rgba(h, a):
        h = h.lstrip("#")
        return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"

    def _layout(fig, h, title=None, legend=False):
        fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color=C["muted"], size=12), margin=dict(l=10, r=10, t=56 if title else 16, b=10),
                          title=dict(text=title, font=dict(size=15, color=C["text"]), x=0.01, y=0.97) if title else None,
                          showlegend=legend)
        fig.update_xaxes(gridcolor="rgba(148,163,184,0.07)", zeroline=False)
        fig.update_yaxes(gridcolor="rgba(148,163,184,0.07)", zeroline=False)
        return fig

try:
    from modules.stock_risk import BENCH
except Exception:                                     # pragma: no cover
    BENCH = {"USD": ("^GSPC", "S&P 500"), "EUR": ("^STOXX50E", "Euro Stoxx 50")}

N_PATHS = 10000
ERP = 0.05
RF_DEFAULT = {"USD": 0.04, "EUR": 0.025, "GBP": 0.04, "GBp": 0.04, "CHF": 0.005, "JPY": 0.005}
GREY = "#94A3B8"
MONO = "font-family:JetBrains Mono,monospace"


# ══════════════════════════════════════════════════════════
#  DATI
# ══════════════════════════════════════════════════════════
def _clean(df):
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=24)
def _load(ticker, bench, sector_etf):
    tk = yf.Ticker(ticker)
    px = _clean(tk.history(period="max", auto_adjust=True))
    if px is None or len(px) < pe.MIN_OBS:
        return {"error": "Storico insufficiente: servono almeno 3 anni di prezzi giornalieri."}
    px = px[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).iloc[-3780:]      # 15 anni al massimo
    out = {"error": None, "px": px}
    mk = _clean(yf.Ticker(bench).history(period="max", auto_adjust=True))
    if mk is None or len(mk) < 500:
        mk = _clean(yf.Ticker("^GSPC").history(period="max", auto_adjust=True))
    if mk is None:
        return {"error": "Indice di riferimento non disponibile."}
    out["mkt"] = mk["Close"].dropna()
    try:
        vx = _clean(yf.Ticker("^VIX").history(period="max", auto_adjust=False))
        out["vix"] = vx["Close"].dropna() if vx is not None else None
    except Exception:
        out["vix"] = None
    out["sector"] = None
    if sector_etf:
        try:
            sc = _clean(yf.Ticker(sector_etf).history(period="max", auto_adjust=True))
            out["sector"] = sc["Close"].dropna() if sc is not None else None
        except Exception:
            pass
    earn = set()
    try:
        ed = tk.get_earnings_dates(limit=60)
        for d in ed.index:
            d = pd.Timestamp(d)
            earn.add((d.tz_convert(None) if d.tzinfo else d).normalize())
    except Exception:
        pass
    nxt = None
    try:
        cal = tk.calendar
        v = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if v:
            for d in (v if isinstance(v, (list, tuple)) else [v]):
                d = pd.Timestamp(d)
                d = (d.tz_convert(None) if d.tzinfo else d).normalize()
                earn.add(d)
    except Exception:
        pass
    last = px.index[-1]
    fut = sorted(d for d in earn if d > last)
    out["next_earn"] = fut[0] if fut else nxt
    out["earn"] = sorted(d for d in earn if d <= last)
    rf = None
    try:
        irx = yf.Ticker("^IRX").history(period="1mo")["Close"].dropna()
        if len(irx):
            rf = float(np.clip(irx.iloc[-1] / 100, 0, 0.10))
    except Exception:
        pass
    out["rf_usd"] = rf
    return out


@st.cache_data(ttl=12 * 3600, show_spinner=False, max_entries=24)
def _backtest(ticker, bench, sector_etf, last_date, rf):
    D = _load(ticker, bench, sector_etf)
    p = pe.make_prep(D["px"], D["mkt"], D["earn"])
    return pe.backtest(p, rf=rf, erp=ERP)


def _forecast(key, p, mu, t, scale, next_earn, vol0=None):
    cache = st.session_state.setdefault("_scn_fc", {})
    if key not in cache:
        if len(cache) >= 3:
            cache.pop(next(iter(cache)))
        cache[key] = pe.forecast(p, mu_ann=mu, t=t, n=N_PATHS, scale=scale, next_earn=next_earn, vol0=vol0)
    return cache[key]


# ══════════════════════════════════════════════════════════
#  PEZZI DI INTERFACCIA
# ══════════════════════════════════════════════════════════
def _plot(fig, key):
    """Grafico a tutta larghezza, compatibile con le versioni vecchie e nuove di Streamlit."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def _note(text):
    st.markdown(f"<div style='font-size:0.84rem;color:{C['muted']};line-height:1.55;margin:2px 0 10px'>{text}</div>", unsafe_allow_html=True)


def _h(title, sub=None):
    st.markdown(f"<div style='margin:26px 0 4px;font-size:1.02rem;font-weight:700;color:{C['text']}'>{title}</div>"
                + (f"<div style='font-size:0.82rem;color:{C['muted']};margin-bottom:10px;line-height:1.5'>{sub}</div>" if sub else ""),
                unsafe_allow_html=True)


def _kpi(label, value, sub="", color=None):
    return (f"<div style='background:{C['card2']};border:1px solid {C['border']};border-radius:11px;padding:10px 12px'>"
            f"{_lbl(label)}<div style='{MONO};font-size:1.12rem;font-weight:700;color:{color or C['text']}'>{value}</div>"
            f"<div style='font-size:0.68rem;color:{C['dim']};margin-top:2px;line-height:1.35'>{sub}</div></div>")


def _grid(items, minw=190):
    st.markdown(f"<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax({minw}px,1fr));gap:8px;margin:6px 0 4px'>{''.join(items)}</div>",
                unsafe_allow_html=True)


def _table(headers, rows, first_w=None, colors=None):
    """Tabella HTML: prima colonna a sinistra, le altre a destra in carattere monospazio."""
    th = "".join(f"<th style='padding:8px 12px;text-align:{'left' if i == 0 else 'right'};font-size:0.66rem;color:{C['dim']};"
                 f"text-transform:uppercase;letter-spacing:1px;font-weight:600;border-bottom:1px solid {C['border']}'>{h}</th>"
                 for i, h in enumerate(headers))
    body = ""
    for ri, r in enumerate(rows):
        tds = ""
        for i, v in enumerate(r):
            col = (colors[ri][i] if colors and colors[ri][i] else (C["text"] if i else "#CBD5E1"))
            style = (f"padding:7px 12px;text-align:{'left' if i == 0 else 'right'};color:{col};border-bottom:1px solid rgba(30,41,59,0.6);"
                     f"font-size:0.84rem;{'' if i == 0 else MONO + ';'}")
            if i == 0 and first_w:
                style += f"width:{first_w};"
            tds += f"<td style='{style}'>{v}</td>"
        body += f"<tr>{tds}</tr>"
    st.markdown(f"<div style='overflow-x:auto'><table style='width:100%;border-collapse:collapse;background:{C['card']};border:1px solid {C['border']};"
                f"border-radius:10px;overflow:hidden'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>", unsafe_allow_html=True)


def _chip(text, ok=None):
    col = C["green"] if ok is True else C["red"] if ok is False else C["muted"]
    return (f"<span style='display:inline-block;padding:4px 10px;margin:0 6px 6px 0;border-radius:999px;font-size:0.76rem;"
            f"border:1px solid {_hex_rgba(col, 0.45)};color:{col};background:{_hex_rgba(col, 0.08)}'>{text}</span>")


def _px(sym, v, d=2):
    return f"{sym}{_it(v, d)}"


def _p0(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def _days(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.0f} sedute"


# ══════════════════════════════════════════════════════════
#  GRAFICI
# ══════════════════════════════════════════════════════════
def _fan_chart(p, f, sym, levels=(), realized=None, title=None):
    t0 = f.t0
    hist_n = 252
    hd = p.dates[max(0, t0 - hist_n):t0 + 1]
    hc = p.c[max(0, t0 - hist_n):t0 + 1]
    fut = pd.bdate_range(p.dates[t0] + pd.Timedelta(days=1), periods=f.T)
    x = [p.dates[t0]] + list(fut)
    fan = f.fan((5, 10, 25, 50, 75, 90, 95))

    def ser(pc):
        return np.r_[f.spot, fan[pc]]

    fig = go.Figure()
    # percorsi d'esempio in un'unica traccia
    sp = f.sample_paths(50)
    xs, ys = [], []
    for row in sp:
        xs += x + [None]
        ys += [f.spot] + list(row) + [None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(148,163,184,0.16)", width=0.7), hoverinfo="skip", showlegend=False))
    for lo, hi, a, nm in ((5, 95, 0.10, "9 su 10"), (10, 90, 0.14, "8 su 10"), (25, 75, 0.22, "1 su 2")):
        fig.add_trace(go.Scatter(x=x, y=ser(hi), mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=ser(lo), mode="lines", line=dict(width=0), fill="tonexty", fillcolor=f"rgba(148,163,184,{a})",
                                 name=f"fascia {nm}", hoverinfo="skip"))
    for pc, nm in ((95, "95° percentile"), (75, "75°"), (25, "25°"), (5, "5° percentile")):
        fig.add_trace(go.Scatter(x=x, y=ser(pc), mode="lines", line=dict(color="rgba(148,163,184,0.0)", width=0), name=nm, showlegend=False,
                                 hovertemplate=f"{nm}: {sym}%{{y:,.2f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=ser(50), mode="lines", line=dict(color=C["red"], width=2.6), name="mediana",
                             hovertemplate=f"mediana: {sym}%{{y:,.2f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=hd, y=hc, mode="lines", line=dict(color="#E2E8F0", width=1.6), name="prezzo",
                             hovertemplate=f"{sym}%{{y:,.2f}}<extra></extra>"))
    if realized is not None and len(realized[0]) > 1:
        fig.add_trace(go.Scatter(x=realized[0], y=realized[1], mode="lines", line=dict(color=C["accent"], width=2.2), name="cosa è successo davvero",
                                 hovertemplate=f"reale: {sym}%{{y:,.2f}}<extra></extra>"))
    fig.add_hline(y=f.spot, line=dict(color="rgba(226,232,240,0.35)", width=1, dash="dot"))
    for name, price, col in levels:
        fig.add_hline(y=price, line=dict(color=col, width=1, dash="dash"),
                      annotation_text=f"{name} {sym}{_it(price, 2)}", annotation_position="top left",
                      annotation_font=dict(size=10, color=col))
    for d in f.info.get("earn_days", []):
        if d < f.T:
            fig.add_vline(x=fut[d], line=dict(color="rgba(227,168,87,0.28)", width=1, dash="dot"))
    for h in pe.HZ:
        if h <= f.T:
            fig.add_annotation(x=fut[h - 1], y=1.0, yref="paper", text=pe.HZ_NAME[h], showarrow=False, yanchor="bottom",
                               font=dict(size=10, color=C["dim"]))
            fig.add_vline(x=fut[h - 1], line=dict(color="rgba(148,163,184,0.10)", width=1))
    _layout(fig, 520, title, legend=True)
    lo_y = min(float(np.min(hc)), float(fan[5].min())) * 0.97
    hi_y = max(float(np.max(hc)), float(fan[95].max())) * 1.03
    fig.update_yaxes(range=[lo_y, hi_y], tickprefix=sym, side="right")
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="left", x=0, font=dict(size=10, color="#CBD5E1")),
                      margin=dict(l=10, r=10, t=60, b=10))
    return fig, fut


def _dist_chart(f, h, sym):
    x = f.end_dist(h)
    lo, hi = np.percentile(x, [0.5, 99.5])
    x = x[(x >= lo) & (x <= hi)]
    cnt, edges = np.histogram(x, bins=70)
    mid = (edges[:-1] + edges[1:]) / 2
    cols = [_hex_rgba(C["red"], 0.55) if m < f.spot else _hex_rgba(C["green"], 0.55) for m in mid]
    fig = go.Figure(go.Bar(x=mid, y=cnt / cnt.sum() * 100, marker_color=cols, marker_line_width=0,
                           hovertemplate=f"{sym}%{{x:,.2f}} · %{{y:.1f}}% dei casi<extra></extra>"))
    fig.add_vline(x=f.spot, line=dict(color="rgba(226,232,240,0.6)", width=1, dash="dot"), annotation_text="oggi", annotation_position="top left", annotation_font=dict(size=10, color=C["muted"]))
    q = f.horizon(h)
    fig.add_vline(x=q["p50"], line=dict(color=C["red"], width=2), annotation_text="mediana", annotation_position="top right", annotation_font=dict(size=10, color=C["red"]))
    fig.add_vline(x=q["mean"], line=dict(color=C["amber"], width=1, dash="dash"), annotation_text="media", annotation_position="bottom right",
                  annotation_font=dict(size=10, color=C["amber"]))
    _layout(fig, 300, f"Dove può essere il prezzo tra {pe.HZ_NAME[h]}")
    fig.update_xaxes(tickprefix=sym)
    fig.update_yaxes(ticksuffix="%")
    fig.update_layout(bargap=0.02)
    return fig


def _touch_chart(f, price, fut, sym):
    cur = f.touch_curve(price) * 100
    x = f._lv(price)
    end = ((f.C >= x).mean(axis=0) if x >= 0 else (f.C <= x).mean(axis=0)) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fut, y=cur, mode="lines", line=dict(color=C["accent"], width=2.4), name="l'ha toccato almeno una volta",
                             hovertemplate="toccato entro questa data: %{y:.0f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=fut, y=end, mode="lines", line=dict(color=GREY, width=1.6, dash="dot"),
                             name="è oltre il livello in quel giorno", hovertemplate="oltre il livello quel giorno: %{y:.0f}%<extra></extra>"))
    _layout(fig, 280, f"Probabilità di arrivare a {sym}{_it(price, 2)} ({_pct(price / f.spot - 1, 1, True)})", legend=True)
    fig.update_yaxes(ticksuffix="%", range=[0, 100])
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0, font=dict(size=10, color="#CBD5E1")))
    return fig


def _pit_chart(pit, h):
    cnt, _ = np.histogram(pit, bins=10, range=(0, 1))
    fig = go.Figure(go.Bar(x=[f"{i * 10}-{i * 10 + 10}" for i in range(10)], y=cnt / max(cnt.sum(), 1) * 100,
                           marker_color=_hex_rgba(GREY, 0.6), marker_line_width=0,
                           hovertemplate="il prezzo vero è finito in questa fascia nel %{y:.0f}% dei casi<extra></extra>"))
    fig.add_hline(y=10, line=dict(color=C["red"], width=1.5, dash="dash"), annotation_text="ideale 10%", annotation_font=dict(size=10, color=C["red"]))
    _layout(fig, 250, f"Dove è finito il prezzo vero dentro la previsione · {pe.HZ_NAME[h]}")
    fig.update_xaxes(title_text="fascia della previsione (0 = parte più bassa, 100 = più alta)", title_font=dict(size=10))
    fig.update_yaxes(ticksuffix="%")
    return fig


def _timing_chart(T, sym, n=756):
    X = T.iloc[-n:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=X.index, y=X["close"], mode="lines", line=dict(color="#E2E8F0", width=1.4), name="prezzo",
                             hovertemplate=f"{sym}%{{y:,.2f}}<extra></extra>"))
    pl = X["close"].where(X["pull"])
    fig.add_trace(go.Scatter(x=X.index, y=pl, mode="lines", line=dict(color=C["amber"], width=2.2), name="in ritracciamento",
                             hoverinfo="skip", connectgaps=False))
    tri = X[X["tri"]]
    ok = tri[~tri["weak"]]
    wk = tri[tri["weak"]]
    fig.add_trace(go.Scatter(x=ok.index, y=ok["low"] * 0.975, mode="markers", marker=dict(symbol="triangle-up", size=13, color="#FF9F43",
                             line=dict(color="#070B14", width=1)), name="triangolo fine panico",
                             hovertemplate="triangolo · %{x|%d/%m/%Y}<extra></extra>"))
    if len(wk):
        fig.add_trace(go.Scatter(x=wk.index, y=wk["low"] * 0.975, mode="markers", marker=dict(symbol="triangle-up", size=13, color="#64748B",
                                 line=dict(color="#070B14", width=1)), name="triangolo con titolo debole vs settore",
                                 hovertemplate="triangolo (titolo debole) · %{x|%d/%m/%Y}<extra></extra>"))
    _layout(fig, 340, "Ultimi 3 anni: ritracciamenti e triangoli di fine panico", legend=True)
    fig.update_yaxes(tickprefix=sym, side="right")
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="left", x=0, font=dict(size=10, color="#CBD5E1")))
    return fig


# ══════════════════════════════════════════════════════════
#  SEZIONE TIMING
# ══════════════════════════════════════════════════════════
def _render_timing(D, f, sym, name):
    if D.get("vix") is None:
        st.info("Timing non disponibile: manca il VIX.")
        return
    T = tm.compute(D["px"], D["mkt"], D["vix"], D.get("sector"))
    s = tm.state(T)
    H, base = tm.history(T)
    spot = float(T["close"].iloc[-1])
    recent = s["days_since_tri"] is not None and s["days_since_tri"] <= 10
    if recent:
        chg = spot / s["last_tri_price"] - 1
        col = C["green"] if not s["weak"] else C["amber"]
        head = "TRIANGOLO DI FINE PANICO" + (" · OGGI" if s["days_since_tri"] == 0 else f" · {s['days_since_tri']} sedute fa")
        body = (f"Segnale del {s['last_tri_date']:%d/%m/%Y} a {_px(sym, s['last_tri_price'])}; da allora {_pct(chg, 1, True)}. "
                + ("Il mercato è sano: è il caso in cui il segnale ha funzionato meglio nei test." if s["mkt_ok"]
                   else "Attenzione: l'indice è sotto la sua media a 200 giorni, il caso in cui il segnale finisce più spesso in discese lunghe."))
    elif s["in_pull"]:
        col = C["amber"]
        head = f"RITRACCIAMENTO IN CORSO · {_pct(-s['dd'], 1)} dal massimo a 3 mesi · da {s['dur']} sedute"
        body = "Il triangolo non è ancora uscito. Manca: " + "; ".join(s["need"]) + "." if s["need"] else "In attesa del segnale."
    else:
        col = GREY
        head = "NESSUN RITRACCIAMENTO"
        lvl = s["pull_level"]
        body = (f"Il titolo è a {_pct(-s['dd'], 1)} dal massimo a 3 mesi ({_px(sym, s['hi63'])}). Per questo titolo il ritracciamento scatta sotto "
                f"{_px(sym, lvl)} ({_pct(lvl / spot - 1, 1, True)} da qui): è lì che iniziano a contare DNA e triangolo."
                if np.isfinite(lvl) else "Storia insufficiente per calcolare la soglia di ritracciamento (servono 2 anni).")
    st.markdown(f"<div style='border:1px solid {_hex_rgba(col, 0.5)};background:{_hex_rgba(col, 0.07)};border-radius:12px;padding:14px 16px;margin:6px 0 10px'>"
                f"<div style='font-size:0.78rem;font-weight:800;letter-spacing:1.2px;color:{col}'>{head}</div>"
                f"<div style='font-size:0.88rem;color:{C['text']};margin-top:6px;line-height:1.5'>{body}</div></div>", unsafe_allow_html=True)
    chips = [_chip(f"Mercato {'sano' if s['mkt_ok'] else 'sotto la media a 200'}", s["mkt_ok"]),
             _chip(f"Trend del titolo {'sano' if s['trend_ok'] else 'non sano'}", s["trend_ok"]),
             _chip(f"DNA del minimo {s['dna']}/6 oggi · massimo {s['dna10']}/6 negli ultimi 10 giorni", True if s["dna10"] >= 4 else None),
             _chip(f"VIX {_it(s['vix'], 1)} · più alto del {_p0(s['vix_pct'])} dell'ultimo anno", None)]
    if np.isfinite(s["rel_sec"]):
        chips.append(_chip("Titolo debole rispetto al settore" if s["weak"] else "In linea col settore", False if s["weak"] else True))
    st.markdown("".join(chips), unsafe_allow_html=True)

    # cosa dice il motore sulla discesa in corso
    if (s["in_pull"] or recent) and f is not None:
        lowp = s["low_leg"] if np.isfinite(s["low_leg"]) else spot * 0.95
        if lowp < spot * 0.999 and s["hi63"] > spot * 1.001:
            rc = f.race(lowp, s["hi63"], 126)
            _grid([
                _kpi("Torna al massimo a 3 mesi prima di rifare il minimo", _p0(rc["p_high"]), f"massimo {_px(sym, s['hi63'])} · entro 6 mesi · mediana {_days(rc['days_high'])}", C["green"]),
                _kpi("Rifà il minimo della discesa prima", _p0(rc["p_low"]), f"minimo {_px(sym, lowp)} · mediana {_days(rc['days_low'])}", C["red"]),
                _kpi("Nessuno dei due entro 6 mesi", _p0(rc["p_none"]), "resta in mezzo"),
            ], 240)

    n = len(H)
    with st.expander(f"Storico dei triangoli su {name} ({n} segnali) e numeri dei test", expanded=recent):
        if n:
            done = H.dropna(subset=["min2m"])
            nd = len(done)
            own = float(done["min2m"].mean()) if nd else np.nan
            bl = tm.blend(own, nd, tm.POOL["min2m"])
            b_min = float(base["min2m"].mean()) if len(base) else np.nan
            r42, r126 = (float(H["r42"].mean()) if H["r42"].notna().any() else np.nan), (float(H["r126"].mean()) if H["r126"].notna().any() else np.nan)
            b42, b126 = (float(base["r42"].mean()) if len(base) else np.nan), (float(base["r126"].mean()) if len(base) else np.nan)
            md = float(done["more_down"].median()) if nd else np.nan
            _grid([
                _kpi("Ha preso il minimo dei 2 mesi dopo", _p0(own), f"{nd} casi conclusi su questo titolo · giorno qualsiasi di ritracciamento {_p0(b_min)}"),
                _kpi("Stima stabilizzata", _p0(bl), "pochi casi del titolo pesano poco: si combina con i test (46-57%)", C["accent"]),
                _kpi("Rendimento medio a 2 mesi", _pct(r42, 1, True), f"giorno qualsiasi di ritracciamento {_pct(b42, 1, True)}", C["green"] if r42 > 0 else C["red"]),
                _kpi("Rendimento medio a 6 mesi", _pct(r126, 1, True), f"giorno qualsiasi di ritracciamento {_pct(b126, 1, True)}", C["green"] if r126 > 0 else C["red"]),
                _kpi("Dopo l'entrata è sceso ancora (tipico)", _pct(md, 1), "discesa mediana nei 2 mesi dopo il segnale", C["red"]),
            ], 210)
            _plot(_timing_chart(T, sym), f"scn_tim_{name}")
            last = H.tail(12).iloc[::-1]
            rows = [[r["date"].strftime("%d/%m/%Y"), _px(sym, r["price"]), _pct(-r["dd"], 0), f"{int(r['dna'])}/6", "sì" if r["mkt_ok"] else "no",
                     "debole" if r["weak"] else "—", _pct(r["r21"], 1, True), _pct(r["r42"], 1, True), _pct(r["r126"], 1, True),
                     _pct(r["more_down"], 1), "sì" if r["min2m"] == 1 else "no" if r["min2m"] == 0 else "—"] for _, r in last.iterrows()]
            cols = [[None, None, None, None, C["green"] if r["mkt_ok"] else C["red"], C["amber"] if r["weak"] else None,
                     *(C["green"] if (np.isfinite(r[k]) and r[k] > 0) else C["red"] if np.isfinite(r[k]) else None for k in ("r21", "r42", "r126")),
                     C["red"] if np.isfinite(r["more_down"]) else None, C["green"] if r["min2m"] == 1 else None] for _, r in last.iterrows()]
            _table(["Data", "Prezzo", "Dal massimo", "DNA", "Mercato sano", "Settore", "1 mese", "2 mesi", "6 mesi", "Sceso ancora", "Minimo 2 mesi"], rows, colors=cols)
        else:
            _note("Nessun triangolo nella storia disponibile di questo titolo: valgono i numeri dei test qui sotto.")
        _note("<b>Numeri dei test</b> (504 titoli S&P 500, 371 S&P 400, 416 europei, 2007-2026, segnali in mercato sano; "
              "intervallo tra i sei test):")
        R = tm.RESEARCH
        _table(["", "Triangolo", "Giorno qualsiasi del calo"],
               [[v["label"], f"{v['tri'][0] * 100:.0f}-{v['tri'][1] * 100:.0f}%", f"{v['rnd'][0] * 100:.0f}-{v['rnd'][1] * 100:.0f}%"] for v in R.values()],
               colors=[[None, C["green"] if k in ("min2m", "zone") else C["green"] if k == "early" else C["amber"], None] for k in R])
        _note("Il vantaggio è sul <b>quando</b> si entra (più vicino al fondo, metà delle entrate troppo presto), non su quanto sale dopo. "
              "Con il titolo debole rispetto al settore il segnale peggiora (minimo vero 20-21%, discese non recuperate 39-44%). "
              "Obiettivi toccati dopo il triangolo senza stop: +5% nel 90% dei casi, +10% nel 79%, +20% nel 68%; uno stop stretto al −10% dimezza i risultati.")
    return s


# ══════════════════════════════════════════════════════════
#  SEZIONE AFFIDABILITÀ
# ══════════════════════════════════════════════════════════
def _render_reliability(S, name, years):
    _h("Quanto ci ha preso finora su questo titolo",
       f"Il modello è stato fatto girare su <b>{S['n_origins']} date passate</b> di {name} (una al mese, {'ultimo anno' if years < 1.5 else f'ultimi {years:.0f} anni'}), "
       "ogni volta usando solo i dati disponibili quel giorno, e poi confrontato con quello che è successo davvero.")
    rows, cols = [], []
    for h in pe.HZ:
        z = S["hz"].get(h)
        if not z:
            continue
        def cc(v, tgt):
            return C["green"] if abs(v - tgt) <= 0.07 else C["amber"] if abs(v - tgt) <= 0.14 else C["red"]
        pm = float(np.mean(z["pit"]))
        rows.append([pe.HZ_NAME[h], f"{z['n']} ({z['n_indep']} indipendenti)", _p0(z["raw"][80]), _p0(z["oos"][50]), _p0(z["oos"][80]), _p0(z["oos"][95]),
                     f"×{_it(z['scale'], 2)}", f"{pm * 100:.0f}", f"{(1 - z['winkler_model'] / z['winkler_naive']) * 100:+.0f}%"])
        cols.append([None, None, cc(z["raw"][80], 0.8), cc(z["oos"][50], 0.5), cc(z["oos"][80], 0.8), cc(z["oos"][95], 0.95), None,
                     None if abs(pm - 0.5) < 0.08 else C["amber"], C["green"] if z["winkler_model"] < z["winkler_naive"] else C["red"]])
    if rows:
        _table(["Orizzonte", "Previsioni verificate", "Fascia 8 su 10 · grezza", "1 su 2 · corretta", "8 su 10 · corretta", "95% · corretta",
                "Correzione", "Posizione media", "Meglio del metodo semplice"], rows, colors=cols)
        _note("<b>Grezza</b> = il modello così com'è. <b>Corretta</b> = dopo la correzione di ampiezza imparata dagli errori precedenti, "
              "misurata <b>fuori campione</b> (ogni previsione usa solo gli esiti già noti in quel momento): è il numero che conta, ideale 50% / 80% / 95%. "
              "<b>Correzione</b> = quanto vengono allargate (sopra 1) o strette (sotto 1) le fasce di oggi. "
              "<b>Posizione media</b> = dove è caduto in media il prezzo vero dentro la previsione (50 = al centro; sopra 50 = il titolo ha reso più del previsto). "
              "<b>Meglio del metodo semplice</b> = quanto le fasce sono più precise di quelle fatte con la volatilità dell'ultimo anno e una curva a campana.")
        bias = [(h, float(np.mean(S["hz"][h]["pit"]))) for h in pe.HZ if S["hz"].get(h)]
        hb, pb = bias[-1]
        if pb > 0.60:
            st.markdown(f"<div style='border-left:3px solid {C['amber']};padding:8px 12px;font-size:0.84rem;color:{C['text']};background:{_hex_rgba(C['amber'], 0.06)};border-radius:6px'>"
                        f"Negli anni verificati {name} ha reso <b>più</b> di quanto si aspettava la deriva prudente: a {pe.HZ_NAME[hb]} il prezzo vero è caduto in media nella "
                        f"posizione {pb * 100:.0f} su 100. Il modello non proietta in avanti quella sovraperformance, perché i titoli che hanno corso molto "
                        "sono proprio quelli che si scelgono dopo: è una prudenza voluta, non un errore.</div>", unsafe_allow_html=True)
        elif pb < 0.40:
            st.markdown(f"<div style='border-left:3px solid {C['amber']};padding:8px 12px;font-size:0.84rem;color:{C['text']};background:{_hex_rgba(C['amber'], 0.06)};border-radius:6px'>"
                        f"Negli anni verificati {name} ha reso <b>meno</b> di quanto si aspettava la deriva prudente (posizione media {pb * 100:.0f} su 100 a {pe.HZ_NAME[hb]}).</div>",
                        unsafe_allow_html=True)
    if S["touch"]:
        _h("Probabilità di toccare un livello: previste contro reali")
        rows = []
        for (lv, hh), v in S["touch"].items():
            rows.append([f"Toccare {_pct(lv, 0, True)} entro {pe.HZ_NAME[hh]}", str(v["n"]), _p0(v["pred"]), _p0(v["real"]),
                         f"{(v['pred'] - v['real']) * 100:+.0f} punti"])
        _table(["Evento", "Previsioni verificate", "Probabilità media prevista", "Quante volte è successo", "Differenza"], rows)
        _note("Se la differenza è entro una decina di punti, le probabilità di tocco sono affidabili. Con poche previsioni indipendenti "
              "(a 12 mesi ce n'è una all'anno) qualche punto di scarto è normale.")
    hsel = st.radio("Orizzonte del grafico", [h for h in pe.HZ if S["hz"].get(h)], format_func=lambda h: pe.HZ_NAME[h], horizontal=True,
                    key=f"scn_pit_{name}", label_visibility="collapsed") if S["hz"] else None
    if hsel:
        _plot(_pit_chart(S["hz"][hsel]["pit"], hsel), f"scn_pitc_{name}")
        _note("Se il modello è onesto, il prezzo vero cade con la stessa frequenza in ogni decimo della previsione (barre tutte intorno al 10%). "
              "Barre alte ai due estremi = fasce troppo strette; barre alte al centro = fasce troppo larghe; barre alte a destra = il titolo ha reso più del previsto.")


# ══════════════════════════════════════════════════════════
#  SCHEDA
# ══════════════════════════════════════════════════════════
def render_scenari_tab(ticker, data):
    info = (data or {}).get("info") or {}
    cur = info.get("currency") or "USD"
    sym = cur_symbol(cur)
    name = info.get("name") or ticker
    bench, bname = BENCH.get(cur, ("^GSPC", "S&P 500"))
    sector_etf = tm.SECTOR_ETF.get(info.get("sector")) if cur == "USD" else None

    st.markdown("#### 🎲 Scenari a 12 mesi")
    _note("Diecimila futuri possibili del titolo, costruiti con <b>giorni veri della sua storia</b> (rendimento, legame col mercato e ombre delle candele), "
          "con la volatilità che cambia nel tempo e i salti sulle trimestrali. Non dice dove andrà il prezzo: dice <b>quanto è probabile</b> ogni cosa, "
          "e in fondo trovi quante volte queste probabilità si sono rivelate giuste su questo titolo.")
    on_key = f"scn_on_{ticker}"
    if not st.session_state.get(on_key):
        if st.button(f"▶ Calcola gli scenari di {ticker}", key=f"scn_btn_{ticker}", type="primary"):
            st.session_state[on_key] = True
            st.rerun()
        _note("La prima volta servono 10-20 secondi (scarica 15 anni di prezzi e verifica il modello su ~120 date passate), poi resta in memoria.")
        return

    with st.spinner("Scarico i dati (titolo, indice, VIX, settore, trimestrali)…"):
        try:
            D = _load(ticker, bench, sector_etf)
        except Exception as e:
            st.error(f"Dati non disponibili: {e}")
            return
    if D.get("error"):
        st.warning(D["error"])
        return
    try:
        p = pe.make_prep(D["px"], D["mkt"], D["earn"])
    except Exception as e:
        st.warning(str(e))
        return
    rf = D.get("rf_usd") if cur == "USD" and D.get("rf_usd") is not None else RF_DEFAULT.get(cur, 0.03)
    with st.spinner("Verifico il modello sulle date passate di questo titolo…"):
        B = _backtest(ticker, bench, sector_etf, str(p.dates[-1].date()), round(rf, 4))

    # ── vista da una data passata ──
    c1, c2, c3 = st.columns([1.5, 1.2, 1.3])
    with c2:
        past = st.toggle("Simula da una data passata", value=False, key=f"scn_past_{ticker}",
                         help="Per verificare: il modello riparte da quel giorno usando solo i dati disponibili allora, e sul grafico compare cosa è successo davvero.")
    t = p.n - 1
    if past:
        with c3:
            dmin, dmax = p.dates[pe.MIN_OBS].date(), p.dates[-22].date()
            ddef = p.dates[max(pe.MIN_OBS, p.n - 1 - 252)].date()
            dsel = st.date_input("Data di partenza", value=ddef, min_value=dmin, max_value=dmax, key=f"scn_date_{ticker}", format="DD/MM/YYYY")
        t = int(np.clip(p.dates.searchsorted(pd.Timestamp(dsel), side="right") - 1, pe.MIN_OBS, p.n - 22))
    S_all = pe.summarize_backtest(B)
    S_use = pe.summarize_backtest(B, t_cut=t) if past else S_all
    scale = S_use["scale"]

    par_key = f"scn_par_{ticker}_{t}_{p.dates[-1].date()}"
    if par_key not in st.session_state:
        st.session_state[par_key] = pe.fit_at(p, t)
    par = st.session_state[par_key]
    beta = par["beta"]
    dy = float(info.get("dividend_yield") or 0)
    dy = dy if dy < 0.25 else dy / 100
    mu_capm = rf + beta * ERP - dy
    mu_view = None
    iv_now = None
    if not past:
        try:
            from modules.rangeforecast import compute_range_forecast
            rr = compute_range_forecast(ticker)
            if not rr.get("error") and rr.get("view"):
                mu_view = float(rr["view"]["mu"]) - dy
            ivd = rr.get("iv") or {}
            for cal in (30, 60, 15):
                if ivd.get(cal) and 0.03 < float(ivd[cal]) < 3:
                    iv_now = float(ivd[cal])
                    break
        except Exception:
            mu_view = None
    opts = ["Prudente · rendimento teorico", "Neutra · 0%", "Scelgo io"]
    if mu_view is not None:
        opts.insert(1, "Vista NEXUS")
    with c1:
        dsel_mu = st.selectbox("Rendimento atteso a 12 mesi (deriva)", opts, key=f"scn_mu_{ticker}",
                               help="PRUDENTE: tasso senza rischio + beta × premio di mercato (5%), meno il dividendo: è quanto rende in media un titolo con quel rischio. "
                                    "VISTA NEXUS: la stima della scheda Previsione (analisti scontati, valutazione, momentum). NEUTRA: nessuna tendenza. "
                                    "La deriva sposta la mediana, non la larghezza delle fasce.")
    if dsel_mu.startswith("Prudente"):
        mu = mu_capm
    elif dsel_mu.startswith("Vista"):
        mu = mu_view
    elif dsel_mu.startswith("Neutra"):
        mu = 0.0
    else:
        mu = st.number_input("Rendimento atteso a 12 mesi (%)", min_value=-50.0, max_value=100.0, value=round(mu_capm * 100, 1), step=1.0,
                             key=f"scn_mu_c_{ticker}") / 100
    mu = float(np.clip(mu, -0.6, 1.5))

    use_iv = False
    if iv_now is not None:
        use_iv = st.toggle(f"Parti dalla volatilità implicita nelle opzioni ({iv_now * 100:.0f}% annua)", value=False, key=f"scn_iv_{ticker}",
                           help="Le opzioni dicono quanta volatilità si aspetta OGGI il mercato per le prossime settimane (comprese notizie già in calendario, "
                                "come una trimestrale). Acceso: i percorsi partono da quel livello invece che da quello stimato sui prezzi passati; poi la "
                                "volatilità torna comunque verso il suo livello normale. Di solito le opzioni prezzano un po' più volatilità di quella che poi "
                                "si realizza. Questa variante non è verificabile sullo storico (mancano le opzioni del passato): la tabella di affidabilità "
                                "in fondo vale per il modello senza questa opzione.")
    with st.spinner("Simulo 10.000 percorsi…"):
        key = (ticker, str(p.dates[-1].date()), t, round(mu, 4), tuple(round(scale.get(h, 1.0), 3) for h in pe.HZ), round(iv_now, 3) if use_iv else None)
        f = _forecast(key, p, mu, t, scale, D.get("next_earn"), iv_now if use_iv else None)
    spot = f.spot
    H12 = f.horizon(252)

    # ── timing ──
    if not past:
        _h("⏱ Timing · NEXUS Flow", "Lo stato di oggi secondo le regole dell'indicatore: ritracciamento, panico di mercato, triangolo di fine panico.")
        try:
            _render_timing(D, f, sym, name)
        except Exception as e:
            st.info(f"Timing non disponibile: {e}")

    # ── ventaglio ──
    _h("📈 Il ventaglio" + (f" dal {p.dates[t]:%d/%m/%Y}" if past else ""),
       "Linea rossa = mediana (metà dei percorsi sta sopra, metà sotto). Fasce grigie = dove cade 1 percorso su 2, 8 su 10, 9 su 10. "
       "Linee sottili = 50 percorsi d'esempio. Linee gialle verticali = trimestrali attese.")
    realized = None
    if past and t < p.n - 1:
        e = min(p.n - 1, t + f.T)
        realized = (p.dates[t:e + 1], p.c[t:e + 1])
    lv_draw = []
    tgt = info.get("target_mean_price")
    if tgt and not past and 0.3 * spot < tgt < 3 * spot:
        lv_draw.append(("target analisti", float(tgt), _hex_rgba(C["violet"], 0.8)))
    fig, fut = _fan_chart(p, f, sym, lv_draw, realized)
    _plot(fig, f"scn_fan_{ticker}")

    st_ = f.st
    drag = H12["p50"] / spot - 1 - mu
    _grid([
        _kpi("Prezzo di partenza", _px(sym, spot), f"{p.dates[t]:%d/%m/%Y}"),
        _kpi("Mediana a 12 mesi", _px(sym, H12["p50"]), f"{_pct(H12['p50'] / spot - 1, 1, True)} · il caso centrale", C["red"]),
        _kpi("Media a 12 mesi", _px(sym, H12["mean"]), f"{_pct(mu, 1, True)} · il rendimento atteso scelto", C["amber"]),
        _kpi("8 volte su 10 tra", f"{_px(sym, H12['p10'], 0)} – {_px(sym, H12['p90'], 0)}", f"{_pct(H12['p10'] / spot - 1, 0, True)} / {_pct(H12['p90'] / spot - 1, 0, True)} a 12 mesi"),
        _kpi("Probabilità di chiudere sopra oggi", _p0(H12["p_up"]), "tra 12 mesi", C["green"] if H12["p_up"] >= 0.5 else C["red"]),
        _kpi("Volatilità oggi / normale", f"{_pct(st_['vol_now'], 0)} / {_pct(st_['vol_long'], 0)}", "annua · oggi il titolo è " + ("più agitato" if st_["vol_now"] > st_["vol_long"] * 1.1 else "più calmo" if st_["vol_now"] < st_["vol_long"] * 0.9 else "nella norma")),
        _kpi("Beta", _it(beta, 2), f"sensibilità a {bname} · grezzo {_it(par['beta_raw'], 2)}"),
    ] + ([_kpi("Volatilità implicita (opzioni)", _pct(iv_now, 0), ("usata come punto di partenza" if use_iv else
                f"il modello stima {_pct(f.info['vol_model'], 0)}: le opzioni si aspettano " + ("più movimento" if iv_now > f.info["vol_model"] * 1.1
                else "meno movimento" if iv_now < f.info["vol_model"] * 0.9 else "lo stesso movimento")), C["violet"])] if iv_now is not None else []))
    _note(f"<b>Perché la mediana è più bassa della media.</b> Il rendimento atteso ({_pct(mu, 1, True)}) è la media di tutti i percorsi, ma pochi percorsi molto "
          f"fortunati la tirano su: il percorso tipico rende meno, circa {_pct(drag, 1)} l'anno per un titolo con questa volatilità. Più un titolo è volatile, "
          "più questo scarto pesa.")

    if past and realized is not None:
        rows = []
        for h in pe.HZ:
            if t + h <= p.n - 1:
                pc = f.percentile_of(p.c[t + h], h)
                q = f.horizon(h)
                inside = q["p10"] <= p.c[t + h] <= q["p90"]
                rows.append([pe.HZ_NAME[h], p.dates[t + h].strftime("%d/%m/%Y"), _px(sym, p.c[t + h]), _px(sym, q["p50"]),
                             f"{_px(sym, q['p10'], 0)} – {_px(sym, q['p90'], 0)}", f"{pc * 100:.0f}", "sì" if inside else "no"])
        if rows:
            _h("✅ Verifica: cosa è successo davvero")
            _table(["Dopo", "Data", "Prezzo vero", "Mediana prevista", "Fascia 8 su 10 prevista", "Posizione nella previsione (0-100)", "Dentro la fascia"],
                   rows, colors=[[None, None, C["accent"], None, None, None, C["green"] if r[-1] == "sì" else C["red"]] for r in rows])
            _note("Posizione 50 = esattamente al centro; tra 10 e 90 = dentro la fascia '8 su 10'. Una sola data non dimostra nulla: "
                  "la misura seria è la tabella di affidabilità in fondo, su tutte le date.")

    # ── orizzonti ──
    _h("🗓 Orizzonte per orizzonte")
    rows, cols = [], []
    for h in pe.HZ:
        q = f.horizon(h)
        rows.append([pe.HZ_NAME[h], f"{_px(sym, q['p50'])} ({_pct(q['p50'] / spot - 1, 1, True)})", f"{_px(sym, q['p25'], 0)} – {_px(sym, q['p75'], 0)}",
                     f"{_px(sym, q['p10'], 0)} – {_px(sym, q['p90'], 0)}", _p0(q["p_up"]), _p0(q["p_up10"]), _p0(q["p_dn10"]), _p0(q["p_dn20"]),
                     _pct(q["es5"], 0), _pct(q["dd_med"], 0), _pct(q["dd_p10"], 0)])
        cols.append([None, C["red"], None, None, None, C["green"], C["red"], C["red"], C["red"], None, C["red"]])
    _table(["Tra", "Mediana", "1 su 2 tra", "8 su 10 tra", "Sopra oggi", "Oltre +10%", "Sotto −10%", "Sotto −20%", "Media del 5% peggiore",
            "Discesa tipica nel frattempo", "Discesa: 1 caso su 10 oltre"], rows, colors=cols)
    _note("<b>Sopra oggi / oltre / sotto</b> = dove chiude a quella data. <b>Media del 5% peggiore</b> = quanto si perde in media nei 5 casi peggiori su 100. "
          "<b>Discesa nel frattempo</b> = il calo massimo dal picco durante il periodo, anche se poi recupera: è quello che bisogna saper sopportare.")
    hd = st.radio("Distribuzione a", list(pe.HZ), index=3, format_func=lambda h: pe.HZ_NAME[h], horizontal=True, key=f"scn_dist_{ticker}")
    _plot(_dist_chart(f, hd, sym), f"scn_distc_{ticker}")

    # ── livelli ──
    _h("🎯 Livelli: verranno toccati? Quando?",
       "Contano anche i massimi e i minimi di giornata, non solo le chiusure. «Chiude oltre» = a 12 mesi il prezzo è ancora al di là del livello.")
    lv = [("−20%", spot * 0.8), ("−10%", spot * 0.9), ("−5%", spot * 0.95), ("+5%", spot * 1.05), ("+10%", spot * 1.1), ("+20%", spot * 1.2), ("+50%", spot * 1.5)]
    w52h, w52l = float(np.max(p.h[max(0, t - 251):t + 1])), float(np.min(p.l[max(0, t - 251):t + 1]))
    if w52h > spot * 1.005:
        lv.append(("Massimo a 52 settimane", w52h))
    if w52l < spot * 0.995:
        lv.append(("Minimo a 52 settimane", w52l))
    if tgt and not past and 0.3 * spot < tgt < 3 * spot and abs(tgt / spot - 1) > 0.005:
        lv.append(("Target medio analisti", float(tgt)))
    lv.sort(key=lambda x: x[1])
    rows, cols = [], []
    for nm, pr in lv:
        ft = f.first_touch(pr)
        hit = ft <= f.T
        rows.append([nm, _px(sym, pr), _pct(pr / spot - 1, 1, True), *[_p0(f.touch(pr, h)) for h in pe.HZ], _p0(f.end_beyond(pr, 252)),
                     _days(float(np.median(ft[hit]))) if hit.mean() > 0.02 else "—"])
        cc = C["red"] if pr < spot else C["green"]
        cols.append([None, None, cc, None, None, None, cc, None, None])
    _table(["Livello", "Prezzo", "Distanza", "Toccato entro 1 mese", "3 mesi", "6 mesi", "12 mesi", "Chiude oltre a 12 mesi", "Se lo tocca, dopo (mediana)"], rows, colors=cols)
    cA, cB = st.columns([1, 2.4])
    with cA:
        own = st.number_input(f"Un livello a scelta ({sym})", min_value=0.01, value=float(round(spot * 0.9, 2)), step=float(max(round(spot * 0.01, 2), 0.01)),
                              key=f"scn_lv_{ticker}_{t}")
        ft = f.first_touch(own)
        hit = ft <= f.T
        st.markdown(_kpi("Toccato entro 12 mesi", _p0(f.touch(own, 252)), f"entro 3 mesi {_p0(f.touch(own, 63))} · se succede, dopo {_days(float(np.median(ft[hit]))) if hit.any() else '—'}",
                         C["accent"]), unsafe_allow_html=True)
    with cB:
        _plot(_touch_chart(f, own, fut, sym), f"scn_tch_{ticker}")

    # ── comprare più in basso ──
    _h("🪜 Si potrà comprare più in basso?", "Probabilità che il prezzo scenda almeno fino a quel livello (utile per decidere dove mettere un ordine più sotto).")
    bl = f.buy_lower((0.03, 0.05, 0.08, 0.10, 0.15, 0.20), (21, 63, 126))
    _table(["Ordine a", "Prezzo", "Preso entro 1 mese", "Entro 3 mesi", "Entro 6 mesi"],
           [[f"−{d * 100:.0f}%", _px(sym, spot * (1 - d)), _p0(bl[(d, 21)]), _p0(bl[(d, 63)]), _p0(bl[(d, 126)])] for d in (0.03, 0.05, 0.08, 0.10, 0.15, 0.20)])

    # ── operazione ──
    _h("⚖️ Un'operazione con stop e obiettivo", "Quante volte arriva prima l'obiettivo, quante lo stop, e quanto vale in media. Se stop e obiettivo "
       "cadono nello stesso giorno si conta lo stop (ipotesi prudente).")
    k1, k2, k3, k4 = st.columns(4)
    stp = float(max(round(spot * 0.005, 2), 0.01))
    with k1:
        entry = st.number_input(f"Entrata ({sym})", min_value=0.01, value=float(round(spot, 2)), step=stp, key=f"scn_en_{ticker}_{t}",
                                help="Uguale al prezzo di oggi = entri subito. Più bassa = ordine limite: l'operazione parte solo se il prezzo ci arriva.")
    with k2:
        stop = st.number_input(f"Stop ({sym})", min_value=0.01, value=float(round(spot * 0.90, 2)), step=stp, key=f"scn_st_{ticker}_{t}")
    with k3:
        target = st.number_input(f"Obiettivo ({sym})", min_value=0.01, value=float(round(spot * 1.20, 2)), step=stp, key=f"scn_tg_{ticker}_{t}")
    with k4:
        hz = st.selectbox("Entro", list(pe.HZ), index=2, format_func=lambda h: pe.HZ_NAME[h], key=f"scn_hz_{ticker}")
    if entry > spot * 1.0005:
        st.warning("L'entrata è sopra il prezzo di partenza: per un acquisto mettila uguale o più bassa.")
    else:
        if abs(entry / spot - 1) < 0.0005:
            entry = spot
        tr = f.trade(entry, stop, target, hz)
        if tr is None:
            st.warning("Serve stop sotto l'entrata e obiettivo sopra.")
        else:
            evc = C["green"] if tr["ev_r"] > 0.02 else C["red"] if tr["ev_r"] < -0.02 else C["amber"]
            items = []
            if tr["p_fill"] < 0.999:
                items.append(_kpi("L'ordine viene eseguito", _p0(tr["p_fill"]), f"il prezzo scende fino a {_px(sym, entry)} entro {pe.HZ_NAME[hz]}"))
            items += [
                _kpi("Arriva prima l'obiettivo", _p0(tr["p_target"]), f"mediana {_days(tr['days_target'])}", C["green"]),
                _kpi("Arriva prima lo stop", _p0(tr["p_stop"]), f"mediana {_days(tr['days_stop'])}", C["red"]),
                _kpi("Ancora aperta a fine periodo", _p0(tr["p_open"]), f"in media a {_it(tr['open_mean_r'], 2)} R" if np.isfinite(tr["open_mean_r"]) else ""),
                _kpi("Rapporto guadagno / rischio", f"{_it(tr['rr'], 2)} a 1", f"per andare in pari serve l'obiettivo nel {_p0(tr['breakeven'])} dei casi"),
                _kpi("Valore atteso", f"{tr['ev_r']:+.2f} R".replace(".", ","), f"{_pct(tr['ev_pct'], 1, True)} del capitale impegnato, in media per operazione", evc),
            ]
            _grid(items, 200)
            _note(f"<b>R</b> = quanto rischi (la distanza tra entrata e stop: {_pct((entry - stop) / entry, 1)}). Valore atteso positivo non vuol dire vincere spesso: "
                  "vuol dire che, ripetendo molte volte la stessa operazione, i guadagni superano le perdite. Con la deriva «Neutra» il valore atteso è vicino a zero per "
                  "costruzione: stop e obiettivo da soli non creano un vantaggio, lo sposta solo la tendenza del titolo.")

    # ── mercato ──
    _h(f"🌍 E se il mercato va male? ({bname})", "Come finisce il titolo a 12 mesi a seconda di cosa fa l'indice nello stesso periodo.")
    sc, corr = f.market_scenarios(252)
    if sc:
        _table(["Scenario", "Probabilità", "Titolo: mediana", "8 su 10 tra", "Chiude in perdita", "Perde oltre il 20%"],
               [[x["name"], _p0(x["prob"]), _pct(x["med"], 0, True), f"{_pct(x['p10'], 0, True)} / {_pct(x['p90'], 0, True)}", _p0(x["p_loss"]), _p0(x["p_dn20"])] for x in sc],
               colors=[[None, None, C["green"] if x["med"] > 0 else C["red"], None, None, C["red"]] for x in sc])
    rs = f.risk_split(252)
    _grid([
        _kpi("Rischio che viene dal mercato", _p0(rs["market"]), f"quota dell'incertezza a 12 mesi spiegata da {bname}"),
        _kpi("Rischio specifico del titolo", _p0(rs["specific"]), "notizie, settore, esecuzione"),
        _kpi("Rischio dalle trimestrali", _p0(rs["earnings"]), f"{len([d for d in f.info['earn_days'] if d < 252])} trimestrali nei prossimi 12 mesi"),
        _kpi("Legame col mercato a 12 mesi", _it(corr, 2), "correlazione tra il risultato del titolo e quello dell'indice"),
    ], 220)

    # ── affidabilità ──
    yrs = (B["date"].iloc[-1] - B["date"].iloc[0]).days / 365.25 if len(B) > 1 else 0
    _render_reliability(S_all, name, yrs)

    # ── metodo ──
    with st.expander("📖 Come funziona e cosa NON fa (in parole semplici)"):
        gm, ge = par["gm"], par["ge"]
        st.markdown(f"""
**Come costruisce i percorsi**
1. **Due motori di rischio.** Il movimento del titolo è diviso in una parte che viene dal mercato ({bname}, pesata per il beta {_it(beta, 2)}) e una parte solo sua.
2. **Volatilità che cambia.** Dopo giorni agitati ne arrivano altri, poi la volatilità torna verso il suo livello normale; i ribassi la alzano più dei rialzi
   (modello GJR-GARCH; persistenza mercato {_it(gm['pers'], 3)}, titolo {_it(ge['pers'], 3)}).
3. **Giorni veri.** Ogni giorno simulato pesca un giorno reale della storia e ne prende insieme lo shock del mercato, quello del titolo e le ombre della candela:
   così le giornate estreme e il modo in cui il titolo reagisce quando il mercato crolla sono quelli veri, non una curva a campana.
4. **Trimestrali.** I giorni dei risultati sono trattati a parte: nei giorni delle prossime trimestrali il titolo fa un salto pescato dai suoi salti passati ({len(f.st['earn_moves'])} trimestrali in archivio).
5. **Anni calmi e anni agitati.** Il livello di volatilità di un intero anno è incerto: il modello aggiunge quella parte di incertezza che il resto non spiega
   (misurata sullo storico: {_it(f.info['vov'], 2)}).
6. **Correzione sugli errori passati.** Le fasce vengono allargate o strette in base a come sono andate le previsioni precedenti su questo titolo
   (correzioni di oggi: {' · '.join(f"{pe.HZ_NAME[h]} ×{_it(scale.get(h, 1.0), 2)}" for h in pe.HZ)}).

**Cosa NON fa**
- **Non prevede la direzione.** I test fatti (stagionalità, ciclo elettorale, situazioni simili del passato) mostrano che la direzione a 12 mesi non si prevede meglio del caso. La tendenza è quella che scegli tu in alto.
- **Non vede le notizie.** Un evento mai successo prima nella storia del titolo non è nei percorsi.
- **Il passato può non ripetersi.** Se l'azienda cambia natura (acquisizioni, nuovo settore, crisi), la sua storia descrive un titolo diverso.
- **A 12 mesi le verifiche indipendenti sono poche** (una all'anno): la tabella di affidabilità a 1 e 3 mesi è molto più solida di quella a 12.
""")
