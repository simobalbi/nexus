"""
NEXUS — Rischio del singolo titolo
- VaR e CVaR con tre metodi (storico, normale, Cornish-Fisher) su 1 giorno, 1 mese, 1 anno, in % e in valuta
- drawdown: grafico "sott'acqua" e i 5 peggiori episodi con durata e recupero
- distribuzione dei rendimenti contro la curva normale (code spesse, asimmetria)
- rispetto all'indice di riferimento: beta, correlazione, R², up/down capture, rischio specifico
- volatilità e beta nel tempo, mappa dei rendimenti mensili, comportamento nei giorni peggiori del mercato
"""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from scipy.stats import norm

from modules.dcf_pro import C, _it, _pct, _lbl, _layout, _hex_rgba, _f
from modules.portfolio_risk import _cf_quantile, top_drawdowns, drawdowns_html, _kpi, _group, _g
from modules.ticker_tools import cur_symbol

# indice di riferimento in base alla valuta di quotazione
BENCH = {"USD": ("^GSPC", "S&P 500"), "EUR": ("^STOXX50E", "Euro Stoxx 50"), "GBP": ("^FTSE", "FTSE 100"),
         "GBp": ("^FTSE", "FTSE 100"), "JPY": ("^N225", "Nikkei 225"), "KRW": ("^KS11", "KOSPI"), "HKD": ("^HSI", "Hang Seng"),
         "CHF": ("^SSMI", "SMI"), "CAD": ("^GSPTSE", "TSX"), "AUD": ("^AXJO", "ASX 200"), "TWD": ("^TWII", "Taiex"),
         "INR": ("^NSEI", "Nifty 50"), "CNY": ("000001.SS", "Shanghai Composite"), "SEK": ("^OMX", "OMX Stoccolma 30"),
         "DKK": ("^OMXC25", "OMX Copenaghen 25"), "BRL": ("^BVSP", "Bovespa")}
MESI = ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu", "Lug", "Ago", "Set", "Ott", "Nov", "Dic"]


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _bench_series(sym):
    try:
        h = yf.Ticker(sym).history(period="5y")["Close"].dropna()
        idx = pd.to_datetime(h.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        h.index = idx.normalize()
        return h
    except Exception:
        return None


def _series(data):
    px = data.get("prices") or {}
    d, c = px.get("dates") or [], px.get("closes") or []
    if len(d) < 60 or len(d) != len(c):
        return None
    s = pd.Series(c, index=pd.to_datetime(d), dtype=float).dropna()
    s = s[s > 0]
    return s[~s.index.duplicated()].sort_index()


# ══════════════════════════════════════════════════════════════════
#  CALCOLI
# ══════════════════════════════════════════════════════════════════
def var_table(r):
    """VaR/CVaR (rendimenti, negativi = perdite) per metodo × confidenza × orizzonte."""
    r = r.dropna()
    nav = (1 + r).cumprod()
    mu, sd, S, K = r.mean(), r.std(), r.skew(), r.kurt()
    out = {}
    for conf in (0.95, 0.99):
        a = 1 - conf
        rows = {"Storico": {}, "Normale": {}, "Cornish-Fisher": {}}
        for hz, n in (("1g", 1), ("1m", 21), ("1a", 252)):
            x = r.values if n == 1 else (nav.shift(-n) / nav - 1).dropna().values
            if len(x) >= max(60, 2 * n):
                v = np.percentile(x, a * 100)
                rows["Storico"][hz] = (v, x[x <= v].mean())
            else:
                rows["Storico"][hz] = (np.nan, np.nan)
            mh, sh = mu * n, sd * math.sqrt(n)
            v = mh + norm.ppf(a) * sh
            rows["Normale"][hz] = (max(v, -0.99), max(mh - sh * norm.pdf(norm.ppf(a)) / a, -0.99))
            Sh, Kh = S / math.sqrt(n), K / n
            v = _cf_quantile(a, mh, sh, Sh, Kh)
            grid = np.linspace(a / 400, a, 400)
            cv = float(np.mean(_cf_quantile(grid, mh, sh, Sh, Kh)))
            rows["Cornish-Fisher"][hz] = (max(v, -0.99), max(cv, -0.99))
        for m, row in rows.items():
            out[(m, conf)] = row
    return out


def metrics(s, b):
    r = s.pct_change().dropna()
    yrs = len(r) / 252
    out = dict(years=yrs, start=s.index[0])
    out["cagr"] = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1 if yrs > 0.5 else np.nan
    out["vol"] = r.std() * math.sqrt(252)
    out["vol1y"] = r.tail(252).std() * math.sqrt(252)
    out["vol3m"] = r.tail(63).std() * math.sqrt(252)
    neg = r[r < 0]
    out["downside"] = math.sqrt((neg ** 2).sum() / len(r)) * math.sqrt(252)
    dd = s / s.cummax() - 1
    out.update(mdd=dd.min(), cur_dd=dd.iloc[-1], underwater=float((dd < 0).mean()), ulcer=float(np.sqrt((dd ** 2).mean())))
    out.update(skew=float(r.skew()), kurt=float(r.kurt()))
    z = (r - r.mean()) / r.std()
    out["tails"] = float((np.abs(z) > 3).mean())
    out["tails_x"] = out["tails"] / 0.0027
    out.update(best_d=r.max(), worst_d=r.min(), pos_d=float((r > 0).mean()))
    m = s.resample("ME").last().pct_change().dropna()
    out.update(best_m=m.max() if len(m) else np.nan, worst_m=m.min() if len(m) else np.nan, pos_m=float((m > 0).mean()) if len(m) else np.nan)
    if b is not None and len(b) > 120:
        b = b.reindex(s.index).ffill().dropna()
        rb = b.pct_change().dropna()
        j = r.index.intersection(rb.index)
        rs, rb = r.loc[j], rb.loc[j]
        if len(j) > 120 and rb.var() > 0:
            beta = float(np.cov(rs, rb)[0, 1] / rb.var())
            corr = float(np.corrcoef(rs, rb)[0, 1])
            resid = rs - beta * rb
            ms = s.resample("ME").last().pct_change().dropna()
            mb = b.resample("ME").last().pct_change().dropna()
            jj = ms.index.intersection(mb.index)
            up, dn = mb.loc[jj] > 0, mb.loc[jj] < 0
            # rendimento del titolo nei 10 giorni peggiori del mercato
            worst = rb.nsmallest(10)
            b_yrs = len(rb) / 252
            out.update(beta=beta, corr=corr, r2=corr ** 2, idio=float(resid.std() * math.sqrt(252)),
                       idio_share=float(resid.var() / rs.var()) if rs.var() > 0 else np.nan,
                       up_cap=float(ms.loc[jj][up].mean() / mb.loc[jj][up].mean()) if up.any() else np.nan,
                       down_cap=float(ms.loc[jj][dn].mean() / mb.loc[jj][dn].mean()) if dn.any() else np.nan,
                       batting=float((ms.loc[jj] > mb.loc[jj]).mean()) if len(jj) else np.nan,
                       crash_stock=float(rs.loc[worst.index].mean()), crash_mkt=float(worst.mean()),
                       b_vol=float(rb.std() * math.sqrt(252)), b_mdd=float((b / b.cummax() - 1).min()),
                       b_cagr=(b.iloc[-1] / b.iloc[0]) ** (1 / b_yrs) - 1 if b_yrs > 0.5 else np.nan,
                       beta_up=float(np.polyfit(rb[rb > 0], rs[rb > 0], 1)[0]) if (rb > 0).sum() > 30 else np.nan,
                       beta_dn=float(np.polyfit(rb[rb < 0], rs[rb < 0], 1)[0]) if (rb < 0).sum() > 30 else np.nan)
    return out


# ══════════════════════════════════════════════════════════════════
#  GRAFICI E TABELLE
# ══════════════════════════════════════════════════════════════════
def _money(x, sym):
    if x is None or not np.isfinite(x):
        return "—"
    return ("−" if x < 0 else "") + f"{sym}{_it(abs(x), 0)}"


def var_table_html(T, amount, sym, years):
    cols = [("1g", "1 giorno"), ("1m", "1 mese"), ("1a", "1 anno")]
    th = (f"<th style='padding:8px 10px;text-align:left;font-size:0.66rem;color:{C['dim']};text-transform:uppercase;letter-spacing:1px'>Metodo</th>"
          + "".join(f"<th colspan='2' style='padding:8px 10px;text-align:center;font-size:0.66rem;color:{C['dim']};text-transform:uppercase;"
                    f"letter-spacing:1px;border-left:1px solid {C['border']}'>{lab}</th>" for _, lab in cols))
    th2 = ("<th></th>" + "".join(f"<th style='padding:4px 10px;text-align:right;font-size:0.64rem;color:{C['muted']};border-left:1px solid {C['border']}'>VaR</th>"
                                 f"<th style='padding:4px 10px;text-align:right;font-size:0.64rem;color:{C['muted']}'>CVaR</th>" for _ in cols))
    desc = {"Storico": "quello che è successo davvero", "Normale": "ipotesi classica a campana (sottostima le code)",
            "Cornish-Fisher": "normale corretta per asimmetria e code spesse"}
    rows = ""
    for meth in ("Storico", "Normale", "Cornish-Fisher"):
        for conf in (0.95, 0.99):
            r = T[(meth, conf)]
            cells = ""
            for hz, _ in cols:
                v, cv = r[hz]
                for j, x in enumerate((v, cv)):
                    bl = ("border-left:1px solid " + C["border"]) if j == 0 else ""
                    if x is None or not np.isfinite(x):
                        cells += f"<td style='padding:7px 10px;text-align:right;color:{C['dim']};{bl}'>—</td>"
                    else:
                        cells += (f"<td style='padding:7px 10px;text-align:right;font-family:JetBrains Mono,monospace;font-size:0.8rem;{bl}'>"
                                  f"<span style='color:{C['red'] if j else '#A3ACBD'}'>{_pct(x, 1)}</span>"
                                  f"<div style='font-size:0.7rem;color:{C['muted']}'>{_money(x * amount, sym)}</div></td>")
            first = conf == 0.95
            rows += (f"<tr style='border-top:1px solid {C['border'] if first else 'transparent'}'>"
                     f"<td style='padding:7px 10px;font-size:0.82rem;color:{C['text']}'>"
                     + (f"<b>{meth}</b> <span style='color:{C['muted']}'>· {int(conf * 100)}%</span><div style='font-size:0.68rem;color:{C['dim']}'>{desc[meth]}</div>"
                        if first else f"<span style='color:{C['muted']}'>{meth} · {int(conf * 100)}%</span>")
                     + f"</td>{cells}</tr>")
    return (f"<div style='overflow-x:auto;background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:6px 8px'>"
            f"<table style='width:100%;border-collapse:collapse'><thead><tr>{th}</tr><tr>{th2}</tr></thead><tbody>{rows}</tbody></table></div>"
            f"<div style='font-size:0.74rem;color:{C['dim']};margin-top:6px'>VaR = perdita che si supera solo nel 5% (o 1%) dei casi · "
            f"CVaR = perdita media in quei casi peggiori · importi su {sym}{_it(amount, 0)} investiti · "
            f"calcolato su {_it(years, 1)} anni di prezzi giornalieri</div>")


def chart_underwater(s, sym, name):
    dd = (s / s.cummax() - 1) * 100
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=C["accent"], width=1.6), name="Prezzo",
                             hovertemplate=f"%{{x|%d/%m/%Y}}<br>{sym}%{{y:,.2f}}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=s.index, y=s.cummax().values, mode="lines", line=dict(color=C["dim"], width=1, dash="dot"),
                             name="Massimo precedente", hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, mode="lines", fill="tozeroy", line=dict(color=C["red"], width=1),
                             fillcolor=_hex_rgba(C["red"], 0.25), name="Drawdown",
                             hovertemplate="%{x|%d/%m/%Y}<br>%{y:.1f}% dal massimo<extra></extra>"), 2, 1)
    i = int(np.argmin(dd.values))
    fig.add_annotation(x=dd.index[i], y=dd.values[i], text=f"<b>{dd.values[i]:.1f}%</b>", showarrow=True, arrowhead=0, ax=0, ay=18,
                       font=dict(color=C["red"], size=11), row=2, col=1)
    _layout(fig, 470, f"{name} · prezzo e distanza dal massimo (drawdown)", legend=False)
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    fig.update_yaxes(tickprefix=sym.strip() if len(sym.strip()) <= 2 else "", row=1, col=1)
    return fig


def chart_dist(r, T):
    x = r.dropna().values * 100
    lo, hi = np.percentile(x, 0.2), np.percentile(x, 99.8)
    edges = np.linspace(lo, hi, 71)
    cnt, _ = np.histogram(np.clip(x, lo, hi), bins=edges)
    ctr = (edges[:-1] + edges[1:]) / 2
    dens = cnt / max(cnt.sum(), 1) / (edges[1] - edges[0])
    mu, sd = x.mean(), x.std()
    v95, v99 = T[("Storico", 0.95)]["1g"][0] * 100, T[("Storico", 0.99)]["1g"][0] * 100
    cols = [_hex_rgba(C["red"] if c <= v95 else (C["green"] if c > 0 else "#64748B"), 0.8) for c in ctr]
    fig = go.Figure(go.Bar(x=ctr, y=dens, width=(edges[1] - edges[0]) * 0.95, marker=dict(color=cols, line=dict(width=0)),
                           name="Rendimenti reali", hovertemplate="%{x:.2f}%<extra></extra>"))
    xx = np.linspace(lo, hi, 300)
    fig.add_trace(go.Scatter(x=xx, y=norm.pdf(xx, mu, sd), mode="lines", name="Curva normale",
                             line=dict(color=C["amber"], width=2, dash="dot")))
    ymax = dens.max() * 1.2
    for v, lab, yy in ((v95, "VaR 95%", 0.95), (v99, "VaR 99%", 0.8)):
        fig.add_vline(x=v, line=dict(color=C["red"], width=1.4, dash="dash"))
        fig.add_annotation(x=v, y=ymax * yy, text=f"<b>{lab}</b> {v:.2f}%", showarrow=False, xanchor="right", xshift=-4,
                           font=dict(size=11, color=C["red"]), bgcolor="rgba(15,23,42,0.85)")
    fig.update_yaxes(showticklabels=False, range=[0, ymax])
    fig.update_xaxes(ticksuffix="%")
    _layout(fig, 360, "Rendimenti giornalieri vs curva normale", legend=True)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, font=dict(color=C["muted"], size=11)), margin_b=50)
    return fig


def chart_rolling(s, b, bname):
    r = s.pct_change()
    vol = r.rolling(63).std() * math.sqrt(252) * 100
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=vol.index, y=vol.values, mode="lines", name="Volatilità 3 mesi (asse sx)",
                             line=dict(color=C["violet"], width=1.6), hovertemplate="%{x|%d/%m/%Y}<br>%{y:.0f}%<extra></extra>"),
                  secondary_y=False)
    if b is not None:
        rb = b.reindex(s.index).ffill().pct_change()
        beta = r.rolling(252).cov(rb) / rb.rolling(252).var()
        fig.add_trace(go.Scatter(x=beta.index, y=beta.values, mode="lines", name=f"Beta 1 anno vs {bname} (asse dx)",
                                 line=dict(color=C["amber"], width=1.6), hovertemplate="%{x|%d/%m/%Y}<br>beta %{y:.2f}<extra></extra>"),
                      secondary_y=True)
        fig.add_hline(y=1, line=dict(color=C["dim"], width=1, dash="dot"), secondary_y=True)
    _layout(fig, 340, "Rischio nel tempo: volatilità e beta", legend=True)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, font=dict(color=C["muted"], size=11)), margin_b=50)
    fig.update_yaxes(ticksuffix="%", secondary_y=False)
    fig.update_yaxes(showgrid=False, secondary_y=True, tickfont=dict(color=C["amber"]))
    return fig


def chart_monthly(s):
    m = s.resample("ME").last().pct_change().dropna() * 100
    if m.empty:
        return None
    years = sorted(set(m.index.year))
    Z = np.full((len(years), 13), np.nan)
    for d, v in m.items():
        Z[years.index(d.year), d.month - 1] = v
    ys = s.resample("YE").last()
    first = s.iloc[0]
    for i, y in enumerate(years):
        end = ys[ys.index.year == y]
        prev = ys[ys.index.year == y - 1]
        base = prev.iloc[0] if len(prev) else first
        if len(end):
            Z[i, 12] = (end.iloc[0] / base - 1) * 100
    txt = [[("" if not np.isfinite(v) else f"{v:+.1f}") for v in row] for row in Z]
    lim = np.nanpercentile(np.abs(Z[:, :12]), 95) if np.isfinite(Z[:, :12]).any() else 10
    fig = go.Figure(go.Heatmap(z=Z, x=MESI + ["Anno"], y=[str(y) for y in years], text=txt, texttemplate="%{text}",
                               textfont=dict(size=10, color="#F8FAFC"), zmid=0, zmin=-lim, zmax=lim, xgap=2, ygap=2,
                               colorscale=[[0, "#6B7689"], [0.5, "#131B2C"], [1, "#5E80F0"]], showscale=False,
                               hovertemplate="%{y} %{x}: %{z:+.1f}%<extra></extra>"))
    _layout(fig, 70 + 30 * len(years), "Rendimenti mensili (%)")
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    fig.update_xaxes(showgrid=False, side="top")
    fig.update_layout(margin_t=80)
    return fig


# ══════════════════════════════════════════════════════════════════
#  PAGINA
# ══════════════════════════════════════════════════════════════════
def render_risk_tab(ticker, data):
    info = data.get("info") or {}
    s = _series(data)
    if s is None:
        st.warning("Storico prezzi insufficiente per l'analisi del rischio.")
        return
    cur = info.get("currency") or "USD"
    sym = cur_symbol(cur)
    bsym, bname = BENCH.get(cur, ("^GSPC", "S&P 500"))
    b = _bench_series(bsym)
    if b is None or len(b) < 120:
        bsym, bname = "^GSPC", "S&P 500"
        b = _bench_series(bsym)
    r = s.pct_change().dropna()
    T = var_table(r)
    M = metrics(s, b)
    name = info.get("name") or ticker

    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown(f"<div style='font-size:0.86rem;color:{C['muted']};padding-top:6px'>Rischio misurato su <b style='color:{C['text']}'>"
                    f"{_it(M['years'], 1)} anni</b> di prezzi giornalieri · indice di riferimento: <b style='color:{C['text']}'>{bname}</b>"
                    f" (stessa valuta del titolo)</div>", unsafe_allow_html=True)
    with c2:
        amount = st.number_input(f"Importo investito ({cur})", min_value=100.0, value=10000.0, step=1000.0, key=f"risk_amt_{ticker}")

    has_b = "beta" in M
    rend = [
        _kpi("Rendimento annuo (CAGR)", _pct(M["cagr"], 1, True), f"{bname} {_pct(M.get('b_cagr'), 1, True)}" if has_b else "", _g(M["cagr"])),
        _kpi("Mese migliore / peggiore", f"{_pct(M['best_m'], 1, True)} / {_pct(M['worst_m'], 1, True)}", "rendimenti mensili"),
        _kpi("Giorno migliore / peggiore", f"{_pct(M['best_d'], 1, True)} / {_pct(M['worst_d'], 1, True)}", "rendimenti giornalieri"),
        _kpi("Mesi positivi", _pct(M["pos_m"], 0), "quota di mesi in guadagno"),
    ]
    risk = [
        _kpi("Volatilità annua", _pct(M["vol1y"], 1), f"ultimi 3 mesi {_pct(M['vol3m'], 0)} · intero periodo {_pct(M['vol'], 0)}"),
        _kpi("Downside deviation", _pct(M["downside"], 1), "volatilità dei soli ribassi"),
        _kpi("Max drawdown", _pct(M["mdd"], 1), f"{bname} {_pct(M.get('b_mdd'), 1)}" if has_b else "", C["red"]),
        _kpi("Drawdown attuale", _pct(M["cur_dd"], 1), "distanza dal massimo", C["red"] if M["cur_dd"] < -0.1 else C["text"]),
        _kpi("VaR 95% · 1 giorno", _pct(T[("Storico", 0.95)]["1g"][0], 2), f"{_money(T[('Storico', 0.95)]['1g'][0] * amount, sym)} su {sym}{_it(amount, 0)}", C["red"]),
        _kpi("CVaR 95% · 1 giorno", _pct(T[("Storico", 0.95)]["1g"][1], 2), "perdita media oltre il VaR", C["red"]),
        _kpi("Ulcer index", _pct(M["ulcer"], 1), "profondità e durata dei cali"),
        _kpi("Tempo sotto il massimo", _pct(M["underwater"], 0), "quota di giorni in drawdown"),
    ]
    mk = []
    if has_b:
        mk = [
            _kpi("Beta", _it(M["beta"], 2), f"rialzi {_it(M['beta_up'], 2)} · ribassi {_it(M['beta_dn'], 2)}",
                 C["red"] if M["beta"] > 1.4 else C["text"]),
            _kpi("Correlazione / R²", f"{_it(M['corr'], 2)} / {_it(M['r2'], 2)}", f"quanto {bname} spiega il titolo"),
            _kpi("Rischio specifico", _pct(M["idio_share"], 0), f"volatilità propria {_pct(M['idio'], 0)} (diversificabile)"),
            _kpi("Up / down capture", f"{_it(M['up_cap'] * 100, 0)}% / {_it(M['down_cap'] * 100, 0)}%", "quota di rialzi / ribassi catturati"),
            _kpi("Batting average", _pct(M["batting"], 0), f"mesi sopra {bname}", _g(M["batting"], 0.5)),
            _kpi("Nei 10 giorni peggiori del mercato", _pct(M["crash_stock"], 1, True), f"{bname} in media {_pct(M['crash_mkt'], 1, True)}",
                 C["red"] if M["crash_stock"] < M["crash_mkt"] else C["green"]),
        ]
    dist = [
        _kpi("Asimmetria (skewness)", _it(M["skew"], 2), "negativa = crolli più ampi dei rialzi", _g(M["skew"])),
        _kpi("Curtosi in eccesso", _it(M["kurt"], 2), "0 = normale · alta = code spesse", C["red"] if M["kurt"] > 3 else C["text"]),
        _kpi("Eventi estremi (oltre 3σ)", _pct(M["tails"], 2), f"{_it(M['tails_x'], 1)} volte la curva normale",
             C["red"] if M["tails_x"] > 2 else C["text"]),
    ]
    st.markdown(_group("Rendimento", "📈", rend, C["green"]) + _group("Rischio", "🛡️", risk, C["red"])
                + (_group(f"Rispetto a {bname}", "🎯", mk, C["amber"]) if mk else "")
                + _group("Forma della distribuzione", "📐", dist, C["violet"]), unsafe_allow_html=True)

    st.markdown(f"<div style='margin:22px 0 8px;font-size:0.95rem;font-weight:700;color:{C['text']}'>Quanto posso perdere? VaR e CVaR con tre metodi</div>",
                unsafe_allow_html=True)
    st.markdown(var_table_html(T, amount, sym, M["years"]), unsafe_allow_html=True)
    try:
        from modules.nexus_formule import card_var
        card_var(T, sym, amount)
    except Exception:
        pass
    vs = T[("Storico", 0.99)]["1g"][0]
    vn = T[("Normale", 0.99)]["1g"][0]
    if np.isfinite(vs) and np.isfinite(vn) and vs < vn * 1.15:
        st.caption(f"Il VaR 99% storico ({_pct(vs, 2)}) è più severo di quello 'normale' ({_pct(vn, 2)}): le code di questo titolo sono più spesse "
                   "di una campana. Per i giorni davvero brutti, fidati più dello storico e di Cornish-Fisher.")

    st.plotly_chart(chart_underwater(s, sym, name), use_container_width=True, config={"displayModeBar": False})
    st.markdown(f"<div style='margin:6px 0 8px;font-size:0.95rem;font-weight:700;color:{C['text']}'>I 5 peggiori drawdown</div>",
                unsafe_allow_html=True)
    st.markdown(drawdowns_html(top_drawdowns(s / s.iloc[0], 5)), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_dist(r, T), use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.plotly_chart(chart_rolling(s, b, bname), use_container_width=True, config={"displayModeBar": False})
    fig = chart_monthly(s)
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
