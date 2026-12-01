"""
NEXUS — Portfolio Lab Pro (blocco 1: motore in euro + analisi storica corretta)

- Inserisci solo i ticker: partono in parti uguali, i pesi si modificano dopo.
- Tutti i prezzi convertiti in EUR (effetto cambio separato da quello del titolo).
- Ribilanciamento mensile ai pesi obiettivo (più realistico del ribilanciamento giornaliero).
- Rendimenti annualizzati come CAGR, non media aritmetica × 252.
- Risk-free in euro letto dal mercato (ETF €STR XEON), benchmark europei.
- Stress test sui prezzi reali dei periodi di crisi; stima con il beta solo per i titoli non quotati allora.
- Risultati salvati in session_state: le interazioni non cancellano più l'analisi.
"""

import math
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf

try:
    from modules.dcf_pro import C, _it, _pct, _card, _lbl, _layout, _hex_rgba
    from modules import dcf_pro as D
    from modules import portfolio_forward as F
    from modules import portfolio_risk as RK
    from modules import portfolio_glossary as PG
except Exception:  # esecuzione fuori dal pacchetto
    from dcf_pro import C, _it, _pct, _card, _lbl, _layout, _hex_rgba
    import dcf_pro as D
    import portfolio_forward as F
    import portfolio_risk as RK
    import portfolio_glossary as PG

BENCHMARKS = {
    "MSCI World (SWDA)": "SWDA.MI",
    "FTSE All-World (VWCE)": "VWCE.DE",
    "S&P 500 in euro (CSSPX)": "CSSPX.MI",
    "Nasdaq 100 in euro (CSNDX)": "CSNDX.MI",
    "STOXX Europe 600 (EXSA)": "EXSA.DE",
    "FTSE MIB (CSMIB)": "CSMIB.MI",
}
PERIODS = {"1 anno": 1, "3 anni": 3, "5 anni": 5}

STRESS = [  # nome, inizio, fine
    ("Crisi finanziaria 2008-09", "2007-10-09", "2009-03-09"),
    ("Crisi del debito euro 2011", "2011-07-07", "2011-10-03"),
    ("Svalutazione yuan, ago 2015", "2015-08-10", "2015-08-25"),
    ("Rialzo tassi Fed, Q4 2018", "2018-09-20", "2018-12-24"),
    ("Crollo Covid 2020", "2020-02-19", "2020-03-23"),
    ("Inflazione e tassi 2022", "2022-01-03", "2022-10-12"),
    ("Carry trade yen, ago 2024", "2024-07-16", "2024-08-05"),
    ("Dazi USA, apr 2025", "2025-04-02", "2025-04-08"),
]
MARKET_PROXY = "^GSPC"   # per stimare i titoli che non erano quotati durante una crisi


# ══════════════════════════════════════════════════════════════════
#  DATI
# ══════════════════════════════════════════════════════════════════
def parse_tickers(text):
    """Accetta ticker separati da virgola, spazio o a capo; ignora eventuali pesi 'TICKER:10'."""
    out = []
    for tok in re.split(r"[,\s;]+", text or ""):
        tok = tok.strip().upper()
        if not tok:
            continue
        tok = tok.split(":")[0].split("=")[0]
        if tok and tok not in out:
            out.append(tok)
    return out


def _close_frame(raw, tickers):
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        df = raw["Close"] if "Close" in lvl0 else raw.xs("Close", axis=1, level=1)
    else:
        df = raw[["Close"]].rename(columns={"Close": tickers[0]}) if "Close" in raw.columns else raw
    if isinstance(df, pd.Series):
        df = df.to_frame(tickers[0])
    df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
    return df.sort_index()


def _currency(t):
    cur = None
    try:
        cur = yf.Ticker(t).fast_info.get("currency")
    except Exception:
        pass
    if not cur:
        try:
            cur = (yf.Ticker(t).info or {}).get("currency")
        except Exception:
            pass
    return cur or "USD"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_market(tickers, bench, start="2007-01-01"):
    """Prezzi locali e in EUR (da `start`), valute, cambi, proxy di mercato e risk-free in euro."""
    tickers = list(tickers)
    allt = tickers + [bench, MARKET_PROXY]
    raw = yf.download(allt, start=start, auto_adjust=True, progress=False, threads=True)
    px = _close_frame(raw, allt)

    ccy, scale = {}, {}
    for t in allt:
        c = _currency(t)
        if c in ("GBp", "GBX", "GBx"):            # Londra quota in pence
            ccy[t], scale[t] = "GBP", 0.01
        elif c == "ILA":                           # Tel Aviv in agorot
            ccy[t], scale[t] = "ILS", 0.01
        else:
            ccy[t], scale[t] = c.upper(), 1.0

    need = sorted({c for c in ccy.values() if c != "EUR"})
    fx = pd.DataFrame(index=px.index)
    if need:
        pairs = [f"EUR{c}=X" for c in need]
        fx_raw = _close_frame(yf.download(pairs, start=start, auto_adjust=True, progress=False), pairs)
        for c, p in zip(need, pairs):
            if p in fx_raw.columns:
                fx[c] = fx_raw[p]
    fx = fx.reindex(px.index.union(fx.index)).sort_index().ffill()

    local, eur = pd.DataFrame(index=px.index), pd.DataFrame(index=px.index)
    missing = []
    for t in allt:
        if t not in px.columns or px[t].dropna().empty:
            missing.append(t)
            continue
        s = px[t] * scale[t]
        local[t] = s
        c = ccy[t]
        if c == "EUR":
            eur[t] = s
        elif c in fx.columns:
            eur[t] = s / fx[c].reindex(s.index).ffill()      # EURxxx = unità di valuta per 1 €
        else:
            missing.append(t)

    # risk-free in euro: rendimento dell'ultimo anno dell'ETF sul tasso €STR (XEON), fallback 2%
    rf = 0.02
    try:
        x = _close_frame(yf.download("XEON.DE", period="13mo", auto_adjust=True, progress=False), ["XEON.DE"])
        x = x.iloc[:, 0].dropna()
        if len(x) > 200:
            r = float(x.iloc[-1] / x[x.index <= x.index[-1] - pd.DateOffset(years=1)].iloc[-1] - 1)
            if -0.01 < r < 0.08:
                rf = r
    except Exception:
        pass
    return dict(local=local, eur=eur, ccy=ccy, missing=[m for m in missing if m not in (MARKET_PROXY,)], rf=rf)


# ══════════════════════════════════════════════════════════════════
#  CALCOLI
# ══════════════════════════════════════════════════════════════════
def _window(df, years):
    end = df.index.max()
    return df[df.index >= end - pd.DateOffset(years=years)]


def simulate_nav(R_eur, R_loc, w):
    """NAV con ribilanciamento mensile + contributi per titolo (prezzo e cambio)."""
    tick = list(R_eur.columns)
    n = len(tick)
    w = np.asarray(w, float)
    h = w.copy()
    nav, navs = 1.0, []
    C_tot, C_fx, rp = [], [], []
    month = None
    re_, rl = R_eur.values, R_loc.values
    for k, d in enumerate(R_eur.index):
        if d.month != month:
            h = nav * w
            month = d.month
        r_e, r_l = re_[k], rl[k]
        ct, cf = h * r_e / nav, h * (r_e - r_l) / nav
        C_tot.append(ct); C_fx.append(cf); rp.append(ct.sum())
        h = h * (1 + r_e)
        nav = h.sum()
        navs.append(nav)
    nav_s = pd.Series(navs, index=R_eur.index)
    # collegamento dei contributi giornalieri con il metodo di Cariño: la somma dà esattamente il rendimento totale
    total = nav - 1
    rp = np.array(rp)
    kt = np.where(np.abs(rp) > 1e-12, np.log1p(rp) / np.where(rp == 0, 1, rp), 1.0)
    K = math.log1p(total) / total if abs(total) > 1e-12 else 1.0
    wgt = kt / K
    contrib = pd.DataFrame({"totale": (np.array(C_tot) * wgt[:, None]).sum(axis=0),
                            "cambio": (np.array(C_fx) * wgt[:, None]).sum(axis=0)}, index=tick)
    contrib["prezzo"] = contrib["totale"] - contrib["cambio"]
    return nav_s, contrib


def shrink_cov(R):
    """Covarianza con shrinkage verso correlazione costante (Ledoit-Wolf semplificato), annualizzata."""
    S = R.cov().values * 252
    sd = np.sqrt(np.diag(S))
    corr = R.corr().values
    n = len(sd)
    rbar = (corr.sum() - n) / (n * (n - 1)) if n > 1 else 0
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, sd ** 2)
    delta = 0.3
    return delta * F + (1 - delta) * S


def stats(nav, rf, bench_nav=None):
    r = nav.pct_change().dropna()
    yrs = len(r) / 252
    cagr = nav.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    vol = r.std() * np.sqrt(252)
    down = r[r < 0].std() * np.sqrt(252)
    dd = nav / nav.cummax() - 1
    mdd = dd.min()
    out = dict(cagr=cagr, vol=vol, sharpe=(cagr - rf) / vol if vol > 0 else np.nan,
               sortino=(cagr - rf) / down if down > 0 else np.nan, mdd=mdd,
               calmar=cagr / abs(mdd) if mdd < 0 else np.nan, total=nav.iloc[-1] - 1, dd=dd)
    m = nav.resample("ME").last().pct_change().dropna()
    out["best_m"], out["worst_m"] = (m.max(), m.min()) if len(m) else (np.nan, np.nan)
    out["pos_m"] = (m > 0).mean() if len(m) else np.nan
    # VaR/CVaR storici: 1 giorno e 1 mese (rendimenti a 21 giorni sovrapposti, non √21)
    r21 = (nav.shift(-21) / nav - 1).dropna()
    for lab, q in (("95", 5), ("99", 1)):
        v1 = np.percentile(r, q)
        out[f"var1d_{lab}"], out[f"cvar1d_{lab}"] = v1, r[r <= v1].mean()
        if len(r21) > 30:
            v21 = np.percentile(r21, q)
            out[f"var1m_{lab}"], out[f"cvar1m_{lab}"] = v21, r21[r21 <= v21].mean()
    if bench_nav is not None:
        b = bench_nav.reindex(nav.index).ffill().pct_change().dropna()
        j = r.index.intersection(b.index)
        rp, rb = r.loc[j], b.loc[j]
        beta = np.cov(rp, rb)[0, 1] / np.var(rb) if np.var(rb) > 0 else np.nan
        bn = bench_nav.reindex(nav.index).ffill()
        bn = bn / bn.iloc[0]
        b_cagr = bn.iloc[-1] ** (1 / yrs) - 1
        te = (rp - rb).std() * np.sqrt(252)
        mp = nav.resample("ME").last().pct_change().dropna()
        mb = bn.resample("ME").last().pct_change().dropna()
        jj = mp.index.intersection(mb.index)
        up, dn = mb.loc[jj] > 0, mb.loc[jj] < 0
        out.update(beta=beta, corr=np.corrcoef(rp, rb)[0, 1], b_cagr=b_cagr,
                   alpha=cagr - (rf + beta * (b_cagr - rf)), te=te,
                   ir=(cagr - b_cagr) / te if te > 0 else np.nan,
                   up_cap=mp.loc[jj][up].mean() / mb.loc[jj][up].mean() if up.any() else np.nan,
                   down_cap=mp.loc[jj][dn].mean() / mb.loc[jj][dn].mean() if dn.any() else np.nan,
                   b_mdd=(bn / bn.cummax() - 1).min(), b_vol=rb.std() * np.sqrt(252), b_nav=bn)
    return out


def stress_tests(eur, tickers, w, bench, betas):
    """Rendimento del portafoglio (buy & hold) in ogni crisi, sui prezzi reali in euro.
    Per un titolo non quotato all'epoca: beta verso l'S&P 500 × rendimento dell'S&P 500 in euro."""
    rows = []
    mk = eur.get(MARKET_PROXY)
    for name, a, b in STRESS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        seg = eur[(eur.index >= a - pd.Timedelta(days=7)) & (eur.index <= b)]
        if seg.empty:
            continue

        def ret(s):
            s = s.dropna()
            s = s[s.index >= a - pd.Timedelta(days=7)]
            if len(s) < 2 or s.index[0] > a + pd.Timedelta(days=7):
                return None
            return float(s.iloc[-1] / s.iloc[0] - 1)

        m_ret = ret(seg[MARKET_PROXY]) if MARKET_PROXY in seg else None
        tot, real_w = 0.0, 0.0
        for t, wt in zip(tickers, w):
            r = ret(seg[t]) if t in seg else None
            if r is None:
                if m_ret is None:
                    continue
                r = betas.get(t, 1.0) * m_ret
            else:
                real_w += wt
            tot += wt * r
        rb = ret(seg[bench]) if bench in seg else None
        if rb is None and m_ret is not None:
            rb = betas.get(bench, 1.0) * m_ret
        rows.append(dict(name=name, port=tot, bench=rb, real=real_w, start=a, end=b))
    return rows


# ══════════════════════════════════════════════════════════════════
#  GRAFICI
# ══════════════════════════════════════════════════════════════════
def chart_performance(nav, st_, bench_label):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
    v = nav / nav.iloc[0] * 10000
    fig.add_trace(go.Scatter(x=v.index, y=v.values, name="Portafoglio", line=dict(color=C["accent"], width=2.6),
                             hovertemplate="%{x|%d/%m/%Y}: € %{y:,.0f}<extra>Portafoglio</extra>"), row=1, col=1)
    if "b_nav" in st_:
        bv = st_["b_nav"] * 10000
        fig.add_trace(go.Scatter(x=bv.index, y=bv.values, name=bench_label, line=dict(color=C["amber"], width=1.6, dash="dot"),
                                 hovertemplate="%{x|%d/%m/%Y}: € %{y:,.0f}<extra>" + bench_label + "</extra>"), row=1, col=1)
    dd = st_["dd"] * 100
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name="Drawdown", line=dict(color=C["red"], width=1),
                             fill="tozeroy", fillcolor="rgba(140,150,168,0.18)",
                             hovertemplate="%{x|%d/%m/%Y}: %{y:.1f}%<extra>Drawdown</extra>"), row=2, col=1)
    if "b_nav" in st_:
        bdd = (st_["b_nav"] / st_["b_nav"].cummax() - 1) * 100
        fig.add_trace(go.Scatter(x=bdd.index, y=bdd.values, line=dict(color=C["amber"], width=1, dash="dot"),
                                 hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.add_annotation(x=v.index[-1], y=v.iloc[-1], text=f"<b>€ {_it(v.iloc[-1], 0)}</b>", showarrow=False,
                       xanchor="left", xshift=6, font=dict(color=C["accent"], size=12), row=1, col=1)
    _layout(fig, 520, legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.04, x=0, font=dict(color=C["muted"])))
    fig.update_yaxes(tickprefix="€ ", row=1, col=1)
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    return fig


def chart_attribution(contrib):
    c = contrib.sort_values("totale")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=c.index, x=c["prezzo"] * 100, orientation="h", name="Effetto titolo",
                         marker_color=[_hex_rgba(C["green"] if v >= 0 else C["red"], 0.85) for v in c["prezzo"]],
                         hovertemplate="%{y}: %{x:+.1f} punti<extra>Titolo</extra>"))
    fig.add_trace(go.Bar(y=c.index, x=c["cambio"] * 100, orientation="h", name="Effetto cambio",
                         marker_color=_hex_rgba(C["violet"], 0.75),
                         hovertemplate="%{y}: %{x:+.1f} punti<extra>Cambio</extra>"))
    for t, v in c["totale"].items():
        fig.add_annotation(y=t, x=max(v * 100, c.loc[t, "prezzo"] * 100, 0), text=f"<b>{v * 100:+.1f}</b>",
                           showarrow=False, xanchor="left", xshift=6, font=dict(size=11, color=C["text"]))
    fig.update_layout(barmode="relative")
    _layout(fig, max(300, 34 * len(c) + 90), "Da dove arriva il rendimento · punti percentuali", legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.08, x=0, font=dict(color=C["muted"])))
    fig.update_xaxes(ticksuffix="")
    return fig


def chart_risk(tickers, w, rc):
    order = np.argsort(rc)
    t = [tickers[i] for i in order]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=t, x=[w[i] * 100 for i in order], orientation="h", name="Peso",
                         marker_color=_hex_rgba(C["accent"], 0.75), hovertemplate="%{y}: %{x:.1f}%<extra>Peso</extra>"))
    fig.add_trace(go.Bar(y=t, x=[rc[i] * 100 for i in order], orientation="h", name="Contributo al rischio",
                         marker_color=_hex_rgba(C["red"], 0.75), hovertemplate="%{y}: %{x:.1f}%<extra>Rischio</extra>"))
    fig.update_layout(barmode="group", bargap=0.25)
    _layout(fig, max(300, 38 * len(t) + 90), "Peso vs contributo al rischio", legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.08, x=0, font=dict(color=C["muted"])))
    fig.update_xaxes(ticksuffix="%")
    return fig


def chart_corr(R):
    c = R.corr()
    fig = go.Figure(go.Heatmap(z=c.values, x=c.columns, y=c.index, zmin=-1, zmax=1, zmid=0,
                               colorscale=[[0, "#4C6FE0"], [0.5, "#0B101C"], [1, "#8C96A8"]],
                               text=[[f"{v:.2f}" for v in row] for row in c.values], texttemplate="%{text}",
                               textfont=dict(size=10, color=C["text"]), xgap=2, ygap=2, showscale=False,
                               hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>"))
    _layout(fig, max(320, 34 * len(c) + 90), "Correlazioni (rendimenti giornalieri in euro)")
    fig.update_yaxes(autorange="reversed")
    return fig


def chart_stress(rows, bench_label):
    names = [r["name"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=[r["port"] * 100 for r in rows], name="Portafoglio",
                         marker_color=[_hex_rgba(C["red"] if r["port"] < 0 else C["green"], 0.85) for r in rows],
                         text=[f"{r['port'] * 100:+.1f}%" for r in rows], textposition="outside",
                         textfont=dict(color=C["text"], size=11), cliponaxis=False))
    fig.add_trace(go.Bar(x=names, y=[(r["bench"] or 0) * 100 for r in rows], name=bench_label,
                         marker_color=_hex_rgba(C["amber"], 0.45)))
    _layout(fig, 400, "Stress test sulle crisi reali · rendimento nel periodo (in euro)", legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.1, x=0, font=dict(color=C["muted"])), bargap=0.3)
    fig.update_yaxes(ticksuffix="%")
    return fig


def chart_monthly(nav):
    m = nav.resample("ME").last().pct_change().dropna() * 100
    years = sorted(m.index.year.unique())
    mesi = ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu", "Lug", "Ago", "Set", "Ott", "Nov", "Dic", "Anno"]
    Z, T = [], []
    for y in years:
        row, txt = [], []
        for mo in range(1, 13):
            v = m[(m.index.year == y) & (m.index.month == mo)]
            row.append(float(v.iloc[0]) if len(v) else None)
            txt.append(f"{float(v.iloc[0]):+.1f}" if len(v) else "")
        yv = nav[nav.index.year == y]
        prev = nav[nav.index.year < y]
        base = prev.iloc[-1] if len(prev) else yv.iloc[0]
        ya = (yv.iloc[-1] / base - 1) * 100
        row.append(ya)
        txt.append(f"<b>{ya:+.1f}</b>")
        Z.append(row)
        T.append(txt)
    lim = max(5, np.nanpercentile(np.abs(m.values), 95))
    fig = go.Figure(go.Heatmap(z=Z, x=mesi, y=[str(y) for y in years], text=T, texttemplate="%{text}",
                               colorscale=[[0, "#8C96A8"], [0.5, "#0B101C"], [1, "#7C9BFF"]], zmid=0, zmin=-lim, zmax=lim,
                               xgap=2, ygap=2, showscale=False, textfont=dict(size=11, color=C["text"]),
                               hovertemplate="%{y} %{x}: %{z:+.2f}%<extra></extra>"))
    _layout(fig, max(220, 42 * len(years) + 90), "Rendimenti mensili in euro (%)")
    fig.update_yaxes(autorange="reversed", type="category")
    return fig


def chart_rolling(nav, rf):
    r = nav.pct_change().dropna()
    roll_r = (nav / nav.shift(252) - 1) * 100
    roll_v = r.rolling(252).std() * np.sqrt(252) * 100
    roll_s = (roll_r / 100 - rf) / (roll_v / 100)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=["Rendimento a 12 mesi (%)", "Volatilità a 12 mesi (%)", "Sharpe a 12 mesi"])
    fig.add_trace(go.Scatter(x=roll_r.index, y=roll_r.values, line=dict(color=C["green"], width=1.6),
                             fill="tozeroy", fillcolor="rgba(124,155,255,0.08)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=roll_v.index, y=roll_v.values, line=dict(color=C["red"], width=1.6)), row=2, col=1)
    fig.add_trace(go.Scatter(x=roll_s.index, y=roll_s.values, line=dict(color=C["accent"], width=1.6)), row=3, col=1)
    fig.add_hline(y=0, line=dict(color=C["dim"], dash="dot"), row=1, col=1)
    fig.add_hline(y=1, line=dict(color=C["dim"], dash="dot"), row=3, col=1)
    _layout(fig, 560, "Andamento a 12 mesi (finestra mobile)")
    fig.update_layout(margin=dict(l=10, r=10, t=86, b=10), showlegend=False)
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=C["muted"])
        a.yshift = 4
    return fig


# ══════════════════════════════════════════════════════════════════
#  HTML
# ══════════════════════════════════════════════════════════════════
def _kpi(label, value, sub="", color=None):
    return (f"<div style='background:{C['card2']};border:1px solid {C['border']};border-radius:12px;padding:12px 14px'>"
            f"{_lbl(label)}<div style='font-family:JetBrains Mono,monospace;font-size:1.3rem;font-weight:700;"
            f"color:{color or C['text']}'>{value}</div>"
            f"<div style='font-size:0.72rem;color:{C['dim']};margin-top:2px'>{sub}</div></div>")


def _grid(items, cols=4):
    return (f"<div style='display:grid;grid-template-columns:repeat({cols},1fr);gap:10px;margin:8px 0 14px'>"
            + "".join(items) + "</div>")


def _section(title):
    st.markdown(f"<div style='font-size:1.05rem;font-weight:500;color:{C['text']};margin:26px 0 8px;padding-bottom:6px;"
                f"border-bottom:1px solid {C['border']}'>{title}</div>", unsafe_allow_html=True)
    _guida_pf(title)


_GUIDA_PF = {"Costruisci": (0, 1), "Proiezioni": (3, 4), "Analisi NEXUS": (2,), "Analisi storica": (5,), "Tutte le metriche": (6,),
             "Value at Risk": (7,), "Stress test": (8,), "Report PDF": (9,)}


def _guida_pf(title):
    """Le voci dell'ex glossario del Portfolio Lab, come carte girevoli in cima alla sezione a cui si riferiscono."""
    try:
        from modules.nexus_formula import guide_cards
        idx = next((v for k, v in _GUIDA_PF.items() if k in title), None)
        if idx is None:
            return
        items = [it for n in idx for it in PG.SECTIONS[n][1]]
        guide_cards(items, "Guida a questa sezione")
    except Exception:
        pass


def _gc(v, good=0.0):
    if v is None or not np.isfinite(v):
        return C["text"]
    return C["green"] if v >= good else C["red"]


# ══════════════════════════════════════════════════════════════════
#  RENDER
# ══════════════════════════════════════════════════════════════════
def _block_translation_safe():
    try:
        from modules.rangeforecast import _block_translation
    except Exception:
        try:
            from rangeforecast import _block_translation
        except Exception:
            return
    _block_translation()


def render_portfolio_lab():
    _block_translation_safe()
    _render_lab()


def _render_lab():
    st.markdown(
        f"<div style='background:linear-gradient(135deg,#0A0F1A 0%,#13203A 100%);border:1px solid {C['border']};"
        f"border-left:3px solid {C['accent']};border-radius:14px;padding:18px 22px;margin-bottom:18px'>"
        f"<div style='font-size:1.45rem;font-weight:800;color:{C['text']}'>💼 Portfolio Lab</div>"
        f"<div style='font-size:0.82rem;color:{C['muted']};margin-top:4px'>Analisi NEXUS di ogni titolo · pesi interattivi · "
        f"proiezioni su 10 anni · tutto in euro</div></div>", unsafe_allow_html=True)

    # ── input
    c1, c2 = st.columns([3, 1.2])
    with c1:
        txt = st.text_area("Titoli del portafoglio", key="pf_input", height=90,
                           placeholder="NVDA, MSFT, ASML, ENI.MI, V, SPGI, 000660.KS ...")
    with c2:
        bench_lbl = st.selectbox("Benchmark", list(BENCHMARKS), key="pf_bench")
        per_lbl = st.selectbox("Periodo dell'analisi storica", list(PERIODS), index=2, key="pf_period")
    if st.button("🚀 Analizza portafoglio", use_container_width=True, key="pf_go"):
        tk = parse_tickers(txt)
        if not tk:
            st.error("Inserisci almeno un ticker.")
        else:
            st.session_state["pf_tickers"] = tk
            for k in [k for k in st.session_state.keys() if str(k).startswith("pf_w_")]:
                del st.session_state[k]

    tickers = st.session_state.get("pf_tickers")
    if not tickers:
        st.markdown(f"<div style='color:{C['muted']};font-size:0.9rem;margin-top:10px'>Inserisci i ticker e premi "
                    f"<b>Analizza</b>: partono tutti con lo stesso peso, poi li modifichi nel pannello dei pesi.</div>",
                    unsafe_allow_html=True)
        return
    bench = BENCHMARKS[bench_lbl]
    years = PERIODS[per_lbl]

    with st.spinner("Scarico prezzi, valute e cambi..."):
        mkt = load_market(tuple(tickers), bench)
    eur_all, loc_all = mkt["eur"], mkt["local"]
    bad = [t for t in tickers if t in mkt["missing"] or t not in eur_all.columns]
    if bad:
        st.warning(f"Dati non trovati per: {', '.join(bad)}. Controlla il ticker (es. 000660.KS per SK Hynix, "
                   f"ENI.MI per Eni, 7203.T per Toyota).")
    tickers = [t for t in tickers if t not in bad]
    if not tickers:
        return
    if bench not in eur_all.columns:
        st.warning(f"Benchmark {bench} non disponibile.")
    rf = mkt["rf"]

    # ── stime di rischio (ultimi 2 anni in euro) e beta
    R_all = eur_all[tickers].ffill(limit=5).pct_change()
    R2 = R_all[R_all.index >= R_all.index.max() - pd.DateOffset(years=2)].dropna(how="all").fillna(0)
    cov = shrink_cov(R2)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    betas, betas_b = {}, {}
    for ref, store in ((MARKET_PROXY, betas), (bench, betas_b)):
        if ref in eur_all:
            mret = eur_all[ref].pct_change()
            for t in tickers + ([bench] if store is betas else []):
                if t in eur_all:
                    j = pd.concat([eur_all[t].pct_change(), mret], axis=1).dropna().tail(756)
                    if len(j) > 120:
                        store[t] = float(np.cov(j.iloc[:, 0], j.iloc[:, 1])[0, 1] / np.var(j.iloc[:, 1]))

    # ── analisi NEXUS di ogni titolo
    H = F.analyze_all(tickers)
    ER = F.expected_returns(H, tickers, betas_b or betas, rf)
    mu = ER["mu"].values
    sector_of = {t: (H[t].get("sector") or "—") for t in tickers}

    # ══════════════════════════════════════════════════════════════
    #  PANNELLO PESI
    # ══════════════════════════════════════════════════════════════
    _section("⚖️ Costruisci il portafoglio")
    presets = [("equal", "⚖️ Parti uguali"), ("riskparity", "🛡️ Risk parity"), ("minvol", "📉 Minima volatilità"),
               ("nexus", "🧠 Ottimale NEXUS")]
    pc = st.columns(len(presets) + 1)
    for (kind, lab), col in zip(presets, pc):
        if col.button(lab, key=f"pf_pre_{kind}", use_container_width=True):
            wp = F.preset_weights(kind, cov, mu)
            for t, v in zip(tickers, wp):
                st.session_state[f"pf_w_{t}"] = float(round(v * 100, 1))
    pc[-1].markdown(f"<div style='font-size:0.72rem;color:{C['dim']};line-height:1.35;padding-top:2px'>Risk parity: ogni titolo porta lo "
                    f"stesso rischio · Ottimale NEXUS: massimo rendimento atteso per unità di rischio, max {int(F.MAX_W * 100)}% per titolo</div>",
                    unsafe_allow_html=True)

    left, right = st.columns([1, 2.3], gap="large")
    with left:
        st.markdown(_lbl("Pesi (si normalizzano da soli a 100%)"), unsafe_allow_html=True)
        for t in tickers:
            if f"pf_w_{t}" not in st.session_state:
                st.session_state[f"pf_w_{t}"] = float(round(100 / len(tickers), 1))
            st.slider(f"{t} · {(H[t].get('name') or '')[:22]}", 0.0, 100.0, step=0.5, key=f"pf_w_{t}")
    raw_w = np.array([float(st.session_state.get(f"pf_w_{t}", 0.0)) for t in tickers])
    if raw_w.sum() <= 0:
        st.error("Tutti i pesi sono a zero.")
        return
    w = raw_w / raw_w.sum()
    pvol = math.sqrt(w @ cov @ w)
    rc = w * (cov @ w) / pvol / pvol if pvol > 0 else w
    exp_r = float(w @ mu)
    dcf_mask = np.array([H[t].get("kind") == "dcf" for t in tickers])
    vp = sum(wt * (H[t]["fv_med"] / H[t]["price"]) for t, wt in zip(tickers, w) if H[t].get("kind") == "dcf")
    vp = vp / w[dcf_mask].sum() - 1 if dcf_mask.any() and w[dcf_mask].sum() > 0 else None
    n_eff = 1 / float((w ** 2).sum())
    top_r = tickers[int(np.argmax(rc))]
    with right:
        st.markdown(_grid([
            _kpi("Rendimento atteso", _pct(exp_r, 1, True), "annuo, in euro", _gc(exp_r)),
            _kpi("Volatilità attesa", _pct(pvol, 1), "annua"),
            _kpi("Sharpe atteso", _it((exp_r - rf) / pvol if pvol > 0 else np.nan, 2), f"risk-free € {_pct(rf, 1)}",
                 _gc((exp_r - rf) / pvol if pvol > 0 else np.nan, 0.4)),
            _kpi("Valore DCF vs prezzo", _pct(vp, 0, True) if vp is not None else "—", "parte coperta dal DCF", _gc(vp)),
            _kpi("Titoli effettivi", _it(n_eff, 1), f"su {len(tickers)} · rischio max: {top_r} {rc.max() * 100:.0f}%"),
        ], 5), unsafe_allow_html=True)
        st.plotly_chart(F.chart_treemap(tickers, w, H, sector_of), use_container_width=True, key="pf_tree")
        st.markdown(f"<div style='font-size:0.74rem;color:{C['dim']};margin-top:-8px'>Area = peso · colore = sconto (verde) o "
                    f"premio (rosso) del prezzo rispetto al fair value DCF · raggruppati per settore</div>", unsafe_allow_html=True)
    r1, r2 = st.columns(2)
    with r1:
        ring, _ = F.chart_sector_ring(tickers, w, sector_of)
        st.plotly_chart(ring, use_container_width=True, key="pf_ring")
    with r2:
        st.plotly_chart(F.chart_weight_risk(tickers, w, rc), use_container_width=True, key="pf_wr")

    # ══════════════════════════════════════════════════════════════
    #  PROIEZIONI
    # ══════════════════════════════════════════════════════════════
    _section("🔮 Proiezioni del portafoglio")
    hc1, hc2 = st.columns([3, 1])
    with hc1:
        hz_opts = ["Oggi"] + [f"{m} {'anno' if m == 1 else 'anni'} · {D.MESI_IT[D._hz_date(m).month - 1]} {D._hz_date(m).year}"
                              for m in D.HORIZONS[1:]]
        hz_map = dict(zip(hz_opts, D.HORIZONS))
        if hasattr(st, "segmented_control"):
            hz_lbl = st.segmented_control("Orizzonte", hz_opts, default=hz_opts[2], key="pf_hz")
        else:
            hz_lbl = st.radio("Orizzonte", hz_opts, index=2, horizontal=True, key="pf_hz")
        h = hz_map.get(hz_lbl or hz_opts[2], 3)
    with hc2:
        capital = st.number_input("Capitale (€)", 1000.0, 10_000_000.0, 10000.0, 1000.0, key="pf_cap")
    h_cmp = h if h > 0 else 1

    # 1) storica: storico comune dei titoli in euro (fino a 10 anni)
    Rh = eur_all[tickers].ffill(limit=5).pct_change()
    Rh = Rh[Rh.index >= Rh.index.max() - pd.DateOffset(years=10)].dropna()
    hist_ok = len(Rh) >= 250
    macro = F.macro_context()
    with st.spinner("Simulo le tre proiezioni (5.000 scenari ciascuna)..."):
        paths_h = F.simulate_historical(Rh.values, w) if hist_ok else None
        paths_f = F.simulate_full_cached(mu, cov, w, macro["scale"])
        ratio, v0 = (None, None)
        if dcf_mask.any():
            ratio, v0 = F.simulate_dcf_portfolio(H, tickers, w, corr, ER["capm"].values, np.sqrt(np.diag(cov)))
    hs_h = F.horizon_stats(paths_h) if hist_ok else None
    hs_f = F.horizon_stats(paths_f)
    hs_d = F.horizon_stats(ratio, v0) if ratio is not None else None

    # ── confronto
    items_s = ([("storica", hs_h)] if hs_h else []) + [("completa", hs_f)] + ([("dcf", hs_d)] if hs_d else [])
    items_p = ([("storica", paths_h)] if hist_ok else []) + [("completa", paths_f)] + ([("dcf", ratio)] if ratio is not None else [])
    st.markdown(f"<div style='font-size:1.1rem;font-weight:800;color:{C['text']};margin:14px 0 8px'>⚖️ Confronto dei metodi · "
                f"{D._hz_name(h_cmp)}</div>", unsafe_allow_html=True)
    st.markdown(F.compare_panel(items_s, h_cmp, capital), unsafe_allow_html=True)
    st.plotly_chart(F.chart_compare(items_p, h_cmp, capital), use_container_width=True, key="pf_cmp")
    st.markdown(f"<div style='font-size:0.76rem;color:{C['dim']};margin-top:-6px'>Linea = mediana di ogni metodo · fascia scura = 50% "
                f"centrale degli scenari · fascia chiara = 80% centrale"
                + (" · con l'orizzonte 'Oggi' il confronto usa 1 anno; il valore DCF di oggi è nella proiezione solo DCF" if h == 0 else "")
                + "</div>", unsafe_allow_html=True)

    def block(key, hs, paths, hh, extra, hero_title, today_label, note, dist_label):
        m = F.METHODS[key]
        st.markdown(F.method_header(key, extra), unsafe_allow_html=True)
        st.markdown(F.proj_hero(hs, hh, capital, hero_title, today_label, note, accent=m["color"]), unsafe_allow_html=True)
        st.plotly_chart(F.chart_fan(paths, hs, hh, capital, "", envelope=True), use_container_width=True, key=f"pf_fan_{key}")
        st.markdown(f"<div style='font-size:0.76rem;color:{C['dim']};margin-top:-8px'>Linee sottili: singoli scenari, colorati in base al "
                    f"risultato {D._hz_name(hh) if hh else 'di oggi'} · linee spesse: percentili mese per mese (Bull estremo = p95, "
                    f"solo il 5% degli scenari fa meglio; Bear estremo = p5)</div>", unsafe_allow_html=True)
        st.plotly_chart(F.chart_dist(hs, hh, capital, dist_label), use_container_width=True, key=f"pf_dist_{key}")
        st.markdown(F.scen_table(hs, hh, capital), unsafe_allow_html=True)

    # 2) storica
    if hist_ok:
        nav_h = np.cumprod(1 + Rh.values @ w)
        yrs_h = len(Rh) / 252
        cagr_h = nav_h[-1] ** (1 / yrs_h) - 1
        vol_h = float((Rh.values @ w).std() * np.sqrt(252))
        mdd_h = float((nav_h / np.maximum.accumulate(nav_h) - 1).min())
        block("storica", hs_h, paths_h, h_cmp,
              f"storico {Rh.index[0].strftime('%m/%Y')} – {Rh.index[-1].strftime('%m/%Y')} · {_it(yrs_h, 1)} anni",
              "Proiezione storica · block bootstrap sui rendimenti reali in euro", "",
              f"Il futuro è costruito pescando blocchi di giorni veri (in media 20 sedute consecutive) dallo storico comune dei titoli, "
              f"le stesse date per tutti: restano i crolli reali, i periodi agitati e le correlazioni vere. Nello storico usato il portafoglio "
              f"ha reso {_pct(cagr_h, 1, True)}/anno con volatilità {_pct(vol_h, 1)} e drawdown massimo {_pct(mdd_h, 1)}: se quel periodo "
              f"è stato eccezionale, questa proiezione lo ripete. "
              + ("<b>Storico comune breve: la stima è meno affidabile.</b>" if yrs_h < 3 else ""),
              f"Distribuzione del valore {D._hz_name(h_cmp)}")
    else:
        st.markdown(F.method_header("storica"), unsafe_allow_html=True)
        st.info("Storico comune dei titoli inferiore a un anno: la proiezione storica non è affidabile e non viene mostrata.")

    # 3) completa
    vix_txt = f"VIX {_it(macro['vix'], 1)} vs mediana {_it(macro['vix_med'], 1)}" if macro["vix"] else "VIX non disponibile"
    block("completa", hs_f, paths_f, h_cmp, f"regime di mercato {macro['regime']} · {vix_txt}",
          "Proiezione completa · DCF + consenso + CAPM + contesto macro", "",
          f"Rendimento atteso {_pct(exp_r, 1, True)}/anno (per titolo: 40% DCF, 40% CAPM, 20% metà del target degli analisti) · "
          f"volatilità {_pct(pvol, 1)} con correlazioni reali in euro · code spesse e crolli simultanei (t di Student) · "
          f"volatilità del primo anno scalata col VIX · risk-free € {_pct(rf, 2)}",
          f"Distribuzione del valore {D._hz_name(h_cmp)}")

    # 4) solo DCF
    if hs_d is not None:
        cover = w[dcf_mask].sum()
        block("dcf", hs_d, ratio, h, f"{_pct(cover, 0)} del portafoglio coperto da DCF",
              "Proiezione solo DCF · 5.000 scenari correlati tra i titoli", "Valore DCF del portafoglio oggi (mediana)",
              f"Ogni titolo parte dal prezzo di oggi e converge al suo valore intrinseco (lo scarto si dimezza ogni "
              f"{_it(D.HALF_LIFE, 1)} anni). Crescita e margini dei titoli seguono le loro correlazioni storiche, tassi e costo del capitale "
              f"sono quasi comuni a tutti. ETF e società finanziarie, senza DCF, seguono un modello di mercato.",
              "Distribuzione del valore DCF di oggi" if h == 0 else f"Distribuzione del valore {D._hz_name(h)}")
    else:
        st.markdown(F.method_header("dcf"), unsafe_allow_html=True)
        st.info("Nessun titolo del portafoglio ha un DCF (ETF o società finanziarie).")

    _section("🧠 Analisi NEXUS dei titoli")
    st.markdown(F.holdings_table(tickers, w, H, ER), unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.76rem;color:{C['dim']};margin-top:6px'>Rendimento atteso usato = "
                f"{int(F.W_DCF * 100)}% DCF (prezzo atteso a 3 anni) + {int(F.W_CAPM * 100)}% CAPM (beta verso il benchmark × premio 4,5%) + "
                f"{int(F.W_ANALYST * 100)}% metà dell'upside degli analisti; i pesi si ridistribuiscono se una fonte manca.</div>",
                unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════
    #  ANALISI STORICA
    # ══════════════════════════════════════════════════════════════
    eur_w = _window(eur_all[tickers + ([bench] if bench in eur_all else [])].ffill(limit=5), years)
    empty = [t for t in tickers if eur_w[t].first_valid_index() is None]
    if empty:
        st.warning(f"Nessun prezzo nel periodo scelto per: {', '.join(empty)}: esclusi dall'analisi storica.")
    ht = [t for t in tickers if t not in empty]
    if not ht:
        return
    wh = np.array([w[tickers.index(t)] for t in ht])
    wh = wh / wh.sum()
    first = max(eur_w[t].first_valid_index() for t in ht)
    late = [t for t in ht if eur_w[t].first_valid_index() == first and first > eur_w.index[0] + pd.Timedelta(days=10)]
    eur_w = eur_w[eur_w.index >= first].dropna(subset=ht)
    loc_w = loc_all[ht].ffill(limit=5).reindex(eur_w.index)
    R_eur = eur_w[ht].pct_change().dropna()
    R_loc = loc_w.pct_change().reindex(R_eur.index).fillna(0)
    _section(f"📈 Analisi storica in euro · dal {first.strftime('%d/%m/%Y')}")
    if late:
        st.info(f"Periodo accorciato: {', '.join(late)} quotato dal {first.strftime('%d/%m/%Y')}.")
    if len(R_eur) < 60:
        st.error("Storico troppo corto per un'analisi affidabile (servono almeno 3 mesi comuni).")
        return
    nav, contrib = simulate_nav(R_eur, R_loc, wh)
    nav = pd.concat([pd.Series([1.0], index=[eur_w.index[0]]), nav])
    bnav = eur_w[bench] / eur_w[bench].iloc[0] if bench in eur_w else None
    S = stats(nav, rf, bnav)

    # covarianza (ultimi 2 anni) dei titoli presenti nello storico e tracking error atteso
    ix = [tickers.index(t) for t in ht]
    cov_h = cov[np.ix_(ix, ix)]
    sd_h = np.sqrt(np.diag(cov_h))
    te_ex = np.nan
    if bench in eur_all:
        Rb2 = eur_all[ht + [bench]].ffill(limit=5).pct_change()
        Rb2 = Rb2[Rb2.index >= Rb2.index.max() - pd.DateOffset(years=2)].dropna()
        if len(Rb2) > 120:
            a_ = np.append(wh, -1.0)
            te_ex = float(math.sqrt(max(a_ @ (Rb2.cov().values * 252) @ a_, 0)))
    M = RK.extended_metrics(nav, rf, bnav, wh, cov_h, sd_h, te_ex)

    v_end = 10000 * (1 + S["total"])
    st.markdown(_grid([
        _kpi(f"10.000 € investiti il {nav.index[0].strftime('%d/%m/%Y')}", f"€ {_it(v_end, 0)}", f"{_pct(S['total'], 1, True)} totale", _gc(S["total"])),
        _kpi("Rendimento annuo (CAGR)", _pct(S["cagr"], 1, True), f"benchmark {_pct(S.get('b_cagr'), 1, True)}" if "b_cagr" in S else "", _gc(S["cagr"])),
        _kpi("Max drawdown", _pct(S["mdd"], 1), f"benchmark {_pct(S.get('b_mdd'), 1)}" if "b_mdd" in S else "", C["red"]),
        _kpi("Effetto cambio totale", f"{contrib['cambio'].sum() * 100:+.1f} punti", "quanto ha pesato il cambio sul rendimento",
             _gc(contrib["cambio"].sum())),
    ], 4), unsafe_allow_html=True)
    st.plotly_chart(chart_performance(nav, S, bench_lbl.split(" (")[0]), use_container_width=True, key="pf_perf")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_attribution(contrib), use_container_width=True, key="pf_attr")
    with c2:
        st.plotly_chart(chart_corr(R_eur.tail(504)), use_container_width=True, key="pf_corr")

    # ══════════════════════════════════════════════════════════════
    #  METRICHE COMPLETE E RISCHIO
    # ══════════════════════════════════════════════════════════════
    _section("📊 Tutte le metriche del portafoglio")
    st.markdown(RK.metrics_grid(M, rf), unsafe_allow_html=True)

    _section("🛡️ Value at Risk e perdite estreme")
    rd = pd.Series(Rh[ht].values @ wh, index=Rh.index) if hist_ok and all(t in Rh.columns for t in ht) else nav.pct_change().dropna()
    T = RK.risk_table(rd, paths_f)
    st.markdown(RK.risk_table_html(T, capital, len(rd) / 252), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(RK.chart_return_dist(rd, T), use_container_width=True, key="pf_rdist")
    with c2:
        vol_c, cvar_c = RK.component_risk(R_eur, wh)
        st.plotly_chart(RK.chart_components(ht, wh, vol_c, cvar_c), use_container_width=True, key="pf_comp")
    st.markdown(f"<div style='font-size:0.95rem;font-weight:700;color:{C['text']};margin:16px 0 6px'>I 5 peggiori drawdown "
                f"<span style='font-size:0.78rem;font-weight:400;color:{C['dim']}'>· durate in sedute di borsa</span></div>",
                unsafe_allow_html=True)
    st.markdown(RK.drawdowns_html(RK.top_drawdowns(nav)), unsafe_allow_html=True)

    _section("💥 Stress test")
    rows = stress_tests(eur_all, ht, wh, bench, betas)
    _pf_stress = rows
    if rows:
        st.plotly_chart(chart_stress(rows, bench_lbl.split(" (")[0]), use_container_width=True, key="pf_stress")
        note = [f"{r['name']}: {_pct(r['real'], 0)} del portafoglio con prezzi reali" for r in rows if r["real"] < 0.999]
        if note:
            st.markdown(f"<div style='font-size:0.78rem;color:{C['dim']}'>Titoli non quotati all'epoca stimati con il loro beta "
                        f"verso l'S&P 500 · " + " · ".join(note) + "</div>", unsafe_allow_html=True)
    fac = RK.load_factors()
    FA = RK.factor_analysis(loc_all, ht, wh, fac) if not fac.empty else None
    sc_rows = RK.scenario_impacts(ht, wh, mkt["ccy"], FA["betas"] if FA else {})
    if sc_rows:
        c1, c2 = st.columns([1.35, 1])
        with c1:
            st.plotly_chart(RK.chart_scenarios(sc_rows, capital), use_container_width=True, key="pf_scen")
        with c2:
            st.plotly_chart(RK.chart_currency(ht, wh, mkt["ccy"]), use_container_width=True, key="pf_ccy")
        st.plotly_chart(RK.chart_scenario_heat(sc_rows, ht), use_container_width=True, key="pf_scen_heat")
        st.markdown(f"<div style='font-size:0.76rem;color:{C['dim']};margin-top:-6px'>Impatto = Σ peso × sensibilità del titolo al fattore "
                    f"(beta su 3 anni di rendimenti settimanali) × shock · il dollaro agisce sulla conversione in euro di tutto ciò che è "
                    f"quotato in dollari (o valute agganciate) · stime di primo ordine, non tengono conto di effetti a catena</div>",
                    unsafe_allow_html=True)

    _section("🧭 Esposizione ai fattori")
    if FA and FA.get("reg"):
        reg = FA["reg"]
        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.plotly_chart(RK.chart_factors(reg), use_container_width=True, key="pf_fac")
        with c2:
            lines = []
            interp = {
                "Mercato": ("più sensibile del mercato USA", "meno sensibile del mercato USA", 1.0),
                "Small cap vs large": ("inclinato verso le piccole società", "inclinato verso le grandi società", 0.0),
                "Value vs growth": ("inclinato verso titoli value (economici)", "inclinato verso titoli growth (in crescita)", 0.0),
                "Momentum": ("segue i titoli in trend positivo", "va contro i titoli in trend", 0.0),
                "Qualità": ("inclinato verso aziende di qualità", "inclinato verso aziende meno solide", 0.0),
                "Tassi (bond)": ("guadagna quando i tassi scendono", "guadagna quando i tassi salgono", 0.0),
            }
            for n, b, t in zip(reg["names"], reg["beta"], reg["t"]):
                pos, neg, ref = interp[n]
                sig = abs(t) >= 2
                txt = (pos if b > ref else neg) if sig else "nessuna esposizione statisticamente chiara"
                lines.append(f"<div style='padding:6px 0;border-top:1px solid {C['border']};font-size:0.82rem;color:{C['text']}'>"
                             f"<b>{n}</b> <span style='font-family:JetBrains Mono,monospace;color:{C['accent'] if sig else C['dim']}'>{b:+.2f}</span>"
                             f"<div style='font-size:0.74rem;color:{C['muted'] if sig else C['dim']}'>{txt}</div></div>")
            spec = 1 - reg["r2"]
            st.markdown(f"<div style='background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:12px 16px'>"
                        f"{_lbl('Lettura')}" + "".join(lines)
                        + f"<div style='padding-top:8px;font-size:0.78rem;color:{C['muted']}'>I fattori spiegano il <b>{reg['r2']:.0%}</b> dei "
                          f"movimenti; il <b>{spec:.0%}</b> è rischio specifico dei tuoi titoli. Alpha annuo non spiegato dai fattori: "
                          f"<b style='color:{C['green'] if reg['alpha'] >= 0 else C['red']}'>{_pct(reg['alpha'], 1, True)}</b>.</div></div>",
                        unsafe_allow_html=True)
    else:
        st.info("Dati dei fattori non disponibili al momento.")

    _section("🗓️ Calendario e andamento nel tempo")
    st.plotly_chart(chart_monthly(nav), use_container_width=True, key="pf_month")
    if len(nav) > 300:
        st.plotly_chart(chart_rolling(nav, rf), use_container_width=True, key="pf_roll")

    _section("📋 Singoli titoli · storico in euro")
    rows_t = []
    for i, t in enumerate(ht):
        s = eur_w[t].dropna()
        r = s.pct_change().dropna()
        yrs = len(r) / 252
        rl = loc_w[t].dropna()
        cagr_l = (rl.iloc[-1] / rl.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else np.nan
        cagr_e = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else np.nan
        rows_t.append({
            "Titolo": t, "Valuta": mkt["ccy"].get(t, ""), "Peso": f"{wh[i] * 100:.1f}%",
            "CAGR in valuta": _pct(cagr_l, 1, True), "CAGR in euro": _pct(cagr_e, 1, True),
            "Effetto cambio/anno": _pct((1 + cagr_e) / (1 + cagr_l) - 1, 1, True),
            "Volatilità": _pct(r.std() * np.sqrt(252), 1),
            "Max drawdown": _pct((s / s.cummax() - 1).min(), 1),
            "Beta (S&P 500)": _it(betas.get(t, np.nan), 2),
            "Contributo rendimento": f"{contrib.loc[t, 'totale'] * 100:+.1f} pt",
        })
    st.dataframe(pd.DataFrame(rows_t).set_index("Titolo"), use_container_width=True)

    # ── REPORT PDF DEL PORTAFOGLIO
    _section("📄 Report PDF del portafoglio")
    if st.button("📄 Crea il report PDF del portafoglio", use_container_width=True, key="pf_pdf_btn"):
        try:
            from modules.portfolio_report import build as _pf_build
            ctx = dict(tickers=ht, w=wh, H=H, ER=ER, exp_r=exp_r, pvol=pvol, n_eff=n_eff, vp=vp, rc=[rc[tickers.index(t)] for t in ht],
                       sector_of=sector_of, corr=corr[np.ix_(ix, ix)], S=S, nav=nav, bnav=bnav, bench_lbl=bench_lbl.split(" (")[0],
                       capital=capital, hs=hs_f, stress=_pf_stress or None, ccy=mkt["ccy"], first=first, rows_t=rows_t)
            with st.spinner("Preparo il report del portafoglio…"):
                st.session_state["pf_pdf"] = _pf_build(ctx)
        except Exception as _e:
            st.error(f"Report non disponibile: {_e}")
    if st.session_state.get("pf_pdf"):
        st.download_button("⬇️ Scarica il report del portafoglio", st.session_state["pf_pdf"], file_name="NEXUS_portafoglio_report.pdf",
                           mime="application/pdf", use_container_width=True, key="pf_pdf_dl")
