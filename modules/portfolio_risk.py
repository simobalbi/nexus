"""
NEXUS — Portfolio Lab · Rischio avanzato
- Griglia completa di metriche (rendimento, rischio, rischio/rendimento, benchmark, distribuzione, drawdown, concentrazione)
- VaR e CVaR con tre metodi (storico, Cornish-Fisher, proiezione) su 1 giorno, 1 mese, 1 anno, in % e in euro
- I 5 peggiori drawdown con durata e recupero
- Contributo di ogni titolo a volatilità e CVaR
- Stress test ipotetici sulle sensibilità reali dei titoli + esposizione valutaria
- Esposizione ai fattori (regressione multipla su ETF proxy)
"""

import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf
from scipy.stats import norm

try:
    from modules import dcf_pro as D
except Exception:
    import dcf_pro as D

C, _it, _pct, _lbl, _layout, _hex_rgba = D.C, D._it, D._pct, D._lbl, D._layout, D._hex_rgba

FACTOR_TICKERS = ["SPY", "IWM", "IWD", "IWF", "MTUM", "QUAL", "XLK", "SOXX", "IEF", "CL=F"]
SCENARIOS = [  # nome, fattore, shock, descrizione
    ("Mercato USA −20%", "SPY", -0.20, "S&P 500 −20%"),
    ("Crollo tipo 2008 (−40%)", "SPY", -0.40, "S&P 500 −40%"),
    ("Tecnologia −25%", "XLK", -0.25, "settore tecnologico USA −25%"),
    ("Semiconduttori −30%", "SOXX", -0.30, "indice semiconduttori −30%"),
    ("Small cap −25%", "IWM", -0.25, "Russell 2000 −25%"),
    ("Tassi USA +1%", "IEF", -0.07, "Treasury 7-10 anni −7% (≈ +1% di rendimento)"),
    ("Petrolio −30%", "CL=F", -0.30, "greggio WTI −30%"),
    ("Dollaro −10% sull'euro", "FX", -0.10, "effetto cambio su tutto ciò che è in dollari"),
]
USD_PEGGED = {"USD", "HKD", "AED", "SAR"}


# ══════════════════════════════════════════════════════════════════
#  METRICHE
# ══════════════════════════════════════════════════════════════════
def _episodes(nav):
    """Episodi di drawdown: picco, minimo, recupero (None se in corso)."""
    peak_val, peak_dt = nav.iloc[0], nav.index[0]
    eps, cur = [], None
    for dt, v in nav.items():
        if v >= peak_val:
            if cur is not None:
                cur["rec"] = dt
                eps.append(cur)
                cur = None
            peak_val, peak_dt = v, dt
        else:
            depth = v / peak_val - 1
            if cur is None:
                cur = dict(peak=peak_dt, trough=dt, depth=depth, rec=None)
            elif depth < cur["depth"]:
                cur["trough"], cur["depth"] = dt, depth
    if cur is not None:
        eps.append(cur)
    return eps


def extended_metrics(nav, rf, bench_nav, w, cov, sd_assets, ex_ante_te):
    r = nav.pct_change().dropna()
    yrs = len(r) / 252
    cagr = nav.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    neg = r[r < 0]
    downside = np.sqrt((neg ** 2).sum() / len(r)) * np.sqrt(252)
    dd = nav / nav.cummax() - 1
    mdd = dd.min()
    eps = _episodes(nav)
    idx = {d: i for i, d in enumerate(nav.index)}
    rec_days = [idx[e["rec"]] - idx[e["peak"]] for e in eps if e["rec"] is not None]
    thr = rf / 252
    gains, losses = (r[r > thr] - thr).sum(), (thr - r[r <= thr]).sum()
    pain_idx = float(-dd.mean())
    ulcer = float(np.sqrt((dd ** 2).mean()))
    m = nav.resample("ME").last().pct_change().dropna()
    z = (r - r.mean()) / r.std()
    tails = float((np.abs(z) > 3).mean())
    out = dict(
        total=nav.iloc[-1] - 1, cagr=cagr, best_m=m.max(), worst_m=m.min(), best_d=r.max(), worst_d=r.min(),
        pos_d=(r > 0).mean(), pos_m=(m > 0).mean(),
        vol=vol, downside=downside, mdd=mdd, cur_dd=float(dd.iloc[-1]),
        var95=np.percentile(r, 5), cvar95=r[r <= np.percentile(r, 5)].mean(),
        ulcer=ulcer, underwater=float((dd < 0).mean()),
        rec_avg=float(np.mean(rec_days)) if rec_days else np.nan, rec_max=float(np.max(rec_days)) if rec_days else np.nan,
        sharpe=(cagr - rf) / vol if vol > 0 else np.nan, sortino=(cagr - rf) / downside if downside > 0 else np.nan,
        calmar=cagr / abs(mdd) if mdd < 0 else np.nan, omega=gains / losses if losses > 0 else np.nan,
        pain=(cagr - rf) / pain_idx if pain_idx > 0 else np.nan,
        skew=float(r.skew()), kurt=float(r.kurt()), tails=tails, tails_x=tails / 0.0027,
        hhi=float((w ** 2).sum() * 10000), n_eff=float(1 / (w ** 2).sum()), w_max=float(w.max()),
        top3=float(np.sort(w)[-3:].sum()),
        div_ratio=float((w * sd_assets).sum() / math.sqrt(w @ cov @ w)) if (w @ cov @ w) > 0 else np.nan,
        te_ex=ex_ante_te, years=yrs, start=nav.index[0],
    )
    pv = math.sqrt(w @ cov @ w)
    rc = w * (cov @ w) / pv ** 2 if pv > 0 else w
    out["risk_top3"] = float(np.sort(rc)[-3:].sum())
    if bench_nav is not None:
        bn = bench_nav.reindex(nav.index).ffill()
        bn = bn / bn.iloc[0]
        b = bn.pct_change().dropna()
        j = r.index.intersection(b.index)
        rp, rb = r.loc[j], b.loc[j]
        beta = np.cov(rp, rb)[0, 1] / np.var(rb) if np.var(rb) > 0 else np.nan
        corr = float(np.corrcoef(rp, rb)[0, 1])
        b_cagr = bn.iloc[-1] ** (1 / yrs) - 1
        te = (rp - rb).std() * np.sqrt(252)
        mp = nav.resample("ME").last().pct_change().dropna()
        mb = bn.resample("ME").last().pct_change().dropna()
        jj = mp.index.intersection(mb.index)
        up, dn = mb.loc[jj] > 0, mb.loc[jj] < 0
        out.update(beta=beta, corr=corr, r2=corr ** 2, b_cagr=b_cagr, alpha=cagr - (rf + beta * (b_cagr - rf)), te=te,
                   ir=(cagr - b_cagr) / te if te > 0 else np.nan,
                   up_cap=mp.loc[jj][up].mean() / mb.loc[jj][up].mean() if up.any() else np.nan,
                   down_cap=mp.loc[jj][dn].mean() / mb.loc[jj][dn].mean() if dn.any() else np.nan,
                   batting=float((mp.loc[jj] > mb.loc[jj]).mean()) if len(jj) else np.nan,
                   b_vol=rb.std() * np.sqrt(252), b_mdd=(bn / bn.cummax() - 1).min())
    return out


def _cf_quantile(alpha, mu, sd, S, K):
    z = norm.ppf(alpha)
    zc = z + (z * z - 1) * S / 6 + (z ** 3 - 3 * z) * K / 24 - (2 * z ** 3 - 5 * z) * S * S / 36
    return mu + zc * sd


def risk_table(rd, paths_f):
    """VaR/CVaR (rendimenti, negativi = perdite) per metodo × confidenza × orizzonte."""
    rd = pd.Series(rd).dropna()
    nav = (1 + rd).cumprod()
    out = {}
    mu, sd, S, K = rd.mean(), rd.std(), rd.skew(), rd.kurt()
    for conf in (0.95, 0.99):
        a = 1 - conf
        row_h, row_cf, row_f = {}, {}, {}
        for hz, n in (("1g", 1), ("1m", 21), ("1a", 252)):
            # storico: rendimenti sovrapposti su n giorni
            if n == 1:
                x = rd.values
            else:
                x = (nav.shift(-n) / nav - 1).dropna().values
            if len(x) >= max(60, 2 * n):
                v = np.percentile(x, a * 100)
                row_h[hz] = (v, x[x <= v].mean())
            else:
                row_h[hz] = (np.nan, np.nan)
            # Cornish-Fisher: momenti scalati sull'orizzonte
            mh, sh, Sh, Kh = mu * n, sd * math.sqrt(n), S / math.sqrt(n), K / n
            var_cf = _cf_quantile(a, mh, sh, Sh, Kh)
            grid = np.linspace(a / 400, a, 400)
            cvar_cf = float(np.mean(_cf_quantile(grid, mh, sh, Sh, Kh)))
            row_cf[hz] = (max(var_cf, -0.99), max(cvar_cf, -0.99))
            # proiezione (Monte Carlo completo, passi mensili)
            if paths_f is not None and hz != "1g":
                col = 1 if hz == "1m" else 12
                y = paths_f[:, col].astype(float) - 1
                v = np.percentile(y, a * 100)
                row_f[hz] = (v, y[y <= v].mean())
            else:
                row_f[hz] = (np.nan, np.nan)
        out[("Storico", conf)] = row_h
        out[("Cornish-Fisher", conf)] = row_cf
        out[("Proiezione", conf)] = row_f
    return out


def top_drawdowns(nav, k=5):
    eps = sorted(_episodes(nav), key=lambda e: e["depth"])[:k]
    idx = {d: i for i, d in enumerate(nav.index)}
    rows = []
    for e in eps:
        down = idx[e["trough"]] - idx[e["peak"]]
        up = (idx[e["rec"]] - idx[e["trough"]]) if e["rec"] is not None else None
        rows.append(dict(peak=e["peak"], trough=e["trough"], rec=e["rec"], depth=e["depth"], down=down, up=up,
                         total=(down + up) if up is not None else None))
    return rows


def component_risk(R, w):
    """Contributo % di ogni titolo alla volatilità e al CVaR 95% (storico)."""
    X = R.values
    rp = X @ w
    cov = np.cov(X.T)
    pv = math.sqrt(w @ cov @ w)
    vol_c = w * (cov @ w) / pv ** 2
    q = np.percentile(rp, 5)
    tail = rp <= q
    cvar_c = (X[tail] * w).mean(axis=0) / rp[tail].mean()
    return vol_c, cvar_c


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_factors():
    try:
        raw = yf.download(FACTOR_TICKERS, period="4y", auto_adjust=True, progress=False)
    except Exception:
        return pd.DataFrame()
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        df = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw.xs("Close", axis=1, level=1)
    else:
        df = raw
    df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
    return df.sort_index()


def _weekly(df):
    return df.resample("W-FRI").last().pct_change().dropna(how="all")


def factor_analysis(loc_prices, tickers, w, fac):
    """Beta di ogni titolo verso ogni fattore (rendimenti settimanali in valuta locale, 3 anni)
    + regressione multipla del portafoglio sui fattori di stile."""
    if fac is None or fac.empty:
        return None
    rs = _weekly(loc_prices[tickers].ffill(limit=5))
    rf_ = _weekly(fac.ffill(limit=5))
    j = rs.index.intersection(rf_.index)
    rs, rf_ = rs.loc[j].tail(156), rf_.loc[j].tail(156)
    betas = {}
    for f in [c for c in FACTOR_TICKERS if c in rf_.columns]:
        x = rf_[f]
        b = {}
        for t in tickers:
            y = rs[t]
            ok = x.notna() & y.notna()
            if ok.sum() > 40 and x[ok].var() > 0:
                b[t] = float(np.clip(np.cov(y[ok], x[ok])[0, 1] / x[ok].var(), -3, 3))
        betas[f] = b
    # regressione multipla del portafoglio
    need = ["SPY", "IWM", "IWD", "IWF", "MTUM", "QUAL", "IEF"]
    reg = None
    if all(c in rf_.columns for c in need):
        y = (rs[tickers].fillna(0).values @ w)
        X = pd.DataFrame({
            "Mercato": rf_["SPY"], "Small cap vs large": rf_["IWM"] - rf_["SPY"], "Value vs growth": rf_["IWD"] - rf_["IWF"],
            "Momentum": rf_["MTUM"] - rf_["SPY"], "Qualità": rf_["QUAL"] - rf_["SPY"], "Tassi (bond)": rf_["IEF"],
        }).fillna(0)
        ok = np.isfinite(y)
        Xm = np.column_stack([np.ones(ok.sum()), X.values[ok]])
        coef, *_ = np.linalg.lstsq(Xm, y[ok], rcond=None)
        res = y[ok] - Xm @ coef
        dof = max(len(res) - Xm.shape[1], 1)
        s2 = (res ** 2).sum() / dof
        se = np.sqrt(np.diag(s2 * np.linalg.pinv(Xm.T @ Xm)))
        r2 = 1 - (res ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
        reg = dict(names=list(X.columns), beta=coef[1:], t=coef[1:] / se[1:], alpha=coef[0] * 52, r2=r2, n=int(ok.sum()))
    return dict(betas=betas, reg=reg, weeks=len(rs))


def scenario_impacts(tickers, w, ccy, betas):
    rows = []
    for name, f, shock, desc in SCENARIOS:
        if f == "FX":
            per = np.array([shock if ccy.get(t, "USD") in USD_PEGGED else 0.0 for t in tickers])
        else:
            b = (betas or {}).get(f, {})
            if not b:
                continue
            per = np.array([b.get(t, np.nan) * shock for t in tickers])
            per = np.where(np.isfinite(per), per, 0.0)
        contrib = w * per
        rows.append(dict(name=name, desc=desc, port=float(contrib.sum()), per=per, contrib=contrib))
    return rows


# ══════════════════════════════════════════════════════════════════
#  GRAFICA
# ══════════════════════════════════════════════════════════════════
def _kpi(label, value, sub="", color=None):
    return (f"<div style='background:{C['card2']};border:1px solid {C['border']};border-radius:11px;padding:10px 12px'>"
            f"{_lbl(label)}<div style='font-family:JetBrains Mono,monospace;font-size:1.12rem;font-weight:700;color:{color or C['text']}'>{value}</div>"
            f"<div style='font-size:0.68rem;color:{C['dim']};margin-top:2px'>{sub}</div></div>")


def _group(title, icon, items, color):
    return (f"<div style='margin:14px 0 6px;font-size:0.8rem;font-weight:800;letter-spacing:1.2px;text-transform:uppercase;color:{color}'>"
            f"{icon} {title}</div>"
            f"<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:8px'>{''.join(items)}</div>")


def _g(v, good=0.0, invert=False):
    if v is None or not np.isfinite(v):
        return C["text"]
    ok = v >= good
    return C["green"] if (ok != invert) else C["red"]


def metrics_grid(M, rf):
    G, R_, A, B, V, K = C["green"], C["red"], C["accent"], C["amber"], C["violet"], "#C5D2FF"
    has_b = "beta" in M
    rend = [
        _kpi("Rendimento totale", _pct(M["total"], 1, True), f"dal {M['start'].strftime('%d/%m/%Y')}", _g(M["total"])),
        _kpi("Rendimento annuo (CAGR)", _pct(M["cagr"], 1, True), f"benchmark {_pct(M.get('b_cagr'), 1, True)}" if has_b else "", _g(M["cagr"])),
        _kpi("Mese migliore / peggiore", f"{_pct(M['best_m'], 1, True)} / {_pct(M['worst_m'], 1, True)}", "rendimenti mensili"),
        _kpi("Giorno migliore / peggiore", f"{_pct(M['best_d'], 1, True)} / {_pct(M['worst_d'], 1, True)}", "rendimenti giornalieri"),
        _kpi("Giorni positivi", _pct(M["pos_d"], 1), "quota di sedute in guadagno"),
        _kpi("Mesi positivi", _pct(M["pos_m"], 0), "quota di mesi in guadagno"),
    ]
    risk = [
        _kpi("Volatilità annua", _pct(M["vol"], 1), f"benchmark {_pct(M.get('b_vol'), 1)}" if has_b else ""),
        _kpi("Downside deviation", _pct(M["downside"], 1), "volatilità dei soli ribassi"),
        _kpi("Max drawdown", _pct(M["mdd"], 1), f"benchmark {_pct(M.get('b_mdd'), 1)}" if has_b else "", R_),
        _kpi("Drawdown attuale", _pct(M["cur_dd"], 1), "distanza dal massimo", R_ if M["cur_dd"] < -0.05 else C["text"]),
        _kpi("VaR 95% · 1 giorno", _pct(M["var95"], 2), "storico", R_),
        _kpi("CVaR 95% · 1 giorno", _pct(M["cvar95"], 2), "perdita media oltre il VaR", R_),
        _kpi("Ulcer index", _pct(M["ulcer"], 1), "profondità e durata dei cali"),
        _kpi("Tempo sotto il massimo", _pct(M["underwater"], 0), "quota di giorni in drawdown"),
        _kpi("Recupero medio / massimo", f"{_it(M['rec_avg'], 0)} / {_it(M['rec_max'], 0)} gg", "sedute dal picco al nuovo massimo"),
    ]
    rr = [
        _kpi("Sharpe", _it(M["sharpe"], 2), f"risk-free € {_pct(rf, 2)}", _g(M["sharpe"], 0.5)),
        _kpi("Sortino", _it(M["sortino"], 2), "rendimento per unità di ribasso", _g(M["sortino"], 0.7)),
        _kpi("Calmar", _it(M["calmar"], 2), "CAGR / max drawdown", _g(M["calmar"], 0.5)),
        _kpi("Omega", _it(M["omega"], 2), "guadagni / perdite sopra il risk-free", _g(M["omega"], 1.0)),
        _kpi("Pain ratio", _it(M["pain"], 2), "rendimento / drawdown medio", _g(M["pain"], 1.0)),
    ]
    bench = []
    if has_b:
        bench = [
            _kpi("Alpha annuo", _pct(M["alpha"], 1, True), "rendimento oltre quello spiegato dal beta", _g(M["alpha"])),
            _kpi("Beta", _it(M["beta"], 2), "sensibilità al benchmark"),
            _kpi("Correlazione / R²", f"{_it(M['corr'], 2)} / {_it(M['r2'], 2)}", "quanto il benchmark spiega il portafoglio"),
            _kpi("Tracking error storico", _pct(M["te"], 1), "volatilità della differenza col benchmark"),
            _kpi("Tracking error atteso", _pct(M["te_ex"], 1), "stimato coi pesi attuali"),
            _kpi("Information ratio", _it(M["ir"], 2), "extra-rendimento / tracking error", _g(M["ir"])),
            _kpi("Up / down capture", f"{_it(M['up_cap'] * 100, 0)}% / {_it(M['down_cap'] * 100, 0)}%", "quota di rialzi / ribassi catturati"),
            _kpi("Batting average", _pct(M["batting"], 0), "mesi sopra il benchmark", _g(M["batting"], 0.5)),
        ]
    dist = [
        _kpi("Asimmetria (skewness)", _it(M["skew"], 2), "negativa = crolli più ampi dei rialzi", _g(M["skew"])),
        _kpi("Curtosi in eccesso", _it(M["kurt"], 2), "0 = normale · alta = code spesse", R_ if M["kurt"] > 3 else C["text"]),
        _kpi("Eventi estremi (oltre 3σ)", _pct(M["tails"], 2), f"{_it(M['tails_x'], 1)} volte la curva normale", R_ if M["tails_x"] > 2 else C["text"]),
    ]
    conc = [
        _kpi("HHI concentrazione", _it(M["hhi"], 0), "<1.500 diversificato · >2.500 concentrato",
             R_ if M["hhi"] > 2500 else (B if M["hhi"] > 1500 else G)),
        _kpi("Titoli effettivi", _it(M["n_eff"], 1), "quanti titoli 'veri' a parità di peso"),
        _kpi("Peso massimo / primi 3", f"{_pct(M['w_max'], 0)} / {_pct(M['top3'], 0)}", "concentrazione dei pesi"),
        _kpi("Rischio dei primi 3", _pct(M["risk_top3"], 0), "quota di volatilità dei 3 titoli più rischiosi"),
        _kpi("Diversification ratio", _it(M["div_ratio"], 2), "1 = nessun beneficio · più alto = meglio", _g(M["div_ratio"], 1.2)),
    ]
    html = (_group("Rendimento", "📈", rend, G) + _group("Rischio", "🛡️", risk, R_) + _group("Rischio / rendimento", "⚖️", rr, A)
            + (_group("Rispetto al benchmark", "🎯", bench, B) if bench else "") + _group("Forma della distribuzione", "📐", dist, V)
            + _group("Concentrazione e diversificazione", "🧩", conc, K))
    return html


def risk_table_html(T, capital, years):
    cols = [("1g", "1 giorno"), ("1m", "1 mese"), ("1a", "1 anno")]
    th = (f"<th style='padding:8px 10px;text-align:left;font-size:0.66rem;color:{C['dim']};text-transform:uppercase;letter-spacing:1px'>Metodo</th>"
          + "".join(f"<th colspan='2' style='padding:8px 10px;text-align:center;font-size:0.66rem;color:{C['dim']};text-transform:uppercase;"
                    f"letter-spacing:1px;border-left:1px solid {C['border']}'>{lab}</th>" for _, lab in cols))
    th2 = ("<th></th>" + "".join(f"<th style='padding:4px 10px;text-align:right;font-size:0.64rem;color:{C['muted']};border-left:1px solid {C['border']}'>VaR</th>"
                                 f"<th style='padding:4px 10px;text-align:right;font-size:0.64rem;color:{C['muted']}'>CVaR</th>" for _ in cols))
    desc = {"Storico": "quello che è successo davvero", "Cornish-Fisher": "formula corretta per asimmetria e code",
            "Proiezione": "rischio futuro stimato (proiezione completa)"}
    rows = ""
    for meth in ("Storico", "Cornish-Fisher", "Proiezione"):
        for conf in (0.95, 0.99):
            r = T[(meth, conf)]
            cells = ""
            for hz, _ in cols:
                v, cv = r[hz]
                for j, x in enumerate((v, cv)):
                    if x is None or not np.isfinite(x):
                        cells += f"<td style='padding:7px 10px;text-align:right;color:{C['dim']};{'border-left:1px solid ' + C['border'] if j == 0 else ''}'>—</td>"
                    else:
                        cells += (f"<td style='padding:7px 10px;text-align:right;font-family:JetBrains Mono,monospace;font-size:0.8rem;"
                                  f"{'border-left:1px solid ' + C['border'] if j == 0 else ''}'>"
                                  f"<span style='color:{C['red'] if j else '#A3ACBD'}'>{_pct(x, 1)}</span>"
                                  f"<div style='font-size:0.7rem;color:{C['muted']}'>€ {_it(x * capital, 0)}</div></td>")
            first = conf == 0.95
            rows += (f"<tr style='border-top:1px solid {C['border'] if first else 'transparent'}'>"
                     f"<td style='padding:7px 10px;font-size:0.82rem;color:{C['text']}'>"
                     + (f"<b>{meth}</b> <span style='color:{C['muted']}'>· {int(conf * 100)}%</span><div style='font-size:0.68rem;color:{C['dim']}'>{desc[meth]}</div>"
                        if first else f"<span style='color:{C['muted']}'>{meth} · {int(conf * 100)}%</span>")
                     + f"</td>{cells}</tr>")
    return (f"<div style='overflow-x:auto;background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:6px 8px'>"
            f"<table style='width:100%;border-collapse:collapse'><thead><tr>{th}</tr><tr>{th2}</tr></thead><tbody>{rows}</tbody></table></div>"
            f"<div style='font-size:0.74rem;color:{C['dim']};margin-top:6px'>VaR = perdita che si supera solo nel 5% (o 1%) dei casi · "
            f"CVaR = perdita media in quei casi peggiori · valori in euro sul capitale di € {_it(capital, 0)} · storico e Cornish-Fisher "
            f"su {_it(years, 1)} anni di dati comuni ai titoli</div>")


def drawdowns_html(rows):
    th = "".join(f"<th style='padding:8px 10px;text-align:{'left' if i < 3 else 'right'};font-size:0.66rem;color:{C['dim']};"
                 f"text-transform:uppercase;letter-spacing:1px'>{x}</th>"
                 for i, x in enumerate(["Picco", "Minimo", "Recupero", "Profondità", "Discesa", "Risalita", "Durata totale"]))
    body = ""
    for i, r in enumerate(rows):
        f = lambda d: d.strftime("%d/%m/%Y") if d is not None else f"<span style='color:{C['amber']}'>in corso</span>"
        g = lambda n: f"{n} gg" if n is not None else "—"
        body += (f"<tr style='border-top:1px solid {C['border']}'>"
                 f"<td style='padding:7px 10px;font-size:0.82rem;color:{C['text']}'><b style='color:{C['dim']}'>{i + 1}.</b> {f(r['peak'])}</td>"
                 f"<td style='padding:7px 10px;font-size:0.82rem;color:{C['text']}'>{f(r['trough'])}</td>"
                 f"<td style='padding:7px 10px;font-size:0.82rem;color:{C['text']}'>{f(r['rec'])}</td>"
                 f"<td style='padding:7px 10px;text-align:right;font-family:JetBrains Mono,monospace;color:{C['red']};font-weight:700'>{_pct(r['depth'], 1)}</td>"
                 f"<td style='padding:7px 10px;text-align:right;font-family:JetBrains Mono,monospace;color:{C['text']}'>{g(r['down'])}</td>"
                 f"<td style='padding:7px 10px;text-align:right;font-family:JetBrains Mono,monospace;color:{C['text']}'>{g(r['up'])}</td>"
                 f"<td style='padding:7px 10px;text-align:right;font-family:JetBrains Mono,monospace;color:{C['text']}'>{g(r['total'])}</td></tr>")
    return (f"<div style='overflow-x:auto;background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:6px 8px'>"
            f"<table style='width:100%;border-collapse:collapse'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>")


def chart_return_dist(rd, T):
    x = pd.Series(rd).dropna().values * 100
    lo, hi = np.percentile(x, 0.2), np.percentile(x, 99.8)
    edges = np.linspace(lo, hi, 81)
    cnt, _ = np.histogram(np.clip(x, lo, hi), bins=edges)
    ctr = (edges[:-1] + edges[1:]) / 2
    dens = cnt / cnt.sum() / (edges[1] - edges[0])
    mu, sd = x.mean(), x.std()
    v95, v99 = T[("Storico", 0.95)]["1g"][0] * 100, T[("Storico", 0.99)]["1g"][0] * 100
    cols = [_hex_rgba(C["red"] if c <= v95 else (C["green"] if c > 0 else "#64748B"), 0.8) for c in ctr]
    fig = go.Figure(go.Bar(x=ctr, y=dens, width=(edges[1] - edges[0]) * 0.95, marker=dict(color=cols, line=dict(width=0)),
                           name="Rendimenti reali", hovertemplate="%{x:.2f}%<extra></extra>"))
    xx = np.linspace(lo, hi, 300)
    fig.add_trace(go.Scatter(x=xx, y=norm.pdf(xx, mu, sd), mode="lines", name="Curva normale",
                             line=dict(color=C["amber"], width=2, dash="dot")))
    ymax = dens.max() * 1.18
    for v, lab in ((v95, "VaR 95%"), (v99, "VaR 99%")):
        fig.add_vline(x=v, line=dict(color=C["red"], width=1.5, dash="dash"))
        fig.add_annotation(x=v, y=ymax * (0.95 if lab == "VaR 95%" else 0.82), text=f"<b>{lab}</b> {v:.2f}%", showarrow=False,
                           xanchor="right", xshift=-4, font=dict(size=11, color=C["red"]), bgcolor="rgba(15,23,42,0.85)")
    fig.update_yaxes(showticklabels=False, range=[0, ymax])
    fig.update_xaxes(ticksuffix="%")
    _layout(fig, 360, "Distribuzione dei rendimenti giornalieri vs curva normale", legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.08, x=0.55, font=dict(color=C["muted"], size=11)))
    return fig


def chart_components(tickers, w, vol_c, cvar_c):
    order = np.argsort(cvar_c)
    t = [tickers[i] for i in order]
    fig = go.Figure()
    for vals, name, col in ((w, "Peso", C["accent"]), (vol_c, "Contributo alla volatilità", C["amber"]),
                            (cvar_c, "Contributo al CVaR 95%", C["red"])):
        fig.add_trace(go.Bar(y=t, x=[vals[i] * 100 for i in order], orientation="h", name=name,
                             marker_color=_hex_rgba(col, 0.82), hovertemplate="%{y}: %{x:.1f}%<extra>" + name + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.22, bargroupgap=0.05)
    _layout(fig, max(320, 46 * len(t) + 100), "Chi porta il rischio: peso, volatilità e perdite estreme", legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.07, x=0, font=dict(color=C["muted"], size=11)))
    fig.update_xaxes(ticksuffix="%")
    return fig


def chart_scenarios(rows, capital):
    names = [r["name"] for r in rows]
    vals = [r["port"] * 100 for r in rows]
    fig = go.Figure(go.Bar(y=names, x=vals, orientation="h",
                           marker_color=[_hex_rgba(C["red"] if v < 0 else C["green"], 0.85) for v in vals],
                           text=[f"{v:+.1f}%  ·  € {_it(v / 100 * capital, 0)}" for v in vals], textposition="outside",
                           textfont=dict(color=C["text"], size=11), cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
    lo = min(vals + [0])
    fig.update_xaxes(range=[lo * 1.45, max(max(vals), 0) + abs(lo) * 0.1 + 1], ticksuffix="%")
    fig.update_yaxes(autorange="reversed")
    _layout(fig, 60 + 46 * len(rows), "Stress test ipotetici · impatto stimato sul portafoglio")
    return fig


def chart_scenario_heat(rows, tickers):
    Z = np.array([r["contrib"] * 100 for r in rows]).T
    lim = max(np.abs(Z).max(), 0.5)
    fig = go.Figure(go.Heatmap(z=Z, x=[r["name"] for r in rows], y=tickers, zmid=0, zmin=-lim, zmax=lim,
                               colorscale=[[0, "#6B7689"], [0.5, "#0B101C"], [1, "#7C9BFF"]],
                               text=[[f"{v:+.1f}" for v in row] for row in Z], texttemplate="%{text}",
                               textfont=dict(size=10, color=C["text"]), xgap=2, ygap=2, showscale=False,
                               hovertemplate="%{y} · %{x}: %{z:+.2f} punti<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    _layout(fig, max(300, 34 * len(tickers) + 120), "Contributo di ogni titolo a ogni scenario (punti percentuali)")
    return fig


def chart_factors(reg):
    names, b, t = reg["names"], reg["beta"], reg["t"]
    cols = [_hex_rgba(C["accent"] if v >= 0 else C["violet"], 0.9 if abs(tt) >= 2 else 0.35) for v, tt in zip(b, t)]
    fig = go.Figure(go.Bar(y=names, x=b, orientation="h", marker_color=cols,
                           text=[f"{v:+.2f}  (t {tt:+.1f})" for v, tt in zip(b, t)], textposition="outside",
                           textfont=dict(color=C["text"], size=11), cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    lim = max(np.abs(b).max() * 1.6, 0.5)
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor=C["dim"])
    fig.update_yaxes(autorange="reversed")
    _layout(fig, 340, f"Esposizione ai fattori · R² {reg['r2']:.0%} · {reg['n']} settimane")
    return fig


def chart_currency(tickers, w, ccy):
    exp = {}
    for t, wt in zip(tickers, w):
        exp[ccy.get(t, "USD")] = exp.get(ccy.get(t, "USD"), 0) + wt
    items = sorted(exp.items(), key=lambda x: -x[1])
    pal = {"EUR": "#6384FF", "USD": "#7C9BFF", "GBP": "#9DB2FF", "JPY": "#E3A857", "KRW": "#C5D2FF", "CHF": "#8C96A8",
           "HKD": "#8FA8FF", "DKK": "#A9BCFF", "SEK": "#FF9F43", "CAD": "#9DB2FF"}
    fig = go.Figure(go.Pie(labels=[i[0] for i in items], values=[i[1] for i in items], hole=0.62, sort=False,
                           marker=dict(colors=[pal.get(i[0], "#64748B") for i in items], line=dict(color="#070B14", width=3)),
                           textinfo="label+percent", textfont=dict(size=12, color="#F8FAFC"),
                           hovertemplate="%{label}: %{percent}<extra></extra>"))
    non_eur = 1 - exp.get("EUR", 0)
    fig.add_annotation(text=f"<b>{non_eur * 100:.0f}%</b><br><span style='font-size:11px;color:{C['muted']}'>fuori dall'euro</span>",
                       showarrow=False, font=dict(size=20, color=C["text"]))
    _layout(fig, 320, "Esposizione valutaria")
    fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=46, b=0))
    return fig