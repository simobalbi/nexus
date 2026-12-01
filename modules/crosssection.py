# ============================================================
#  NEXUS — modules/crosssection.py  (v2 — S&P 500)
#  Motore cross-sezionale: edge RELATIVO sector-neutral
#
#  Protocollo fissato a priori (nessuna ottimizzazione sui risultati):
#   - Universo: costituenti S&P 500 con settore GICS
#   - 14 fattori con evidenza accademica pubblicata
#   - Target: rendimento futuro in eccesso rispetto alla media del SETTORE
#   - Ensemble 50/50: composito a segni teorici (zero parametri stimati)
#     + ridge regression walk-forward con purging
#   - Significatività: t-stat Newey-West sull'Information Coefficient
#   - Hold-out: ultimi ~2 anni valutati separatamente
#   - Backtest long-short quintili, periodi non sovrapposti, costi 10 bp
# ============================================================

import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf

XS_HORIZONS = [(15, 11), (30, 21), (60, 42)]
STEP = 5            # campionamento ogni 5 sedute
REFIT = 13          # riaddestramento ~trimestrale
MIN_TRAIN = 150     # ~3 anni di campioni prima del primo test
HOLDOUT = 100       # ~2 anni di campioni finali per il test separato
MIN_NAMES = 50      # titoli minimi per data
COST_BP = 10        # costo per operazione (bp)
T_STRONG = 2.5
T_WEAK = 2.0
T_HOLD = 1.0        # l'hold-out deve essere significativo da solo, non solo positivo
NW_MIN_LAGS = 13    # ~1 trimestre di ritardi nel Newey-West

WIKI_PAGES = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}
# chiave: (etichetta, indici, costo per operazione in bp)
UNIVERSES = {
    "midsmall": ("S&P 400 + S&P 600 (mid + small cap)", ["sp400", "sp600"], 25),
    "small": ("S&P 600 (small cap)", ["sp600"], 30),
    "mid": ("S&P 400 (mid cap)", ["sp400"], 20),
    "large": ("S&P 500 (large cap)", ["sp500"], 10),
    "all": ("S&P 1500 (large + mid + small)", ["sp500", "sp400", "sp600"], 18),
}
DEFAULT_UNI = "midsmall"
MIN_PRICE = 3.0            # filtro di negoziabilità
MIN_DOLLAR_VOL = 2e6       # controvalore mediano giornaliero minimo ($)
CHUNK = 150                # titoli per blocco di download

# Universo di riserva se Wikipedia non è raggiungibile
FALLBACK = {
    **{t: "Information Technology" for t in ["AAPL", "MSFT", "NVDA", "AMD", "INTC", "QCOM", "TXN", "AVGO", "MU", "ADI",
                                             "AMAT", "LRCX", "KLAC", "ORCL", "CSCO", "IBM", "ADBE", "CRM", "INTU", "NOW"]},
    **{t: "Communication Services" for t in ["GOOGL", "META", "NFLX", "DIS", "CMCSA", "VZ", "T"]},
    **{t: "Consumer Discretionary" for t in ["AMZN", "HD", "LOW", "MCD", "NKE", "SBUX", "TJX", "BKNG", "TSLA"]},
    **{t: "Consumer Staples" for t in ["PG", "KO", "PEP", "WMT", "COST", "CL", "MDLZ", "MO"]},
    **{t: "Health Care" for t in ["JNJ", "UNH", "PFE", "MRK", "ABBV", "LLY", "TMO", "ABT", "AMGN", "GILD"]},
    **{t: "Financials" for t in ["JPM", "BAC", "WFC", "C", "GS", "MS", "AXP", "BLK", "SCHW"]},
    **{t: "Industrials" for t in ["CAT", "DE", "HON", "GE", "UNP", "UPS", "BA", "LMT", "RTX", "MMM"]},
    **{t: "Energy" for t in ["XOM", "CVX", "COP", "SLB", "EOG"]},
    **{t: "Utilities" for t in ["NEE", "DUK", "SO"]},
    **{t: "Real Estate" for t in ["AMT", "PLD"]},
    **{t: "Materials" for t in ["LIN", "APD", "SHW"]},
}

YAHOO_TO_GICS = {
    "Technology": "Information Technology", "Healthcare": "Health Care",
    "Financial Services": "Financials", "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples", "Basic Materials": "Materials",
    "Communication Services": "Communication Services", "Industrials": "Industrials",
    "Energy": "Energy", "Utilities": "Utilities", "Real Estate": "Real Estate",
}

# Segno atteso dalla letteratura (+1 = valore alto → sovraperformance)
PRIOR_SIGNS = {
    "rev_5": -1,        # Lehmann (1990), Jegadeesh (1990)
    "rev_21": -1,       # short-term reversal mensile
    "mom_12_1": +1,     # Jegadeesh & Titman (1993)
    "resid_mom": +1,    # Blitz, Huij & Martens (2011)
    "near_high": +1,    # George & Hwang (2004)
    "vol_63": -1,       # Ang, Hodrick, Xing & Zhang (2006)
    "idio_vol": -1,     # Ang et al. (2006)
    "max_21": -1,       # Bali, Cakici & Whitelaw (2011)
    "beta": -1,         # Frazzini & Pedersen (2014) — betting against beta
    "skew_63": -1,      # Boyer, Mitton & Vorkink (2010)
    "ind_mom": +1,      # Moskowitz & Grinblatt (1999)
    "sec_rev": -1,      # reversal relativo al settore (Da, Liu & Schaumburg 2014)
    "amihud": +1,       # Amihud (2002) — premio di illiquidità
    "abn_turn": 0,      # volume anomalo: evidenza ambigua → solo nel modello stimato
}

XS_LABELS = {
    "rev_5": "Reversal 1 settimana", "rev_21": "Reversal 1 mese", "mom_12_1": "Momentum 12-1",
    "resid_mom": "Momentum residuo", "near_high": "Vicinanza massimo 52s", "vol_63": "Volatilità 3M",
    "idio_vol": "Volatilità idiosincratica", "max_21": "Effetto MAX", "beta": "Beta (BAB)",
    "skew_63": "Asimmetria rendimenti", "ind_mom": "Momentum di settore", "sec_rev": "Reversal vs settore",
    "amihud": "Illiquidità (Amihud)", "abn_turn": "Volume anomalo",
}

LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#E2E8F0", family="Inter, Arial, sans-serif", size=12),
    xaxis=dict(gridcolor="#162038", zeroline=False), yaxis=dict(gridcolor="#162038", zeroline=False),
    margin=dict(l=10, r=10, t=60, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)),
)


# ── UNIVERSO E DATI ───────────────────────────────────────

import os, pickle, hashlib, time as _time
DISK = os.path.join("dataengine", "cache", "xs")


def _disk_get(name, max_age_h):
    try:
        p = os.path.join(DISK, name)
        if os.path.exists(p) and (_time.time() - os.path.getmtime(p)) < max_age_h * 3600:
            with open(p, "rb") as fh:
                return pickle.load(fh)
    except Exception:
        pass
    return None


def _disk_put(name, obj):
    try:
        os.makedirs(DISK, exist_ok=True)
        with open(os.path.join(DISK, name), "wb") as fh:
            pickle.dump(obj, fh)
    except Exception:
        pass


def _key(tickers):
    return hashlib.md5(",".join(sorted(tickers)).encode()).hexdigest()[:12]


def _fetch_wiki(url):
    import requests
    from bs4 import BeautifulSoup
    warnings.filterwarnings("ignore")
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=25, verify=False).text
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        head = [th.get_text(strip=True).lower() for th in table.find_all("th")[:12]]
        si = next((i for i, x in enumerate(head) if x in ("symbol", "ticker symbol", "ticker")), None)
        gi = next((i for i, x in enumerate(head) if "gics sector" in x or x == "sector"), None)
        if si is None or gi is None:
            continue
        out = {}
        for tr in table.find_all("tr")[1:]:
            cells = tr.find_all(["td", "th"])
            if len(cells) > max(si, gi):
                sym = cells[si].get_text(strip=True).replace(".", "-")
                if sym:
                    out[sym] = cells[gi].get_text(strip=True)
        if len(out) > 100:
            return out
    return {}

@st.cache_data(ttl=7 * 86400, show_spinner=False)
def _get_universe(uni=DEFAULT_UNI):
    label, pages, _ = UNIVERSES.get(uni, UNIVERSES[DEFAULT_UNI])
    cached = _disk_get(f"universe_{uni}.pkl", 7 * 24)
    if cached:
        return cached, label
    out = {}
    for pg in pages:
        try:
            out.update(_fetch_wiki(WIKI_PAGES[pg]))
        except Exception:
            pass
    if len(out) > 300:
        _disk_put(f"universe_{uni}.pkl", out)
        return out, label
    return dict(FALLBACK), "universo ridotto (~85 titoli — Wikipedia non raggiungibile)"


@st.cache_data(ttl=86400, show_spinner=False)
def _load_panel(tickers):
    fname = f"panel_{_key(tickers)}.pkl"
    cached = _disk_get(fname, 20)
    if cached is not None:
        return cached
    closes, vols = [], []
    tl = list(tickers)
    for i in range(0, len(tl), CHUNK):
        part = tl[i:i + CHUNK]
        for attempt in range(3):
            try:
                raw = yf.download(part, period="10y", auto_adjust=True, progress=False, threads=True)
                lv0 = raw.columns.get_level_values(0)
                closes.append(raw["Close"])
                if "Volume" in lv0:
                    vols.append(raw["Volume"])
                break
            except Exception:
                _time.sleep(2 + attempt * 3)
    if not closes:
        return None, None
    close = pd.concat(closes, axis=1)
    close = close.loc[:, ~close.columns.duplicated()].copy()
    volume = pd.concat(vols, axis=1) if vols else None
    if volume is not None:
        volume = volume.loc[:, ~volume.columns.duplicated()].copy()
    for df in (close, volume):
        if df is not None and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
    if "SPY" not in close.columns:
        return None, None
    idx = close["SPY"].dropna().index
    close = close.reindex(idx).ffill(limit=3)
    if volume is not None:
        volume = volume.reindex(idx)
    _disk_put(fname, (close, volume))
    return close, volume


def _tradable(px, vol):
    """Maschera di negoziabilità: prezzo e controvalore minimi (calcolati solo sul passato)."""
    ok = px > MIN_PRICE
    if vol is not None:
        ok &= (px * vol).rolling(63, min_periods=40).median() > MIN_DOLLAR_VOL
    return ok


def current_universe():
    uni = st.session_state.get("xs_universe", DEFAULT_UNI)
    return uni if uni in UNIVERSES else DEFAULT_UNI


# ── FATTORI ───────────────────────────────────────────────

def _sector_mean(df, sec):
    return df.T.groupby(sec).transform("mean").T


def _features(px, vol, spy, sec):
    lr = np.log(px).diff()
    m = np.log(spy).diff()
    W = 252
    cov = lr.mul(m, axis=0).rolling(W).mean() - lr.rolling(W).mean().mul(m.rolling(W).mean(), axis=0)
    beta = cov.div(m.rolling(W).var(ddof=0), axis=0)
    resid = lr - beta.shift(1).mul(m, axis=0)
    f = {
        "rev_5": np.log(px / px.shift(5)),
        "rev_21": np.log(px / px.shift(21)),
        "mom_12_1": np.log(px.shift(21) / px.shift(252)),
        "resid_mom": resid.rolling(231).sum().shift(21) / resid.rolling(231).std().shift(21),
        "near_high": px / px.rolling(252).max(),
        "vol_63": lr.rolling(63).std(),
        "idio_vol": resid.rolling(63).std(),
        "max_21": lr.rolling(21).max(),
        "beta": beta,
        "skew_63": lr.rolling(63).skew(),
    }
    f["ind_mom"] = _sector_mean(f["mom_12_1"], sec)
    f["sec_rev"] = f["rev_21"] - _sector_mean(f["rev_21"], sec)
    if vol is not None:
        dollar = (px * vol).replace(0, np.nan)
        f["amihud"] = np.log((lr.abs() / dollar).rolling(21).mean() * 1e9)
        f["abn_turn"] = np.log(vol.rolling(21).mean() / vol.rolling(252).mean())
    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in f.items()}


def _xrank(df):
    return df.rank(axis=1, pct=True) - 0.5


def _ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def _nw_t(x, lags):
    x = np.asarray(x, float)
    n = len(x)
    if n < 10:
        return 0.0
    mu = x.mean()
    e = x - mu
    s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return float(mu / np.sqrt(s / n)) if s > 0 else 0.0


def _row_rank(a):
    """Rango percentile centrato per riga, ignorando NaN."""
    return pd.DataFrame(a).rank(axis=1, pct=True).values - 0.5


# ── MOTORE ────────────────────────────────────────────────

def compute_cross_edge(ticker):
    return _compute_cross_edge(ticker, current_universe())


@st.cache_data(ttl=86400, show_spinner=False)
def _compute_cross_edge(ticker, uni):
    sectors, uni_src = _get_universe(uni)
    cost_bp = UNIVERSES[uni][2]
    member = ticker in sectors
    sectors = dict(sectors)
    if ticker not in sectors:
        sec_t = "Other"
        try:
            sec_t = YAHOO_TO_GICS.get(yf.Ticker(ticker).info.get("sector"), "Other")
        except Exception:
            pass
        sectors[ticker] = sec_t

    close, volume = _load_panel(tuple(sorted(set(sectors) | {"SPY"})))
    if close is None:
        return {"error": "Impossibile scaricare i dati dell'universo."}
    spy = close["SPY"]
    px = close.drop(columns=["SPY"])
    px = px.loc[:, px.notna().sum() > 600]
    if ticker not in px.columns:
        return {"error": f"Storico insufficiente per {ticker} nell'analisi cross-sezionale."}
    vol = volume[px.columns] if volume is not None else None
    sec = pd.Series([sectors.get(c, "Other") for c in px.columns], index=px.columns)

    feats = _features(px, vol, spy, sec)
    elig = _tradable(px, vol)
    elig[ticker] = True
    feats = {k: v.where(elig) for k, v in feats.items()}
    names = list(feats.keys())
    n_all = len(px)
    samp = np.arange(260, n_all, STEP)
    if samp[-1] != n_all - 1:
        samp = np.append(samp, n_all - 1)
    dates = px.index[samp]
    stocks = np.array(px.columns)
    F = np.stack([_xrank(feats[k]).iloc[samp].values for k in names])
    signs = np.array([PRIOR_SIGNS.get(k, 0) for k in names], float)
    feat_ok = ~np.isnan(F).any(0)

    # Composito teorico: nessun parametro stimato sui dati
    prior = np.tensordot(signs, np.nan_to_num(F), axes=(0, 0)) / max(np.abs(signs).sum(), 1)
    prior[~feat_ok] = np.nan

    out = {"error": None, "horizons": {}, "n_stocks": len(stocks), "universe": uni_src,
           "sector": sectors.get(ticker, "Other"), "labels": names, "cost_bp": cost_bp, "member": member}

    for cal, h in XS_HORIZONS:
        fwd = np.log(px.shift(-h) / px)
        ex = (fwd - _sector_mean(fwd, sec)).iloc[samp].values
        Yr = _row_rank(ex)
        valid = feat_ok & ~np.isnan(ex)
        nd = len(dates)
        purge = int(np.ceil(h / STEP)) + 1
        ridge_p = np.full(ex.shape, np.nan)

        for t0 in range(MIN_TRAIN, nd, REFIT):
            tr_end = t0 - purge
            mtr = valid[:tr_end]
            if mtr.sum() < 5000:
                continue
            w = _ridge(F[:, :tr_end, :][:, mtr].T, Yr[:tr_end][mtr], lam=mtr.sum() * 0.01)
            te = slice(t0, min(t0 + REFIT, nd))
            ridge_p[te] = np.tensordot(w, F[:, te, :], axes=(0, 0))
        ridge_p[~feat_ok] = np.nan

        ens = 0.5 * _row_rank(prior) + 0.5 * _row_rank(ridge_p)

        # ── Valutazione out-of-sample ──
        rows, pooled_q, pooled_r = [], [], []
        for d in range(nd):
            mm = valid[d] & ~np.isnan(ens[d])
            if mm.sum() < MIN_NAMES:
                continue
            p, r, pr = ens[d][mm], ex[d][mm], prior[d][mm]
            rp = pd.Series(p).rank(method="first").values
            rr = pd.Series(r).rank().values
            rpr = pd.Series(pr).rank().values
            ic = np.corrcoef(rp, rr)[0, 1]
            ic_prior = np.corrcoef(rpr, rr)[0, 1]
            q = np.minimum(((rp - 1) / len(rp) * 5).astype(int), 4)
            names_d = stocks[mm]
            rows.append((d, ic, ic_prior, r[q == 4].mean() - r[q == 0].mean(),
                         set(names_d[q == 4]), set(names_d[q == 0])))
            pooled_q.append(q)
            pooled_r.append(r)
        if len(rows) < 60:
            out["horizons"][cal] = None
            continue

        d_idx = np.array([x[0] for x in rows])
        ic = np.array([x[1] for x in rows])
        ic_prior = np.array([x[2] for x in rows])
        lags = max(int(np.ceil(h / STEP)), NW_MIN_LAGS)  # copre l'autocorrelazione da caratteristiche persistenti
        t_all = _nw_t(ic, lags)
        t_prior = _nw_t(ic_prior, lags)
        hold = d_idx >= (d_idx.max() - HOLDOUT)
        ic_hold = float(ic[hold].mean()) if hold.sum() > 10 else None
        t_hold = _nw_t(ic[hold], lags) if hold.sum() > 10 else None

        # ── Backtest long-short su periodi NON sovrapposti, con costi ──
        k = max(1, int(np.ceil(h / STEP)))
        net, gross, eq_dates = [], [], []
        prev_L = prev_S = None
        for i in range(0, len(rows), k):
            _, _, _, spread, L, S = rows[i]
            if prev_L is None:
                turn = 1.0
            else:
                turn = 0.5 * (len(L - prev_L) / max(len(L), 1) + len(S - prev_S) / max(len(S), 1))
            cost = turn * 2 * 2 * cost_bp / 10000
            gross.append(spread)
            net.append(spread - cost)
            eq_dates.append(dates[rows[i][0]])
            prev_L, prev_S = L, S
        net, gross = np.array(net), np.array(gross)
        ppy = 252 / h
        sharpe = float(net.mean() / net.std(ddof=1) * np.sqrt(ppy)) if net.std() > 0 else 0.0
        sharpe_g = float(gross.mean() / gross.std(ddof=1) * np.sqrt(ppy)) if gross.std() > 0 else 0.0

        pq, pr_ = np.concatenate(pooled_q), np.concatenate(pooled_r)
        quint = [(qi + 1, float(pr_[pq == qi].mean() * 100), float((pr_[pq == qi] > 0).mean() * 100)) for qi in range(5)]

        # ── Classifica di oggi (modello finale su tutto lo storico noto) ──
        w = _ridge(F[:, valid].T, Yr[valid], lam=valid.sum() * 0.01)
        ridge_today = np.tensordot(w, F[:, -1, :], axes=(0, 0))
        ridge_today[~feat_ok[-1]] = np.nan
        ens_today = 0.5 * _row_rank(prior[-1][None, :])[0] + 0.5 * _row_rank(ridge_today[None, :])[0]
        ranking = pd.Series(ens_today, index=stocks).dropna().sort_values(ascending=False)
        pct = ranking.rank(pct=True)
        tk_pct = float(pct[ticker]) * 100 if ticker in pct.index else None
        tk_q = int(min(4, np.floor(tk_pct / 100 * 5))) + 1 if tk_pct is not None else None

        th = t_hold or 0
        if t_all > T_STRONG and th > T_HOLD and sharpe > 0:
            level = "confermato"
        elif t_all > T_WEAK and th > T_HOLD / 2:
            level = "probabile"
        else:
            level = "assente"

        out["horizons"][cal] = {
            "ic_mean": float(ic.mean()), "ic_hit": float((ic > 0).mean() * 100),
            "t_stat": t_all, "t_prior": t_prior, "ic_prior": float(ic_prior.mean()),
            "ic_hold": ic_hold, "t_hold": t_hold, "level": level, "sig": level != "assente",
            "sharpe": sharpe, "sharpe_gross": sharpe_g, "ls_ann": float(net.mean() * ppy * 100),
            "equity": (list(eq_dates), np.cumsum(net)), "n_dates": len(ic), "quint": quint,
            "weights": dict(zip(names, w.tolist())), "ic_series": list(zip(dates[d_idx], ic)),
            "ranking": ranking, "tk_pct": tk_pct, "tk_q": tk_q,
            "hold_start": dates[d_idx[hold][0]] if hold.any() else None,
        }
    return out


# ── INTERFACCIA ───────────────────────────────────────────

def _note(text):
    st.markdown(f'<div style="font-size:0.78rem;color:#64748B;line-height:1.65;margin:6px 0 14px 0;">{text}</div>',
                unsafe_allow_html=True)


def _verdict(hz):
    if hz is None or hz["tk_q"] is None:
        return "Dati insufficienti", "#94A3B8", ""
    q = hz["tk_q"]
    s = hz["quint"][q - 1]
    detail = (f"Storicamente i titoli in questo quintile hanno reso {s[1]:+.2f}% vs il proprio settore, "
              f"battendolo il {s[2]:.0f}% delle volte")
    if hz["level"] == "assente":
        return "Nessun edge dimostrato", "#94A3B8", detail
    tag = " (edge confermato)" if hz["level"] == "confermato" else " (edge probabile)"
    labels = {5: ("Sovraperformance attesa", "#7C9BFF"), 4: ("Lieve sovraperformance", "#A9BCFF"),
              3: ("In linea con il settore", "#E3A857"), 2: ("Lieve sottoperformance", "#FF9F43"),
              1: ("Sottoperformance attesa", "#8C96A8")}
    v, c = labels[q]
    return v + tag, c, detail


def render_cross_summary(xs):
    if not xs or xs.get("error"):
        return
    st.markdown(f"##### 🌐 Edge relativo vs settore — motore cross-sezionale ({xs['n_stocks']} titoli)")
    cols = st.columns(3)
    for col, (cal, _) in zip(cols, XS_HORIZONS):
        hz = xs["horizons"].get(cal)
        v, c, detail = _verdict(hz)
        pct = f"{hz['tk_pct']:.0f}° percentile" if hz and hz["tk_pct"] is not None else "—"
        extra = f"IC {hz['ic_mean']:+.3f} · t {hz['t_stat']:.1f} · Sharpe netto {hz['sharpe']:.2f}" if hz else ""
        col.markdown(f"""
        <div class="nexus-card" style="border-color:{c}55;">
            <div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;letter-spacing:1px;">Vs settore · {cal} giorni</div>
            <div style="font-size:1.6rem;font-weight:700;color:{c};font-family:'JetBrains Mono',monospace;margin:6px 0;">{pct}</div>
            <div style="font-size:0.85rem;font-weight:600;color:{c};margin-bottom:8px;">{v}</div>
            <div style="font-size:0.72rem;color:#94A3B8;line-height:1.6;">{detail}<br><span style="color:#475569;">{extra}</span></div>
        </div>""", unsafe_allow_html=True)
    _note(f"Percentile del titolo oggi per rendimento atteso <b>rispetto ai titoli del suo settore</b> "
          f"({xs['sector']}), su un universo {xs['universe']}. L'edge è relativo: se tutto il settore scende, "
          "il titolo può scendere comunque — ma dovrebbe fare meglio o peggio dei pari.")


def render_universe_selector(ticker):
    keys = list(UNIVERSES)
    if "xs_universe" not in st.session_state:
        st.session_state["xs_universe"] = DEFAULT_UNI
    st.selectbox("🌍 Universo di ricerca", keys, key="xs_universe",
                 format_func=lambda k: f"{UNIVERSES[k][0]} · costi {UNIVERSES[k][2]} bp")
    _note("Le anomalie di mercato sono molto più forti su <b>mid e small cap</b>: meno analisti le seguono e i grandi fondi "
          "non possono investirci per limiti di capacità. È il terreno dove un investitore privato ha un vantaggio strutturale. "
          f"Ad ogni data sono esclusi i titoli sotto {MIN_PRICE:.0f}$ o con meno di {MIN_DOLLAR_VOL/1e6:.0f} milioni $ scambiati al "
          "giorno: un edge su titoli non negoziabili non vale nulla. Il primo download di un universo nuovo richiede alcuni "
          "minuti, poi i dati restano salvati su disco (prezzi 1 giorno, utili 7 giorni).")


def render_cross_tab(ticker, xs):
    render_universe_selector(ticker)
    if xs and not xs.get("error") and not xs.get("member", True):
        st.caption(f"ℹ️ {ticker} non fa parte di questo universo: viene inserito e valutato rispetto ai suoi titoli.")
    with st.spinner("Laboratorio Edge: download sorprese utili e ricerca su centinaia di segnali (la prima volta alcuni minuti)..."):
        try:
            lab = compute_edge_lab(ticker)
        except Exception as e:
            lab = {"error": f"Laboratorio non disponibile: {e}"}
    render_lab(ticker, lab)
    st.markdown("---")
    st.markdown("##### 🌐 Motore cross-sezionale — chi batterà il proprio settore?")
    _note("Il modello viene addestrato su <b>tutti i titoli dell'S&P 500 insieme</b> con 14 fattori pubblicati in letteratura "
          "accademica. Prevede il rendimento <b>rispetto alla media del settore</b>, eliminando sia il rumore del mercato sia "
          "quello dei settori. Il segnale è un ensemble 50/50 tra un composito con i segni teorici (nessun parametro adattato "
          "ai dati, quindi immune all'overfitting) e una regressione ridge riaddestrata ogni trimestre solo sul passato. "
          "Il protocollo è stato fissato prima di guardare i risultati.")
    if not xs or xs.get("error"):
        st.warning(xs.get("error") if xs else "Motore cross-sezionale non disponibile.")
        return
    st.caption(f"Universo: {xs['universe']} · {xs['n_stocks']} titoli con storico sufficiente")

    rows = []
    for cal, _ in XS_HORIZONS:
        hz = xs["horizons"].get(cal)
        if not hz:
            continue
        lvl = {"confermato": "✅ Confermato", "probabile": "🟡 Probabile", "assente": "❌ Assente"}[hz["level"]]
        rows.append({
            "Orizzonte": f"{cal}g",
            "Edge": lvl,
            "IC medio": f"{hz['ic_mean']:+.3f}",
            "t-stat (NW)": f"{hz['t_stat']:.2f}",
            "IC hold-out": f"{hz['ic_hold']:+.3f}" if hz["ic_hold"] is not None else "N/D",
            "Sharpe L/S netto": f"{hz['sharpe']:.2f}",
            "Rend. L/S annuo netto": f"{hz['ls_ann']:+.1f}%",
            "t solo teoria": f"{hz['t_prior']:.2f}",
            f"{ticker} oggi": f"{hz['tk_pct']:.0f}° pct (Q{hz['tk_q']})" if hz["tk_pct"] is not None else "N/D",
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        _note(f"<b>Confermato</b> = t-stat &gt; {T_STRONG} su tutto il periodo out-of-sample, IC positivo nel hold-out "
              f"degli ultimi ~2 anni con t &gt; {T_HOLD} e Sharpe long-short positivo dopo i costi. <b>Probabile</b> = t &gt; {T_WEAK} "
              "e hold-out coerente. <b>t-stat Newey-West</b>: corregge per la sovrapposizione dei periodi, è il test standard nella "
              "ricerca quantitativa. <b>Sharpe L/S netto</b>: portafoglio che compra il quintile migliore e vende il peggiore, "
              f"su periodi non sovrapposti, con {xs.get('cost_bp', COST_BP)} bp di costo per operazione. <b>t solo teoria</b>: il composito a segni "
              "accademici da solo — se è alto, il segnale non dipende da nulla di stimato sui dati.")

    hz = xs["horizons"].get(30) or next((xs["horizons"][c] for c, _ in XS_HORIZONS if xs["horizons"].get(c)), None)
    if not hz:
        return

    c1, c2 = st.columns(2)
    with c1:
        q = hz["quint"]
        fig = go.Figure(go.Bar(
            x=[f"Q{a}" for a, _, _ in q], y=[b for _, b, _ in q],
            marker_color=["#8C96A8", "#FF9F43", "#E3A857", "#A9BCFF", "#7C9BFF"],
            text=[f"{b:+.2f}%<br>batte il settore {c:.0f}%" for _, b, c in q], textposition="outside"))
        fig.add_hline(y=0, line_color="#475569")
        fig.update_layout(**LAYOUT, height=380, title="Rendimento vs settore per quintile previsto (30g, out-of-sample)")
        fig.update_yaxes(title="Rendimento in eccesso medio (%)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        eq_d, eq = hz["equity"]
        fig = go.Figure(go.Scatter(x=[str(pd.Timestamp(d).date()) for d in eq_d], y=eq * 100,
                                   line=dict(color="#7C9BFF", width=2),
                                   fill="tozeroy", fillcolor="rgba(124,155,255,0.06)", name="L/S netto"))
        if hz["hold_start"] is not None:
            x0 = str(pd.Timestamp(hz["hold_start"]).date())
            fig.add_shape(type="line", x0=x0, x1=x0, yref="paper", y0=0, y1=1,
                          line=dict(color="#E3A857", dash="dash"))
            fig.add_annotation(x=x0, yref="paper", y=1, text="Hold-out", showarrow=False,
                               font=dict(color="#E3A857", size=10), yshift=8)
        fig.update_layout(**LAYOUT, height=380, title="Backtest long-short quintili (30g), rendimento cumulato netto %")
        st.plotly_chart(fig, use_container_width=True)
    _note("A sinistra: se il modello funziona le barre salgono in ordine da Q1 a Q5. A destra: rendimento cumulato di un "
          "portafoglio neutrale al mercato e ai settori. La parte dopo la linea arancione è il periodo di hold-out.")

    c1, c2 = st.columns(2)
    with c1:
        wts = pd.Series(hz["weights"]).rename(index=XS_LABELS).sort_values()
        fig = go.Figure(go.Bar(x=wts.values, y=wts.index, orientation="h",
                               marker_color=["#7C9BFF" if v > 0 else "#8C96A8" for v in wts.values]))
        fig.update_layout(**LAYOUT, height=460, title="Pesi stimati dalla ridge (30g)")
        fig.update_xaxes(title="Verde = favorisce sovraperformance")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        ic_s = pd.Series({d: v for d, v in hz["ic_series"]})
        fig = go.Figure(go.Scatter(x=[str(pd.Timestamp(d).date()) for d in ic_s.index], y=ic_s.cumsum().values,
                                   line=dict(color="#6384FF", width=2)))
        fig.update_layout(**LAYOUT, height=460, title="IC cumulato (30g) — pendenza stabile = segnale persistente")
        st.plotly_chart(fig, use_container_width=True)

    rk = hz["ranking"]
    fmt = lambda s: pd.DataFrame({"Titolo": s.index, "Punteggio": [f"{v:+.3f}" for v in s.values]})
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**🟢 Top 15 oggi — maggior rendimento atteso vs settore (30g)**")
        st.dataframe(fmt(rk.head(15)), use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**🔴 Bottom 15 oggi — minor rendimento atteso vs settore (30g)**")
        st.dataframe(fmt(rk.tail(15).iloc[::-1]), use_container_width=True, hide_index=True)

    _note("<b>Limiti onesti:</b> l'universo usa i costituenti <i>attuali</i> dell'S&P 500 — aziende sopravvissute e cresciute "
          "(survivorship bias), quindi i risultati storici possono essere un po' ottimistici. Il backtest non include lo "
          "slippage sui titoli meno liquidi né il costo del prestito titoli per le vendite allo scoperto. "
          "Un IC di 0.02–0.04 significa sbagliare spesso sul singolo titolo e guadagnare sulla media di molte posizioni.")


# ════════════════════════════════════════════════════════════
#  LABORATORIO EDGE — ricerca sistematica con correzione
#  per i test multipli (research / validation / locked test)
# ════════════════════════════════════════════════════════════

LAB_SPLIT = (0.6, 0.8)   # 60% ricerca · 20% validazione · 20% test bloccato
LAB_TOPK = 10            # candidati promossi dalla ricerca alla validazione
LAB_VAL_T = 2.58         # soglia validazione (Bonferroni: 5% / 10 candidati)
LAB_TEST_T = 2.0
EARN_HOLD = 63           # giorni in cui l'informazione sugli utili resta "attiva"

XS_LABELS.update({"sue": "Sorpresa utili (PEAD)", "ear": "Reazione alla trimestrale"})


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def _earnings_panel(tickers):
    fname = f"earn_{_key(tickers)}.pkl"
    cached = _disk_get(fname, 7 * 24)
    if cached is not None:
        return cached
    res = _earnings_download(tickers)
    if len(res) > 30:
        _disk_put(fname, res)
    return res


def _earnings_download(tickers):
    from concurrent.futures import ThreadPoolExecutor

    def one(t):
        try:
            df = yf.Ticker(t).get_earnings_dates(limit=48)
            if df is None or df.empty:
                return t, None
            col = next((c for c in df.columns if "Surprise" in str(c)), None)
            if col is None:
                return t, None
            s = pd.to_numeric(df[col], errors="coerce")
            idx = [pd.Timestamp(d).tz_convert(None) if pd.Timestamp(d).tzinfo else pd.Timestamp(d) for d in s.index]
            s = pd.Series(s.values, index=pd.DatetimeIndex(idx).normalize()).dropna()
            s = s[s.index <= pd.Timestamp.today().normalize()]
            return t, s.sort_index() if len(s) else None
        except Exception:
            return t, None

    with ThreadPoolExecutor(max_workers=8) as ex:
        res = dict(ex.map(one, list(tickers)))
    return {k: v for k, v in res.items() if v is not None}


def _earn_features(px, spy, earn):
    n, cols = len(px), {c: i for i, c in enumerate(px.columns)}
    sue = np.full(px.shape, np.nan)
    ear = np.full(px.shape, np.nan)
    P, S = px.values, spy.values
    for t, s in earn.items():
        j = cols.get(t)
        if j is None:
            continue
        for d, v in s.items():
            pos = px.index.searchsorted(d)
            start = pos + 1                       # nota solo dal giorno dopo l'annuncio
            if start >= n:
                continue
            end = min(start + EARN_HOLD, n)
            sue[start:end, j] = np.clip(v, -100, 100)
            if pos >= 1 and pos + 1 < n and P[pos - 1, j] > 0 and P[pos + 1, j] > 0:
                r = np.log(P[pos + 1, j] / P[pos - 1, j]) - np.log(S[pos + 1] / S[pos - 1])
                ear[min(start + 1, n):end, j] = r  # reazione nota a fine giornata pos+1
    return {"sue": pd.DataFrame(sue, index=px.index, columns=px.columns),
            "ear": pd.DataFrame(ear, index=px.index, columns=px.columns)}


def _rowcorr(x, y, min_n=MIN_NAMES):
    m = ~np.isnan(x) & ~np.isnan(y)
    n = m.sum(1)
    nn = np.maximum(n, 1)
    mx = np.where(m, x, 0).sum(1) / nn
    my = np.where(m, y, 0).sum(1) / nn
    xc = np.where(m, x - mx[:, None], 0)
    yc = np.where(m, y - my[:, None], 0)
    den = np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
    r = np.where(den > 0, (xc * yc).sum(1) / np.where(den > 0, den, 1), np.nan)
    r[n < min_n] = np.nan
    return r


def _seg_t(ic, idx, lags):
    v = ic[idx]
    v = v[~np.isnan(v)]
    return (_nw_t(v, lags), float(v.mean()) if len(v) else np.nan, len(v))


def _ls_net(score, ex, stocks, rows_idx, h, cost_bp=COST_BP):
    """Long-short quintili su periodi non sovrapposti, con costi."""
    k = max(1, int(np.ceil(h / STEP)))
    net, prev = [], None
    for d in rows_idx[::k]:
        m = ~np.isnan(score[d]) & ~np.isnan(ex[d])
        if m.sum() < MIN_NAMES:
            continue
        rp = pd.Series(score[d][m]).rank(method="first").values
        q = np.minimum(((rp - 1) / len(rp) * 5).astype(int), 4)
        L, S = set(stocks[m][q == 4]), set(stocks[m][q == 0])
        spread = ex[d][m][q == 4].mean() - ex[d][m][q == 0].mean()
        turn = 1.0 if prev is None else 0.5 * (len(L - prev[0]) / max(len(L), 1) + len(S - prev[1]) / max(len(S), 1))
        net.append(spread - turn * 4 * cost_bp / 10000)
        prev = (L, S)
    net = np.array(net)
    if len(net) < 4 or net.std() == 0:
        return 0.0, 0.0
    return float(net.mean() / net.std(ddof=1) * np.sqrt(252 / h)), float(net.mean() * 252 / h * 100)


def compute_edge_lab(ticker):
    return _compute_edge_lab(ticker, current_universe())


@st.cache_data(ttl=86400, show_spinner=False)
def _compute_edge_lab(ticker, uni):
    sectors, uni_src = _get_universe(uni)
    cost_bp = UNIVERSES[uni][2]
    sectors = dict(sectors)
    if ticker not in sectors:
        try:
            sectors[ticker] = YAHOO_TO_GICS.get(yf.Ticker(ticker).info.get("sector"), "Other")
        except Exception:
            sectors[ticker] = "Other"
    close, volume = _load_panel(tuple(sorted(set(sectors) | {"SPY"})))
    if close is None:
        return {"error": "Dati dell'universo non disponibili."}
    spy = close["SPY"]
    px = close.drop(columns=["SPY"])
    px = px.loc[:, px.notna().sum() > 600]
    if ticker not in px.columns:
        return {"error": f"Storico insufficiente per {ticker}."}
    vol = volume[px.columns] if volume is not None else None
    sec = pd.Series([sectors.get(c, "Other") for c in px.columns], index=px.columns)
    stocks = np.array(px.columns)

    feats = _features(px, vol, spy, sec)
    earn = {}
    try:
        earn = _earnings_panel(tuple(px.columns))
    except Exception:
        pass
    if len(earn) > 30:
        feats.update(_earn_features(px, spy, earn))
    elig = _tradable(px, vol)
    elig[ticker] = True
    feats = {k: v.where(elig) for k, v in feats.items()}

    names = list(feats.keys())
    n_all = len(px)
    samp = np.arange(260, n_all, STEP)
    if samp[-1] != n_all - 1:
        samp = np.append(samp, n_all - 1)
    dates = px.index[samp]
    R = {k: _xrank(feats[k]).iloc[samp].values for k in names}

    out = {"error": None, "universe": uni_src, "n_stocks": len(stocks), "n_earn": len(earn),
           "sector": sectors.get(ticker, "Other"), "horizons": {}, "cost_bp": cost_bp}

    for cal, h in XS_HORIZONS:
        fwd = np.log(px.shift(-h) / px)
        ex = (fwd - _sector_mean(fwd, sec)).iloc[samp].values
        Y = _row_rank(ex)
        has_y = (~np.isnan(ex)).sum(1) >= MIN_NAMES
        known = np.where(has_y)[0]
        nd = len(known)
        gap = int(np.ceil(h / STEP)) + 1
        a, b = int(nd * LAB_SPLIT[0]), int(nd * LAB_SPLIT[1])
        res_i, val_i, tst_i = known[:a - gap], known[a:b - gap], known[b:]
        lags = max(int(np.ceil(h / STEP)), NW_MIN_LAGS)

        # 1) segni dei singoli fattori stimati SOLO sul periodo di ricerca
        single_sign = {}
        for k in names:
            ic = _rowcorr(R[k], Y)
            single_sign[k] = 1.0 if np.nanmean(ic[res_i]) >= 0 else -1.0
        combos = [(k,) for k in names] + [(names[i], names[j]) for i in range(len(names))
                                           for j in range(i + 1, len(names))]

        def score_of(combo):
            return sum(single_sign[c] * R[c] for c in combo) / len(combo)

        n_trials = len(combos)
        null_max_t = float(np.sqrt(2 * np.log(n_trials)))

        # 2) ricerca → top K (si conserva solo la serie IC, non il punteggio)
        scored = []
        for combo in combos:
            ic = _rowcorr(score_of(combo), Y)
            t_r, ic_r, _ = _seg_t(ic, res_i, lags)
            scored.append((t_r, ic_r, combo, ic))
        scored.sort(key=lambda x: -x[0])
        top = scored[:LAB_TOPK]

        # 3) validazione con soglia Bonferroni
        table, survivors = [], []
        for t_r, ic_r, combo, ic in top:
            sc = score_of(combo)
            t_v, ic_v, _ = _seg_t(ic, val_i, lags)
            ok = t_v > LAB_VAL_T
            if ok:
                survivors.append((combo, sc))
            del sc
            label = " + ".join(("−" if single_sign[c] < 0 else "+") + XS_LABELS.get(c, c) for c in combo)
            table.append({"combo": label, "t_res": t_r, "ic_res": ic_r, "t_val": t_v, "ic_val": ic_v, "ok": ok})

        # 4) test bloccato: usato una sola volta, sul segnale finale
        final = None
        if survivors:
            sc = np.nanmean(np.stack([s for _, s in survivors]), axis=0)
            ic = _rowcorr(sc, Y)
            t_t, ic_t, n_t = _seg_t(ic, tst_i, lags)
            sh, ann = _ls_net(sc, ex, stocks, tst_i, h, cost_bp)
            today = pd.Series(sc[-1], index=stocks).dropna()
            pct = today.rank(pct=True)
            tk_pct = float(pct[ticker]) * 100 if ticker in pct.index else None
            if t_t > LAB_TEST_T and ic_t > 0 and sh > 0:
                level = "confermato"
            elif ic_t > 0 and t_t > 1.0:
                level = "promettente"
            else:
                level = "fallito nel test"
            final = {"t": t_t, "ic": ic_t, "n": n_t, "sharpe": sh, "ann": ann, "level": level,
                     "tk_pct": tk_pct, "ranking": today.sort_values(ascending=False),
                     "n_surv": len(survivors), "ic_series": list(zip(dates[tst_i], ic[tst_i]))}
        best_test = None
        if not survivors and top:
            ic = top[0][3]
            best_test = _seg_t(ic, tst_i, lags)

        out["horizons"][cal] = {
            "n_trials": n_trials, "null_max_t": null_max_t, "table": table, "final": final,
            "best_test": best_test,
            "periods": [(dates[s[0]], dates[s[-1]]) if len(s) else None for s in (res_i, val_i, tst_i)],
        }
    return out


def render_lab_summary(lab):
    if not lab or lab.get("error"):
        return
    st.markdown("##### 🔬 Laboratorio Edge — esito della ricerca sistematica")
    cols = st.columns(3)
    for col, (cal, _) in zip(cols, XS_HORIZONS):
        hz = lab["horizons"].get(cal)
        if not hz:
            continue
        f = hz["final"]
        if f is None:
            v, c, big = "Nessun edge sopravvissuto", "#94A3B8", "—"
            det = f"Nessuno dei {hz['n_trials']} candidati ha superato la validazione."
        else:
            c = {"confermato": "#7C9BFF", "promettente": "#E3A857", "fallito nel test": "#8C96A8"}[f["level"]]
            v = {"confermato": "Edge confermato su dati mai visti", "promettente": "Edge promettente",
                 "fallito nel test": "Edge non confermato nel test"}[f["level"]]
            big = f"{f['tk_pct']:.0f}° pct" if f["tk_pct"] is not None else "—"
            det = f"Test bloccato: IC {f['ic']:+.3f} · t {f['t']:.1f} · Sharpe netto {f['sharpe']:.2f}"
        col.markdown(f"""
        <div class="nexus-card" style="border-color:{c}55;">
            <div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;letter-spacing:1px;">Laboratorio · {cal} giorni</div>
            <div style="font-size:1.6rem;font-weight:700;color:{c};font-family:'JetBrains Mono',monospace;margin:6px 0;">{big}</div>
            <div style="font-size:0.85rem;font-weight:600;color:{c};margin-bottom:8px;">{v}</div>
            <div style="font-size:0.72rem;color:#94A3B8;line-height:1.6;">{det}</div>
        </div>""", unsafe_allow_html=True)


def render_lab(ticker, lab):
    st.markdown("##### 🔬 Laboratorio Edge — ricerca sistematica con correzione per i test multipli")
    _note("Il laboratorio prova <b>centinaia di segnali</b> (ogni fattore e ogni coppia di fattori, incluse le sorprese sugli "
          "utili) ma con il protocollo dei fondi quantitativi: <b>1) Ricerca</b> sul 60% più vecchio dei dati → i 10 migliori "
          f"passano alla <b>2) Validazione</b> sul 20% successivo, dove devono superare t &gt; {LAB_VAL_T} (soglia corretta per "
          "i test multipli) → i sopravvissuti vengono combinati e valutati <b>una sola volta</b> sul <b>3) Test bloccato</b>, "
          "gli ultimi ~2 anni mai usati per nessuna scelta. Solo il risultato del test bloccato conta.")
    if not lab or lab.get("error"):
        st.warning(lab.get("error") if lab else "Laboratorio non disponibile.")
        return
    st.caption(f"Universo {lab['universe']} · {lab['n_stocks']} titoli · sorprese utili disponibili per {lab['n_earn']} titoli")

    render_lab_summary(lab)

    cal = st.radio("Orizzonte da ispezionare", [c for c, _ in XS_HORIZONS], index=1, horizontal=True,
                   format_func=lambda c: f"{c} giorni", key="lab_h")
    hz = lab["horizons"].get(cal)
    if not hz:
        return
    p = hz["periods"]
    fmt_p = lambda x: f"{x[0].strftime('%m/%Y')} → {x[1].strftime('%m/%Y')}" if x else "N/D"
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="stat-card"><div class="stat-label">Candidati testati</div><div class="stat-value">{hz["n_trials"]}</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="stat-card"><div class="stat-label">t che il caso produrrebbe</div><div class="stat-value" style="color:#E3A857;">≈ {hz["null_max_t"]:.1f}</div><div style="font-size:0.68rem;color:#475569;">miglior t atteso con puro rumore</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="stat-card"><div class="stat-label">Ricerca · Validazione</div><div class="stat-value" style="font-size:0.85rem;">{fmt_p(p[0])}<br>{fmt_p(p[1])}</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="stat-card"><div class="stat-label">Test bloccato</div><div class="stat-value" style="font-size:0.85rem;">{fmt_p(p[2])}</div></div>', unsafe_allow_html=True)

    df = pd.DataFrame([{
        "Segnale": r["combo"], "t ricerca": f"{r['t_res']:.2f}", "IC ricerca": f"{r['ic_res']:+.3f}",
        "t validazione": f"{r['t_val']:.2f}", "IC validazione": f"{r['ic_val']:+.3f}",
        "Esito": "✅ promosso" if r["ok"] else "❌ scartato"} for r in hz["table"]])
    st.markdown("**I 10 migliori segnali della fase di ricerca e il loro esito in validazione**")
    st.dataframe(df, use_container_width=True, hide_index=True)
    _note(f"Un t di ricerca sotto ≈{hz['null_max_t']:.1f} è compatibile con il caso, visto il numero di tentativi. "
          "Il segno − davanti a un fattore significa che nella fase di ricerca ha funzionato al contrario rispetto alla teoria.")

    f = hz["final"]
    if f is None:
        bt = hz["best_test"]
        extra = f" Per trasparenza: il miglior segnale della ricerca, nel test bloccato, ha fatto t = {bt[0]:.2f}." if bt else ""
        st.markdown(f"""<div class="nexus-card" style="border-color:#94A3B855;"><b style="color:#E2E8F0;">Nessun segnale ha superato la validazione.</b>
        <div style="font-size:0.8rem;color:#94A3B8;margin-top:6px;line-height:1.6;">Su questo orizzonte, con i dati disponibili, non esiste un
        edge dimostrabile. È un risultato, non un errore: dichiarare un edge qui significherebbe mostrarti rumore.{extra}</div></div>""",
                    unsafe_allow_html=True)
        return

    c = {"confermato": "#7C9BFF", "promettente": "#E3A857", "fallito nel test": "#8C96A8"}[f["level"]]
    st.markdown(f"""<div class="nexus-card" style="border-color:{c}55;">
    <b style="color:{c};">Segnale finale ({f['n_surv']} componenti) — esito nel test bloccato: {f['level'].upper()}</b>
    <div style="font-size:0.82rem;color:#94A3B8;margin-top:8px;line-height:1.8;">
    IC medio <b style="color:#E2E8F0;">{f['ic']:+.3f}</b> · t Newey-West <b style="color:#E2E8F0;">{f['t']:.2f}</b> ·
    Sharpe long-short netto <b style="color:#E2E8F0;">{f['sharpe']:.2f}</b> · rendimento L/S annuo netto <b style="color:#E2E8F0;">{f['ann']:+.1f}%</b><br>
    {ticker} oggi: <b style="color:{c};">{f['tk_pct']:.0f}° percentile</b> nel proprio universo
    </div></div>""", unsafe_allow_html=True)

    ic_s = pd.Series({d: v for d, v in f["ic_series"]}).dropna()
    fig = go.Figure(go.Scatter(x=[str(pd.Timestamp(d).date()) for d in ic_s.index], y=ic_s.cumsum().values,
                               line=dict(color=c, width=2)))
    fig.update_layout(**LAYOUT, height=300, title="IC cumulato del segnale finale nel test bloccato")
    st.plotly_chart(fig, use_container_width=True)

    rk = f["ranking"]
    fmt = lambda s: pd.DataFrame({"Titolo": s.index, "Punteggio": [f"{v:+.3f}" for v in s.values]})
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**🟢 Top 15 oggi — segnale del laboratorio ({cal}g)**")
        st.dataframe(fmt(rk.head(15)), use_container_width=True, hide_index=True)
    with c2:
        st.markdown(f"**🔴 Bottom 15 oggi — segnale del laboratorio ({cal}g)**")
        st.dataframe(fmt(rk.tail(15).iloc[::-1]), use_container_width=True, hide_index=True)