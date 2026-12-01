# ============================================================
#  NEXUS — modules/forecast.py  (v2)
#  Motore predittivo probabilistico a 15 / 30 / 60 giorni
#
#  1. Cono di volatilità: GARCH(1,1) + Filtered Historical Simulation
#     + blend con volatilità implicita delle opzioni
#  2. Motore ad analogie storiche (k-NN su 13 feature) + test di permutazione
#  3. Regressione logistica walk-forward con purging (López de Prado)
#  4. Distribuzione risk-neutral implicita dalle opzioni (Breeden-Litzenberger)
#  5. Movimento implicito sulla trimestrale vs storico
#  6. Stagionalità mensile con t-statistic
#  7. NEXUS Edge: combinazione dei segnali pesata sulla skill out-of-sample
#     validata; il cono viene inclinato solo se l'edge è significativo
# ============================================================

import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf
from modules.ticker_tools import cur_symbol, currency_of

try:
    from modules.crosssection import compute_cross_edge, render_cross_summary, render_cross_tab
except ImportError:
    from crosssection import compute_cross_edge, render_cross_summary, render_cross_tab
try:
    from modules.rangeforecast import render_range_tab
except ImportError:
    from rangeforecast import render_range_tab

HORIZONS = [(15, 11), (30, 21), (60, 42)]      # (giorni calendario, sedute)
N_SIMS = 10000
IV_WEIGHT = 0.6
RISK_FREE = 0.04
PCTS = [5, 10, 25, 50, 75, 90, 95]
EDGE_ALPHA = 0.025   # soglia per motore: Bonferroni su 2 motori per orizzonte (5% / 2)

FEAT_LABELS = {
    "ret_5": "Rendimento 1 settimana",
    "ret_21": "Rendimento 1 mese",
    "ret_63": "Rendimento 3 mesi",
    "mom_12_1": "Momentum 12-1 mesi",
    "dist_ma50": "Distanza da MA50",
    "dist_ma200": "Distanza da MA200",
    "rsi14": "RSI 14",
    "vol_ratio": "Volatilità 1M / 1A",
    "pos_52w": "Posizione nel range 52 sett.",
    "dd_high": "Distanza dal massimo 52 sett.",
    "vol_z": "Volumi anomali (z-score)",
    "rel_63": "Forza relativa vs S&P 500 (3M)",
    "mkt_ma200": "S&P 500 vs sua MA200",
}
PCT_FEATS = {"ret_5", "ret_21", "ret_63", "mom_12_1", "dist_ma50", "dist_ma200",
             "dd_high", "rel_63", "mkt_ma200"}

MONTHS_IT = ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu", "Lug", "Ago", "Set", "Ott", "Nov", "Dic"]

LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#E2E8F0", family="Inter, Arial, sans-serif", size=12),
    xaxis=dict(gridcolor="#162038", zeroline=False),
    yaxis=dict(gridcolor="#162038", zeroline=False),
    margin=dict(l=10, r=10, t=60, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)),
)


# ══════════════════════════════════════════════════════════
#  UTILITÀ STATISTICHE
# ══════════════════════════════════════════════════════════

def _ncdf(x):
    try:
        from scipy.special import ndtr
        return ndtr(x)
    except Exception:
        x = np.asarray(x, dtype=float)
        return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def _auc(p, y):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = pd.Series(p).rank().values
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _auc_significance(p, y, min_shift, rng, reps=600):
    """Circular shift test: le etichette vengono traslate nel tempo rispetto alle
    previsioni, preservando l'autocorrelazione di entrambe le serie. Il p-value è la
    quota di traslazioni casuali che ottiene un AUC pari o superiore a quello reale."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(p)
    obs = _auc(p, y)
    min_shift = max(1, int(min_shift))
    if np.isnan(obs) or n < 4 * min_shift:
        return obs, np.nan, False
    shifts = rng.integers(min_shift, n - min_shift, size=reps)
    null = np.array([_auc(p, np.roll(y, s)) for s in shifts])
    null = null[~np.isnan(null)]
    if len(null) == 0:
        return obs, np.nan, False
    pval = float((np.sum(null >= obs) + 1) / (len(null) + 1))
    return obs, pval, pval < EDGE_ALPHA


# ══════════════════════════════════════════════════════════
#  GARCH + FILTERED HISTORICAL SIMULATION
# ══════════════════════════════════════════════════════════

def _garch_var(r, omega, alpha, beta, var0):
    n = len(r)
    s2 = np.empty(n)
    s2[0] = var0
    x = omega + alpha * r[:-1] ** 2
    try:
        from scipy.signal import lfilter
        s2[1:] = lfilter([1.0], [1.0, -beta], x, zi=[beta * var0])[0]
    except Exception:
        prev = var0
        for i, xi in enumerate(x):
            prev = xi + beta * prev
            s2[i + 1] = prev
    return s2


def _fit_garch(r):
    var0 = float(r.var())

    def nll(p):
        omega, alpha, beta = p
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e12
        s2 = _garch_var(r, omega, alpha, beta, var0)
        if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
            return 1e12
        return 0.5 * np.sum(np.log(s2) + r ** 2 / s2)

    method = "GARCH(1,1)"
    try:
        from scipy.optimize import minimize
        best = None
        for a0, b0 in [(0.05, 0.90), (0.10, 0.85), (0.03, 0.95)]:
            res = minimize(nll, [var0 * (1 - a0 - b0), a0, b0], method="Nelder-Mead",
                           options={"maxiter": 3000, "xatol": 1e-8, "fatol": 1e-8})
            if best is None or res.fun < best.fun:
                best = res
        omega, alpha, beta = [float(v) for v in best.x]
        if nll(best.x) >= 1e12:
            raise ValueError
    except Exception:
        omega, alpha, beta = 0.0, 0.06, 0.94
        method = "EWMA RiskMetrics (fallback)"
    s2 = _garch_var(r, omega, alpha, beta, var0)
    s2_next = omega + alpha * r[-1] ** 2 + beta * s2[-1]
    return omega, alpha, beta, s2, float(s2_next), method


def _simulate(z, omega, alpha, beta, s2_next, n_steps, n_sims, rng):
    zz = z[rng.integers(0, len(z), size=(n_sims, n_steps))]
    s2 = np.full(n_sims, s2_next)
    rets = np.empty((n_sims, n_steps))
    for k in range(n_steps):
        rk = np.sqrt(s2) * zz[:, k]
        rets[:, k] = rk
        s2 = omega + alpha * rk ** 2 + beta * s2
    return rets


def _calibration(r, s2, z, omega, alpha, beta, rng):
    n = len(r)
    persist = alpha + beta
    vl = omega / (1 - persist) if (persist < 0.999 and omega > 0) else float(r.var())
    out = {}
    for cal, h in HORIZONS:
        zs = z[rng.integers(0, len(z), size=(20000, h))].sum(axis=1) / np.sqrt(h)
        q10, q25, q75, q90 = np.percentile(zs, [10, 25, 75, 90])
        hits80 = hits50 = tot = 0
        ks = np.arange(h)
        for t in range(max(260, n - 520), n - h - 1, 5):
            s2_1 = omega + alpha * r[t] ** 2 + beta * s2[t]
            std_h = np.sqrt((vl + (persist ** ks) * (s2_1 - vl)).sum())
            realized = r[t + 1: t + 1 + h].sum()
            tot += 1
            hits80 += q10 * std_h <= realized <= q90 * std_h
            hits50 += q25 * std_h <= realized <= q75 * std_h
        if tot:
            out[cal] = {"cov80": hits80 / tot * 100, "cov50": hits50 / tot * 100, "n": tot}
    return out


# ══════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════

def _features(close, volume, spy):
    df = pd.DataFrame(index=close.index)
    lr = np.log(close).diff()
    df["ret_5"] = np.log(close / close.shift(5))
    df["ret_21"] = np.log(close / close.shift(21))
    df["ret_63"] = np.log(close / close.shift(63))
    df["mom_12_1"] = np.log(close.shift(21) / close.shift(252))
    df["dist_ma50"] = close / close.rolling(50).mean() - 1
    df["dist_ma200"] = close / close.rolling(200).mean() - 1
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    df["vol_ratio"] = lr.rolling(21).std() / lr.rolling(252).std()
    hi, lo = close.rolling(252).max(), close.rolling(252).min()
    df["pos_52w"] = (close - lo) / (hi - lo).replace(0, np.nan)
    df["dd_high"] = close / hi - 1
    if volume is not None and volume.notna().sum() > 300 and (volume > 0).mean() > 0.9:
        lv = np.log(volume.replace(0, np.nan))
        df["vol_z"] = ((lv - lv.rolling(63).mean()) / lv.rolling(63).std()).rolling(5).mean()
    if spy is not None and len(spy) > 300:
        spy = spy.reindex(close.index).ffill()
        df["rel_63"] = df["ret_63"] - np.log(spy / spy.shift(63))
        df["mkt_ma200"] = spy / spy.rolling(200).mean() - 1
    return df.replace([np.inf, -np.inf], np.nan)


# ══════════════════════════════════════════════════════════
#  REGRESSIONE LOGISTICA (numpy, Newton-Raphson con ridge)
# ══════════════════════════════════════════════════════════

def _logit_fit(X, y, l2=5.0):
    n, p = X.shape
    Xb = np.c_[np.ones(n), X]
    w = np.zeros(p + 1)
    R = np.eye(p + 1) * l2
    R[0, 0] = 0
    for _ in range(30):
        pr = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (pr - y) + R @ w
        H = (Xb * (pr * (1 - pr))[:, None]).T @ Xb + R + 1e-6 * np.eye(p + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return w


def _logit_pred(w, X):
    return 1 / (1 + np.exp(-np.clip(w[0] + X @ w[1:], -30, 30)))


def _walk_forward(X, fwd, h, rng, min_train=500, step=21):
    """Walk-forward con purging: il training usa solo etichette già concluse
    prima dell'inizio del blocco di test (nessuna sovrapposizione)."""
    n = len(X)
    y = (fwd > 0).astype(float)
    valid = ~np.isnan(fwd)
    preds = []
    t0 = min_train
    while t0 < n:
        test = np.arange(t0, min(t0 + step, n))
        test = test[valid[test]]
        if len(test) == 0:
            t0 += step
            continue
        train = np.arange(0, test[0] - h)
        train = train[valid[train]]
        if len(train) < 250:
            t0 += step
            continue
        mu, sd = X[train].mean(0), X[train].std(0)
        sd[sd == 0] = 1
        w = _logit_fit((X[train] - mu) / sd, y[train])
        p = _logit_pred(w, (X[test] - mu) / sd)
        for ti, pi in zip(test, p):
            preds.append((ti, pi, y[ti], fwd[ti]))
        t0 += step
    if len(preds) < 60:
        return None
    arr = np.array(preds)
    p, yy, rr = arr[:, 1], arr[:, 2], arr[:, 3]
    auc, pval, sig = _auc_significance(p, yy, max(3 * h, 126), rng)
    base = yy.mean()
    brier = np.mean((p - yy) ** 2)
    brier_ref = np.mean((base - yy) ** 2)
    hi_mask, lo_mask = p > 0.55, p < 0.45
    # modello finale su tutto lo storico per la previsione di oggi
    train = np.where(valid)[0]
    mu, sd = X[train].mean(0), X[train].std(0)
    sd[sd == 0] = 1
    w = _logit_fit((X[train] - mu) / sd, y[train])
    p_today = float(_logit_pred(w, ((X[-1] - mu) / sd)[None, :])[0])
    # calibrazione per quintili
    bins = []
    try:
        q = pd.qcut(p, 5, labels=False, duplicates="drop")
        for b in np.unique(q):
            m = q == b
            bins.append((float(p[m].mean()), float(yy[m].mean()), int(m.sum())))
    except Exception:
        pass
    return {
        "n": len(p), "acc": float(np.mean((p > 0.5) == (yy == 1))), "base": float(base),
        "auc": auc, "pval": pval, "sig": bool(sig),
        "brier_skill": float(1 - brier / brier_ref) if brier_ref > 0 else np.nan,
        "ret_hi": float(np.mean(rr[hi_mask])) if hi_mask.sum() >= 10 else np.nan,
        "ret_lo": float(np.mean(rr[lo_mask])) if lo_mask.sum() >= 10 else np.nan,
        "ret_all": float(np.mean(rr)), "n_hi": int(hi_mask.sum()), "n_lo": int(lo_mask.sum()),
        "p_today": p_today, "coefs": w[1:], "bins": bins,
    }


# ══════════════════════════════════════════════════════════
#  MOTORE AD ANALOGIE
# ══════════════════════════════════════════════════════════

def _pick_spaced(order, positions, k, spacing):
    chosen = []
    for o in order:
        p = positions[o]
        if all(abs(p - positions[c]) >= spacing for c in chosen):
            chosen.append(o)
            if len(chosen) >= k:
                break
    return np.array(chosen, dtype=int)


def _analog_predict(Z, fwd, t, h, k=40, spacing=None):
    spacing = h if spacing is None else spacing
    pool = np.arange(0, max(0, t - h))
    pool = pool[~np.isnan(fwd[pool])]
    if len(pool) < 200:
        return None
    d = np.sqrt(((Z[pool] - Z[t]) ** 2).sum(1))
    order = np.argsort(d)[: k * 25]
    sel = _pick_spaced(order, pool, k, spacing)
    if len(sel) < 10:
        return None
    idx, dd = pool[sel], d[sel]
    w = 1 / (dd + 0.25)
    r = fwd[idx]
    return {"p_up": float(np.sum(w * (r > 0)) / w.sum()), "r": r, "w": w, "idx": idx, "d": dd}


def _analog_engine(Z, fwd, h, rng):
    n = len(Z)
    today = _analog_predict(Z, fwd, n - 1, h)
    if today is None:
        return None
    uncond = fwd[~np.isnan(fwd)]
    a_mean = float(np.average(today["r"], weights=today["w"]))
    diffs = []
    k = len(today["r"])
    for _ in range(3000):
        diffs.append(rng.choice(uncond, size=k, replace=False).mean())
    diffs = np.array(diffs)
    p_value = float(np.mean(np.abs(diffs - uncond.mean()) >= abs(a_mean - uncond.mean())))
    # validazione out-of-sample del metodo sullo stesso titolo
    oos = []
    for t in range(max(600, n - 1000), n - h, 5):
        res = _analog_predict(Z, fwd, t, h)
        if res is not None and not np.isnan(fwd[t]):
            oos.append((res["p_up"], float(fwd[t] > 0), fwd[t]))
    val = None
    if len(oos) >= 40:
        arr = np.array(oos)
        auc, pval, sig = _auc_significance(arr[:, 0], arr[:, 1], max(2 * h // 5, 13), rng)
        val = {"n": len(arr), "auc": auc, "pval": pval, "sig": bool(sig),
               "acc": float(np.mean((arr[:, 0] > 0.5) == (arr[:, 1] == 1)))}
    return {
        "p_up": today["p_up"], "mean": a_mean, "median": float(np.median(today["r"])),
        "r": today["r"], "idx": today["idx"], "d": today["d"],
        "uncond_mean": float(uncond.mean()), "uncond_median": float(np.median(uncond)),
        "uncond_pup": float((uncond > 0).mean()), "uncond": uncond,
        "p_value": p_value, "val": val,
    }


# ══════════════════════════════════════════════════════════
#  OPZIONI: DISTRIBUZIONE IMPLICITA + TRIMESTRALE
# ══════════════════════════════════════════════════════════

def _bs_call(S, K, T, r, sig):
    sq = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / sq
    return S * _ncdf(d1) - K * np.exp(-r * T) * _ncdf(d1 - sq)


def _density_from_smile(spot, T, k_pts, iv_pts, r=RISK_FREE):
    """Breeden-Litzenberger: densità = e^{rT} · ∂²C/∂K² sullo smile interpolato."""
    F = spot * np.exp(r * T)
    deg = 3 if len(k_pts) >= 15 else 2
    coef = np.polyfit(k_pts, iv_pts, deg)
    atm = float(np.clip(np.polyval(coef, 0.0), 0.05, 3))
    width = 4.5 * atm * np.sqrt(T)
    kg = np.linspace(-width, width, 801)
    K = F * np.exp(kg)
    kmin, kmax = k_pts.min(), k_pts.max()
    iv = np.polyval(coef, np.clip(kg, kmin, kmax))
    iv = np.clip(iv, 0.03, 3)
    C = _bs_call(spot, K, T, r, iv)
    dK = np.gradient(K)
    dens = np.exp(r * T) * np.gradient(np.gradient(C, K), K)
    dens = np.clip(dens, 0, None)
    area = np.trapezoid(dens, K) if hasattr(np, "trapezoid") else np.trapz(dens, K)
    if area <= 0:
        return None
    dens = dens / area
    cdf = np.cumsum(dens * dK)
    cdf = cdf / cdf[-1]
    rr = float(np.polyval(coef, max(-0.10, kmin)) - np.polyval(coef, min(0.10, kmax)))
    return {"K": K, "dens": dens, "cdf": cdf, "atm_iv": atm, "rr": rr}


def _implied_distributions(tk, spot):
    out = {}
    try:
        exps = list(tk.options)
    except Exception:
        return out
    today = pd.Timestamp.today().normalize()
    exp_days = [(e, (pd.Timestamp(e) - today).days) for e in exps]
    exp_days = [x for x in exp_days if x[1] >= 5]
    for cal, _ in HORIZONS:
        if not exp_days:
            break
        e, dd = min(exp_days, key=lambda x: abs(x[1] - cal))
        if abs(dd - cal) > max(10, cal * 0.5):
            continue
        try:
            ch = tk.option_chain(e)
            T = dd / 365
            F = spot * np.exp(RISK_FREE * T)
            puts = ch.puts[(ch.puts["strike"] < F)]
            calls = ch.calls[(ch.calls["strike"] >= F)]
            pts = pd.concat([puts, calls])
            pts = pts[(pts["impliedVolatility"] > 0.03) & (pts["impliedVolatility"] < 3)]
            if "bid" in pts.columns:
                pts = pts[pts["bid"] > 0]
            k_pts = np.log(pts["strike"].values / F)
            keep = np.abs(k_pts) < 5 * max(0.1, float(pts["impliedVolatility"].median())) * np.sqrt(T)
            k_pts, iv_pts = k_pts[keep], pts["impliedVolatility"].values[keep]
            if len(k_pts) < 8:
                continue
            dens = _density_from_smile(spot, T, k_pts, iv_pts)
            if dens is None:
                continue
            dens.update({"expiry": e, "days": dd, "n_pts": len(k_pts),
                         "iv_std": dens["atm_iv"] * np.sqrt(cal / 365)})
            out[cal] = dens
        except Exception:
            continue
    return out


def _earnings_implied(tk, spot, next_earn):
    if next_earn is None:
        return None
    try:
        exps = [e for e in tk.options if pd.Timestamp(e) >= next_earn]
        if not exps:
            return None
        e = exps[0]
        ch = tk.option_chain(e)

        def mid(row):
            b, a = row.get("bid", 0) or 0, row.get("ask", 0) or 0
            return (b + a) / 2 if b > 0 and a > 0 else row.get("lastPrice", 0)

        c = ch.calls.iloc[(ch.calls["strike"] - spot).abs().argsort()[:1]].iloc[0]
        p = ch.puts.iloc[(ch.puts["strike"] - spot).abs().argsort()[:1]].iloc[0]
        straddle = mid(c) + mid(p)
        if straddle <= 0:
            return None
        return {"expiry": e, "move": float(straddle / spot)}
    except Exception:
        return None


# ══════════════════════════════════════════════════════════
#  TRIMESTRALI E STAGIONALITÀ
# ══════════════════════════════════════════════════════════

def _to_naive(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_convert(None) if ts.tzinfo is not None else ts


def _next_earnings(tk):
    try:
        cal = tk.calendar
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if ed:
                d = ed[0] if isinstance(ed, (list, tuple)) else ed
                return _to_naive(d).normalize()
        elif isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            return _to_naive(cal.loc["Earnings Date"].iloc[0]).normalize()
    except Exception:
        pass
    return None


def _earnings_moves(tk, close):
    try:
        ed = tk.get_earnings_dates(limit=24)
        dates = [_to_naive(d).normalize() for d in ed.index]
    except Exception:
        return []
    idx = close.index
    moves = []
    for d in dates:
        if d >= idx[-1]:
            continue
        pos = idx.searchsorted(d)
        if pos <= 0 or pos + 1 >= len(idx):
            continue
        moves.append(float(np.log(close.iloc[pos + 1] / close.iloc[pos - 1])))
    return moves


def _seasonality(close):
    try:
        m = close.resample("ME").last()
    except Exception:
        m = close.resample("M").last()
    mr = m.pct_change().dropna()
    rows = []
    for i in range(1, 13):
        x = mr[mr.index.month == i].values
        if len(x) < 3:
            rows.append((i, np.nan, np.nan, len(x), np.nan))
            continue
        sd = x.std(ddof=1)
        t = x.mean() / (sd / np.sqrt(len(x))) if sd > 0 else np.nan
        rows.append((i, x.mean() * 100, (x > 0).mean() * 100, len(x), t))
    return pd.DataFrame(rows, columns=["month", "mean", "win", "n", "t"])


# ══════════════════════════════════════════════════════════
#  MOTORE PRINCIPALE
# ══════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, show_spinner=False)
def compute_forecast(ticker):
    rng = np.random.default_rng(42)
    tk = yf.Ticker(ticker)
    hist = tk.history(period="10y", auto_adjust=True)
    if hist is None or hist.empty:
        return {"error": "Nessun dato di prezzo disponibile."}
    if hist.index.tz is not None:
        hist.index = hist.index.tz_localize(None)
    close = hist["Close"].dropna()
    volume = hist["Volume"].reindex(close.index) if "Volume" in hist else None
    if len(close) < 600:
        return {"error": "Storico insufficiente: servono almeno ~2.5 anni di prezzi per il motore predittivo."}
    spot = float(close.iloc[-1])

    try:
        spy = yf.Ticker("SPY").history(period="10y", auto_adjust=True)["Close"]
        if spy.index.tz is not None:
            spy.index = spy.index.tz_localize(None)
    except Exception:
        spy = None

    # ── 1. GARCH + FHS (ultimi 5 anni) ──
    c5 = close.iloc[-1261:]
    lr = np.log(c5 / c5.shift(1)).dropna().values
    r = (lr - lr.mean()) * 100
    omega, alpha, beta, s2, s2_next, method = _fit_garch(r)
    z = r / np.sqrt(s2)
    z = (z - z.mean()) / z.std()
    persist = alpha + beta
    vl = omega / (1 - persist) if (persist < 0.999 and omega > 0) else float(r.var())
    max_h = max(h for _, h in HORIZONS)
    cum = np.cumsum(_simulate(z, omega, alpha, beta, s2_next, max_h, N_SIMS, rng) / 100, axis=1)

    # ── 2. Opzioni ──
    implied = _implied_distributions(tk, spot)
    next_earn = _next_earnings(tk)
    earn_moves = _earnings_moves(tk, close)
    earn_implied = _earnings_implied(tk, spot, next_earn)

    bdays = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=max_h)
    earn_step = None
    if next_earn is not None:
        pos = int(bdays.searchsorted(next_earn))
        if pos < max_h:
            earn_step = pos

    horizon_info, scales = {}, []
    for cal, h in HORIZONS:
        g_std = float(cum[:, h - 1].std())
        if cal in implied:
            iv_std = implied[cal]["iv_std"]
            target = np.sqrt(IV_WEIGHT * iv_std ** 2 + (1 - IV_WEIGHT) * g_std ** 2)
            src = "Opzioni (60%) + GARCH (40%)"
        else:
            target, src = g_std, "GARCH + simulazione storica"
        scales.append(target / g_std if g_std > 0 else 1.0)
        horizon_info[cal] = {"h": h, "src": src}
    k_sc = np.interp(np.arange(1, max_h + 1), [h for _, h in HORIZONS], scales)
    med = np.median(cum, axis=0)
    cum = med + (cum - med) * k_sc

    jump_applied = False
    if not implied and earn_step is not None and len(earn_moves) >= 4:
        em = np.array(earn_moves)
        cum[:, earn_step:] += rng.choice(em - em.mean(), size=N_SIMS)[:, None]
        jump_applied = True

    neutral_median = spot * np.exp(np.median(cum, axis=0))

    # ── 3. Feature, analogie e ML ──
    feats = _features(close, volume, spy)
    cols = [c for c in FEAT_LABELS if c in feats.columns]
    feats = feats[cols].dropna()
    signals = {}
    feat_table = []
    if len(feats) >= 700 and feats.index[-1] == close.index[-1]:
        X = feats.values
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1
        Z = (X - mu) / sd
        pos_in_close = close.index.get_indexer(feats.index)
        for c in cols:
            v = float(feats[c].iloc[-1])
            pct = float((feats[c] <= v).mean() * 100)
            feat_table.append((c, v, pct))
        for cal, h in HORIZONS:
            fwd_full = np.log(close.shift(-h) / close).values
            fwd = fwd_full[pos_in_close]
            ana = _analog_engine(Z, fwd, h, rng)
            if ana is not None:
                ana["dates"] = [feats.index[i] for i in ana["idx"]]
            ml = _walk_forward(X, fwd, h, rng)
            signals[cal] = {"analog": ana, "ml": ml}

    # ── 4. NEXUS Edge: combinazione pesata sulla skill validata ──
    edge = {}
    for cal, h in HORIZONS:
        s = signals.get(cal, {})
        comps = []
        a, m = s.get("analog"), s.get("ml")
        if a and a.get("val") and a["val"]["sig"] and a["p_value"] < EDGE_ALPHA:
            comps.append(("Analogie storiche", a["p_up"], a["val"]["auc"] - 0.5))
        if m and m["sig"]:
            comps.append(("Machine Learning", m["p_today"], m["auc"] - 0.5))
        if comps:
            wsum = sum(c[2] for c in comps)
            p_edge = 0.5 + sum(c[2] * (c[1] - 0.5) for c in comps) / wsum
            best_auc = 0.5 + max(c[2] for c in comps)
        else:
            p_edge, best_auc = None, None
        edge[cal] = {"p": p_edge, "comps": comps, "best_auc": best_auc}

    # Inclinazione del cono verso la probabilità validata
    deltas = [0.0]
    for cal, h in HORIZONS:
        p_e = edge[cal]["p"]
        deltas.append(float(-np.quantile(cum[:, h - 1], 1 - p_e)) if p_e is not None else 0.0)
    shift = np.interp(np.arange(1, max_h + 1), [0] + [h for _, h in HORIZONS], deltas)
    cum = cum + shift
    tilted = any(e["p"] is not None for e in edge.values())

    prices = spot * np.exp(cum)
    fan = {p: np.percentile(prices, p, axis=0) for p in PCTS}

    target_px = None
    try:
        target_px = tk.info.get("targetMeanPrice")
    except Exception:
        pass
    levels = []
    if target_px:
        levels.append(("Target medio analisti", float(target_px)))
    levels += [("+20%", spot * 1.2), ("+10%", spot * 1.1), ("−10%", spot * 0.9), ("−20%", spot * 0.8)]
    run_max = np.maximum.accumulate(prices, axis=1)
    run_min = np.minimum.accumulate(prices, axis=1)
    prob_rows = []
    for name, lvl in levels:
        row = {"Livello": name, "Prezzo": lvl}
        for cal, h in HORIZONS:
            if lvl >= spot:
                row[f"{cal}g · fine"] = (prices[:, h - 1] >= lvl).mean() * 100
                row[f"{cal}g · tocca"] = (run_max[:, h - 1] >= lvl).mean() * 100
            else:
                row[f"{cal}g · fine"] = (prices[:, h - 1] <= lvl).mean() * 100
                row[f"{cal}g · tocca"] = (run_min[:, h - 1] <= lvl).mean() * 100
        prob_rows.append(row)

    horizon_stats = {}
    for cal, h in HORIZONS:
        end = prices[:, h - 1]
        p = np.percentile(end, [5, 10, 16, 25, 50, 75, 84, 90, 95])
        horizon_stats[cal] = {
            "p5": p[0], "p10": p[1], "p25": p[3], "p50": p[4], "p75": p[5], "p90": p[7], "p95": p[8],
            "sigma_move": (p[6] - p[2]) / 2 / spot * 100,
            "p_up": (end > spot).mean() * 100, "date": bdays[h - 1],
            "sim_end": end,
        }

    return {
        "error": None, "spot": spot,
        "hist_dates": close.index[-160:], "hist_close": close.values[-160:],
        "fut_dates": bdays, "fan": fan, "neutral_median": neutral_median, "tilted": tilted,
        "horizon_stats": horizon_stats, "horizon_info": horizon_info, "prob_rows": prob_rows,
        "calib": _calibration(r, s2, z, omega, alpha, beta, rng),
        "method": method, "params": (omega, alpha, beta),
        "vol_now": float(np.sqrt(s2_next * 252)), "vol_long": float(np.sqrt(vl * 252)),
        "next_earn": next_earn, "earn_step": earn_step, "earn_moves": earn_moves,
        "earn_implied": earn_implied, "jump_applied": jump_applied,
        "implied": implied, "signals": signals, "edge": edge, "feat_table": feat_table,
        "feat_cols": cols, "season": _seasonality(close),
        "close_full_dates": close.index, "close_full": close.values,
    }


# ══════════════════════════════════════════════════════════
#  INTERFACCIA
# ══════════════════════════════════════════════════════════

def _card(label, value, sub="", color="#E2E8F0"):
    return f"""<div class="stat-card"><div class="stat-label">{label}</div>
    <div class="stat-value" style="color:{color};">{value}</div>
    <div style="font-size:0.68rem;color:#475569;margin-top:4px;">{sub}</div></div>"""


def _note(text):
    st.markdown(f'<div style="font-size:0.78rem;color:#64748B;line-height:1.65;margin:6px 0 14px 0;">{text}</div>',
                unsafe_allow_html=True)


def _fmt_feat(c, v):
    if c in PCT_FEATS:
        return f"{v * 100:+.1f}%"
    if c == "pos_52w":
        return f"{v * 100:.0f}%"
    return f"{v:.2f}"


def _edge_verdict(p):
    if p is None:
        return "Nessun edge dimostrato", "#94A3B8"
    if p >= 0.60:
        return "Inclinazione rialzista forte", "#7C9BFF"
    if p >= 0.54:
        return "Inclinazione rialzista", "#A9BCFF"
    if p <= 0.40:
        return "Inclinazione ribassista forte", "#8C96A8"
    if p <= 0.46:
        return "Inclinazione ribassista", "#FF9F43"
    return "Neutrale", "#E3A857"


def render_forecast_tab(ticker):
    render_range_tab(ticker)
    try:
        from modules.opzioni_quant import render as _opzioni
        _opzioni(ticker)
    except Exception as e:
        st.caption(f"Sezione opzioni non disponibile: {e}")
    try:
        from modules.probabilita import render as _prob
        _prob(ticker, cur_symbol(currency_of(ticker)))
    except Exception as e:
        st.caption(f"Sezione probabilità non disponibile: {e}")
    st.markdown("---")
    if st.checkbox("🧪 Mostra analisi avanzate (direzione, laboratorio, opzioni, stagionalità) — più lente", value=False, key="show_adv"):
        _render_advanced(ticker)


def _render_advanced(ticker):
    st.markdown("#### 🔮 NEXUS Forecast — Motore Predittivo a 15 / 30 / 60 giorni")
    _note("Ogni segnale direzionale viene prima <b>testato fuori campione sullo stesso titolo</b>. "
          "Entra nella previsione solo se ha dimostrato un vantaggio statisticamente significativo; "
          "altrimenti il modello lo dichiara e resta neutrale invece di inventare una direzione.")

    with st.spinner("Stima GARCH, 10.000 scenari, motore ad analogie e machine learning walk-forward..."):
        try:
            res = compute_forecast(ticker)
        except Exception as e:
            st.error(f"Errore nel motore predittivo: {e}")
            return
    if res.get("error"):
        st.warning(res["error"])
        return

    spot = res["spot"]
    SYM = cur_symbol(currency_of(ticker))
    with st.spinner("Motore cross-sezionale: download e addestramento sull'universo selezionato (la prima volta alcuni minuti, poi salvato su disco)..."):
        try:
            xs = compute_cross_edge(ticker)
        except Exception as e:
            xs = {"error": f"Motore cross-sezionale non disponibile: {e}"}
    sub = st.tabs(["🎯 Sintesi", "🌐 Edge vs Mercato", "🧬 Analogie storiche", "🤖 Machine Learning",
                   "📈 Opzioni", "📅 Stagionalità", "✅ Affidabilità"])

    # ════════ SINTESI ════════
    with sub[0]:
        cols = st.columns(3)
        for col, (cal, _) in zip(cols, HORIZONS):
            e = res["edge"][cal]
            verdict, vcol = _edge_verdict(e["p"])
            p_txt = f"{e['p'] * 100:.0f}%" if e["p"] is not None else "—"
            comps = "<br>".join(f"• {n}: {p * 100:.0f}% rialzo (skill AUC {0.5 + w:.2f})"
                                for n, p, w in e["comps"]) or "• Nessun segnale ha superato il test di significatività"
            col.markdown(f"""
            <div class="nexus-card" style="border-color:{vcol}55;">
                <div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;letter-spacing:1px;">NEXUS Edge · {cal} giorni</div>
                <div style="font-size:2.2rem;font-weight:700;color:{vcol};font-family:'JetBrains Mono',monospace;margin:6px 0;">{p_txt}</div>
                <div style="font-size:0.85rem;font-weight:600;color:{vcol};margin-bottom:10px;">{verdict}</div>
                <div style="font-size:0.72rem;color:#94A3B8;line-height:1.7;">{comps}</div>
            </div>""", unsafe_allow_html=True)
        _note("La percentuale è la <b>probabilità di rialzo</b> alla fine dell'orizzonte secondo i soli segnali validati. "
              "La base di confronto è il 50%: sopra il 54% o sotto il 46% il segnale inizia a essere rilevante.")
        render_cross_summary(xs)

        regime = res["vol_now"] / res["vol_long"] if res["vol_long"] > 0 else 1
        reg_txt = "Alta" if regime > 1.2 else "Bassa" if regime < 0.8 else "Normale"
        reg_col = "#8C96A8" if regime > 1.2 else "#7C9BFF" if regime < 0.8 else "#E3A857"
        earn = res["next_earn"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.markdown(_card("Prezzo attuale", f"{SYM}{spot:,.2f}"), unsafe_allow_html=True)
        c2.markdown(_card("Volatilità attuale", f"{res['vol_now']:.1f}%", "annualizzata · GARCH"), unsafe_allow_html=True)
        c3.markdown(_card("Volatilità lungo periodo", f"{res['vol_long']:.1f}%", "livello di equilibrio"), unsafe_allow_html=True)
        c4.markdown(_card("Regime volatilità", reg_txt, f"{regime:.2f}× la norma", reg_col), unsafe_allow_html=True)
        c5.markdown(_card("Prossima trimestrale", earn.strftime("%d/%m/%Y") if earn is not None else "N/D",
                          "dentro l'orizzonte ⚠️" if res["earn_step"] is not None else "fuori orizzonte / N/D",
                          "#E3A857" if res["earn_step"] is not None else "#E2E8F0"), unsafe_allow_html=True)

        fan = res["fan"]
        hd = [str(d.date()) for d in res["hist_dates"]]
        fd = [str(d.date()) for d in res["fut_dates"]]
        fx = [hd[-1]] + fd

        def band(p):
            return [spot] + list(fan[p])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hd, y=res["hist_close"], name="Prezzo storico",
                                 line=dict(color="#E2E8F0", width=2)))
        for lo, hi, col, name in [(5, 95, "rgba(99,132,255,0.07)", "Range 90%"),
                                  (10, 90, "rgba(99,132,255,0.13)", "Range 80%"),
                                  (25, 75, "rgba(99,132,255,0.24)", "Range 50%")]:
            fig.add_trace(go.Scatter(x=fx, y=band(hi), line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=fx, y=band(lo), line=dict(width=0), fill="tonexty",
                                     fillcolor=col, name=name, hoverinfo="skip"))
        if res["tilted"]:
            fig.add_trace(go.Scatter(x=fx, y=[spot] + list(res["neutral_median"]), name="Mediana neutrale",
                                     line=dict(color="#475569", width=1.5, dash="dot")))
        fig.add_trace(go.Scatter(x=fx, y=band(50), name="Mediana NEXUS" + (" (con edge)" if res["tilted"] else ""),
                                 line=dict(color="#6384FF", width=2.5, dash="dash")))
        for cal, s in res["horizon_stats"].items():
            xd = str(s["date"].date())
            fig.add_shape(type="line", x0=xd, x1=xd, yref="paper", y0=0, y1=1,
                          line=dict(color="#475569", width=1, dash="dot"))
            fig.add_annotation(x=xd, yref="paper", y=1.0, text=f"{cal}g", showarrow=False,
                               font=dict(color="#94A3B8", size=11), yshift=8)
        if res["earn_step"] is not None:
            xe = fd[res["earn_step"]]
            fig.add_shape(type="line", x0=xe, x1=xe, yref="paper", y0=0, y1=1,
                          line=dict(color="#E3A857", width=1.5, dash="dash"))
            fig.add_annotation(x=xe, yref="paper", y=0.03, text="Trimestrale", showarrow=False,
                               font=dict(color="#E3A857", size=10))
        fig.update_layout(**LAYOUT, height=500, hovermode="x unified",
                          title=f"{ticker} — Cono di probabilità" + (" inclinato dall'edge validato" if res["tilted"] else ""))
        fig.update_yaxes(title=f"Prezzo ({SYM.strip()})")
        st.plotly_chart(fig, use_container_width=True)

        cols = st.columns(3)
        for col, (cal, _) in zip(cols, HORIZONS):
            s = res["horizon_stats"][cal]
            col.markdown(f"""
            <div class="nexus-card">
                <div style="font-size:0.95rem;font-weight:700;color:#6384FF;margin-bottom:10px;">
                    {cal} giorni <span style="font-size:0.72rem;color:#475569;font-weight:400;">→ {s['date'].strftime('%d/%m/%Y')}</span></div>
                <div style="font-size:0.8rem;color:#94A3B8;line-height:1.9;">
                    Mediana: <b style="color:#E2E8F0;">{SYM}{s['p50']:,.2f}</b> ({(s['p50'] / spot - 1) * 100:+.1f}%)<br>
                    Range 50%: <b style="color:#E2E8F0;">{SYM}{s['p25']:,.2f} – {SYM}{s['p75']:,.2f}</b><br>
                    Range 80%: <b style="color:#E2E8F0;">{SYM}{s['p10']:,.2f} – {SYM}{s['p90']:,.2f}</b><br>
                    Range 90%: <b style="color:#E2E8F0;">{SYM}{s['p5']:,.2f} – {SYM}{s['p95']:,.2f}</b><br>
                    Movimento tipico (1σ): <b style="color:#E3A857;">±{s['sigma_move']:.1f}%</b><br>
                    <span style="font-size:0.7rem;color:#475569;">Volatilità: {res['horizon_info'][cal]['src']}</span>
                </div></div>""", unsafe_allow_html=True)

        st.markdown("##### 🎯 Probabilità sui livelli di prezzo")
        _note("<b>fine</b> = probabilità di trovarsi oltre il livello alla scadenza · "
              "<b>tocca</b> = probabilità di toccarlo almeno una volta nel periodo (utile per target e stop).")
        pdf = pd.DataFrame(res["prob_rows"])
        pdf["Prezzo"] = pdf["Prezzo"].map(lambda v: f"{SYM}{v:,.2f}")
        for c in pdf.columns:
            if "·" in c:
                pdf[c] = pdf[c].map(lambda v: f"{v:.0f}%")
        st.dataframe(pdf, use_container_width=True, hide_index=True)

    # ════════ EDGE VS MERCATO ════════
    with sub[1]:
        render_cross_tab(ticker, xs)

    # ════════ ANALOGIE ════════
    with sub[2]:
        st.markdown("##### 🧬 Motore ad analogie storiche")
        _note("Il modello descrive la situazione di oggi con 13 indicatori, cerca nei 10 anni di storia del titolo "
              "fino a 40 momenti più simili — distanziati almeno quanto l'orizzonte, così i loro esiti non si sovrappongono — e guarda cosa è successo dopo. "
              "Poi verifica due cose: se il risultato è diverso da un giorno qualsiasi (test di permutazione) e se il metodo "
              "avrebbe funzionato in passato su questo titolo (validazione out-of-sample).")
        if res["feat_table"]:
            ft = pd.DataFrame([(FEAT_LABELS[c], _fmt_feat(c, v), f"{p:.0f}°")
                               for c, v, p in res["feat_table"]],
                              columns=["Indicatore", "Valore oggi", "Percentile storico"])
            st.markdown("**Fotografia della situazione attuale**")
            st.dataframe(ft, use_container_width=True, hide_index=True)

        for cal, h in HORIZONS:
            a = res["signals"].get(cal, {}).get("analog")
            if not a:
                continue
            st.markdown(f"**Orizzonte {cal} giorni**")
            v = a["val"]
            sig_txt = "✅ significativo" if a["p_value"] < EDGE_ALPHA else "⚠️ non significativo"
            val_txt = (f"AUC {v['auc']:.2f} (p-value shift test: {v['pval']:.3f}) — "
                       f"{'✅ vantaggio dimostrato' if v['sig'] else '❌ nessun vantaggio dimostrato'}") if v else "N/D"
            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(_card("Rialzo nei casi simili", f"{a['p_up'] * 100:.0f}%",
                              f"vs {a['uncond_pup'] * 100:.0f}% in un giorno qualsiasi"), unsafe_allow_html=True)
            c2.markdown(_card("Rendimento medio simili", f"{a['mean'] * 100:+.1f}%",
                              f"vs {a['uncond_mean'] * 100:+.1f}% normale",
                              "#7C9BFF" if a["mean"] > a["uncond_mean"] else "#8C96A8"), unsafe_allow_html=True)
            c3.markdown(_card("Test permutazione", f"p = {a['p_value']:.3f}", sig_txt), unsafe_allow_html=True)
            c4.markdown(_card("Affidabilità storica", f"{v['acc'] * 100:.0f}%" if v else "N/D",
                              "direzione indovinata out-of-sample"), unsafe_allow_html=True)
            _note(f"Validazione del metodo su {v['n'] if v else 0} previsioni passate: {val_txt}")

            fig = go.Figure()
            fig.add_trace(go.Histogram(x=a["uncond"] * 100, histnorm="probability density", nbinsx=60,
                                       name="Tutti i giorni", marker_color="rgba(148,163,184,0.35)"))
            fig.add_trace(go.Histogram(x=a["r"] * 100, histnorm="probability density", nbinsx=20,
                                       name="Casi simili a oggi", marker_color="rgba(99,132,255,0.65)"))
            fig.add_vline(x=0, line_color="#475569")
            fig.update_layout(**LAYOUT, barmode="overlay", height=300,
                              title=f"Rendimenti a {cal} giorni: casi simili vs tutti i giorni")
            fig.update_xaxes(title="Rendimento (%)")
            st.plotly_chart(fig, use_container_width=True)

            if cal == 30:
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=res["close_full_dates"], y=res["close_full"], name="Prezzo",
                                          line=dict(color="#475569", width=1)))
                dts = a["dates"]
                ys = [res["close_full"][res["close_full_dates"].get_loc(d)] for d in dts]
                clr = ["#7C9BFF" if x > 0 else "#8C96A8" for x in a["r"]]
                fig2.add_trace(go.Scatter(x=dts, y=ys, mode="markers", name="Momenti analoghi",
                                          marker=dict(color=clr, size=8, line=dict(color="#fff", width=0.5))))
                fig2.update_layout(**LAYOUT, height=340,
                                   title="Dove si trovano gli analoghi (verde = salito nei 30g successivi, rosso = sceso)")
                fig2.update_yaxes(type="log", title="Prezzo (scala log)")
                st.plotly_chart(fig2, use_container_width=True)

    # ════════ MACHINE LEARNING ════════
    with sub[3]:
        st.markdown("##### 🤖 Regressione logistica walk-forward con purging")
        _note("Un modello di classificazione stima la probabilità che il titolo salga nell'orizzonte. "
              "Viene riaddestrato ogni mese usando <b>solo dati passati</b> e con <b>purging</b>: si scartano i giorni di training "
              "il cui esito si sovrappone al periodo di test (tecnica di Marcos López de Prado). Senza questo accorgimento quasi "
              "tutti i backtest amatoriali di ML sulla borsa risultano gonfiati. L'AUC misura la capacità di distinguere "
              "rialzi da ribassi: 0.50 = moneta, 0.55 = buono, 0.60+ = eccellente sui mercati finanziari.")
        rows = []
        for cal, h in HORIZONS:
            m = res["signals"].get(cal, {}).get("ml")
            if not m:
                continue
            rows.append({
                "Orizzonte": f"{cal}g",
                "Prob. rialzo oggi": f"{m['p_today'] * 100:.0f}%",
                "AUC out-of-sample": f"{m['auc']:.3f}",
                "p-value": f"{m['pval']:.3f}" if not np.isnan(m["pval"]) else "N/D",
                "Significativo": "✅" if m["sig"] else "❌",
                "Accuratezza": f"{m['acc'] * 100:.1f}%",
                "Base (% rialzi)": f"{m['base'] * 100:.1f}%",
                "Brier skill": f"{m['brier_skill'] * 100:+.1f}%",
                "Rend. medio se P>55%": f"{m['ret_hi'] * 100:+.2f}%" if not np.isnan(m["ret_hi"]) else "—",
                "Rend. medio se P<45%": f"{m['ret_lo'] * 100:+.2f}%" if not np.isnan(m["ret_lo"]) else "—",
                "Previsioni testate": m["n"],
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            _note("<b>Brier skill</b>: di quanto le probabilità del modello sono migliori di dire sempre la frequenza media dei rialzi "
                  "(positivo = meglio). <b>Rendimento medio se P>55%</b>: quanto ha reso in media il titolo quando il modello era "
                  "rialzista — se è superiore a quello quando era ribassista, il segnale ha valore economico, non solo statistico.")
            m30 = res["signals"].get(30, {}).get("ml") or next(
                (res["signals"][c]["ml"] for c, _ in HORIZONS if res["signals"].get(c, {}).get("ml")), None)
            if m30 is not None:
                c1, c2 = st.columns(2)
                with c1:
                    coef = pd.Series(m30["coefs"], index=[FEAT_LABELS[c] for c in res["feat_cols"]]).sort_values()
                    fig = go.Figure(go.Bar(x=coef.values, y=coef.index, orientation="h",
                                           marker_color=["#7C9BFF" if v > 0 else "#8C96A8" for v in coef.values]))
                    fig.update_layout(**LAYOUT, height=420, title="Cosa guida il modello (30g)")
                    fig.update_xaxes(title="Peso (verde = spinge al rialzo)")
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    if m30["bins"]:
                        bx = [b[0] * 100 for b in m30["bins"]]
                        by = [b[1] * 100 for b in m30["bins"]]
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=[30, 70], y=[30, 70], name="Calibrazione perfetta",
                                                 line=dict(color="#475569", dash="dot")))
                        fig.add_trace(go.Scatter(x=bx, y=by, mode="lines+markers", name="Modello",
                                                 line=dict(color="#6384FF", width=2), marker=dict(size=9)))
                        fig.update_layout(**LAYOUT, height=420, title="Probabilità dichiarata vs realizzata (30g)")
                        fig.update_xaxes(title="Probabilità di rialzo stimata (%)")
                        fig.update_yaxes(title="Frequenza reale di rialzo (%)")
                        st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Storico insufficiente per addestrare e validare il modello.")

    # ════════ OPZIONI ════════
    with sub[4]:
        st.markdown("##### 📈 Cosa sta prezzando il mercato delle opzioni")
        _note("Dai prezzi di tutte le opzioni si ricostruisce la distribuzione di probabilità implicita (metodo di "
              "Breeden-Litzenberger, 1978). È la stima collettiva di migliaia di operatori professionali. "
              "Attenzione: è una distribuzione <i>risk-neutral</i>, cioè incorpora anche il premio che il mercato paga "
              "per proteggersi dai crolli — per questo la coda sinistra tende ad apparire più pesante della realtà.")
        imp = res["implied"]
        if imp:
            rows = []
            for cal, _ in HORIZONS:
                d = imp.get(cal)
                if not d:
                    continue
                K, cdf = d["K"], d["cdf"]
                q = lambda x: float(np.interp(x, cdf, K))
                p_up10 = (1 - float(np.interp(spot * 1.1, K, cdf))) * 100
                p_dn10 = float(np.interp(spot * 0.9, K, cdf)) * 100
                sim = res["horizon_stats"][cal]["sim_end"]
                rows.append({
                    "Orizzonte": f"{cal}g ({d['expiry']})",
                    "Vol. implicita ATM": f"{d['atm_iv'] * 100:.1f}%",
                    "Mercato P5–P95": f"{SYM}{q(0.05):,.0f} – {SYM}{q(0.95):,.0f}",
                    "NEXUS P5–P95": f"{SYM}{np.percentile(sim, 5):,.0f} – {SYM}{np.percentile(sim, 95):,.0f}",
                    "Mercato P(>+10%)": f"{p_up10:.0f}%",
                    "NEXUS P(>+10%)": f"{(sim > spot * 1.1).mean() * 100:.0f}%",
                    "Mercato P(<−10%)": f"{p_dn10:.0f}%",
                    "NEXUS P(<−10%)": f"{(sim < spot * 0.9).mean() * 100:.0f}%",
                    "Skew (put−call vol)": f"{d['rr'] * 100:+.1f} pt",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            _note("<b>Skew</b>: differenza di volatilità implicita tra le put 10% sotto e le call 10% sopra il prezzo. "
                  "Positivo = il mercato paga di più per proteggersi dal crollo (normale per le azioni). Molto alto = paura. "
                  "Negativo = il mercato insegue il rialzo (tipico di titoli in forte momentum o speculativi).")
            cal_c = 30 if 30 in imp else list(imp.keys())[0]
            d = imp[cal_c]
            sim = res["horizon_stats"][cal_c]["sim_end"]
            hist_y, edges = np.histogram(sim, bins=90, density=True)
            mids = (edges[:-1] + edges[1:]) / 2
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=d["K"], y=d["dens"], name="Implicita dalle opzioni",
                                     line=dict(color="#E3A857", width=2.5), fill="tozeroy",
                                     fillcolor="rgba(227,168,87,0.10)"))
            fig.add_trace(go.Scatter(x=mids, y=hist_y, name="NEXUS (simulazione)",
                                     line=dict(color="#6384FF", width=2)))
            fig.add_vline(x=spot, line_color="#E2E8F0", line_dash="dot")
            lo_x, hi_x = np.percentile(sim, 0.5), np.percentile(sim, 99.5)
            fig.update_layout(**LAYOUT, height=400,
                              title=f"Distribuzione del prezzo a {cal_c} giorni: mercato vs NEXUS")
            fig.update_xaxes(title=f"Prezzo ({SYM.strip()})", range=[lo_x, hi_x])
            fig.update_yaxes(title="Densità di probabilità")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Opzioni non disponibili per questo titolo (tipico dei titoli non USA): uso solo GARCH e simulazione storica.")

        st.markdown("##### ⚡ Trimestrale: il mercato esagera o sottovaluta?")
        ei, em = res["earn_implied"], res["earn_moves"]
        if ei and em:
            hist_move = float(np.mean(np.abs(em)))
            ratio = ei["move"] / hist_move if hist_move > 0 else np.nan
            if ratio > 1.25:
                v_txt, v_col = "Opzioni CARE — il mercato prezza più paura della storia del titolo", "#FF9F43"
            elif ratio < 0.8:
                v_txt, v_col = "Opzioni ECONOMICHE — il mercato sottovaluta il movimento tipico", "#7C9BFF"
            else:
                v_txt, v_col = "Prezzo in linea con la storia", "#E3A857"
            c1, c2, c3 = st.columns(3)
            c1.markdown(_card("Movimento prezzato", f"±{ei['move'] * 100:.1f}%", f"straddle ATM scad. {ei['expiry']}"), unsafe_allow_html=True)
            c2.markdown(_card("Movimento medio storico", f"±{hist_move * 100:.1f}%", f"ultime {len(em)} trimestrali (2 giorni)"), unsafe_allow_html=True)
            c3.markdown(_card("Rapporto", f"{ratio:.2f}×", v_txt, v_col), unsafe_allow_html=True)
            _note("Lo straddle include anche i giorni normali fino alla scadenza, quindi sovrastima leggermente il solo effetto trimestrale. "
                  "Rapporti sopra 1.25× sono comunque indicativi di opzioni costose.")
        elif em:
            st.markdown(_card("Movimento medio storico sulle trimestrali",
                              f"±{np.mean(np.abs(em)) * 100:.1f}%", f"ultime {len(em)} trimestrali"), unsafe_allow_html=True)
        else:
            st.info("Dati sulle trimestrali non disponibili.")

    # ════════ STAGIONALITÀ ════════
    with sub[5]:
        st.markdown("##### 📅 Stagionalità mensile (10 anni)")
        _note("Rendimento medio per mese di calendario. Il colore indica la significatività statistica (t-stat): "
              "con soli 10 anni quasi nessun mese supera la soglia |t| > 2, e testando 12 mesi insieme uno \"significativo\" "
              "può uscire per puro caso. Usala come contesto, mai come segnale da solo.")
        sdf = res["season"]
        cur_m = pd.Timestamp.today().month
        colors = []
        for _, rrow in sdf.iterrows():
            t = rrow["t"]
            if np.isnan(t):
                colors.append("#475569")
            elif abs(t) >= 2:
                colors.append("#7C9BFF" if t > 0 else "#8C96A8")
            else:
                colors.append("rgba(124,155,255,0.4)" if rrow["mean"] > 0 else "rgba(140,150,168,0.4)")
        fig = go.Figure(go.Bar(
            x=[MONTHS_IT[int(m) - 1] + (" ◀" if int(m) == cur_m else "") for m in sdf["month"]],
            y=sdf["mean"], marker_color=colors,
            text=[f"{v:+.1f}%<br>{w:.0f}% pos." if not np.isnan(v) else "" for v, w in zip(sdf["mean"], sdf["win"])],
            textposition="outside"))
        fig.add_hline(y=0, line_color="#475569")
        fig.update_layout(**LAYOUT, height=380, title="Rendimento medio per mese (◀ = mese corrente) · colore pieno = |t| ≥ 2")
        fig.update_yaxes(title="Rendimento medio (%)")
        st.plotly_chart(fig, use_container_width=True)

    # ════════ AFFIDABILITÀ ════════
    with sub[6]:
        st.markdown("##### ✅ Il cono di volatilità è affidabile su questo titolo?")
        _note("Backtest sugli ultimi ~2 anni: il range dichiarato all'80% deve contenere il prezzo circa l'80% delle volte.")
        calib = res["calib"]
        cc = st.columns(3)
        for col, (cal, _) in zip(cc, HORIZONS):
            c = calib.get(cal)
            if not c:
                continue
            err = c["cov80"] - 80
            verdict, vcol = (("Ben calibrato", "#7C9BFF") if abs(err) <= 7 else
                             ("Sottostima il rischio", "#8C96A8") if err < 0 else ("Range prudenti", "#E3A857"))
            col.markdown(f"""
            <div class="nexus-card" style="border-color:{vcol}44;">
                <div style="font-size:0.9rem;font-weight:700;color:#E2E8F0;margin-bottom:8px;">{cal} giorni</div>
                <div style="font-size:0.8rem;color:#94A3B8;line-height:1.9;">
                    Range 80% centrato: <b style="color:#E2E8F0;">{c['cov80']:.0f}%</b> delle volte<br>
                    Range 50% centrato: <b style="color:#E2E8F0;">{c['cov50']:.0f}%</b> delle volte<br>
                    Test: {c['n']}<br><b style="color:{vcol};">{verdict}</b>
                </div></div>""", unsafe_allow_html=True)

        with st.expander("🔬 Metodologia completa"):
            om, al, be = res["params"]
            em = res["earn_moves"]
            st.markdown(f"""
**1. Cono di volatilità** — {res['method']} (ω={om:.4f}, α={al:.3f}, β={be:.3f}, persistenza {al + be:.3f}) stimato per massima
verosimiglianza sugli ultimi 5 anni. Filtered Historical Simulation con {N_SIMS:,} scenari: i residui standardizzati reali
vengono ricampionati, preservando code grasse e asimmetrie. Dove esistono opzioni con scadenza vicina all'orizzonte, la
dispersione è allineata a un blend 60% volatilità implicita / 40% GARCH.

**2. Analogie storiche** — 13 feature standardizzate, distanza euclidea, fino a 40 vicini con spaziatura minima pari all'orizzonte
e peso inverso alla distanza. Significatività con test di permutazione (3.000 estrazioni casuali). Validazione
out-of-sample ogni 5 sedute sugli ultimi ~4 anni, usando solo dati disponibili a quella data.

**3. Machine Learning** — regressione logistica con penalizzazione ridge (λ=5), stimata con Newton-Raphson.
Walk-forward con riaddestramento ogni 21 sedute, finestra di training espandibile e purging pari all'orizzonte.
Significatività dell'AUC tramite circular shift test (600 traslazioni casuali delle etichette, minimo max(3×orizzonte, 126) sedute):
preserva l'autocorrelazione di previsioni ed esiti, evitando la sovrastima tipica dei test su orizzonti sovrapposti.
Soglia p < 0.025 (correzione di Bonferroni: due motori testati per ogni orizzonte).

**4. NEXUS Edge** — il ML entra solo se l'AUC out-of-sample supera il circular shift test (p < 0.025); le analogie solo se
superano sia la validazione out-of-sample sia il test di permutazione (entrambi p < 0.025).
Validato su serie simulate: su 30 prove con puro rumore non ha mai dichiarato un edge falso; su serie con un segnale reale nascosto lo ha rilevato nella maggior parte dei casi (è volutamente prudente).
Peso = AUC − 0.50. Il cono viene traslato in modo che la probabilità di rialzo coincida con quella combinata.

**5. Opzioni** — smile di volatilità interpolato con polinomio sul log-moneyness (put OTM + call OTM con bid > 0),
prezzi Black-Scholes su griglia di 801 strike, densità come derivata seconda (Breeden-Litzenberger), tasso {RISK_FREE * 100:.0f}%.

**6. Trimestrali** — reazione storica su 2 sedute ({len(em)} eventi){"; salto applicato alla simulazione" if res['jump_applied'] else ""}.

**Limiti noti:** standardizzazione delle feature e parametri GARCH stimati sull'intero campione (effetto look-ahead minimo);
yfinance non fornisce la volatilità implicita storica, quindi il backtest valida il nucleo GARCH; nessun modello anticipa
notizie o shock imprevisti.
""")

    st.markdown("""
    <div class="nexus-card" style="border-color:#F59E0B44;margin-top:12px;">
    <div style="font-size:0.78rem;color:#94A3B8;line-height:1.7;">
    ⚠️ <b style="color:#E2E8F0;">Come usarlo:</b> il NEXUS Edge indica un'inclinazione statistica, non una certezza — anche un segnale con AUC 0.58
    sbaglia spesso sul singolo trade. Il suo valore emerge su molte decisioni ripetute. Usa i range per stop e target realistici,
    le probabilità di tocco per valutare gli obiettivi, e l'edge come uno degli input della tua analisi fondamentale.
    </div></div>""", unsafe_allow_html=True)
