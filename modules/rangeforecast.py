# ============================================================
#  NEXUS — modules/rangeforecast.py
#  Range predittivo di precisione a 15 / 30 / 60 giorni
#
#  Obiettivo: il range PIÙ STRETTO possibile che contenga davvero il
#  prezzo con la probabilità dichiarata (sharpness sotto vincolo di
#  calibrazione — Gneiting & Raftery 2007).
#
#  Modello:
#   1. Varianza giornaliera da OHLC: Garman-Klass + gap notturno
#   2. HAR-X in logaritmi (Corsi 2009): componenti 1g/5g/22g/66g
#      + VIX + dummy trimestrale nell'orizzonte
#   3. Distribuzione: quantili empirici dei rendimenti standardizzati
#   4. Adaptive Conformal Inference (Gibbs & Candès 2021) per
#      garantire la copertura nel tempo
#  Valutazione: walk-forward con purging contro il metodo standard
#  (volatilità storica × distribuzione normale), Winkler interval score.
# ============================================================

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf
from modules.ticker_tools import cur_symbol

SYM = "$"   # simbolo della valuta del titolo, impostato da render_range_tab

RH = [(15, 11), (30, 21), (60, 42)]          # (giorni calendario, sedute)
LEVELS = [0.5, 0.68, 0.8, 0.9, 0.95]
ERP = 0.05          # premio al rischio azionario di lungo periodo
IV_WEIGHT = 0.5    # peso della volatilità implicita (Busch, Christensen & Nielsen 2011)
STEP = 5                                      # origini di previsione ogni 5 sedute
REFIT = 4                                     # riaddestramento ogni 4 origini (~1 mese)
MIN_TRAIN_DAYS = 750                          # ~3 anni prima del primo test
ACI_GAMMA = 0.005   # correzione morbida: gli esiti arrivano con h giorni di ritardo
Z_NORM = {0.5: 0.6745, 0.68: 0.9945, 0.8: 1.2816, 0.9: 1.6449, 0.95: 1.9600}

LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#E2E8F0", family="Inter, Arial, sans-serif", size=12),
    xaxis=dict(gridcolor="#162038", zeroline=False), yaxis=dict(gridcolor="#162038", zeroline=False),
    margin=dict(l=10, r=10, t=60, b=10),
    legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0, font=dict(size=10, color="#CBD5E1")),
)


# ── DATI ──────────────────────────────────────────────────

def _naive_idx(df):
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    return df[~df.index.duplicated(keep="last")]


def _earnings_dates(tk):
    dates = set()
    try:
        ed = tk.get_earnings_dates(limit=60)
        for d in ed.index:
            d = pd.Timestamp(d)
            dates.add((d.tz_convert(None) if d.tzinfo else d).normalize())
    except Exception:
        pass
    try:
        cal = tk.calendar
        v = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if v:
            for d in (v if isinstance(v, (list, tuple)) else [v]):
                dates.add(pd.Timestamp(d).normalize())
    except Exception:
        pass
    return sorted(dates)


def _atm_iv(tk, spot):
    out = {}
    try:
        today = pd.Timestamp.today().normalize()
        exps = [(e, (pd.Timestamp(e) - today).days) for e in tk.options]
        exps = [x for x in exps if x[1] >= 5]
        for cal, _ in RH:
            if not exps:
                break
            e, dd = min(exps, key=lambda x: abs(x[1] - cal))
            if abs(dd - cal) > max(10, cal * 0.5):
                continue
            ch = tk.option_chain(e)
            ivs = []
            for df in (ch.calls, ch.puts):
                df = df[(df["impliedVolatility"] > 0.03) & (df["impliedVolatility"] < 3)]
                if len(df):
                    ivs += df.iloc[(df["strike"] - spot).abs().argsort()[:2]]["impliedVolatility"].tolist()
            if ivs:
                out[cal] = float(np.median(ivs))
    except Exception:
        pass
    return out


# ── VIEW NEXUS (opinione motivata sulla direzione) ────────

SECTOR_FWD_PE = {
    "Technology": 22, "Financial Services": 11, "Healthcare": 17, "Energy": 9,
    "Consumer Cyclical": 14, "Consumer Defensive": 17, "Industrials": 16, "Utilities": 15,
    "Real Estate": 28, "Basic Materials": 11, "Communication Services": 15,
}


def _nexus_view(info, close, spot, mu_capm):
    comps = []   # (nome, rendimento atteso a 12 mesi, peso, spiegazione)
    S = cur_symbol(info.get("currency"))
    tm, th, tl = info.get("targetMeanPrice"), info.get("targetHighPrice"), info.get("targetLowPrice")
    na = int(info.get("numberOfAnalystOpinions") or 0)
    if tm and spot:
        r_a = tm / spot - 1
        w = 0.35 if na >= 10 else 0.20 if na >= 3 else 0.10
        comps.append(("Consenso analisti (scontato del 50%)", 0.5 * r_a, w,
                      f"target medio {S}{tm:,.2f} ({r_a * 100:+.0f}%){' da ' + str(na) + ' analisti' if na else ''}; "
                      "i target sono storicamente troppo ottimisti (Bradshaw, Brown & Huang 2013)"))
    feps, sec = info.get("forwardEps"), info.get("sector")
    pe_s = SECTOR_FWD_PE.get(sec)
    if feps and feps > 0 and pe_s:
        fair = feps * pe_s
        gap = float(np.clip(fair / spot - 1, -0.6, 1.0))
        comps.append(("Valutazione vs settore", mu_capm + gap / 3, 0.25,
                      f"EPS atteso {S}{feps:,.2f} × P/E medio settore {pe_s}x = {S}{fair:,.0f} ({gap * 100:+.0f}%); "
                      "si assume che un terzo del divario si chiuda in un anno"))
    if len(close) > 260:
        mom = float(close.iloc[-22] / close.iloc[-253] - 1)
        comps.append(("Momentum 12-1 mesi", mu_capm + float(np.clip(0.1 * mom, -0.05, 0.05)), 0.15,
                      f"rendimento 12-1 mesi {mom * 100:+.0f}%; inclinazione limitata a ±5% perché il segnale è debole nei test"))
    comps.append(("Rendimento teorico (CAPM)", mu_capm, 0.25, "ancora di lungo periodo: rischio del titolo × premio di mercato"))
    W = sum(c[2] for c in comps)
    mu = float(np.clip(sum(c[1] * c[2] for c in comps) / W, -0.6, 1.0))
    dev = mu - mu_capm
    disp = float(np.std([c[1] for c in comps]))
    if dev > 0.15:
        verdict, vcol = "Fortemente rialzista", "#7C9BFF"
    elif dev > 0.05:
        verdict, vcol = "Rialzista", "#A9BCFF"
    elif dev < -0.15:
        verdict, vcol = "Fortemente ribassista", "#8C96A8"
    elif dev < -0.05:
        verdict, vcol = "Ribassista", "#FF9F43"
    else:
        verdict, vcol = "Stabile / neutrale", "#E3A857"
    same_side = all((c[1] - mu_capm) * dev >= 0 for c in comps if c[0] != "Rendimento teorico (CAPM)")
    if abs(dev) > 0.08 and disp < 0.15 and same_side:
        conv = "Alta"
    elif abs(dev) > 0.04 and (same_side or disp < 0.2):
        conv = "Media"
    else:
        conv = "Bassa"
    return {"mu": mu, "dev": dev, "verdict": verdict, "color": vcol, "conviction": conv, "components": comps,
            "w_total": W, "targets": {"mean": tm, "high": th, "low": tl, "n": na}}


# ── MODELLO ───────────────────────────────────────────────

def _daily_var(o, h, l, c):
    """Varianza giornaliera: gap notturno + Garman-Klass sulla sessione."""
    prev = c.shift(1)
    on = np.log(o / prev) ** 2
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    gk = gk.clip(lower=0)
    cc = np.log(c / prev) ** 2
    rv = on + gk
    bad = (h <= l) | rv.isna() | (rv <= 0)
    rv[bad] = cc[bad]                      # fallback su dati OHLC anomali
    floor = rv.rolling(252, min_periods=20).median() * 0.05
    return rv.clip(lower=floor.fillna(1e-8)).fillna(cc)


def _design(df, vix, earn_dates, h):
    rv = _daily_var(df["Open"], df["High"], df["Low"], df["Close"])
    X = pd.DataFrame(index=df.index)
    X["d"] = np.log(rv)
    X["w"] = np.log(rv.rolling(5).mean())
    X["m"] = np.log(rv.rolling(22).mean())
    X["q"] = np.log(rv.rolling(66).mean())
    if vix is not None:
        v = vix.reindex(df.index).ffill()
        X["vix"] = np.log((v / 100) ** 2 / 252)
    idx = df.index
    ed = pd.DatetimeIndex([d for d in earn_dates])
    flag = np.zeros(len(idx))
    if len(ed):
        pos = idx.searchsorted(ed)
        for p in pos:
            lo = max(0, p - h)
            flag[lo:p] = 1.0                 # un annuncio cade nei prossimi h giorni
        # annunci futuri non ancora nell'indice
        last = idx[-1]
        fut = ed[ed > last]
        if len(fut):
            bd = pd.bdate_range(last + pd.Timedelta(days=1), periods=h)
            if (fut <= bd[-1]).any():
                flag[-h:] = np.maximum(flag[-h:], 0)  # gestito nel live
    X["earn"] = flag
    fut_rv = rv[::-1].rolling(h).mean()[::-1].shift(-1)  # media varianza nei prossimi h giorni
    y = np.log(fut_rv)
    R = np.log(df["Close"].shift(-h) / df["Close"])
    return X, y, R, rv


def _ols(X, y):
    A = np.c_[np.ones(len(X)), X]
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    return beta, float(resid.var())


def _pred(beta, s2, X):
    return np.c_[np.ones(len(X)), X] @ beta + s2 / 2


def _winkler(lo, hi, y, alpha):
    w = hi - lo
    return w + (2 / alpha) * np.where(y < lo, lo - y, 0) + (2 / alpha) * np.where(y > hi, y - hi, 0)


def _eq(z, p):
    return float(np.quantile(z, p))


@st.cache_data(ttl=3600, show_spinner=False)
def compute_range_forecast(ticker):
    tk = yf.Ticker(ticker)
    df = tk.history(period="10y", auto_adjust=True)
    if df is None or df.empty:
        return {"error": "Nessun dato di prezzo disponibile."}
    df = _naive_idx(df[["Open", "High", "Low", "Close"]].dropna())
    if len(df) < MIN_TRAIN_DAYS + 300:
        return {"error": "Storico insufficiente: servono almeno ~4 anni di dati giornalieri."}
    vix = None
    try:
        vh = yf.Ticker("^VIX").history(period="10y", auto_adjust=False)
        if vh is not None and len(vh) > 500:
            vix = _naive_idx(vh[["Close"]])["Close"]
    except Exception:
        pass
    earn = _earnings_dates(tk)
    spot = float(df["Close"].iloc[-1])
    last = df.index[-1]
    future_bd = pd.bdate_range(last + pd.Timedelta(days=1), periods=max(h for _, h in RH))
    next_earn = next((d for d in earn if d > last), None)

    out = {"error": None, "spot": spot, "last": last, "horizons": {}, "has_vix": vix is not None,
           "next_earn": next_earn, "n_earn": len([d for d in earn if d <= last]),
           "hist": df["Close"].iloc[-252:], "future": future_bd}

    for cal, h in RH:
        X, y, R, rv = _design(df, vix, earn, h)
        cols_full = [c for c in ["d", "w", "m", "q", "vix", "earn"] if c in X.columns]
        cols_base = ["d", "w", "m", "q"]
        Xv = X[cols_full].values
        ok_x = ~np.isnan(Xv).any(1)
        ok_y = ~np.isnan(y.values) & ~np.isnan(R.values)
        n = len(df)
        origins = np.arange(MIN_TRAIN_DAYS, n, STEP)
        origins = origins[ok_x[origins] & ok_y[origins]]
        ret = np.log(df["Close"]).diff()

        models = {"std": [], "ewma": [], "har": [], "harx": []}
        truth = []
        beta_f = beta_b = None
        z_f = z_b = None
        aci = {L: 1 - L for L in LEVELS}
        pending = []

        for i, t in enumerate(origins):
            if i % REFIT == 0 or beta_f is None:
                tr = np.arange(66, t - h)
                tr = tr[ok_x[tr] & ok_y[tr]]
                if len(tr) < 300:
                    continue
                beta_f, s2f = _ols(X[cols_full].values[tr], y.values[tr])
                beta_b, s2b = _ols(X[cols_base].values[tr], y.values[tr])
                sig_tr_f = np.sqrt(h * np.exp(_pred(beta_f, s2f, X[cols_full].values[tr])))
                sig_tr_b = np.sqrt(h * np.exp(_pred(beta_b, s2b, X[cols_base].values[tr])))
                z_f = R.values[tr] / sig_tr_f
                z_b = R.values[tr] / sig_tr_b
                z_f = z_f - np.median(z_f)          # nessuna tendenza direzionale incorporata
                z_b = z_b - np.median(z_b)

            # aggiornamento ACI con gli esiti ormai osservati
            still = []
            for (t0, lo_z, hi_z, L, r0, s0) in pending:
                if t0 + h <= t:
                    miss = float(not (lo_z * s0 <= r0 <= hi_z * s0))
                    aci[L] = float(np.clip(aci[L] + ACI_GAMMA * ((1 - L) - miss), 0.01, 0.99))
                else:
                    still.append((t0, lo_z, hi_z, L, r0, s0))
            pending = still

            sf = float(np.sqrt(h * np.exp(_pred(beta_f, s2f, Xv[t][None, :]))[0]))
            sb = float(np.sqrt(h * np.exp(_pred(beta_b, s2b, X[cols_base].values[t][None, :]))[0]))
            s_std = float(ret.iloc[t - 62:t + 1].std() * np.sqrt(h))
            ew = ret.iloc[:t + 1].pow(2).ewm(alpha=0.06, adjust=False).mean().iloc[-1]
            s_ew = float(np.sqrt(ew * h))
            r = float(R.values[t])
            truth.append(r)
            for L in LEVELS:
                a = aci[L]
                lo_z, hi_z = _eq(z_f, a / 2), _eq(z_f, 1 - a / 2)
                pending.append((t, lo_z, hi_z, L, r, sf))
            models["harx"].append({L: (_eq(z_f, aci[L] / 2) * sf, _eq(z_f, 1 - aci[L] / 2) * sf) for L in LEVELS})
            models["har"].append({L: (_eq(z_b, (1 - L) / 2) * sb, _eq(z_b, 1 - (1 - L) / 2) * sb) for L in LEVELS})
            models["std"].append({L: (-Z_NORM[L] * s_std, Z_NORM[L] * s_std) for L in LEVELS})
            models["ewma"].append({L: (-Z_NORM[L] * s_ew, Z_NORM[L] * s_ew) for L in LEVELS})

        truth = np.array(truth)
        if len(truth) < 60:
            out["horizons"][cal] = None
            continue

        names = {"std": "Metodo standard (vol. storica 3M + normale)",
                 "ewma": "EWMA RiskMetrics + normale",
                 "har": "HAR su range intraday + quantili empirici",
                 "harx": "NEXUS: HAR-X (range + VIX + trimestrali) + conformal"}
        evals = {}
        for mk, rows in models.items():
            ev = {}
            for L in LEVELS:
                lo = np.array([r[L][0] for r in rows])
                hi = np.array([r[L][1] for r in rows])
                cov = float(((truth >= lo) & (truth <= hi)).mean() * 100)
                width = float(np.mean(np.exp(hi) - np.exp(lo)) * 100)
                wink = float(np.mean(_winkler(lo, hi, truth, 1 - L)))
                ev[L] = {"cov": cov, "width": width, "wink": wink}
            evals[mk] = ev
        for mk in evals:
            for L in LEVELS:
                base = evals["std"][L]["wink"]
                evals[mk][L]["gain"] = (1 - evals[mk][L]["wink"] / base) * 100 if base > 0 else 0.0

        # ── PREVISIONE DI OGGI ──
        tr = np.arange(66, len(df) - h)
        tr = tr[ok_x[tr] & ok_y[tr]]
        beta, s2 = _ols(X[cols_full].values[tr], y.values[tr])
        z = R.values[tr] / np.sqrt(h * np.exp(_pred(beta, s2, X[cols_full].values[tr])))
        z = z - np.median(z)                        # mediana = prezzo attuale
        x_now = X[cols_full].iloc[-1].copy()
        earn_in = next_earn is not None and next_earn <= future_bd[h - 1]
        if "earn" in x_now.index:
            x_now["earn"] = 1.0 if earn_in else 0.0
        if np.isnan(x_now.values).any():
            out["horizons"][cal] = None
            continue
        sig = float(np.sqrt(h * np.exp(_pred(beta, s2, x_now.values[None, :]))[0]))
        q = {}
        for L in LEVELS:
            a = aci[L]
            q[L] = (spot * np.exp(_eq(z, a / 2) * sig), spot * np.exp(_eq(z, 1 - a / 2) * sig))
        med = spot * np.exp(_eq(z, 0.5) * sig)
        coef = dict(zip(["costante"] + cols_full, beta.tolist()))

        out["horizons"][cal] = {
            "h": h, "sigma": sig, "q": q, "median": med, "z": z, "evals": evals, "names": names,
            "coef": coef, "earn_in": earn_in, "aci": dict(aci), "n_tests": len(truth),
            "date": future_bd[h - 1], "vol_ann": sig / np.sqrt(h) * np.sqrt(252) * 100,
        }

    # ── Rendimento atteso teorico (CAPM) ──
    beta, rf = 1.0, 0.04
    try:
        spy = _naive_idx(yf.Ticker("SPY").history(period="3y", auto_adjust=True)[["Close"]])["Close"]
        r_s = np.log(df["Close"]).diff().reindex(spy.index).dropna()
        r_m = np.log(spy).diff().reindex(r_s.index).dropna()
        r_s = r_s.reindex(r_m.index)
        if len(r_m) > 250:
            beta = float(np.clip(np.cov(r_s, r_m)[0, 1] / r_m.var(), 0.3, 2.5))
    except Exception:
        pass
    try:
        irx = yf.Ticker("^IRX").history(period="1mo")["Close"].dropna()
        if len(irx):
            rf = float(np.clip(irx.iloc[-1] / 100, 0, 0.10))
    except Exception:
        pass
    out["beta"], out["rf"], out["erp"] = beta, rf, ERP
    out["mu_capm"] = rf + beta * ERP

    out["iv"] = _atm_iv(tk, spot)
    try:
        info = tk.info or {}
    except Exception:
        info = {}
    out["currency"] = info.get("currency") or "USD"
    out["view"] = _nexus_view(info, df["Close"], spot, out["mu_capm"])
    for cal, _ in RH:
        hz = out["horizons"].get(cal)
        if not hz:
            continue
        hz["q_model"] = dict(hz["q"])
        hz["sigma_model"] = hz["sigma"]
        iv = out["iv"].get(cal)
        if iv:
            s_iv = iv * np.sqrt(cal / 365)
            sig = float(np.sqrt(IV_WEIGHT * s_iv ** 2 + (1 - IV_WEIGHT) * hz["sigma"] ** 2))
            hz["sigma"] = sig
            hz["q"] = {L: (spot * np.exp(_eq(hz["z"], hz["aci"][L] / 2) * sig),
                           spot * np.exp(_eq(hz["z"], 1 - hz["aci"][L] / 2) * sig)) for L in LEVELS}
            hz["vol_ann"] = sig / np.sqrt(hz["h"]) * np.sqrt(252) * 100
            hz["iv_ann"] = iv * 100
            hz["source"] = "Modello HAR-X + opzioni (50/50)"
        else:
            hz["iv_ann"] = None
            hz["source"] = "Modello HAR-X (opzioni non disponibili)"
    try:
        out["target"] = tk.info.get("targetMeanPrice")
    except Exception:
        out["target"] = None
    return out


# ── INTERFACCIA ───────────────────────────────────────────

def _note(text):
    st.markdown(f'<div style="font-size:0.78rem;color:#64748B;line-height:1.65;margin:6px 0 14px 0;">{text}</div>',
                unsafe_allow_html=True)


def _shift(hz, mu_ann):
    """Spostamento in log tale che il rendimento MEDIO atteso sia mu_ann (annuo)."""
    T = hz["h"] / 252
    return mu_ann * T - float(np.log(np.mean(np.exp(hz["z"] * hz["sigma"]))))


def _adjusted(hz, spot, mu_ann):
    m = _shift(hz, mu_ann)
    q = {L: (spot * np.exp(m + _eq(hz["z"], hz["aci"][L] / 2) * hz["sigma"]),
             spot * np.exp(m + _eq(hz["z"], 1 - hz["aci"][L] / 2) * hz["sigma"])) for L in LEVELS}
    return m, q


def _cdf_pct(hz, m, pct):
    if pct == -np.inf or pct <= -100:
        return 0.0
    if pct == np.inf:
        return 1.0
    zc = (np.log(1 + pct / 100) - m) / hz["sigma"]
    return float((hz["z"] < zc).mean())


def _table_html(df):
    head = "".join(f'<th style="padding:8px 12px;text-align:left;color:#94A3B8;font-weight:600;border-bottom:1px solid #162038;">{c}</th>' for c in df.columns)
    body = ""
    for _, r in df.iterrows():
        cells = ""
        for j, v in enumerate(r.values):
            col = "#E2E8F0" if j else "#CBD5E1"
            cells += f'<td style="padding:7px 12px;color:{col};border-bottom:1px solid #0D1320;font-family:\'JetBrains Mono\',monospace;font-size:0.82rem;">{v}</td>'
        body += f"<tr>{cells}</tr>"
    return f'<table style="width:100%;border-collapse:collapse;background:#0A0F1A;border:1px solid #162038;border-radius:10px;overflow:hidden;"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'



def _block_translation():
    """Impedisce a Chrome/Google Translate di tradurre la pagina.
    Il traduttore riscrive i nodi HTML mentre Streamlit li aggiorna e provoca
    il crash 'NotFoundError: removeChild'. Qui marchiamo la pagina come non traducibile."""
    js = """<script>
    try {
      const d = window.parent.document;
      d.documentElement.setAttribute('translate', 'no');
      d.documentElement.classList.add('notranslate');
      d.body.setAttribute('translate', 'no');
      d.body.classList.add('notranslate');
      if (!d.querySelector('meta[name="google"][content="notranslate"]')) {
        const m = d.createElement('meta');
        m.name = 'google'; m.content = 'notranslate';
        d.head.appendChild(m);
      }
    } catch (e) {}
    </script>"""
    try:
        if hasattr(st, "iframe"):            # Streamlit recenti
            st.iframe(js, height=1)
        else:                                # Streamlit meno recenti
            import streamlit.components.v1 as components
            components.html(js, height=0)
    except Exception:
        pass


def _prob_surface(ticker, spot, sq, lv, future, H, SYM):
    """Superficie di probabilità del cono: per ogni giorno, la densità del prezzo ricostruita dai quantili calibrati."""
    from scipy.interpolate import PchipInterpolator
    from modules.macro_quant import CFG3D, HINT3D
    from modules.nexus_style import MATH, INK, SOFT
    ps = sorted(lv)
    days = np.arange(3, H + 1)
    xq = {p: np.interp(np.sqrt(days), sq, lv[p]) for p in ps}
    lo_all, hi_all = min(xq[ps[0]]), max(xq[ps[-1]])
    span = hi_all - lo_all
    xg = np.linspace(lo_all - 0.2 * span, hi_all + 0.2 * span, 160)
    _k = np.exp(-0.5 * (np.arange(-12, 13) / 4.5) ** 2); _k /= _k.sum()
    Z = []
    for i in range(len(days)):
        q = np.array([xq[p][i] for p in ps])
        a, b = q[1] - q[0], q[-1] - q[-2]
        xs = np.r_[q[0] - 2.2 * a, q, q[-1] + 2.2 * b]
        cs = np.r_[0.001, ps, 0.999]
        xs, idx = np.unique(xs, return_index=True)
        f = PchipInterpolator(xs, cs[idx], extrapolate=False)
        d = np.nan_to_num(f.derivative()(xg), nan=0.0).clip(0) / (spot * np.exp(xg))
        Z.append(np.convolve(d, _k, mode="same"))
    Z = np.array(Z)
    Z = Z / Z.max()
    price = spot * np.exp(xg)
    dates = [future[d - 1] for d in days]
    blues = [[0, "rgba(5,8,15,0)"], [0.06, "#0E1A3A"], [0.35, "#22357A"], [0.7, "#4E6FE0"], [1, "#C5D2FF"]]
    fig = go.Figure(go.Surface(x=price, y=dates, z=Z, colorscale=blues, showscale=False, opacity=0.97,
                               contours=dict(y=dict(show=True, color="rgba(220,227,238,0.14)", width=1)),
                               lighting=dict(ambient=0.8, diffuse=0.5, specular=0.12, roughness=0.9),
                               hovertemplate=SYM + "%{x:,.2f}<br>%{y|%d/%m}<br>densità relativa %{z:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter3d(x=[spot] * len(dates), y=dates, z=[0] * len(dates), mode="lines",
                               line=dict(color="rgba(255,255,255,0.8)", width=3, dash="dot"), hoverinfo="skip", showlegend=False))
    ax = lambda t: dict(title=dict(text=t, font=dict(family=MATH, size=14, color=INK)), showbackground=False,
                        gridcolor="rgba(140,160,210,0.08)", zeroline=False, tickfont=dict(size=9, color=SOFT))
    fig.update_layout(height=540, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      scene=dict(xaxis=ax(f"prezzo ({SYM.strip()})"), yaxis=ax("data"), zaxis=ax("probabilità"),
                                 camera=dict(eye=dict(x=-1.5, y=-1.4, z=0.8)), aspectratio=dict(x=1.3, y=1.2, z=0.6), bgcolor="rgba(0,0,0,0)"))
    st.markdown("<div style='font-size:.64rem;letter-spacing:1.6px;color:#56627A;margin:18px 0 2px;text-transform:uppercase'>"
                "Superficie di probabilità del cono</div>", unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, config=CFG3D, key=f"rf_surf_{ticker}")
    st.markdown(HINT3D, unsafe_allow_html=True)
    from modules.nexus_formule import card_superficie_prob
    i30 = min(len(days) - 1, int(np.searchsorted(days, 30)))
    card_superficie_prob(ticker, SYM, spot, float(price[np.argmax(Z[i30])]), int(days[i30]))


def render_range_tab(ticker):
    _block_translation()
    st.markdown("##### 📏 Range Predittivo di Precisione")
    _note("Stima con quale probabilità il prezzo si troverà in ciascun intervallo tra 15, 30 e 60 giorni. Usa massimi, minimi e "
          "aperture giornaliere, il modello HAR di Corsi, il VIX, il calendario delle trimestrali e la volatilità implicita delle "
          "opzioni, con correzione conformal per garantire che le probabilità dichiarate siano rispettate.")
    with st.spinner("Stima del modello e backtest walk-forward..."):
        try:
            res = compute_range_forecast(ticker)
        except Exception as e:
            st.error(f"Errore nel modello di range: {e}")
            return
    if res.get("error"):
        st.warning(res["error"])
        return
    global SYM
    SYM = cur_symbol(res.get("currency"))
    spot = res["spot"]
    HZ = {cal: res["horizons"][cal] for cal, _ in RH if res["horizons"].get(cal)}
    if not HZ:
        st.warning("Dati insufficienti per tutti gli orizzonti.")
        return

    # ── VIEW NEXUS ──
    view = res["view"]
    mu_v = round(view["mu"] * 100, 1)
    mu_key = f"rng_mu_{ticker}"   # un cursore per titolo: non eredita la view del titolo precedente
    mu = float(st.session_state.get(mu_key, mu_v)) / 100
    ADJ = {cal: _adjusted(hz, spot, mu) for cal, hz in HZ.items()}
    hz_last = HZ.get(60) or list(HZ.values())[-1]
    z_ref = hz_last["z"]
    sig_y = hz_last["vol_ann"] / 100
    anchors_k = np.array([0] + [HZ[c]["h"] for c, _ in RH if c in HZ], float)
    anchors_s = np.array([0.0] + [HZ[c]["sigma"] for c, _ in RH if c in HZ])

    def sig_k(k):
        if k <= anchors_k[-1]:
            return float(np.interp(np.sqrt(k), np.sqrt(anchors_k), anchors_s))
        return float(anchors_s[-1] * np.sqrt(k / anchors_k[-1]))

    def price_q(k, p):
        if k == 0:
            return spot
        sg = sig_k(k)
        m = mu * k / 252 - float(np.log(np.mean(np.exp(z_ref * sg))))
        return spot * np.exp(m + _eq(z_ref, p) * sg)

    def mean_k(k):
        return spot * np.exp(mu * k / 252)

    hz_list = [(c, HZ[c]["h"], HZ[c]["date"]) for c, _ in RH if c in HZ] + [("12m", 252, res["last"] + pd.Timedelta(days=365))]
    tiles = []
    for lab_, k, dte in hz_list:
        tgt = mean_k(k)
        bull, bear = price_q(k, 0.75), price_q(k, 0.25)
        if lab_ == "12m":
            p_up = float((z_ref > (-(mu - np.log(np.mean(np.exp(z_ref * sig_y)))) / sig_y)).mean() * 100)
            name = "12 mesi"
        else:
            p_up = (1 - _cdf_pct(HZ[lab_], ADJ[lab_][0], 0)) * 100
            name = f"{lab_} giorni"
        tiles.append((name, dte, k, tgt, bull, bear, p_up))

    conv_n = {"Bassa": 1, "Media": 2, "Alta": 3}[view["conviction"]]
    segs = "".join(f'<div style="flex:1;height:6px;border-radius:3px;background:{view["color"] if i < conv_n else "#162038"};"></div>' for i in range(3))
    is_view = abs(mu * 100 - mu_v) < 0.05
    src_txt = "View NEXUS" if is_view else "View personalizzata"

    tile_html = ""
    for name, dte, k, tgt, bull, bear, p_up in tiles:
        chg = (tgt / spot - 1) * 100
        cc = "#7C9BFF" if chg >= 0 else "#8C96A8"
        pc = "#7C9BFF" if p_up >= 50 else "#8C96A8"
        tile_html += f"""
        <div style="background:#070B14;border:1px solid #162038;border-radius:12px;padding:16px 18px;">
          <div style="display:flex;justify-content:space-between;align-items:baseline;">
            <span style="font-size:0.68rem;color:#64748B;text-transform:uppercase;letter-spacing:1.4px;font-weight:600;">{name}</span>
            <span style="font-size:0.66rem;color:#475569;">{dte.strftime('%d %b %Y')}</span></div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:1.55rem;font-weight:700;color:#F1F5F9;margin-top:8px;">{SYM}{tgt:,.2f}</div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:0.9rem;font-weight:600;color:{cc};">{chg:+.2f}%</div>
          <div style="display:flex;justify-content:space-between;margin-top:12px;font-size:0.72rem;">
            <span style="color:#7C9BFF;">▲ {SYM}{bull:,.0f}</span><span style="color:#8C96A8;">▼ {SYM}{bear:,.0f}</span></div>
          <div style="margin-top:12px;font-size:0.64rem;color:#64748B;display:flex;justify-content:space-between;">
            <span>PROB. RIALZO</span><span style="color:{pc};font-weight:700;">{p_up:.0f}%</span></div>
          <div style="height:5px;background:#162038;border-radius:3px;margin-top:5px;overflow:hidden;">
            <div style="width:{p_up:.0f}%;height:100%;background:linear-gradient(90deg,{pc}88,{pc});"></div></div>
        </div>"""

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#0A0F1A 0%,#0B1424 60%,#0A1A2A 100%);border:1px solid #162038;
                border-radius:16px;padding:22px 24px;margin-bottom:14px;box-shadow:0 10px 40px rgba(0,0,0,0.35);">
      <div style="display:grid;grid-template-columns:minmax(230px,1fr) 3fr;gap:22px;align-items:stretch;">
        <div style="border-right:1px solid #162038;padding-right:22px;display:flex;flex-direction:column;justify-content:center;">
          <div style="font-size:0.66rem;color:#64748B;text-transform:uppercase;letter-spacing:1.6px;font-weight:600;">{src_txt} · {ticker}</div>
          <div style="font-size:1.75rem;font-weight:800;color:{view['color']};margin:6px 0 2px 0;letter-spacing:-0.5px;">{view['verdict']}</div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:0.95rem;color:#CBD5E1;">E[r] 12m <b style="color:#F1F5F9;">{mu * 100:+.1f}%</b>
               <span style="color:#475569;">· CAPM {res['mu_capm'] * 100:+.1f}%</span></div>
          <div style="margin-top:16px;font-size:0.64rem;color:#64748B;text-transform:uppercase;letter-spacing:1.4px;">Convinzione · {view['conviction']}</div>
          <div style="display:flex;gap:4px;margin-top:6px;">{segs}</div>
          <div style="margin-top:16px;font-size:0.64rem;color:#64748B;text-transform:uppercase;letter-spacing:1.4px;">Prezzo attuale</div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:1.25rem;font-weight:700;color:#F1F5F9;">{SYM}{spot:,.2f}</div>
        </div>
        <div style="display:grid;grid-template-columns:repeat({len(tiles)},1fr);gap:12px;">{tile_html}</div>
      </div>
    </div>""", unsafe_allow_html=True)

    # ── GRAFICO DI PROIEZIONE PROFESSIONALE ──
    hist = res["hist"].iloc[-130:]
    fut_days = pd.bdate_range(res["last"] + pd.Timedelta(days=1), periods=252)
    ks = np.arange(0, 253)
    fx = [res["last"]] + list(fut_days)
    p10 = [price_q(k, 0.10) for k in ks]
    p25 = [price_q(k, 0.25) for k in ks]
    p75 = [price_q(k, 0.75) for k in ks]
    p90 = [price_q(k, 0.90) for k in ks]
    mn = [mean_k(k) for k in ks]
    vc = view["color"]
    rgb = tuple(int(vc.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))

    figv = go.Figure()
    figv.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Prezzo", mode="lines",
                              line=dict(color="#E2E8F0", width=2),
                              hovertemplate="%{x|%d %b %Y}<br>" + SYM + "%{y:,.2f}<extra></extra>"))
    figv.add_trace(go.Scatter(x=fx, y=p90, mode="lines", line=dict(width=0, shape="spline"), showlegend=False, hoverinfo="skip"))
    figv.add_trace(go.Scatter(x=fx, y=p10, mode="lines", line=dict(width=0, shape="spline"), fill="tonexty",
                              fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.08)", name="Intervallo 80%", hoverinfo="skip"))
    figv.add_trace(go.Scatter(x=fx, y=p75, mode="lines", line=dict(width=0, shape="spline"), showlegend=False, hoverinfo="skip"))
    figv.add_trace(go.Scatter(x=fx, y=p25, mode="lines", line=dict(width=0, shape="spline"), fill="tonexty",
                              fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.18)", name="Intervallo 50%", hoverinfo="skip"))
    figv.add_trace(go.Scatter(x=fx, y=mn, mode="lines", name="Target NEXUS", line=dict(color=vc, width=2.5),
                              hovertemplate="%{x|%d %b %Y}<br>Target " + SYM + "%{y:,.2f}<extra></extra>"))

    offs = [(-40, -70), (0, 75), (40, -70), (0, -60)]   # etichette sfalsate sopra/sotto
    for i, (name, dte, k, tgt, bull, bear, p_up) in enumerate(tiles):
        ax_, ay_ = offs[i % len(offs)]
        figv.add_trace(go.Scatter(x=[fx[k]], y=[tgt], mode="markers", showlegend=False,
                                  marker=dict(size=10, color=vc, line=dict(color="#05080F", width=2)), hoverinfo="skip"))
        figv.add_annotation(x=fx[k], y=tgt, text=f"<b>{name}</b><br>{SYM}{tgt:,.0f} ({(tgt / spot - 1) * 100:+.1f}%)",
                            showarrow=True, arrowhead=0, arrowcolor="#475569", ax=ax_, ay=ay_,
                            font=dict(size=10, color="#F1F5F9", family="JetBrains Mono, monospace"),
                            bgcolor="rgba(11,18,32,0.92)", bordercolor=vc, borderwidth=1, borderpad=5)

    figv.add_shape(type="line", x0=res["last"], x1=res["last"], yref="paper", y0=0, y1=1,
                   line=dict(color="#475569", width=1, dash="dot"))
    figv.add_shape(type="rect", x0=res["last"], x1=fx[-1], yref="paper", y0=0, y1=1,
                   fillcolor="rgba(99,132,255,0.025)", line=dict(width=0), layer="below")
    figv.add_annotation(x=res["last"], yref="paper", y=1.0, text="OGGI", showarrow=False, yshift=10,
                        font=dict(size=10, color="#94A3B8"))
    figv.add_annotation(x=fx[21], yref="paper", y=1.0, text="PROIEZIONE", showarrow=False, yshift=10,
                        font=dict(size=10, color="#475569"))

    # etichette di prezzo sull'asse destro (stile TradingView)
    figv.add_annotation(xref="paper", x=1.0, y=spot, text=f"<b>{SYM}{spot:,.2f}</b>", showarrow=False, xanchor="left",
                        font=dict(size=10, color="#05080F"), bgcolor="#E2E8F0", borderpad=3)
    tg = view["targets"]
    for key, lbl, colr in [("high", "Analisti max", "#64748B"), ("mean", "Analisti", "#94A3B8"), ("low", "Analisti min", "#64748B")]:
        if tg.get(key):
            figv.add_shape(type="line", x0=fx[200], x1=fx[-1], y0=tg[key], y1=tg[key],
                           line=dict(color=colr, width=1, dash="dash"))
            figv.add_annotation(x=fx[200], y=tg[key], text=f"{lbl} {SYM}{tg[key]:,.0f}", showarrow=False,
                                xanchor="left", yanchor="bottom", yshift=2, font=dict(size=9, color="#CBD5E1"),
                                bgcolor="rgba(30,45,69,0.85)", borderpad=3)

    k_s = min(len(fx) - 1, int(anchors_k[-1]) + 6)
    h_s = hist.iloc[-65:]
    y_s = [min(h_s.min(), min(p10[:k_s + 1])), max(h_s.max(), max(p90[:k_s + 1]))]
    y_l = [min(hist.min(), min(p10), *(v for v in [tg.get("low")] if v)),
           max(hist.max(), max(p90), *(v for v in [tg.get("high")] if v))]
    pad = lambda r: [r[0] - (r[1] - r[0]) * 0.08, r[1] + (r[1] - r[0]) * 0.12]
    view_s = {"xaxis.range": [h_s.index[0], fx[k_s]], "yaxis.range": pad(y_s)}
    view_l = {"xaxis.range": [hist.index[0], fx[-1] + pd.Timedelta(days=25)], "yaxis.range": pad(y_l)}
    lay = dict(LAYOUT)
    lay.update(height=580, hovermode="x unified", margin=dict(l=10, r=110, t=78, b=56),
               title=dict(text=f"{ticker} · Proiezione NEXUS a 12 mesi", font=dict(size=15, color="#E2E8F0"),
                          x=0.01, xanchor="left", y=0.975, yanchor="top"),
               legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="left", x=0, font=dict(size=10, color="#CBD5E1")))
    figv.update_layout(**lay)
    figv.update_layout(
        xaxis=dict(range=view_s["xaxis.range"]), yaxis=dict(range=view_s["yaxis.range"]),
        updatemenus=[dict(type="buttons", direction="right", x=1, xanchor="right", y=1.0, yanchor="bottom", pad=dict(b=8),
                          bgcolor="#162038", bordercolor="#243049", font=dict(color="#64748B", size=11),
                          active=0, showactive=True,
                          buttons=[dict(label="  Prossimi 60 giorni  ", method="relayout", args=[view_s]),
                                   dict(label="  12 mesi  ", method="relayout", args=[view_l])])])
    figv.update_xaxes(showgrid=False, showspikes=True, spikecolor="#475569", spikethickness=1, spikedash="dot")
    figv.update_yaxes(side="right", gridcolor="rgba(30,45,69,0.6)", tickprefix=SYM.strip() if len(SYM.strip()) <= 3 else "", tickformat=",.0f",
                      showspikes=True, spikecolor="#475569", spikethickness=1, spikedash="dot")
    st.plotly_chart(figv, use_container_width=True, config={"displaylogo": False})

    c1, c2 = st.columns([2, 3])
    with c1:
        st.slider("Rendimento annuo atteso (%)", -60.0, 100.0, mu_v, 0.5, key=mu_key)
    with c2:
        _note(f"Il valore iniziale è la <b>View NEXUS</b> ({mu_v:+.1f}%). Spostalo per applicare la tua view: pannello, grafico "
              f"e probabilità si aggiornano. Riferimento teorico CAPM: {res['mu_capm'] * 100:+.1f}% (beta {res['beta']:.2f}). "
              "La View NEXUS è un'opinione motivata, non una previsione verificata dal backtest.")

    # ── COME SI FORMA LA VIEW ──
    with st.expander("🧠 Come si forma la View NEXUS"):
        rows = [{"Componente": c[0], "Rendimento atteso 12m": f"{c[1] * 100:+.1f}%",
                 "Peso": f"{c[2] / view['w_total'] * 100:.0f}%", "Dettaglio": c[3]} for c in view["components"]]
        st.markdown(_table_html(pd.DataFrame(rows)), unsafe_allow_html=True)
        _note("La View NEXUS è la media pesata delle componenti. La <b>convinzione</b> è alta quando le componenti puntano nella "
              "stessa direzione e sono vicine tra loro, bassa quando si contraddicono. Il Laboratorio ha mostrato che nessun segnale "
              "di direzione supera i test statistici sugli orizzonti brevi: usa la view come opinione ragionata, non come certezza.")

    # ── CARD ──
    cols = st.columns(3)
    for col, (cal, _) in zip(cols, RH):
        hz = HZ.get(cal)
        if not hz:
            col.info(f"{cal}g: dati insufficienti")
            continue
        m, q = ADJ[cal]
        lo, hi = q[0.8]
        ev, std = hz["evals"]["harx"][0.8], hz["evals"]["std"][0.8]
        diff = (ev["width"] / std["width"] - 1) * 100 if std["width"] > 0 else 0
        cc = "#7C9BFF" if abs(ev["cov"] - 80) <= 5 else "#E3A857"
        p_up = (1 - _cdf_pct(hz, m, 0)) * 100
        earn = "<br>⚠️ Trimestrale dentro l'orizzonte: range allargato" if hz["earn_in"] else ""
        col.markdown(f"""
        <div class="nexus-card" style="border-color:#00D4FF55;">
            <div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;letter-spacing:1px;">{cal} giorni · {hz['date'].strftime('%d/%m/%Y')}</div>
            <div style="font-size:0.72rem;color:#94A3B8;margin-top:10px;">Range all'80% di probabilità</div>
            <div style="font-size:1.4rem;font-weight:700;color:#6384FF;font-family:'JetBrains Mono',monospace;">{SYM}{lo:,.2f} – {SYM}{hi:,.2f}</div>
            <div style="font-size:0.8rem;color:#E2E8F0;margin-bottom:10px;">{(lo / spot - 1) * 100:+.1f}% / {(hi / spot - 1) * 100:+.1f}%</div>
            <div style="font-size:0.74rem;color:#94A3B8;line-height:1.8;">
                Probabilità di chiudere sopra oggi: <b style="color:#E2E8F0;">{p_up:.0f}%</b><br>
                Volatilità prevista: {hz['vol_ann']:.1f}% annua · {hz['source']}<br>
                <span style="color:{cc};">Copertura reale nel backtest: <b>{ev['cov']:.0f}%</b> (obiettivo 80%)</span><br>
                <span style="color:{'#7C9BFF' if diff < 0 else '#E3A857'};">{('Più stretto del ' + format(-diff, '.0f') + '%') if diff < 0 else ('Più largo del ' + format(diff, '.0f') + '%')} rispetto al metodo standard</span>{earn}
            </div>
        </div>""", unsafe_allow_html=True)

    # ── CONO ──
    hs = [(cal, HZ[cal]) for cal, _ in RH if cal in HZ]
    fut = res["future"]
    steps = [0] + [hz["h"] for _, hz in hs]
    k_all = np.arange(0, max(steps) + 1)
    xd = [str(res["last"].date())] + [str(d.date()) for d in fut[:max(steps)]]
    sq = np.sqrt(np.array(steps, float))
    fig = go.Figure()
    hist = res["hist"]
    fig.add_trace(go.Scatter(x=[str(d.date()) for d in hist.index], y=hist.values, name="Prezzo storico",
                             line=dict(color="#E2E8F0", width=2)))
    for L, col_ in [(0.95, "rgba(99,132,255,0.07)"), (0.8, "rgba(99,132,255,0.15)"), (0.5, "rgba(99,132,255,0.28)")]:
        lo_pts = [0.0] + [np.log(ADJ[cal][1][L][0] / spot) for cal, _ in hs]
        hi_pts = [0.0] + [np.log(ADJ[cal][1][L][1] / spot) for cal, _ in hs]
        lo_i, hi_i = np.interp(np.sqrt(k_all), sq, lo_pts), np.interp(np.sqrt(k_all), sq, hi_pts)
        fig.add_trace(go.Scatter(x=xd, y=spot * np.exp(hi_i), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xd, y=spot * np.exp(lo_i), line=dict(width=0), fill="tonexty",
                                 fillcolor=col_, name=f"Range {int(L * 100)}%"))
    med_pts = [0.0] + [ADJ[cal][0] + _eq(HZ[cal]["z"], 0.5) * HZ[cal]["sigma"] for cal, _ in hs]
    fig.add_trace(go.Scatter(x=xd, y=spot * np.exp(np.interp(np.sqrt(k_all), sq, med_pts)), name="Mediana",
                             line=dict(color="#6384FF", width=1.5, dash="dash")))
    for cal, hz in hs:
        x0 = str(hz["date"].date())
        fig.add_shape(type="line", x0=x0, x1=x0, yref="paper", y0=0, y1=1, line=dict(color="#475569", dash="dot"))
        fig.add_annotation(x=x0, yref="paper", y=1, text=f"{cal}g", showarrow=False, yshift=8, font=dict(color="#94A3B8", size=11))
    if res["next_earn"] is not None and res["next_earn"] <= fut[max(steps) - 1]:
        xe = str(res["next_earn"].date())
        fig.add_shape(type="line", x0=xe, x1=xe, yref="paper", y0=0, y1=1, line=dict(color="#E3A857", dash="dash"))
        fig.add_annotation(x=xe, yref="paper", y=0.02, text="Trimestrale", showarrow=False, font=dict(color="#E3A857", size=10))
    fig.update_layout(**LAYOUT, height=460, title=dict(text=f"{ticker} — Cono di probabilità", x=0.01, xanchor="left", y=0.97,
                                                     font=dict(size=15, color="#E2E8F0")))
    fig.update_layout(margin=dict(l=10, r=10, t=72, b=56))
    fig.update_yaxes(title=f"Prezzo ({SYM.strip()})")
    st.plotly_chart(fig, use_container_width=True)
    try:
        from modules.nexus_formule import card_cono
        _h = HZ.get(30) or HZ[hs[0][0]]
        _c = 30 if 30 in ADJ else hs[0][0]
        card_cono(ticker, _h.get("vol_ann"), ADJ[_c][1][0.8][0], ADJ[_c][1][0.8][1], spot)
    except Exception:
        pass
    try:
        _lv = {}
        for L in (0.5, 0.8, 0.95):
            _lv[(1 - L) / 2] = [0.0] + [np.log(ADJ[cal][1][L][0] / spot) for cal, _ in hs]
            _lv[(1 + L) / 2] = [0.0] + [np.log(ADJ[cal][1][L][1] / spot) for cal, _ in hs]
        _lv[0.5] = med_pts
        _prob_surface(ticker, spot, sq, _lv, res["future"], max(steps), SYM)
    except Exception as _e:
        st.caption(f"Superficie di probabilità non disponibile: {_e}")

    # ── DISTRIBUZIONE A FASCE: tabella fissa + grafico affiancato ──
    st.markdown("##### 📊 Probabilità per fascia di variazione")
    edges = [-60, -45, -30, -20, -15, -10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10, 15, 20, 30, 45, 60]
    bounds = [-np.inf] + edges + [np.inf]
    pairs = list(zip(bounds[:-1], bounds[1:]))
    f = lambda v: f"{v:+g}%"
    lab = lambda a, b: f"sotto {f(b)}" if a == -np.inf else f"oltre {f(a)}" if b == np.inf else f"{f(a)} / {f(b)}"
    table = {cal: [max(_cdf_pct(HZ[cal], ADJ[cal][0], b) - _cdf_pct(HZ[cal], ADJ[cal][0], a), 0) * 100 for a, b in pairs]
             for cal in HZ}
    rows, keep = [], []
    for i, (a, b) in enumerate(pairs):
        if max(table[c][i] for c in table) < 0.5:
            continue
        keep.append(i)
        row = {"Variazione": lab(a, b),
               "Prezzo": (f"< {SYM}{spot * (1 + b / 100):,.0f}" if a == -np.inf else
                          f"> {SYM}{spot * (1 + a / 100):,.0f}" if b == np.inf else
                          f"{SYM}{spot * (1 + a / 100):,.0f} – {SYM}{spot * (1 + b / 100):,.0f}")}
        for c in table:
            v = table[c][i]
            row[f"{c}g"] = "<1%" if v < 1 else f"{v:.0f}%"
        rows.append(row)
    left, right = st.columns([5, 4])
    with left:
        st.markdown(_table_html(pd.DataFrame(rows)), unsafe_allow_html=True)
    with right:
        cal_b = st.radio("Orizzonte del grafico", list(table), index=min(1, len(table) - 1), horizontal=True,
                         format_func=lambda c: f"{c} giorni", key="dist_h")
        pv = table[cal_b]
        figb = go.Figure(go.Bar(
            y=[lab(*pairs[i]) for i in keep], x=[pv[i] for i in keep], orientation="h",
            marker_color=["#8C96A8" if pairs[i][1] <= 0 else "#7C9BFF" for i in keep],
            text=[f"{pv[i]:.0f}%" if pv[i] >= 1 else "<1%" for i in keep], textposition="outside"))
        figb.update_layout(**LAYOUT, height=max(360, 34 * len(keep)), showlegend=False,
                           title=f"Distribuzione a {cal_b} giorni")
        figb.update_xaxes(title="Probabilità (%)")
        st.plotly_chart(figb, use_container_width=True)
    ups = " · ".join(f"<b>{c}g {sum(p for p, (a, _) in zip(table[c], pairs) if a >= 0):.0f}%</b>" for c in table)
    _note(f"Probabilità di trovarsi in ciascuna fascia a fine periodo; ogni colonna somma a 100%. Probabilità totale sopra il prezzo di oggi: {ups}. "
          "Le fasce vicine a zero sono larghe 2,5 punti, quelle lontane fino a 15: una fascia esterna può avere probabilità simile a una interna solo perché è più ampia.")

    # ── SCAGLIONI ──
    st.markdown("##### 🪜 Scaglioni di probabilità")
    rows = []
    for L in LEVELS:
        row = {"Probabilità": f"{int(L * 100)}%"}
        for c in HZ:
            lo, hi = ADJ[c][1][L]
            row[f"{c} giorni"] = f"{SYM}{lo:,.2f} – {SYM}{hi:,.2f} ({(lo / spot - 1) * 100:+.1f}% / {(hi / spot - 1) * 100:+.1f}%)"
        rows.append(row)
    st.markdown(_table_html(pd.DataFrame(rows)), unsafe_allow_html=True)
    _note("Range che contiene il prezzo con quella probabilità a fine periodo. Più alta la probabilità, più largo il range.")

    # ── BACKTEST ──
    st.markdown("##### ✅ Prova sui dati storici")
    cal_sel = st.radio("Orizzonte", list(HZ), index=min(1, len(HZ) - 1), horizontal=True,
                       format_func=lambda c: f"{c} giorni", key="rng_h")
    hz = HZ[cal_sel]
    rows = []
    for mk in ["std", "ewma", "har", "harx"]:
        e = hz["evals"][mk]
        rows.append({"Modello": hz["names"][mk], "Copertura 50%": f"{e[0.5]['cov']:.0f}%",
                     "Copertura 80%": f"{e[0.8]['cov']:.0f}%", "Copertura 90%": f"{e[0.9]['cov']:.0f}%",
                     "Ampiezza range 80%": f"{e[0.8]['width']:.1f}%",
                     "Miglioramento vs standard": "—" if mk == "std" else f"{e[0.8]['gain']:+.1f}%"})
    st.markdown(_table_html(pd.DataFrame(rows)), unsafe_allow_html=True)
    _note(f"{hz['n_tests']} previsioni settimanali fatte usando solo i dati disponibili in quel momento. Copertura vicina al valore "
          "nominale = affidabile; ampiezza più bassa = più preciso. Il backtest verifica l'ampiezza dei range (modello senza "
          "opzioni e con rendimento atteso neutro): la direzione non è verificabile, come ha mostrato il Laboratorio.")

    with st.expander("🔬 Dettagli del modello"):
        iv = res.get("iv") or {}
        hz_ = HZ.get(30) or next(iter(HZ.values()))
        labm = {"costante": "Costante", "d": "Varianza ultimo giorno", "w": "Varianza ultima settimana",
                "m": "Varianza ultimo mese", "q": "Varianza ultimo trimestre", "vix": "VIX", "earn": "Trimestrale nell'orizzonte"}
        st.markdown(_table_html(pd.DataFrame([{"Componente (30g)": labm.get(k, k), "Coefficiente": f"{v:+.3f}"}
                                              for k, v in hz_["coef"].items()])), unsafe_allow_html=True)
        st.markdown(f"""
- **Varianza giornaliera**: gap notturno + Garman-Klass (1980) su massimo, minimo, apertura e chiusura
- **HAR-X** (Corsi 2009): componenti a 1, 5, 22 e 66 giorni{", VIX" if res['has_vix'] else ""}, trimestrale nell'orizzonte ({res['n_earn']} trimestrali storiche)
- **Opzioni**: {"volatilità implicita combinata al 50% (" + ", ".join(f"{c}g {v*100:.0f}%" for c, v in iv.items()) + ")" if iv else "non disponibili per questo titolo"}
- **Forma della distribuzione**: quantili empirici dei rendimenti standardizzati del titolo (code grasse e asimmetria reali)
- **Rendimento atteso**: CAPM (beta {res['beta']:.2f}) o valore impostato dall'utente; il trend storico non viene estrapolato
- **Adaptive Conformal Inference** (Gibbs & Candès 2021) per mantenere la copertura dichiarata
""")
