"""
NEXUS Flow · MOTORE DI SCOPERTA DEI MINIMI (fase 2)
=====================================================
Domanda: esistono configurazioni di candele, volumi, livelli, oscillatori, volatilità e paura di mercato che, NOTE
ALLA CHIUSURA DI OGGI, rendono più probabile che oggi (o questa settimana / questo mese) sia il minimo vicino?

Tre livelli, tutti decisi prima di vedere i risultati:
  A · IPOTESI PRE-REGISTRATE (12), ognuna con una ragione: sweep dei minimi mensili e settimanali con richiusura sopra,
      presa di liquidità giornaliera con volume, RSI2 in trend, fine panico VIX, climax di volume, ampiezza in
      capitolazione, ombra lunga sui minimi, divergenza del volume, calo del titolo contro calo del mercato, fine mese…
  B · SCREENING SISTEMATICO di ~70 ingredienti (dieci famiglie): per ognuno il 10% dei giorni più estremi contro la base.
      Con 70 prove qualcosa sembra buono per caso: si applica il controllo dei falsi positivi di Benjamini-Hochberg e
      un ingrediente è tenuto solo se REPLICA con lo stesso segno nel periodo di validazione.
  C · MODELLO COMBINATO: regressione logistica con penalità, allenata SOLO sul periodo di sviluppo e SOLO con gli
      ingredienti sopravvissuti; giudicata sulla validazione.

Regole contro il senno di poi:
  · periodi: SVILUPPO 2007-2014 · VALIDAZIONE 2015-2018 · SIGILLATO 2019-oggi + S&P 400 + Europa (non usati qui)
  · base di confronto = giorni dello stesso tipo (titolo in ritracciamento, stessa scala, stesso periodo)
  · errori standard raggruppati per SETTIMANA: 300 titoli che rimbalzano lo stesso giorno sono UN evento, non 300
  · etichette guardano il futuro, ingredienti mai

Etichette (cosa vuol dire "minimo"):
  GIORNALIERO   nessun minimo più basso nei 42 giorni successivi (2 mesi)        + discesa massima dopo l'entrata
  SETTIMANALE   nessun minimo più basso nelle 13 settimane successive (3 mesi)
  MENSILE       nessun minimo più basso nei 6 mesi successivi · mese successivo verde

Uso:  python ricerca/nxflow2/nxflow_scoperta.py      (usa i prezzi già scaricati in ricerca/nexus_flow/svolta_cache)
"""
import os, sys, glob, json, math, pickle, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CACHES = [os.path.join(HERE, "..", "nexus_flow", "svolta_cache"), os.path.join(HERE, "..", "..", "svolta_cache"), os.path.join(HERE, "cache")]
DEV = ("2007-01-01", "2014-12-31")
VAL = ("2015-01-01", "2018-12-31")
SEAL = "2019-01-01"
PULL_K = 1.0          # ritracciamento: almeno 1 oscillazione mensile sotto il massimo dei 3 mesi
HZ = {"D": 42, "W": 13, "M": 6}
COST = 0.001


# ═══════════════════════════════ DATI ═══════════════════════════════
def load_universe(test=None):
    if test is not None:
        return test
    for c in CACHES:
        files = sorted(glob.glob(os.path.join(c, "prezzi_*.pkl")), key=os.path.getmtime)
        if files:
            print(f"Uso i prezzi già scaricati: {os.path.abspath(files[-1])}")
            with open(files[-1], "rb") as fh:
                d = pickle.load(fh)
            return d["px"] if isinstance(d, dict) and "px" in d else d
    sys.exit("Non trovo i prezzi (prezzi_*.pkl). Controlla la cartella ricerca/nexus_flow/svolta_cache.")


def resample(d, tf):
    if tf == "D":
        return d
    o = d.resample("W-FRI" if tf == "W" else "ME").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    return o.dropna(subset=["Close"])


def rsi(c, n):
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


# ═══════════════════════════════ INGREDIENTI ═══════════════════════════════
def stock_features(d, tf, mkt):
    """Tutti calcolati con dati noti alla chiusura della barra. Scale adattate a D/W/M."""
    s = {"D": 1, "W": 5, "M": 21}[tf]
    n = lambda x: max(2, int(round(x / s)))
    o, h, l, c, v = d["Open"], d["High"], d["Low"], d["Close"], d["Volume"].replace(0, np.nan)
    F = pd.DataFrame(index=d.index)
    lr = np.log(c).diff()
    sd = lr.rolling(n(504), min_periods=n(252)).std()
    sig_m = sd * math.sqrt(21 / s)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(n(20) if tf == "D" else 10, min_periods=3).mean()
    rng = (h - l).replace(0, np.nan)
    peak = h.rolling(n(63) if tf != "M" else 6, min_periods=1).max()
    F["dd_sig"] = (np.log(c) - np.log(peak)) / sig_m
    # 1 · candela
    F["c_ombra_inf"] = (np.minimum(o, c) - l) / rng
    F["c_ombra_sup"] = (h - np.maximum(o, c)) / rng
    F["c_corpo"] = (c - o) / rng
    F["c_chiusura_pos"] = (c - l) / rng
    F["c_ampiezza_atr"] = rng / atr.shift()
    F["c_gap_sig"] = (np.log(o) - np.log(c.shift())) / sd
    # 2 · livelli e prese di liquidità (sweep: buca il minimo delle N barre prima e richiude sopra)
    for N in ([5, 20, 63, 252] if tf == "D" else [1, 3, 6, 12] if tf == "M" else [1, 4, 13, 52]):
        prev = l.shift(1).rolling(N, min_periods=1).min()
        F[f"l_sweep_{N}"] = ((l < prev) & (c > prev)).astype(float)
        F[f"l_dist_min_{N}"] = (np.log(c) - np.log(prev)) / sd
    F["l_minimo_52s"] = (np.log(c) - np.log(l.rolling(n(252), min_periods=n(126)).min())) / sig_m
    mag = 10 ** np.floor(np.log10(c.clip(lower=1e-6)))
    step = np.where(c / mag >= 5, mag, mag / 2)
    F["l_numero_tondo"] = np.minimum((c % step) / c, (step - c % step) / c) * 100
    # 3 · volume e flusso stimato
    lv = np.log(v)
    F["v_z20"] = (lv - lv.rolling(20 if tf != "M" else 12, min_periods=5).mean()) / lv.rolling(20 if tf != "M" else 12, min_periods=5).std()
    F["v_climax5"] = (v.rolling(n(5) if tf == "D" else 2).max() / v.rolling(n(50) if tf == "D" else 12, min_periods=5).mean())
    F["v_secco"] = v.rolling(n(5) if tf == "D" else 2).mean() / v.rolling(n(50) if tf == "D" else 12, min_periods=5).mean()
    delta = v * (2 * (c - l) / rng - 1)
    cvd = delta.rolling(n(21) if tf != "M" else 3, min_periods=2).sum()
    F["v_cvd21"] = cvd / v.rolling(n(21) if tf != "M" else 3, min_periods=2).sum()
    F["v_assorbimento"] = ((F["v_z20"] > 1) & (F["c_ampiezza_atr"] < 0.8)).astype(float)
    obv = (np.sign(c.diff()) * v).cumsum()
    W = n(20) if tf != "M" else 6
    F["v_div_obv"] = ((l <= l.rolling(W).min()) & (obv > obv.rolling(W).min() + 1e-9)).astype(float)
    F["v_div_cvd"] = ((l <= l.rolling(W).min()) & (cvd > cvd.rolling(W).min() + 1e-9)).astype(float)
    # 4 · oscillatori
    F["o_rsi2"], F["o_rsi14"] = rsi(c, 2), rsi(c, 14)
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    F["o_stoc14"] = (c - lo14) / (hi14 - lo14).replace(0, np.nan)
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    F["o_bollinger_b"] = (c - (m20 - 2 * s20)) / (4 * s20).replace(0, np.nan)
    F["o_giu_consecutivi"] = (c < c.shift()).astype(int).groupby((c >= c.shift()).cumsum()).cumsum()
    for k in ([1, 5, 21] if tf == "D" else [1, 2, 4] if tf == "W" else [1, 3]):
        F[f"o_rend_{k}_sig"] = (np.log(c) - np.log(c.shift(k))) / (sd * math.sqrt(k))
    # 5 · medie mobili
    for L in ([20, 50, 200] if tf == "D" else [10, 20, 40] if tf == "W" else [6, 10, 20]):
        ma = c.rolling(L, min_periods=L).mean()
        F[f"m_dist_ma{L}_atr"] = (c - ma) / atr
    ma_long = c.rolling({"D": 200, "W": 40, "M": 10}[tf]).mean()
    F["m_trend_lungo"] = ((c > ma_long) & (ma_long > ma_long.shift(n(21) if tf != "M" else 2))).astype(float)
    F["m_pend_ma_lunga"] = (ma_long / ma_long.shift(n(21) if tf != "M" else 2) - 1) / sig_m
    # 6 · volatilità e forma del calo
    F["x_atr5_50"] = tr.rolling(n(5) if tf == "D" else 2).mean() / tr.rolling(n(50) if tf == "D" else 12, min_periods=5).mean()
    F["x_vol10_60"] = lr.rolling(n(10) if tf == "D" else 4).std() / lr.rolling(n(60) if tf == "D" else 12, min_periods=6).std()
    days_since = c.groupby((h >= peak).cumsum()).cumcount()
    F["x_barre_dal_max"] = days_since
    F["x_velocita_calo"] = F["dd_sig"] / (days_since + 1)
    # 7 · rispetto al mercato
    if mkt is not None:
        mc = mkt["spx"].reindex(d.index, method="ffill")
        mr = np.log(mc).diff()
        k = n(21) if tf != "M" else 3
        beta = lr.rolling(n(252) if tf != "M" else 24, min_periods=20).cov(mr) / mr.rolling(n(252) if tf != "M" else 24, min_periods=20).var()
        F["r_calo_idiosincratico"] = ((np.log(c) - np.log(c.shift(k))) - beta * (np.log(mc) - np.log(mc.shift(k)))) / (sd * math.sqrt(k))
        F["r_beta"] = beta
    # 8 · calendario
    if tf == "D":
        F["k_giorno_sett"] = d.index.dayofweek
        mo = pd.Series(d.index.month, index=d.index)
        nxt = mo.shift(-1)       # noto in anticipo: il calendario di borsa è pubblico
        F["k_fine_mese"] = ((mo != nxt) | (mo != mo.shift(1)) | (mo != mo.shift(2))).astype(float)
    if tf != "D":
        F["k_mese"] = d.index.month
    F["_low"], F["_close"], F["_sig_m"], F["_high"] = l, c, sig_m, h
    return F


def market_features(px, tf):
    spx = px.get("^GSPC")
    vix = px.get("^VIX")
    if spx is None:
        return None
    S = resample(spx, tf)
    out = pd.DataFrame(index=S.index)
    s = {"D": 1, "W": 5, "M": 21}[tf]
    out["spx"] = S["Close"]
    out["mk_spx_dd"] = S["Close"] / S["High"].rolling(max(2, 63 // s)).max() - 1
    out["mk_spx_sopra_ma200"] = (S["Close"] > S["Close"].rolling({"D": 200, "W": 40, "M": 10}[tf]).mean()).astype(float)
    out["mk_spx_rend5"] = S["Close"].pct_change(max(1, 5 // s))
    if vix is not None:
        V = resample(vix, tf)["Close"].reindex(S.index, method="ffill")
        win = {"D": 252, "W": 52, "M": 12}[tf]
        out["mk_vix_pct"] = V.rolling(win, min_periods=win // 2).rank(pct=True)
        out["mk_vix_dal_picco"] = V / V.rolling(max(2, 5 // s)).max() - 1
        out["mk_vix_rend5"] = V.pct_change(max(1, 5 // s))
        out["mk_vix_sopra_ma20"] = V / V.rolling(max(3, 20 // s)).mean() - 1
    return out


def labels(F, tf):
    h = HZ[tf]
    l, c, sm = F["_low"], F["_close"], F["_sig_m"]
    fut_min = l[::-1].rolling(h, min_periods=h).min()[::-1].shift(-1)
    # "vicino al minimo": il prezzo d'ENTRATA (chiusura di oggi) sta entro 0,5 oscillazioni mensili dal minimo futuro.
    # Misurato dalla chiusura e non dal minimo della candela: con il minimo della candela un mercato puramente casuale
    # crea correlazioni false con la forma della candela stessa (verificato sui dati simulati).
    F["y_minimo"] = ((np.log(c) - np.log(fut_min)) / sm <= 0.5).astype(float).where(fut_min.notna() & sm.notna())
    F["y_mae"] = ((fut_min / (c * (1 + COST)) - 1) / sm).clip(lower=-6)
    k = {"D": 21, "W": 4, "M": 1}[tf]
    F["y_rend"] = c.shift(-k) / (c * (1 + COST)) - 1
    if tf == "M":
        F["y_mese_verde"] = (c.shift(-1) > c).astype(float).where(c.shift(-1).notna())
    return F


def build_panel(px, tf):
    """Costruisce titolo per titolo e tiene solo i giorni in ritracciamento (risparmia memoria sul Mac)."""
    mkt = market_features(px, tf)
    frames, above_sum, low_sum, cnt = [], None, None, None
    names = [t for t in px if not t.startswith("^")]
    ma = {"D": 50, "W": 10, "M": 3}[tf]
    nl = "l_dist_min_20" if tf == "D" else ("l_dist_min_4" if tf == "W" else "l_dist_min_3")
    for i, t in enumerate(names):
        d = px[t]
        if d is None or len(d) < 600:
            continue
        d = resample(d[["Open", "High", "Low", "Close", "Volume"]].dropna(), tf)
        F = labels(stock_features(d, tf, mkt), tf)
        # 9 · ampiezza del mercato, dall'universo stesso (solo titoli oggi presenti)
        valid = F["_close"].rolling(ma, min_periods=ma).mean()
        ab = (F["_close"] > valid).astype(float).where(valid.notna())
        lo = (F[nl] < 0).astype(float).where(F[nl].notna())
        one = ab.notna().astype(float)
        above_sum = ab.fillna(0) if above_sum is None else above_sum.add(ab.fillna(0), fill_value=0)
        low_sum = lo.fillna(0) if low_sum is None else low_sum.add(lo.fillna(0), fill_value=0)
        cnt = one if cnt is None else cnt.add(one, fill_value=0)
        F = F[F["dd_sig"] <= -PULL_K]
        num = F.select_dtypes("number").columns
        F[num] = F[num].astype("float32")
        F["_sym"] = t
        frames.append(F)
        if i % 50 == 0:
            print(f"  {tf}: {i}/{len(names)} titoli", end="\r")
    P = pd.concat(frames)
    if mkt is not None:
        P = P.join(mkt.drop(columns=["spx"]), how="left")
    br = pd.DataFrame({"mk_ampiezza_ma": above_sum / cnt.where(cnt >= 20), "mk_quota_nuovi_minimi": low_sum / cnt.where(cnt >= 20)})
    br["mk_ampiezza_spinta"] = br["mk_ampiezza_ma"] - br["mk_ampiezza_ma"].shift({"D": 5, "W": 1, "M": 1}[tf])
    P = P.join(br, how="left")
    return P[P.index.notna()]


# ═══════════════════════════════ STATISTICA ═══════════════════════════════
def clustered_diff(sel, base, col):
    """Differenza media tra selezionati e base, con errore raggruppato per settimana."""
    a = sel[col].dropna()
    b = base[col].dropna()
    if len(a) < 30:
        return np.nan, np.nan, len(a)
    wk = lambda x: x.index.to_period("W")
    ga = a.groupby(wk(a)).mean()
    gb = b.groupby(wk(b)).mean().reindex(ga.index)
    dd = (ga - gb).dropna()
    if len(dd) < 15:
        return np.nan, np.nan, len(a)
    t = dd.mean() / (dd.std(ddof=1) / math.sqrt(len(dd))) if dd.std(ddof=1) > 0 else np.nan
    return a.mean() - b.mean(), t, len(a)


def bh(pvals, q=0.05):
    p = np.array([1.0 if (x is None or np.isnan(x)) else x for x in pvals])
    o = np.argsort(p)
    m = len(p)
    thr = q * (np.arange(1, m + 1)) / m
    passed = np.zeros(m, bool)
    k = np.where(p[o] <= thr)[0]
    if len(k):
        passed[o[:k.max() + 1]] = True
    return passed


def p_from_t(t):
    if t is None or np.isnan(t):
        return np.nan
    return math.erfc(abs(t) / math.sqrt(2))


def period(P, span):
    return P[(P.index >= span[0]) & (P.index <= span[1])]


HYP = {
    "D": [
        ("H1 presa di liquidità sui minimi di 20 giorni, chiusura nella metà alta", lambda P: (P.l_sweep_20 == 1) & (P.c_chiusura_pos > 0.5)),
        ("H2 come H1 + volume sopra la norma", lambda P: (P.l_sweep_20 == 1) & (P.c_chiusura_pos > 0.5) & (P.v_z20 > 1)),
        ("H3 presa di liquidità sul minimo dei 3 mesi (63 g)", lambda P: (P.l_sweep_63 == 1)),
        ("H4 RSI2 sotto 5 con trend lungo positivo (Connors)", lambda P: (P.o_rsi2 < 5) & (P.m_trend_lungo == 1)),
        ("H5 fine panico: VIX alto e −10% dal picco, chiusura sopra metà candela", lambda P: (P.mk_vix_pct > 0.8) & (P.mk_vix_dal_picco <= -0.10) & (P.c_chiusura_pos > 0.5)),
        ("H6 climax di volume negli ultimi 5 giorni + chiusura alta", lambda P: (P.v_climax5 > 2.5) & (P.c_chiusura_pos > 0.6)),
        ("H7 ampiezza in capitolazione: <15% dei titoli sopra la media 50", lambda P: (P.mk_ampiezza_ma < 0.15)),
        ("H8 ombra inferiore > 60% della candela su minimo di 20 giorni", lambda P: (P.c_ombra_inf > 0.6) & (P.l_dist_min_20 < 0.5)),
        ("H9 divergenza del flusso: nuovo minimo ma CVD più alto", lambda P: (P.v_div_cvd == 1)),
        ("H10 calo dovuto al mercato, non al titolo", lambda P: (P.r_calo_idiosincratico.abs() < 0.5) & (P.mk_spx_dd < -0.05)),
        ("H11 ultimi 2 / primi 3 giorni del mese", lambda P: (P.k_fine_mese == 1)),
        ("H12 assorbimento: volume alto e candela stretta", lambda P: (P.v_assorbimento == 1)),
    ],
    "W": [
        ("H1W presa di liquidità sul minimo della settimana prima, richiusura sopra", lambda P: (P.l_sweep_1 == 1)),
        ("H2W presa di liquidità sul minimo di 13 settimane", lambda P: (P.l_sweep_13 == 1)),
        ("H3W ombra inferiore > 50% su minimo di 13 settimane", lambda P: (P.c_ombra_inf > 0.5) & (P.l_dist_min_13 < 0.5)),
        ("H4W volume settimanale > 1,5σ e chiusura alta", lambda P: (P.v_z20 > 1.5) & (P.c_chiusura_pos > 0.6)),
    ],
    "M": [
        ("H1M presa di liquidità sul minimo del mese prima, richiusura sopra (caso AVGO)", lambda P: (P.l_sweep_1 == 1)),
        ("H2M come H1M + chiusura nella metà alta del mese", lambda P: (P.l_sweep_1 == 1) & (P.c_chiusura_pos > 0.5)),
        ("H3M presa di liquidità sul minimo dei 3 mesi", lambda P: (P.l_sweep_3 == 1)),
        ("H4M martello mensile: ombra inferiore > 50% vicino al minimo dei 12 mesi", lambda P: (P.c_ombra_inf > 0.5) & (P.l_dist_min_12 < 1)),
    ],
}


def test_hyp(P, tf):
    rows = []
    for name, rule in HYP[tf]:
        for lab, span in (("SVIL", DEV), ("VALID", VAL)):
            Q = period(P, span)
            try:
                m = rule(Q).fillna(False)
            except Exception as e:
                rows.append((name, lab, 0, None, None, None, None, None, None))
                continue
            sel = Q[m]
            out = [name, lab, len(sel)]
            for col in ("y_minimo", "y_mae", "y_rend") + (("y_mese_verde",) if tf == "M" else ()):
                dm, t, _ = clustered_diff(sel, Q, col)
                out += [sel[col].mean() if len(sel) else np.nan, dm, t]
            rows.append(tuple(out))
    return rows


def screen(P, tf):
    feats = [c for c in P.columns if c[:2] in ("c_", "l_", "v_", "o_", "m_", "x_", "r_", "k_") or c.startswith("mk_")]
    res = []
    dev, val = period(P, DEV), period(P, VAL)
    for f in feats:
        x = dev[f]
        if x.nunique() < 3:
            q_lo, q_hi = 0.5, 0.5
            sides = [("=1", dev[f] == 1, val[f] == 1)] if set(x.dropna().unique()) <= {0, 1} else []
        else:
            q_lo, q_hi = x.quantile(0.1), x.quantile(0.9)
            sides = [("basso 10%", dev[f] <= q_lo, val[f] <= q_lo), ("alto 10%", dev[f] >= q_hi, val[f] >= q_hi)]
        for side, md, mv in sides:
            dm, t, n = clustered_diff(dev[md.fillna(False)], dev, "y_minimo")
            dv, tv, nv = clustered_diff(val[mv.fillna(False)], val, "y_minimo")
            de, te, _ = clustered_diff(dev[md.fillna(False)], dev, "y_mae")
            res.append(dict(f=f, side=side, n=n, d_dev=dm, t_dev=t, p=p_from_t(t), d_val=dv, t_val=tv, d_mae=de, t_mae=te))
    R = pd.DataFrame(res)
    if R.empty:
        return R
    R["fdr"] = bh(R["p"].values)
    R["replica"] = R["fdr"] & (np.sign(R["d_dev"]) == np.sign(R["d_val"])) & (R["t_val"].abs() >= 2)
    return R.sort_values("t_dev", key=lambda s: -s.abs())


def logit_fit(X, y, lam=1.0, it=50):
    X = np.c_[np.ones(len(X)), X]
    w = np.zeros(X.shape[1])
    R = lam * np.eye(X.shape[1]); R[0, 0] = 0
    for _ in range(it):
        z = np.clip(X @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        W = p * (1 - p)
        g = X.T @ (y - p) - R @ w
        Hm = (X * W[:, None]).T @ X + R
        step = np.linalg.solve(Hm, g)
        w += step
        if np.abs(step).max() < 1e-6:
            break
    return w


def model(P, R, tf):
    keep = R[R["replica"]].drop_duplicates("f")["f"].tolist()
    if len(keep) < 2:
        return None, keep
    dev, val = period(P, DEV).dropna(subset=["y_minimo"]), period(P, VAL).dropna(subset=["y_minimo"])
    mu, sd = dev[keep].mean(), dev[keep].std().replace(0, 1)
    Xd = ((dev[keep] - mu) / sd).clip(-5, 5).fillna(0).values
    Xv = ((val[keep] - mu) / sd).clip(-5, 5).fillna(0).values
    if len(Xd) > 400_000:
        idx = np.random.default_rng(0).choice(len(Xd), 400_000, replace=False)
        w = logit_fit(Xd[idx], dev["y_minimo"].values[idx])
    else:
        w = logit_fit(Xd, dev["y_minimo"].values)
    pd_ = 1 / (1 + np.exp(-(np.c_[np.ones(len(Xd)), Xd] @ w)))
    pv = 1 / (1 + np.exp(-(np.c_[np.ones(len(Xv)), Xv] @ w)))
    thr = np.quantile(pd_, 0.9)
    out = {}
    for lab, Q, p in (("SVIL", dev, pd_), ("VALID", val, pv)):
        sel = Q[p >= thr]
        dm, t, n = clustered_diff(sel, Q, "y_minimo")
        de, te, _ = clustered_diff(sel, Q, "y_mae")
        dr, tr, _ = clustered_diff(sel, Q, "y_rend")
        # calibrazione per decili
        dec = pd.qcut(p, 10, labels=False, duplicates="drop")
        cal = pd.DataFrame({"p": p, "y": Q["y_minimo"].values, "d": dec}).groupby("d").mean()
        out[lab] = dict(n=n, base=Q["y_minimo"].mean(), sel=sel["y_minimo"].mean(), d=dm, t=t, d_mae=de, t_mae=te, d_rend=dr, t_rend=tr,
                        cal=[(round(a * 100), round(b * 100)) for a, b in zip(cal["p"], cal["y"])])
    out["pesi"] = {k: round(float(v), 3) for k, v in zip(["intercetta"] + keep, w)}
    return out, keep


# ═══════════════════════════════ RIEPILOGO ═══════════════════════════════
def pct(x, d=0):
    return "  —  " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def sg(x, d=1, p=True):
    return "  —  " if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x * 100:+.{d}f}" if p else f"{x:+.{d}f}")


def main(test=None):
    px = load_universe(test)
    print(f"Titoli: {len([t for t in px if not t.startswith('^')])} · mercato: {'sì' if '^GSPC' in px else 'NO'} · VIX: {'sì' if '^VIX' in px else 'NO'}")
    out = {}
    print("\n" + "═" * 118)
    print(" NEXUS FLOW · MOTORE DI SCOPERTA DEI MINIMI · riepilogo (incolla tutto questo testo in chat)")
    print("═" * 118)
    for tf in ("D", "W", "M"):
        P = build_panel(px, tf)
        P = P[P.index < SEAL]
        name = dict(D="GIORNALIERA", W="SETTIMANALE", M="MENSILE")[tf]
        b_dev, b_val = period(P, DEV)["y_minimo"].mean(), period(P, VAL)["y_minimo"].mean()
        print(f"\n■ SCALA {name} · osservazioni in ritracciamento: sviluppo {len(period(P, DEV)):,} · validazione {len(period(P, VAL)):,}".replace(",", "."))
        print(f"  BASE: probabilità che un giorno qualsiasi del ritracciamento sia il minimo dei {HZ[tf]} periodi dopo: svil {pct(b_dev, 1)} · valid {pct(b_val, 1)}")
        print(f"\n  A · IPOTESI PRE-REGISTRATE  (Δ = contro la base, t raggruppato per settimana)")
        print(f"  {'ipotesi':72s} {'set':5s} {'N':>7s} {'minimo':>7s} {'Δ':>6s} {'t':>5s} {'Δdisc.':>7s} {'t':>5s} {'Δrend':>6s} {'t':>5s}" + (f" {'verde':>6s} {'Δ':>6s} {'t':>5s}" if tf == "M" else ""))
        H = test_hyp(P, tf)
        hres = {}
        for r in H:
            if r[3] is None and r[2] == 0:
                print(f"  {r[0][:72]:72s} {r[1]:5s}   non calcolabile")
                continue
            line = f"  {r[0][:72]:72s} {r[1]:5s} {r[2]:7d} {pct(r[3]):>7s} {sg(r[4]):>6s} {sg(r[5], 1, False):>5s} {sg(r[7], 2, False):>7s} {sg(r[8], 1, False):>5s} {sg(r[10]):>6s} {sg(r[11], 1, False):>5s}"
            if tf == "M" and len(r) > 12:
                line += f" {pct(r[12]):>6s} {sg(r[13]):>6s} {sg(r[14], 1, False):>5s}"
            print(line)
            hres.setdefault(r[0], {})[r[1]] = r
        print("\n  esito ipotesi (passa se: più probabilità di minimo con t ≥ 2 in sviluppo E validazione, senza discesa successiva peggiore):")
        for k, v in hres.items():
            ok = all(x in v and v[x][5] is not None and not np.isnan(v[x][5]) and v[x][5] >= 2 and (v[x][7] is None or np.isnan(v[x][7]) or v[x][7] >= -0.05) for x in ("SVIL", "VALID"))
            print(f"    {'✔' if ok else '✘'} {k}")
        print(f"\n  B · SCREENING DI TUTTI GLI INGREDIENTI (falsi positivi controllati, replica in validazione richiesta) · i 20 più forti in sviluppo:")
        R = screen(P, tf)
        print(f"  {'ingrediente':30s} {'zona':10s} {'N svil':>8s} {'Δmin svil':>9s} {'t':>6s} {'Δmin valid':>10s} {'t':>6s} {'Δdisc.':>7s}  esito")
        for _, r in R.head(20).iterrows():
            es = "✔ REPLICA" if r["replica"] else ("solo sviluppo" if r["fdr"] else "caso")
            print(f"  {r['f'][:30]:30s} {r['side']:10s} {int(r['n']):8d} {sg(r['d_dev']):>9s} {sg(r['t_dev'], 1, False):>6s} {sg(r['d_val']):>10s} {sg(r['t_val'], 1, False):>6s} {sg(r['d_mae'], 2, False):>7s}  {es}")
        print(f"  ingredienti provati: {len(R)} · superano il controllo dei falsi positivi: {int(R['fdr'].sum())} · replicano in validazione: {int(R['replica'].sum())}")
        print(f"\n  C · MODELLO COMBINATO (solo ingredienti che replicano; allenato solo sullo sviluppo; scatta sul 10% di giorni più probabili)")
        M, keep = model(P, R, tf)
        if not M:
            print("    meno di 2 ingredienti sopravvissuti: nessun modello (ed è un risultato).")
        else:
            for lab in ("SVIL", "VALID"):
                m = M[lab]
                print(f"    {lab:5s} minimo {pct(m['sel'], 1)} contro base {pct(m['base'], 1)} · Δ {sg(m['d'])} (t {sg(m['t'], 1, False)}) · discesa dopo l'entrata {sg(m['d_mae'], 2, False)} (t {sg(m['t_mae'], 1, False)}) · rendimento {sg(m['d_rend'])} (t {sg(m['t_rend'], 1, False)})")
            print(f"    calibrazione validazione (probabilità prevista % → frequenza vera %): {M['VALID']['cal']}")
            print(f"    pesi: {M['pesi']}")
        out[tf] = dict(hyp=[list(map(lambda x: None if isinstance(x, float) and np.isnan(x) else x, r)) for r in H],
                       screen=R.head(40).to_dict("records") if len(R) else [], model=M)
    print("\nLegenda: minimo = quota di casi in cui quel giorno/settimana/mese è stato il minimo dell'orizzonte · Δdisc. = differenza nella discesa")
    print("successiva in oscillazioni mensili (positivo = scende MENO dopo l'entrata) · t raggruppato per settimana (≥2 buono, ≥3 severo)")
    print("Limite: l'universo sono i titoli oggi nell'S&P 500 (chi è uscito dall'indice manca): i livelli assoluti sono un po' ottimisti,")
    print("i confronti con la base molto meno. Periodo 2019-oggi, S&P 400 ed Europa: SIGILLATI per l'esame finale.")
    with open(os.path.join(HERE, "risultati_scoperta.json"), "w") as fh:
        json.dump(out, fh, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else (o.item() if hasattr(o, "item") else str(o)), indent=1)


if __name__ == "__main__":
    main()
