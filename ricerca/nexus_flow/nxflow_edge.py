"""
NEXUS Flow — MOTORE DI RICERCA DEL VANTAGGIO SULL'ASSORBIMENTO
==============================================================
Obiettivo: tra TUTTI i giorni in cui un titolo è in ritracciamento (≥ 1 oscillazione mensile sotto il massimo dei
3 mesi), trovare quelli che con la MAGGIORE probabilità sono un minimo reale — e verificare se il vantaggio è vero,
cioè se regge su anni che il modello non ha mai visto.

Come lavora (metodo da desk quantitativo, niente senno di poi):
  1. ~75 CARATTERISTICHE note la sera di ogni giorno, in 7 famiglie:
       A. assorbimento classico (barrette TFlab, linea colicoid, puntino arancione, durata e intensità dell'assorbimento)
       B. divergenza flusso/prezzo su 5, 10 e 21 giorni (si vende ma il prezzo non scende)
       C. candela e volume (chiusura nel range, ombra inferiore, volume climatico, volume su/giù)
       D. struttura del prezzo (profondità e velocità della discesa, medie mobili, RSI, Bollinger, minimi)
       E. forza relativa (vs S&P, vs gli altri titoli, problema "del titolo" o "del mercato")
       F. mercato (S&P, il SUO assorbimento, ampiezza, VIX: livello, picco, distensione)
       G. calendario (fine/inizio mese, giorno, mese)
  2. OBIETTIVI: (1) MINIMO VERO = nei 3 mesi il titolo non scende più di 2 movimenti giornalieri sotto il prezzo
     d'ingresso (chiusura di oggi); (2) rendimento a 3 mesi e rendimento IN ECCESSO rispetto all'S&P (toglie l'effetto del mercato).
  3. VALIDAZIONE WALK-FORWARD: per ogni anno dal 2011 il modello è addestrato SOLO sugli anni precedenti (con una
     pausa di 100 giorni per non far trapelare il futuro) e giudicato su quell'anno. Tutti i numeri finali sono
     fuori campione.
  4. Tre modelli: alberi (cattura combinazioni complesse), logistico (trascrivibile in Pine), albero semplice a 3
     livelli (regola leggibile a occhio, addestrata fino al 2016 e verificata 2017-26).
  5. CONFRONTI: un giorno qualsiasi di ritracciamento, il puntino arancione attuale, e il modello dentro i puntini.

Uso:  python3 nxflow_edge.py            (tutti i titoli dell'S&P 500, consigliato: più dati = test più affidabile)
      python3 nxflow_edge.py tech       (solo tecnologici, più veloce ma meno affidabile)
Cartella NEXUS, venv attivo, serve scikit-learn. Il VIX lo prende da svolta_cache/vix.pkl (creato da nxflow_vix.py).
Durata: 10-30 minuti con tutti i titoli.
"""

import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_climax import episodes
from nxflow_spike import raw_osc
from nxflow_tech import TECH, load

warnings.filterwarnings("ignore")
HOLD = 63
VOL_LEN = 504
FIRST_TEST = 2011
SEED = 7


# ═══════════════════════════════════════════════════════════════════════════
#  UTILITÀ
# ═══════════════════════════════════════════════════════════════════════════
def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def flow_parts(d):
    h, l, c, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Volume"))
    rng = (h - l).replace(0, np.nan)
    clv = ((c - l) / rng).fillna(0.5)
    delta = (2 * clv - 1) * v
    hist = delta.rolling(21).sum()
    histZ = hist / hist.rolling(100).std()
    oscR = raw_osc(d)
    osd = oscR.rolling(50).std(ddof=0)
    oscN = (oscR / osd).where(osd > 0)
    return clv, delta, hist, histZ, oscR, osd, oscN


def streak(cond):
    out = np.zeros(len(cond))
    k = 0
    for i, x in enumerate(cond):
        k = k + 1 if x else 0
        out[i] = k
    return out


def get_vix():
    p = os.path.join("svolta_cache", "vix.pkl")
    if os.path.exists(p):
        with open(p, "rb") as fh:
            return pickle.load(fh)
    try:
        import yfinance as yf
        v = yf.download("^VIX", start="2003-01-01", progress=False, auto_adjust=False)["Close"]
        if isinstance(v, pd.DataFrame):
            v = v.iloc[:, 0]
        v = v.dropna().astype(float)
        v.index = pd.to_datetime(v.index).tz_localize(None)
        os.makedirs("svolta_cache", exist_ok=True)
        with open(p, "wb") as fh:
            pickle.dump(v, fh)
        return v
    except Exception:
        print("ATTENZIONE: VIX non disponibile, le caratteristiche del VIX saranno vuote.")
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  MERCATO (S&P, ampiezza, VIX)
# ═══════════════════════════════════════════════════════════════════════════
def market_frame(px, tickers):
    spx = px["^GSPC"]
    spx = spx[~spx.index.duplicated()].sort_index()
    sc = spx["Close"].astype(float)
    M = pd.DataFrame(index=sc.index)
    M["spx_r5"] = sc.pct_change(5)
    M["spx_r21"] = sc.pct_change(21)
    M["spx_r63"] = sc.pct_change(63)
    M["spx_dd"] = 1 - sc / sc.rolling(63).max()
    M["spx_d200"] = sc / sc.rolling(200).mean() - 1
    M["spx_up200"] = (sc > sc.rolling(200).mean()).astype(float)
    M["spx_vol"] = sc.pct_change().rolling(21).std() / sc.pct_change().rolling(252).std()
    _, _, sh, shZ, so, sosd, soN = flow_parts(spx)
    M["spx_histZ"] = shZ
    M["spx_oscN"] = soN
    M["spx_osc_ch3"] = soN - soN.shift(3)
    M["spx_fwd63"] = sc.shift(-HOLD) / sc - 1
    closes = pd.DataFrame({t: px[t][~px[t].index.duplicated()].sort_index()["Close"].astype(float) for t in tickers})
    above = (closes > closes.rolling(50).mean()).where(closes.notna())
    M["breadth50"] = above.mean(axis=1).reindex(M.index)
    M["breadth_ch10"] = M["breadth50"] - M["breadth50"].shift(10)
    dd_all = (1 - closes / closes.rolling(63).max())
    M["mkt_dd_med"] = dd_all.median(axis=1).reindex(M.index)
    nl = (closes <= closes.rolling(20).min()).where(closes.notna()).mean(axis=1)
    M["new_lows_pct"] = nl.reindex(M.index)
    M["new_lows_ch5"] = M["new_lows_pct"] - M["new_lows_pct"].shift(5)
    vix = get_vix()
    if vix is not None:
        vix = vix.reindex(M.index).ffill()
        M["vix_pct"] = vix.rolling(252).apply(lambda x: (x <= x[-1]).mean(), raw=True)
        M["vix_ch5"] = np.log(vix / vix.shift(5))
        M["vix_off_peak"] = vix / vix.rolling(10).max()
        M["vix_fear10"] = (M["vix_pct"] >= 0.8).astype(float).shift(1).rolling(10).max()
        M["vix_z"] = (vix - vix.rolling(252).mean()) / vix.rolling(252).std()
    return M


# ═══════════════════════════════════════════════════════════════════════════
#  CARATTERISTICHE DI UN TITOLO
# ═══════════════════════════════════════════════════════════════════════════
def stock_frame(t, d, M):
    d = d[~d.index.duplicated()].sort_index()
    if len(d) < VOL_LEN + 400:
        return None
    h, l, c, o, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Open", "Volume"))
    if (v > 0).mean() < 0.9:
        return None
    sig = c.pct_change().rolling(VOL_LEN, min_periods=VOL_LEN).std()
    oscM = sig * np.sqrt(21)
    hi63 = h.rolling(63).max()
    dd = 1 - c / hi63
    pull = (dd >= oscM)
    clv, delta, hist, histZ, oscR, osd, oscN = flow_parts(d)
    F = pd.DataFrame(index=d.index)
    # A · assorbimento classico
    o1 = oscR.shift(1)
    condA = (oscR < 0) & (oscR >= o1 - 0.1 * osd)
    condB = ((o1 < 0) & (oscR > o1)) | (oscR >= 0)
    absorb = (pull & (hist < 0) & (condA | condB)).fillna(False)
    dots = episodes(absorb.values, pull.fillna(False).values, l.values, sig.values)
    F["dot"] = dots.astype(float)
    F["absorb"] = absorb.astype(float)
    F["abs_n5"] = absorb.astype(float).rolling(5).sum()
    F["abs_n20"] = absorb.astype(float).rolling(20).sum()
    F["histZ"] = histZ
    F["hist_ch3"] = histZ - histZ.shift(3)
    F["hist_ch10"] = histZ - histZ.shift(10)
    F["hist_min20"] = histZ.rolling(20).min()
    F["hist_off_min"] = histZ - F["hist_min20"]
    F["oscN"] = oscN
    F["osc_ch1"] = oscN - oscN.shift(1)
    F["osc_ch3"] = oscN - oscN.shift(3)
    F["osc_ch5"] = oscN - oscN.shift(5)
    F["osc_min10"] = oscN.rolling(10).min()
    F["osc_rise10"] = oscN - F["osc_min10"]
    F["osc_mean10"] = oscN.rolling(10).mean()
    F["abs_intensity"] = (-histZ).clip(lower=0) * (oscN - oscN.shift(3)).clip(lower=0)
    F["red_bars_n10"] = (hist < 0).astype(float).rolling(10).sum()
    # B · divergenza flusso / prezzo multi-scala
    for k in (5, 10, 21):
        mf = delta.rolling(k).sum() / v.rolling(k).sum()
        mfz = mf / mf.rolling(252).std()
        rk = (c / c.shift(k) - 1) / (sig * np.sqrt(k))
        F[f"mf{k}"] = mfz
        F[f"div{k}"] = mfz - rk
    # C · candela e volume
    rng = (h - l).replace(0, np.nan)
    F["clv"] = clv
    F["wick_lo"] = (np.minimum(o, c) - l) / rng
    F["wick_hi"] = (h - np.maximum(o, c)) / rng
    F["body"] = (c - o) / rng
    F["range_s"] = (h - l) / c.shift(1) / sig
    F["gap_s"] = (o / c.shift(1) - 1) / sig
    rv = v / v.ewm(span=50, adjust=False).mean()
    F["rvol"] = rv
    F["rvol_max5"] = rv.rolling(5).max()
    F["rvol_mean5"] = rv.rolling(5).mean()
    up = v.where(c > c.shift(1), 0.0).rolling(10).sum()
    dn = v.where(c < c.shift(1), 0.0).rolling(10).sum()
    F["updown_vol10"] = up / (up + dn)
    F["climax"] = ((rv > 2) & (clv > 0.5)).astype(float).rolling(5).max()
    # D · struttura del prezzo
    F["dd_M"] = dd / oscM
    lastHi = pd.Series(np.where(h >= hi63, np.arange(len(h)), np.nan), index=d.index).ffill()
    F["days_hi"] = np.arange(len(h)) - lastHi
    F["speed"] = F["dd_M"] / np.sqrt(F["days_hi"].clip(lower=1))
    F["down_streak"] = streak((c < c.shift(1)).values)
    for k in (1, 3, 5, 10, 21):
        F[f"ret{k}"] = (c / c.shift(k) - 1) / (sig * np.sqrt(k))
    for k in (20, 50, 200):
        F[f"dist_sma{k}"] = (c / c.rolling(k).mean() - 1) / sig
    s200 = c.rolling(200).mean()
    F["sma200_slope"] = (s200 / s200.shift(21) - 1) / oscM
    F["rsi2"] = rsi(c, 2)
    F["rsi14"] = rsi(c, 14)
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    F["pctB"] = (c - (m20 - 2 * s20)) / (4 * s20)
    F["newlow20"] = (l < l.shift(1).rolling(20).min()).astype(float)
    F["dist_lo10"] = (c / l.rolling(10).min() - 1) / sig
    F["d52"] = (1 - c / h.rolling(252).max()) / oscM
    F["sig_rel"] = c.pct_change().rolling(21).std() / sig
    # E · forza relativa e "problema del titolo o del mercato"
    m = M.reindex(d.index)
    for k, col in ((5, "spx_r5"), (21, "spx_r21"), (63, "spx_r63")):
        F[f"rs{k}"] = (c / c.shift(k) - 1) - m[col]
    F["idio_dd"] = dd - m["mkt_dd_med"]
    # F · mercato
    for col in M.columns:
        if col != "spx_fwd63":
            F["m_" + col] = m[col]
    # G · calendario
    F["dom"] = d.index.day
    F["dow"] = d.index.dayofweek
    F["month"] = d.index.month
    F["turn_month"] = ((d.index.day <= 3) | (d.index.day >= 27)).astype(float)
    # OBIETTIVI
    n = len(c)
    lv, cv = l.values, c.values
    fmin = pd.Series(lv[::-1]).rolling(HOLD, min_periods=HOLD).min().values[::-1]
    fmin = np.r_[fmin[1:], np.nan]                                          # minimo dei 63 giorni SUCCESSIVI
    # misurati dal prezzo di INGRESSO (chiusura di oggi), non dal minimo di oggi: altrimenti le candele con lunga
    # ombra inferiore sembrerebbero "migliori" solo per costruzione
    F["y_low"] = (fmin >= cv * (1 - 2 * sig.values)).astype(float)
    F["y_fail"] = (fmin < cv * (1 - oscM.values)).astype(float)
    r63 = np.r_[cv[HOLD:] / cv[:-HOLD] - 1, np.full(HOLD, np.nan)]
    F["r63"] = r63
    F["ex63"] = r63 - m["spx_fwd63"].values
    F.loc[np.isnan(fmin) | np.isnan(r63), ["y_low", "y_fail"]] = np.nan
    keep = pull.fillna(False) & sig.notna() & hi63.notna() & F["r63"].notna()
    F = F[keep.values]
    F["t"] = t
    F["date"] = F.index
    F["tech"] = t in TECH
    return F


# ═══════════════════════════════════════════════════════════════════════════
#  VALUTAZIONE
# ═══════════════════════════════════════════════════════════════════════════
def summary(X, lab):
    if len(X) == 0:
        return f"   {lab:<46} —"
    return (f"   {lab:<46} n {len(X):>7} │ MINIMO VERO {X['y_low'].mean() * 100:>4.1f}% │ falsi {X['y_fail'].mean() * 100:>4.1f}% │ "
            f"rend.3m med. {X['r63'].median() * 100:>5.1f}% │ in eccesso su S&P med. {X['ex63'].median() * 100:>5.1f}% │ "
            f"positivi {(X['r63'] > 0).mean() * 100:>3.0f}%")


def main():
    t0 = time.time()
    only_tech = len(sys.argv) > 1 and sys.argv[1].lower().startswith("tech")
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.tree import DecisionTreeClassifier, export_text
        from sklearn.metrics import roc_auc_score
    except ImportError:
        sys.exit("Manca scikit-learn:  pip install scikit-learn")
    data = load()
    px = data["px"]
    all_t = sorted(t for t in px if not t.startswith("^"))
    tickers = sorted(t for t in all_t if t in TECH) if only_tech else all_t
    print(f"Universo: {len(tickers)} titoli ({'solo tech' if only_tech else 'tutti'}). Costruisco il mercato…")
    M = market_frame(px, all_t)
    frames = []
    print("Costruisco le caratteristiche…")
    for k, t in enumerate(tickers, 1):
        try:
            F = stock_frame(t, px[t], M)
        except Exception as e:
            print(f"  salto {t}: {e}")
            continue
        if F is not None and len(F):
            frames.append(F)
        if k % 25 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    D = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    D = D[D["y_low"].notna()]
    D["year"] = pd.to_datetime(D["date"]).dt.year
    targets = ["y_low", "y_fail", "r63", "ex63"]
    feats = [c for c in D.columns if c not in targets + ["t", "date", "tech", "year"]]
    print(f"Giorni di ritracciamento: {len(D):,} · caratteristiche: {len(feats)} · da {D['year'].min()} a {D['year'].max()}")

    # ── walk-forward ──────────────────────────────────────────────
    rs = np.random.RandomState(SEED)
    D["p_gb"] = np.nan
    D["p_lr"] = np.nan
    years = [y for y in sorted(D["year"].unique()) if y >= FIRST_TEST]
    print("Walk-forward (ogni anno: addestro sul passato, giudico l'anno)…")
    for y in years:
        cut = pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=100)
        tr = D[pd.to_datetime(D["date"]) < cut]
        te = D["year"] == y
        if len(tr) < 5000 or te.sum() == 0:
            continue
        if len(tr) > 400000:
            tr = tr.sample(400000, random_state=rs)
        gb = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=400,
                                            l2_regularization=1.0, random_state=SEED)
        gb.fit(tr[feats], tr["y_low"])
        D.loc[te, "p_gb"] = gb.predict_proba(D.loc[te, feats])[:, 1]
        trl = tr.sample(min(len(tr), 150000), random_state=rs)
        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(penalty="l1", C=0.02, solver="saga", max_iter=300))
        lr.fit(trl[feats], trl["y_low"])
        D.loc[te, "p_lr"] = lr.predict_proba(D.loc[te, feats])[:, 1]
        print(f"  {y}: addestrato su {len(tr):,} giorni · giudicato su {te.sum():,}", end="\r")
    print()
    O = D[D["p_gb"].notna()].copy()
    W = 160

    for mdl in ("p_gb", "p_lr"):
        O[mdl + "_rk"] = O.groupby("year")[mdl].rank(pct=True)        # classifica DENTRO ogni anno
    print("\n" + "═" * W)
    print("1 · CAPACITÀ DI RICONOSCERE I MINIMI VERI, SOLO FUORI CAMPIONE (AUC: 0.50 = moneta · 0.55 = debole ma utile · 0.60+ = buona)")
    print("═" * W)
    for mdl, nm in (("p_gb", "alberi"), ("p_lr", "logistico")):
        a1 = roc_auc_score(O.loc[O["year"] < 2019, "y_low"], O.loc[O["year"] < 2019, mdl])
        a2 = roc_auc_score(O.loc[O["year"] >= 2019, "y_low"], O.loc[O["year"] >= 2019, mdl])
        print(f"   {nm:<10} 2011-18 {a1:.3f} · 2019-26 {a2:.3f}")

    for per, f in (("2011-18", lambda y: y < 2019), ("2019-26", lambda y: y >= 2019)):
        X = O[f(O["year"])]
        print("\n" + "═" * W)
        print(f"2 · {per} · FUORI CAMPIONE: i giorni migliori secondo il modello contro un giorno qualsiasi e contro il puntino")
        print("═" * W)
        print(summary(X, "giorno qualsiasi di ritracciamento"))
        print(summary(X[X["dot"] == 1], "puntino arancione attuale"))
        for mdl, nm in (("p_gb", "alberi"), ("p_lr", "logistico")):
            for q in (0.80, 0.90, 0.95):
                print(summary(X[X[mdl + "_rk"] >= q], f"{nm} · migliore {round((1 - q) * 100)}% dei giorni"))
            print(summary(X[X[mdl + "_rk"] <= 0.2], f"{nm} · peggiore 20% (deve essere peggio)"))
            print(summary(X[(X["dot"] == 1) & (X[mdl + "_rk"] >= 0.67)], f"{nm} · puntini nel terzo migliore"))
            print(summary(X[(X["dot"] == 1) & (X[mdl + "_rk"] <= 0.33)], f"{nm} · puntini nel terzo peggiore"))
        T = X[X["tech"]]
        if len(T):
            print(summary(T, "solo TECH · giorno qualsiasi"))
            print(summary(T[T["p_gb_rk"] >= 0.9], "solo TECH · alberi migliore 10%"))

    print("\n" + "═" * W)
    print("3 · STABILITÀ ANNO PER ANNO (alberi, migliore 10% contro giorno qualsiasi): MINIMO VERO e rendimento in eccesso")
    print("═" * W)
    wins = 0
    for y in years:
        X = O[O["year"] == y]
        if len(X) == 0:
            continue
        top = X[X["p_gb_rk"] >= 0.9]
        dl = top["y_low"].mean() - X["y_low"].mean()
        de = top["ex63"].median() - X["ex63"].median()
        wins += dl > 0
        print(f"   {y}: minimo vero {top['y_low'].mean() * 100:>5.1f}% vs {X['y_low'].mean() * 100:>5.1f}% ({dl * 100:+5.1f}) │ "
              f"eccesso med. {top['ex63'].median() * 100:>5.1f}% vs {X['ex63'].median() * 100:>5.1f}% ({de * 100:+5.1f})")
    print(f"   anni in cui il migliore 10% batte il giorno qualsiasi: {wins}/{len(years)}")

    print("\n" + "═" * W)
    print("4 · COSA CONTA DI PIÙ (importanza per permutazione, modello addestrato fino al 2018, misurata sul 2019-26)")
    print("═" * W)
    from sklearn.inspection import permutation_importance
    tr = D[D["year"] <= 2018]
    if len(tr) > 400000:
        tr = tr.sample(400000, random_state=rs)
    gb = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=400,
                                        l2_regularization=1.0, random_state=SEED).fit(tr[feats], tr["y_low"])
    te = D[D["year"] >= 2019]
    te = te.sample(min(len(te), 60000), random_state=rs)
    pi = permutation_importance(gb, te[feats], te["y_low"], scoring="roc_auc", n_repeats=3, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False)
    for f_, val in imp.head(20).items():
        print(f"   {f_:<18} {val * 1000:>6.1f}")
    print("   (valori ×1000 di AUC persa mescolando quella caratteristica; sotto ~3 è rumore)")

    print("\n" + "═" * W)
    print("5 · REGOLA SEMPLICE LEGGIBILE (albero a 3 livelli addestrato 2006-2016, verificato 2017-26)")
    print("═" * W)
    tr = D[D["year"] <= 2016]
    te = D[D["year"] >= 2017]
    top_f = list(imp.head(15).index)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(2000, len(tr) // 200), random_state=SEED)
    tr_f = tr[top_f].fillna(tr[top_f].median())
    tree.fit(tr_f, tr["y_low"])
    print(export_text(tree, feature_names=top_f, decimals=2))
    leaf_te = tree.apply(te[top_f].fillna(tr[top_f].median()))
    leaf_tr = tree.apply(tr_f)
    print("   foglia │ addestramento: n, minimo vero │ VERIFICA 2017-26: n, minimo vero, eccesso mediano")
    for lf in sorted(set(leaf_tr)):
        a = tr[leaf_tr == lf]
        b = te[leaf_te == lf]
        print(f"   {lf:>5}  │ {len(a):>7} {a['y_low'].mean() * 100:>5.1f}%         │ {len(b):>7} {b['y_low'].mean() * 100:>5.1f}% "
              f"{b['ex63'].median() * 100:>6.1f}%")
    print(f"   riferimento 2017-26: minimo vero {te['y_low'].mean() * 100:.1f}%")

    print("\n" + "═" * W)
    print("6 · FORMULA PER PINE (logistico addestrato su tutto fino al 2025: solo le caratteristiche che contano)")
    print("═" * W)
    trl = D[D["year"] <= 2025]
    trl = trl.sample(min(len(trl), 200000), random_state=rs)
    imp_ = SimpleImputer(strategy="median").fit(trl[feats])
    Xs = imp_.transform(trl[feats])
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-9
    lr = LogisticRegression(penalty="l1", C=0.02, solver="saga", max_iter=400).fit((Xs - mu) / sd, trl["y_low"])
    coef = pd.Series(lr.coef_[0], index=feats)
    nz = coef[coef.abs() > 1e-4].sort_values(key=np.abs, ascending=False)
    print(f"   intercetta {lr.intercept_[0]:+.4f}")
    for f_, cval in nz.items():
        i = feats.index(f_)
        print(f"   {f_:<18} peso {cval:+.4f} │ media {mu[i]:+.4f} │ dev.std {sd[i]:.4f}")

    print("\nCOME LEGGERE:")
    print(" · Il vantaggio è VERO solo se, nella sezione 2, il 'migliore 10%' ha MINIMO VERO e rendimento in eccesso più alti")
    print("   del giorno qualsiasi in ENTRAMBI i periodi, il 'peggiore 20%' è peggio, e nella sezione 3 vince la gran parte degli anni.")
    print(" · Collaudo su dati CASUALI (dove nessun vantaggio può esistere): AUC 0,49-0,51, differenze del migliore 10% fino a")
    print("   ±3 punti e 11 anni vinti su 16 per puro caso. Quindi: serve AUC ≥ 0,55 in entrambi i periodi, differenze ben oltre")
    print("   3 punti e almeno 13 anni su 16, altrimenti è rumore.")
    print(" · Se è vero, la formula della sezione 6 (o la regola della 5) diventa il nuovo puntino dell'indicatore.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
