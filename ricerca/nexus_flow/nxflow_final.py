"""
NEXUS Flow — RICERCA DEFINITIVA: IL RIMBALZO FORTE E L'AVVISO DI DISCESA LUNGA
=============================================================================
L'obiettivo di Simone, misurato com'è davvero:
  · orizzonte 2 settimane – 2 mesi, titoli di qualsiasi settore, soprattutto in mercato rialzista
  · non serve il minimo esatto: serve entrare nella ZONA del minimo e prendere un RIMBALZO FORTE
    senza prima subire una discesa grossa
  · in più: capire IN ANTICIPO quando un ritracciamento rischia di diventare una discesa lunga/profonda

OBIETTIVI (per ogni giorno di ritracciamento, ingresso alla chiusura):
  MINIMO REALE        nei 2 mesi non scende più di 2 movimenti giornalieri sotto l'ingresso e nei 3 mesi sale di almeno
                       1,5 oscillazioni mensili (riparte davvero; si mostra anche se torna al massimo precedente)
  USCITE               5 regole a confronto: al massimo precedente con/senza stop, target +1,5 / +2,5 osc., tenere 2 mesi
  OPERAZIONE RIUSCITA  entro 42 giorni (2 mesi) il prezzo sale di 1,5 oscillazioni mensili del titolo PRIMA di scendere
                       di 1 oscillazione sotto l'ingresso (Walmart ≈ +8% prima di −5%; Nvidia ≈ +20% prima di −14%)
  DISCESA PROFONDA     entro 42 giorni scende di 2 oscillazioni sotto l'ingresso (il ritracciamento "lungo")
  e poi: guadagno massimo raggiungibile in 42 giorni, rendimento a 1 e 2 mesi, in eccesso sull'S&P, peggior 10%.

~110 CARATTERISTICHE con un senso economico (niente incroci di medie "a caso"):
  assorbimento (barrette, linea, puntino, durata, intensità, divergenza flusso/prezzo 5-10-21 gg)
  · Wyckoff: il volume si prosciuga nel calo? volume del calo vs volume della salita precedente
  · forma del calo: profondità e velocità in oscillazioni del titolo, giorni di discesa, il giorno peggiore, giorni dal massimo
  · momentum del titolo (12-1, 6-1, vicinanza al massimo dell'anno, regolarità del trend, forza vs S&P)
  · classifiche di momentum contro TUTTO l'S&P (queste le dà NEXUS, non TradingView)
  · ipervenduto di breve (RSI 2 e 14), candela (ombra, chiusura nel range, gap), volatilità recente vs abituale
  · mercato: S&P (trend, calo, il suo assorbimento), ampiezza, nuovi minimi, VIX (livello, picco, distensione)

METODO:
  · WALK-FORWARD: ogni anno dal 2011 i modelli imparano SOLO dal passato e vengono giudicati sull'anno nuovo
  · due modelli: COMPLETO (tutto) e SOLO-PINE (solo ciò che TradingView può calcolare su un titolo) → dice quanto
    del vantaggio si può mettere nell'indicatore
  · una FORMULA DISTILLATA per Pine (logistica, poche caratteristiche), anch'essa giudicata fuori campione
  · un modello di AVVISO per le discese profonde
  · tutti i risultati sono contati come SEGNALI (un segnale per ritracciamento), non giorni, e divisi per mercato
    rialzista / ribassista e per periodi 2011-18 e 2019-26
  · un controllo sul caso Walmart 2026 con i punteggi che il modello aveva QUEL giorno
Uso:  python3 nxflow_final.py   (cartella NEXUS, venv attivo, scikit-learn, VIX in svolta_cache/vix.pkl)
Durata: 40-80 minuti. Lascialo lavorare.
"""

import sys
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_climax import episodes
from nxflow_edge import flow_parts, get_vix, market_frame, rsi, streak
from nxflow_tech import TECH, load

warnings.filterwarnings("ignore")
VOL_LEN = 504
H = 42
UP, DN, DEEP = 1.5, 1.0, 2.0
FIRST_TEST = 2011
SEED = 11
TRAIN_MAX = 250000
NOT_PINE = {"rk_mom12", "rk_near52", "rk_combo", "m_breadth50", "m_breadth_ch10", "m_mkt_dd_med", "m_new_lows_pct",
            "m_new_lows_ch5", "idio_dd"}


# ═══════════════════════════════════════════════════════════════════════════
def stock_frame(t, d, M, RK):
    d = d[~d.index.duplicated()].sort_index()
    if len(d) < VOL_LEN + 400:
        return None
    h, l, c, o, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Open", "Volume"))
    if (v > 0).mean() < 0.9:
        return None
    n = len(c)
    sig = c.pct_change().rolling(VOL_LEN, min_periods=VOL_LEN).std()
    oscM = sig * np.sqrt(21)
    hi63 = h.rolling(63).max()
    dd = 1 - c / hi63
    pull = (dd >= oscM)
    clv, delta, hist, histZ, oscR, osd, oscN = flow_parts(d)
    m = M.reindex(d.index)
    F = pd.DataFrame(index=d.index)
    # ── assorbimento ──
    o1 = oscR.shift(1)
    absorb = (pull & (hist < 0) & (((oscR < 0) & (oscR >= o1 - 0.1 * osd)) | ((o1 < 0) & (oscR > o1)) | (oscR >= 0))).fillna(False)
    F["dot"] = episodes(absorb.values, pull.fillna(False).values, l.values, sig.values).astype(float)
    F["absorb"] = absorb.astype(float)
    F["abs_n5"] = absorb.astype(float).rolling(5).sum()
    F["abs_n20"] = absorb.astype(float).rolling(20).sum()
    F["histZ"] = histZ
    F["hist_ch3"] = histZ - histZ.shift(3)
    F["hist_ch10"] = histZ - histZ.shift(10)
    F["hist_off_min"] = histZ - histZ.rolling(20).min()
    F["oscN"] = oscN
    F["osc_ch1"] = oscN - oscN.shift(1)
    F["osc_ch3"] = oscN - oscN.shift(3)
    F["osc_ch5"] = oscN - oscN.shift(5)
    F["osc_min10"] = oscN.rolling(10).min()
    F["osc_rise10"] = oscN - F["osc_min10"]
    F["osc_mean10"] = oscN.rolling(10).mean()
    F["abs_intensity"] = (-histZ).clip(lower=0) * (oscN - oscN.shift(3)).clip(lower=0)
    F["red_bars_n10"] = (hist < 0).astype(float).rolling(10).sum()
    for k in (5, 10, 21):
        mf = delta.rolling(k).sum() / v.rolling(k).sum()
        mfz = mf / mf.rolling(252).std()
        F[f"mf{k}"] = mfz
        F[f"div{k}"] = mfz - (c / c.shift(k) - 1) / (sig * np.sqrt(k))
    # ── Wyckoff / volume ──
    rv = v / v.ewm(span=50, adjust=False).mean()
    F["rvol"] = rv
    F["rvol_max5"] = rv.rolling(5).max()
    F["vol_dry5"] = v.rolling(5).mean() / v.rolling(50).mean()
    F["vol_pull_vs_rally"] = v.rolling(10).mean() / v.shift(10).rolling(30).mean()
    up = v.where(c > c.shift(1), 0.0).rolling(10).sum()
    dn = v.where(c < c.shift(1), 0.0).rolling(10).sum()
    F["updown_vol10"] = up / (up + dn)
    F["climax"] = ((rv > 2) & (clv > 0.5)).astype(float).rolling(5).max()
    # ── candela ──
    rng = (h - l).replace(0, np.nan)
    F["clv"] = clv
    F["wick_lo"] = (np.minimum(o, c) - l) / rng
    F["body"] = (c - o) / rng
    F["range_s"] = (h - l) / c.shift(1) / sig
    F["gap_s"] = (o / c.shift(1) - 1) / sig
    # ── forma del calo ──
    F["dd_M"] = dd / oscM
    lastHi = pd.Series(np.where(h >= hi63, np.arange(n), np.nan), index=d.index).ffill()
    F["days_hi"] = np.arange(n) - lastHi
    F["speed"] = F["dd_M"] / np.sqrt(F["days_hi"].clip(lower=1))
    r1s = c.pct_change() / sig
    F["worst_day10"] = r1s.rolling(10).min()
    F["down_days10"] = (c < c.shift(1)).astype(float).rolling(10).sum()
    F["down_streak"] = streak((c < c.shift(1)).values)
    for k in (1, 3, 5, 10, 21):
        F[f"ret{k}"] = (c / c.shift(k) - 1) / (sig * np.sqrt(k))
    for k in (20, 50, 200):
        F[f"dist_sma{k}"] = (c / c.rolling(k).mean() - 1) / sig
    s200 = c.rolling(200).mean()
    F["sma200_slope"] = (s200 / s200.shift(21) - 1) / oscM
    F["rsi2"] = rsi(c, 2)
    F["rsi14"] = rsi(c, 14)
    F["newlow20"] = (l < l.shift(1).rolling(20).min()).astype(float)
    F["dist_lo10"] = (c / l.rolling(10).min() - 1) / sig
    F["sig_rel"] = c.pct_change().rolling(21).std() / sig
    # ── momentum del titolo (calcolabile in Pine) ──
    r12 = c.shift(21) / c.shift(252) - 1
    F["mom12"] = r12
    F["mom6"] = c.shift(21) / c.shift(126) - 1
    F["rs12"] = r12 - (m["spx_c"].shift(21) / m["spx_c"].shift(252) - 1)
    F["near52"] = c / h.rolling(252).max()
    F["smooth"] = (c.pct_change() > 0).rolling(252).mean()
    lc = np.log(c)
    tt = pd.Series(np.arange(n, dtype=float), index=d.index)
    F["trend_r"] = lc.rolling(126).corr(tt)
    for k, col in ((5, "spx_r5"), (21, "spx_r21"), (63, "spx_r63")):
        F[f"rs{k}"] = (c / c.shift(k) - 1) - m[col]
    # ── classifiche contro tutto l'S&P (NEXUS) ──
    for nm, R in RK.items():
        F["rk_" + nm] = R[t].reindex(d.index).values if t in R.columns else np.nan
    F["idio_dd"] = dd - m["mkt_dd_med"]
    # ── mercato ──
    for col in M.columns:
        if col not in ("spx_fwd21", "spx_fwd42", "spx_c", "spx_fwd63"):
            F["m_" + col] = m[col]
    F["month"] = d.index.month
    F["turn_month"] = ((d.index.day <= 3) | (d.index.day >= 27)).astype(float)
    # ── esiti ──
    cv, hv, lv = c.values, h.values, l.values
    ov, sv, ph = oscM.values, sig.values, hi63.values
    upL, dnL, dpL = cv * (1 + UP * ov), cv * (1 - DN * ov), cv * (1 - DEEP * ov)
    stopL, t15, t25 = cv * (1 - 1.5 * ov), cv * (1 + 1.5 * ov), cv * (1 + 2.5 * ov)
    inf = lambda: np.full(n, np.inf)
    fu, fd, f_ph, f_st, f_15, f_25 = inf(), inf(), inf(), inf(), inf(), inf()
    deep = np.zeros(n)
    hmax = np.full(n, -np.inf)
    lmin = np.full(n, np.inf)
    H2 = 63
    for k in range(1, H2 + 1):
        hk = np.r_[hv[k:], np.full(k, np.nan)]
        lk = np.r_[lv[k:], np.full(k, np.nan)]
        with np.errstate(invalid="ignore"):
            if k <= H:
                fu[np.isinf(fu) & (hk >= upL)] = k
                fd[np.isinf(fd) & (lk <= dnL)] = k
                deep = np.maximum(deep, (lk <= dpL).astype(float))
                hmax = np.fmax(hmax, hk)
                lmin = np.fmin(lmin, lk)
            f_ph[np.isinf(f_ph) & (hk >= ph)] = k
            f_st[np.isinf(f_st) & (lk <= stopL)] = k
            f_15[np.isinf(f_15) & (hk >= t15)] = k
            f_25[np.isinf(f_25) & (hk >= t25)] = k
    have = np.r_[np.ones(max(n - H, 0), bool), np.zeros(min(H, n), bool)]
    have63 = np.r_[np.ones(max(n - H2, 0), bool), np.zeros(min(H2, n), bool)]
    F["y_good"] = np.where(have, (fu < fd).astype(float), np.nan)
    F["y_deep"] = np.where(have, deep, np.nan)
    F["gain42"] = np.where(have, hmax / cv - 1, np.nan)
    # MINIMO REALE: nei 2 mesi non scende più di 2 movimenti giornalieri sotto l'ingresso E nei 3 mesi sale di almeno
    # 1,5 oscillazioni mensili (riparte davvero). Misurato in unità del titolo: NON dipende da quanto è già sceso
    # ("torna al massimo precedente" sarebbe più facile per i cali piccoli per pura geometria → vantaggio finto)
    F["y_min"] = np.where(have63, ((lmin >= cv * (1 - 2 * sv)) & np.isfinite(f_15)).astype(float), np.nan)
    F["back_hi"] = np.where(have63, np.isfinite(f_ph).astype(float), np.nan)
    c42 = np.r_[cv[42:], np.full(42, np.nan)]
    c63 = np.r_[cv[63:], np.full(63, np.nan)]

    def exit_rule(f_t, tgt, use_stop):
        fs = f_st if use_stop else np.full(n, np.inf)
        hit_t = np.isfinite(f_t) & (f_t < fs)
        hit_s = np.isfinite(fs) & ~hit_t
        ret = np.where(hit_t, tgt / cv - 1, np.where(hit_s, stopL / cv - 1, c63 / cv - 1))
        days = np.where(hit_t, f_t, np.where(hit_s, fs, 63))
        return np.where(have63, ret, np.nan), np.where(have63, days, np.nan)
    for nm, (ft, tg, us) in {"X1": (f_ph, ph, True), "X2": (f_15, t15, True), "X3": (f_25, t25, True),
                             "X4": (f_ph, ph, False)}.items():
        F["ret_" + nm], F["days_" + nm] = exit_rule(ft, tg, us)
    F["ret_X5"] = c42 / cv - 1
    F["days_X5"] = 42.0
    r21 = np.r_[cv[21:] / cv[:-21] - 1, np.full(21, np.nan)]
    r42 = np.r_[cv[42:] / cv[:-42] - 1, np.full(42, np.nan)]
    F["r21"] = r21
    F["r42"] = r42
    F["ex42"] = r42 - m["spx_fwd42"].values
    F["bi"] = np.arange(n)
    F["nh"] = np.cumsum((h >= hi63).fillna(False).values)
    keep = (pull.fillna(False) & sig.notna() & hi63.notna()).values
    F = F[keep]
    F["t"] = t
    F["date"] = F.index
    F["tech"] = t in TECH
    return F


def dedupe_df(X):
    """Un segnale per ritracciamento per titolo (21 barre o nuovo massimo dei 3 mesi)."""
    X = X.sort_values(["t", "bi"])
    keep = np.zeros(len(X), bool)
    tv, bv, nv = X["t"].values, X["bi"].values, X["nh"].values
    last_t, last_b, last_n = None, -10 ** 9, -1
    for i in range(len(X)):
        if tv[i] != last_t:
            last_t, last_b, last_n = tv[i], -10 ** 9, -1
        if bv[i] - last_b >= 21 or nv[i] > last_n:
            keep[i] = True
            last_b, last_n = bv[i], nv[i]
    return X[keep]


def line(X, lab):
    X = X[X["y_min"].notna()]
    if len(X) == 0:
        return f"   {lab:<50} —"
    return (f"   {lab:<50} n {len(X):>6} │ MINIMO REALE {X['y_min'].mean() * 100:>4.1f}% │ torna ai massimi {X['back_hi'].mean() * 100:>4.1f}% │ "
            f"forte senza batosta {X['y_good'].mean() * 100:>4.1f}% │ discesa profonda {X['y_deep'].mean() * 100:>4.1f}% │ "
            f"1M media {X['r21'].mean() * 100:>5.2f}% pos. {(X['r21'] > 0).mean() * 100:>3.0f}% peggior10% {X['r21'].quantile(0.1) * 100:>6.1f}% │ "
            f"2M eccesso {X['ex42'].mean() * 100:>+5.2f}%")


EXITS = {"X1": "uscita al massimo precedente, stop −1,5 osc.", "X2": "target +1,5 osc., stop −1,5 osc.",
         "X3": "target +2,5 osc., stop −1,5 osc.", "X4": "uscita al massimo precedente, senza stop",
         "X5": "tengo 2 mesi e vendo"}


def exit_lines(X, lab):
    X = X[X["ret_X1"].notna()]
    if len(X) == 0:
        return
    print(f"   {lab}  (n {len(X)})")
    for k, nm in EXITS.items():
        r, dys = X["ret_" + k], X["days_" + k]
        print(f"      {nm:<46} guadagno medio {r.mean() * 100:>+6.2f}% · mediano {r.median() * 100:>+6.2f}% · vincenti "
              f"{(r > 0).mean() * 100:>3.0f}% · peggior10% {r.quantile(0.1) * 100:>6.1f}% · giorni medi {dys.mean():>4.0f} · "
              f"al mese {r.mean() / max(dys.mean(), 1) * 21 * 100:>+5.2f}%")


def main():
    t0 = time.time()
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.inspection import permutation_importance
    except ImportError:
        sys.exit("Manca scikit-learn:  pip install scikit-learn")
    data = load()
    px = data["px"]
    tick = sorted(t for t in px if not t.startswith("^"))
    print(f"{len(tick)} titoli · mercato e classifiche…")
    M = market_frame(px, tick)
    spx = px["^GSPC"]
    spx = spx[~spx.index.duplicated()].sort_index()["Close"].astype(float)
    M["spx_c"] = spx
    M["spx_fwd42"] = spx.shift(-42) / spx - 1
    closes = pd.DataFrame({t: px[t][~px[t].index.duplicated()].sort_index()["Close"].astype(float) for t in tick}).reindex(spx.index)
    rk = lambda df: df.rank(axis=1, pct=True)
    r_m = rk(closes.shift(21) / closes.shift(252) - 1)
    r_n = rk(closes / closes.rolling(252).max())
    r_s = rk((closes.pct_change() > 0).rolling(252).mean())
    RK = {"mom12": r_m, "near52": r_n, "combo": rk((r_m + r_n + r_s) / 3)}
    frames = []
    print("Caratteristiche ed esiti titolo per titolo…")
    for k, t in enumerate(tick, 1):
        try:
            F = stock_frame(t, px[t], M, RK)
        except Exception as e:
            print(f"  salto {t}: {e}")
            continue
        if F is not None and len(F):
            num = F.select_dtypes(include=[np.number]).columns
            F[num] = F[num].astype(np.float32)
            frames.append(F)
        if k % 25 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()
    D = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    D["year"] = pd.to_datetime(D["date"]).dt.year
    D["bull"] = D["m_spx_up200"] > 0.5
    outs = ["y_good", "y_deep", "y_min", "back_hi", "gain42", "r21", "r42", "ex42"] + \
        [f"{a}_X{i}" for a in ("ret", "days") for i in range(1, 6)]
    meta = ["bi", "nh", "t", "date", "tech", "year", "bull"]
    feats = [c for c in D.columns if c not in outs + meta]
    pine = [f for f in feats if f not in NOT_PINE]
    print(f"Giorni di ritracciamento: {len(D):,} · caratteristiche {len(feats)} (calcolabili in Pine {len(pine)})")

    rs = np.random.RandomState(SEED)
    gbp = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=500, l2_regularization=1.0, random_state=SEED)
    for col in ("p_full", "p_pine", "p_lin", "p_good", "p_deep"):
        D[col] = np.nan
    years = [y for y in sorted(D["year"].unique()) if y >= FIRST_TEST]
    print("Walk-forward (ogni anno: imparo dal passato, giudico l'anno nuovo)…")
    for y in years:
        cut = pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=100)
        tr = D[(pd.to_datetime(D["date"]) < cut) & D["y_min"].notna()]
        te = (D["year"] == y).values
        if len(tr) < 20000:
            continue
        if len(tr) > TRAIN_MAX:
            tr = tr.sample(TRAIN_MAX, random_state=rs)
        D.loc[te, "p_full"] = HistGradientBoostingClassifier(**gbp).fit(tr[feats], tr["y_min"]).predict_proba(D.loc[te, feats])[:, 1]
        D.loc[te, "p_pine"] = HistGradientBoostingClassifier(**gbp).fit(tr[pine], tr["y_min"]).predict_proba(D.loc[te, pine])[:, 1]
        D.loc[te, "p_good"] = HistGradientBoostingClassifier(**gbp).fit(tr[pine], tr["y_good"]).predict_proba(D.loc[te, pine])[:, 1]
        D.loc[te, "p_deep"] = HistGradientBoostingClassifier(**gbp).fit(tr[pine], tr["y_deep"]).predict_proba(D.loc[te, pine])[:, 1]
        med = tr[pine].median()
        Xs = tr[pine].fillna(med)
        mu, sd = Xs.mean(), Xs.std() + 1e-9
        lr = LogisticRegression(C=0.05, max_iter=500).fit(((Xs - mu) / sd).clip(-5, 5), tr["y_min"])
        D.loc[te, "p_lin"] = lr.predict_proba(((D.loc[te, pine].fillna(med) - mu) / sd).clip(-5, 5))[:, 1]
        print(f"  {y} fatto ({(time.time() - t0) / 60:.0f} min)", end="\r")
    print()
    O = D[D["p_full"].notna()].copy()
    for col in ("p_full", "p_pine", "p_lin", "p_good", "p_deep"):
        O[col + "_rk"] = O.groupby("year")[col].rank(pct=True)
    W = 200

    print("\n" + "═" * W)
    print("1 · CAPACITÀ DI DISTINGUERE, FUORI CAMPIONE (AUC: 0,50 moneta · 0,55 utile · 0,60 buona · 0,65 forte)")
    print("═" * W)
    L = O[O["y_min"].notna()]
    for per, f in (("2011-18", L["year"] < 2019), ("2019-26", L["year"] >= 2019)):
        X = L[f]
        print(f"   {per}  MINIMO REALE: completo {roc_auc_score(X['y_min'], X['p_full']):.3f} · solo-Pine {roc_auc_score(X['y_min'], X['p_pine']):.3f}"
              f" · formula Pine {roc_auc_score(X['y_min'], X['p_lin']):.3f}  │ forte senza batosta: {roc_auc_score(X['y_good'], X['p_good']):.3f}"
              f"  │ discesa profonda (avviso): {roc_auc_score(X['y_deep'], X['p_deep']):.3f}")

    def groups(X):
        A = X[(X["rk_mom12"] >= 0.9) & (X["dot"] == 1)]
        B = X[(X["rk_combo"] >= 0.8) & (X["m_vix_pct"] < 0.9) & (X["rsi2"] < 5)]
        return [("ritracciamento qualsiasi (riferimento)", X), ("puntino arancione", X[X["dot"] == 1]),
                ("ricetta A (mom top10% + puntino)", A), ("ricetta B (forza top20% + VIX ok + RSI2<5)", B),
                ("MINIMO · completo migliore 10%", X[X["p_full_rk"] >= 0.9]),
                ("MINIMO · completo migliore 5%", X[X["p_full_rk"] >= 0.95]),
                ("MINIMO · solo-Pine migliore 10%", X[X["p_pine_rk"] >= 0.9]),
                ("MINIMO · FORMULA Pine migliore 10%", X[X["p_lin_rk"] >= 0.9]),
                ("MINIMO · FORMULA Pine migliore 5%", X[X["p_lin_rk"] >= 0.95]),
                ("MINIMO · FORMULA 10% + puntino", X[(X["p_lin_rk"] >= 0.9) & (X["dot"] == 1)]),
                ("MINIMO · FORMULA 10% senza rischio alto", X[(X["p_lin_rk"] >= 0.9) & (X["p_deep_rk"] < 0.8)]),
                ("FORTE SENZA BATOSTA · migliore 10%", X[X["p_good_rk"] >= 0.9]),
                ("AVVISO: 20% a più alto rischio discesa", X[X["p_deep_rk"] >= 0.8]),
                ("20% a più basso rischio discesa", X[X["p_deep_rk"] <= 0.2])]

    for per, f in (("2011-18", O["year"] < 2019), ("2019-26", O["year"] >= 2019)):
        for regime, rg in (("MERCATO RIALZISTA (S&P sopra la media 200)", O["bull"]), ("MERCATO RIBASSISTA", ~O["bull"])):
            X = O[f & rg]
            print("\n" + "═" * W)
            print(f"2 · {per} · {regime} · fuori campione · un segnale per ritracciamento")
            print("═" * W)
            G = [(nm, dedupe_df(Y)) for nm, Y in groups(X)]
            for nm, Y in G:
                print(line(Y, nm))
            if regime.startswith("MERCATO RIALZISTA"):
                print(f"\n   QUALE USCITA RENDE DI PIÙ (ingresso alla chiusura del segnale) · {per} rialzista")
                for nm, Y in G:
                    if nm.startswith(("ritracciamento", "puntino", "ricetta", "MINIMO · FORMULA Pine migliore 10%",
                                      "MINIMO · FORMULA 10% senza", "FORTE")):
                        exit_lines(Y, nm)

    print("\n" + "═" * W)
    print("3 · STABILITÀ ANNO PER ANNO (rialzista): FORMULA Pine migliore 10% contro riferimento")
    print("═" * W)
    wins = tot = 0
    for y in years:
        X = O[(O["year"] == y) & O["bull"] & O["y_min"].notna()]
        if len(X) < 200:
            continue
        a, b = dedupe_df(X[X["p_lin_rk"] >= 0.9]), dedupe_df(X)
        wd = dedupe_df(X[X["p_deep_rk"] >= 0.8])
        tot += 1
        wins += a["y_min"].mean() > b["y_min"].mean()
        print(f"   {y}: minimo reale {a['y_min'].mean() * 100:>5.1f}% vs {b['y_min'].mean() * 100:>5.1f}% │ 1M {a['r21'].mean() * 100:>+5.2f}% vs "
              f"{b['r21'].mean() * 100:>+5.2f}% │ avviso: discesa profonda {wd['y_deep'].mean() * 100:>5.1f}% vs {b['y_deep'].mean() * 100:>5.1f}%")
    print(f"   anni vinti dalla formula: {wins}/{tot}")

    print("\n" + "═" * W)
    print("4 · COSA CONTA DAVVERO PER IL MINIMO REALE (completo addestrato fino al 2018, misurato sul 2019-26 rialzista)")
    print("═" * W)
    tr = D[(D["year"] <= 2018) & D["y_min"].notna()]
    tr = tr.sample(min(len(tr), TRAIN_MAX), random_state=rs)
    g = HistGradientBoostingClassifier(**gbp).fit(tr[feats], tr["y_min"])
    te = D[(D["year"] >= 2019) & D["bull"] & D["y_min"].notna()]
    te = te.sample(min(len(te), 50000), random_state=rs)
    pi = permutation_importance(g, te[feats], te["y_min"], scoring="roc_auc", n_repeats=3, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False)
    for f_, val in imp.head(25).items():
        print(f"   {f_:<20} {val * 1000:>6.1f}{'   (solo NEXUS)' if f_ in NOT_PINE else ''}")
    grp = {"assorbimento": [f for f in feats if f.startswith(("dot", "absorb", "abs_", "hist", "osc", "red_bars", "mf", "div"))],
           "volume/Wyckoff": ["rvol", "rvol_max5", "vol_dry5", "vol_pull_vs_rally", "updown_vol10", "climax"],
           "forma del calo": ["dd_M", "days_hi", "speed", "worst_day10", "down_days10", "down_streak", "newlow20", "dist_lo10"],
           "momentum titolo": ["mom12", "mom6", "rs12", "near52", "smooth", "trend_r", "rk_mom12", "rk_near52", "rk_combo"],
           "mercato/VIX": [f for f in feats if f.startswith("m_")]}
    for gname, cols in grp.items():
        cols = [c for c in cols if c in imp.index]
        print(f"   famiglia {gname:<16} somma {imp[cols].clip(lower=0).sum() * 1000:>6.1f}")

    print("\n" + "═" * W)
    print("5 · FORMULE PER PINE (logistiche su tutto) · MINIMO REALE, FORTE SENZA BATOSTA, AVVISO DISCESA · e soglie")
    print("═" * W)
    tr = D[D["y_min"].notna()]
    tr = tr.sample(min(len(tr), 400000), random_state=rs)
    med = tr[pine].median()
    Xs = tr[pine].fillna(med)
    mu, sd = Xs.mean(), Xs.std() + 1e-9
    Z = ((Xs - mu) / sd).clip(-5, 5)
    mods = {nm: LogisticRegression(C=0.05, max_iter=800).fit(Z, tr[y]) for nm, y in
            (("minimo", "y_min"), ("forte", "y_good"), ("discesa", "y_deep"))}
    rec = D[(D["year"] >= D["year"].max() - 3) & D["bull"]]
    zr = ((rec[pine].fillna(med) - mu) / sd).clip(-5, 5).values
    for nm, mdl in mods.items():
        sc = zr @ mdl.coef_[0] + mdl.intercept_[0]
        q = (0.8,) if nm == "discesa" else (0.9, 0.95)
        print(f"   {nm.upper():<8} intercetta {mdl.intercept_[0]:+.5f} · soglie (ultimi anni, rialzista): " +
              " · ".join(f"top{round((1 - x) * 100)}% {np.quantile(sc, x):+.4f}" for x in q))
    print(f"   {'caratteristica':<20} {'minimo':>11} {'forte':>11} {'discesa':>11} {'media':>12} {'dev.std':>12} {'mediana':>12}")
    order = pd.Series(mods["minimo"].coef_[0], index=pine).abs().sort_values(ascending=False).index
    for f_ in order:
        i = pine.index(f_)
        print(f"   {f_:<20} {mods['minimo'].coef_[0][i]:>+11.5f} {mods['forte'].coef_[0][i]:>+11.5f} {mods['discesa'].coef_[0][i]:>+11.5f} "
              f"{mu[f_]:>12.5f} {sd[f_]:>12.5f} {med[f_]:>12.5f}")

    print("\n" + "═" * W)
    print("6 · CASO REALE: punteggi che i modelli davano QUEL giorno (fuori campione) · ultimi 9 mesi, migliori giorni per titolo")
    print("═" * W)
    last = O["date"].max()
    R = O[pd.to_datetime(O["date"]) >= pd.Timestamp(last) - pd.Timedelta(days=270)]
    nanf = lambda v, s: "—" if v != v else s
    for t in ["WMT", "AAPL", "MSFT", "NVDA", "COST", "JPM"]:
        X = R[R["t"] == t]
        if len(X) == 0:
            continue
        X = dedupe_df(X.sort_values("p_lin_rk", ascending=False).head(40)).sort_values("date")
        for _, r in X.iterrows():
            print(f"   {t:<5} {str(r['date'])[:10]} │ minimo: migliore {100 - r['p_lin_rk'] * 100:>3.0f}% │ forte: migliore "
                  f"{100 - r['p_good_rk'] * 100:>3.0f}% │ rischio discesa {'ALTO' if r['p_deep_rk'] >= 0.8 else 'normale'} │ puntino "
                  f"{'sì' if r['dot'] == 1 else 'no'} │ poi: minimo reale {nanf(r['y_min'], 'SÌ' if r['y_min'] == 1 else 'no')} · "
                  f"torna ai massimi {nanf(r['back_hi'], 'SÌ' if r['back_hi'] == 1 else 'no')} · uscita al massimo prec. "
                  f"{nanf(r['ret_X1'], f'{r.ret_X1 * 100:+.1f}%')}")

    print("\nCOME LEGGERE:")
    print(" · Sezione 2 RIALZISTA è quella che ti serve. Vantaggio vero se in ENTRAMBI i periodi il 'migliore 10%' ha MINIMO REALE")
    print("   nettamente sopra il riferimento, la sezione 3 vince la gran parte degli anni e l'AUC è ≥ 0,55.")
    print(" · 'solo-Pine' e 'FORMULA' vicini a 'completo' = il vantaggio va nell'indicatore. Molto sotto = serve NEXUS.")
    print(" · Uscite: la migliore è quella con 'al mese' più alto e peggior 10% accettabile, in entrambi i periodi.")
    print(" · Collaudo su dati CASUALI: AUC 0,47-0,51, 7 anni vinti su 15, somme di famiglia fino a ~12 per caso. Servono: AUC ≥ 0,55,\n   ≥ 11 anni su 15, famiglie ben sopra 12.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
