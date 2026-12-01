"""
NEXUS Flow — VERI CONTRO FALSI: in cosa differiscono i puntini sui minimi veri da quelli nei ritracciamenti pesanti?
Puntino = esattamente quello dell'indicatore attuale (unico, arancione).
  FALSO  = nei 3 mesi dopo il prezzo scende ancora di oltre 1 oscillazione mensile del titolo sotto il minimo del puntino
  VERO   = tutti gli altri
  MINIMO VERO (più severo) = nei 3 mesi non scende più di 2 movimenti giornalieri sotto il minimo del puntino
Per ogni puntino calcola ~25 caratteristiche note QUEL giorno (mercato, trend del titolo, forza relativa, ampiezza del
settore, velocità della discesa, candela, volume, oscillatore…), poi:
  A. una per una: quota di falsi nel terzo "peggiore" e "migliore" di ogni caratteristica
  B. regole semplici scelte SOLO sul 2006-18 e verificate sul 2019-26 (mai viste)
  C. modello che combina tutto, addestrato sul 2006-18 e verificato sul 2019-26: togliendo il 20/35/50% dei puntini più
     sospetti, quanti falsi spariscono e quanti minimi veri si perdono
Uso:  python3 nxflow_falsi.py   (cartella NEXUS, venv attivo; serve scikit-learn)
"""

import sys
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_climax import episodes
from nxflow_spike import raw_osc
from nxflow_tech import SPLIT, TECH, load, prepare

warnings.filterwarnings("ignore")
HOLD = 63

NAMES = {
    "spx_up": "S&P sopra la sua media 200",
    "spx_d200": "S&P: distanza dalla media 200",
    "spx_r20": "S&P: rendimento ultimo mese",
    "spx_vol": "S&P: volatilità 1 mese / 1 anno",
    "breadth": "ampiezza: % tech sopra la media 50",
    "breadth_ch": "ampiezza: variazione in 10 giorni",
    "d200": "titolo: distanza dalla media 200 (mov. mensili)",
    "s200": "titolo: pendenza della media 200 (1 mese)",
    "d52": "titolo: distanza dal massimo di 1 anno (mov. mensili)",
    "ddM": "ritracciamento già fatto (mov. mensili)",
    "legdays": "giorni dal massimo dei 3 mesi",
    "speed": "velocità della discesa (ddM / radice giorni)",
    "rs63": "forza relativa 3 mesi vs S&P",
    "rs10": "forza relativa 2 settimane vs S&P",
    "r5": "rendimento ultimi 5 giorni (mov. giornalieri)",
    "rsi": "RSI 14",
    "ndots": "puntini già usciti in questo ritracciamento",
    "osc": "oscillatore al puntino",
    "osc_ch": "oscillatore: variazione in 5 giorni",
    "hist": "barrette: profondità",
    "hist_ch": "barrette: variazione in 5 giorni",
    "clv": "posizione della chiusura nella candela",
    "wick": "ombra inferiore / candela",
    "rvol": "volume relativo (vs media 50)",
    "gap": "gap di apertura (mov. giornalieri)",
    "range": "ampiezza candela (mov. giornalieri)",
    "updays": "giorni di rialzo negli ultimi 10",
}


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def main():
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from sklearn.metrics import roc_auc_score
    except ImportError:
        sys.exit("Manca scikit-learn:  pip install scikit-learn")
    t0 = time.time()
    data = load()
    px = data["px"]
    spx = px["^GSPC"]
    spx = spx[~spx.index.duplicated()].sort_index()["Close"].astype(float)
    sma200 = spx.rolling(200).mean()
    SPX = pd.DataFrame({"spx_up": (spx > sma200).astype(float), "spx_d200": spx / sma200 - 1,
                        "spx_r20": spx.pct_change(20), "spx_r63": spx.pct_change(63), "spx_r10": spx.pct_change(10),
                        "spx_vol": spx.pct_change().rolling(21).std() / spx.pct_change().rolling(252).std()})
    tickers = sorted(t for t in TECH if t in px)
    # ampiezza del settore: quota di tech sopra la propria media 50
    closes = pd.DataFrame({t: px[t][~px[t].index.duplicated()].sort_index()["Close"].astype(float) for t in tickers})
    above = (closes > closes.rolling(50).mean()).where(closes.notna())
    br = above.mean(axis=1)
    BR = pd.DataFrame({"breadth": br, "breadth_ch": br - br.shift(10)})

    rows, legs = [], []
    print(f"Calcolo su {len(tickers)} titoli tecnologici…")
    for k, t in enumerate(tickers, 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index()
        S = prepare(t, d)
        if S is None:
            continue
        h, l, c, v, o = (d[x].astype(float) for x in ("High", "Low", "Close", "Volume", "Open"))
        lv, cv = l.values, c.values
        rng = (h - l).replace(0, np.nan)
        histR = (v * ((c - l) - (h - c)) / rng).fillna(0).rolling(21).sum()
        hist = histR.values
        histN = (histR / histR.rolling(100).std()).values
        oscR = raw_osc(d)
        osc = oscR.values
        osd = oscR.rolling(50).std(ddof=0)
        oscN = (oscR / osd).values
        o1 = np.r_[np.nan, osc[:-1]]
        sig = S["sig"]
        oscM = sig * np.sqrt(21)
        with np.errstate(invalid="ignore", divide="ignore"):
            pull = (S["dd"] >= oscM) & ~np.isnan(sig)
            condA = (osc < 0) & (osc >= o1 - 0.1 * osd.values)
            condB = ((o1 < 0) & (osc > o1)) | (osc >= 0)
            absorb = pull & (hist < 0) & (condA | condB)
        dots = episodes(np.nan_to_num(absorb).astype(bool), pull, lv, sig)
        n = len(cv)
        sm200 = c.rolling(200).mean()
        F = pd.DataFrame(index=d.index)
        F["d200"] = (c / sm200 - 1).values / oscM
        F["s200"] = (sm200 / sm200.shift(21) - 1).values / oscM
        F["d52"] = (1 - c / h.rolling(252).max()).values / oscM
        F["ddM"] = S["dd"] / oscM
        hi63 = h.rolling(63).max()
        # giorni dal massimo dei 3 mesi
        lastHi = pd.Series(np.where(h.values >= hi63.values, np.arange(n), np.nan)).ffill().values
        F["legdays"] = np.arange(n) - lastHi
        F["speed"] = F["ddM"] / np.sqrt(np.maximum(F["legdays"], 1))
        r63 = c.pct_change(63).values
        r10 = c.pct_change(10).values
        sp = SPX.reindex(d.index)
        F["rs63"] = r63 - sp["spx_r63"].values
        F["rs10"] = r10 - sp["spx_r10"].values
        F["r5"] = c.pct_change(5).values / sig
        F["rsi"] = rsi(c).values
        F["osc"] = oscN
        F["osc_ch"] = oscN - np.r_[np.full(5, np.nan), oscN[:-5]]
        F["hist"] = histN
        F["hist_ch"] = histN - np.r_[np.full(5, np.nan), histN[:-5]]
        F["clv"] = ((c - l) / rng).values
        F["wick"] = ((np.minimum(o, c) - l) / rng).values
        F["rvol"] = (v / v.ewm(span=50, adjust=False).mean()).values
        F["gap"] = (o / c.shift(1) - 1).values / sig
        F["range"] = ((h - l) / c.shift(1)).values / sig
        F["updays"] = (c.diff() > 0).rolling(10).sum().values
        for col in ("spx_up", "spx_d200", "spx_r20", "spx_vol"):
            F[col] = sp[col].values
        b = BR.reindex(d.index)
        F["breadth"] = b["breadth"].values
        F["breadth_ch"] = b["breadth_ch"].values
        # puntini già usciti nel ritracciamento
        cnt = 0
        nd = np.zeros(n)
        for i in range(n):
            if not pull[i]:
                cnt = 0
            nd[i] = cnt
            if dots[i]:
                cnt += 1
        F["ndots"] = nd
        valid = S["valid"]
        for i in np.flatnonzero(dots & valid):
            if i + HOLD >= n:
                continue
            fmin = lv[i + 1:i + HOLD + 1].min()
            r = F.iloc[i].to_dict()
            r.update(t=t, year=S["year"][i], i=i,
                     falso=float(fmin < lv[i] * (1 - oscM[i])),
                     minvero=float(fmin >= lv[i] * (1 - 2 * sig[i])),
                     r63=cv[i + HOLD] / cv[i] - 1)
            rows.append(r)
        # minimi veri dei ritracciamenti (per misurare quanti ne restano segnalati)
        leg = S["leg"]
        for g in np.unique(leg):
            ii = np.flatnonzero(leg == g)
            if len(ii) < 5 or ii[-1] + 5 >= n or not pull[ii].any() or not valid[ii[0]]:
                continue
            j = ii[np.argmin(lv[ii])]
            if not pull[j]:
                continue
            legs.append(dict(t=t, j=j, year=S["year"][j], low=lv[j], sig=sig[j]))
        if k % 20 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    D = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    LG = pd.DataFrame(legs)
    feats = list(NAMES)
    tr = D[D["year"] < SPLIT].copy()
    te = D[D["year"] >= SPLIT].copy()
    W = 150
    print(f"Puntini: {len(D)} · falsi {D['falso'].mean() * 100:.0f}% · 'minimo vero' {D['minvero'].mean() * 100:.0f}%")

    # ── A. una per una ──────────────────────────────────────────────
    print("\n" + "═" * W)
    print("A · CARATTERISTICA PER CARATTERISTICA: quota di FALSI nel terzo più basso / medio / più alto   (2006-18 │ 2019-26)")
    print("    ★ = la differenza va nella stessa direzione in entrambi i periodi ed è ≥ 10 punti")
    print("═" * W)
    res = []
    for f in feats:
        try:
            qs = tr[f].quantile([1 / 3, 2 / 3]).values
        except Exception:
            continue
        if np.isnan(qs).any():
            continue
        def terz(X):
            x = X[f]
            lo = X[x <= qs[0]]["falso"].mean()
            mi = X[(x > qs[0]) & (x <= qs[1])]["falso"].mean()
            hi = X[x > qs[1]]["falso"].mean()
            return lo, mi, hi
        a, b = terz(tr), terz(te)
        dA, dB = a[2] - a[0], b[2] - b[0]
        star = "★" if np.sign(dA) == np.sign(dB) and min(abs(dA), abs(dB)) >= 0.10 else " "
        res.append((min(abs(dA), abs(dB)) if np.sign(dA) == np.sign(dB) else 0, f, a, b, star))
    res.sort(key=lambda x: -x[0])
    for _, f, a, b, star in res:
        print(f" {star} {NAMES[f]:<48} {a[0] * 100:>3.0f}% {a[1] * 100:>3.0f}% {a[2] * 100:>3.0f}%  │  "
              f"{b[0] * 100:>3.0f}% {b[1] * 100:>3.0f}% {b[2] * 100:>3.0f}%")

    def report(lab, keep_tr, keep_te):
        out = []
        for X, keep in ((tr, keep_tr), (te, keep_te)):
            K = X[keep]
            out.append(f"tenuti {keep.mean() * 100:>3.0f}% │ falsi {K['falso'].mean() * 100:>3.0f}% │ minimo vero {K['minvero'].mean() * 100:>3.0f}% │ "
                       f"veri persi {1 - K['minvero'].sum() / max(X['minvero'].sum(), 1):>4.0%} │ rend.3m med. {K['r63'].median() * 100:>4.1f}%")
        print(f"   {lab:<44} {out[0]}")
        print(f"   {'':<44} {out[1]}   ← 2019-26 (mai visto)")

    # ── B. regole semplici scelte sul 2006-18 ─────────────────────
    print("\n" + "═" * W)
    print("B · REGOLE SEMPLICI (soglia scelta sul 2006-18: toglie il terzo più sospetto) · riga 1 = 2006-18, riga 2 = 2019-26")
    print("═" * W)
    report("TUTTI i puntini (riferimento)", np.ones(len(tr), bool), np.ones(len(te), bool))
    report("filtro S&P sopra media 200", (tr["spx_up"] > 0).values, (te["spx_up"] > 0).values)
    for _, f, a, b, star in res[:6]:
        if a[2] > a[0]:   # più falsi quando è alta → tolgo il terzo alto
            q = tr[f].quantile(2 / 3)
            report(f"tolgo {NAMES[f][:30]} alto", (tr[f] <= q).fillna(True).values, (te[f] <= q).fillna(True).values)
        else:
            q = tr[f].quantile(1 / 3)
            report(f"tolgo {NAMES[f][:30]} basso", (tr[f] >= q).fillna(True).values, (te[f] >= q).fillna(True).values)

    # ── C. modello combinato ───────────────────────────────────────
    print("\n" + "═" * W)
    print("C · MODELLO CHE COMBINA TUTTO (addestrato SOLO sul 2006-18, giudicato sul 2019-26)")
    print("═" * W)
    Xtr, Xte = tr[feats].fillna(tr[feats].median()), te[feats].fillna(tr[feats].median())
    ytr, yte = tr["falso"].values, te["falso"].values
    models = {"logistico (lineare)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.3)),
              "alberi (non lineare)": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                                     min_samples_leaf=80, l2_regularization=1.0)}
    for nm, m in models.items():
        m.fit(Xtr, ytr)
        ptr, pte = m.predict_proba(Xtr)[:, 1], m.predict_proba(Xte)[:, 1]
        print(f"\n   {nm} · capacità di distinguere (AUC, 0.5 = moneta, 0.6 = debole, 0.7 = buona): "
              f"2006-18 {roc_auc_score(ytr, ptr):.2f} · 2019-26 {roc_auc_score(yte, pte):.2f}")
        for cut in (0.20, 0.35, 0.50):
            thr = np.quantile(ptr, 1 - cut)
            report(f"tolgo il {cut * 100:.0f}% più sospetto", ptr < thr, pte < thr)
        if nm.startswith("logistico"):
            coef = m[-1].coef_[0]
            top = np.argsort(-np.abs(coef))[:8]
            print("   pesi più forti (+ = più falsi):  " + " · ".join(f"{NAMES[feats[i]][:28]} {coef[i]:+.2f}" for i in top))

    # ── minimi veri dei ritracciamenti coperti ─────────────────────
    print("\n" + "═" * W)
    print("D · I MINIMI VERI DEI RITRACCIAMENTI: quanti hanno un puntino vicino (entro 3 giorni)")
    print("═" * W)
    m = models["logistico (lineare)"]
    D["p"] = m.predict_proba(D[feats].fillna(tr[feats].median()))[:, 1]
    thr35 = np.quantile(D.loc[D["year"] < SPLIT, "p"], 0.65)
    byT = {t: g for t, g in D.groupby("t")}
    for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
        Lx = LG[f(LG["year"])]
        hit_all = hit_f = 0
        for _, r in Lx.iterrows():
            g = byT.get(r["t"])
            if g is None:
                continue
            near = g[(abs(g["i"] - r["j"]) <= 3)]
            hit_all += len(near) > 0
            hit_f += (near["p"] < thr35).any()
        print(f"   {per}: minimi veri {len(Lx)} · con puntino {hit_all / max(len(Lx), 1) * 100:.0f}% · "
              f"con puntino dopo il filtro (tolto il 35% più sospetto) {hit_f / max(len(Lx), 1) * 100:.0f}%")
    print("\nLEGGERE: un filtro serve se nel 2019-26 abbassa la quota di FALSI e alza 'minimo vero' senza perdere troppi")
    print("veri. AUC sotto 0.60 nel 2019-26 = le caratteristiche non distinguono davvero i veri dai falsi.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
