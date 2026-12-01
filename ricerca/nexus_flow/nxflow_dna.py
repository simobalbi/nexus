"""
NEXUS Flow — IL DNA DEI MINIMI STRUTTURALI
=========================================
Domanda: cosa hanno IN COMUNE i minimi veri dei ritracciamenti dei titoli forti? E una lista di controllo fatta con
quelle caratteristiche segnala UNA volta per discesa, nella zona del minimo, e raramente prima?

1) MINIMO STRUTTURALE (guardando il passato): in ogni discesa (dal massimo dei 3 mesi, profonda almeno 1 movimento
   mensile del titolo) il punto più basso DOPO IL QUALE IL PREZZO È TORNATO AL MASSIMO di partenza (entro 1 anno).
   ZONA DEL MINIMO = dal 3° giorno prima al 3° giorno dopo il minimo. Discese mai tornate su = FALSI MINIMI (pericolose).
2) Per ogni giorno di discesa, ~30 caratteristiche calcolate SOLO con dati disponibili quel giorno (niente futuro).
3) Per ogni caratteristica: % di minimi veri dove è presente (PRESENZA) e % di altri giorni di discesa dove è presente
   (FALSI ALLARMI). Una caratteristica è utile se è alta la prima e bassa la seconda (DISTACCO = differenza).
4) LISTA DI CONTROLLO: le caratteristiche migliori (scelte sul 2007-2016), contate. Giudizio sul 2017-2026, DISCESA PER
   DISCESA: il PRIMO segnale cade nella zona del minimo? è troppo presto? di quanto sopra il minimo vero si entra?
Universo: titoli tipo NEXUS (momentum top 30%, trend regolare e sano all'inizio della discesa). 'tutti' = tutti i titoli.
Uso:  python3 nxflow_dna.py        (oppure:  python3 nxflow_dna.py tutti)   · 5-10 minuti
"""

import sys
import time
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from nxflow_spike import raw_osc
from nxflow_tech import load

warnings.filterwarnings("ignore")
VOL_LEN = 504
DISC, VAL = (2007, 2016), (2017, 2026)
ZONE = 3

FEAT = {
    "rsi14":    "RSI 14",
    "rsi2":     "RSI 2",
    "stoch":    "stocastico 14 (0 = sul minimo di 14 gg)",
    "pctB":     "Bollinger %B (0 = banda inferiore)",
    "avwap":    "distanza dal VWAP ancorato all'inizio discesa (mov. mens.)",
    "d20":      "distanza dalla media 20 (mov. mensili)",
    "d50":      "distanza dalla media 50 (mov. mensili)",
    "d200":     "distanza dalla media 200 (mov. mensili)",
    "ddM":      "profondità del calo (mov. mensili)",
    "depthPct": "profondità rispetto ai cali PASSATI del titolo (percentile)",
    "durRel":   "durata rispetto alle durate passate fino al minimo",
    "volZ":     "volume di oggi / media 50",
    "volMax5":  "volume massimo ultimi 5 gg / media 50 (climax)",
    "histZ":    "barrette CVD (z)",
    "oscZ":     "oscillatore (z)",
    "oscUp3":   "oscillatore: risalita in 3 gg (z)",
    "div":      "divergenza rialzista (prezzo più basso, osc. e barrette più alti)",
    "sweep":    "presa di liquidità (rompe minimo 20 gg e richiude sopra)",
    "clv":      "chiusura nella candela (1 = sul massimo)",
    "wick":     "ombra inferiore / candela",
    "downRun":  "giorni consecutivi in rosso",
    "ret5":     "rendimento 5 gg (σ)",
    "decel":    "rallentamento: calo 5 gg / calo 20 gg (basso = rallenta)",
    "atrR":     "ampiezza candele 5 gg / 50 gg",
    "gapDn":    "gap di apertura (σ)",
    "vixPct":   "VIX rispetto all'ultimo anno",
    "mktDD":    "S&P: discesa dal massimo 3 mesi",
    "mshare":   "quota del calo dovuta al mercato",
    "dot":      "PUNTINO attuale (sul minimo)",
}


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def shuffled(d, rng):
    """stesso titolo, giorni rimescolati a caso: stesse candele e volumi, nessuna sequenza reale"""
    c = d["Close"].astype(float).values
    prev = np.r_[c[0], c[:-1]]
    ret = c / prev - 1
    ro, rh, rl = d["Open"].values / prev, d["High"].values / c, d["Low"].values / c
    vol = d["Volume"].values
    p = np.r_[0, rng.permutation(np.arange(1, len(c)))]
    ret, ro, rh, rl, vol = ret[p], ro[p], rh[p], rl[p], vol[p]
    ret[0] = 0.0
    cc = c[0] * np.cumprod(1 + ret)
    pp = np.r_[cc[0], cc[:-1]]
    return pd.DataFrame({"Open": pp * ro, "High": cc * rh, "Low": cc * rl, "Close": cc, "Volume": vol}, index=d.index)


def main():
    t0 = time.time()
    UNIV = sys.argv[1] if len(sys.argv) > 1 else "nexus"
    data = load()
    px = data["px"]
    tick = sorted(t for t in px if not t.startswith("^"))
    spxD = px["^GSPC"][~px["^GSPC"].index.duplicated()].sort_index()
    idx = spxD.index
    N = len(idx)
    spx = spxD["Close"].astype(float)
    spr = spx.pct_change()
    vix = px["^VIX"][~px["^VIX"].index.duplicated()].sort_index()["Close"].astype(float).reindex(idx).ffill() if "^VIX" in px else pd.Series(np.nan, index=idx)
    vixPct = vix.rolling(252).rank(pct=True).values
    mktDD = (1 - spx / spx.rolling(63).max()).values
    spx10 = (spx / spx.shift(10) - 1)
    closes = pd.DataFrame({t: px[t][~px[t].index.duplicated()].sort_index()["Close"].astype(float).reindex(idx) for t in tick})
    r_mom = (closes.shift(21) / closes.shift(252) - 1).rank(axis=1, pct=True)
    print(f"Universo: {'TITOLI TIPO NEXUS' if UNIV != 'tutti' else 'TUTTI I TITOLI'}")

    rows = []
    epis = []
    eid = 0
    rng0 = np.random.default_rng(11)
    cols = None
    for k, t in enumerate(tick, 1):
        d = px[t][~px[t].index.duplicated()].sort_index().reindex(idx)
        if d["Close"].notna().sum() < VOL_LEN + 400:
            continue
        def process(d, tag, eid):
            o, h, l, c, v = (d[x].astype(float) for x in ("Open", "High", "Low", "Close", "Volume"))
            r = c.pct_change()
            sig = r.rolling(VOL_LEN, min_periods=VOL_LEN).std()
            oscM = sig * np.sqrt(21)
            hi63 = h.rolling(63).max()
            ddM = (1 - c / hi63) / oscM
            try:
                oscR = raw_osc(d.dropna(subset=["Close"])).reindex(idx)
            except Exception:
                return eid, None
            osd = oscR.rolling(50).std(ddof=0)
            rng = (h - l).replace(0, np.nan)
            clv = ((c - l) / rng).fillna(0.5)
            hist = ((2 * clv - 1) * v).rolling(21).sum()
            o1 = oscR.shift(1)
            absorbC = (hist < 0) & (((oscR < 0) & (oscR >= o1 - 0.1 * osd)) | ((o1 < 0) & (oscR > o1)) | (oscR >= 0))
            prevLow20 = l.shift(1).rolling(20).min()
            sweep = ((l < prevLow20) & (c > prevLow20) & (clv >= 0.5))
            pull = (ddM >= 1.0)
            sigD = (pull & absorbC & sweep).values
            lv = l.values
            dot = np.zeros(N, bool)
            lastI, lastL = -10 ** 9, np.inf
            for i in np.flatnonzero(sigD):
                if i - lastI >= 10 or lv[i] < lastL:
                    dot[i] = True
                    lastI, lastL = i, lv[i]
            sma20, sma50, sma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
            sd20 = c.rolling(20).std()
            ll14, hh14 = l.rolling(14).min(), h.rolling(14).max()
            beta = r.rolling(252).cov(spr) / spr.rolling(252).var()
            r10 = c / c.shift(10) - 1
            # divergenza rialzista
            W = 36
            div = np.zeros(N, bool)
            osv, hsv = oscR.values, hist.values
            lw = sliding_window_view(np.where(np.isnan(lv), np.inf, lv), W)
            jmin = np.argmin(lw, axis=1)
            for i in range(W + 5, N):
                s0 = i - 5 - W + 1
                j = s0 + jmin[s0]
                if lv[i] < lv[j] and osv[i] > osv[j] and hsv[i] > hsv[j]:
                    div[i] = True
            dr = (r < 0).astype(int)
            downRun = (dr.groupby((dr != dr.shift()).cumsum()).cumsum() * dr).values
            tr_r = np.log(c).rolling(126).corr(pd.Series(np.arange(N, dtype=float), index=idx)).values
            healthy = ((c > sma200) & (sma200 > sma200.shift(21))).values
            mom = np.nan_to_num(r_mom[t].values)
            atr5 = (h - l).rolling(5).mean()
            atr50 = (h - l).rolling(50).mean()
            base = pd.DataFrame({
                "rsi14": rsi(c, 14), "rsi2": rsi(c, 2),
                "stoch": (c - ll14) / (hh14 - ll14).replace(0, np.nan),
                "pctB": (c - (sma20 - 2 * sd20)) / (4 * sd20).replace(0, np.nan),
                "d20": (c / sma20 - 1) / oscM, "d50": (c / sma50 - 1) / oscM, "d200": (c / sma200 - 1) / oscM,
                "ddM": ddM,
                "volZ": v / v.rolling(50).mean(), "volMax5": v.rolling(5).max() / v.rolling(50).mean(),
                "histZ": hist / hist.rolling(100).std(), "oscZ": oscR / osd, "oscUp3": (oscR - oscR.shift(3)) / osd,
                "clv": clv, "wick": ((np.minimum(o, c) - l) / rng).fillna(0),
                "ret5": (c / c.shift(5) - 1) / (sig * np.sqrt(5)),
                "decel": ((c / c.shift(5) - 1) / ((c / c.shift(20) - 1) / 4)).where(c < c.shift(20)).clip(-3, 5),
                "atrR": atr5 / atr50, "gapDn": (o / c.shift(1) - 1) / sig,
                "mshare": (beta * spx10 / r10).where(r10 < 0).clip(-2, 3),
            }, index=idx)
            B = base.values.astype("float32")
            cols = list(base.columns)
            cv, hv, vv = c.values, h.values, v.values
            tp = ((h + l + c) / 3).values
            sg, ddv, hiv = sig.values, ddM.values, hi63.values

            # ── discese (episodi) ──
            pastDepth, pastDur = [], []
            i = VOL_LEN
            while i < N - 1:
                if not (ddv[i] >= 1.0) or np.isnan(sg[i]):
                    i += 1
                    continue
                # inizio: ultimo massimo dei 63 giorni prima di i
                s = i
                while s > 0 and hv[s] < hiv[i]:
                    s -= 1
                top = hv[s]
                ok_univ = UNIV == "tutti" or (mom[s] >= 0.7 and np.nan_to_num(tr_r[s], nan=-1) >= 0.7 and healthy[s])
                # fine: ritorno al massimo di partenza (entro 252 gg) → discesa "recuperata"
                e = i
                while e < N - 1 and e - s < 252 and hv[e] < top:
                    e += 1
                recovered = hv[e] >= top
                seg = slice(s, e + 1)
                tLow = s + int(np.nanargmin(lv[seg]))
                lowP = lv[tLow]
                if ok_univ:
                    # VWAP ancorato all'inizio della discesa (si aggiorna giorno per giorno)
                    cpv = np.cumsum(np.nan_to_num(tp[seg] * vv[seg]))
                    cvv = np.cumsum(np.nan_to_num(vv[seg]))
                    av = cpv / np.where(cvv > 0, cvv, np.nan)
                    depArr = np.array(pastDepth) if pastDepth else None
                    durMed = np.median(pastDur) if pastDur else np.nan
                    for j in range(i, e + 1 if recovered else min(e + 1, N)):
                        if not (ddv[j] >= 1.0):
                            continue
                        if j > tLow + ZONE and recovered:
                            break                                      # dopo la zona del minimo la discesa è finita
                        f = list(B[j])
                        f += [(cv[j] / av[j - s] - 1) / (sg[j] * np.sqrt(21)) if not np.isnan(av[j - s]) else np.nan,
                              (np.mean(depArr <= ddv[j]) if depArr is not None and len(depArr) >= 3 else np.nan),
                              ((j - s) / durMed if durMed and not np.isnan(durMed) else np.nan),
                              float(div[j]), float(sweep.values[j]), float(downRun[j]),
                              vixPct[j], mktDD[j], float(dot[j])]
                        zone = recovered and abs(j - tLow) <= ZONE
                        rows.append([tag, eid, idx.year[s], t, j - tLow, int(recovered), int(zone), int(j == tLow),
                                     cv[j] / lowP - 1] + f)
                    epis.append((tag, eid, idx.year[s], t, int(recovered), tLow - s, (top - lowP) / top))
                    eid += 1
                if recovered:
                    pastDepth.append((1 - lowP / top) / (sg[tLow] * np.sqrt(21)))
                    pastDur.append(tLow - s)
                i = e + 1

            return eid, cols
        eid, cc = process(d, "vero", eid)
        if cc is not None:
            cols = cc
            dd_ = d.dropna(subset=["Close"])
            eid, _ = process(shuffled(dd_, rng0).reindex(idx), "caso", eid)
        if k % 50 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()
    colsAll = ["tag", "eid", "year", "t", "rel", "rec", "zone", "isLow", "aboveLow"] + cols + ["avwap", "depthPct", "durRel", "div", "sweep", "downRun", "vixPct", "mktDD", "dot"]
    A = pd.DataFrame(rows, columns=colsAll)
    E = pd.DataFrame(epis, columns=["tag", "eid", "year", "t", "rec", "durLow", "depth"])
    AR = A[A["tag"] == "caso"]
    A = A[A["tag"] == "vero"]
    E = E[E["tag"] == "vero"]
    print(f"Discese: {len(E):,} (tornate ai massimi {E['rec'].mean() * 100:.0f}%) · giorni di discesa analizzati {len(A):,}")
    print(f"Discesa tipica: profondità {E['depth'].median() * 100:.1f}% · giorni fino al minimo {E['durLow'].median():.0f}")
    D = A[(A["year"] >= DISC[0]) & (A["year"] <= DISC[1])]
    V = A[(A["year"] >= VAL[0]) & (A["year"] <= VAL[1])]
    DR = AR[(AR["year"] >= DISC[0]) & (AR["year"] <= DISC[1])]
    VR = AR[(AR["year"] >= VAL[0]) & (AR["year"] <= VAL[1])]
    W_ = 150

    # ── 1 · profilo: ogni caratteristica, soglia scelta sul 2007-2016 ──
    print("\n" + "═" * W_)
    print("1 · IL PROFILO DEI MINIMI · PRESENZA = % di minimi veri (zona ±3 gg) dove la condizione c'è · FALSI = % degli altri giorni di discesa")
    print("    soglia scelta sul 2007-2016 (massimo distacco) · DISTACCO = PRESENZA − FALSI · conta la verifica 2017-2026")
    print("═" * W_)
    print("    CASUALE = stesso distacco sui titoli con i giorni rimescolati (effetto 'geometrico') · IN PIÙ = distacco vero − casuale")
    print(f"{'caratteristica':<62}{'condizione':>14} │{'07-16: pres.':>13}{'falsi':>7}{'dist.':>7}{'casuale':>8}{'IN PIÙ':>8} │{'17-26: pres.':>13}{'falsi':>7}{'dist.':>7}{'casuale':>8}{'IN PIÙ':>8}")
    rules = []
    for f, name in FEAT.items():
        xz = D.loc[D["zone"] == 1, f].dropna()
        xo = D.loc[D["zone"] == 0, f].dropna()
        if len(xz) < 200 or len(xo) < 200:
            continue
        cand = np.unique(np.nanquantile(pd.concat([xz, xo]), np.linspace(0.05, 0.95, 19)))
        rz = DR.loc[DR["zone"] == 1, f].dropna()
        ro_ = DR.loc[DR["zone"] == 0, f].dropna()
        best = (0, None, None)
        for th in cand:
            for side in ("<=", ">="):
                pz = (xz <= th).mean() if side == "<=" else (xz >= th).mean()
                po = (xo <= th).mean() if side == "<=" else (xo >= th).mean()
                qz = ((rz <= th).mean() if side == "<=" else (rz >= th).mean()) if len(rz) else 0
                qo = ((ro_ <= th).mean() if side == "<=" else (ro_ >= th).mean()) if len(ro_) else 0
                if (pz - po) - (qz - qo) > best[0]:
                    best = ((pz - po) - (qz - qo), th, side)
        if best[1] is None:
            continue
        th, side = best[1], best[2]
        def pp(X):
            z, oo = X.loc[X["zone"] == 1, f], X.loc[X["zone"] == 0, f]
            if len(z) == 0 or len(oo) == 0:
                return np.nan, np.nan
            cz = (z <= th) if side == "<=" else (z >= th)
            co = (oo <= th) if side == "<=" else (oo >= th)
            return cz.mean() * 100, co.mean() * 100
        pzD, poD = pp(D)
        pzV, poV = pp(V)
        qzD, qoD = pp(DR)
        qzV, qoV = pp(VR)
        exD = (pzD - poD) - (qzD - qoD)
        exV = (pzV - poV) - (qzV - qoV)
        mark = "★" if exD >= 8 and exV >= 8 else " "
        print(f"{mark}{name[:61]:<61}{side + ' ' + format(th, '.3g'):>14} │{pzD:>12.0f}%{poD:>6.0f}%{pzD - poD:>+6.0f}p{qzD - qoD:>+7.0f}p{exD:>+7.0f}p │"
              f"{pzV:>12.0f}%{poV:>6.0f}%{pzV - poV:>+6.0f}p{qzV - qoV:>+7.0f}p{exV:>+7.0f}p")
        rules.append((f, name, th, side, exD))
    print("★ = distacco IN PIÙ rispetto al caso ≥ 8 punti in ENTRAMBI i periodi (= caratteristica davvero tipica dei minimi)")

    # ── 2 · lista di controllo (le migliori 6 per distacco nel 2007-2016, non ridondanti) ──
    rules.sort(key=lambda x: -x[4])
    chosen = []
    for rr in rules:
        if len(chosen) >= 6:
            break
        f = rr[0]
        cz = D[f]
        okr = True
        for cr in chosen:                         # evita doppioni (correlazione > 0,7)
            if abs(pd.concat([D[f], D[cr[0]]], axis=1).corr().iloc[0, 1]) > 0.7:
                okr = False
                break
        if okr:
            chosen.append(rr)
    print("\n" + "═" * W_)
    print("2 · LISTA DI CONTROLLO (scelta sul 2007-2016: le 6 condizioni con più distacco, senza doppioni)")
    print("═" * W_)
    for f, name, th, side, dd in chosen:
        print(f"   □ {name:<64} {side} {th:.3g}")

    def score(X):
        s = np.zeros(len(X), int)
        for f, _, th, side, _ in chosen:
            s += ((X[f] <= th) if side == "<=" else (X[f] >= th)).fillna(False).values.astype(int)
        return s
    A["score"] = score(A)
    AR = AR.assign(score=score(AR))

    # ── 3 · giudizio discesa per discesa ──
    def judge(X, sig_mask, label):
        X = X.assign(sg=sig_mask)
        g = X.groupby("eid")
        nE = X["eid"].nunique()
        hit, early, late, none_, above, nsig, falseEp = 0, 0, 0, 0, [], [], 0
        for _, G in g:
            S = G[G["sg"]]
            nsig.append(len(S))
            if len(S) == 0:
                none_ += 1
                continue
            first = S.iloc[0]
            if first["rec"] == 0:
                falseEp += 1
                continue
            if abs(first["rel"]) <= ZONE:
                hit += 1
            elif first["rel"] < -ZONE:
                early += 1
            else:
                late += 1
            above.append(first["aboveLow"])
        sigd = nE - none_
        print(f"   {label:<34}{sigd / nE * 100:>9.0f}%{np.mean(nsig):>9.1f}"
              f"{(hit / sigd * 100) if sigd else 0:>12.0f}%{(early / sigd * 100) if sigd else 0:>11.0f}%{(late / sigd * 100) if sigd else 0:>9.0f}%"
              f"{(falseEp / sigd * 100) if sigd else 0:>13.0f}%{(np.median(above) * 100) if above else np.nan:>14.1f}%")

    print("\n" + "═" * W_)
    print("3 · DISCESA PER DISCESA: dove cade il PRIMO segnale?")
    print("   NELLA ZONA = entro 3 gg dal minimo vero · PRESTO = più di 3 gg prima (scende ancora) · TARDI = dopo")
    print("   DISCESA FALSA = discesa mai tornata ai massimi entro un anno · SOPRA IL MINIMO = di quanto si entra sopra il minimo vero (caso tipico)")
    print("═" * W_)
    for per, (lo, hi) in (("SCOPERTA 2007-2016", DISC), ("VERIFICA 2017-2026 (dati mai visti)", VAL)):
        X = A[(A["year"] >= lo) & (A["year"] <= hi)]
        XR = AR[(AR["year"] >= lo) & (AR["year"] <= hi)]
        print(f"\n   {per}")
        print(f"   {'segnale':<34}{'discese con':>10}{'segnali':>9}{'NELLA ZONA':>12}{'PRESTO':>11}{'TARDI':>9}{'DISC. FALSA':>13}{'SOPRA MINIMO':>14}")
        print(f"   {'':<34}{'segnale':>10}{'/discesa':>9}")
        judge(X, X["ddM"] >= 1.0, "primo giorno di discesa (a caso)")
        judge(X, X["dot"] == 1, "puntino attuale")
        for kk in range(2, len(chosen) + 1):
            judge(X, X["score"] >= kk, f"lista: almeno {kk} su {len(chosen)}")
            judge(X, (X["score"] >= kk) & (X["dot"] == 1), f"lista ≥{kk} + puntino")
        print(f"   {'— stessi segnali su dati RIMESCOLATI (effetto geometrico, da battere) —'}")
        judge(XR, XR["ddM"] >= 1.0, "CASUALE primo giorno")
        judge(XR, XR["dot"] == 1, "CASUALE puntino")
        for kk in range(2, len(chosen) + 1):
            judge(XR, XR["score"] >= kk, f"CASUALE lista ≥{kk}")
    print("\nLEGGERE: una lista funziona se nella VERIFICA il primo segnale cade NELLA ZONA molto più spesso del puntino, del 'primo")
    print("giorno' E della stessa lista sui dati RIMESCOLATI, con pochi PRESTO e poche DISCESE FALSE.")
    print("'segnali/discesa' vicino a 1 = un segnale per discesa, come vuoi tu.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
