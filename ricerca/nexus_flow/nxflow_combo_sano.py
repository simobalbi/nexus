"""
NEXUS Flow — TRIANGOLO + NUVOLA INSIEME: quanto spesso è il minimo?
=================================================================
Domanda di Simone: se compaiono il TRIANGOLO di fine panico e la NUVOLA di assorbimento (= puntino "sul minimo")
a non più di 2 candele di distanza, quanto spesso quello è il minimo vero?
Il segnale "insieme" scatta il giorno in cui arriva il SECONDO dei due (prima non lo sai).
Confronto: primo giorno di discesa a caso · solo puntino/nuvola · solo triangolo · insieme (±1, ±2, ±5 candele).
Uso:  python3 nxflow_combo.py            → S&P 500
      python3 nxflow_combo.py tutti      → anche S&P 400 ed Europa (dai dati già scaricati in svolta_cache)
Sotto, il vecchio commento dello studio sul fine panico:

NEXUS Flow — SEGNALE DI FINE PANICO (senza obbligo di barrette rosse)
====================================================================
Idea di Simone (AMD, aprile 2025): paura altissima (VIX alle stelle, Paura & Avidità a terra, mercato che scende tutto)
e poi il panico che si sgonfia (linea bianca che risale, VIX che smette di salire) → minimo strutturale, anche se le
barrette CVD sono verdi. Il test sul DNA ha mostrato che le barrette NON distinguono i minimi; il panico di mercato sì.

Su tutte le discese dei titoli tipo NEXUS (2007-2026) confronta, DISCESA PER DISCESA, dove cade il PRIMO segnale:
  BASE       primo giorno di discesa · puntino attuale · DNA ≥ 4 (panico in corso)
  P1  DNA ≥ 4 + linea bianca (oscillatore) in risalita da 3 giorni
  P2  panico recente (DNA ≥ 4 negli ultimi 10 gg) + VIX sceso ≥ 10% dal suo massimo di 5 gg (il panico si sgonfia)
  P3  P2 + linea bianca in risalita
  P4  P2 + chiusura sopra il massimo di ieri (il prezzo gira)
  P5  VIX nel 10% più alto dell'anno negli ultimi 10 gg + VIX sceso ≥ 15% dal massimo di 10 gg + linea bianca in risalita
  P6  P5 + S&P sopra la media 200 (panico dentro un mercato rialzista, come aprile 2025… ma attenzione: ad aprile 2025
      l'S&P era SOTTO la media 200 → vedi P5 contro P6)
E poi i rendimenti a 21 / 42 / 126 giorni dal segnale contro un giorno qualsiasi di discesa.
Scelte fatte guardando la logica, non i dati: per questo si guardano INSIEME 2007-2016 e 2017-2026.
Uso:  python3 nxflow_panico.py   (cartella NEXUS, venv attivo) · 3-6 minuti
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_spike import raw_osc
from nxflow_tech import load

warnings.filterwarnings("ignore")
VOL_LEN = 504
ZONE = 3
PERIODS = (("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
SIGNALS = [
    ("first", "primo giorno di discesa (a caso)"),
    ("dot", "nuvola / puntino sul minimo (tutti)"),
    ("p4", "triangolo fine panico (tutti)"),
    ("c1", "INSIEME entro 1 candela"),
    ("c2", "INSIEME entro 2 candele"),
    ("c5", "insieme entro 5 candele (controllo)"),
]


FILTRO = False


def main():
    global FILTRO
    import os
    import pickle
    import sys
    data = load()
    FILTRO = True
    print("\n>>> SOLO SEGNALI CON L'S&P 500 (o lo STOXX) SOPRA LA MEDIA 200 E FUORI DA 2008, COVID 2020 E 2022 <<<")
    evaluate(data["px"], "^GSPC", "S&P 500 · mercato sano")
    if len(sys.argv) > 1 and sys.argv[1] == "tutti":
        for name, mkts, title in (("sp400", ["^GSPC"], "S&P 400 (medie aziende USA)"), ("europa", ["^STOXX", "^STOXX50E"], "EUROPA")):
            path = os.path.join("svolta_cache", f"allarga_{name}.pkl")
            if not os.path.exists(path):
                print(f"{title}: dati non trovati ({path}), salto")
                continue
            with open(path, "rb") as fh:
                px = pickle.load(fh)
            mkt = next((m for m in mkts if m in px and len(px[m]) > 3000), mkts[-1])
            ok = {t: px[t] for t in px if t.startswith("^") or len(px[t]) > 1500}
            evaluate(ok, mkt, f"{title} · mercato {mkt} · mercato sano")


def evaluate(px, mkt="^GSPC", title="S&P 500"):
    """Valuta i segnali su un insieme di titoli; mkt = indice di mercato di riferimento (beta, discesa del mercato, media 200)."""
    t0 = time.time()
    print("\n" + "█" * 160)
    print(f"UNIVERSO: {title}")
    print("█" * 160)
    tick = sorted(t for t in px if not t.startswith("^"))
    spxD = px[mkt][~px[mkt].index.duplicated()].sort_index()
    idx = spxD.index
    N = len(idx)
    spx = spxD["Close"].astype(float)
    spr = spx.pct_change()
    if "^VIX" not in px:
        raise SystemExit("Manca il VIX nei dati scaricati.")
    vix = px["^VIX"][~px["^VIX"].index.duplicated()].sort_index()["Close"].astype(float).reindex(idx).ffill()
    vixPct = vix.rolling(252).rank(pct=True)
    vixOff5 = (vix / vix.rolling(5).max()).values            # 1 = sul picco, 0,9 = sceso del 10%
    vixOff10 = (vix / vix.rolling(10).max()).values
    vixTop10 = (vixPct.rolling(10).max() >= 0.90).values
    spxDD = (1 - spx / spx.rolling(63).max()).values
    spxUp = (spx > spx.rolling(200).mean()).values
    # mercato "in cui Simone entrerebbe": indice sopra la media 200 e fuori dalle grandi crisi
    crisi = np.zeros(N, bool)
    for a, b in (("2007-10-09", "2009-03-31"), ("2020-02-19", "2020-04-30"), ("2022-01-03", "2022-10-31")):
        crisi |= (idx >= pd.Timestamp(a)) & (idx <= pd.Timestamp(b))
    okMkt = spxUp & ~crisi
    spx10 = spx / spx.shift(10) - 1
    closes = pd.DataFrame({t: px[t][~px[t].index.duplicated()].sort_index()["Close"].astype(float).reindex(idx) for t in tick})
    r_mom = (closes.shift(21) / closes.shift(252) - 1).rank(axis=1, pct=True)

    rows = []
    eid = 0
    for k, t in enumerate(tick, 1):
        d = px[t][~px[t].index.duplicated()].sort_index().reindex(idx)
        if d["Close"].notna().sum() < VOL_LEN + 400:
            continue
        o, h, l, c, v = (d[x].astype(float) for x in ("Open", "High", "Low", "Close", "Volume"))
        r = c.pct_change()
        sig = r.rolling(VOL_LEN, min_periods=VOL_LEN).std()
        oscM = sig * np.sqrt(21)
        hi63 = h.rolling(63).max()
        ddM = (1 - c / hi63) / oscM
        try:
            oscR = raw_osc(d.dropna(subset=["Close"])).reindex(idx)
        except Exception:
            continue
        osd = oscR.rolling(50).std(ddof=0)
        rng = (h - l).replace(0, np.nan)
        clv = ((c - l) / rng).fillna(0.5)
        hist = ((2 * clv - 1) * v).rolling(21).sum()
        o1 = oscR.shift(1)
        pull = (ddM >= 1.0)
        absorbC = (hist < 0) & (((oscR < 0) & (oscR >= o1 - 0.1 * osd)) | ((o1 < 0) & (oscR > o1)) | (oscR >= 0))
        prevLow20 = l.shift(1).rolling(20).min()
        sweep = (l < prevLow20) & (c > prevLow20) & (clv >= 0.5)
        sigD = (pull & absorbC & sweep).values
        lv = l.values
        dot = np.zeros(N, bool)
        lastI, lastL = -10 ** 9, np.inf
        for i in np.flatnonzero(sigD):
            if i - lastI >= 10 or lv[i] < lastL:
                dot[i] = True
                lastI, lastL = i, lv[i]
        # DNA del minimo (stesse soglie dell'indicatore)
        beta = r.rolling(252).cov(spr) / spr.rolling(252).var()
        r10 = c / c.shift(10) - 1
        msh = (beta * spx10 / r10).where(r10 < 0)
        atrR = (h - l).rolling(5).mean() / (h - l).rolling(50).mean()
        v50 = v.rolling(50).mean()
        dna = ((msh >= 0.31).astype(int) + (vixPct >= 0.869).astype(int) + (atrR >= 1.15).astype(int)
               + (v / v50 >= 0.961).astype(int) + (pd.Series(spxDD, index=idx) >= 0.025).astype(int)
               + (v.rolling(5).max() / v50 >= 1.31).astype(int)).values
        dna4 = dna >= 4
        dnaRecent = pd.Series(dna4, index=idx).rolling(10).max().fillna(0).values.astype(bool)
        oscUp = ((oscR - oscR.shift(3)) / osd >= 0.5).values
        upClose = (c > h.shift(1)).values
        p4 = dnaRecent & (vixOff5 <= 0.90) & upClose
        def near(a, b, k):
            """a oggi e b negli ultimi k giorni (oggi compreso): il segnale nasce col secondo dei due."""
            return a & (pd.Series(b, index=idx).rolling(k + 1, min_periods=1).max().values > 0)
        S = {
            "first": np.ones(N, bool),
            "dot": dot,
            "p4": p4,
            "c1": near(p4, dot, 1) | near(dot, p4, 1),
            "c2": near(p4, dot, 2) | near(dot, p4, 2),
            "c5": near(p4, dot, 5) | near(dot, p4, 5),
        }
        if FILTRO:
            for kk in S:
                S[kk] = S[kk] & okMkt
        tr_r = np.log(c).rolling(126).corr(pd.Series(np.arange(N, dtype=float), index=idx)).values
        sma200 = c.rolling(200).mean()
        healthy = ((c > sma200) & (sma200 > sma200.shift(21))).values
        mom = np.nan_to_num(r_mom[t].values)
        cv, hv, sg, ddv, hiv = c.values, h.values, sig.values, ddM.values, hi63.values
        c21 = np.r_[cv[21:], np.full(21, np.nan)] / cv - 1
        c42 = np.r_[cv[42:], np.full(42, np.nan)] / cv - 1
        c126 = np.r_[cv[126:], np.full(126, np.nan)] / cv - 1
        i = VOL_LEN
        while i < N - 1:
            if not (ddv[i] >= 1.0) or np.isnan(sg[i]):
                i += 1
                continue
            s = i
            while s > 0 and hv[s] < hiv[i]:
                s -= 1
            top = hv[s]
            okU = mom[s] >= 0.7 and np.nan_to_num(tr_r[s], nan=-1) >= 0.7 and healthy[s]
            e = i
            while e < N - 1 and e - s < 252 and hv[e] < top:
                e += 1
            rec = hv[e] >= top
            tLow = s + int(np.nanargmin(lv[s:e + 1]))
            lowP = lv[tLow]
            if okU:
                end = min(tLow + 15, e) if rec else e      # dopo il minimo guardo ancora 15 gg (segnali "tardi")
                for j in range(i, end + 1):
                    if not (ddv[j] >= 1.0) and j <= tLow:
                        continue
                    flags = [bool(S[key][j]) for key, _ in SIGNALS]
                    if any(flags):
                        a_, b_ = max(0, j - 3), min(N, j + 43)
                        seg = lv[a_:b_]
                        loc = bool(np.isfinite(seg).any() and abs(a_ + int(np.nanargmin(seg)) - j) <= 3)
                        rows.append([eid, idx.year[s], int(rec), j - tLow, cv[j] / lowP - 1, c21[j], c42[j], c126[j], bool(ddv[j] >= 1.0), loc, *flags])
                eid += 1
            i = e + 1
        if k % 50 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()
    A = pd.DataFrame(rows, columns=["eid", "year", "rec", "rel", "above", "r21", "r42", "r126", "pullday", "loc"] + [kk for kk, _ in SIGNALS])
    nEp = A["eid"].nunique()
    print(f"{title} · titoli {len(tick)} · discese di titoli tipo NEXUS: {nEp:,}")
    W = 160
    for per, lo, hi in PERIODS:
        X = A[(A["year"] >= lo) & (A["year"] <= hi)]
        nE = X["eid"].nunique()
        base = X[X["pullday"]]                                  # un giorno qualsiasi di ritracciamento
        b42, b126 = base["r42"].mean(), base["r126"].mean()
        print("\n" + "═" * W)
        print(f"{per}   ({nE:,} discese) · PRIMO segnale di ogni discesa · NELLA ZONA = entro 3 gg dal minimo vero")
        print("═" * W)
        print(f"{'segnale':<44}{'discese con':>12}{'NELLA ZONA':>12}{'PRESTO':>9}{'TARDI':>8}{'DISC.FALSA':>12}{'sopra min.':>12}"
              f"{'42g':>8}{'6 mesi':>9}{'vs caso 42g':>13}{'vs caso 6m':>12}{'MIN 2 MESI':>12}")
        for key, name in SIGNALS:
            Y = X[X[key]].sort_values(["eid", "rel"]).groupby("eid").head(1)
            if len(Y) < 20:
                print(f"{name:<44}{len(Y) / nE * 100:>11.0f}%   troppo pochi casi")
                continue
            fals = (Y["rec"] == 0)
            Yr = Y[~fals]
            inz = (Yr["rel"].abs() <= ZONE).mean()
            early = (Yr["rel"] < -ZONE).mean()
            late = (Yr["rel"] > ZONE).mean()
            print(f"{name:<44}{len(Y) / nE * 100:>11.0f}%{inz * (1 - fals.mean()) * 100:>11.0f}%{early * (1 - fals.mean()) * 100:>8.0f}%"
                  f"{late * (1 - fals.mean()) * 100:>7.0f}%{fals.mean() * 100:>11.0f}%{Yr['above'].median() * 100:>11.1f}%"
                  f"{Y['r42'].mean() * 100:>+7.1f}%{Y['r126'].mean() * 100:>+8.1f}%{(Y['r42'].mean() - b42) * 100:>+11.1f}p{(Y['r126'].mean() - b126) * 100:>+11.1f}p{Y['loc'].mean() * 100:>11.0f}%")
        print("   (NELLA ZONA + PRESTO + TARDI + DISC.FALSA = 100% delle discese con segnale)")
    print("MIN 2 MESI = il segnale cade entro 3 giorni dal prezzo più basso dei 2 mesi successivi (minimo locale, anche se non è il minimo finale)")
    print("\nLEGGERE: il segnale ideale ha molta ZONA, poco PRESTO, poche DISCESE FALSE, e rende più del caso a 42 gg e 6 mesi,")
    print("in ENTRAMBI i periodi. TARDI non è un disastro: vuol dire entrare poco dopo il minimo ('sopra min.' dice quanto).")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
