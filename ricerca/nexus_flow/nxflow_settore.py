"""
NEXUS Flow — IL CALO RISPETTO AL SETTORE
=======================================
Idea (ricerca accademica: "industry-relative reversal"): un titolo che scende PIÙ del suo settore SENZA una notizia
(nessun gap enorme) tende a rientrare; uno che scende INSIEME al settore segue il ciclo del settore; uno che scende per
una notizia (gap enorme) tende a continuare.
Il settore di ogni titolo viene da Wikipedia (classificazione GICS dell'S&P 500, scaricata una volta in svolta_cache).
L'indice di settore è la media dei titoli dello stesso settore, ESCLUSO il titolo stesso.

1) Caratteristica per caratteristica (quintili): rendimento a 42 gg e 6 mesi rispetto a un giorno qualsiasi di
   ritracciamento dei titoli tipo NEXUS · 2007-2016 e 2017-2026 · in quanti anni il quintile migliore batte la media
2) Le 4 situazioni: calo PIÙ / NON PIÙ del settore × CON / SENZA notizia
3) Il triangolo FINE PANICO (stessa regola dell'indicatore) da solo e insieme alla condizione di settore, discesa per
   discesa: nella zona del minimo / troppo presto / discesa falsa / rendimento contro il caso
Uso:  python3 nxflow_settore.py   (cartella NEXUS, venv attivo) · 3-8 minuti (la prima volta scarica i settori)
"""

import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_tech import load

warnings.filterwarnings("ignore")
VOL_LEN = 504
ZONE = 3
PERIODS = (("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
CACHE = os.path.join("svolta_cache", "settori.pkl")


def sectors():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    import requests
    from bs4 import BeautifulSoup
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    table = BeautifulSoup(html, "html.parser").find("table", {"id": "constituents"})
    head = [th.get_text(strip=True) for th in table.find("tr").find_all("th")]
    iS = next(i for i, h in enumerate(head) if "Sector" in h)
    iI = next(i for i, h in enumerate(head) if "Sub-Industry" in h or "Sub-industry" in h)
    out = {}
    for tr in table.find_all("tr")[1:]:
        td = tr.find_all("td")
        if len(td) > max(iS, iI):
            out[td[0].get_text(strip=True).replace(".", "-")] = (td[iS].get_text(strip=True), td[iI].get_text(strip=True))
    os.makedirs("svolta_cache", exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(out, fh)
    return out


def main():
    t0 = time.time()
    sect = sectors()
    print(f"Settori: {len(sect)} titoli classificati in {len(set(v[0] for v in sect.values()))} settori")
    data = load()
    px = data["px"]
    tick = sorted(t for t in px if not t.startswith("^") and t in sect)
    M = px["^GSPC"][~px["^GSPC"].index.duplicated()].sort_index()
    idx = M.index
    N = len(idx)
    spx = M["Close"].astype(float)
    spr = spx.pct_change()
    vix = px["^VIX"][~px["^VIX"].index.duplicated()].sort_index()["Close"].astype(float).reindex(idx).ffill()
    vixPct = vix.rolling(252).rank(pct=True)
    vixOff5 = (vix / vix.rolling(5).max()).values
    spxDD = 1 - spx / spx.rolling(63).max()
    spx10 = spx / spx.shift(10) - 1

    F = {t: px[t][~px[t].index.duplicated()].sort_index().reindex(idx) for t in tick}
    C = pd.DataFrame({t: F[t]["Close"].astype(float) for t in tick})
    L = np.log(C / C.shift(1))
    r_mom = (C.shift(21) / C.shift(252) - 1).rank(axis=1, pct=True)
    # somme di settore (per escludere il titolo stesso)
    secOf = {t: sect[t][0] for t in tick}
    secSum, secCnt = {}, {}
    for s in set(secOf.values()):
        mem = [t for t in tick if secOf[t] == s]
        secSum[s] = L[mem].sum(axis=1, min_count=1).fillna(0.0)
        secCnt[s] = L[mem].notna().sum(axis=1)
    print("Calcolo titolo per titolo…")

    rows = []
    epRows = []
    eid = 0
    for k, t in enumerate(tick, 1):
        d = F[t]
        if d["Close"].notna().sum() < VOL_LEN + 400:
            continue
        o, h, l, c, v = (d[x].astype(float) for x in ("Open", "High", "Low", "Close", "Volume"))
        s = secOf[t]
        lt = L[t]
        exL = ((secSum[s] - lt.fillna(0.0)) / (secCnt[s] - lt.notna().astype(int)).replace(0, np.nan))
        r = c.pct_change()
        sig = r.rolling(VOL_LEN, min_periods=VOL_LEN).std()
        oscM = sig * np.sqrt(21)
        hi63 = h.rolling(63).max()
        ddM = (1 - c / hi63) / oscM
        pull = (ddM >= 1.0).values
        rel10 = (lt - exL).rolling(10).sum() / (sig * np.sqrt(10))
        rel20 = (lt - exL).rolling(20).sum() / (sig * np.sqrt(20))
        secIdx = exL.cumsum()
        secDD = (1 - np.exp(secIdx - secIdx.rolling(63).max()))
        relDD = (1 - c / hi63) - secDD                                          # quanto è sceso il titolo IN PIÙ del settore
        gap = ((o / c.shift(1) - 1) / sig)
        shock = (-np.minimum(gap, r / sig)).rolling(10).max()                   # peggior giorno o gap degli ultimi 10 gg (σ)
        # triangolo fine panico (come l'indicatore)
        beta = r.rolling(252).cov(spr) / spr.rolling(252).var()
        r10 = c / c.shift(10) - 1
        msh = (beta * spx10 / r10).where(r10 < 0)
        atrR = (h - l).rolling(5).mean() / (h - l).rolling(50).mean()
        v50 = v.rolling(50).mean()
        dna = ((msh >= 0.31).astype(int) + (vixPct >= 0.869).astype(int) + (atrR >= 1.15).astype(int)
               + (v / v50 >= 0.961).astype(int) + (spxDD >= 0.025).astype(int) + (v.rolling(5).max() / v50 >= 1.31).astype(int))
        panRec = (dna >= 4).astype(int).rolling(10).max().fillna(0).values.astype(bool)
        tcond = pull & panRec & (np.nan_to_num(vixOff5, nan=9) <= 0.90) & (c > h.shift(1)).values
        sma200 = c.rolling(200).mean()
        tr_r = np.log(c).rolling(126).corr(pd.Series(np.arange(N, dtype=float), index=idx)).shift(63).values
        healthy63 = ((c.shift(63) > sma200.shift(63)) & (sma200.shift(63) > sma200.shift(84))).fillna(False).values
        univ = (np.nan_to_num(r_mom[t].values) >= 0.7) & (np.nan_to_num(tr_r, nan=-1) >= 0.7) & healthy63
        cv, hv, lv, sg = c.values, h.values, l.values, sig.values
        tri = np.zeros(N, bool)
        armed, fLow = True, np.nan
        for i in range(N):
            if not pull[i]:
                armed, fLow = True, np.nan
            if tcond[i] and (armed or (not np.isnan(fLow) and not np.isnan(sg[i]) and lv[i] < fLow * (1 - 2 * sg[i]))):
                tri[i] = True
                armed, fLow = False, lv[i]
        c42 = np.r_[cv[42:], np.full(42, np.nan)] / cv - 1
        c126 = np.r_[cv[126:], np.full(126, np.nan)] / cv - 1
        yrs = idx.year.values
        R10, R20, RDD, SDD, SH = rel10.values, rel20.values, relDD.values, secDD.values, shock.values
        for i in np.flatnonzero(pull & univ & ~np.isnan(c42) & ~np.isnan(sg)):
            rows.append((yrs[i], t, R10[i], R20[i], RDD[i], SDD[i], SH[i], bool(tri[i]), c42[i], c126[i]))
        # discese (per il giudizio "discesa per discesa")
        i = VOL_LEN
        ddv = ddM.values
        while i < N - 1:
            if not (ddv[i] >= 1.0) or np.isnan(sg[i]):
                i += 1
                continue
            st = i
            while st > 0 and hv[st] < hi63.values[i]:
                st -= 1
            top = hv[st]
            e = i
            while e < N - 1 and e - st < 252 and hv[e] < top:
                e += 1
            rec = hv[e] >= top
            tLow = st + int(np.nanargmin(lv[st:e + 1]))
            if univ[i] or univ[st]:
                end = min(tLow + 15, e) if rec else e
                for j in range(i, end + 1):
                    if tri[j]:
                        epRows.append((eid, yrs[st], int(rec), j - tLow, cv[j] / lv[tLow] - 1, R20[j], RDD[j], SDD[j], SH[j], c42[j], c126[j]))
                eid += 1
            i = e + 1
        if k % 50 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()
    A = pd.DataFrame(rows, columns=["year", "t", "rel10", "rel20", "relDD", "secDD", "shock", "tri", "r42", "r126"])
    E = pd.DataFrame(epRows, columns=["eid", "year", "rec", "rel", "above", "rel20", "relDD", "secDD", "shock", "r42", "r126"])
    print(f"Giorni di ritracciamento di titoli tipo NEXUS: {len(A):,} · triangoli nelle discese: {len(E):,}")
    W = 150

    FE = {"rel10": "calo 10 gg rispetto al settore (σ; negativo = peggio del settore)",
          "rel20": "calo 20 gg rispetto al settore (σ)",
          "relDD": "discesa dal massimo IN PIÙ del settore (punti %)",
          "secDD": "discesa del SETTORE dal suo massimo 3 mesi",
          "shock": "notizia: peggior giorno o gap ultimi 10 gg (σ)"}
    print("\n" + "═" * W)
    print("1 · RENDIMENTO PER QUINTILE MENO LA MEDIA DI TUTTI I GIORNI DI RITRACCIAMENTO (punti %) · Q1 = valori più bassi")
    print("═" * W)
    cuts_all = {}
    for f, name in FE.items():
        D = A[(A["year"] <= 2016)]
        cuts = np.nanquantile(D[f], [0.2, 0.4, 0.6, 0.8])
        cuts_all[f] = cuts
        print(f"\n   {name}")
        for per, lo, hi in PERIODS:
            X = A[(A["year"] >= lo) & (A["year"] <= hi)]
            q = np.digitize(X[f], cuts)
            q = np.where(X[f].isna(), -1, q)
            ex42 = [(X["r42"][q == j].mean() - X["r42"].mean()) * 100 for j in range(5)]
            ex126 = [(X["r126"][q == j].mean() - X["r126"].mean()) * 100 for j in range(5)]
            yrs_best = X.assign(q=q).groupby("year").apply(lambda g: g["r42"][g["q"] == 0].mean() > g["r42"].mean()).mean()
            print(f"     {per}  42 gg: " + " ".join(f"{e:+5.1f}" for e in ex42) + f"   │ 6 mesi: " + " ".join(f"{e:+5.1f}" for e in ex126)
                  + f"   │ Q1 batte la media in {yrs_best * 100:.0f}% degli anni")

    print("\n" + "═" * W)
    print("2 · LE 4 SITUAZIONI (soglie fissate sul 2007-2016) · rendimento meno la media dei giorni di ritracciamento")
    print("   PIÙ DEL SETTORE = calo 20 gg nel 30% peggiore rispetto al settore · NOTIZIA = un giorno/gap ≥ 3 movimenti tipici")
    print("═" * W)
    thR = np.nanquantile(A[A["year"] <= 2016]["rel20"], 0.3)
    for per, lo, hi in PERIODS:
        X = A[(A["year"] >= lo) & (A["year"] <= hi)]
        b42, b126 = X["r42"].mean(), X["r126"].mean()
        print(f"\n   {per}   (soglia 'più del settore': {thR:.2f} σ)")
        for lab, m in (("scende CON il settore · senza notizia", (X["rel20"] > thR) & (X["shock"] < 3)),
                       ("scende CON il settore · con notizia", (X["rel20"] > thR) & (X["shock"] >= 3)),
                       ("scende PIÙ del settore · SENZA notizia", (X["rel20"] <= thR) & (X["shock"] < 3)),
                       ("scende PIÙ del settore · con notizia", (X["rel20"] <= thR) & (X["shock"] >= 3))):
            Y = X[m]
            if len(Y) < 50:
                continue
            print(f"     {lab:<42} quota {len(Y) / len(X) * 100:4.0f}% │ 42 gg {(Y['r42'].mean() - b42) * 100:+5.1f} p. (in guad. {(Y['r42'] > 0).mean() * 100:.0f}%)"
                  f" │ 6 mesi {(Y['r126'].mean() - b126) * 100:+5.1f} p. │ peggior 10% a 6 mesi {Y['r126'].quantile(0.1) * 100:+6.1f}%")

    print("\n" + "═" * W)
    print("3 · TRIANGOLO FINE PANICO + SETTORE (primo triangolo di ogni discesa)")
    print("═" * W)
    first = E.sort_values(["eid", "rel"]).groupby("eid").head(1)
    for per, lo, hi in PERIODS:
        X = first[(first["year"] >= lo) & (first["year"] <= hi)]
        Ab = A[(A["year"] >= lo) & (A["year"] <= hi)]
        b42, b126 = Ab["r42"].mean(), Ab["r126"].mean()
        print(f"\n   {per}   {'segnale':<46}{'n':>6}{'NELLA ZONA':>12}{'PRESTO':>9}{'DISC.FALSA':>12}{'vs caso 42g':>13}{'vs caso 6m':>12}")
        for lab, m in (("triangolo (tutti)", np.ones(len(X), bool)),
                       ("triangolo · titolo PIÙ giù del settore", (X["rel20"] <= thR).values),
                       ("triangolo · titolo CON il settore", (X["rel20"] > thR).values),
                       ("triangolo · più giù del settore, senza notizia", ((X["rel20"] <= thR) & (X["shock"] < 3)).values),
                       ("triangolo · con notizia recente", (X["shock"] >= 3).values)):
            Y = X[m]
            if len(Y) < 30:
                print(f"            {lab:<46}{len(Y):>6}   troppo pochi casi")
                continue
            fals = (Y["rec"] == 0).mean()
            Yr = Y[Y["rec"] == 1]
            inz = (Yr["rel"].abs() <= ZONE).mean() * (1 - fals)
            early = (Yr["rel"] < -ZONE).mean() * (1 - fals)
            print(f"            {lab:<46}{len(Y):>6}{inz * 100:>11.0f}%{early * 100:>8.0f}%{fals * 100:>11.0f}%"
                  f"{(Y['r42'].mean() - b42) * 100:>+11.1f}p{(Y['r126'].mean() - b126) * 100:>+11.1f}p")
    print("\nLEGGERE: l'idea del settore vale se 'PIÙ del settore · SENZA notizia' rende più del caso in ENTRAMBI i periodi e")
    print("in più della metà degli anni, e se con il triangolo migliora zona / presto / discese false rispetto al triangolo da solo.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
