"""
NEXUS Flow — CACCIA AL VANTAGGIO: quali giorni di un ritracciamento rendono PIÙ degli altri?
=========================================================================================
Confronto onesto: ogni candidato è misurato contro TUTTI i giorni di ritracciamento dello stesso periodo
(= "entrare a caso nel ritracciamento"). Si sceglie SOLO sul 2007-2016 e si giudica SOLO sul 2017-2026.

Idee nuove (dalla ricerca accademica sui rimbalzi, tutte calcolabili in TradingView):
  MERCATO      il calo è "di mercato" (S&P giù anch'esso, VIX alto) o "del titolo"?
  IDIOSINCR.   quanta parte del calo NON è spiegata dal mercato (beta)? → calo "suo" = più rischio che continui
  NOTIZIA      c'è stato uno shock (giorno da ≥ 3 movimenti tipici)? quanto del calo è avvenuto in apertura (gap)?
  VOLUME       il calo avviene con volumi in calo (prese di profitto) o in aumento (distribuzione)?
  FORZA        da quanto vicino al massimo a 52 settimane parte il calo? forza relativa 12 mesi contro l'S&P
  ESTREMI      ipervenduto di brevissimo (5 gg, RSI 2), giorni consecutivi in rosso, velocità del calo
  ASSORB.      puntino (sul minimo), barrette, oscillatore, chiusura nella candela
Uscita: rendimento a 21 e 42 giorni (chiusura → chiusura).
Uso:  python3 nxflow_vantaggio.py   (cartella NEXUS, venv attivo) · 5-10 minuti
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_spike import raw_osc
from nxflow_tech import load

warnings.filterwarnings("ignore")
VOL_LEN = 504
DISC, VAL = (2007, 2016), (2017, 2026)

FEAT = {
    "mkt_dd":   "MERCATO  S&P: discesa dal massimo 3 mesi",
    "mkt_r5":   "MERCATO  S&P: rendimento 5 giorni",
    "vix_pct":  "MERCATO  VIX: livello rispetto all'ultimo anno",
    "vix_jump": "MERCATO  VIX / sua media 20 giorni",
    "idio10":   "IDIOSINCR. calo 10 gg NON spiegato dal mercato (σ)",
    "mshare":   "IDIOSINCR. quota del calo dovuta al mercato",
    "shock10":  "NOTIZIA  giorno peggiore ultimi 10 gg (σ)",
    "gapshare": "NOTIZIA  quota del calo 10 gg avvenuta in apertura",
    "volTrend": "VOLUME   volume 10 gg / volume 50 gg prima",
    "prox52":   "FORZA    massimo 3 mesi / massimo 52 settimane",
    "rs12":     "FORZA    forza relativa 12 mesi vs S&P",
    "dist200":  "FORZA    distanza dalla media 200 (mov. mensili)",
    "ret5":     "ESTREMI  rendimento 5 gg (σ)",
    "rsi2":     "ESTREMI  RSI a 2 giorni",
    "downRun":  "ESTREMI  giorni consecutivi in rosso",
    "ddM":      "ESTREMI  profondità del calo (mov. mensili)",
    "speed":    "ESTREMI  velocità: profondità / radice dei giorni dal massimo",
    "histZ":    "ASSORB.  barrette CVD (z)",
    "oscZ":     "ASSORB.  oscillatore (z)",
    "clv":      "ASSORB.  chiusura nella candela (0 minimo, 1 massimo)",
}


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    tick = sorted(t for t in px if not t.startswith("^"))
    spxD = px["^GSPC"][~px["^GSPC"].index.duplicated()].sort_index()
    idx = spxD.index
    spx = spxD["Close"].astype(float)
    spr = spx.pct_change()
    vix = px["^VIX"][~px["^VIX"].index.duplicated()].sort_index()["Close"].astype(float).reindex(idx).ffill() if "^VIX" in px else pd.Series(np.nan, index=idx)
    M = pd.DataFrame({
        "mkt_dd": 1 - spx / spx.rolling(63).max(),
        "mkt_r5": spx / spx.shift(5) - 1,
        "vix_pct": vix.rolling(252).rank(pct=True),
        "vix_jump": vix / vix.rolling(20).mean(),
        "spx_r10": spx / spx.shift(10) - 1,
        "spx_mom": spx.shift(21) / spx.shift(252) - 1,
    }, index=idx)

    parts = []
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
        pull = (ddM >= 1.0)
        if pull.sum() < 50:
            continue
        try:
            oscR = raw_osc(d.dropna(subset=["Close"])).reindex(idx)
        except Exception:
            continue
        osd = oscR.rolling(50).std(ddof=0)
        rng = (h - l).replace(0, np.nan)
        clv = ((c - l) / rng).fillna(0.5)
        hist = ((2 * clv - 1) * v).rolling(21).sum()
        o1 = oscR.shift(1)
        absorbC = (hist < 0) & (((oscR < 0) & (oscR >= o1 - 0.1 * osd)) | ((o1 < 0) & (oscR > o1)) | (oscR >= 0))
        prevLow20 = l.shift(1).rolling(20).min()
        sweep = (l < prevLow20) & (c > prevLow20) & (clv >= 0.5)
        sigD = (pull & absorbC & sweep).values
        lv = l.values
        dot = np.zeros(len(idx), bool)
        lastI, lastL = -10 ** 9, np.inf
        for i in np.flatnonzero(sigD):
            if i - lastI >= 10 or lv[i] < lastL:
                dot[i] = True
                lastI, lastL = i, lv[i]
        beta = r.rolling(252).cov(spr) / spr.rolling(252).var()
        r10 = c / c.shift(10) - 1
        idio = r10 - beta * M["spx_r10"]
        ov = np.log(o / c.shift(1)).rolling(10).sum()
        tot = np.log(c / c.shift(10))
        dr = (r < 0).astype(int)
        downRun = dr.groupby((dr != dr.shift()).cumsum()).cumsum() * dr
        bars_hi = pd.Series(np.arange(len(idx)), index=idx) - pd.Series(np.where(h >= hi63, np.arange(len(idx)), np.nan), index=idx).ffill()
        sma200 = c.rolling(200).mean()
        F = pd.DataFrame({
            "mkt_dd": M["mkt_dd"], "mkt_r5": M["mkt_r5"], "vix_pct": M["vix_pct"], "vix_jump": M["vix_jump"],
            "idio10": idio / (sig * np.sqrt(10)),
            "mshare": (beta * M["spx_r10"] / r10).where(r10 < 0).clip(-2, 3),
            "shock10": (-r / sig).rolling(10).max(),
            "gapshare": (ov / tot).where(tot < 0).clip(-2, 3),
            "volTrend": v.rolling(10).mean() / v.shift(10).rolling(50).mean(),
            "prox52": hi63 / h.rolling(252).max(),
            "rs12": (c.shift(21) / c.shift(252) - 1) - M["spx_mom"],
            "dist200": (c / sma200 - 1) / oscM,
            "ret5": (c / c.shift(5) - 1) / (sig * np.sqrt(5)),
            "rsi2": rsi(c, 2),
            "downRun": downRun,
            "ddM": ddM,
            "speed": ddM / np.sqrt(bars_hi.clip(lower=1)),
            "histZ": hist / hist.rolling(100).std(),
            "oscZ": oscR / osd,
            "clv": clv,
        }, index=idx)
        F["dot"] = dot
        F["r21"] = c.shift(-21) / c - 1
        F["r42"] = c.shift(-42) / c - 1
        F["year"] = idx.year
        F["t"] = t
        keep = pull.values & F["r42"].notna().values & sig.notna().values
        parts.append(F[keep].astype({c_: "float32" for c_ in FEAT}))
        if k % 50 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()
    A = pd.concat(parts, ignore_index=True)
    A = A.replace([np.inf, -np.inf], np.nan)
    D = A[(A["year"] >= DISC[0]) & (A["year"] <= DISC[1])]
    V = A[(A["year"] >= VAL[0]) & (A["year"] <= VAL[1])]
    print(f"Giorni di ritracciamento: scoperta {len(D):,} · verifica {len(V):,}")
    W = 150

    # ── 1 · caratteristica per caratteristica (quintili) ───────────────
    print("\n" + "═" * W)
    print("1 · RENDIMENTO A 42 GIORNI PER QUINTILE, MENO LA MEDIA DI TUTTI I GIORNI DI RITRACCIAMENTO (punti %)")
    print("   Q1 = valori più bassi · Q5 = più alti · 'anni' = in quanti anni il quintile migliore ha battuto la media")
    print("═" * W)
    print(f"{'caratteristica':<52}{'2007-2016: Q1    Q2    Q3    Q4    Q5':>40}{'anni':>7}  │{'2017-2026: Q1    Q2    Q3    Q4    Q5':>40}")
    rules = []
    for f, name in FEAT.items():
        x = D[f]
        if x.notna().sum() < 5000:
            continue
        cuts = np.nanquantile(x, [0.2, 0.4, 0.6, 0.8])
        def qrow(X):
            q = np.digitize(X[f], cuts)
            q = np.where(X[f].isna(), -1, q)
            m = X["r42"].mean()
            return [(X["r42"][q == i].mean() - m) * 100 for i in range(5)], q
        exD, qD = qrow(D)
        exV, qV = qrow(V)
        best = int(np.argmax([exD[0], exD[4]]) * 4)          # coda migliore: Q1 o Q5
        yrs = D.assign(q=qD).groupby("year").apply(lambda g: g["r42"][g["q"] == best].mean() > g["r42"].mean())
        yshare = yrs.mean()
        mark = "★" if (exD[best] > 0.8 and exV[best] > 0.4 and yshare >= 0.6) else " "
        print(f"{mark}{name:<51}" + "".join(f"{e:>+6.1f}" for e in exD) + f"{yshare * 100:>6.0f}%  │" + "".join(f"{e:>+6.1f}" for e in exV))
        if exD[best] > 0.8 and yshare >= 0.6:
            lo, hi = (-np.inf, cuts[0]) if best == 0 else (cuts[3], np.inf)
            rules.append((f, name, lo, hi, exD[best]))
    print("★ = migliora in scoperta (≥ +0,8 p., in almeno 6 anni su 10) E nella verifica (≥ +0,4 p.)")

    # ── 2 · punteggio: regole scelte SOLO sulla scoperta ──────────────
    print("\n" + "═" * W)
    print("2 · REGOLE SCELTE SUL 2007-2016 (coda migliore di ogni caratteristica)")
    print("═" * W)
    for f, name, lo, hi, ex in rules:
        rng_ = f"≤ {hi:.3g}" if np.isinf(lo) else f"≥ {lo:.3g}"
        print(f"   {name:<55} {rng_:<12} (scoperta {ex:+.1f} p.)")
    def score(X):
        s = np.zeros(len(X), int)
        for f, _, lo, hi, _ in rules:
            s += ((X[f] >= lo) & (X[f] <= hi)).fillna(False).values.astype(int)
        return s
    D = D.assign(score=score(D))
    V = V.assign(score=score(V))

    def table(X, title):
        base21, base42 = X["r21"].mean(), X["r42"].mean()
        nT, yrs = X["t"].nunique(), X["year"].nunique()
        print(f"\n   {title}   (riferimento: un giorno qualsiasi di ritracciamento = {base42 * 100:+.2f}% a 42 gg, {(X['r42'] > 0).mean() * 100:.0f}% in guadagno)")
        print(f"   {'gruppo':<34}{'al titolo/anno':>15}{'21g':>8}{'42g':>9}{'±':>6}{'in guad.':>10}{'peggior10%':>12}{'VANTAGGIO 42g':>16}{'anni migliori':>15}")
        maxS = int(X["score"].max())
        for who, mask in [("tutti i giorni", np.ones(len(X), bool)), ("puntino", X["dot"].values.astype(bool))]:
            for sMin in range(0, maxS + 1):
                m = mask & (X["score"].values >= sMin)
                Y = X[m]
                if len(Y) < 30:
                    continue
                err = 1.96 * Y["r42"].std() / np.sqrt(len(Y))
                yb = Y.groupby("year")["r42"].mean() > X.groupby("year")["r42"].mean().reindex(Y.groupby("year").size().index)
                lab = f"{who} · punteggio ≥ {sMin}"
                print(f"   {lab:<34}{len(Y) / nT / yrs:>15.2f}{Y['r21'].mean() * 100:>+7.1f}%{Y['r42'].mean() * 100:>+8.2f}%{err * 100:>6.1f}"
                      f"{(Y['r42'] > 0).mean() * 100:>9.0f}%{Y['r42'].quantile(0.1) * 100:>+11.1f}%{(Y['r42'].mean() - base42) * 100:>+14.2f} p.{yb.mean() * 100:>13.0f}%")

    print("\n" + "═" * W)
    print("3 · IL PUNTEGGIO ALLA PROVA")
    print("═" * W)
    table(D, "SCOPERTA 2007-2016 (qui sono state scelte le regole: è ottimista per costruzione)")
    table(V, "VERIFICA 2017-2026 (dati mai visti: QUESTA è la stima vera)")
    print("\nLEGGERE: conta solo la VERIFICA. Un vantaggio è vero se è positivo, più grande del suo ±, e 'anni migliori' ≥ 60-70%.")
    print("Il ± è ottimista (segnali vicini si somigliano): fidati di vantaggi chiaramente più grandi.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
