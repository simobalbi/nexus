"""
NEXUS Flow — DISCESE A ZIGZAG: un pallino oro per OGNI discesa vera
Problema trovato su Microsoft: una "discesa" finiva solo con un nuovo massimo dei 3 mesi, quindi in uno zigzag
ribassista di 8 mesi (tre minimi decrescenti) usciva UN solo pallino oro.
Correzione testata qui: la discesa riparte da capo quando il prezzo RIMBALZA dal fondo di almeno R oscillazioni
mensili del titolo (un rimbalzo vero). La discesa successiva si misura dal massimo del rimbalzo.
Così in uno zigzag con tre minimi possono uscire tre pallini oro.

Varianti confrontate (tutto il resto identico al pallino testato):
  · ORIGINALE              discesa = fino al nuovo massimo dei 3 mesi · barrette sotto −0,5
  · ZIGZAG R=0.75/1.0/1.5  la discesa riparte dopo un rimbalzo di R oscillazioni mensili
  · con barrette −0,5 e −0,3
  · PICCOLO SOLO SENZA ORO il pallino piccolo mostrato solo se nella discesa non è ancora uscito l'oro
Misure: quanti minimi veri vengono presi (copertura), pallini per anno, precisione, rischio, rendimento.
Più la diagnosi di Microsoft degli ultimi 2 anni con la variante consigliata.

Uso:  python3 nxflow_swing.py   (cartella NEXUS, venv attivo)
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_tech import DEF, SPLIT, TECH, load, prepare
from nxflow_svolta import DISCOVERY, momentum_ranks

warnings.filterwarnings("ignore")

VARIANTS = [("ORIGINALE", None, -0.5), ("ORIGINALE barrette −0.3", None, -0.3),
            ("ZIGZAG R=0.75", 0.75, -0.5), ("ZIGZAG R=1.0", 1.0, -0.5), ("ZIGZAG R=1.5", 1.5, -0.5),
            ("ZIGZAG R=0.75 barrette −0.3", 0.75, -0.3), ("ZIGZAG R=1.0 barrette −0.3", 1.0, -0.3),
            ("ZIGZAG R=1.5 barrette −0.3", 1.5, -0.3)]


def run(S, R, bars):
    """Pallini oro (primo per discesa) e piccoli (solo se l'oro non è ancora uscito nella discesa)."""
    c, l, h = S["c"], S["l"], S["h"]
    n = len(c)
    sig = S["sig"]
    osc = sig * np.sqrt(21)
    hi3 = S["hi"]
    o, o1, o2 = S["oscS"], S["osc1"], S["osc2"]
    hist, hist1, hist3 = S["histS"], S["hist1"], S["hist3"]
    oLo5 = S["oscMin5"]
    gold = np.zeros(n, bool)
    small = np.zeros(n, bool)
    legLow = np.nan
    swingHi = np.nan
    firstDone = False
    lowOscPrev = np.nan
    lastS = -999
    for i in range(n):
        if np.isnan(sig[i]) or np.isnan(hi3[i]):
            continue
        newhi = h[i] >= hi3[i]
        reset = newhi
        if R is not None and not np.isnan(legLow) and c[i] >= legLow * (1 + R * osc[i]):
            reset = True
        if reset or np.isnan(legLow):
            legLow, swingHi, firstDone, lowOscPrev = l[i], h[i], False, o[i]
            continue
        swingHi = max(swingHi, h[i])
        isNewLow = l[i] <= legLow
        legLow = min(legLow, l[i])
        ref = hi3[i] if R is None else swingHi
        inPull = 1 - c[i] / ref >= DEF["pull"] * osc[i]
        near = c[i] <= legLow * (1 + DEF["near"] * sig[i])
        up = o[i] > o1[i]
        f1 = up and o[i] - oLo5[i] >= DEF["rise"]
        f2 = up and o1[i] > o2[i] and hist1[i] <= bars
        f3 = up and o[i] - oLo5[i] >= 0.2 and hist[i] < hist3[i]
        if inPull and near and hist[i] <= bars and (f1 or f2 or f3) and not firstDone:
            gold[i] = True
            firstDone = True
        if (isNewLow and inPull and not firstDone and not np.isnan(lowOscPrev) and hist[i] <= bars
                and hist[i] <= hist3[i] and o[i] >= lowOscPrev - 0.1 and i - lastS >= 3):
            small[i] = True
            lastS = i
        if isNewLow:
            lowOscPrev = o[i]
    return gold, small


def pivots(S):
    """Minimi veri: il più basso di 10 giorni prima e 10 dopo, arrivato dopo una discesa di almeno 1 oscillazione."""
    l, h = S["l"], S["h"]
    s = pd.Series(l)
    is_min = (s == s.rolling(21, center=True).min()).values
    prevHi = pd.Series(h).rolling(30).max().shift(1).values
    with np.errstate(invalid="ignore"):
        drop = 1 - l / prevHi
        ok = is_min & (drop >= S["sig"] * np.sqrt(21))
    idx = np.flatnonzero(ok)
    return idx[(idx > 30) & (idx < len(l) - 10)]


def stat(e, fail, r42):
    if len(e) == 0:
        return "—"
    return (f"entro −2% {(e >= -0.02).mean() * 100:>3.0f}% │ entro −5% {(e >= -0.05).mean() * 100:>3.0f}% │ "
            f"mediana {np.median(e) * 100:>5.1f}% │ oltre −15% {(e < -0.15).mean() * 100:>3.0f}% │ "
            f"fallim. {fail.mean() * 100:>4.1f}% │ rend.2m {np.nanmedian(r42) * 100:>4.1f}%")


def main():
    t0 = time.time()
    data = load()
    px, sp = data["px"], data["sp"]
    rk = momentum_ranks(px, sp)
    disc = [t for t in DISCOVERY if t in px and t in TECH]
    others = [t for t in sp if t not in set(DISCOVERY) and t in px and t in TECH]
    print(f"Tecnologici: {len(disc)} in trend + {len(others)} altri")
    stocks = []
    for t in disc + others:
        S = prepare(t, px[t])
        if S is None:
            continue
        if t in disc:
            S["mask"] = np.ones(len(S["c"]), bool)
        else:
            if t not in rk:
                continue
            S["mask"] = rk[t].reindex(S["idx"]).values <= 100
        S["piv"] = pivots(S)
        stocks.append(S)

    W = 150
    res = {}
    for name, R, bars in VARIANTS:
        acc = {"g": [], "s": [], "cov_t": 0, "cov_g": 0, "cov_any": 0, "years": 0.0}
        for S in stocks:
            g, s = run(S, R, bars)
            m = S["mask"] & S["o"]["valid"]
            for arr, k in ((g, "g"), (s, "s")):
                ii = np.flatnonzero(arr & m)
                if len(ii):
                    acc[k].append(pd.DataFrame({"err": S["o"]["err"][ii], "fail": S["o"]["fail"][ii].astype(float),
                                                "r42": S["fwd"][42][ii], "year": S["year"][ii]}))
            acc["years"] += m.sum() / 252
            cg = np.r_[0, np.cumsum(g)]
            ca = np.r_[0, np.cumsum(g | s)]
            for p in S["piv"]:
                if not m[p]:
                    continue
                lo, hi = max(0, p - 10), p + 6
                acc["cov_t"] += 1
                acc["cov_g"] += (cg[hi] - cg[lo]) > 0
                acc["cov_any"] += (ca[hi] - ca[lo]) > 0
        res[name] = acc

    print("\n" + "═" * W)
    print("COPERTURA · su 100 minimi veri (fondo di 10 giorni prima e dopo, dopo una discesa di almeno 1 oscillazione),")
    print("quanti hanno un pallino da 10 giorni prima a 5 dopo · e quanti pallini oro escono per titolo all'anno")
    print("═" * W)
    for name, *_ in VARIANTS:
        a = res[name]
        G = pd.concat(a["g"]) if a["g"] else pd.DataFrame(columns=["err"])
        print(f"   {name:<30} │ minimi presi dall'ORO {a['cov_g'] / max(a['cov_t'], 1) * 100:>3.0f}% │ da ORO o PICCOLO "
              f"{a['cov_any'] / max(a['cov_t'], 1) * 100:>3.0f}% │ pallini oro per titolo all'anno {len(G) / max(a['years'], 1):.1f}")

    for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
        print("\n" + "═" * W)
        print(f"PRECISIONE · tecnologici {per}")
        print("═" * W)
        for name, *_ in VARIANTS:
            a = res[name]
            for k, lab in (("g", "ORO"), ("s", "piccolo senza oro")):
                if not a[k]:
                    continue
                X = pd.concat(a[k])
                X = X[f(X["year"])]
                print(f"   {name:<30} {lab:<18} {len(X):>5} │ {stat(X['err'].values, X['fail'].values, X['r42'].values)}")
            print()

    print("═" * W)
    print("MICROSOFT · ultimi 2 anni con ZIGZAG R=1.0 e barrette −0.3 (delta stimato dalla candela)")
    print("═" * W)
    if "MSFT" in px:
        S = prepare("MSFT", px["MSFT"])
        for name, R, bars in (("ORIGINALE", None, -0.5), ("ZIGZAG R=1.0 barrette −0.3", 1.0, -0.3)):
            g, s = run(S, R, bars)
            start = len(S["c"]) - 520
            gi = [i for i in np.flatnonzero(g) if i >= start]
            si = [i for i in np.flatnonzero(s) if i >= start]
            idx, cc = S["idx"], S["c"]
            gtxt = ", ".join("{:%d/%m/%y} ({:.0f})".format(idx[i], cc[i]) for i in gi) or "nessuno"
            stxt = ", ".join("{:%d/%m/%y} ({:.0f})".format(idx[i], cc[i]) for i in si) or "nessuno"
            print(f"   {name:<30} ORO: {gtxt}")
            print(f"   {'':<30} piccoli: {stxt}")
    print(f"\nFatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
