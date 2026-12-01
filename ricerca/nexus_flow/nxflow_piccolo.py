"""
NEXUS Flow — PALLINO PICCOLO (assorbimento sui nuovi minimi) + COPERTURA + DIAGNOSI MICROSOFT

PALLINO PICCOLO: esce OGNI VOLTA che, durante un ritracciamento,
  · il prezzo fa un nuovo minimo della discesa
  · le barrette sono rosse (sotto −0,5) e più rosse di 3 giorni fa (le vendite aumentano)
  · la linea NON fa un nuovo minimo: è almeno al livello che aveva al minimo precedente (tolleranza 0,1)
  · (al massimo uno ogni 3 giorni)
  = "si vende di più, il prezzo scende ancora, ma la pressione sul prezzo non aumenta"

Domande:
  1. COPERTURA   su 100 ritracciamenti, in quanti esce il pallino oro? e quello piccolo?
  2. PRECISIONE  il pallino piccolo è più preciso di un nuovo minimo qualsiasi della discesa (senza volume)?
  3. CONFLUENZA  pallino piccolo che arriva DOPO un pallino oro, più in basso: prende il fondo più spesso?
  4. MICROSOFT   discesa per discesa negli ultimi 2 anni: zona, pallino oro, pallini piccoli, e perché non escono

Uso (cartella NEXUS, venv attivo):
    python3 nxflow_piccolo.py
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_tech import DEF, SPLIT, TECH, dots, load, prepare
from nxflow_svolta import DISCOVERY, momentum_ranks

warnings.filterwarnings("ignore")

TOL = 0.1
COOL = 3


def small_dots(S, bars=DEF["bars"]):
    c, l, h = S["c"], S["l"], S["h"]
    n = len(c)
    osc, hist = S["oscS"], S["histS"]
    with np.errstate(invalid="ignore"):
        inPull = S["dd"] >= DEF["pull"] * S["sig"] * np.sqrt(21)
    newhi = h >= S["hi"]
    legLow = S["legLow"]
    out = np.zeros(n, bool)
    price = np.zeros(n, bool)
    lowOscPrev = np.nan
    lastS = -999
    lastP = -999
    for i in range(n):
        if newhi[i]:
            lowOscPrev = osc[i]
            continue
        isNewLow = l[i] <= legLow[i]
        if isNewLow and inPull[i] and S["valid"][i]:
            if i - lastP >= COOL:
                price[i] = True
                lastP = i
            if (not np.isnan(lowOscPrev) and hist[i] <= bars and i >= 3 and hist[i] <= hist[i - 3]
                    and osc[i] >= lowOscPrev - TOL and i - lastS >= COOL):
                out[i] = True
                lastS = i
        if isNewLow:
            lowOscPrev = osc[i]
    return out, price


def rows(S, ii, kind):
    o = S["o"]
    return pd.DataFrame({"t": S["t"], "kind": kind, "year": S["year"][ii], "err": o["err"][ii],
                         "fail": o["fail"][ii].astype(float), "r42": S["fwd"][42][ii], "c": S["c"][ii], "i": ii,
                         "leg": S["leg"][ii]})


def stat(X):
    if len(X) == 0:
        return "     —"
    e = X["err"]
    return (f"{len(X):>6} │ entro −2% {(e >= -0.02).mean() * 100:>4.0f}% │ entro −5% {(e >= -0.05).mean() * 100:>4.0f}% │ "
            f"mediana scende {e.median() * 100:>5.1f}% │ oltre −15% {(e < -0.15).mean() * 100:>4.0f}% │ "
            f"fallim. {X['fail'].mean() * 100:>4.1f}% │ rend. 2 mesi {X['r42'].median() * 100:>5.1f}%")


def main():
    t0 = time.time()
    data = load()
    px, sp = data["px"], data["sp"]
    rk = momentum_ranks(px, sp)
    disc = [t for t in DISCOVERY if t in px and t in TECH]
    others = [t for t in sp if t not in set(DISCOVERY) and t in px and t in TECH]
    print(f"Tecnologici: {len(disc)} in trend + {len(others)} altri")
    allrows = []
    cov = {"legs": 0, "gold": 0, "small": 0, "either": 0}
    msft = None
    for t in disc + others + (["MSFT"] if "MSFT" in px and "MSFT" not in disc + others else []):
        S = prepare(t, px[t])
        if S is None:
            continue
        if t in disc or t == "MSFT":
            mask = np.ones(len(S["c"]), bool)
        else:
            if t not in rk:
                continue
            mask = rk[t].reindex(S["idx"]).values <= 100
        gold = dots(S, **DEF)
        small, price = small_dots(S)
        if t == "MSFT":
            msft = (S, gold, small)
        for arr, k in ((gold, "oro"), (small, "piccolo"), (price, "nuovo minimo")):
            ii = np.flatnonzero(arr & mask & S["o"]["valid"])
            if len(ii):
                allrows.append(rows(S, ii, k))
        with np.errstate(invalid="ignore"):
            inPull = (S["dd"] >= DEF["pull"] * S["sig"] * np.sqrt(21)) & mask & S["o"]["valid"]
        legs = np.unique(S["leg"][inPull])
        gl = set(S["leg"][gold & mask])
        sl = set(S["leg"][small & mask])
        cov["legs"] += len(legs)
        cov["gold"] += sum(1 for x in legs if x in gl)
        cov["small"] += sum(1 for x in legs if x in sl)
        cov["either"] += sum(1 for x in legs if x in gl or x in sl)
    D = pd.concat(allrows, ignore_index=True)

    # confluenza: pallino piccolo nella stessa discesa DOPO un pallino oro e a prezzo più basso
    G = D[D["kind"] == "oro"][["t", "leg", "i", "c"]].rename(columns={"i": "gi", "c": "gc"})
    P = D[D["kind"] == "piccolo"].merge(G, on=["t", "leg"], how="left")
    conf = P[(P["gi"].notna()) & (P["i"] > P["gi"]) & (P["c"] < P["gc"])]
    alone = P[P["gi"].isna()]

    W = 130
    print("\n" + "═" * W)
    print("1 · COPERTURA · su 100 ritracciamenti veri, in quanti esce il pallino")
    print("═" * W)
    L = max(cov["legs"], 1)
    print(f"   ritracciamenti: {cov['legs']} · con pallino ORO {cov['gold'] / L * 100:.0f}% · con pallino PICCOLO "
          f"{cov['small'] / L * 100:.0f}% · con almeno uno dei due {cov['either'] / L * 100:.0f}%")

    for per, m in (("2006-18", D["year"] < SPLIT), ("2019-26", D["year"] >= SPLIT)):
        print("\n" + "═" * W)
        print(f"2-3 · PRECISIONE E CONFLUENZA · tecnologici {per}")
        print("═" * W)
        X = D[m]
        print(f"   {'pallino ORO':<44} {stat(X[X['kind'] == 'oro'])}")
        print(f"   {'pallino PICCOLO (tutti)':<44} {stat(X[X['kind'] == 'piccolo'])}")
        print(f"   {'nuovo minimo qualsiasi (senza volume)':<44} {stat(X[X['kind'] == 'nuovo minimo'])}")
        cm = conf["year"] < SPLIT if per == "2006-18" else conf["year"] >= SPLIT
        am = alone["year"] < SPLIT if per == "2006-18" else alone["year"] >= SPLIT
        print(f"   {'PICCOLO dopo un ORO, più in basso':<44} {stat(conf[cm])}")
        print(f"   {'PICCOLO senza ORO nella discesa':<44} {stat(alone[am])}")

    print("\n" + "═" * W)
    print("4 · MICROSOFT · discese degli ultimi 2 anni (delta stimato dalla candela: su TradingView le barre recenti")
    print("    usano il delta orario reale, quindi i pallini possono cadere in giorni leggermente diversi)")
    print("═" * W)
    if msft is None:
        print("   MSFT non trovato nei dati")
    else:
        S, gold, small = msft
        idx = S["idx"]
        start = len(idx) - 520
        with np.errstate(invalid="ignore"):
            inPull = S["dd"] >= DEF["pull"] * S["sig"] * np.sqrt(21)
            nearLow = S["c"] <= S["legLow"] * (1 + DEF["near"] * S["sig"])
        zone = inPull & nearLow
        red = S["histS"] <= DEF["bars"]
        for lg in np.unique(S["leg"][start:]):
            ii = np.flatnonzero((S["leg"] == lg) & (np.arange(len(idx)) >= start))
            if not inPull[ii].any():
                continue
            j = ii[np.argmin(S["l"][ii])]
            depth = 1 - S["l"][j] / S["hi"][ii[0]] if not np.isnan(S["hi"][ii[0]]) else np.nan
            zd = ii[zone[ii]]
            print(f"\n   Discesa dal {idx[ii[0]]:%d/%m/%Y} · minimo {idx[j]:%d/%m/%Y} a {S['l'][j]:.1f} "
                  f"(−{depth * 100:.0f}% dal massimo) · oscillazione mensile {S['sig'][j] * np.sqrt(21) * 100:.1f}%")
            print(f"     giorni in zona: {len(zd)} · di cui con barrette sotto −0,5: {int(red[zd].sum())}")
            g = ii[gold[ii]]
            sm = ii[small[ii]]
            print(f"     pallino ORO: {', '.join(f'{idx[k]:%d/%m}' for k in g) if len(g) else 'nessuno'}"
                  f" · pallini PICCOLI: {', '.join(f'{idx[k]:%d/%m}' for k in sm) if len(sm) else 'nessuno'}")
            if not len(g) and len(zd):
                o, o1 = S["oscS"], S["osc1"]
                why = []
                for k in zd[:12]:
                    up = o[k] > o1[k]
                    why.append(f"{idx[k]:%d/%m} barrette {S['histS'][k]:+.1f} linea {o[k]:+.1f}{'↑' if up else '↓'}")
                print("     perché l'oro non esce (primi giorni in zona): " + " · ".join(why))
    D.to_csv("nxflow_piccolo_pallini.csv", index=False)
    print(f"\nFatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
