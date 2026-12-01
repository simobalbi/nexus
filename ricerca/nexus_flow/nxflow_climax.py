"""
NEXUS Flow — TEST DELL'INDICATORE ATTUALE: puntino arancione (assorbimento) e puntino bianco (climax di vendita)
Stesse identiche regole dell'indicatore su TradingView:
  barrette = TFlab (delta della candela sommato su 21 barre) · oscillatore = colicoid (EMA 14, normalizzato, × volume)
  ritracciamento = sotto il massimo dei 3 mesi di almeno 1 oscillazione mensile tipica (volatilità 2 anni)
  ARANCIONE: barrette rosse e oscillatore (a) rosso che sale o resta stabile, oppure (b) dal rosso verso zero / verde
  BIANCO (climax): barretta rossa più profonda di ieri, oscillatore che sale dal rosso fino a ≥ −0,25 sue
                   oscillazioni o nel verde
  Un episodio = un puntino (pausa di 5 barre, nuovo minimo più basso di 2 movimenti tipici, o nuovo ritracciamento)
Confronto: "nuovo minimo nel ritracciamento" senza volume, con la stessa logica a episodi.
Delta stimato dalla candela (su TradingView l'oscillatore usa i dati da 5 minuti dove ci sono).
Uso:  python3 nxflow_climax.py   (cartella NEXUS, venv attivo)
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_confluenze import st, fs
from nxflow_spike import raw_osc
from nxflow_tech import SPLIT, TECH, load, prepare
from nxflow_svolta import DISCOVERY, momentum_ranks

warnings.filterwarnings("ignore")
REARM = 5


def episodes(cond, pull, low, sig):
    out = np.zeros(len(cond), bool)
    armed, off, last = True, 0, np.nan
    for i in range(len(cond)):
        if not pull[i]:
            armed, last = True, np.nan
        if cond[i]:
            off = 0
            new = (not np.isnan(last)) and (not np.isnan(sig[i])) and low[i] < last * (1 - 2 * sig[i])
            if armed or new:
                out[i] = True
                armed, last = False, low[i]
        else:
            off += 1
            if off >= REARM:
                armed = True
    return out


def main():
    t0 = time.time()
    data = load()
    px, sp = data["px"], data["sp"]
    rk = momentum_ranks(px, sp)
    tickers = sorted(set(DISCOVERY) | set(sp))
    rows = []
    yrs = {True: 0.0, False: 0.0}
    print("Calcolo…")
    for k, t in enumerate(tickers, 1):
        if t not in px:
            continue
        d = px[t]
        d = d[~d.index.duplicated()].sort_index()
        S = prepare(t, d)
        if S is None:
            continue
        if t in DISCOVERY:
            mask = np.ones(len(S["c"]), bool)
        else:
            if t not in rk:
                continue
            mask = rk[t].reindex(S["idx"]).values <= 100
        h, l, c, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Volume"))
        rng = (h - l).replace(0, np.nan)
        hist = (v * ((c - l) - (h - c)) / rng).fillna(0).rolling(21).sum().values
        osc = raw_osc(d).values
        osd = pd.Series(osc).rolling(50).std(ddof=0).values
        o1 = np.r_[np.nan, osc[:-1]]
        h1 = np.r_[np.nan, hist[:-1]]
        with np.errstate(invalid="ignore"):
            pull = (S["dd"] >= S["sig"] * np.sqrt(21)) & ~np.isnan(S["sig"])
            red = hist < 0
            condA = (osc < 0) & (osc >= o1 - 0.1 * osd)
            condB = ((o1 < 0) & (osc > o1)) | (osc >= 0)
            absorb = pull & red & (condA | condB)
            climax = pull & red & (hist < h1) & (o1 < 0) & (osc > o1) & (osc >= -0.25 * osd)
            newlow = l.values < pd.Series(l.values).shift(1).rolling(10).min().values
            plow = pull & newlow
        ev = {"ARANCIONE (assorbimento)": episodes(np.nan_to_num(absorb).astype(bool), pull, l.values, S["sig"]),
              "BIANCO (climax di vendita)": episodes(np.nan_to_num(climax).astype(bool), pull, l.values, S["sig"]),
              "senza volume: nuovo minimo": episodes(np.nan_to_num(plow).astype(bool), pull, l.values, S["sig"])}
        valid = S["o"]["valid"] & mask
        yrs[t in TECH] += valid.sum() / 252
        for nm, arr in ev.items():
            for i in np.flatnonzero(arr & valid):
                rows.append(dict(kind=nm, tech=t in TECH, year=S["year"][i], err=S["o"]["err"][i],
                                 fail=float(S["o"]["fail"][i]), r42=S["fwd"][42][i]))
        if k % 50 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    D = pd.DataFrame(rows)
    W = 150
    for grp, isT in (("TECNOLOGICI", True), ("NON TECNOLOGICI", False)):
        G = D[D["tech"] == isT]
        print("\n" + f"{grp} · puntini per titolo all'anno: " + " · ".join(
            f"{nm.split(' ')[0]} {(G['kind'] == nm).sum() / max(yrs[isT], 1):.1f}" for nm in G["kind"].unique()))
        for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
            X = G[f(G["year"])]
            print("\n" + "═" * W)
            print(f"{grp} · {per}")
            print("═" * W)
            for nm in ("BIANCO (climax di vendita)", "ARANCIONE (assorbimento)", "senza volume: nuovo minimo"):
                Y = X[X["kind"] == nm]
                print(f"   {nm:<30} {fs(st(Y))}")
    print("\nLEGGERE: il bianco è più preciso se 'entro −5%' è più alto e la 'mediana' meno negativa rispetto all'arancione,")
    print("in entrambi i periodi. 'senza volume' è il riferimento: se il bianco non lo batte, il volume non aggiunge niente.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
