"""
NEXUS Flow — CONFRONTO TRA LE DUE LINEE
  VECCHIA  (quella usata finora): confronta il prezzo con il CVD CUMULATO (somma di tutta la storia)
  NUOVA    (come l'indicatore di colicoid): confronta il prezzo con il DELTA DI OGNI GIORNO (flusso giornaliero),
           media e deviazione calcolate come nell'originale (media esponenziale della media esponenziale)
Stessi puntini, stesse regole, stessi titoli: cambia solo la linea. Delta stimato dalla candela (unico disponibile
su 20 anni; su TradingView la nuova linea userà le candele da 5 minuti dove esistono).

Uso:  python3 nxflow_linea.py   (cartella NEXUS, venv attivo)
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_confluenze import events_for, st, fs
from nxflow_tech import SPLIT, TECH, load, prepare
from nxflow_svolta import DISCOVERY, momentum_ranks

warnings.filterwarnings("ignore")


def ema(x, n):
    return x.ewm(span=n, adjust=False).mean()


def new_line(d):
    """Linea come colicoid: delta del giorno (non cumulato), EMA 14, normalizzazione con media EMA e dev.std 14."""
    h, l, c, v = (d[k].astype(float) for k in ("High", "Low", "Close", "Volume"))
    rng = (h - l).replace(0, np.nan)
    clv = ((c - l) / rng).fillna(0.5)
    delta = (2 * clv - 1) * v
    def norm(x):
        m = ema(x, 14)
        mm = ema(m, 14)
        sd = m.rolling(14).std(ddof=0)
        return ((m - mm) / sd).where(sd > 0, 0.0)
    osc = (norm(delta) - norm(c)) * (v / ema(v, 50)).fillna(1.0)
    osd = osc.rolling(50).std(ddof=0)
    return (osc / osd).where(osd > 0, 0.0).values


def with_line(S, o):
    S2 = dict(S)
    S2["oscS"] = o
    S2["osc1"] = np.r_[np.nan, o[:-1]]
    S2["osc2"] = np.r_[np.nan, np.nan, o[:-2]]
    S2["oscMin5"] = pd.Series(o).rolling(5).min().values
    return S2


def main():
    t0 = time.time()
    data = load()
    px, sp = data["px"], data["sp"]
    rk = momentum_ranks(px, sp)
    tickers = sorted(set(DISCOVERY) | set(sp))
    res = {"VECCHIA": [], "NUOVA": []}
    amp = {"VECCHIA": [], "NUOVA": []}
    years = {"tech": 0.0, "altri": 0.0}
    print("Calcolo le due linee e i puntini…")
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
        years["tech" if t in TECH else "altri"] += mask.sum() / 252
        for nm, S2 in (("VECCHIA", S), ("NUOVA", with_line(S, new_line(d)))):
            amp[nm].append(np.nanmean(np.abs(S2["oscS"] - S2["osc1"])))
            for r in events_for(t, d, S2, {}):
                if mask[r["i"]]:
                    r["tech"] = t in TECH
                    res[nm].append(r)
        if k % 50 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    W = 150
    print("\n" + "═" * W)
    print("QUANTO SI MUOVE LA LINEA (variazione media da un giorno all'altro, in deviazioni standard)")
    print(f"   vecchia {np.nanmean(amp['VECCHIA']):.2f} · nuova {np.nanmean(amp['NUOVA']):.2f}")
    for nm in ("VECCHIA", "NUOVA"):
        D = pd.DataFrame(res[nm])
        T = D[D["tech"]]
        N = D[~D["tech"]]
        print("\n" + "═" * W)
        print(f"LINEA {nm} · puntini all'anno per titolo: tech {len(T) / max(years['tech'], 1):.1f} · altri {len(N) / max(years['altri'], 1):.1f}")
        print("═" * W)
        for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
            X = T[f(T["year"])]
            print(f"   tech {per} · tutti               {fs(st(X))}")
            print(f"   tech {per} · primo della discesa {fs(st(X[X['first']]))}")
        print(f"   non tech · tutti                  {fs(st(N))}")
        print(f"   non tech · primo della discesa    {fs(st(N[N['first']]))}")
    print("\nLEGGERE: se la NUOVA ha 'entro −5%' più alto e 'mediana' meno negativa in entrambi i periodi, è migliore.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
