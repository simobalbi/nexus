"""
NEXUS Flow — IL PALLINO VERDE DI COLICOID (spike) CONTRO I NOSTRI PUNTINI
Spike sui minimi (identico a colicoid): la linea (volume pesata) è oltre 2 deviazioni standard dalla sua media di
50 barre e sopra lo zero. Confronta, sui minimi:
  · tutti gli spike
  · spike dentro un ritracciamento (sceso ≥ 1 oscillazione mensile dal massimo dei 3 mesi)
  · i nostri puntini (linea nuova)
  · CONFLUENZA: nostro puntino e spike entro 3 giorni l'uno dall'altro
Delta stimato dalla candela (unico disponibile su 20 anni).
Uso:  python3 nxflow_spike.py   (cartella NEXUS, venv attivo)
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_confluenze import events_for, st, fs
from nxflow_linea import with_line, ema
from nxflow_tech import SPLIT, TECH, load, prepare
from nxflow_svolta import DISCOVERY, momentum_ranks

warnings.filterwarnings("ignore")


def raw_osc(d):
    h, l, c, v = (d[k].astype(float) for k in ("High", "Low", "Close", "Volume"))
    rng = (h - l).replace(0, np.nan)
    clv = ((c - l) / rng).fillna(0.5)
    delta = (2 * clv - 1) * v

    def norm(x):
        m = ema(x, 14)
        mm = ema(m, 14)
        sd = m.rolling(14).std(ddof=0)
        return ((m - mm) / sd).where(sd != 0, 0.0)
    return ((norm(delta) - norm(c)) * (v / ema(v, 50)).fillna(1.0))


def main():
    t0 = time.time()
    data = load()
    px, sp = data["px"], data["sp"]
    rk = momentum_ranks(px, sp)
    tickers = sorted(set(DISCOVERY) | set(sp))
    rows = []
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
        w = raw_osc(d)
        spk = ((w - w.rolling(50).mean()).abs() > 2 * w.rolling(50).std(ddof=0)) & (w > 0)
        spk = spk.values
        osd = w.rolling(50).std(ddof=0)
        oscS = (w / osd).where(osd > 0, 0.0).values
        S2 = with_line(S, oscS)
        ours = np.zeros(len(S["c"]), bool)
        for r in events_for(t, d, S2, {}):
            ours[r["i"]] = True
        with np.errstate(invalid="ignore"):
            inPull = S["dd"] >= S["sig"] * np.sqrt(21)
        near_ours = pd.Series(ours.astype(float)).rolling(7, center=True, min_periods=1).max().values > 0
        last = -999
        valid = S["o"]["valid"] & mask
        for i in np.flatnonzero(spk & valid):
            if i - last < 3:
                continue
            last = i
            rows.append(dict(kind="spike", pull=bool(inPull[i]), conf=bool(near_ours[i]), tech=t in TECH, year=S["year"][i],
                             err=S["o"]["err"][i], fail=float(S["o"]["fail"][i]), r42=S["fwd"][42][i]))
        for i in np.flatnonzero(ours & valid):
            rows.append(dict(kind="ours", pull=True, conf=False, tech=t in TECH, year=S["year"][i],
                             err=S["o"]["err"][i], fail=float(S["o"]["fail"][i]), r42=S["fwd"][42][i]))
        if k % 50 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    D = pd.DataFrame(rows)
    W = 150
    for grp, G in (("TECNOLOGICI", D[D["tech"]]), ("NON TECNOLOGICI", D[~D["tech"]])):
        for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
            X = G[f(G["year"])]
            sp_ = X[X["kind"] == "spike"]
            print("\n" + "═" * W)
            print(f"{grp} · {per}")
            print("═" * W)
            print(f"   {'spike colicoid · tutti':<44} {fs(st(sp_))}")
            print(f"   {'spike colicoid · dentro un ritracciamento':<44} {fs(st(sp_[sp_['pull']]))}")
            print(f"   {'nostri puntini':<44} {fs(st(X[X['kind'] == 'ours']))}")
            print(f"   {'CONFLUENZA (spike + nostro entro 3 giorni)':<44} {fs(st(sp_[sp_['conf']]))}")
    print(f"\nFatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
