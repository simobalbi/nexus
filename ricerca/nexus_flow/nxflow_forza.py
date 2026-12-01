"""
NEXUS Flow — ASSORBIMENTO "VIOLENTO" CONTRO ASSORBIMENTO DEBOLE
Idea di Simone: un assorbimento vale se le vendite sono FORTI (barretta rossa profonda e in crescita, cioè "lucente")
e la linea bianca SALE FORTE nello stesso momento. Barretta rossa minuscola o linea piatta = non assorbe niente.
  PRESSIONE  = quanto è profonda la barretta rossa (in deviazioni standard delle barrette, come la scala dell'indicatore)
  REAZIONE   = quanto è salita la linea bianca negli ultimi 3 giorni (in deviazioni standard della linea)
A. I puntini attuali divisi per pressione, reazione e forza combinata: i forti sono migliori dei deboli?
B. Nuovi segnali "violenti" (barretta rossa lucente + profonda, linea che sale forte) con varie soglie, contro i puntini
   attuali e un giorno qualsiasi di ritracciamento.
FALSO = nei 3 mesi scende ancora oltre 1 oscillazione mensile · MINIMO VERO = non scende oltre 2 movimenti giornalieri.
Uso:  python3 nxflow_forza.py   (cartella NEXUS, venv attivo)
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_climax import episodes
from nxflow_spike import raw_osc
from nxflow_tech import SPLIT, TECH, load, prepare

warnings.filterwarnings("ignore")
HOLD = 63
GRID = [(p, r) for p in (0.5, 1.0) for r in (0.5, 1.0)]
MODES = {"1 giorno": "linea sale oggi",
         "2 gg": "linea sale 2 giorni di fila, barrette rosse in entrambi (il prezzo può fare quello che vuole)",
         "3 gg": "linea sale 3 giorni di fila, barrette rosse in tutti",
         "2 gg fermo": "come '2 gg' ma il PREZZO lateralizza o scende di poco (tra −1,5 e +0,5 movimenti giornalieri)",
         "3 gg fermo": "come '3 gg' con prezzo laterale o in leggera discesa",
         "2 gg fermo*": "come '2 gg fermo' ma SENZA chiedere la barretta lucente (basta rossa)"}


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    tickers = sorted(t for t in TECH if t in px)
    dotrows, sigrows, base, legs = [], [], [], []
    yrs = 0.0
    print(f"Calcolo su {len(tickers)} titoli tecnologici…")
    for k, t in enumerate(tickers, 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index()
        S = prepare(t, d)
        if S is None:
            continue
        h, l, c, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Volume"))
        lv, cv = l.values, c.values
        rng = (h - l).replace(0, np.nan)
        histR = (v * ((c - l) - (h - c)) / rng).fillna(0).rolling(21).sum()
        hist = histR.values
        histN = (histR / histR.rolling(100).std()).values
        h1 = np.r_[np.nan, histN[:-1]]
        oscR = raw_osc(d)
        osc = oscR.values
        osd = oscR.rolling(50).std(ddof=0).values
        oscN = osc / osd
        o1 = np.r_[np.nan, osc[:-1]]
        oN = pd.Series(oscN)
        rise3 = (oN - oN.shift(1).rolling(3).min()).values      # salita della linea negli ultimi 3 giorni
        rise1 = (oN - oN.shift(1)).values
        upS = (oN > oN.shift(1))
        redS = pd.Series(hist < 0)
        up2 = (upS & upS.shift(1, fill_value=False) & redS & redS.shift(1, fill_value=False)).values
        up3 = (up2 & upS.shift(2, fill_value=False).values & redS.shift(2, fill_value=False).values)
        sgS = pd.Series(S["sig"], index=c.index)
        pc2 = (c / c.shift(2) - 1) / sgS
        pc3 = (c / c.shift(3) - 1) / sgS
        flat2 = ((pc2 >= -1.5) & (pc2 <= 0.5)).values
        flat3 = ((pc3 >= -1.5) & (pc3 <= 0.5)).values
        r2, r3 = (oN - oN.shift(2)).values, (oN - oN.shift(3)).values
        riseK = {"1 giorno": (rise1, np.ones(len(rise1), bool), True),
                 "2 gg": (r2, up2, True),
                 "3 gg": (r3, up3, True),
                 "2 gg fermo": (r2, up2 & flat2, True),
                 "3 gg fermo": (r3, up3 & flat3, True),
                 "2 gg fermo*": (r2, up2 & flat2, False)}
        lo5 = l.rolling(5).min().values
        sig = S["sig"]
        oscM = sig * np.sqrt(21)
        n = len(cv)
        valid = S["valid"]
        with np.errstate(invalid="ignore", divide="ignore"):
            pull = (S["dd"] >= oscM) & ~np.isnan(sig)
            red = hist < 0
            condA = (osc < 0) & (osc >= o1 - 0.1 * osd)
            condB = ((o1 < 0) & (osc > o1)) | (osc >= 0)
            absorb = pull & red & (condA | condB)
            press = -histN
            bright = histN < h1                                  # barretta rossa che si allunga (lucente)
        dots = episodes(np.nan_to_num(absorb).astype(bool), pull, lv, sig)
        sigs = {"puntini attuali": dots}
        for md, (rz, ok, needB) in riseK.items():
            for p, r in GRID:
                with np.errstate(invalid="ignore"):
                    cond = pull & red & (bright if needB else True) & (press >= p) & (rz >= r) & ok
                sigs[f"{md:<11} · barr ≥{p} · linea +{r}"] = episodes(np.nan_to_num(cond).astype(bool), pull, lv, sig)
        yrs += valid.sum() / 252

        def outcome(i):
            fmin = lv[i + 1:i + HOLD + 1].min()
            return dict(year=S["year"][i], falso=float(fmin < lv[i] * (1 - oscM[i])), risalito=cv[i] / lo5[i] - 1,
                        minvero=float(fmin >= lv[i] * (1 - 2 * sig[i])), r63=cv[i + HOLD] / cv[i] - 1)
        for i in np.flatnonzero(pull & valid):
            if i + HOLD < n:
                base.append(dict(year=S["year"][i], r63=cv[i + HOLD] / cv[i] - 1))
        for nm, arr in sigs.items():
            for i in np.flatnonzero(arr & valid):
                if i + HOLD >= n:
                    continue
                r = outcome(i)
                r.update(t=t, i=i, kind=nm, press=press[i], rise=rise3[i], bright=bool(bright[i]))
                (dotrows if nm == "puntini attuali" else sigrows).append(r)
        leg = S["leg"]
        for g in np.unique(leg):
            ii = np.flatnonzero(leg == g)
            if len(ii) < 5 or ii[-1] + 5 >= n or not valid[ii[0]]:
                continue
            j = ii[np.argmin(lv[ii])]
            if pull[j]:
                legs.append(dict(t=t, j=j, year=S["year"][j]))
        if k % 20 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    Dt = pd.DataFrame(dotrows)
    Sg = pd.concat([Dt, pd.DataFrame(sigrows)], ignore_index=True)
    B = pd.DataFrame(base)
    LG = pd.DataFrame(legs)
    W = 150
    periods = (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT))

    def fmt(X):
        if len(X) == 0:
            return "—"
        return (f"n {len(X):>5} │ falsi {X['falso'].mean() * 100:>3.0f}% │ minimo vero {X['minvero'].mean() * 100:>3.0f}% │ "
                f"rend.3m med. {X['r63'].median() * 100:>5.1f}% │ positivi {(X['r63'] > 0).mean() * 100:>3.0f}% │ "
                f"già risalito {X['risalito'].median() * 100:>4.1f}%")

    print("\n" + "═" * W)
    print("A · I PUNTINI ATTUALI DIVISI PER FORZA (terzi: debole / medio / forte)")
    print("═" * W)
    Dt["forza"] = Dt["press"].clip(lower=0) * Dt["rise"].clip(lower=0)
    for col, lab in (("press", "PRESSIONE (barretta rossa)"), ("rise", "REAZIONE (salita linea 3 gg)"), ("forza", "FORZA = pressione × reazione")):
        q = Dt.loc[Dt["year"] < SPLIT, col].quantile([1 / 3, 2 / 3]).values
        print(f"\n   {lab}   (soglie {q[0]:.2f} / {q[1]:.2f})")
        for per, f in periods:
            X = Dt[f(Dt["year"])]
            for nm, m in (("debole", X[col] <= q[0]), ("medio ", (X[col] > q[0]) & (X[col] <= q[1])), ("forte ", X[col] > q[1])):
                print(f"      {per} {nm}  {fmt(X[m])}")
    for per, f in periods:
        X = Dt[f(Dt["year"])]
        print(f"\n   {per} barretta rossa LUCENTE (si allunga)  {fmt(X[X['bright']])}")
        print(f"   {per} barretta rossa SPENTA (si accorcia)  {fmt(X[~X['bright']])}")

    print("\n" + "═" * W)
    print("B · SEGNALI 'VIOLENTI' (barretta rossa lucente e profonda + linea che sale forte) · per titolo all'anno · minimi veri presi")
    print("═" * W)
    byK = {}
    for per, f in periods:
        print(f"\n   {per}")
        Bx = B[f(B["year"])]
        print(f"   {"giorno qualsiasi in ritracciamento":<41} {'':>10}  rend.3m med. {Bx['r63'].median() * 100:>5.1f}% │ positivi {(Bx['r63'] > 0).mean() * 100:>3.0f}%")
        Lx = LG[f(LG["year"])]
        for nm in ["puntini attuali"] + [f"{md:<11} · barr ≥{p} · linea +{r}" for md in MODES for p, r in GRID]:
            X = Sg[(Sg["kind"] == nm) & f(Sg["year"])]
            if nm not in byK:
                byK[nm] = {t: set(g["i"]) for t, g in Sg[Sg["kind"] == nm].groupby("t")}
            hit = sum(any(abs(i - r["j"]) <= 3 for i in byK[nm].get(r["t"], ())) for _, r in Lx.iterrows())
            print(f"   {nm:<41} {len(Sg[Sg['kind'] == nm]) / max(yrs, 1):>4.1f}/anno  {fmt(X)} │ minimi veri presi {hit / max(len(Lx), 1) * 100:>3.0f}%")
    print("\nMODI: " + " · ".join(f"{k} = {v}" for k, v in MODES.items()))
    print("'già risalito' = quanto è sopra il minimo degli ultimi 5 giorni il prezzo del segnale (il costo dell'attesa).")
    print("\nLEGGERE: la tua idea funziona se i 'forti' hanno MENO falsi e PIÙ minimi veri dei 'deboli' in ENTRAMBI i periodi.")
    print("Nei segnali violenti guarda il compromesso: meno falsi, ma quanti minimi veri restano presi?")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
