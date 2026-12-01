"""
NEXUS Flow — COSA SUCCEDE DAVVERO SUI MASSIMI PRIMA DEI RITRACCIAMENTI FORTI?
Titoli tecnologici, 20 anni, solo dati noti in ogni momento.

MASSIMO VERO  = massimo dei 20 giorni prima e dei 20 dopo, seguito entro 3 mesi da una discesa di almeno
                2 oscillazioni mensili del titolo (per un tech tipico −15/−25%)
MASSIMO FINTO = massimo locale (20 giorni prima e 20 dopo) dopo cui il titolo NON scende nemmeno di 1 oscillazione
                mensile nei 3 mesi successivi (il trend continua)

1. PROFILO   come sono barrette, linea e divergenze nei 30 giorni prima dei massimi veri e dei finti
2. SEGNALI   il puntino arancione attuale, e le varianti "dopo una divergenza rossa (-RD) entro K giorni",
             a confronto con la sola divergenza e con un giorno qualsiasi sui massimi dei 20 giorni:
             quante volte arriva una discesa vera, quanti puntini per anno, quanti massimi veri presi
Uso:  python3 nxflow_massimi.py   (cartella NEXUS, venv attivo)
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_spike import raw_osc
from nxflow_tech import SPLIT, TECH, load, prepare

warnings.filterwarnings("ignore")
HOLD = 63
REARM = 10
DN = 2


def orange(nearHi, cond):
    """Un episodio = un puntino; si riarma lontano dai massimi o dopo REARM barre senza condizione."""
    out = np.zeros(len(cond), bool)
    armed, off = True, 0
    for i in range(len(cond)):
        if not nearHi[i]:
            armed = True
        if cond[i]:
            off = 0
            if armed:
                out[i] = True
                armed = False
        else:
            off += 1
            if off >= REARM:
                armed = True
    return out


def bear_div(h, c, hist):
    """Identica a TFlab -RD: frattale 2+2 sui massimi in trend (chiusura sopra EMA 50), massimo più alto entro 30
    barre ma barretta (positiva) più bassa. Il segnale è noto 2 barre dopo il massimo."""
    n = len(h)
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
    out = np.zeros(n, bool)
    last = None
    prev = None
    for i in range(2 * DN, n):
        j = i - DN
        win = h[j - DN:j + DN + 1]
        if h[j] == win.max() and (win == h[j]).sum() == 1 and c[j] > ema50[i]:
            prev, last = last, (h[j], hist[j], j)
            if prev is not None:
                if last[1] > 0 and prev[1] > 0 and last[2] - prev[2] < 30 and last[0] > prev[0] and last[1] < prev[1]:
                    out[i] = True
    return out


def since(flag):
    s = np.full(len(flag), 9999)
    k = 9999
    for i in range(len(flag)):
        k = 0 if flag[i] else k + 1
        s[i] = k
    return s


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    tickers = sorted(t for t in TECH if t in px)
    sigrows, prof, tops = [], [], []
    yrs = 0.0
    print(f"Calcolo su {len(tickers)} titoli tecnologici…")
    for k, t in enumerate(tickers, 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index()
        S = prepare(t, d)
        if S is None:
            continue
        h, l, c, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Volume"))
        hv, lv, cv = h.values, l.values, c.values
        rng = (h - l).replace(0, np.nan)
        histR = (v * ((c - l) - (h - c)) / rng).fillna(0).rolling(21).sum()
        hist = histR.values
        hSd = histR.rolling(100).std().values
        histZ = hist / hSd
        oscR = raw_osc(d)
        oN = oscR / oscR.rolling(50).std(ddof=0)
        oscN = oN.values
        sig = S["sig"]
        oscM = sig * np.sqrt(21)
        n = len(cv)
        valid = S["valid"]
        yrs += valid.sum() / 252
        with np.errstate(invalid="ignore", divide="ignore"):
            hi20 = h.rolling(20).max().values
            nearHi = (1 - cv / hi20) <= 2 * sig
            hS = pd.Series(hist)
            green3 = (hS.rolling(3).min() > 0).values
            stable = hist >= hS.shift(3).values - 0.25 * hSd
            lineDn = (oN < oN.shift(1)).values & (oscN <= oN.rolling(5).max().values - 1.0)
            div = bear_div(hv, cv, hist)
            sd = since(div)
            fading = histZ <= pd.Series(histZ).rolling(20).max().values - 0.5     # barrette già sotto il loro picco
            condNow = nearHi & green3 & stable & (histZ >= 0.5) & lineDn
            condLoose = nearHi & green3 & (histZ >= 0.5) & lineDn
            newHi20 = cv >= c.shift(1).rolling(20).max().values
        nearHi = np.nan_to_num(nearHi).astype(bool)
        sigs = {
            "A  arancione attuale": orange(nearHi, np.nan_to_num(condNow).astype(bool)),
            "B  arancione entro 10 gg da una -RD": orange(nearHi, np.nan_to_num(condLoose & (sd <= 10)).astype(bool)),
            "C  arancione entro 20 gg da una -RD": orange(nearHi, np.nan_to_num(condLoose & (sd <= 20)).astype(bool)),
            "D  come C + barrette sotto il loro picco": orange(nearHi, np.nan_to_num(condLoose & (sd <= 20) & fading).astype(bool)),
            "E  sola divergenza -RD": div,
            "rif.: chiusura sul massimo dei 20 gg": np.nan_to_num(newHi20).astype(bool),
        }
        for nm, arr in sigs.items():
            for i in np.flatnonzero(arr & valid):
                if i + HOLD >= n or np.isnan(oscM[i]):
                    continue
                fl = lv[i + 1:i + HOLD + 1]
                jm = int(np.argmin(fl))
                dd = 1 - fl.min() / cv[i]
                sigrows.append(dict(kind=nm, t=t, i=i, year=S["year"][i], d1=float(dd >= oscM[i]), d2=float(dd >= 2 * oscM[i]),
                                    up=hv[i + 1:i + 2 + jm].max() / cv[i] - 1, r63=cv[i + HOLD] / cv[i] - 1))
        # massimi veri / finti e profilo
        last_top = -999
        for j in range(30, n - HOLD):
            if not valid[j] or np.isnan(oscM[j]):
                continue
            w = hv[j - 20:j + 21]
            if hv[j] == w.max() and j - last_top > 20:
                fall = 1 - lv[j + 1:j + HOLD + 1].min() / hv[j]
                if fall >= 2 * oscM[j]:
                    kind = "VERO"
                elif fall < 1.0 * oscM[j]:
                    kind = "FINTO"
                else:
                    continue
                last_top = j
                if kind == "VERO":
                    tops.append(dict(t=t, j=j, year=S["year"][j]))
                for off in (-20, -10, -5, -2, 0):
                    q = j + off
                    prof.append(dict(kind=kind, off=off, year=S["year"][j], histZ=histZ[q],
                                     fromPeak=histZ[q] - np.nanmax(histZ[max(0, q - 20):q + 1]), oscN=oscN[q],
                                     oscDrop=oscN[q] - np.nanmax(oscN[max(0, q - 5):q + 1]), div20=float(sd[q] <= 20),
                                     green=float(hist[q] > 0)))
        if k % 20 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    D = pd.DataFrame(sigrows)
    P = pd.DataFrame(prof)
    T = pd.DataFrame(tops)
    W = 150

    print("\n" + "═" * W)
    print("1 · PROFILO PRIMA DEI MASSIMI (medie) · VERO = poi ritraccia forte · FINTO = il trend continua")
    print("   barrette = altezza (dev.) · sotto il picco = quanto sono sotto il loro massimo dei 20 gg · linea = livello (dev.)")
    print("   calo linea = quanto è sotto il suo massimo dei 5 gg · -RD 20gg = quota con una divergenza negli ultimi 20 giorni")
    print("═" * W)
    for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
        print(f"\n   {per}")
        for off in (-20, -10, -5, -2, 0):
            line = f"   giorno {off:>3}:"
            for kind in ("VERO", "FINTO"):
                X = P[(P["kind"] == kind) & (P["off"] == off) & f(P["year"])]
                line += (f"  {kind:<5} n {len(X):>4} barrette {X['histZ'].mean():>5.2f} sotto picco {X['fromPeak'].mean():>5.2f} "
                         f"linea {X['oscN'].mean():>5.2f} calo linea {X['oscDrop'].mean():>5.2f} -RD 20gg {X['div20'].mean() * 100:>3.0f}% │")
            print(line)

    order = list(dict.fromkeys(D["kind"]))
    pos = {nm: {t: np.array(sorted(g["i"])) for t, g in D[D["kind"] == nm].groupby("t")} for nm in order}
    for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
        X = D[f(D["year"])]
        Tx = T[f(T["year"])]
        print("\n" + "═" * W)
        print(f"2 · SEGNALI · {per} · nei 3 mesi dopo il segnale   (massimi veri: {len(Tx)})")
        print("═" * W)
        for nm in order:
            Y = X[X["kind"] == nm]
            if len(Y) == 0:
                continue
            hit = 0
            for _, r in Tx.iterrows():
                a = pos[nm].get(r["t"])
                if a is not None and len(a) and ((a >= r["j"] - 15) & (a <= r["j"] + 3)).any():
                    hit += 1
            print(f"   {nm:<44} {len(D[D['kind'] == nm]) / max(yrs, 1):>5.1f}/anno n {len(Y):>6} │ scende ≥1 osc. {Y['d1'].mean() * 100:>3.0f}% │ "
                  f"RITRACCIAMENTO FORTE ≥2 osc. {Y['d2'].mean() * 100:>3.0f}% │ rend.3m med. {Y['r63'].median() * 100:>5.1f}% │ "
                  f"prima sale ancora {Y['up'].median() * 100:>4.1f}% │ massimi veri presi {hit / max(len(Tx), 1) * 100:>3.0f}%")
    print("\nLEGGERE: 1) dove VERO e FINTO differiscono di più (barrette sotto il picco? linea che cala? divergenza recente?) è")
    print("il pattern da usare.  2) un segnale serve se 'RITRACCIAMENTO FORTE' è nettamente più alto del riferimento in")
    print("ENTRAMBI i periodi e con pochi puntini all'anno.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
