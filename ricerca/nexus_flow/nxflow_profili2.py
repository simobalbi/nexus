"""
NEXUS Flow — PROFILI DI RIFERIMENTO per la tabella dei percorsi
==============================================================
Calcola, su tutti i titoli scaricati (svolta_cache), come si muove il prezzo nei 42 giorni dopo:
  · il PUNTINO ARANCIONE 'sul minimo' (presa di liquidità + assorbimento, entrata alla chiusura)
  · il TRIANGOLO FINE PANICO come lo calcola l'indicatore
  · l'ENTRATA VIOLA come la calcola l'indicatore (puntino + S&P sopra media 200 + titolo sopra media 200 in salita
    + trend regolare r ≥ 0,85)
  · e, per confronto, un giorno qualsiasi di ritracciamento ("a caso")
divisi per VOLATILITÀ del titolo (5 fasce, calcolabili anche in TradingView) e per mercato (tutti / solo S&P sopra la
media 200). Sono gli stessi numeri della tabella dell'indicatore, ma su migliaia di casi invece che su 60-100.
Nell'indicatore servono a rendere stabili le stime del singolo titolo: con pochi casi pesa di più il profilo,
con molti casi pesa di più il titolo.

Uscita: svolta_cache/profili_pine.txt  →  mandalo a Claude (contiene i numeri già in formato Pine).
Uso:  python3 nxflow_profili.py   (cartella NEXUS, venv attivo) · ~2-4 minuti
"""

import os
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_climax import episodes
from nxflow_spike import raw_osc
from nxflow_tech import load

warnings.filterwarnings("ignore")
VOL_LEN = 504
H = 42
DAYS = (5, 10, 21, 42)
LEVELS = (0.05, 0.10, 0.15, 0.20)
VOL_EDGES = (0.25, 0.35, 0.45, 0.60)            # volatilità annua: <25% · 25-35 · 35-45 · 45-60 · >60%
VOL_NAMES = ("<25%", "25-35%", "35-45%", "45-60%", ">60%")
OUT = os.path.join("svolta_cache", "profili_pine.txt")


def vbin(v):
    return int(np.searchsorted(VOL_EDGES, v, side="right"))


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    tick = sorted(t for t in px if not t.startswith("^"))
    spx = px["^GSPC"]
    spx = spx[~spx.index.duplicated()].sort_index()["Close"].astype(float)
    s200 = (spx > spx.rolling(200).mean())
    spr = spx.pct_change()
    spxDD = 1 - spx / spx.rolling(63).max()
    spx10 = spx / spx.shift(10) - 1
    vixS = px["^VIX"][~px["^VIX"].index.duplicated()].sort_index()["Close"].astype(float)

    # contenitori: chiave (src, reg, vb) → liste di percorsi
    paths = {}
    base = {}                                   # (reg, vb) → somme per giorno e conteggi

    def bucket(k):
        if k not in paths:
            paths[k] = {"c": [], "h": [], "l": []}
        return paths[k]

    for k, t in enumerate(tick, 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index()
        d = d.dropna(subset=["Close"])
        if len(d) < VOL_LEN + 300:
            continue
        idx = d.index
        n = len(d)
        h, l, c, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Volume"))
        sig = c.pct_change().rolling(VOL_LEN, min_periods=VOL_LEN).std()
        oscM = (sig * np.sqrt(21)).values
        hi63 = h.rolling(63).max()
        ddM = ((1 - c / hi63).values) / oscM
        try:
            oscR = raw_osc(d)
        except Exception:
            continue
        osd = oscR.rolling(50).std(ddof=0)
        rng = (h - l).replace(0, np.nan)
        clv = ((c - l) / rng).fillna(0.5)
        hist = ((2 * clv - 1) * v).rolling(21).sum()
        o1 = oscR.shift(1)
        pull1 = (ddM >= 1.0) & ~np.isnan(ddM)
        absorb = pull1 & (hist < 0).values & (((oscR < 0) & (oscR >= o1 - 0.1 * osd)) | ((o1 < 0) & (oscR > o1)) | (oscR >= 0)).values
        # puntino SUL MINIMO (come l'indicatore): presa di liquidità sotto il minimo delle 20 candele precedenti,
        # richiusura sopra nella metà alta della candela, barrette rosse e oscillatore in assorbimento; uno ogni 10 barre
        prevLow20 = l.shift(1).rolling(20).min().values
        sweep = (l.values < prevLow20) & (c.values > prevLow20) & (clv.values >= 0.5)
        sigD = np.nan_to_num(absorb).astype(bool) & sweep
        dot = np.zeros(n, bool)
        lastI, lastL = -10 ** 9, np.inf
        lvv = l.values
        for i in np.flatnonzero(sigD):
            if i - lastI >= 10 or lvv[i] < lastL:
                dot[i] = True
                lastI, lastL = i, lvv[i]
        sma = c.rolling(200).mean()
        healthy = ((c > sma) & (sma > sma.shift(21))).fillna(False).values
        tr_r = np.log(c).rolling(126).corr(pd.Series(np.arange(n, dtype=float), index=idx)).shift(21).values
        up = s200.reindex(idx).ffill().fillna(False).values.astype(bool)
        purple = dot & up & healthy & (np.nan_to_num(tr_r, nan=-1) >= 0.85)
        # TRIANGOLO FINE PANICO (come l'indicatore): panico negli ultimi 10 gg (DNA ≥ 4) + VIX −10% dal picco di 5 gg
        # + chiusura sopra il massimo di ieri, durante un ritracciamento; uno per discesa, riarmo dopo un minimo più basso
        r_ = c.pct_change()
        sprI, sdd, s10 = spr.reindex(idx), spxDD.reindex(idx).values, spx10.reindex(idx)
        vix = vixS.reindex(idx).ffill()
        vixPct = vix.rolling(252).rank(pct=True).values
        beta = r_.rolling(252).cov(sprI) / sprI.rolling(252).var()
        r10 = c / c.shift(10) - 1
        msh = (beta * s10 / r10).where(r10 < 0).values
        atrR = ((h - l).rolling(5).mean() / (h - l).rolling(50).mean()).values
        v50 = v.rolling(50).mean()
        dnaS = ((np.nan_to_num(msh) >= 0.31).astype(int) + (np.nan_to_num(vixPct) >= 0.869).astype(int)
                + (np.nan_to_num(atrR) >= 1.15).astype(int) + (np.nan_to_num((v / v50).values) >= 0.961).astype(int)
                + (np.nan_to_num(sdd) >= 0.025).astype(int) + (np.nan_to_num((v.rolling(5).max() / v50).values) >= 1.31).astype(int))
        panRec = pd.Series(dnaS >= 4, index=idx).astype(int).rolling(10).max().fillna(0).values.astype(bool)
        vixOff = (vix / vix.rolling(5).max()).values
        tcond = pull1 & panRec & (np.nan_to_num(vixOff, nan=9) <= 0.90) & (c > h.shift(1)).values
        tri = np.zeros(n, bool)
        armed, fLow = True, np.nan
        sgv = sig.values
        for i in range(n):
            if not pull1[i]:
                armed, fLow = True, np.nan
            if tcond[i] and (armed or (not np.isnan(fLow) and not np.isnan(sgv[i]) and lvv[i] < fLow * (1 - 2 * sgv[i]))):
                tri[i] = True
                armed, fLow = False, lvv[i]
        av = (sig * np.sqrt(252)).values
        cv, hv, lv = c.values, h.values, l.values
        ok = ~np.isnan(av) & (np.arange(n) + H < n)

        # percorsi del puntino e del viola
        for src, cond in ((0, dot), (1, purple), (2, tri)):
            for i in np.flatnonzero(cond & ok):
                vb = vbin(av[i])
                pc = cv[i:i + H + 1] / cv[i] - 1
                ph = hv[i:i + H + 1] / cv[i] - 1
                pl = lv[i:i + H + 1] / cv[i] - 1
                ph[0] = pl[0] = 0.0
                for reg in ((0, 1) if up[i] else (0,)):        # 0 = tutti i mercati, 1 = solo S&P sopra media 200
                    b = bucket((src, reg, vb))
                    b["c"].append(pc)
                    b["h"].append(ph)
                    b["l"].append(pl)

        # ingresso a caso: ogni giorno di ritracciamento
        bmask = pull1 & ok
        ii = np.flatnonzero(bmask)
        if len(ii):
            vbs = np.searchsorted(VOL_EDGES, av[ii], side="right")
            R = np.stack([cv[ii + dd] / cv[ii] - 1 for dd in DAYS], axis=1)
            for reg in (0, 1):
                sel = np.ones(len(ii), bool) if reg == 0 else up[ii]
                for vb in range(5):
                    m = sel & (vbs == vb)
                    if m.any():
                        kk = (reg, vb)
                        if kk not in base:
                            base[kk] = [np.zeros(len(DAYS)), 0]
                        base[kk][0] += R[m].sum(axis=0)
                        base[kk][1] += int(m.sum())
        if k % 50 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()

    # ── statistiche per profilo ─────────────────────────────────────────
    NP = 30                                     # src(3: puntino, viola, triangolo) × reg(2) × vb(5)
    def pid(src, reg, vb):
        return src * 10 + reg * 5 + vb

    cols = {name: [np.nan] * NP for name in ("n",)}
    for dd in DAYS:
        for m in ("avg", "med", "win", "p10", "dd", "sd", "base"):
            cols[f"{m}{dd}"] = [np.nan] * NP
    for lv_ in LEVELS:
        tag = int(lv_ * 100)
        for m in ("up", "upd", "dn", "dnd"):
            cols[f"{m}{tag}"] = [np.nan] * NP

    print("\n" + "═" * 150)
    print(f"{'profilo':<34}{'casi':>7} │ " + " │ ".join(f"g{dd}: media  in guad.  peggior10%  a caso" for dd in (21, 42)))
    print("═" * 150)
    for src in (0, 1, 2):
        for reg in (0, 1):
            for vb in range(5):
                p = pid(src, reg, vb)
                b = paths.get((src, reg, vb))
                if b is None or len(b["c"]) == 0:
                    continue
                C = np.array(b["c"])
                Hh = np.maximum.accumulate(np.array(b["h"]), axis=1)
                Ll = np.minimum.accumulate(np.array(b["l"]), axis=1)
                nn = len(C)
                cols["n"][p] = nn
                bs = base.get((reg, vb))
                for j, dd in enumerate(DAYS):
                    x = C[:, dd]
                    cols[f"avg{dd}"][p] = x.mean()
                    cols[f"med{dd}"][p] = np.median(x)
                    cols[f"win{dd}"][p] = (x > 0).mean()
                    cols[f"p10{dd}"][p] = np.percentile(x, 10)
                    cols[f"dd{dd}"][p] = np.median(Ll[:, dd])
                    cols[f"sd{dd}"][p] = x.std()
                    cols[f"base{dd}"][p] = bs[0][j] / bs[1] if bs and bs[1] > 0 else np.nan
                for lv_ in LEVELS:
                    tag = int(lv_ * 100)
                    hitU = Hh[:, 1:] >= lv_
                    hitD = Ll[:, 1:] <= -lv_
                    anyU, anyD = hitU.any(axis=1), hitD.any(axis=1)
                    cols[f"up{tag}"][p] = anyU.mean()
                    cols[f"dn{tag}"][p] = anyD.mean()
                    cols[f"upd{tag}"][p] = np.median(hitU[anyU].argmax(axis=1) + 1) if anyU.any() else np.nan
                    cols[f"dnd{tag}"][p] = np.median(hitD[anyD].argmax(axis=1) + 1) if anyD.any() else np.nan
                name = f"{('PUNTINO', 'VIOLA', 'TRIANGOLO')[src]} · {'S&P>200' if reg else 'tutti'} · vol {VOL_NAMES[vb]}"
                print(f"{name:<34}{nn:>7} │ " + " │ ".join(
                    f"     {cols[f'avg{dd}'][p] * 100:+6.1f}% {cols[f'win{dd}'][p] * 100:7.0f}%   {cols[f'p10{dd}'][p] * 100:+8.1f}%   {cols[f'base{dd}'][p] * 100:+6.1f}%"
                    for dd in (21, 42)))

    # ── uscita in formato Pine ──────────────────────────────────────────
    def fmt(vals, nd=4):
        return ", ".join("float(na)" if (v is None or (isinstance(v, float) and np.isnan(v))) else (str(int(v)) + ".0" if nd == 0 else f"{v:.{nd}f}") for v in vals)

    lines = ["// @@PROFILI_INIZIO@@",
             "// ── PROFILI DI RIFERIMENTO (nxflow_profili.py) · indice = sorgente*10 + mercato*5 + fascia di volatilità",
             f"// generato il {time.strftime('%Y-%m-%d')} · titoli {len(tick)} · orizzonte {H} barre"]
    lines.append(f"var array<float> pfN = array.from({fmt(cols['n'], 0)})")
    for key in cols:
        if key == "n":
            continue
        lines.append(f"var array<float> pf_{key} = array.from({fmt(cols[key])})")
    os.makedirs("svolta_cache", exist_ok=True)
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines) + "\n// @@PROFILI_FINE@@\n")
    print(f"\nScritto {OUT}  →  mandalo a Claude.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
