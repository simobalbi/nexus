"""
NEXUS Flow — Test dei MINIMI
Misura quanto è preciso il puntino di minimo dell'indicatore, usando SOLO prezzo, barrette CVD e linea di assorbimento
(le stesse identiche formule dell'indicatore su TradingView).

Domande a cui risponde, su tutto l'S&P 500:
  1. COPERTURA   — ogni minimo di mercato vero (un minimo importante da cui il titolo è poi risalito) ha avuto
                   almeno un puntino vicino? Su 100 minimi veri, quanti sono stati segnalati?
  2. PRECISIONE  — quando esce il puntino, quanto scende ancora il prezzo prima del minimo vero?
                   (entro −2%, −2/−5%, −5/−10%, −10/−15%, oltre −15%) e quanto sopra il minimo vero sei entrato
  3. TEMPI       — dal puntino, quanti arrivano a +5%, +10%, +15%, +20%, +25%, +30%, +40%, +50% e in quanti giorni
  4. FALLIMENTI  — quante volte, dopo il puntino, scende oltre il −20% e non torna al prezzo d'ingresso entro 6 mesi
  5. RECUPERO    — quando va sotto il prezzo d'ingresso, quanto ci mette a tornarci
Tutto confrontato con il "puntino a occhio": segnare ogni nuovo minimo del prezzo, senza guardare il volume.
E tutto anche solo per i titoli IN TREND RIALZISTA al momento del segnale (il tuo caso d'uso).

Poi prova diverse tarature del puntino e ti dice quella più precisa che segnala comunque quasi tutti i minimi.

Uso (dalla cartella NEXUS, con il venv attivo):
    python3 nxflow_minimi.py
Usa i dati già scaricati da nxflow_lab.py (cartella nxlab_cache). Se non ci sono, li scarica (15-30 minuti).
"""

import glob
import itertools
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

W = 126                                   # finestra di osservazione dopo il puntino: 6 mesi di borsa
TARGETS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
PIV = 10                                  # minimo vero = il più basso di 10 giorni prima e 10 dopo…
PIV_DROP = 0.08                           # …arrivato dopo una discesa di almeno l'8% dal massimo dei 30 giorni prima
COVER_BEFORE, COVER_AFTER = 10, 5         # un minimo è "segnalato" se c'è un puntino da 10 giorni prima a 5 dopo


# ══════════════════════════════════════════════════════════════════
#  DATI (riusa la cache di nxflow_lab.py)
# ══════════════════════════════════════════════════════════════════
def get_data():
    files = sorted(glob.glob(os.path.join("nxlab_cache", "dati_*.pkl")), key=os.path.getmtime)
    if files:
        print(f"Uso i dati già scaricati: {files[-1]}")
        with open(files[-1], "rb") as fh:
            return pickle.load(fh)
    try:
        from nxflow_lab import sp500, load_all
    except ImportError:
        sys.exit("Non trovo né i dati in nxlab_cache né nxflow_lab.py: metti questo file nella cartella NEXUS.")
    print("Nessun dato salvato: scarico l'S&P 500 (15-30 minuti)…")
    return load_all(sp500())


# ══════════════════════════════════════════════════════════════════
#  STESSE FORMULE DELL'INDICATORE (Pine: ta.stdev è la deviazione standard "di popolazione")
# ══════════════════════════════════════════════════════════════════
def sd(x, n):
    return x.rolling(n).std(ddof=0)


def zs(x, n):
    s = sd(x, n)
    return ((x - x.rolling(n).mean()) / s).where(s > 0, 0.0)


def ema(x, n):
    return x.ewm(span=n, adjust=False).mean()


def base_series(d, realfrac):
    h, l, c, v = (d[k].astype(float) for k in ("High", "Low", "Close", "Volume"))
    rng = (h - l).replace(0, np.nan)
    clv = ((c - l) / rng).fillna(0.5)
    frac = realfrac.where(realfrac.notna(), clv)
    delta = (2 * frac - 1) * v
    hist = delta.rolling(21).sum()
    hs = sd(hist, 50)
    histS = (hist / hs).where(hs > 0, 0.0)
    cvd = delta.cumsum()
    volw = (v / ema(v, 50)).fillna(1.0)
    osc = (zs(ema(cvd, 14), 14) - zs(ema(c, 14), 14)) * volw
    osd = sd(osc, 50)
    oscS = (osc / osd).where(osd > 0, 0.0)
    return dict(h=h.values, l=l.values, c=c.values, histS=histS.values, oscS=oscS.values,
                oscLo5=oscS.rolling(5).min().values, idx=d.index)


# ══════════════════════════════════════════════════════════════════
#  PUNTINI (identici al Pine)
# ══════════════════════════════════════════════════════════════════
def rolling_min(a, n):
    return pd.Series(a).rolling(n, min_periods=1).min().values


def dots(s, lowLen, nearPct, turnMin, kind, sweepWin):
    h, l, c, histS, oscS, oscLo5 = s["h"], s["l"], s["c"], s["histS"], s["oscS"], s["oscLo5"]
    n = len(c)
    lowRef = rolling_min(l, lowLen)
    prevOsc = np.r_[np.nan, oscS[:-1]]
    nearLow = l <= lowRef * (1 + nearPct / 100)
    lineUp = (oscS > prevOsc) & (oscS >= oscLo5 + turnMin)
    zone = nearLow & (histS < 0) & lineUp
    out = np.zeros(n, bool)
    if kind in ("zona",):
        out |= zone
    if kind in ("A", "A+B"):
        # A = assorbimento sul minimo: nuovo minimo del prezzo, ma la linea è più alta che al minimo precedente
        nl = np.flatnonzero(l <= lowRef)
        if len(nl) > 1:
            cur, prv = nl[1:], nl[:-1]
            ok = (cur - prv <= 15) & (oscS[cur] > oscS[prv] + 0.2) & (histS[cur] < 0)
            out[cur[ok]] = True
    if kind in ("B", "A+B"):
        # B = sweep: rompe il minimo dell'ultima barra di zona, richiude sopra, la linea non fa un nuovo minimo
        zi = np.flatnonzero(zone)
        if len(zi):
            pos = np.searchsorted(zi, np.arange(n)) - 1          # ultima barra di zona PRIMA di oggi
            has = pos >= 0
            zb = np.where(has, zi[np.clip(pos, 0, None)], -10 ** 9)
            t = np.arange(n)
            okw = has & (t - zb >= 1) & (t - zb <= sweepWin)
            zbs = np.clip(zb, 0, n - 1)
            sw = okw & (l < l[zbs]) & (c > l[zbs]) & (oscS >= oscS[zbs])
            out |= sw
    return out, zone


def price_only_dots(s, lowLen):
    """Il 'puntino a occhio': ogni nuovo minimo del prezzo, senza volume."""
    return s["l"] <= rolling_min(s["l"], lowLen)


# ══════════════════════════════════════════════════════════════════
#  ESITI DI OGNI GIORNO (calcolati una volta, poi letti per ogni puntino)
# ══════════════════════════════════════════════════════════════════
def outcomes(s):
    h, l, c = s["h"], s["l"], s["c"]
    n = len(c)
    nan = np.full(n, np.nan)
    first = {T: nan.copy() for T in TARGETS}
    reached10 = np.zeros(n, bool)
    minPre = c.copy()                       # minimo prima di arrivare a +10% (il "minimo vero" della discesa)
    dayMin = np.zeros(n)
    minAll = c.copy()
    postMaxC = np.full(n, -np.inf)          # massima chiusura dopo il minimo assoluto
    under = nan.copy()                      # primo giorno sotto −5% dall'ingresso
    recov = nan.copy()                      # primo giorno di ritorno al prezzo d'ingresso dopo essere andato sotto
    for d in range(1, W + 1):
        hd = np.r_[h[d:], np.full(d, np.nan)]
        ld = np.r_[l[d:], np.full(d, np.nan)]
        cd = np.r_[c[d:], np.full(d, np.nan)]
        for T in TARGETS:
            m = np.isnan(first[T]) & (hd >= c * (1 + T))
            first[T][m] = d
        upd = (~reached10) & (ld < minPre)
        minPre[upd] = ld[upd]
        dayMin[upd] = d
        reached10 |= hd >= c * 1.10
        newAll = ld < minAll
        minAll[newAll] = ld[newAll]
        postMaxC[newAll] = -np.inf
        postMaxC = np.where(newAll, postMaxC, np.fmax(postMaxC, cd))
        mu = np.isnan(under) & (cd < c * 0.95)
        under[mu] = d
        mr = ~np.isnan(under) & np.isnan(recov) & (cd >= c)
        recov[mr] = d
    pastLow = rolling_min(l, 11)            # minimo dei 10 giorni prima + oggi
    trueLow = np.minimum(pastLow, minPre)
    valid = np.arange(n) < n - W
    ret252 = c / np.r_[np.full(252, np.nan), c[:-252]] - 1
    return dict(first=first, err=np.minimum(minPre / c - 1, 0), above=c / trueLow - 1, dayMin=dayMin,
                fail=(minAll <= c * 0.80) & (postMaxC < c), under=under, recov=recov, valid=valid,
                up=ret252 > 0)


def swing_lows(s):
    l, h = s["l"], s["h"]
    n = len(l)
    ser = pd.Series(l)
    is_min = ser == ser.rolling(2 * PIV + 1, center=True).min()
    prevHi = pd.Series(h).rolling(30).max().shift(1).values
    drop = 1 - l / prevHi
    idx = np.flatnonzero(is_min.values & (drop >= PIV_DROP))
    return idx[(idx >= 30) & (idx < n - PIV)]


# ══════════════════════════════════════════════════════════════════
#  VALUTAZIONE
# ══════════════════════════════════════════════════════════════════
def collect(stocks, maker, uptrend_only):
    rows, cov_tot, cov_hit, cov_dist = [], 0, 0, []
    for s, o, piv in stocks:
        dt = maker(s)
        sel = dt & o["valid"]
        if uptrend_only:
            sel &= o["up"]
        ii = np.flatnonzero(sel)
        if len(ii):
            df = pd.DataFrame({"err": o["err"][ii], "above": o["above"][ii], "dayMin": o["dayMin"][ii],
                               "fail": o["fail"][ii], "under": o["under"][ii], "recov": o["recov"][ii]})
            for T in TARGETS:
                df[f"t{int(T * 100)}"] = o["first"][T][ii]
            rows.append(df)
        # copertura dei minimi veri
        for p in piv:
            if uptrend_only and not o["up"][p]:
                continue
            if p + COVER_AFTER >= len(dt):
                continue
            cov_tot += 1
            w = np.flatnonzero(dt[max(0, p - COVER_BEFORE): p + COVER_AFTER + 1])
            if len(w):
                cov_hit += 1
                j = w + max(0, p - COVER_BEFORE)
                cov_dist.append(np.min(s["c"][j] / s["l"][p] - 1))
    ev = pd.concat(rows) if rows else pd.DataFrame()
    return ev, cov_tot, cov_hit, np.array(cov_dist)


def summary(ev, cov_tot, cov_hit, cov_dist):
    if ev.empty:
        return None
    return dict(n=len(ev), cop=cov_hit / max(cov_tot, 1), minimi=cov_tot,
                entro5=(ev["err"] >= -0.05).mean(), mediana_err=ev["err"].median(),
                oltre15=(ev["err"] < -0.15).mean(), sopra_min=ev["above"].median(),
                hit10=ev["t10"].notna().mean(), hit20=ev["t20"].notna().mean(), fail=ev["fail"].mean(),
                dist_cop=np.median(cov_dist) if len(cov_dist) else np.nan)


def print_detail(ev, label):
    n = len(ev)
    print(f"\n── {label} · {n} puntini ──")
    print("PRECISIONE · quanto scende ancora dopo il puntino, prima del minimo vero (su 100 puntini):")
    bins = [(-np.inf, -0.15, "oltre −15%"), (-0.15, -0.10, "−10/−15%"), (-0.10, -0.05, "−5/−10%"),
            (-0.05, -0.02, "−2/−5%"), (-0.02, 0.0001, "entro −2%")]
    for lo, hi, lb in reversed(bins):
        m = (ev["err"] >= lo) & (ev["err"] < hi)
        print(f"  {lb:>11} │ {m.mean() * 100:>4.0f}   (giorni medi dal puntino al minimo vero: "
              f"{ev.loc[m, 'dayMin'].mean():.0f})" if m.any() else f"  {lb:>11} │    0")
    q = ev["above"].quantile([0.25, 0.5, 0.75]) * 100
    print(f"  ingresso sopra il minimo vero: un puntino su 4 entro {q[0.25]:.1f}% · la metà entro {q[0.5]:.1f}% · "
          f"tre su 4 entro {q[0.75]:.1f}%")
    print("TEMPI · dal puntino (entro 6 mesi):")
    print(f"  {'obiettivo':>9} │ {'arrivati':>8} │ {'giorni medi':>11} │ {'giorni mediani':>14}")
    for T in TARGETS:
        x = ev[f"t{int(T * 100)}"]
        print(f"  {'+' + str(int(T * 100)) + '%':>9} │ {x.notna().mean() * 100:>7.0f}% │ "
              f"{(x.mean() if x.notna().any() else np.nan):>11.0f} │ {(x.median() if x.notna().any() else np.nan):>14.0f}")
    went = ev["under"].notna()
    print("RISCHIO:")
    print(f"  va sotto il prezzo d'ingresso di oltre il 5%: {went.mean() * 100:.0f} puntini su 100")
    if went.any():
        rec = ev.loc[went, "recov"]
        print(f"    di questi, tornano al prezzo d'ingresso entro 6 mesi: {rec.notna().mean() * 100:.0f}% · "
              f"in {rec.median():.0f} giorni (mediana)")
    print(f"  FALLIMENTI (oltre −20% e non torna al prezzo d'ingresso entro 6 mesi): {ev['fail'].mean() * 100:.1f} su 100")


def main():
    t0 = time.time()
    raw = get_data()
    print(f"{len(raw)} titoli. Calcolo barrette, linea ed esiti (una volta sola)…")
    stocks = []
    for i, (t, (d, r)) in enumerate(raw.items(), 1):
        if len(d) < 400:
            continue
        s = base_series(d, r)
        stocks.append((s, outcomes(s), swing_lows(s)))
        if i % 50 == 0:
            print(f"  {i}/{len(raw)}", end="\r")
    print()

    grid = []
    for lowLen, nearPct, turnMin in itertools.product([10, 20], [2.0, 3.0, 5.0], [0.2, 0.4]):
        grid.append((lowLen, nearPct, turnMin, "zona", 0))
        grid.append((lowLen, nearPct, turnMin, "A", 0))
        for sw in (5, 10):
            grid.append((lowLen, nearPct, turnMin, "B", sw))
            grid.append((lowLen, nearPct, turnMin, "A+B", sw))
    print(f"Provo {len(grid)} tarature del puntino…")
    res = []
    for k, g in enumerate(grid, 1):
        print(f"  {k}/{len(grid)}", end="\r")
        ev, ct, ch, cd = collect(stocks, lambda s, g=g: dots(s, *g)[0], uptrend_only=True)
        sm = summary(ev, ct, ch, cd)
        if sm:
            res.append(dict(zip(["giorni_min", "vicino_%", "risalita_linea", "puntino", "sweep_gg"], g), **sm))
    print()
    R = pd.DataFrame(res)
    R.to_csv("nxflow_minimi_tarature.csv", index=False)

    base = {}
    for lowLen in (10, 20):
        ev, ct, ch, cd = collect(stocks, lambda s, L=lowLen: price_only_dots(s, L), uptrend_only=True)
        base[lowLen] = (ev, summary(ev, ct, ch, cd))

    print("\n" + "═" * 118)
    print("TITOLI IN TREND RIALZISTA (rendimento a 12 mesi positivo al momento del segnale) · tarature migliori")
    print("Regola: tra le tarature che segnalano almeno il 70% dei minimi veri, la più precisa (più puntini entro −5%)")
    print("═" * 118)
    ok = R[R["cop"] >= 0.70].sort_values("entro5", ascending=False)
    if ok.empty:
        print("Nessuna taratura arriva al 70% dei minimi segnalati: mostro le più complete.")
        ok = R.sort_values("cop", ascending=False)
    hdr = (f"{'#':>2} {'puntino':>7} {'gg min':>6} {'vicino':>6} {'linea':>5} {'sweep':>5} │ {'puntini':>7} "
           f"{'minimi segn.':>12} │ {'entro −5%':>9} {'mediana scende':>14} {'oltre −15%':>10} {'sopra min':>9} │ "
           f"{'+10%':>5} {'+20%':>5} {'fallim.':>7}")
    print(hdr)

    def line(i, lab, r):
        return (f"{i:>2} {lab:>7} {int(r['giorni_min']) if 'giorni_min' in r else '':>6} "
                f"{(str(r['vicino_%']) + '%') if 'vicino_%' in r else '':>6} {r.get('risalita_linea', ''):>5} "
                f"{(int(r['sweep_gg']) if r.get('sweep_gg') else '—') if 'sweep_gg' in r else '':>5} │ {int(r['n']):>7} "
                f"{r['cop'] * 100:>11.0f}% │ {r['entro5'] * 100:>8.0f}% {r['mediana_err'] * 100:>13.1f}% "
                f"{r['oltre15'] * 100:>9.0f}% {r['sopra_min'] * 100:>8.1f}% │ {r['hit10'] * 100:>4.0f}% "
                f"{r['hit20'] * 100:>4.0f}% {r['fail'] * 100:>6.1f}%")

    top = ok.head(10)
    for i, (_, r) in enumerate(top.iterrows(), 1):
        print(line(i, r["puntino"], r))
    for L, (ev, sm) in base.items():
        if sm:
            sm = dict(sm, giorni_min=L)
            print(line(0, "a occhio", sm) + "   ← ogni nuovo minimo, senza volume")
    print("\nLE PIÙ PRECISE in assoluto (anche se segnalano meno minimi, purché almeno il 40%):")
    print(hdr)
    prec = R[R["cop"] >= 0.40].sort_values("entro5", ascending=False).head(8)
    for i, (_, r) in enumerate(prec.iterrows(), 1):
        print(line(i, r["puntino"], r))
    print("\nLEGENDA")
    print("  puntino     zona = ogni barra di zona di minimo · A = assorbimento sul minimo (nuovo minimo del prezzo, linea")
    print("              più alta del minimo precedente) · B = sweep (rompe il minimo della zona e richiude sopra, linea che")
    print("              tiene) · A+B = entrambi")
    print("  minimi segn. = su 100 minimi veri, quanti hanno almeno un puntino da 10 giorni prima a 5 dopo")
    print("  entro −5%    = puntini dopo i quali il prezzo è sceso al massimo del 5% prima del minimo vero")
    print("  sopra min    = di quanto (mediana) il prezzo d'ingresso è sopra il minimo vero della discesa")
    print("  fallim.      = scende oltre il −20% e non torna al prezzo d'ingresso entro 6 mesi")

    if len(top):
        r = top.iloc[0]
        g = (int(r["giorni_min"]), float(r["vicino_%"]), float(r["risalita_linea"]), r["puntino"], int(r["sweep_gg"]))
        ev, *_ = collect(stocks, lambda s: dots(s, *g)[0], uptrend_only=True)
        print_detail(ev, f"TARATURA MIGLIORE ({g[3]}, minimo {g[0]} gg, vicino {g[1]}%, linea +{g[2]}"
                         f"{', sweep ' + str(g[4]) + ' gg' if g[4] else ''}) · titoli in trend rialzista")
        evb = base[g[0]][0]
        print_detail(evb, f"CONFRONTO · puntino a occhio (ogni nuovo minimo a {g[0]} giorni, senza volume)")
        eva, *_ = collect(stocks, lambda s: dots(s, *g)[0], uptrend_only=False)
        print_detail(eva, "STESSA TARATURA · TUTTI i titoli (anche non in trend), solo per riferimento")
        print("\nIMPOSTAZIONI DA METTERE NELL'INDICATORE:")
        print(f"  Tipo di puntino: {g[3]} · Minimo di riferimento: {g[0]} giorni · Zona: entro {g[1]}% dal minimo · "
              f"Risalita della linea: {g[2]}" + (f" · Sweep: entro {g[4]} giorni" if g[4] else ""))
    print(f"\nFatto in {(time.time() - t0) / 60:.1f} minuti. Tutte le tarature in nxflow_minimi_tarature.csv")


if __name__ == "__main__":
    main()
