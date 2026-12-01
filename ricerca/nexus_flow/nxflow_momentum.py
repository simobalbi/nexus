"""
NEXUS Flow — MOMENTUM + RITRACCIAMENTO: RICERCA COMPLETA DEL VANTAGGIO
=====================================================================
Domanda: comprare il ritracciamento di un titolo FORTE (momentum alto, trend sano) rende più che comprare il
ritracciamento di un titolo qualsiasi? E quale combinazione dà la maggiore probabilità di un minimo reale?

Basi accademiche usate (tutte note e replicate da decenni):
  · momentum 12-1 (Jegadeesh-Titman): chi ha fatto meglio negli ultimi 12 mesi (escluso l'ultimo) tende a continuare
  · inversione di breve: i cali delle ultime 1-4 settimane tendono a recuperare
  · vicinanza al massimo di 52 settimane (George-Hwang) · trend "liscio" (Da-Gurun-Warachka) · bassa volatilità
Più i nostri strumenti: profondità del ritracciamento in oscillazioni del titolo, puntino arancione, RSI(2),
candela di inversione, mercato sopra la media 200.

Metodo (anti-autoinganno):
  1. EPISODI, non giorni: un segnale per ritracciamento (si riarma dopo 21 giorni o a un nuovo massimo dei 3 mesi),
     così lo stesso calo non viene contato 20 volte.
  2. 192 combinazioni definite PRIMA di guardare i risultati.
  3. SCOPERTA 2007-2016: si sceglie la combinazione migliore. CONFERMA 2017-2026: la si giudica su anni mai usati.
     Si mostrano le prime 10 della scoperta con il loro risultato in conferma: se l'ordine non regge, è rumore.
  4. Rendimenti anche IN ECCESSO rispetto all'S&P negli stessi giorni (toglie l'effetto del mercato).
Esiti per ogni segnale (ingresso alla chiusura del giorno del segnale):
  MINIMO REALE 1M = nei 21 giorni successivi il prezzo non scende più di 2 movimenti giornalieri sotto l'ingresso
  rendimento a 1 mese e 3 mesi, in eccesso sull'S&P, % positivi, peggior 10%, discesa massima mediana nel mese.
Limite noto: l'elenco titoli è l'S&P 500 di OGGI (chi è uscito dall'indice manca). Gonfia un po' i rendimenti
assoluti, molto meno i confronti tra combinazioni.
Uso:  python3 nxflow_momentum.py   (cartella NEXUS, venv attivo) · 5-15 minuti
"""

import itertools
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_climax import episodes
from nxflow_spike import raw_osc
from nxflow_tech import TECH, load

warnings.filterwarnings("ignore")
VOL_LEN = 504
DISC = (2007, 2016)
CONF = (2017, 2026)
MIN_N = 300


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def dedupe(idx, newhi_cum, gap=21):
    keep = []
    last = -10 ** 9
    last_nh = -1
    for i in idx:
        if i - last >= gap or newhi_cum[i] > last_nh:
            keep.append(i)
            last = i
            last_nh = newhi_cum[i]
    return np.array(keep, dtype=int)


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    tick = sorted(t for t in px if not t.startswith("^"))
    spx = px["^GSPC"]
    spx = spx[~spx.index.duplicated()].sort_index()["Close"].astype(float)
    idx = spx.index
    closes = pd.DataFrame({t: px[t][~px[t].index.duplicated()].sort_index()["Close"].astype(float) for t in tick}).reindex(idx)
    print(f"{len(tick)} titoli · calcolo le classifiche di momentum giorno per giorno…")
    # classifiche trasversali (note quel giorno)
    mom12 = closes.shift(21) / closes.shift(252) - 1
    mom6 = closes.shift(21) / closes.shift(126) - 1
    near52 = closes / closes.rolling(252).max()
    rets = closes.pct_change()
    vol1y = rets.rolling(252).std()
    smooth = (rets > 0).rolling(252).mean()                      # quota di giorni positivi: trend "liscio"
    R = {"mom12": mom12.rank(axis=1, pct=True), "mom6": mom6.rank(axis=1, pct=True),
         "near52": near52.rank(axis=1, pct=True), "lowvol": (-vol1y).rank(axis=1, pct=True),
         "smooth": smooth.rank(axis=1, pct=True)}
    spx_up = (spx > spx.rolling(200).mean()).values
    spx_f21 = (spx.shift(-21) / spx - 1).values
    spx_f63 = (spx.shift(-63) / spx - 1).values

    MOM = {"tutti": None, "mom top 30%": 0.7, "mom top 20%": 0.8, "mom top 10%": 0.9}
    TREND = ["nessuno", "sopra SMA200 in salita"]
    DEPTH = [1.0, 1.5, 2.0]
    TRIG = ["nessuno", "puntino arancione", "RSI2 < 10", "candela di inversione"]
    MKT = ["nessuno", "S&P sopra SMA200"]
    combos = list(itertools.product(MOM, TREND, DEPTH, TRIG, MKT))
    res = {c: [] for c in combos}
    deciles = []
    print(f"Valuto {len(combos)} combinazioni su ogni titolo…")
    for k, t in enumerate(tick, 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index().reindex(idx)
        if d["Close"].notna().sum() < VOL_LEN + 400:
            continue
        h, l, c, o, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Open", "Volume"))
        ok = c.notna().values
        sig = c.pct_change().rolling(VOL_LEN, min_periods=VOL_LEN).std()
        oscM = (sig * np.sqrt(21)).values
        hi63 = h.rolling(63).max()
        ddM = ((1 - c / hi63).values) / oscM
        newhi = (h >= hi63).fillna(False).values
        nh_cum = np.cumsum(newhi)
        s200 = c.rolling(200).mean()
        trend_ok = ((c > s200) & (s200 > s200.shift(21))).fillna(False).values
        r2 = rsi(c, 2).values
        rng = (h - l).replace(0, np.nan)
        rev = ((c > c.shift(1)) & ((c - l) / rng > 0.6)).fillna(False).values
        # puntino arancione (come nell'indicatore, delta dalle candele)
        dsub = d.dropna(subset=["Close"])
        try:
            oscR = raw_osc(dsub).reindex(idx)
        except Exception:
            continue
        osd = oscR.rolling(50).std(ddof=0)
        clv = ((c - l) / rng).fillna(0.5)
        hist = ((2 * clv - 1) * v).rolling(21).sum()
        o1 = oscR.shift(1)
        pull1 = (ddM >= 1.0) & ~np.isnan(ddM)
        absorb = (pull1 & (hist < 0).values & (((oscR < 0) & (oscR >= o1 - 0.1 * osd)) | ((o1 < 0) & (oscR > o1)) | (oscR >= 0)).values)
        dot = episodes(np.nan_to_num(absorb).astype(bool), pull1, l.ffill().values, sig.values)
        cv, lv = c.values, l.values
        f21 = np.r_[cv[21:] / cv[:-21] - 1, np.full(21, np.nan)]
        f63 = np.r_[cv[63:] / cv[:-63] - 1, np.full(63, np.nan)]
        lmin21 = pd.Series(lv[::-1]).rolling(21, min_periods=21).min().values[::-1]
        lmin21 = np.r_[lmin21[1:], np.nan]
        real21 = (lmin21 >= cv * (1 - 2 * sig.values)).astype(float)
        mae21 = lmin21 / cv - 1
        yrs = idx.year.values
        base_ok = ok & ~np.isnan(oscM) & ~np.isnan(f21)
        mr = {kk: R[kk][t].values for kk in R}
        # tabella per decili di momentum (ritracciamento ≥ 1 oscillazione, nessun altro filtro)
        ev = dedupe(np.flatnonzero(base_ok & (ddM >= 1.0)), nh_cum)
        for i in ev:
            if not np.isnan(mr["mom12"][i]):
                deciles.append((min(int(mr["mom12"][i] * 10), 9) + 1, yrs[i], f21[i], f21[i] - spx_f21[i], real21[i]))
        trig_map = {"nessuno": np.ones(len(cv), bool), "puntino arancione": dot,
                    "RSI2 < 10": np.nan_to_num(r2 < 10).astype(bool), "candela di inversione": rev}
        for (mom, trend, depth, trig, mkt) in combos:
            cond = base_ok & (ddM >= depth) & trig_map[trig]
            if MOM[mom] is not None:
                cond &= np.nan_to_num(mr["mom12"] >= MOM[mom]).astype(bool)
            if trend != "nessuno":
                cond &= trend_ok
            if mkt != "nessuno":
                cond &= spx_up
            ev = dedupe(np.flatnonzero(cond), nh_cum)
            if len(ev):
                res[(mom, trend, depth, trig, mkt)].append(np.column_stack(
                    [yrs[ev], f21[ev], f21[ev] - spx_f21[ev], f63[ev], f63[ev] - spx_f63[ev], real21[ev], mae21[ev]]))
        if k % 50 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()
    cols = ["year", "f21", "ex21", "f63", "ex63", "real21", "mae21"]

    def stats(A):
        if A is None or len(A) == 0:
            return None
        X = pd.DataFrame(A, columns=cols)
        return dict(n=len(X), real=X["real21"].mean(), f21=X["f21"].mean(), f21m=X["f21"].median(),
                    ex21=X["ex21"].mean(), pos=(X["f21"] > 0).mean(), p10=X["f21"].quantile(0.1),
                    f63=X["f63"].mean(), ex63=X["ex63"].mean(), mae=X["mae21"].median())

    def fmt(s):
        if s is None:
            return "—"
        return (f"n {s['n']:>6} │ MINIMO REALE 1M {s['real'] * 100:>4.1f}% │ 1 mese: media {s['f21'] * 100:>5.2f}% med. {s['f21m'] * 100:>5.2f}% "
                f"eccesso {s['ex21'] * 100:>+5.2f}% positivi {s['pos'] * 100:>3.0f}% peggior10% {s['p10'] * 100:>6.1f}% │ "
                f"3 mesi: media {s['f63'] * 100:>5.1f}% eccesso {s['ex63'] * 100:>+5.1f}% │ discesa max med. {s['mae'] * 100:>5.1f}%")

    def part(arrs, lo, hi):
        if not arrs:
            return None
        A = np.vstack(arrs)
        A = A[(A[:, 0] >= lo) & (A[:, 0] <= hi) & ~np.isnan(A[:, 1])]
        return A

    W = 170
    DD = pd.DataFrame(deciles, columns=["dec", "year", "f21", "ex21", "real21"])
    print("\n" + "═" * W)
    print("1 · LA BASE: ritracciamenti (≥ 1 oscillazione) divisi per decile di MOMENTUM 12-1 (10 = i più forti del mercato)")
    print("═" * W)
    for (lo, hi), nm in ((DISC, "scoperta 2007-16"), (CONF, "conferma 2017-26")):
        print(f"   {nm}")
        X = DD[(DD["year"] >= lo) & (DD["year"] <= hi)]
        for dcl in range(1, 11):
            Y = X[X["dec"] == dcl]
            print(f"     decile {dcl:>2}: n {len(Y):>6} │ minimo reale 1M {Y['real21'].mean() * 100:>4.1f}% │ 1 mese media "
                  f"{Y['f21'].mean() * 100:>5.2f}% │ eccesso su S&P {Y['ex21'].mean() * 100:>+5.2f}% │ positivi {(Y['f21'] > 0).mean() * 100:>3.0f}%")

    S = []
    for cmb, arrs in res.items():
        a = stats(part(arrs, *DISC))
        b = stats(part(arrs, *CONF))
        if a and b and a["n"] >= MIN_N:
            S.append((cmb, a, b))
    base = ("tutti", "nessuno", 1.0, "nessuno", "nessuno")
    ba, bb = stats(part(res[base], *DISC)), stats(part(res[base], *CONF))

    def name(c):
        return f"{c[0]} · trend {c[1]} · ritr. ≥{c[2]} osc. · {c[3]} · mercato {c[4]}"

    for key, title in (("ex21", "RENDIMENTO IN ECCESSO A 1 MESE"), ("real", "PROBABILITÀ DI MINIMO REALE A 1 MESE")):
        S.sort(key=lambda x: -x[1][key])
        print("\n" + "═" * W)
        print(f"2 · LE 10 MIGLIORI COMBINAZIONI PER {title} SCELTE SUL 2007-16 · e come sono andate sul 2017-26 (mai viste)")
        print("═" * W)
        print(f"   RIFERIMENTO: {name(base)}")
        print(f"      scoperta {fmt(ba)}")
        print(f"      conferma {fmt(bb)}")
        for c, a, b in S[:10]:
            print(f"   {name(c)}")
            print(f"      scoperta {fmt(a)}")
            print(f"      conferma {fmt(b)}")
        top = [x for x in S[:10]]
        beat = sum(1 for _, a, b in top if b[key] > bb[key])
        print(f"   → in conferma {beat}/10 battono ancora il riferimento")
        ra = pd.Series([x[1][key] for x in S]).rank()
        rb = pd.Series([x[2][key] for x in S]).rank()
        print(f"   → coerenza dell'ordine scoperta→conferma su tutte le {len(S)} combinazioni (correlazione di rango): {ra.corr(rb):.2f}"
              f"   (vicino a 0 = rumore · sopra 0,3 = le scelte reggono)")

    S.sort(key=lambda x: -x[1]["ex21"])
    best = S[0][0]
    print("\n" + "═" * W)
    print(f"3 · LA COMBINAZIONE SCELTA (migliore in scoperta): {name(best)}")
    print("    anno per anno, in eccesso su S&P a 1 mese e minimo reale, contro il riferimento")
    print("═" * W)
    A = np.vstack(res[best])
    Bx = np.vstack(res[base])
    wins = 0
    tot = 0
    for y in range(2007, 2027):
        a = A[(A[:, 0] == y) & ~np.isnan(A[:, 1])]
        b = Bx[(Bx[:, 0] == y) & ~np.isnan(Bx[:, 1])]
        if len(a) < 10 or len(b) == 0:
            continue
        tot += 1
        wins += a[:, 2].mean() > b[:, 2].mean()
        print(f"   {y}: n {len(a):>5} │ eccesso {a[:, 2].mean() * 100:>+6.2f}% vs {b[:, 2].mean() * 100:>+6.2f}% │ minimo reale "
              f"{a[:, 5].mean() * 100:>5.1f}% vs {b[:, 5].mean() * 100:>5.1f}%")
    print(f"   anni vinti: {wins}/{tot}")
    print("\nCOME LEGGERE: il vantaggio esiste se (1) i decili alti di momentum battono quelli bassi in ENTRAMBI i periodi,")
    print("(2) le migliori combinazioni della scoperta restano sopra il riferimento in conferma e la correlazione di rango è")
    print("positiva, (3) la combinazione scelta vince la gran parte degli anni. Il numero da usare è quello della CONFERMA.")
    print("Collaudo su dati CASUALI: correlazione di rango 0,01-0,22, 11 anni vinti su 20 e differenze di qualche punto")
    print("per puro caso. Quindi servono correlazione ≥ 0,4, almeno 14 anni su 20 e differenze nette in conferma.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
