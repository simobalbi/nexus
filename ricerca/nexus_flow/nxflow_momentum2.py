"""
NEXUS Flow — MOMENTUM + RITRACCIAMENTO, RICERCA ALLARGATA (v2)
==============================================================
Parte dal vantaggio trovato (titolo forte + ritracciamento + puntino + S&P sopra SMA200) e prova TUTTE le varianti
che hanno un senso economico, per vedere se si può fare di meglio senza cadere nel caso.

DIMENSIONI (2.160 combinazioni):
  FORZA DEL TITOLO  tutti · momentum 12-1 top 20% / top 10% · PUNTEGGIO COMBINATO top 20% / top 10%
                    (media delle classifiche di momentum 12-1, vicinanza al massimo di 52 settimane, trend regolare)
                    · vicino al massimo di 52 settimane top 10%
  MERCATO           nessuno · S&P > SMA200 · S&P > SMA200 e > SMA50 · S&P > SMA200 e ampiezza > 50%
                    · S&P > SMA200 e VIX non nel 10% più alto dell'anno
  RITRACCIAMENTO    ≥ 0,5 · 1 · 1,5 · 2 oscillazioni mensili del titolo
  QUALITÀ DEL CALO  qualsiasi · "fresco" (massimo dei 3 mesi entro 30 giorni) · "non rotto" (≤ 3 oscillazioni)
  INNESCO           nessuno · puntino arancione · RSI2 < 10 · RSI2 < 5 · candela di inversione · puntino o RSI2 < 10

ANTI-CASO, IN TRE BLOCCHI DI ANNI:
  SCOPERTA 2007-13  → si ordinano le combinazioni
  VALIDAZIONE 2014-19 → passano solo quelle che battono ancora il riferimento in rendimento e minimo reale
  TEST 2020-26      → giudizio finale, anni MAI usati per scegliere. È l'unico numero da usare.
Esiti (ingresso alla chiusura del segnale, un segnale per ritracciamento):
  minimo reale a 1 mese, rendimento e rendimento in eccesso sull'S&P a 1 e 3 mesi, % positivi, peggior 10%.
Limite: titoli = S&P 500 di oggi.
Uso:  python3 nxflow_momentum2.py   (cartella NEXUS, venv attivo; VIX da svolta_cache/vix.pkl) · 5-15 minuti
"""

import itertools
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_climax import episodes
from nxflow_spike import raw_osc
from nxflow_tech import TECH, load

warnings.filterwarnings("ignore")
VOL_LEN = 504
P_D, P_V, P_T = (2007, 2013), (2014, 2019), (2020, 2026)
MIN_N = 150
COLS = ["year", "f21", "ex21", "f63", "ex63", "real21", "tech"]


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


def get_vix(index):
    p = os.path.join("svolta_cache", "vix.pkl")
    if not os.path.exists(p):
        print("ATTENZIONE: manca svolta_cache/vix.pkl (lancia prima nxflow_vix.py): il filtro VIX sarà ignorato.")
        return pd.Series(0.5, index=index)
    with open(p, "rb") as fh:
        v = pickle.load(fh)
    v = v.reindex(index).ffill()
    return v.rolling(252).apply(lambda x: (x <= x[-1]).mean(), raw=True)


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    tick = sorted(t for t in px if not t.startswith("^"))
    spx = px["^GSPC"]
    spx = spx[~spx.index.duplicated()].sort_index()["Close"].astype(float)
    idx = spx.index
    closes = pd.DataFrame({t: px[t][~px[t].index.duplicated()].sort_index()["Close"].astype(float) for t in tick}).reindex(idx)
    print(f"{len(tick)} titoli · classifiche giornaliere…")
    rk = lambda df: df.rank(axis=1, pct=True)
    r_mom12 = rk(closes.shift(21) / closes.shift(252) - 1)
    r_near = rk(closes / closes.rolling(252).max())
    r_smooth = rk((closes.pct_change() > 0).rolling(252).mean())
    r_combo = rk((r_mom12 + r_near + r_smooth) / 3)
    above50 = (closes > closes.rolling(50).mean()).where(closes.notna()).mean(axis=1)
    s200 = spx > spx.rolling(200).mean()
    s50 = spx > spx.rolling(50).mean()
    vixp = get_vix(idx)
    MKT = {"nessuno": np.ones(len(idx), bool),
           "S&P>SMA200": s200.values,
           "S&P>SMA200 e >SMA50": (s200 & s50).values,
           "S&P>SMA200 e ampiezza>50%": (s200 & (above50 > 0.5)).values,
           "S&P>SMA200 e VIX non estremo": (s200 & (vixp < 0.9)).fillna(False).values}
    spx_f21 = (spx.shift(-21) / spx - 1).values
    spx_f63 = (spx.shift(-63) / spx - 1).values
    MOM = {"tutti": None, "mom12 top20%": ("mom12", 0.8), "mom12 top10%": ("mom12", 0.9),
           "combinato top20%": ("combo", 0.8), "combinato top10%": ("combo", 0.9), "vicino max 52s top10%": ("near", 0.9)}
    DEPTH = [0.5, 1.0, 1.5, 2.0]
    QUAL = ["qualsiasi", "fresco (≤30gg dal max)", "non rotto (≤3 osc.)"]
    TRIG = ["nessuno", "puntino", "RSI2<10", "RSI2<5", "inversione", "puntino o RSI2<10"]
    combos = list(itertools.product(MOM, MKT, DEPTH, QUAL, TRIG))
    res = {c: [] for c in combos}
    print(f"Valuto {len(combos)} combinazioni…")
    for k, t in enumerate(tick, 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index().reindex(idx)
        if d["Close"].notna().sum() < VOL_LEN + 400:
            continue
        h, l, c, o, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Open", "Volume"))
        sig = c.pct_change().rolling(VOL_LEN, min_periods=VOL_LEN).std()
        oscM = (sig * np.sqrt(21)).values
        hi63 = h.rolling(63).max()
        ddM = ((1 - c / hi63).values) / oscM
        newhi = (h >= hi63).fillna(False).values
        nh_cum = np.cumsum(newhi)
        lastHi = pd.Series(np.where(newhi, np.arange(len(idx)), np.nan)).ffill().values
        fresh = (np.arange(len(idx)) - lastHi) <= 30
        r2 = rsi(c, 2).values
        rng = (h - l).replace(0, np.nan)
        rev = ((c > c.shift(1)) & ((c - l) / rng > 0.6)).fillna(False).values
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
        absorb = pull1 & (hist < 0).values & (((oscR < 0) & (oscR >= o1 - 0.1 * osd)) | ((o1 < 0) & (oscR > o1)) | (oscR >= 0)).values
        dot = episodes(np.nan_to_num(absorb).astype(bool), pull1, l.ffill().values, sig.values)
        cv, lv = c.values, l.values
        f21 = np.r_[cv[21:] / cv[:-21] - 1, np.full(21, np.nan)]
        f63 = np.r_[cv[63:] / cv[:-63] - 1, np.full(63, np.nan)]
        lmin21 = pd.Series(lv[::-1]).rolling(21, min_periods=21).min().values[::-1]
        lmin21 = np.r_[lmin21[1:], np.nan]
        real21 = (lmin21 >= cv * (1 - 2 * sig.values)).astype(float)
        yrs = idx.year.values
        base_ok = c.notna().values & ~np.isnan(oscM) & ~np.isnan(f21) & ~np.isnan(f63)
        rmap = {"mom12": r_mom12[t].values, "combo": r_combo[t].values, "near": r_near[t].values}
        momm = {kk: (np.ones(len(idx), bool) if vv is None else np.nan_to_num(rmap[vv[0]] >= vv[1]).astype(bool))
                for kk, vv in MOM.items()}
        depm = {dp: np.nan_to_num(ddM >= dp).astype(bool) for dp in DEPTH}
        qualm = {"qualsiasi": np.ones(len(idx), bool), "fresco (≤30gg dal max)": fresh,
                 "non rotto (≤3 osc.)": np.nan_to_num(ddM <= 3.0).astype(bool)}
        r2n = np.nan_to_num(r2, nan=50.0)
        trigm = {"nessuno": np.ones(len(idx), bool), "puntino": dot, "RSI2<10": r2n < 10, "RSI2<5": r2n < 5,
                 "inversione": rev, "puntino o RSI2<10": dot | (r2n < 10)}
        is_t = float(t in TECH)
        for cmb in combos:
            mom, mkt, dp, q, tr = cmb
            cond = base_ok & momm[mom] & MKT[mkt] & depm[dp] & qualm[q] & trigm[tr]
            nz = np.flatnonzero(cond)
            if len(nz) == 0:
                continue
            ev = dedupe(nz, nh_cum)
            res[cmb].append(np.column_stack([yrs[ev], f21[ev], f21[ev] - spx_f21[ev], f63[ev], f63[ev] - spx_f63[ev],
                                             real21[ev], np.full(len(ev), is_t)]))
        if k % 50 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()

    ALL = {c: (np.vstack(a) if a else np.zeros((0, len(COLS)))) for c, a in res.items()}

    def st(A, per, tech=False):
        A = A[(A[:, 0] >= per[0]) & (A[:, 0] <= per[1])]
        if tech:
            A = A[A[:, 6] == 1]
        if len(A) == 0:
            return None
        return dict(n=len(A), real=A[:, 5].mean(), f21=A[:, 1].mean(), ex21=A[:, 2].mean(), pos=(A[:, 1] > 0).mean(),
                    p10=np.quantile(A[:, 1], 0.1), f63=A[:, 3].mean(), ex63=A[:, 4].mean(),
                    se63=A[:, 4].std() / np.sqrt(len(A)))

    def fmt(s):
        if s is None:
            return "—"
        return (f"n {s['n']:>6} │ minimo reale 1M {s['real'] * 100:>4.1f}% │ 1 mese {s['f21'] * 100:>5.2f}% (eccesso {s['ex21'] * 100:>+5.2f}%) "
                f"positivi {s['pos'] * 100:>3.0f}% peggior10% {s['p10'] * 100:>6.1f}% │ 3 mesi {s['f63'] * 100:>5.1f}% "
                f"(eccesso {s['ex63'] * 100:>+5.1f}% ± {2 * s['se63'] * 100:.1f})")

    def name(c):
        return " · ".join(str(x) for x in (c[0], c[1], f"ritr.≥{c[2]}", c[3], c[4]))

    base = ("tutti", "nessuno", 1.0, "qualsiasi", "nessuno")
    prev = ("mom12 top10%", "S&P>SMA200", 1.0, "qualsiasi", "puntino")
    ref = {p: st(ALL[base], p) for p in (P_D, P_V, P_T)}
    rows = []
    for cmb, A in ALL.items():
        a, b, cT = st(A, P_D), st(A, P_V), st(A, P_T)
        if a and b and cT and a["n"] >= MIN_N and b["n"] >= MIN_N:
            rows.append((cmb, a, b, cT))
    W = 175
    print("\n" + "═" * W)
    print(f"RIFERIMENTO (ritracciamento qualsiasi) e COMBINAZIONE DI IERI ({name(prev)})")
    print("═" * W)
    for p, nm in ((P_D, "scoperta 2007-13"), (P_V, "validazione 2014-19"), (P_T, "TEST 2020-26")):
        print(f"   {nm:<20} riferimento {fmt(ref[p])}")
        print(f"   {'':<20} ieri        {fmt(st(ALL[prev], p))}")

    for key, title in (("ex63", "RENDIMENTO IN ECCESSO A 3 MESI"), ("ex21", "RENDIMENTO IN ECCESSO A 1 MESE"),
                       ("real", "PROBABILITÀ DI MINIMO REALE A 1 MESE")):
        ra = pd.Series([r[1][key] for r in rows]).rank()
        rb = pd.Series([r[2][key] for r in rows]).rank()
        rc = pd.Series([r[3][key] for r in rows]).rank()
        rows.sort(key=lambda r: -r[1][key])
        top = rows[:40]
        surv = [r for r in top if r[2][key] > ref[P_V][key] and r[2]["real"] >= ref[P_V]["real"]]
        surv.sort(key=lambda r: -r[2][key])
        print("\n" + "═" * W)
        print(f"OBIETTIVO: {title}")
        print(f"   coerenza dell'ordine su {len(rows)} combinazioni: scoperta→validazione {ra.corr(rb):.2f} · validazione→test {rb.corr(rc):.2f}"
              f"  (casuale ≈ 0 · buono ≥ 0,4)")
        print(f"   delle 40 migliori in scoperta, {len(surv)} sopravvivono in validazione · nel TEST battono il riferimento: "
              f"{sum(1 for r in surv if r[3][key] > ref[P_T][key])}/{len(surv)}")
        print("═" * W)
        for cmb, a, b, cT in surv[:8]:
            print(f"   {name(cmb)}")
            print(f"      scoperta    {fmt(a)}")
            print(f"      validazione {fmt(b)}")
            print(f"      TEST        {fmt(cT)}")
            tt = st(ALL[cmb], P_T, tech=True)
            print(f"      TEST tech   {fmt(tt)}")

    # combinazione finale: migliore in validazione tra le sopravvissute per eccesso a 3 mesi, anno per anno
    rows.sort(key=lambda r: -r[1]["ex63"])
    surv = [r for r in rows[:40] if r[2]["ex63"] > ref[P_V]["ex63"] and r[2]["real"] >= ref[P_V]["real"]]
    if surv:
        best = max(surv, key=lambda r: r[2]["ex63"])[0]
        A = ALL[best]
        B = ALL[base]
        print("\n" + "═" * W)
        print(f"FINALE (scelta SOLO con scoperta + validazione): {name(best)} · anno per anno contro il riferimento")
        print("═" * W)
        wins = tot = 0
        for y in range(2007, 2027):
            a = A[A[:, 0] == y]
            b = B[B[:, 0] == y]
            if len(a) < 10 or len(b) == 0:
                continue
            if y >= P_T[0]:
                tot += 1
                wins += a[:, 4].mean() > b[:, 4].mean()
            tag = "TEST" if y >= P_T[0] else ("valid." if y >= P_V[0] else "scop.")
            print(f"   {y} {tag:<6} n {len(a):>5} │ eccesso 3 mesi {a[:, 4].mean() * 100:>+6.1f}% vs {b[:, 4].mean() * 100:>+6.1f}% │ "
                  f"minimo reale {a[:, 5].mean() * 100:>5.1f}% vs {b[:, 5].mean() * 100:>5.1f}% │ positivi 1M {(a[:, 1] > 0).mean() * 100:>3.0f}%")
        print(f"   anni del TEST vinti (gli unici che contano: gli altri sono serviti a sceglierla): {wins}/{tot}")
    print("\nLEGGERE: conta SOLO la riga TEST. Una combinazione è davvero migliore di quella di ieri se nel TEST ha eccesso")
    print("e minimo reale più alti e la banda ± (incertezza) non si sovrappone troppo. Coerenze vicine a 0 = la ricerca")
    print("allargata ha trovato solo rumore e conviene restare sulla combinazione semplice.")
    print("Collaudo su dati CASUALI (40 titoli): una coerenza è arrivata a 0,41 e 16/23 hanno battuto il riferimento per caso,")
    print("ma mai entrambe le coerenze sopra 0,4 insieme. Quindi servono ENTRAMBE ≥ 0,4 per lo stesso obiettivo.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
