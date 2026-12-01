"""
NEXUS Flow — SOLO SUI TITOLI "ALLA SIMONE": trend sempre crescente, volatilità media, entrata + uscita
====================================================================================================
Universo filtrato (calcolato GIORNO PER GIORNO, solo con dati noti quel giorno):
  TREND      sopra la media 200 in salita · trend regolare (correlazione prezzo-tempo a 6 mesi) · momentum 12-1
  VOLATILITÀ volatilità di 2 anni tra il 30° e l'80° percentile dell'S&P quel giorno (né piatti né esplosivi)
Poi prova entrate e uscite:
  ENTRATA    ritracciamento ≥ 0,5 / 1 / 1,5 oscillazioni del titolo · innesco: nessuno / puntino / RSI2<10 / RSI2<5
  MERCATO    nessuno / S&P sopra la media 200
  USCITA     A) torna al massimo prima del calo, max 3 mesi · B) +1,5 osc. con stop −1,5 osc., max 3 mesi
             C) torna al massimo, stop −1,5 osc. · D) tengo 2 mesi
Anti-caso in TRE BLOCCHI di anni: scoperta 2007-13 → validazione 2014-19 → TEST 2020-26 (mai usato per scegliere).
Limite: i fondamentali di NEXUS non si possono ricostruire nel passato; qui c'è solo la parte "di prezzo" della selezione.
Uso:  python3 nxflow_qualita.py   (cartella NEXUS, venv attivo) · 5-15 minuti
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
P_D, P_V, P_T = (2007, 2013), (2014, 2019), (2020, 2026)
MIN_N = 100


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def dedupe(idx, newhi_cum, gap=21):
    keep, last, last_nh = [], -10 ** 9, -1
    for i in idx:
        if i - last >= gap or newhi_cum[i] > last_nh:
            keep.append(i)
            last, last_nh = i, newhi_cum[i]
    return np.array(keep, dtype=int)


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    tick = sorted(t for t in px if not t.startswith("^"))
    spx = px["^GSPC"]
    spx = spx[~spx.index.duplicated()].sort_index()["Close"].astype(float)
    idx = spx.index
    n = len(idx)
    closes = pd.DataFrame({t: px[t][~px[t].index.duplicated()].sort_index()["Close"].astype(float) for t in tick}).reindex(idx)
    rets = closes.pct_change()
    r_mom = (closes.shift(21) / closes.shift(252) - 1).rank(axis=1, pct=True)
    r_vol = rets.rolling(VOL_LEN, min_periods=VOL_LEN).std().rank(axis=1, pct=True)
    s200 = (spx > spx.rolling(200).mean()).values
    spx_f42 = (spx.shift(-42) / spx - 1).values
    TR = {"trend sano": 0.0, "trend regolare (r≥0,7)": 0.7, "trend molto regolare (r≥0,85)": 0.85}
    MOMS = {"mom qualsiasi": 0.0, "mom top 30%": 0.7, "mom top 10%": 0.9}
    VOLS = {"vol qualsiasi": (0, 1.01), "vol media (30-80%)": (0.3, 0.8)}
    DEP = [0.5, 1.0, 1.5]
    TRG = ["nessuno", "puntino", "RSI2<10", "RSI2<5"]
    MKT = ["nessuno", "S&P>SMA200"]
    combos = list(itertools.product(TR, MOMS, VOLS, DEP, TRG, MKT))
    res = {c: [] for c in combos}
    base_rows = []
    print(f"{len(tick)} titoli · {len(combos)} combinazioni…")
    for k, t in enumerate(tick, 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index().reindex(idx)
        if d["Close"].notna().sum() < VOL_LEN + 400:
            continue
        h, l, c, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Volume"))
        sig = c.pct_change().rolling(VOL_LEN, min_periods=VOL_LEN).std()
        oscM = (sig * np.sqrt(21)).values
        hi63 = h.rolling(63).max()
        ph = hi63.values
        ddM = ((1 - c / hi63).values) / oscM
        newhi = (h >= hi63).fillna(False).values
        nh_cum = np.cumsum(newhi)
        sma = c.rolling(200).mean()
        healthy = ((c > sma) & (sma > sma.shift(21))).fillna(False).values
        # il trend si misura PRIMA del calo: regolarità del prezzo a 6 mesi fino a 21 giorni fa
        tr_r = np.log(c).rolling(126).corr(pd.Series(np.arange(n, dtype=float), index=idx)).shift(21).values
        r2 = np.nan_to_num(rsi(c, 2).values, nan=50.0)
        rng = (h - l).replace(0, np.nan)
        try:
            oscR = raw_osc(d.dropna(subset=["Close"])).reindex(idx)
        except Exception:
            continue
        osd = oscR.rolling(50).std(ddof=0)
        clv = ((c - l) / rng).fillna(0.5)
        hist = ((2 * clv - 1) * v).rolling(21).sum()
        o1 = oscR.shift(1)
        pull1 = (ddM >= 1.0) & ~np.isnan(ddM)
        absorb = pull1 & (hist < 0).values & (((oscR < 0) & (oscR >= o1 - 0.1 * osd)) | ((o1 < 0) & (oscR > o1)) | (oscR >= 0)).values
        dot = episodes(np.nan_to_num(absorb).astype(bool), pull1, l.ffill().values, sig.values)
        cv, hv, lv = c.values, h.values, l.values
        stopL, t15 = cv * (1 - 1.5 * oscM), cv * (1 + 1.5 * oscM)
        f_ph, f_st, f_15 = (np.full(n, np.inf) for _ in range(3))
        lmin = np.full(n, np.inf)
        for kk in range(1, 64):
            hk = np.r_[hv[kk:], np.full(kk, np.nan)]
            lk = np.r_[lv[kk:], np.full(kk, np.nan)]
            with np.errstate(invalid="ignore"):
                f_ph[np.isinf(f_ph) & (hk >= ph)] = kk
                f_st[np.isinf(f_st) & (lk <= stopL)] = kk
                f_15[np.isinf(f_15) & (hk >= t15)] = kk
                if kk <= 42:
                    lmin = np.fmin(lmin, lk)
        c42 = np.r_[cv[42:], np.full(42, np.nan)]
        c63 = np.r_[cv[63:], np.full(63, np.nan)]
        ok = c.notna().values & ~np.isnan(oscM) & ~np.isnan(c63)

        def ex(ft, tgt, use_stop):
            fs = f_st if use_stop else np.full(n, np.inf)
            ht = np.isfinite(ft) & (ft < fs)
            hs = np.isfinite(fs) & ~ht
            return (np.where(ht, tgt / cv - 1, np.where(hs, stopL / cv - 1, c63 / cv - 1)),
                    np.where(ht, ft, np.where(hs, fs, 63)))
        eA, dA = ex(f_ph, ph, False)
        eB, dB = ex(f_15, t15, True)
        eC, dC = ex(f_ph, ph, True)
        eD, dD = c42 / cv - 1, np.full(n, 42.0)
        y_min = ((lmin >= cv * (1 - 2 * sig.values)) & np.isfinite(f_15)).astype(float)
        exc = c42 / cv - 1 - spx_f42
        yrs = idx.year.values
        mom = np.nan_to_num(r_mom[t].values)
        vol = np.nan_to_num(r_vol[t].values, nan=-1)
        trm = {kk: (healthy & (np.nan_to_num(tr_r, nan=-1) >= vv)) for kk, vv in TR.items()}
        trm["trend sano"] = healthy
        mm = {kk: mom >= vv for kk, vv in MOMS.items()}
        vm = {kk: (vol >= lo) & (vol <= hi) for kk, (lo, hi) in VOLS.items()}
        dm = {dp: np.nan_to_num(ddM >= dp).astype(bool) for dp in DEP}
        gm = {"nessuno": np.ones(n, bool), "puntino": dot, "RSI2<10": r2 < 10, "RSI2<5": r2 < 5}
        km = {"nessuno": np.ones(n, bool), "S&P>SMA200": s200}
        pack = lambda ev: np.column_stack([yrs[ev], eA[ev], dA[ev], eB[ev], dB[ev], eC[ev], dC[ev], eD[ev], dD[ev],
                                          y_min[ev], exc[ev], np.full(len(ev), float(t in TECH))])
        evb = dedupe(np.flatnonzero(ok & dm[1.0]), nh_cum)
        if len(evb):
            base_rows.append(pack(evb))
        for cmb in combos:
            tr_, mo_, vo_, dp_, tg_, mk_ = cmb
            cond = ok & trm[tr_] & mm[mo_] & vm[vo_] & dm[dp_] & gm[tg_] & km[mk_]
            nz = np.flatnonzero(cond)
            if len(nz):
                ev = dedupe(nz, nh_cum)
                res[cmb].append(pack(ev))
        if k % 50 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()
    ALL = {c: (np.vstack(a) if a else np.zeros((0, 12))) for c, a in res.items()}
    BASE = np.vstack(base_rows)

    def st(A, per):
        A = A[(A[:, 0] >= per[0]) & (A[:, 0] <= per[1])]
        if len(A) == 0:
            return None
        o = dict(n=len(A), ymin=A[:, 9].mean(), exc=A[:, 10].mean())
        for j, nm in ((1, "A"), (3, "B"), (5, "C"), (7, "D")):
            r, dd_ = A[:, j], A[:, j + 1]
            o[nm] = (r.mean(), (r > 0).mean(), np.quantile(r, 0.1), dd_.mean(), r.mean() / max(dd_.mean(), 1) * 21)
        return o

    def fmt(s):
        if s is None:
            return "—"
        a = s["A"]
        return (f"n {s['n']:>5} │ minimo reale {s['ymin'] * 100:>4.1f}% │ USCITA AL MASSIMO: medio {a[0] * 100:>+5.2f}% vincenti {a[1] * 100:>3.0f}% "
                f"peggior10% {a[2] * 100:>6.1f}% giorni {a[3]:>3.0f} AL MESE {a[4] * 100:>+5.2f}% │ al mese con B {s['B'][4] * 100:>+5.2f}% "
                f"C {s['C'][4] * 100:>+5.2f}% D {s['D'][4] * 100:>+5.2f}% │ 2M oltre S&P {s['exc'] * 100:>+5.2f}%")

    name = lambda c: " · ".join(str(x) for x in (c[0], c[1], c[2], f"ritr.≥{c[3]}", c[4], c[5]))
    W = 200
    print("\n" + "═" * W)
    print("RIFERIMENTO: qualsiasi titolo S&P in ritracciamento ≥ 1 oscillazione")
    print("═" * W)
    for p, nm in ((P_D, "scoperta 2007-13"), (P_V, "validazione 2014-19"), (P_T, "TEST 2020-26")):
        print(f"   {nm:<20} {fmt(st(BASE, p))}")
    rows = []
    for cmb, A in ALL.items():
        a, b, c_ = st(A, P_D), st(A, P_V), st(A, P_T)
        if a and b and c_ and a["n"] >= MIN_N and b["n"] >= MIN_N:
            rows.append((cmb, a, b, c_))
    ref = {p: st(BASE, p) for p in (P_D, P_V, P_T)}
    key = lambda s: s["A"][4]
    ra = pd.Series([key(r[1]) for r in rows]).rank()
    rb = pd.Series([key(r[2]) for r in rows]).rank()
    rc = pd.Series([key(r[3]) for r in rows]).rank()
    rows.sort(key=lambda r: -key(r[1]))
    surv = [r for r in rows[:40] if key(r[2]) > key(ref[P_V])]
    surv.sort(key=lambda r: -key(r[2]))
    print("\n" + "═" * W)
    print("OBIETTIVO: GUADAGNO AL MESE con uscita al massimo precedente")
    print(f"   coerenza dell'ordine su {len(rows)} combinazioni: scoperta→validazione {ra.corr(rb):.2f} · validazione→test {rb.corr(rc):.2f}  (casuale ≈ 0 · buono ≥ 0,4)")
    print(f"   delle 40 migliori in scoperta, {len(surv)} sopravvivono · nel TEST battono il riferimento: "
          f"{sum(1 for r in surv if key(r[3]) > key(ref[P_T]))}/{len(surv)}")
    print("═" * W)
    for cmb, a, b, c_ in surv[:10]:
        print(f"   {name(cmb)}")
        print(f"      scoperta    {fmt(a)}")
        print(f"      validazione {fmt(b)}")
        print(f"      TEST        {fmt(c_)}")
    print("\n" + "═" * W)
    print("CONFRONTI DIRETTI SUL TEST 2020-26 (le domande di Simone)")
    print("═" * W)
    for cmb in [("trend sano", "mom qualsiasi", "vol qualsiasi", 1.0, "nessuno", "nessuno"),
                ("trend sano", "mom qualsiasi", "vol media (30-80%)", 1.0, "nessuno", "S&P>SMA200"),
                ("trend regolare (r≥0,7)", "mom qualsiasi", "vol media (30-80%)", 1.0, "nessuno", "S&P>SMA200"),
                ("trend regolare (r≥0,7)", "mom qualsiasi", "vol media (30-80%)", 1.0, "puntino", "S&P>SMA200"),
                ("trend regolare (r≥0,7)", "mom top 30%", "vol media (30-80%)", 1.0, "puntino", "S&P>SMA200"),
                ("trend regolare (r≥0,7)", "mom top 10%", "vol media (30-80%)", 1.0, "puntino", "S&P>SMA200"),
                ("trend molto regolare (r≥0,85)", "mom top 30%", "vol media (30-80%)", 1.0, "puntino", "S&P>SMA200"),
                ("trend sano", "mom top 10%", "vol qualsiasi", 1.0, "puntino", "S&P>SMA200")]:
        if cmb in ALL:
            print(f"   {name(cmb)}")
            for p, nm in ((P_D, "2007-13"), (P_V, "2014-19"), (P_T, "TEST 20-26")):
                print(f"      {nm:<11} {fmt(st(ALL[cmb], p))}")
    print("\nLEGGERE: 'AL MESE' è il guadagno medio per mese di operazione. Una scelta vale se batte il riferimento in TUTTI e tre")
    print("i blocchi. B = target +1,5 osc. con stop · C = massimo con stop · D = tengo 2 mesi.")
    print("Collaudo su dati CASUALI: con meno di ~150 segnali per blocco l''AL MESE' oscilla di ±2 punti per puro caso.")
    print("Quindi contano solo le combinazioni con n ≥ 150 in ogni blocco e una coerenza ≥ 0,4.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
