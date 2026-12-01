"""
NEXUS Flow — TEST TRIMESTRALI: conviene NON entrare nei 5 o 10 giorni prima dei conti?
=====================================================================================
Idea: molte delle perdite peggiori arrivano quando si entra poco prima della trimestrale e il titolo fa un gap.
Per ogni segnale guarda quanti giorni di borsa mancano alla trimestrale successiva e confronta:
  tutti i segnali · senza i segnali nei 10 giorni prima · senza quelli nei 5 giorni prima
  · e, per capire, SOLO quelli nei 5 / 6-10 giorni prima e quelli nei 5 giorni DOPO i conti
Gruppi di segnali:
  RIFERIMENTO     qualsiasi ritracciamento ≥ 1 oscillazione
  PUNTINO         puntino arancione + S&P sopra la media 200
  TUOI TITOLI     trend molto regolare + momentum top 30% + volatilità media + puntino + S&P sopra la media 200
  RICETTA A       momentum top 10% + puntino + S&P sopra la media 200
Uscita: torna al massimo prima del calo (max 3 mesi). Le date delle trimestrali sono note in anticipo (calendario),
quindi usarle non è senno di poi.
Le date vengono scaricate una volta da Yahoo (serve internet, ~10-20 minuti la prima volta) e salvate in
svolta_cache/trimestrali.pkl. Yahoo copre di solito gli ultimi ~15-25 anni; dove mancano, il segnale è escluso.
Uso:  python3 nxflow_trimestrali.py   (cartella NEXUS, venv attivo)
"""

import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_climax import episodes
from nxflow_spike import raw_osc
from nxflow_tech import load

warnings.filterwarnings("ignore")
VOL_LEN = 504
CACHE = os.path.join("svolta_cache", "trimestrali.pkl")
BLOCKS = ((2007, 2013), (2014, 2019), (2020, 2026))


def dedupe(idx, newhi_cum, gap=21):
    keep, last, last_nh = [], -10 ** 9, -1
    for i in idx:
        if i - last >= gap or newhi_cum[i] > last_nh:
            keep.append(i)
            last, last_nh = i, newhi_cum[i]
    return np.array(keep, dtype=int)


def get_earnings(tickers):
    E = {}
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as fh:
            E = pickle.load(fh)
    todo = [t for t in tickers if t not in E]
    if todo:
        import yfinance as yf
        print(f"Scarico le date delle trimestrali per {len(todo)} titoli (solo la prima volta)…")
        for k, t in enumerate(todo, 1):
            dates = None
            for attempt in range(3):
                try:
                    df = yf.Ticker(t.replace(".", "-")).get_earnings_dates(limit=100)
                    if df is not None and len(df):
                        dates = sorted(set(pd.to_datetime(df.index).tz_localize(None).normalize()))
                    break
                except Exception:
                    time.sleep(2 + attempt * 3)
            E[t] = dates or []
            if k % 20 == 0:
                print(f"  {k}/{len(todo)}", end="\r")
                with open(CACHE, "wb") as fh:
                    pickle.dump(E, fh)
            time.sleep(0.3)
        os.makedirs("svolta_cache", exist_ok=True)
        with open(CACHE, "wb") as fh:
            pickle.dump(E, fh)
        print()
    return E


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    tick = sorted(t for t in px if not t.startswith("^"))
    E = get_earnings(tick)
    have = sum(1 for t in tick if len(E.get(t, [])) >= 8)
    print(f"Titoli con date delle trimestrali disponibili: {have}/{len(tick)}")
    spx = px["^GSPC"]
    spx = spx[~spx.index.duplicated()].sort_index()["Close"].astype(float)
    idx = spx.index
    n = len(idx)
    closes = pd.DataFrame({t: px[t][~px[t].index.duplicated()].sort_index()["Close"].astype(float) for t in tick}).reindex(idx)
    r_mom = (closes.shift(21) / closes.shift(252) - 1).rank(axis=1, pct=True)
    r_vol = closes.pct_change().rolling(VOL_LEN, min_periods=VOL_LEN).std().rank(axis=1, pct=True)
    s200 = (spx > spx.rolling(200).mean()).values
    rows = []
    for k, t in enumerate(tick, 1):
        ed = E.get(t, [])
        if len(ed) < 8:
            continue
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
        nh_cum = np.cumsum((h >= hi63).fillna(False).values)
        sma = c.rolling(200).mean()
        healthy = ((c > sma) & (sma > sma.shift(21))).fillna(False).values
        tr_r = np.log(c).rolling(126).corr(pd.Series(np.arange(n, dtype=float), index=idx)).shift(21).values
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
        cv, hv = c.values, h.values
        f_ph = np.full(n, np.inf)
        for kk in range(1, 64):
            hk = np.r_[hv[kk:], np.full(kk, np.nan)]
            with np.errstate(invalid="ignore"):
                f_ph[np.isinf(f_ph) & (hk >= ph)] = kk
        c63 = np.r_[cv[63:], np.full(63, np.nan)]
        ret = np.where(np.isfinite(f_ph), ph / cv - 1, c63 / cv - 1)
        days = np.where(np.isfinite(f_ph), f_ph, 63)
        gapd = np.r_[np.nan, (d["Open"].astype(float).values[1:] / cv[:-1] - 1)]
        # giorni di borsa alla prossima trimestrale e dalla precedente
        epos = np.searchsorted(idx.values, np.array(ed, dtype="datetime64[ns]"))
        epos = epos[(epos > 0) & (epos < n)]
        nxt = np.searchsorted(epos, np.arange(n), side="left")
        to_next = np.where(nxt < len(epos), epos[np.minimum(nxt, len(epos) - 1)] - np.arange(n), 999)
        prv = np.searchsorted(epos, np.arange(n), side="right") - 1
        since = np.where(prv >= 0, np.arange(n) - epos[np.maximum(prv, 0)], 999)
        first_e, last_e = idx[epos.min()], idx[epos.max()]
        inside = (idx >= first_e) & (idx <= last_e + pd.Timedelta(days=100))
        # perdita da gap della trimestrale durante l'operazione
        ok = c.notna().values & ~np.isnan(oscM) & ~np.isnan(c63) & inside
        mom = np.nan_to_num(r_mom[t].values)
        vol = np.nan_to_num(r_vol[t].values, nan=-1)
        groups = {"RIFERIMENTO": ok & (np.nan_to_num(ddM) >= 1),
                  "PUNTINO": ok & dot & s200,
                  "TUOI TITOLI": ok & dot & s200 & healthy & (np.nan_to_num(tr_r, nan=-1) >= 0.85) & (mom >= 0.7) & (vol >= 0.3) & (vol <= 0.8),
                  "RICETTA A": ok & dot & s200 & (mom >= 0.9)}
        for g, cond in groups.items():
            ev = dedupe(np.flatnonzero(cond), nh_cum)
            for i in ev:
                tn = to_next[i]
                end = i + int(days[i])
                eg = np.nan
                if tn <= days[i] and i + tn < n:
                    eg = gapd[i + tn] if not np.isnan(gapd[i + tn]) else np.nan
                rows.append((g, idx.year[i], ret[i], days[i], tn, since[i], eg))
        if k % 50 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()
    D = pd.DataFrame(rows, columns=["g", "year", "ret", "days", "to_next", "since", "egap"])

    def fmt(X):
        if len(X) < 20:
            return f"n {len(X):>5} │ troppo pochi"
        r = X["ret"]
        return (f"n {len(X):>5} │ vincenti {(r > 0).mean() * 100:>3.0f}% │ medio {r.mean() * 100:>+5.2f}% │ peggior10% {r.quantile(0.1) * 100:>6.1f}% "
                f"│ peggior5% {r.quantile(0.05) * 100:>6.1f}% │ giorni {X['days'].mean():>3.0f} │ AL MESE {r.mean() / X['days'].mean() * 21 * 100:>+5.2f}%")

    W = 175
    for g in ["RIFERIMENTO", "PUNTINO", "TUOI TITOLI", "RICETTA A"]:
        print("\n" + "═" * W)
        print(f"{g}")
        print("═" * W)
        for lo, hi in BLOCKS:
            X = D[(D["g"] == g) & (D["year"] >= lo) & (D["year"] <= hi)]
            if len(X) == 0:
                continue
            print(f"   {lo}-{hi}")
            print(f"      {'tutti i segnali':<38} {fmt(X)}")
            print(f"      {'SENZA i 10 giorni prima dei conti':<38} {fmt(X[X['to_next'] > 10])}")
            print(f"      {'SENZA i 5 giorni prima dei conti':<38} {fmt(X[X['to_next'] > 5])}")
            print(f"      {'solo 1-5 giorni prima':<38} {fmt(X[X['to_next'] <= 5])}")
            print(f"      {'solo 6-10 giorni prima':<38} {fmt(X[(X['to_next'] > 5) & (X['to_next'] <= 10)])}")
            print(f"      {'solo 0-5 giorni DOPO i conti':<38} {fmt(X[X['since'] <= 5])}")
        X = D[D["g"] == g]
        eg = X["egap"].dropna()
        if len(eg):
            print(f"   gap del giorno dei conti durante l'operazione: medio {eg.mean() * 100:+.2f}% · gap peggiori del 10% {eg.quantile(0.1) * 100:.1f}% "
                  f"· operazioni con conti dentro {len(eg) / len(X) * 100:.0f}%")
    print("\nLEGGERE: la regola vale se 'SENZA i 10 (o 5) giorni prima' ha peggior 10% / 5% meno negativo e AL MESE uguale o")
    print("più alto in TUTTI i blocchi. 'solo 1-5 giorni prima' mostra quanto sono pericolosi quei segnali.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
