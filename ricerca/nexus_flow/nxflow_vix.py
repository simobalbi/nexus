"""
NEXUS Flow — IL PUNTINO ARANCIONE FUNZIONA MEGLIO A SECONDA DEL VIX?
Ipotesi di Simone: l'indicatore sbaglia quando i titoli scendono con il VIX normale (problema del titolo), ma ci
azzecca quando il VIX è stato in zona paura (sfondo viola) e ne è appena uscito, e poi arriva l'assorbimento.

Sfondo viola = VIX nel 20% dei valori più alti dell'ultimo anno (come nell'indicatore).
Gruppi per ogni puntino arancione:
  VIOLA ADESSO           il giorno del puntino il VIX è in zona paura
  APPENA USCITO          VIX in zona paura in uno dei 10 giorni prima, ma non oggi   ← l'ipotesi
  NORMALE                nessun giorno in zona paura negli ultimi 20
  (resto)                tutto il resto
Ogni gruppo è confrontato con UN GIORNO QUALSIASI DI RITRACCIAMENTO NELLO STESSO STATO DEL VIX: dopo la paura il
mercato tende a salire comunque, quindi il puntino vale solo se batte il giorno qualsiasi dello stesso gruppo.
Il VIX viene scaricato una volta da Yahoo (serve internet) e salvato in svolta_cache/vix.pkl.
Uso:  python3 nxflow_vix.py   (cartella NEXUS, venv attivo)
"""

import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_climax import episodes
from nxflow_spike import raw_osc
from nxflow_tech import SPLIT, TECH, load, prepare

warnings.filterwarnings("ignore")
HOLD = 63
CACHE = os.path.join("svolta_cache", "vix.pkl")


def get_vix():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    import yfinance as yf
    print("Scarico il VIX da Yahoo…")
    v = yf.download("^VIX", start="2003-01-01", progress=False, auto_adjust=False)
    v = v["Close"]
    if isinstance(v, pd.DataFrame):
        v = v.iloc[:, 0]
    v = v.dropna().astype(float)
    v.index = pd.to_datetime(v.index).tz_localize(None)
    os.makedirs("svolta_cache", exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(v, fh)
    return v


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    vix = get_vix()
    pr = vix.rolling(252).apply(lambda x: (x <= x[-1]).mean() * 100, raw=True)
    fear = (pr >= 80)
    fear10 = fear.shift(1).rolling(10).max().fillna(0).astype(bool)
    fear20 = fear.rolling(20).max().fillna(0).astype(bool)
    state = pd.Series("resto", index=vix.index)
    state[~fear20] = "NORMALE"
    state[fear10 & ~fear] = "APPENA USCITO"
    state[fear] = "VIOLA ADESSO"
    tickers = sorted(t for t in TECH if t in px)
    rows = []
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
        hist = (v * ((c - l) - (h - c)) / rng).fillna(0).rolling(21).sum().values
        oscR = raw_osc(d)
        osc = oscR.values
        osd = oscR.rolling(50).std(ddof=0).values
        o1 = np.r_[np.nan, osc[:-1]]
        sig = S["sig"]
        oscM = sig * np.sqrt(21)
        with np.errstate(invalid="ignore"):
            pull = (S["dd"] >= oscM) & ~np.isnan(sig)
            condA = (osc < 0) & (osc >= o1 - 0.1 * osd)
            condB = ((o1 < 0) & (osc > o1)) | (osc >= 0)
            absorb = pull & (hist < 0) & (condA | condB)
        dots = episodes(np.nan_to_num(absorb).astype(bool), pull, lv, sig)
        st = state.reindex(d.index).fillna("—").values
        n = len(cv)
        valid = S["valid"]
        for kind, arr in (("puntino", dots), ("giorno qualsiasi", pull)):
            for i in np.flatnonzero(arr & valid):
                if i + HOLD >= n or np.isnan(oscM[i]) or st[i] == "—":
                    continue
                fmin = lv[i + 1:i + HOLD + 1].min()
                rows.append(dict(kind=kind, state=st[i], year=S["year"][i],
                                 falso=float(fmin < lv[i] * (1 - oscM[i])),
                                 minvero=float(fmin >= lv[i] * (1 - 2 * sig[i])),
                                 deep=float(fmin < cv[i] * 0.85),
                                 r63=cv[i + HOLD] / cv[i] - 1))
        if k % 20 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    D = pd.DataFrame(rows)
    W = 150

    def fmt(X):
        if len(X) == 0:
            return "—"
        return (f"n {len(X):>6} │ falsi {X['falso'].mean() * 100:>3.0f}% │ minimo vero {X['minvero'].mean() * 100:>3.0f}% │ "
                f"oltre −15% {X['deep'].mean() * 100:>3.0f}% │ rend.3m med. {X['r63'].median() * 100:>5.1f}% │ positivi {(X['r63'] > 0).mean() * 100:>3.0f}%")

    for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
        X = D[f(D["year"])]
        print("\n" + "═" * W)
        print(f"{per} · puntini arancioni divisi per stato del VIX, contro un giorno qualsiasi di ritracciamento nello stesso stato")
        print("═" * W)
        for s in ("VIOLA ADESSO", "APPENA USCITO", "NORMALE", "resto"):
            P = X[(X["kind"] == "puntino") & (X["state"] == s)]
            G = X[(X["kind"] == "giorno qualsiasi") & (X["state"] == s)]
            print(f"   {s:<15} puntino          {fmt(P)}")
            print(f"   {'':<15} giorno qualsiasi {fmt(G)}")
        P = X[X["kind"] == "puntino"]
        print(f"   {'TUTTI':<15} puntino          {fmt(P)}")
    print("\nLEGGERE: l'ipotesi regge se in 'APPENA USCITO' il puntino ha MENO falsi, più 'minimo vero' e rendimento più alto")
    print("sia degli altri gruppi sia del giorno qualsiasi APPENA USCITO, in ENTRAMBI i periodi.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
