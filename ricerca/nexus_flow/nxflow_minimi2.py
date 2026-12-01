"""
NEXUS Flow — ASSORBIMENTO SUL MINIMO: quale definizione becca davvero il fondo del calo?
=====================================================================================
Confronta 9 definizioni di segnale (tutte calcolabili in TradingView) su tutti i titoli scaricati, in due periodi
separati (2007-2016 e 2017-2026). Per ognuna misura:
  MINIMO VERO   % di segnali in cui nei 2 mesi dopo il prezzo NON scende sotto il minimo del giorno del segnale
                (tolleranza: 1 movimento giornaliero tipico del titolo) → il segnale era sul fondo
  SOTTO         di quanto scende, nel caso tipico, sotto il minimo del segnale (= profondità della nuvola)
  21g / 42g     rendimento medio a 1 e 2 mesi, % in guadagno e peggior 10% a 2 mesi
  vs a caso     differenza con un giorno qualsiasi dello stesso ritracciamento (stesso periodo)
  al titolo/anno quanti segnali escono
Definizioni (tutte solo durante un ritracciamento ≥ 1 movimento mensile, come ora):
  A  puntino attuale
  B  puntino ma solo se il prezzo è SUL minimo delle ultime 20 barre (oggi o ieri)
  C  presa di liquidità: rompe il minimo delle 20 barre precedenti ma chiude sopra, nella metà alta della candela
  D  presa di liquidità + assorbimento (barrette rosse e oscillatore come il puntino)
  E  divergenza rialzista: minimo più basso del minimo di 5-40 barre fa, ma oscillatore e barrette più alti di allora
  F  divergenza rialzista + chiusura nella metà alta della candela
  G  climax di vendita: minimo delle 20 barre, volume > 1,5× la media, candela > 1,5× la normale, chiude nella metà alta
  H  conferma: puntino, e il giorno dopo chiude sopra il massimo del giorno del puntino (si entra il giorno dopo)
  I  presa di liquidità + divergenza rialzista
Uso:  python3 nxflow_minimi2.py   (cartella NEXUS, venv attivo) · qualche minuto
"""

import time
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from nxflow_climax import episodes
from nxflow_spike import raw_osc
from nxflow_tech import load

warnings.filterwarnings("ignore")
VOL_LEN = 504
H = 42
PERIODS = ((2007, 2016), (2017, 2026))
NAMES = {
    "0": "giorno qualsiasi del ritracciamento",
    "A": "A  puntino attuale",
    "B": "B  puntino SUL minimo delle 20 barre",
    "C": "C  presa di liquidità (rompe e richiude sopra)",
    "D": "D  presa di liquidità + assorbimento",
    "E": "E  divergenza rialzista (osc. e barrette)",
    "F": "F  divergenza rialzista + chiusura alta",
    "G": "G  climax di vendita",
    "H": "H  puntino + conferma il giorno dopo",
    "I": "I  presa di liquidità + divergenza",
}


def dedupe(mask, low, gap=10):
    """un segnale ogni `gap` barre, salvo un nuovo minimo più basso"""
    out = np.zeros(len(mask), bool)
    last, lastLow = -10 ** 9, np.inf
    for i in np.flatnonzero(mask):
        if i - last >= gap or low[i] < lastLow:
            out[i] = True
            last, lastLow = i, low[i]
    return out


def analyze(d, t, tag, rows):
    n = len(d)
    o, h, l, c, v = (d[x].astype(float) for x in ("Open", "High", "Low", "Close", "Volume"))
    sig = c.pct_change().rolling(VOL_LEN, min_periods=VOL_LEN).std()
    oscM = (sig * np.sqrt(21)).values
    hi63 = h.rolling(63).max()
    ddM = ((1 - c / hi63).values) / oscM
    try:
        oscR = raw_osc(d)
    except Exception:
        return
    osd = oscR.rolling(50).std(ddof=0)
    rng = (h - l).replace(0, np.nan)
    clv = ((c - l) / rng).fillna(0.5)
    hist = ((2 * clv - 1) * v).rolling(21).sum()
    o1 = oscR.shift(1)
    pull = (ddM >= 1.0) & ~np.isnan(ddM)
    absorbC = (hist < 0).values & (((oscR < 0) & (oscR >= o1 - 0.1 * osd)) | ((o1 < 0) & (oscR > o1)) | (oscR >= 0)).values
    absorb = pull & absorbC
    dot = episodes(np.nan_to_num(absorb).astype(bool), pull, l.ffill().values, sig.values)
    lv, hv, cv, vv = l.values, h.values, c.values, v.values
    upHalf = (clv >= 0.5).values
    low20 = l.rolling(20).min().values
    onLow = (lv <= low20) | (np.r_[False, lv[:-1] <= low20[:-1]])
    prevLow20 = l.shift(1).rolling(20).min().values
    sweep = (lv < prevLow20) & (cv > prevLow20) & upHalf
    atr = (h - l).rolling(14).mean().values
    volHi = vv > 1.5 * v.rolling(50).mean().values
    climax = (lv <= low20) & volHi & ((hv - lv) > 1.5 * atr) & upHalf
    # divergenza rialzista: minimo più basso di quello di 5-40 barre fa, oscillatore e barrette più alti di allora
    W = 36
    div = np.zeros(n, bool)
    if n > W + 6:
        lw = sliding_window_view(lv, W)               # finestra j..j+W-1
        jmin = np.argmin(np.where(np.isnan(lw), np.inf, lw), axis=1)
        osv, hsv = oscR.values, hist.values
        for i in range(W + 5, n):
            s0 = i - 5 - W + 1                         # finestra che termina 5 barre prima di oggi
            j = s0 + jmin[s0]
            if lv[i] < lv[j] and osv[i] > osv[j] and hsv[i] > hsv[j]:
                div[i] = True
    # conferma il giorno dopo il puntino
    conf = np.zeros(n, bool)
    di = np.flatnonzero(dot)
    di = di[di + 1 < n]
    conf[di + 1] = cv[di + 1] > hv[di]

    sigs = {
        "0": pull,
        "A": dot,
        "B": dot & onLow,
        "C": dedupe(pull & sweep, lv),
        "D": dedupe(pull & sweep & absorbC, lv),
        "E": dedupe(pull & div, lv),
        "F": dedupe(pull & div & upHalf, lv),
        "G": dedupe(pull & climax, lv),
        "H": conf,
        "I": dedupe(pull & sweep & div, lv),
    }
    years = d.index.year.values
    sg = sig.values
    # esiti
    fl = sliding_window_view(np.r_[lv, np.full(H, np.nan)][1:], H)[:n]       # minimi dei 42 giorni dopo
    minAfter = np.nanmin(np.where(np.isnan(fl), np.inf, fl), axis=1)
    c21 = np.r_[cv[21:], np.full(21, np.nan)]
    c42 = np.r_[cv[42:], np.full(42, np.nan)]
    valid = ~np.isnan(sg) & ~np.isnan(c42) & np.isfinite(minAfter)
    for key, m in sigs.items():
        for i in np.flatnonzero(m & valid):
            ref = lv[i] if key != "H" else lv[i - 1]                     # H: il minimo è quello del puntino
            rows.append((tag, key, years[i], t,
                         minAfter[i] >= ref * (1 - sg[i]),               # minimo vero (tolleranza 1 mov. giornaliero)
                         max(0.0, 1 - minAfter[i] / ref),                 # quanto scende sotto
                         c21[i] / cv[i] - 1, c42[i] / cv[i] - 1))


def shuffled(d, rng):
    """stesso titolo, giorni rimescolati a caso: stesse candele e volumi, nessuna sequenza reale"""
    c = d["Close"].astype(float).values
    prev = np.r_[c[0], c[:-1]]
    ret = c / prev - 1
    ro, rh, rl = d["Open"].values / prev, d["High"].values / c, d["Low"].values / c
    vol = d["Volume"].values
    p = rng.permutation(np.arange(1, len(c)))
    p = np.r_[0, p]
    ret, ro, rh, rl, vol = ret[p], ro[p], rh[p], rl[p], vol[p]
    ret[0] = 0.0
    cc = c[0] * np.cumprod(1 + ret)
    pp = np.r_[cc[0], cc[:-1]]
    return pd.DataFrame({"Open": pp * ro, "High": cc * rh, "Low": cc * rl, "Close": cc, "Volume": vol}, index=d.index)


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    tick = sorted(t for t in px if not t.startswith("^"))
    rows = []
    rng0 = np.random.default_rng(7)
    for k, t in enumerate(tick, 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index().dropna(subset=["Close"])
        if len(d) < VOL_LEN + 300:
            continue
        analyze(d, t, "vero", rows)
        analyze(shuffled(d, rng0), t, "caso", rows)
        if k % 50 == 0:
            print(f"  {k}/{len(tick)}", end="\r")
    print()
    D0 = pd.DataFrame(rows, columns=["src", "k", "year", "t", "true", "below", "r21", "r42"])
    D = D0[D0["src"] == "vero"]
    R = D0[D0["src"] == "caso"]
    nT = D["t"].nunique()

    W_ = 150
    for lo, hi in PERIODS:
        X = D[(D["year"] >= lo) & (D["year"] <= hi)]
        yrs = hi - lo + 1
        XR = R[(R["year"] >= lo) & (R["year"] <= hi)]
        bR = XR[XR["k"] == "0"]
        b = X[X["k"] == "0"]
        b21, b42 = b["r21"].mean(), b["r42"].mean()
        print("\n" + "═" * W_)
        print(f"{lo}-{hi}   ({nT} titoli)")
        print("═" * W_)
        print(f"{'definizione':<48}{'al titolo/anno':>15}{'MINIMO VERO':>13}{'sotto (tipico)':>16}{'21g':>8}{'42g':>8}{'in guad.':>10}{'peggior10%':>12}{'vs a caso 42g':>15}{'│ CASUALE: min.vero':>20}{'vs a caso':>11}")
        for key in NAMES:
            Y = X[X["k"] == key]
            YR = XR[XR["k"] == key]
            if len(Y) < 30 or len(YR) < 10:
                continue
            print(f"{NAMES[key]:<48}{len(Y) / nT / yrs:>15.1f}{Y['true'].mean() * 100:>12.0f}%{Y['below'].median() * 100:>15.1f}%"
                  f"{Y['r21'].mean() * 100:>+7.1f}%{Y['r42'].mean() * 100:>+7.1f}%{(Y['r42'] > 0).mean() * 100:>9.0f}%"
                  f"{Y['r42'].quantile(0.1) * 100:>+11.1f}%{(Y['r42'].mean() - b42) * 100:>+13.1f} p."
                  f"{'│':>4}{YR['true'].mean() * 100:>15.0f}%{(YR['r42'].mean() - bR['r42'].mean()) * 100:>+9.1f} p.")
    print("\nLEGGERE: CASUALE = stessa definizione sullo stesso titolo con i giorni rimescolati (nessuna sequenza reale).")
    print("Una definizione trova DAVVERO i minimi solo se MINIMO VERO supera nettamente sia il puntino attuale (A) sia il suo")
    print("valore CASUALE, in ENTRAMBI i periodi, senza peggiorare 42g / peggior 10%.")
    print("'sotto' più piccolo = nuvola più stretta. Pochi segnali al titolo/anno = più selettivo.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
