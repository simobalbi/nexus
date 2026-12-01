"""
NEXUS Flow — TEST DELLE CONFLUENZE (19 componenti) e LIVELLO DI CONFIDENZA DEL PUNTINO

Universo di eventi = ogni ASSORBIMENTO in un ritracciamento (il "puntino piccolo", al massimo uno ogni 3 giorni):
  discesa a zigzag (nuova discesa dopo un rimbalzo di 1,5 oscillazioni) · sceso ≥ 1 oscillazione mensile dal massimo
  della discesa · prezzo entro 1,5 movimenti giornalieri dal fondo · barrette ≤ −0,3 · assorbimento: F1, F2, F3 oppure
  "tenuta" (nuovo minimo con la linea che non scende sotto il livello del minimo precedente)
Per ogni evento si misurano i 19 componenti della mappa (struttura, candela, assorbimento, contesto) e l'esito:
  quanto scende ancora prima di risalire del 10% (entro −2/−5%, mediana, oltre −15%) e il rendimento a 2 mesi.

Protocollo:
  1. SCOPERTA     tecnologici 2006-2018: ogni componente da solo
  2. CONFERMA     tecnologici 2019-2026: un componente PASSA solo se migliora "entro −5%" di almeno 4 punti in
                  ENTRAMBI i periodi (con almeno 50 eventi per lato)
  3. VERIFICA     sui titoli NON tecnologici (mai usati per scegliere): i componenti passati reggono?
  4. CONFIDENZA   punteggio allenato sui tech 2006-18 con i soli componenti passati → 3 livelli (bassa/media/alta);
                  giudicato su tech 2019-26 e non tech 2019-26. Deve essere CRESCENTE: alta > media > bassa.
  5. INTRADAY     assorbimento con il delta orario vero (solo ultimi 2 anni, pochi casi): test separato

Uso (cartella NEXUS, venv attivo; servono nxflow_tech.py, nxflow_minimi.py, nxflow_svolta.py, nxflow_lab.py):
    python3 nxflow_confluenze.py
La prima volta scarica le candele orarie dei tecnologici degli ultimi 2 anni (qualche minuto).
"""

import glob
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_tech import SPLIT, TECH, load, prepare
from nxflow_svolta import DISCOVERY, CACHE, momentum_ranks

warnings.filterwarnings("ignore")

PULL, NEAR, BARS, RISE, REB = 1.0, 1.5, -0.3, 0.5, 1.5
PIV = 5
MIN_LIFT, MIN_N = 0.04, 50

BIN = {  # componenti sì/no
    "sweep_swing": "A1 · sweep di un minimo di swing (buca e richiude sopra)",
    "sweep_week": "A2 · sweep del minimo della settimana precedente",
    "sweep_month": "A2 · sweep del minimo del mese precedente",
    "sweep_6m": "A2 · sweep del minimo degli ultimi 6 mesi",
    "in_ob": "A3 · dentro la zona di domanda (origine dell'ultimo rialzo)",
    "in_fvg": "A5 · dentro un vuoto (FVG) lasciato dal rialzo precedente",
    "at_hvn": "A6 · su un livello di alto volume del rialzo precedente",
    "wick": "B7 · ombra inferiore lunga (≥ metà candela e ≥ 1 movimento tipico)",
    "reversal": "B8 · candela di inversione (chiude sopra il massimo di ieri / engulfing)",
    "climax": "B9 · volume climax (≥ 2× il normale negli ultimi 3 giorni, chiusura alta)",
    "exhaust": "B10 · esaurimento (candele e volumi in calo)",
    "f1": "C11 · forma F1 (risalita netta della linea)",
    "f2": "C11 · forma F2 (risalita confermata 2 giorni)",
    "f3": "C11 · forma F3 (si vende di più, il prezzo scende di meno)",
    "hold": "C11 · tenuta (nuovo minimo, la linea non scende)",
    "cvd_div": "C12 · divergenza CVD (prezzo più basso, CVD più alto del minimo precedente)",
    "sweep_vol": "C13 · sweep con volume alto e chiusura alta",
    "wk_abs": "C14 · assorbimento anche sul settimanale",
    "first": "D16 · primo assorbimento della discesa",
    "broken": "D17 · trend rotto (minimo sotto quello della discesa precedente)",
    "up12": "D17 · trend a 12 mesi positivo",
    "mkt_sweep": "D18 · anche l'S&P 500 fa sweep del suo minimo a 20 giorni",
    "earn_gap": "D19 · gap violento (probabili utili) negli ultimi 10 giorni",
}
CONT = {  # componenti numerici: confronto terzo più alto vs terzo più basso
    "retr": "A4 · quanto del rialzo precedente è stato ritracciato",
    "absorb": "C11 · forza dell'assorbimento (risalita della linea)",
    "bars": "C11 · barrette (più negative = più vendite assorbite)",
    "depth": "D16 · profondità della discesa (oscillazioni mensili)",
    "days": "D16 · durata della discesa (giorni)",
    "wave": "D16 · n° di onda ribassista della correzione",
    "dist52": "D17 · distanza dal massimo dell'anno (oscillazioni)",
    "breadth": "D18 · quota di tech con assorbimento negli stessi giorni",
}


# ══════════════════════════════════════════════════════════════════
#  EVENTI E COMPONENTI
# ══════════════════════════════════════════════════════════════════
def weekly_abs(d):
    """Assorbimento sul settimanale: barrette rosse e linea che sale, per l'ultima settimana CHIUSA."""
    from nxflow_minimi import base_series
    w = d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    if len(w) < 120:
        return pd.Series(False, index=d.index)
    s = base_series(w, pd.Series(np.nan, index=w.index))
    o, hs = s["oscS"], s["histS"]
    flag = pd.Series((hs < 0) & (o > np.r_[np.nan, o[:-1]]), index=w.index)
    flag = flag.shift(1)                              # solo settimane già chiuse
    return flag.reindex(d.index, method="ffill").fillna(False).astype(bool)


def events_for(t, d, S, spx_low_sweep):
    c, l, h, op = S["c"], S["l"], S["h"], S["op"]
    v = d["Volume"].astype(float).values
    n = len(c)
    sig = S["sig"]
    osc = sig * np.sqrt(21)
    hi3 = S["hi"]
    o, o1, o2 = S["oscS"], S["osc1"], S["osc2"]
    hist, hist1, hist3 = S["histS"], S["hist1"], S["hist3"]
    oLo5 = S["oscMin5"]
    vr = v / pd.Series(v).ewm(span=50, adjust=False).mean().values
    rng = np.maximum(h - l, 1e-9)
    clv = (c - l) / rng
    # CVD stimato (come nell'indicatore sulle barre grigie)
    cvd = np.cumsum((2 * clv - 1) * v)
    # pivot di swing confermati (noti PIV barre dopo)
    s = pd.Series(l)
    pmin = (s == s.rolling(2 * PIV + 1, center=True).min()).values
    known_piv = np.full(n, np.nan)
    for j in np.flatnonzero(pmin):
        if j + PIV < n:
            known_piv[j + PIV] = l[j]
    lastPiv = pd.Series(known_piv).ffill().values
    # minimi settimana/mese precedenti e 6 mesi
    idx = d.index
    wk = pd.Series(l, index=idx).resample("W-FRI").min()
    mo = pd.Series(l, index=idx).resample("ME").min()
    prevW = wk.shift(1).reindex(idx, method="ffill").values
    prevM = mo.shift(1).reindex(idx, method="ffill").values
    low6m = pd.Series(l).shift(20).rolling(106, min_periods=60).min().values
    wkA = weekly_abs(d).values
    ret = pd.Series(c).pct_change().values
    gap = np.abs(op / np.r_[np.nan, c[:-1]] - 1)
    gapbig = pd.Series(gap > 3 * np.nan_to_num(sig, nan=1)).rolling(10, min_periods=1).max().values > 0
    hi252 = pd.Series(h).rolling(252, min_periods=120).max().values
    ret252 = c / np.r_[np.full(252, np.nan), c[:-252]] - 1
    rng5 = pd.Series(rng).rolling(5).mean().values
    rng15 = pd.Series(rng).shift(5).rolling(10).mean().values
    vol5 = pd.Series(v).rolling(5).mean().values
    vol15 = pd.Series(v).shift(5).rolling(10).mean().values
    climaxd = (vr >= 2.0) & (clv >= 0.5)
    climax3 = pd.Series(climaxd.astype(float)).rolling(3, min_periods=1).max().values > 0

    rows = []
    legLow = np.nan
    swingHi = np.nan
    swingHiBar = -1
    legStart = -1
    firstDone = False
    lowOscPrev = np.nan
    lowCvdPrev = np.nan
    lowPrevPrice = np.nan
    lastE = -999
    prevQualMin = np.nan
    legQual = False
    wave = 0
    lastResetHi = False
    for i in range(n):
        if np.isnan(sig[i]) or np.isnan(hi3[i]):
            continue
        newhi = h[i] >= hi3[i]
        reb = (not np.isnan(legLow)) and c[i] >= legLow * (1 + REB * osc[i])
        if newhi or reb or np.isnan(legLow):
            if legQual:
                prevQualMin = legLow
            wave = 0 if newhi else wave
            legLow, swingHi, swingHiBar, legStart = l[i], h[i], i, i
            firstDone, legQual = False, False
            lowOscPrev, lowCvdPrev, lowPrevPrice = o[i], cvd[i], np.nan
            continue
        if h[i] > swingHi:
            swingHi, swingHiBar = h[i], i
        isNewLow = l[i] <= legLow
        prevLow = legLow
        legLow = min(legLow, l[i])
        inPull = 1 - c[i] / swingHi >= PULL * osc[i]
        if inPull and not legQual:
            legQual = True
            wave += 1
        near = c[i] <= legLow * (1 + NEAR * sig[i])
        up = o[i] > o1[i]
        f1 = up and o[i] - oLo5[i] >= RISE
        f2 = up and o1[i] > o2[i] and hist1[i] <= BARS
        f3 = up and o[i] - oLo5[i] >= 0.2 and hist[i] < hist3[i]
        hold = isNewLow and not np.isnan(lowOscPrev) and o[i] >= lowOscPrev - 0.1 and hist[i] <= hist3[i]
        cdiv = isNewLow and not np.isnan(lowCvdPrev) and cvd[i] > lowCvdPrev
        is_ev = inPull and near and hist[i] <= BARS and (f1 or f2 or f3 or hold) and i - lastE >= 3 and S["valid"][i]
        if is_ev:
            lastE = i
            first = not firstDone
            firstDone = True
            # impulso precedente: origine = minimo più basso nei 60 giorni prima del massimo della discesa
            k = swingHiBar
            m0 = max(0, k - 60)
            m = m0 + int(np.argmin(l[m0:k + 1])) if k > m0 else k
            obL, obH = l[m], max(op[m], c[m], l[m])
            retr = (swingHi - l[i]) / (swingHi - l[m]) if swingHi > l[m] else np.nan
            in_ob = l[i] <= obH and c[i] >= obL
            # FVG rialzisti nell'impulso
            in_fvg = False
            for j in range(m + 2, k + 1):
                if l[j] > h[j - 2]:
                    if l[i] <= l[j] and c[i] >= h[j - 2]:
                        in_fvg = True
                        break
            # volume profile dell'impulso
            at_hvn = False
            if k - m >= 5:
                pr = (h[m:k + 1] + l[m:k + 1] + c[m:k + 1]) / 3
                hist_v, edges = np.histogram(pr, bins=20, weights=v[m:k + 1])
                top = np.argsort(hist_v)[-3:]
                centers = (edges[top] + edges[top + 1]) / 2
                at_hvn = bool(np.min(np.abs(c[i] - centers)) <= c[i] * sig[i])
            wick = (min(op[i], c[i]) - l[i]) / rng[i] >= 0.5 and (min(op[i], c[i]) - l[i]) / c[i] >= sig[i]
            reversal = (c[i] > h[i - 1]) or (c[i] > op[i] and c[i - 1] < op[i - 1] and c[i] >= op[i - 1] and op[i] <= c[i - 1])
            sw_swing = (not np.isnan(lastPiv[i])) and l[i] < lastPiv[i] and c[i] > lastPiv[i]
            sw_week = (not np.isnan(prevW[i])) and l[i] < prevW[i] and c[i] > prevW[i]
            sw_month = (not np.isnan(prevM[i])) and l[i] < prevM[i] and c[i] > prevM[i]
            sw_6m = (not np.isnan(low6m[i])) and l[i] < low6m[i] and c[i] > low6m[i]
            sweep_any = sw_swing or sw_week or sw_month or sw_6m
            o_ = S["o"]
            rows.append(dict(
                t=t, i=i, date=idx[i], year=idx[i].year, err=o_["err"][i], fail=float(o_["fail"][i]),
                r42=S["fwd"][42][i], c=c[i],
                sweep_swing=sw_swing, sweep_week=sw_week, sweep_month=sw_month, sweep_6m=sw_6m,
                in_ob=in_ob, in_fvg=in_fvg, at_hvn=at_hvn, wick=wick, reversal=reversal, climax=bool(climax3[i]),
                exhaust=bool(rng5[i] < 0.7 * rng15[i] and vol5[i] < vol15[i]) if not np.isnan(rng15[i]) else False,
                f1=f1, f2=f2, f3=f3, hold=bool(hold), cvd_div=bool(cdiv),
                sweep_vol=bool(sweep_any and vr[i] >= 1.5 and clv[i] >= 0.5), wk_abs=bool(wkA[i]), first=first,
                broken=bool((not np.isnan(prevQualMin)) and legLow < prevQualMin),
                up12=bool(ret252[i] > 0) if not np.isnan(ret252[i]) else False,
                mkt_sweep=bool(spx_low_sweep.get(idx[i], False)), earn_gap=bool(gapbig[i]),
                retr=retr, absorb=o[i] - oLo5[i], bars=-hist[i], depth=(1 - c[i] / swingHi) / osc[i],
                days=i - legStart, wave=wave, dist52=(1 - c[i] / hi252[i]) / osc[i] if not np.isnan(hi252[i]) else np.nan))
        if isNewLow:
            lowOscPrev, lowCvdPrev = o[i], cvd[i]
    return rows


def intraday_flags(hourly):
    """Per ogni giorno: assorbimento intraday vero = delta orario negativo (vendite > acquisti) ma chiusura nella metà alta."""
    out = {}
    for t, hdf in hourly.items():
        hdf = hdf[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if hdf.empty:
            continue
        dirn = np.sign(hdf["Close"] - hdf["Open"])
        dirn = dirn.where(dirn != 0, np.sign(hdf["Close"] - hdf["Close"].shift(1))).fillna(0)
        day = hdf.index.normalize()
        buy = (hdf["Volume"] * ((dirn > 0) + 0.5 * (dirn == 0))).groupby(day).sum()
        tot = hdf["Volume"].groupby(day).sum()
        hi = hdf["High"].groupby(day).max()
        lo = hdf["Low"].groupby(day).min()
        cl = hdf["Close"].groupby(day).last()
        share = buy / tot.replace(0, np.nan)
        pos = (cl - lo) / (hi - lo).replace(0, np.nan)
        out[t] = pd.DataFrame({"share": share, "pos": pos})
    return out


def load_hourly(tickers):
    files = sorted(glob.glob(os.path.join(CACHE, "orari_*.pkl")), key=os.path.getmtime)
    if files:
        with open(files[-1], "rb") as fh:
            return pickle.load(fh)
    try:
        from nxflow_lab import _batch
        print(f"Scarico le candele orarie degli ultimi 2 anni per {len(tickers)} tecnologici…")
        hr = _batch(tickers, period="730d", interval="60m")
        if hr:
            with open(os.path.join(CACHE, f"orari_{pd.Timestamp.today():%Y%m%d}.pkl"), "wb") as fh:
                pickle.dump(hr, fh)
        return hr
    except Exception as e:
        print(f"  candele orarie non disponibili ({e}): salto il test intraday")
        return {}


# ══════════════════════════════════════════════════════════════════
#  STATISTICHE
# ══════════════════════════════════════════════════════════════════
def st(X):
    if len(X) == 0:
        return dict(n=0, e5=np.nan, e2=np.nan, med=np.nan, deep=np.nan, r42=np.nan, fail=np.nan)
    e = X["err"]
    return dict(n=len(X), e5=(e >= -0.05).mean(), e2=(e >= -0.02).mean(), med=e.median(), deep=(e < -0.15).mean(),
                r42=X["r42"].median(), fail=X["fail"].mean())


def fs(s):
    if s["n"] == 0:
        return f"{'—':>6}"
    return (f"{s['n']:>6} │ entro −2% {s['e2'] * 100:>3.0f}% │ entro −5% {s['e5'] * 100:>3.0f}% │ mediana {s['med'] * 100:>5.1f}% │ "
            f"oltre −15% {s['deep'] * 100:>3.0f}% │ fallim. {s['fail'] * 100:>4.1f}% │ rend.2m {s['r42'] * 100:>4.1f}%")


def main():
    t0 = time.time()
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        sys.exit("Manca scikit-learn: pip install scikit-learn")
    data = load()
    px, sp = data["px"], data["sp"]
    spx = px["^GSPC"]
    spx = spx[~spx.index.duplicated()]
    sl = spx["Low"].astype(float)
    scl = spx["Close"].astype(float)
    prev20 = sl.shift(1).rolling(20).min()
    spx_sweep = ((sl < prev20) & (scl > prev20)).rolling(3, min_periods=1).max().astype(bool).to_dict()
    rk = momentum_ranks(px, sp)
    tech_disc = [t for t in DISCOVERY if t in px and t in TECH]
    tech_oth = [t for t in sp if t not in set(DISCOVERY) and t in px and t in TECH]
    non_tech = [t for t in set(DISCOVERY) | set(sp) if t in px and t not in TECH]
    print(f"Tecnologici: {len(tech_disc) + len(tech_oth)} · non tecnologici (verifica): {len(non_tech)}")
    rows = []
    for k, t in enumerate(tech_disc + tech_oth + sorted(non_tech), 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index()
        S = prepare(t, d)
        if S is None:
            continue
        if t in DISCOVERY:
            mask = np.ones(len(S["c"]), bool)
        else:
            if t not in rk:
                continue
            mask = rk[t].reindex(S["idx"]).values <= 100
        for r in events_for(t, d, S, spx_sweep):
            if mask[r["i"]]:
                r["tech"] = t in TECH
                rows.append(r)
        if k % 25 == 0:
            print(f"  {k}/{len(tech_disc) + len(tech_oth) + len(non_tech)}", end="\r")
    print()
    D = pd.DataFrame(rows)
    # D18: quota di tech con un evento oggi o nei 2 giorni prima (solo passato)
    T_ev = D[D["tech"]].groupby("date")["t"].nunique()
    n_tech = len(tech_disc) + len(tech_oth)
    roll = T_ev.reindex(pd.date_range(D["date"].min(), D["date"].max(), freq="B"), fill_value=0).rolling(3, min_periods=1).sum()
    D["breadth"] = D["date"].map(roll / n_tech).fillna(0)
    for k in BIN:
        D[k] = D[k].astype(bool)

    T = D[D["tech"]]
    N = D[~D["tech"]]
    P1, P2 = T[T["year"] < SPLIT], T[T["year"] >= SPLIT]
    W = 160
    print("\n" + "═" * W)
    print("0 · PUNTO DI PARTENZA · tutti gli assorbimenti (puntini piccoli) e il pallino oro attuale")
    print("═" * W)
    print(f"   {'tech 2006-18 · tutti':<40} {fs(st(P1))}")
    print(f"   {'tech 2019-26 · tutti':<40} {fs(st(P2))}")
    print(f"   {'tech 2006-18 · primo della discesa':<40} {fs(st(P1[P1['first']]))}")
    print(f"   {'tech 2019-26 · primo della discesa':<40} {fs(st(P2[P2['first']]))}")
    print(f"   {'non tech · tutti':<40} {fs(st(N))}")

    print("\n" + "═" * W)
    print("1-3 · OGNI COMPONENTE DA SOLO · 'diff' = punti di 'entro −5%' con il componente presente rispetto ad assente")
    print("      PASSA (✅) se diff ≥ +4 in ENTRAMBI i periodi tech; poi si guarda se regge sui NON tech")
    print("═" * W)
    print(f"   {'componente':<68} │ {'2006-18':^22} │ {'2019-26':^22} │ {'non tech':^22} │ esito")
    print(f"   {'':<68} │ {'n sì':>6} {'diff':>6} {'med':>7} │ {'n sì':>6} {'diff':>6} {'med':>7} │ {'n sì':>6} {'diff':>6} {'med':>7} │")
    passed = []
    rowsout = []

    def comp(Xa, on):
        a, b = st(Xa[on]), st(Xa[~on])
        return a, b

    for k, lab in list(BIN.items()) + list(CONT.items()):
        cells = []
        diffs = []
        ns = []
        if k in CONT:
            q = P1[k].dropna().quantile([1 / 3, 2 / 3]).values
            if len(q) < 2 or q[0] == q[1]:
                continue
            masks = [lambda X, q=q: (X[k] >= q[1]).values, lambda X, q=q: (X[k] <= q[0]).values]
        for X in (P1, P2, N):
            if k in BIN:
                on = X[k].values
                a, b = st(X[on]), st(X[~on])
            else:
                hiM = (X[k] >= q[1]).values
                loM = (X[k] <= q[0]).values
                a, b = st(X[hiM]), st(X[loM])
            d = (a["e5"] - b["e5"]) if a["n"] and b["n"] else np.nan
            dm = (a["med"] - b["med"]) if a["n"] and b["n"] else np.nan
            diffs.append(d)
            ns.append(min(a["n"], b["n"]))
            cells.append(f"{a['n']:>6} {d * 100:>+6.1f} {dm * 100:>+6.1f}%" if not np.isnan(d) else f"{a['n']:>6} {'—':>6} {'—':>7}")
        ok = all(not np.isnan(x) for x in diffs[:2]) and diffs[0] >= MIN_LIFT and diffs[1] >= MIN_LIFT and min(ns[:2]) >= MIN_N
        neg = all(not np.isnan(x) for x in diffs[:2]) and diffs[0] <= -MIN_LIFT and diffs[1] <= -MIN_LIFT and min(ns[:2]) >= MIN_N
        ver = "" if not (ok or neg) else ("· regge sui non tech" if (not np.isnan(diffs[2]) and np.sign(diffs[2]) == np.sign(diffs[0]) and abs(diffs[2]) >= 0.02) else "· NON regge sui non tech")
        esito = ("✅ aiuta " + ver) if ok else (("⚠ peggiora " + ver) if neg else "")
        lab2 = lab + ("  (terzo alto vs basso)" if k in CONT else "")
        print(f"   {lab2:<68} │ {cells[0]} │ {cells[1]} │ {cells[2]} │ {esito}")
        if ok or neg:
            passed.append(k)
        rowsout.append(dict(componente=k, d1=diffs[0], d2=diffs[1], d3=diffs[2]))
    pd.DataFrame(rowsout).to_csv("nxflow_confluenze_componenti.csv", index=False)
    print(f"\n   Componenti che passano (in meglio o in peggio, stabili sui due periodi tech): "
          f"{', '.join(passed) if passed else 'nessuno'}")

    print("\n" + "═" * W)
    print("4 · LIVELLO DI CONFIDENZA · punteggio allenato sui tech 2006-18 con i soli componenti che passano")
    print("    livelli: BASSA = metà inferiore · MEDIA = 50-80% · ALTA = 20% migliore (soglie fissate sul 2006-18)")
    print("═" * W)
    if not passed:
        print("   Nessun componente stabile: un livello di confidenza onesto non si può costruire.")
    else:
        feats = passed
        def Xof(X):
            M = X[feats].astype(float)
            return M.fillna(P1[feats].astype(float).median())
        sc = StandardScaler().fit(Xof(P1))
        lr = LogisticRegression(C=0.5, max_iter=1000).fit(sc.transform(Xof(P1)), (P1["err"] >= -0.05).astype(int))
        s1 = lr.predict_proba(sc.transform(Xof(P1)))[:, 1]
        q50, q80 = np.quantile(s1, [0.5, 0.8])
        print("   Pesi del punteggio (positivo = aumenta la probabilità di essere vicino al fondo):")
        for f, w in sorted(zip(feats, lr.coef_[0]), key=lambda x: -abs(x[1])):
            print(f"     {(BIN.get(f) or CONT.get(f)):<70} {w:+.3f}")
        mono_all = True
        for nm, X in (("tech 2006-18 (allenamento)", P1), ("tech 2019-26 (verifica)", P2),
                      ("non tech 2006-18 (verifica)", N[N["year"] < SPLIT]), ("non tech 2019-26 (verifica)", N[N["year"] >= SPLIT])):
            if len(X) == 0:
                continue
            s = lr.predict_proba(sc.transform(Xof(X)))[:, 1]
            lv = np.where(s >= q80, "ALTA", np.where(s >= q50, "MEDIA", "BASSA"))
            print(f"\n   {nm}")
            e5s = []
            for L in ("BASSA", "MEDIA", "ALTA"):
                Y = X[lv == L]
                sY = st(Y)
                e5s.append(sY["e5"])
                print(f"     {L:<6} {(lv == L).mean() * 100:>3.0f}% eventi │ {fs(sY)}")
            ev = [x for x in e5s if not np.isnan(x)]
            mono = len(ev) >= 2 and all(ev[j] < ev[j + 1] for j in range(len(ev) - 1)) and ev[-1] - ev[0] >= 0.06
            if "verifica" in nm:
                mono_all &= mono
            print(f"     → {'crescente ✅' if mono else 'NON crescente ✗'} (migliore − peggiore = {(np.nanmax(e5s) - np.nanmin(e5s)) * 100:+.0f} punti)")
        print("\n   VERDETTO CONFIDENZA: " + ("✅ i livelli funzionano su tutti i dati mai visti: si possono usare per colorare i puntini"
                                         if mono_all else "✗ i livelli non sono affidabili su tutti i dati mai visti"))

    print("\n" + "═" * W)
    print("5 · ASSORBIMENTO INTRADAY VERO (delta dalle candele orarie, solo ultimi 2 anni, tecnologici)")
    print("    giorno dell'evento con più vendite che acquisti (delta orario negativo) ma chiusura nella metà alta")
    print("═" * W)
    hourly = load_hourly(tech_disc + tech_oth)
    if hourly:
        fl = intraday_flags(hourly)
        TT = T.copy()
        sh, ps = [], []
        for _, r in TT.iterrows():
            f = fl.get(r["t"])
            key = pd.Timestamp(r["date"]).normalize()
            if f is not None and key in f.index:
                sh.append(f.at[key, "share"])
                ps.append(f.at[key, "pos"])
            else:
                sh.append(np.nan)
                ps.append(np.nan)
        TT["share"], TT["pos"] = sh, ps
        H = TT[TT["share"].notna() & TT["err"].notna()]
        if len(H):
            absr = (H["share"] < 0.5) & (H["pos"] >= 0.5)
            print(f"   eventi coperti dai dati orari: {len(H)}")
            print(f"   {'con assorbimento intraday':<30} {fs(st(H[absr]))}")
            print(f"   {'senza':<30} {fs(st(H[~absr]))}")
            print("   (pochi casi: serve come indizio, non come prova)")
        else:
            print("   nessun evento con esito già noto nel periodo coperto dai dati orari")
    D.to_csv("nxflow_confluenze_eventi.csv", index=False)
    print(f"\nFatto in {(time.time() - t0) / 60:.1f} minuti · eventi e componenti in nxflow_confluenze_eventi.csv")


if __name__ == "__main__":
    main()
