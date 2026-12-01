"""
NEXUS Flow — TEST DELL'ACCUMULO (discesa → range → vendite assorbite)
Il puntino esce quando (stesse regole dell'indicatore):
  1. DISCESA   il titolo è sceso dal massimo dei 3 mesi di almeno 1 oscillazione mensile tipica (volatilità 2 anni)
  2. RANGE     negli ultimi L giorni il prezzo sta in un intervallo stretto: (massimo − minimo) ≤ R movimenti
               giornalieri tipici · e il minimo del range è di almeno 3 giorni fa (il prezzo si è fermato)
  3. VENDITE   barrette rosse (≤ −0,3) in almeno il 70% dei giorni del range
  4. LINEA     piatta o in salita lungo il range (oggi non sotto il livello di inizio range, tolleranza 0,1)
  Un solo puntino per range (poi pausa di L giorni).
  FORTE (puntino medio) se: vendite in aumento o molto profonde (media barrette ≤ −1) E linea che sale di almeno
  0,5 nel range E range stretto (≤ 2,5 movimenti). Altrimenti NORMALE (puntino piccolo).

Confronti: stesso range senza volume (solo discesa + range + prezzo fermo) e "nuovo minimo qualsiasi".
Varianti: L = 8 / 10 / 15 giorni · R = 2,5 / 3 / 4 movimenti. Tecnologici per scegliere, non tecnologici per verificare.

Uso (cartella NEXUS, venv attivo):   python3 nxflow_accumulo.py
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_tech import SPLIT, TECH, load, prepare
from nxflow_svolta import DISCOVERY, momentum_ranks

warnings.filterwarnings("ignore")

PULL, BARS, RED_SHARE, STOP = 1.0, -0.3, 0.7, 3
VARIANTS = [(L, R) for L in (8, 10, 15) for R in (2.5, 3.0, 4.0)]


def series(S):
    c, l, h = S["c"], S["l"], S["h"]
    out = {}
    with np.errstate(invalid="ignore"):
        out["pull"] = (S["dd"] >= PULL * S["sig"] * np.sqrt(21))
    for L in (8, 10, 15):
        hi = pd.Series(h).rolling(L).max().values
        lo = pd.Series(l).rolling(L).min().values
        age = pd.Series(l).rolling(L).apply(lambda x: len(x) - 1 - np.argmin(x), raw=True).values
        red = pd.Series((S["histS"] <= BARS).astype(float)).rolling(L).mean().values
        o0 = np.r_[np.full(L - 1, np.nan), S["oscS"][:-(L - 1)]]
        dline = S["oscS"] - o0
        hm = pd.Series(S["histS"]).rolling(L).mean().values
        h3 = pd.Series(S["histS"]).rolling(3).mean().values
        h3first = np.r_[np.full(L - 3, np.nan), h3[:-(L - 3)]]
        out[L] = dict(width=(hi - lo) / c / S["sig"], age=age, red=red, dline=dline, hm=hm,
                      incr=h3 < h3first)
    return out


def fire(cond, L):
    ii = np.flatnonzero(cond)
    keep, last = [], -10 ** 9
    for i in ii:
        if i - last >= L:
            keep.append(i)
            last = i
    return np.array(keep, int)


def events(S, Z, L, R, kind):
    z = Z[L]
    with np.errstate(invalid="ignore"):
        base = Z["pull"] & (z["width"] <= R) & (z["age"] >= STOP) & S["valid"] & S["mask"]
        if kind == "prezzo":
            cond = base
        else:
            cond = base & (z["red"] >= RED_SHARE) & (z["dline"] >= -0.1)
    ii = fire(cond, L)
    strong = np.zeros(len(ii), bool)
    if kind == "accumulo" and len(ii):
        strong = ((z["incr"][ii] | (z["hm"][ii] <= -1.0)) & (z["dline"][ii] >= 0.5) & (z["width"][ii] <= 2.5))
    return ii, strong


def st(e, fail, r42):
    if len(e) == 0:
        return "     —"
    return (f"{len(e):>5} │ entro −2% {(e >= -0.02).mean() * 100:>3.0f}% │ entro −5% {(e >= -0.05).mean() * 100:>3.0f}% │ "
            f"mediana {np.median(e) * 100:>5.1f}% │ oltre −15% {(e < -0.15).mean() * 100:>3.0f}% │ "
            f"fallim. {np.mean(fail) * 100:>4.1f}% │ rend.2m {np.nanmedian(r42) * 100:>4.1f}%")


def main():
    t0 = time.time()
    data = load()
    px, sp = data["px"], data["sp"]
    rk = momentum_ranks(px, sp)
    tickers = sorted(set(DISCOVERY) | set(sp))
    stocks = []
    print("Preparo i titoli…")
    for k, t in enumerate(tickers, 1):
        if t not in px:
            continue
        S = prepare(t, px[t])
        if S is None:
            continue
        if t in DISCOVERY:
            S["mask"] = np.ones(len(S["c"]), bool)
        else:
            if t not in rk:
                continue
            S["mask"] = rk[t].reindex(S["idx"]).values <= 100
        S["tech"] = t in TECH
        S["Z"] = series(S)
        stocks.append(S)
        if k % 50 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    W = 150
    rows = {}
    for L, R in VARIANTS:
        for kind in ("accumulo", "prezzo"):
            recs = []
            for S in stocks:
                ii, strong = events(S, S["Z"], L, R, kind)
                if len(ii):
                    recs.append(pd.DataFrame({"t": S["t"], "tech": S["tech"], "year": S["year"][ii], "err": S["o"]["err"][ii],
                                              "fail": S["o"]["fail"][ii].astype(float), "r42": S["fwd"][42][ii],
                                              "strong": strong, "i": ii,
                                              "yrs": S["mask"].sum() / 252}))
            rows[(L, R, kind)] = pd.concat(recs) if recs else pd.DataFrame()
    tech_years = sum(S["mask"].sum() / 252 for S in stocks if S["tech"])

    print("\n" + "═" * W)
    print("1 · TECNOLOGICI · accumulo con volume contro stesso range senza volume · per variante (L giorni, R movimenti)")
    print("═" * W)
    score = {}
    for L, R in VARIANTS:
        A = rows[(L, R, "accumulo")]
        P = rows[(L, R, "prezzo")]
        if A.empty:
            continue
        A, P = A[A["tech"]], P[P["tech"]]
        print(f"\n ▸ range {L} giorni, ampiezza ≤ {R} movimenti · puntini per titolo all'anno: {len(A) / max(tech_years, 1):.1f}")
        e5 = []
        for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
            a, p = A[f(A["year"])], P[f(P["year"])]
            print(f"   {per} ACCUMULO        {st(a['err'].values, a['fail'].values, a['r42'].values)}")
            print(f"   {per} solo prezzo     {st(p['err'].values, p['fail'].values, p['r42'].values)}")
            s_, w_ = a[a["strong"]], a[~a["strong"]]
            print(f"   {per}   ● medio (forte) {st(s_['err'].values, s_['fail'].values, s_['r42'].values)}")
            print(f"   {per}   ● piccolo       {st(w_['err'].values, w_['fail'].values, w_['r42'].values)}")
            if len(a) >= 50:
                e5.append((a["err"] >= -0.05).mean())
        if len(e5) == 2:
            score[(L, R)] = (min(e5), len(A) / max(tech_years, 1))

    print("\n" + "═" * W)
    if score:
        best = max(score, key=lambda k: score[k][0])
        L, R = best
        print(f"VARIANTE CONSIGLIATA (la più precisa nel periodo peggiore): range {L} giorni, ampiezza ≤ {R} movimenti "
              f"· entro −5% almeno {score[best][0] * 100:.0f}% · {score[best][1]:.1f} puntini per titolo all'anno")
        A = rows[(L, R, "accumulo")]
        N = A[~A["tech"]]
        print("\n   VERIFICA sui titoli NON tecnologici (mai usati per scegliere):")
        print(f"   tutti           {st(N['err'].values, N['fail'].values, N['r42'].values)}")
        print(f"   ● medio (forte) {st(N[N['strong']]['err'].values, N[N['strong']]['fail'].values, N[N['strong']]['r42'].values)}")
        print(f"   ● piccolo       {st(N[~N['strong']]['err'].values, N[~N['strong']]['fail'].values, N[~N['strong']]['r42'].values)}")
        P = rows[(L, R, "prezzo")]
        P = P[~P["tech"]]
        print(f"   solo prezzo     {st(P['err'].values, P['fail'].values, P['r42'].values)}")
        print("\n   Riferimento: nuovo minimo qualsiasi in ritracciamento sui tech ≈ entro −5% 41-42%, mediana ≈ −7%")
        print(f"\n   IMPOSTAZIONI DA METTERE NELL'INDICATORE: 'Range: giorni' = {L} · 'Range: ampiezza massima' = {R}")
        for t in ("MSFT", "MU", "NVDA"):
            S = next((x for x in stocks if x["t"] == t), None)
            if S is None:
                continue
            ii, strong = events(S, S["Z"], L, R, "accumulo")
            sel = [(i, s) for i, s in zip(ii, strong) if i >= len(S["c"]) - 520]
            txt = ", ".join(f"{S['idx'][i]:%d/%m/%y}{' (FORTE)' if s else ''}" for i, s in sel) or "nessuno"
            print(f"   {t} ultimi 2 anni: {txt}")
    print(f"\nFatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
