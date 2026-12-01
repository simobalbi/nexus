"""
NEXUS Flow — RISCHIO DI DISCESA PROFONDA DOPO IL PALLINO
Obiettivo: ridurre i casi in cui esce il pallino ma il titolo scende ancora oltre il 15%.
Per ogni pallino (stessa definizione dell'indicatore) misura 7 fattori NOTI IN QUEL MOMENTO e guarda in quali
fasce le discese profonde sono più frequenti:

  1. VOLATILITÀ IN ESPLOSIONE   volatilità dell'ultimo mese ÷ volatilità tipica dei 2 anni
  2. TREND ROTTO                questa discesa ha già bucato il minimo della discesa precedente?
  3. DISCESA GIÀ PROFONDA       quanto è sceso dal massimo, in oscillazioni mensili del titolo
  4. CADUTO DA SOLO?            quanto è sceso l'S&P 500 dal suo massimo dei 3 mesi (poco = il titolo scende da solo)
  5. MERCATO MALATO?            quanto è sceso l'S&P 500 dal suo massimo di 12 mesi
  6. CROLLO DI UN GIORNO        il giorno peggiore delle ultime 2 settimane, in movimenti giornalieri tipici
  7. VENDITE PERSISTENTI        quota degli ultimi 40 giorni con barrette rosse
  8. CONFERMA                   entrare non al pallino ma quando, entro 5 giorni, il prezzo chiude sopra il massimo
                                del giorno del pallino: quanto protegge e quanto costa

Metodo (per non ingannarsi):
  • le fasce sono fissate PRIMA di guardare i risultati
  • una fascia è "pericolosa" solo se ha più discese profonde della media di almeno 5 punti in ENTRAMBI i periodi
    (2006-2018 e 2019-2026) sui TECNOLOGICI
  • il semaforo costruito così viene poi VERIFICATO sui titoli NON tecnologici, che non ha mai visto

"Discesa profonda" = dopo il pallino scende ancora oltre il 15% prima di risalire del 10%.
Mostra anche "oltre 2 oscillazioni mensili": il disastro misurato sulla volatilità del titolo.

Uso (cartella NEXUS, venv attivo; servono nxflow_tech.py, nxflow_minimi.py, nxflow_svolta.py, nxflow_lab.py):
    python3 nxflow_rischio.py
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_tech import DEF, SPLIT, TECH, dots, load, prepare
from nxflow_svolta import DISCOVERY, momentum_ranks

warnings.filterwarnings("ignore")

BUCKETS = {
    "volr":    ("1 · Volatilità ultimo mese ÷ tipica 2 anni", [0, 0.8, 1.2, 1.6, 2.2, 99]),
    "broken":  ("2 · Ha bucato il minimo della discesa precedente (0 no · 1 sì)", None),
    "depth":   ("3 · Discesa dal massimo, in oscillazioni mensili", [0, 1.5, 2.0, 2.5, 3.5, 99]),
    "spx63":   ("4 · S&P 500: discesa dal massimo 3 mesi (%)", [-1, 3, 6, 10, 100]),
    "spx252":  ("5 · S&P 500: discesa dal massimo 12 mesi (%)", [-1, 5, 10, 20, 100]),
    "shock":   ("6 · Giorno peggiore ultime 2 settimane (movimenti tipici)", [0, 2.5, 3.5, 5, 99]),
    "persist": ("7 · Quota giorni con barrette rosse, ultimi 40 (%)", [-1, 50, 70, 85, 101]),
}
MIN_N = 30
MIN_GAP = 0.05


def features(S, spx):
    c, l, h = S["c"], S["l"], S["h"]
    n = len(c)
    sig = S["sig"]
    osc = sig * np.sqrt(21)
    ret = pd.Series(c).pct_change()
    vol21 = ret.rolling(21).std().values
    F = {}
    F["volr"] = vol21 / sig
    F["depth"] = S["dd"] / osc
    # trend rotto: minimo della discesa attuale sotto il minimo dell'ultima discesa "vera" precedente
    leg = S["leg"]
    with np.errstate(invalid="ignore"):
        inPull = S["dd"] >= DEF["pull"] * osc
    df = pd.DataFrame({"leg": leg, "l": l, "q": inPull})
    g = df.groupby("leg").agg(lmin=("l", "min"), q=("q", "any"))
    prev = {}
    last = np.nan
    for k, r in g.iterrows():
        prev[k] = last
        if r["q"]:
            last = r["lmin"]
    prevMin = np.array([prev[k] for k in leg])
    F["broken"] = np.where(np.isnan(prevMin), np.nan, (S["legLow"] < prevMin).astype(float))
    # mercato
    sc = spx.reindex(S["idx"]).ffill().values
    s63 = pd.Series(sc).rolling(63, min_periods=40).max().values
    s252 = pd.Series(sc).rolling(252, min_periods=150).max().values
    F["spx63"] = (1 - sc / s63) * 100
    F["spx252"] = (1 - sc / s252) * 100
    # crollo di un giorno
    worst = (-ret).rolling(10).max().values
    F["shock"] = worst / sig
    # vendite persistenti
    F["persist"] = pd.Series((S["histS"] < 0).astype(float)).rolling(40).mean().values * 100
    F["deep2"] = osc * 2
    return F


def confirm_index(S, i, win=5):
    """Primo giorno entro 5 dopo il pallino in cui la chiusura supera il massimo del giorno del pallino."""
    n = len(S["c"])
    for j in range(i + 1, min(i + win, n - 1) + 1):
        if S["c"][j] > S["h"][i]:
            return j
    return -1


def build(stocks, spx):
    rows = []
    for S in stocks:
        dt = dots(S, **DEF) & S["mask"]
        ii = np.flatnonzero(dt)
        if not len(ii):
            continue
        F = features(S, spx)
        o = S["o"]
        for i in ii:
            r = {"t": S["t"], "tech": S["t"] in TECH, "year": S["year"][i], "err": o["err"][i],
                 "fail": float(o["fail"][i]), "r42": S["fwd"][42][i]}
            for k in BUCKETS:
                r[k] = F[k][i]
            r["deep2lvl"] = F["deep2"][i]
            j = confirm_index(S, i)
            r["conf"] = j >= 0
            if j >= 0 and o["valid"][j]:
                r["c_cost"] = S["c"][j] / S["c"][i] - 1
                r["c_err"] = o["err"][j]
                r["c_fail"] = float(o["fail"][j])
                r["c_r42"] = S["fwd"][42][j]
            rows.append(r)
    D = pd.DataFrame(rows)
    D["deep"] = D["err"] < -0.15
    D["deep2"] = D["err"] < -D["deep2lvl"]
    D["e5"] = D["err"] >= -0.05
    return D


def bucketize(D, k):
    name, b = BUCKETS[k]
    if b is None:
        return D[k].map({0.0: "no", 1.0: "sì"}).fillna("n.d.")
    lab = [f"{b[i]:g}–{b[i + 1]:g}" if b[i + 1] < 99 else f"oltre {b[i]:g}" for i in range(len(b) - 1)]
    lab[0] = f"sotto {b[1]:g}" if b[0] <= 0 else lab[0]
    return pd.cut(D[k], b, labels=lab, include_lowest=True).astype(str)


def summ(X):
    return dict(n=len(X), deep=X["deep"].mean(), deep2=X["deep2"].mean(), e5=X["e5"].mean(), fail=X["fail"].mean(),
                r42=X["r42"].median())


def fmt(lab, s, base=None):
    if s["n"] == 0:
        return f"   {lab:<18} │ {0:>5}"
    d = "" if base is None else f"{(s['deep'] - base) * 100:+5.0f}"
    return (f"   {lab:<18} │ {s['n']:>5} │ {s['deep'] * 100:>5.0f}% {d:>5} │ {s['deep2'] * 100:>6.0f}% │ "
            f"{s['e5'] * 100:>5.0f}% │ {s['fail'] * 100:>5.1f}% │ {s['r42'] * 100:>6.1f}%")


HDR = (f"   {'fascia':<18} │ {'pall.':>5} │ {'oltre −15%':>11} │ {'oltre 2osc':>7} │ {'entro−5%':>6} │ {'fallim':>6} │ "
       f"{'rend.2m':>7}")


def main():
    t0 = time.time()
    data = load()
    px, sp = data["px"], data["sp"]
    spx = px["^GSPC"]["Close"].astype(float)
    spx = spx[~spx.index.duplicated()]
    rk = momentum_ranks(px, sp)
    disc = [t for t in DISCOVERY if t in px]
    others = [t for t in sp if t not in set(DISCOVERY) and t in px]
    print(f"Preparo {len(disc) + len(others)} titoli (tecnologici per la scoperta, gli altri per la verifica)…")
    stocks = []
    for i, t in enumerate(disc + others, 1):
        S = prepare(t, px[t])
        if S is None:
            continue
        if t in disc:
            S["mask"] = np.ones(len(S["c"]), bool)
        else:
            if t not in rk:
                continue
            S["mask"] = rk[t].reindex(S["idx"]).values <= 100
        stocks.append(S)
        if i % 25 == 0:
            print(f"  {i}/{len(disc) + len(others)}", end="\r")
    print()
    D = build(stocks, spx)
    T = D[D["tech"]]
    N = D[~D["tech"]]
    per = {"2006-18": T["year"] < SPLIT, "2019-26": T["year"] >= SPLIT}
    W = 118
    print("\n" + "═" * W)
    print(f"PUNTO DI PARTENZA · pallini sui tecnologici: {len(T)} · sugli altri titoli (verifica): {len(N)}")
    print("═" * W)
    print(HDR)
    for p, m in per.items():
        print(fmt(f"tech {p}", summ(T[m])))
    print(fmt("altri (verifica)", summ(N)))

    risky = {}
    print("\n" + "═" * W)
    print("FATTORI · scoperta sui tecnologici. 'diff' = punti di discese profonde in più/meno rispetto alla media del periodo")
    print("PERICOLOSA = almeno +5 punti in ENTRAMBI i periodi, con almeno 30 pallini per periodo")
    print("═" * W)
    for k, (name, _) in BUCKETS.items():
        print(f"\n ▸ {name}")
        bk = bucketize(T, k)
        labs = [x for x in pd.unique(bk) if x != "nan"]
        order = sorted(labs, key=lambda s: (s == "n.d.", float(s.split("–")[0].replace("sotto ", "-1").replace("oltre ", ""))
                                            if s not in ("no", "sì", "n.d.") else {"no": 0, "sì": 1}.get(s, 2)))
        for p, m in per.items():
            print(f"   ── {p}")
            print(HDR)
            base = T[m]["deep"].mean()
            for lb in order:
                X = T[m & (bk == lb)]
                print(fmt(lb, summ(X), base))
        flags = []
        for lb in order:
            if lb == "n.d.":
                continue
            ok = True
            for p, m in per.items():
                X = T[m & (bk == lb)]
                if len(X) < MIN_N or X["deep"].mean() - T[m]["deep"].mean() < MIN_GAP:
                    ok = False
            if ok:
                flags.append(lb)
        if flags:
            risky[k] = flags
            print(f"   ⚠ PERICOLOSA: {', '.join(flags)}")
        else:
            print("   nessuna fascia pericolosa in modo stabile")

    print("\n" + "═" * W)
    print("SEMAFORO · pallino ROSSO se cade in almeno una fascia pericolosa, altrimenti VERDE")
    print("═" * W)
    if not risky:
        print("   Nessun fattore stabile: il semaforo non si può costruire in modo onesto.")
    else:
        print("   Regole: " + " · ".join(f"{BUCKETS[k][0].split(' · ')[1]} = {', '.join(v)}" for k, v in risky.items()))

        def red(X):
            r = np.zeros(len(X), bool)
            for k, v in risky.items():
                r |= bucketize(X, k).isin(v).values
            return r
        print(HDR)
        for p, m in per.items():
            X = T[m]
            rr = red(X)
            print(fmt(f"tech {p} VERDE", summ(X[~rr])))
            print(fmt(f"tech {p} ROSSO", summ(X[rr])) + f"   ({rr.mean() * 100:.0f}% dei pallini)")
        rr = red(N)
        print("   ── VERIFICA su titoli NON tecnologici (mai visti nella scoperta)")
        print(fmt("altri VERDE", summ(N[~rr])))
        print(fmt("altri ROSSO", summ(N[rr])) + f"   ({rr.mean() * 100:.0f}% dei pallini)")

    print("\n" + "═" * W)
    print("8 · CONFERMA · entrare quando, entro 5 giorni, il prezzo chiude sopra il massimo del giorno del pallino")
    print("═" * W)
    for nm, X in (("tech 2006-18", T[per["2006-18"]]), ("tech 2019-26", T[per["2019-26"]]), ("altri", N)):
        C = X[X["conf"] & X["c_err"].notna()]
        if not len(C):
            continue
        print(f"   {nm:<14} conferma arrivata nel {X['conf'].mean() * 100:.0f}% dei casi · costo medio (prezzo più alto del "
              f"pallino) {C['c_cost'].median() * 100:+.1f}%")
        print(f"   {'':<14} discese oltre −15% dopo l'ingresso: al pallino {X['deep'].mean() * 100:.0f}% → con conferma "
              f"{(C['c_err'] < -0.15).mean() * 100:.0f}% · fallimenti {X['fail'].mean() * 100:.1f}% → {C['c_fail'].mean() * 100:.1f}%"
              f" · rend. 2 mesi {X['r42'].median() * 100:.1f}% → {C['c_r42'].median() * 100:.1f}%")
        miss = X[~X["conf"]]
        if len(miss):
            print(f"   {'':<14} pallini senza conferma (li salti): {len(miss)} · di questi sarebbero andati oltre −15% "
                  f"il {miss['deep'].mean() * 100:.0f}% · rend. 2 mesi {miss['r42'].median() * 100:.1f}%")
    D.to_csv("nxflow_rischio_pallini.csv", index=False)
    print(f"\nFatto in {(time.time() - t0) / 60:.1f} minuti · tutti i pallini con i fattori in nxflow_rischio_pallini.csv")


if __name__ == "__main__":
    main()
