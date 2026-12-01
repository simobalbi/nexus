"""
NEXUS Flow — RISCHIO DI CODA DEL PALLINO (fattori combinati)
Domanda: quando esce il pallino, si può riconoscere in anticipo se il prezzo rischia di scendere ancora MOLTO?
Ieri i fattori presi uno alla volta non reggevano. Qui vengono COMBINATI, come nello studio "svolta o
continuazione", dove la combinazione riduceva il rischio anche su anni mai visti.

Fattori (tutti calcolabili su TradingView, quindi trasferibili nell'indicatore):
  titolo   volatilità tipica (2 anni) · volatilità ultimo mese ÷ tipica · discesa in oscillazioni mensili ·
           trend rotto · giorno peggiore ultime 2 settimane · quota giorni con barrette rosse · barrette e linea
  mercato  S&P 500: discesa dal massimo 3 mesi e 12 mesi, rendimento 5 giorni · VIX e VIX ÷ sua media 50 giorni

Metodo:
  • ALLENAMENTO   tutti i pallini 2006-2018 (tutti i titoli, tecnologici e non)
  • VERIFICA      pallini 2019-2026, separati in TECNOLOGICI e NON tecnologici: dati mai visti
  • due modelli:   (a) modello completo (boosting) = quanto si può fare al massimo
                  (b) albero piccolo a 2-3 condizioni = regola semplice da mettere nell'indicatore
  • il pallino diventa TERRACOTTA (rischio alto) o ORO (rischio normale); la soglia si fissa sull'allenamento
  • la regola si accetta solo se, sulla verifica, separa davvero (almeno 8 punti di differenza nelle discese
    profonde) sia sui tecnologici sia sugli altri

Discesa profonda = dopo il pallino scende ancora oltre il 15% prima di risalire del 10%.
Anche la versione in volatilità: oltre 2 oscillazioni mensili del titolo.

Uso (cartella NEXUS, venv attivo; servono nxflow_tech.py, nxflow_rischio.py, nxflow_minimi.py,
nxflow_svolta.py, nxflow_lab.py):
    python3 nxflow_coda.py
"""

import sys
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_tech import DEF, SPLIT, TECH, dots, load, prepare
from nxflow_rischio import features
from nxflow_svolta import DISCOVERY, momentum_ranks

warnings.filterwarnings("ignore")

FEATS = ["sigd", "volr", "depth", "broken", "shock", "persist", "histS", "oscS",
         "spx63", "spx252", "spx5", "vix", "vixr"]
LAB = {"sigd": "volatilità tipica del titolo (giornaliera, %)", "volr": "volatilità ultimo mese ÷ tipica",
       "depth": "discesa dal massimo (oscillazioni mensili)", "broken": "trend rotto (1 = sì)",
       "shock": "giorno peggiore ultime 2 settimane (mov. tipici)", "persist": "giorni con barrette rosse, ultimi 40 (%)",
       "histS": "barrette al pallino", "oscS": "linea al pallino", "spx63": "S&P 500: discesa dal max 3 mesi (%)",
       "spx252": "S&P 500: discesa dal max 12 mesi (%)", "spx5": "S&P 500: rendimento 5 giorni (%)",
       "vix": "VIX", "vixr": "VIX ÷ sua media 50 giorni"}
MIN_SEP = 0.08
RED_Q = 0.75            # il 25% dei pallini più rischiosi (soglia fissata sull'allenamento)


def build(stocks, spx, vix):
    rows = []
    spx5s = (spx / spx.shift(5) - 1) * 100
    vixr_s = vix / vix.ewm(span=50, adjust=False).mean()
    for S in stocks:
        dt = dots(S, **DEF) & S["mask"]
        ii = np.flatnonzero(dt)
        if not len(ii):
            continue
        F = features(S, spx)
        idx = S["idx"]
        vx = vix.reindex(idx).ffill().values
        vr = vixr_s.reindex(idx).ffill().values
        s5 = spx5s.reindex(idx).ffill().values
        o = S["o"]
        for i in ii:
            r = {"t": S["t"], "tech": S["t"] in TECH, "year": S["year"][i], "err": o["err"][i],
                 "fail": float(o["fail"][i]), "r42": S["fwd"][42][i], "deep2lvl": F["deep2"][i],
                 "sigd": S["sig"][i] * 100, "histS": S["histS"][i], "oscS": S["oscS"][i],
                 "spx5": s5[i], "vix": vx[i], "vixr": vr[i]}
            for k in ("volr", "depth", "broken", "shock", "persist", "spx63", "spx252"):
                r[k] = F[k][i]
            rows.append(r)
    D = pd.DataFrame(rows)
    D["deep"] = (D["err"] < -0.15).astype(int)
    D["deep2"] = (D["err"] < -D["deep2lvl"]).astype(int)
    D["e5"] = D["err"] >= -0.05
    return D


def s(X):
    if len(X) == 0:
        return "—"
    return (f"{len(X):>5} pallini │ oltre −15% {X['deep'].mean() * 100:>4.0f}% │ oltre 2 osc {X['deep2'].mean() * 100:>4.0f}% │ "
            f"entro −5% {X['e5'].mean() * 100:>4.0f}% │ fallimenti {X['fail'].mean() * 100:>5.1f}% │ "
            f"rend. 2 mesi {X['r42'].median() * 100:>5.1f}%")


def tree_rules(tree, feats):
    t = tree.tree_
    out = []

    def rec(node, conds):
        if t.children_left[node] == -1:
            out.append((node, conds))
            return
        f, thr = feats[t.feature[node]], t.threshold[node]
        rec(t.children_left[node], conds + [(f, "≤", thr)])
        rec(t.children_right[node], conds + [(f, ">", thr)])
    rec(0, [])
    return out


def fmt_rule(conds):
    parts = []
    for f, op, thr in conds:
        if f == "broken":
            parts.append("trend rotto: " + ("NO" if op == "≤" else "SÌ"))
        else:
            parts.append(f"{LAB[f]} {op} {thr:.3g}")
    return " E ".join(parts)


def evaluate(name, red_fn, tests, W):
    print(f"\n ▸ {name}")
    ok = []
    for tn, X in tests.items():
        if len(X) == 0:
            continue
        r = red_fn(X)
        G, R = X[~r], X[r]
        sep = (R["deep"].mean() - G["deep"].mean()) if len(R) and len(G) else 0
        sep2 = (R["deep2"].mean() - G["deep2"].mean()) if len(R) and len(G) else 0
        print(f"   {tn}")
        print(f"     tutti       {s(X)}")
        print(f"     ORO         {s(G)}")
        print(f"     TERRACOTTA  {s(R)}   ← {r.mean() * 100:.0f}% dei pallini")
        print(f"     separazione: oltre −15% {sep * 100:+.0f} punti · oltre 2 osc {sep2 * 100:+.0f} punti")
        ok.append(sep >= MIN_SEP and 0.08 <= r.mean() <= 0.45)
    verdict = len(ok) >= 2 and all(ok)
    print(f"   → {'✅ REGGE sui dati mai visti (tech e non tech)' if verdict else '✗ non regge in modo affidabile'}")
    return verdict


def main():
    t0 = time.time()
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import roc_auc_score
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        sys.exit("Manca scikit-learn: pip install scikit-learn")
    data = load()
    px, sp = data["px"], data["sp"]
    spx = px["^GSPC"]["Close"].astype(float)
    spx = spx[~spx.index.duplicated()]
    vix = px["^VIX"]["Close"].astype(float)
    vix = vix[~vix.index.duplicated()]
    rk = momentum_ranks(px, sp)
    disc = [t for t in DISCOVERY if t in px]
    others = [t for t in sp if t not in set(DISCOVERY) and t in px]
    print(f"Preparo {len(disc) + len(others)} titoli…")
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
    D = build(stocks, spx, vix)
    D = D.dropna(subset=["sigd", "volr", "depth", "vix", "spx63"])
    TR = D[D["year"] < SPLIT]
    TE = D[D["year"] >= SPLIT]
    tests = {"VERIFICA · tecnologici 2019-26": TE[TE["tech"]], "VERIFICA · altri titoli 2019-26": TE[~TE["tech"]]}
    W = 120
    print("\n" + "═" * W)
    print(f"DATI · allenamento 2006-18: {len(TR)} pallini (oltre −15%: {TR['deep'].mean() * 100:.0f}%) · "
          f"verifica 2019-26: {len(TE)} pallini ({TE['tech'].sum()} tecnologici)")
    print("═" * W)

    Xtr = TR[FEATS].values
    res = {}
    for target in ("deep", "deep2"):
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=80,
                                           l2_regularization=1.0, random_state=0)
        m.fit(Xtr, TR[target].values)
        res[target] = m
    print("\nQUANTO SI RIESCE A RICONOSCERE IL RISCHIO (AUC: 0.50 = moneta, 0.60 = utile, 0.65+ = buono)")
    for target, nm in (("deep", "oltre −15%"), ("deep2", "oltre 2 oscillazioni")):
        line = f"   {nm:<22} allenamento {roc_auc_score(TR[target], res[target].predict_proba(Xtr)[:, 1]):.3f}"
        for tn, X in tests.items():
            if len(X) and X[target].nunique() == 2:
                line += f" · {tn.split('· ')[1]} {roc_auc_score(X[target], res[target].predict_proba(X[FEATS].values)[:, 1]):.3f}"
        print(line)

    print("\n" + "═" * W)
    print("A · MODELLO COMPLETO: pallino TERRACOTTA = il 25% più rischioso (soglia fissata sul 2006-18)")
    print("═" * W)
    m = res["deep"]
    thr = np.quantile(m.predict_proba(Xtr)[:, 1], RED_Q)
    okA = evaluate("modello completo", lambda X: m.predict_proba(X[FEATS].values)[:, 1] >= thr, tests, W)
    X1 = tests["VERIFICA · tecnologici 2019-26"]
    Xall = TE
    pi = permutation_importance(m, Xall[FEATS].values, Xall["deep"].values, scoring="roc_auc", n_repeats=5, random_state=0)
    print("\n   Fattori che contano di più (sui dati di verifica):")
    for j in np.argsort(-pi.importances_mean)[:8]:
        print(f"     {LAB[FEATS[j]]:<50} {pi.importances_mean[j]:+.4f}")

    print("\n" + "═" * W)
    print("B · REGOLA SEMPLICE (albero piccolo) · quella che si può mettere nell'indicatore")
    print("═" * W)
    best = None
    for depth in (2, 3):
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(150, int(0.06 * len(TR))), random_state=0)
        med = TR[FEATS].median()
        tree.fit(TR[FEATS].fillna(med).values, TR["deep"].values)
        base = TR["deep"].mean()
        leaves_tr = tree.apply(TR[FEATS].fillna(med).values)
        rules = tree_rules(tree, FEATS)
        red_nodes = []
        print(f"\n   Albero a {depth} livelli · foglie (allenamento 2006-18, base {base * 100:.0f}% oltre −15%):")
        for node, conds in rules:
            sel = TR[leaves_tr == node]
            rate = sel["deep"].mean()
            tag = "TERRACOTTA" if rate - base >= 0.06 else "oro"
            if tag == "TERRACOTTA":
                red_nodes.append(node)
            print(f"     [{tag:<10}] SE {fmt_rule(conds)}  →  {rate * 100:.0f}% oltre −15% ({len(sel)} pallini)")
        if not red_nodes:
            print("     nessuna foglia abbastanza rischiosa")
            continue
        fn = (lambda X, tree=tree, med=med, rn=tuple(red_nodes): np.isin(tree.apply(X[FEATS].fillna(med).values), rn))
        ok = evaluate(f"regola a {depth} livelli", fn, tests, W)
        if ok and best is None:
            best = (depth, [fmt_rule(c) for nd, c in rules if nd in red_nodes])

    print("\n" + "═" * W)
    if best:
        print("VERDETTO · ✅ esiste una regola semplice che regge su dati mai visti. Da mettere nell'indicatore:")
        for r in best[1]:
            print(f"   pallino TERRACOTTA SE {r}")
    elif okA:
        print("VERDETTO · il modello completo regge, ma nessuna regola semplice: il rischio si vede solo combinando molti fattori")
    else:
        print("VERDETTO · ✗ nemmeno combinando i fattori si riconoscono in anticipo le discese profonde in modo affidabile")
    print("═" * W)
    D.to_csv("nxflow_coda_pallini.csv", index=False)
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti · pallini e fattori in nxflow_coda_pallini.csv")


if __name__ == "__main__":
    main()
