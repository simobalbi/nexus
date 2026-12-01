"""
NEXUS Flow — PARAMETRI DEL LIVELLO DI CONFIDENZA (da trascrivere nell'indicatore)
Rifà gli eventi di nxflow_confluenze.py, allena il punteggio sui tech 2006-18 con i 6 componenti stabili e stampa:
  · media e deviazione standard di ogni componente (per standardizzare in Pine)
  · pesi e intercetta del punteggio
  · soglia tra confidenza BASSA e NORMALE (mediana del punteggio sul 2006-18)
  · verifica a DUE livelli su tech 2019-26, più il dettaglio con l'assorbimento intraday dove disponibile
Uso:  python3 nxflow_parametri.py   (cartella NEXUS, venv attivo, dopo nxflow_confluenze.py)
"""

import numpy as np
import pandas as pd

from nxflow_confluenze import fs, st
from nxflow_tech import SPLIT

FEATS = ["in_ob", "exhaust", "wk_abs", "retr", "depth", "dist52"]


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    D = pd.read_csv("nxflow_confluenze_eventi.csv", parse_dates=["date"])
    T = D[D["tech"]]
    P1, P2 = T[T["year"] < SPLIT], T[T["year"] >= SPLIT]
    med = P1[FEATS].astype(float).median()

    def X(Y):
        return Y[FEATS].astype(float).fillna(med)
    sc = StandardScaler().fit(X(P1))
    lr = LogisticRegression(C=0.5, max_iter=1000).fit(sc.transform(X(P1)), (P1["err"] >= -0.05).astype(int))
    z1 = sc.transform(X(P1)) @ lr.coef_[0] + lr.intercept_[0]
    thr = float(np.median(z1))
    print("PARAMETRI (punteggio = intercetta + Σ peso × (valore − media) / dev.std; BASSA se punteggio < soglia)")
    print(f"  intercetta {lr.intercept_[0]:.5f} · soglia {thr:.5f}")
    for f, m, s, w in zip(FEATS, sc.mean_, sc.scale_, lr.coef_[0]):
        print(f"  {f:<8} media {m:.5f} · dev.std {s:.5f} · peso {w:+.5f} · valore mancante = {med[f]:.5f}")
    print("\nVERIFICA A DUE LIVELLI")
    for nm, Y in (("tech 2006-18 (allenamento)", P1), ("tech 2019-26 (verifica)", P2)):
        z = sc.transform(X(Y)) @ lr.coef_[0] + lr.intercept_[0]
        low = z < thr
        print(f"  {nm}")
        print(f"    BASSA    {low.mean() * 100:>3.0f}% │ {fs(st(Y[low]))}")
        print(f"    NORMALE  {(~low).mean() * 100:>3.0f}% │ {fs(st(Y[~low]))}")
    for f in FEATS:
        print(f"  quota con {f}: tech {T[f].astype(float).mean():.3f}")


if __name__ == "__main__":
    main()
