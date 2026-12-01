"""
NEXUS Flow · ESAME FINALE (si apre UNA volta sola)
====================================================
La regola è CONGELATA qui sotto, scritta prima di guardare i dati sigillati, usando solo ciò che è emerso in
sviluppo (2007-2014) e confermato in validazione (2015-2018) nella fase 5:
la probabilità di "zona di minimo" di un titolo sano in ritracciamento sale quando il MERCATO è in panico.

PUNTEGGIO PAURA (0-7), soglie fissate sui dati di sviluppo dell'S&P 500:
  1 VIX salito molto in 5 giorni (10% più alto)          5 ampiezza bassa: pochi titoli sopra la media 50 (25% più basso)
  2 VIX molto sopra la sua media a 20 giorni (10% alto)   6 stocastico del titolo nel 10% più basso
  3 S&P 500 sceso molto in 5 giorni (10% più basso)       7 titolo vicinissimo al minimo dei 20 giorni (10% più basso)
  4 struttura del VIX rovesciata (VIX > VIX a 3 mesi)
Esame su dati MAI usati: S&P 500 dal 2019 a oggi (COVID 2020, 2022, aprile 2025) · S&P 400 tutta la storia · Europa
tutta la storia. Ingresso a mercato alla chiusura, nessuno stop. Si contano anche gli EPISODI DI PANICO distinti:
un segnale di mercato colpisce tanti titoli insieme, quindi la vera numerosità sono gli episodi, non i titoli.
Poi gli insider con il test giusto (in fase 5 erano trattati male perché quasi sempre a zero).
"""
import os, sys, glob, math, pickle, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nxflow_scoperta as S
import nxflow_fase5 as F5

RULE = [("VIX su in 5 giorni", "mk_vix_rend5", "ge", 0.90), ("VIX sopra media 20", "mk_vix_sopra_ma20", "ge", 0.90),
        ("S&P giù in 5 giorni", "mk_spx_rend5", "le", 0.10), ("VIX rovesciato", "p_struttura_rovesciata", "eq", 1.0),
        ("ampiezza bassa", "z_ampiezza", "le", 0.25), ("stocastico basso", "o_stoc14", "le", 0.10),
        ("vicino al minimo 20g", "l_dist_min_20", "le", 0.10)]


def score(P, thr):
    sc = np.zeros(len(P))
    for nm, f, op, _ in RULE:
        x = P[f].values
        sc += np.nan_to_num((x == 1) if op == "eq" else (x >= thr[f]) if op == "ge" else (x <= thr[f])).astype(float)
    return sc


def episodes_count(P, m):
    """mesi di calendario distinti in cui il segnale è scattato: misura prudente di quanti episodi indipendenti ci sono"""
    return int(pd.Series(P.index[m]).dt.to_period("M").nunique())


def line(P, m, lab):
    s = P[m]
    if len(s) < 30:
        return f"    {lab:34s} troppo pochi casi ({len(s)})"
    dm, t, _ = F5.cl(P, m)
    return (f"    {lab:34s} casi {len(s):7d} · mesi {episodes_count(P, m):3d} · ZONA RIUSCITA {s.y_zona.mean() * 100:5.1f}% "
            f"(tutti {P.y_zona.mean() * 100:4.1f}%, Δ {S.sg(dm)} t {S.sg(t, 1, False)}) · discesa mediana {s.y_mae.median():+.2f} osc. · "
            f"rend. 3 mesi {s.y_rend.mean() * 100:+.1f}% (tutti {P.y_rend.mean() * 100:+.1f}%)")


def block(P, thr, title):
    print(f"\n  {title} · giorni ammessi {len(P):,}".replace(",", "."))
    sc = score(P, thr)
    print(line(P, np.ones(len(P), bool), "tutti i giorni ammessi"))
    for k in (2, 3, 4, 5):
        print(line(P, sc >= k, f"punteggio paura ≥ {k}"))
    fear = sum(np.nan_to_num((P[f].values == 1) if op == "eq" else (P[f].values >= thr[f]) if op == "ge" else (P[f].values <= thr[f])).astype(float)
               for _, f, op, _ in RULE[:5])
    print(line(P, fear >= 3, "solo mercato: ≥3 delle prime 5"))
    # primo giorno di segnale per titolo per episodio (quello che faresti davvero)
    m = sc >= 3
    if m.sum():
        Z = P[m].copy(); Z["_d"] = Z.index
        Z["_e"] = Z.groupby("_sym")["_d"].transform(lambda x: (x.diff().dt.days.fillna(999) > 20).cumsum())
        first = Z.groupby(["_sym", "_e"]).head(1)
        ok = first
        print(f"    {'solo il PRIMO segnale (≥3) per titolo':34s} casi {len(ok):7d} · ZONA RIUSCITA {ok.y_zona.mean() * 100:5.1f}% · "
              f"discesa mediana {ok.y_mae.median():+.2f} osc. · rend. 3 mesi {ok.y_rend.mean() * 100:+.1f}% · positivi a 3 mesi {(ok.y_rend > 0).mean() * 100:.0f}%")


def insider_test(P, lab):
    print(f"\n  INSIDER (test corretto: presenza sì/no) · {lab}")
    for nm, f in (("almeno un acquisto in 90 giorni", "i_qualcuno90"), ("acquisti a grappolo (≥2) in 30 g", "i_grappolo30"), ("acquisto di CEO/CFO in 30 g", "i_capo30")):
        if f in P:
            print(line(P, (P[f] >= 1).values, nm))


def main(test=None):
    px, ex = F5.load() if test is None else test
    F5.SEAL = "2100-01-01"
    print("\n" + "═" * 118)
    print(" NEXUS FLOW · ESAME FINALE SUI DATI SIGILLATI · regola congelata prima di guardare · incolla tutto in chat")
    print("═" * 118)
    P = F5.build(px, ex, "D")
    dev = P[(P.index >= S.DEV[0]) & (P.index <= S.DEV[1])]
    thr = {f: float(dev[f].quantile(q)) for _, f, op, q in RULE if op != "eq"}
    print("Soglie (dallo sviluppo): " + " · ".join(f"{nm} {('≥' if op == 'ge' else '≤')}{thr[f]:.3f}" for nm, f, op, q in RULE if op != "eq"))
    for lab, a, b in (("SVILUPPO 2007-2014 (già visto)", S.DEV[0], S.DEV[1]), ("VALIDAZIONE 2015-2018 (già visto)", S.VAL[0], S.VAL[1]),
                      ("★ ESAME · S&P 500 2019-oggi (mai visto)", "2019-01-01", "2100-01-01")):
        block(P[(P.index >= a) & (P.index <= b)], thr, lab)
    insider_test(P[(P.index >= S.DEV[0]) & (P.index <= S.VAL[1])], "S&P 500 2007-2018")
    insider_test(P[P.index >= "2019-01-01"], "★ S&P 500 2019-oggi")
    base = [c for c in S.CACHES if os.path.isdir(c)]
    for name, title in (("sp400", "★ ESAME · S&P 400 (mai visto)"), ("europa", "★ ESAME · EUROPA (mai vista; paura misurata sul mercato USA)")):
        f = [os.path.join(c, f"allarga_{name}.pkl") for c in base if os.path.exists(os.path.join(c, f"allarga_{name}.pkl"))]
        if not f:
            print(f"\n  {title}: file allarga_{name}.pkl non trovato, salto"); continue
        other = pickle.load(open(f[0], "rb"))
        other = {k: v for k, v in other.items() if isinstance(v, pd.DataFrame) and not k.startswith("^")}
        for k in ("^GSPC", "^VIX"):
            other[k] = px[k]
        Q = F5.build(other, ex, "D")
        Q = Q[Q.index >= S.DEV[0]]
        block(Q, thr, title)
        if name == "sp400":
            insider_test(Q, "★ S&P 400")
    print("\nLegenda: ZONA RIUSCITA = dal prezzo di chiusura sale di 1 oscillazione mensile prima di scendere di mezza (entro 3 mesi) ·")
    print("mesi = mesi di calendario distinti con almeno un segnale: un segnale di mercato colpisce tanti titoli insieme, la numerosità vera è questa.")


if __name__ == "__main__":
    main()
