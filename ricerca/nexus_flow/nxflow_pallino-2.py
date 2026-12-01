"""
NEXUS Flow — TEST DEL PALLINO NUOVO (assorbimento)
Il pallino esce (una volta sola per discesa, il primo) quando:
  1. RITRACCIAMENTO  il titolo è sceso dal massimo dei 3 mesi più di K volte la sua oscillazione mensile tipica
                     (volatilità giornaliera degli ultimi 2 anni × √21)
  2. VICINO AL FONDO il prezzo è entro N movimenti giornalieri tipici dal punto più basso di questa discesa
  3. VENDITE VERE    barrette CVD sotto una soglia (−0.5 = metà della loro oscillazione normale)
  4. ASSORBIMENTO    almeno UNA di:
        F1 risalita netta:       la linea sale oggi ed è almeno +0.5 sopra il suo minimo di 5 giorni
        F2 risalita confermata:  la linea sale 2 giorni di fila, barrette rosse in entrambi
        F3 pressione crescente:  la linea sale (almeno +0.2 dal minimo di 5 gg) mentre le barrette sono più rosse
                                 di 3 giorni fa (si vende di più, il prezzo scende di meno)

Cosa misura:
  A. PRECISIONE    dopo il pallino, quanto scende ancora prima di risalire del 10% (entro −2/−5/−10/−15/oltre)
                   confrontato con due ingressi SENZA volume, per capire se l'assorbimento aggiunge qualcosa:
                     · "prezzo": primo giorno della discesa con le condizioni 1 e 2
                     · "giorno verde": primo giorno con 1 e 2 e chiusura sopra quella di ieri
  B. QUALE FORMA   F1, F2, F3 da sole e insieme
  C. ROBUSTEZZA    le soglie spostate un po' in su e in giù: se i risultati cambiano poco, sono solide
  D. PIANO A DUE METÀ  metà al pallino, metà più sotto (−1/−1.5/−2/−3/−4 movimenti giornalieri, −7%, −10%,
                   gradino 2 del titolo): quante volte entra la seconda metà, prezzo medio, rendimento
  E. USCITA        rendimento a 2 settimane, 1 mese, 2 mesi; massimo guadagno entro 2 mesi; obiettivi;
                   ritorno al massimo da cui è partita la discesa
Tutto separato tra 2006-2018 e 2019-2026, e tra i 71 titoli in trend e gli altri titoli S&P quando erano tra i 100
più forti (classifica giorno per giorno, senza guardare il futuro).

Uso (cartella NEXUS, venv attivo; servono nxflow_minimi.py, nxflow_svolta.py, nxflow_lab.py e i dati di
nxflow_svolta.py nella cartella svolta_cache):
    python3 nxflow_pallino.py
    python3 nxflow_pallino.py --tech      (solo titoli tecnologici)
"""

import glob
import itertools
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_minimi import TARGETS, base_series, outcomes
from nxflow_svolta import DISCOVERY, CACHE, momentum_ranks

warnings.filterwarnings("ignore")

HI_LEN = 63          # massimo di riferimento: 3 mesi
VOL_LEN = 504        # volatilità: ultimi 2 anni
SPLIT = 2019
DEF = dict(pull=1.0, near=1.5, bars=-0.5, rise=0.5, forms="F1|F2|F3")
H_RET = (10, 21, 42)
H_MG = 42
DISCOUNTS = [("−1 mov.", 1.0, "s"), ("−1.5 mov.", 1.5, "s"), ("−2 mov.", 2.0, "s"), ("−3 mov.", 3.0, "s"),
             ("−4 mov.", 4.0, "s"), ("−7%", 0.07, "p"), ("−10%", 0.10, "p"), ("gradino 2", 0.0, "g")]
PLAN_H = 42          # la seconda metà vale se entra entro 2 mesi

# Tecnologici dell'S&P 500 (settore Information Technology + grandi tecnologici di internet e auto elettriche)
TECH = set("""AAPL MSFT NVDA AVGO ORCL CRM ADBE AMD CSCO ACN IBM INTU NOW TXN QCOM AMAT ADI LRCX KLAC MU PANW ANET SNPS
CDNS INTC APH MSI FTNT ROP ADSK NXPI MCHP TEL IT CTSH GLW HPQ HPE KEYS ON MPWR CDW FICO TYL ANSS TER ZBRA SWKS JBL
AKAM FFIV NTAP STX WDC GEN EPAM TRMB PTC VRSN ENPH FSLR SMCI PLTR CRWD DELL GDDY APP WDAY QRVO
GOOGL GOOG META NFLX AMZN TSLA UBER ABNB BKNG DASH EBAY""".split())


def load():
    files = sorted(glob.glob(os.path.join(CACHE, "prezzi_*.pkl")), key=os.path.getmtime)
    if not files:
        sys.exit("Non trovo i dati: lancia prima  python3 nxflow_svolta.py  (li scarica in svolta_cache).")
    print(f"Uso i dati già scaricati: {files[-1]}")
    with open(files[-1], "rb") as fh:
        return pickle.load(fh)


# ══════════════════════════════════════════════════════════════════
#  SERIE DI OGNI TITOLO (calcolate una volta)
# ══════════════════════════════════════════════════════════════════
def prepare(t, d):
    d = d[~d.index.duplicated()].sort_index()
    if len(d) < VOL_LEN + 300:
        return None
    s = base_series(d, pd.Series(np.nan, index=d.index))
    o = outcomes(s)
    h, l, c = s["h"], s["l"], s["c"]
    op = d["Open"].astype(float).values
    n = len(c)
    hi = pd.Series(h).rolling(HI_LEN, min_periods=HI_LEN).max().values
    newhi = h >= hi
    leg = np.cumsum(newhi)
    legLow = pd.Series(l).groupby(leg).cummin().values
    ret = pd.Series(c).pct_change()
    sig = ret.rolling(VOL_LEN, min_periods=VOL_LEN).std().values      # movimento giornaliero tipico (2 anni)
    dd = 1 - c / hi
    histS, oscS = s["histS"], s["oscS"]
    osc1 = np.r_[np.nan, oscS[:-1]]
    osc2 = np.r_[np.nan, np.nan, oscS[:-2]]
    hist1 = np.r_[np.nan, histS[:-1]]
    hist3 = np.r_[np.full(3, np.nan), histS[:-3]]
    oscMin5 = pd.Series(oscS).rolling(5).min().values
    # uscite
    fwd = {k: np.r_[c[k:] / c[:-k] - 1, np.full(k, np.nan)] for k in H_RET}
    hmax = pd.Series(h[::-1]).rolling(H_MG, min_periods=1).max().values[::-1]
    mg = np.r_[hmax[1:], np.nan] / c - 1                                # massimo dei 42 giorni successivi
    back = np.full(n, np.nan)                                           # giorni per tornare al massimo dei 3 mesi
    remaining = np.ones(n, bool)
    for k in range(1, 127):
        hk = np.r_[h[k:], np.full(k, np.nan)]
        m = remaining & (hk >= hi)
        back[m] = k
        remaining &= ~m
    return dict(t=t, idx=d.index, year=d.index.year.values, h=h, l=l, c=c, op=op, hi=hi, leg=leg, legLow=legLow,
                sig=sig, dd=dd, histS=histS, oscS=oscS, osc1=osc1, osc2=osc2, hist1=hist1, hist3=hist3,
                oscMin5=oscMin5, o=o, fwd=fwd, mg=mg, back=back, valid=o["valid"] & ~np.isnan(sig) & ~np.isnan(hi))


def first_in_leg(cond, leg):
    cs = pd.Series(cond.astype(int)).groupby(leg).cumsum().values
    return cond & (cs == 1)


def dots(S, pull, near, bars, rise, forms, kind="vol"):
    with np.errstate(invalid="ignore"):
        inPull = S["dd"] >= pull * S["sig"] * np.sqrt(21)
        nearLow = S["c"] <= S["legLow"] * (1 + near * S["sig"])
        base = inPull & nearLow & S["valid"]
        if kind == "prezzo":
            return first_in_leg(base, S["leg"])
        if kind == "verde":
            return first_in_leg(base & (S["c"] > np.r_[np.nan, S["c"][:-1]]), S["leg"])
        o, o1, o2 = S["oscS"], S["osc1"], S["osc2"]
        red = S["histS"] <= bars
        up = o > o1
        f1 = up & (o - S["oscMin5"] >= rise)
        f2 = up & (o1 > o2) & (S["hist1"] <= bars)
        f3 = up & (o - S["oscMin5"] >= 0.2) & (S["histS"] < S["hist3"])
        fm = {"F1": f1, "F2": f2, "F3": f3}
        absorb = np.zeros(len(o), bool)
        for f in forms.split("|"):
            absorb |= fm[f]
        return first_in_leg(base & red & absorb, S["leg"])


COLS = ["err", "above", "fail", "r10", "r21", "r42", "mg", "back", "year", "under", "recov"] + \
       [f"t{int(T * 100)}" for T in TARGETS]


def rows_for(S, ii):
    o = S["o"]
    m = np.column_stack([o["err"][ii], o["above"][ii], o["fail"][ii].astype(float), S["fwd"][10][ii],
                         S["fwd"][21][ii], S["fwd"][42][ii], S["mg"][ii], S["back"][ii], S["year"][ii].astype(float),
                         o["under"][ii], o["recov"][ii]] + [o["first"][T][ii] for T in TARGETS])
    return m


def collect(stocks, fn):
    """fn(S) → bool array. Restituisce un DataFrame di eventi per ogni gruppo (titoli in trend / altri forti)."""
    out = {"TREND": [], "FORTI": []}
    legs = {"TREND": 0, "FORTI": 0}
    for S in stocks:
        dt = fn(S) & S["mask"]
        ii = np.flatnonzero(dt)
        if len(ii):
            out[S["grp"]].append(rows_for(S, ii))
    return {g: pd.DataFrame(np.vstack(v), columns=COLS) if v else pd.DataFrame(columns=COLS) for g, v in out.items()}


def legs_with_pullback(stocks, pull):
    """Discese valide (per la copertura): discese con almeno un giorno in ritracciamento."""
    tot = {"TREND": 0, "FORTI": 0}
    for S in stocks:
        with np.errstate(invalid="ignore"):
            inPull = (S["dd"] >= pull * S["sig"] * np.sqrt(21)) & S["valid"] & S["mask"]
        tot[S["grp"]] += len(np.unique(S["leg"][inPull]))
    return tot


def stats(D):
    if len(D) == 0:
        return None
    e = D["err"]
    return dict(n=len(D), e2=(e >= -0.02).mean(), e5=(e >= -0.05).mean(), med=e.median(), o15=(e < -0.15).mean(),
                above=D["above"].median(), fail=D["fail"].mean(), r42=D["r42"].median(), t10=D["t10"].notna().mean(),
                t20=D["t20"].notna().mean())


def split(D):
    return {"2006-18": D[D["year"] < SPLIT], "2019-26": D[D["year"] >= SPLIT]}


# ══════════════════════════════════════════════════════════════════
#  STAMPA
# ══════════════════════════════════════════════════════════════════
HDR = (f"   {'':<50} │ {'pallini':>7} │ {'entro':>6} {'entro':>6} {'mediana':>8} {'oltre':>6} {'sopra':>6} │ "
       f"{'+10%':>5} {'+20%':>5} {'fallim':>6} {'rend.':>6}\n"
       f"   {'':<50} │ {'':>7} │ {'−2%':>6} {'−5%':>6} {'scende':>8} {'−15%':>6} {'fondo':>6} │ "
       f"{'':>5} {'':>5} {'':>6} {'2 mesi':>6}")


def line(lab, st, cov=None):
    if st is None:
        return f"   {lab:<50} │ {'—':>7}"
    c = "" if cov is None else f" ({cov * 100:.0f}% disc.)"
    return (f"   {(lab + c):<50} │ {st['n']:>7} │ {st['e2'] * 100:>5.0f}% {st['e5'] * 100:>5.0f}% {st['med'] * 100:>7.1f}% "
            f"{st['o15'] * 100:>5.0f}% {st['above'] * 100:>5.1f}% │ {st['t10'] * 100:>4.0f}% {st['t20'] * 100:>4.0f}% "
            f"{st['fail'] * 100:>5.1f}% {st['r42'] * 100:>5.1f}%")


def block(title, variants, stocks, legtot):
    print(f"\n ▸ {title}")
    print(HDR)
    res = {}
    for lab, fn in variants:
        ev = collect(stocks, fn)
        res[lab] = ev
    for g, gname in (("TREND", "titoli in trend"), ("FORTI", "altri S&P tra i 100 più forti")):
        for per in ("2006-18", "2019-26"):
            print(f"   ── {gname} · {per}")
            for lab, _ in variants:
                D = split(res[lab][g])[per]
                print(line(lab, stats(D)))
    return res


def detail(D, label):
    n = len(D)
    print(f"\n── {label} · {n} pallini ──")
    e = D["err"]
    print("  INGRESSO · dopo il pallino scende ancora (prima di risalire del 10%):")
    for lo, hi, lb in [(-0.02, 1, "entro −2%"), (-0.05, -0.02, "−2/−5%"), (-0.10, -0.05, "−5/−10%"),
                       (-0.15, -0.10, "−10/−15%"), (-9, -0.15, "oltre −15%")]:
        print(f"    {lb:>11} │ {((e >= lo) & (e < hi)).mean() * 100:>4.0f} su 100")
    q = (-e).quantile([0.5, 0.75, 0.9]) * 100
    print(f"    gradini medi: metà delle discese si ferma entro −{q[0.5]:.1f}% · 3 su 4 entro −{q[0.75]:.1f}% · "
          f"9 su 10 entro −{q[0.9]:.1f}%")
    print("  USCITA · dal prezzo del pallino:")
    for k, nm in zip(H_RET, ("2 settimane", "1 mese", "2 mesi")):
        r = D[f"r{k}"].dropna()
        print(f"    dopo {nm:<12} rendimento mediano {r.median() * 100:>5.1f}% · in positivo {(r > 0).mean() * 100:.0f}% · "
              f"1 su 4 oltre {r.quantile(0.75) * 100:.1f}% · 1 su 4 sotto {r.quantile(0.25) * 100:.1f}%")
    m = D["mg"].dropna()
    print(f"    massimo guadagno toccato entro 2 mesi: mediana {m.median() * 100:.1f}% · 1 su 4 oltre "
          f"{m.quantile(0.75) * 100:.1f}% · 1 su 10 oltre {m.quantile(0.9) * 100:.1f}%")
    print("    obiettivi: " + " · ".join(f"+{int(T * 100)}% {D[f't{int(T * 100)}'].notna().mean() * 100:.0f}%"
                                         f" ({D[f't{int(T * 100)}'].median():.0f}gg)" for T in TARGETS[:6]))
    b = D["back"]
    print(f"    torna al massimo da cui è partita la discesa entro 6 mesi: {b.notna().mean() * 100:.0f}% "
          f"(mediana {b.median():.0f} giorni)")
    went = D["under"].notna()
    print(f"  RISCHIO · va oltre −5% sotto l'ingresso {went.mean() * 100:.0f} volte su 100 · fallimenti "
          f"(oltre −20% e non torna entro 6 mesi) {D['fail'].mean() * 100:.1f} su 100")


def plan(stocks, fn):
    """Metà al pallino, metà con ordine più sotto. Seconda metà valida se eseguita entro 42 giorni."""
    rec = []
    for S in stocks:
        dt = fn(S) & S["mask"]
        ii = np.flatnonzero(dt)
        if not len(ii):
            continue
        c, l, sig, n = S["c"], S["l"], S["sig"], len(S["c"])
        past = []                                            # gradino 2: mediana delle discese PASSATE del titolo
        errs = S["o"]["err"]
        for i in ii:
            done = [p for p in past if p[0] + 126 <= i]
            g2 = np.median([-e for _, e in done]) if len(done) >= 5 else 0.07
            past.append((i, errs[i]))
            j1 = min(i + PLAN_H, n - 1)
            j2 = min(i + 63, n - 1)
            lows = l[i + 1: j1 + 1]
            row = {"grp": S["grp"], "year": S["year"][i], "r63_full": c[j2] / c[i] - 1}
            for nm, v, kind in DISCOUNTS:
                d = v * sig[i] if kind == "s" else (v if kind == "p" else g2)
                lvl = c[i] * (1 - d)
                hit = np.flatnonzero(lows <= lvl)
                row[nm + "_fill"] = len(hit) > 0
                row[nm + "_d"] = d
                # rendimento a 63 giorni sul capitale previsto (metà non eseguita = liquidità)
                r1 = c[j2] / c[i] - 1
                r2 = c[j2] / lvl - 1 if len(hit) else 0.0
                row[nm + "_r"] = 0.5 * r1 + 0.5 * r2
                row[nm + "_avg"] = (1 - d / 2) if len(hit) else 1.0
            rec.append(row)
    return pd.DataFrame(rec)


def print_plan(P):
    for per, m in (("2006-18", P["year"] < SPLIT), ("2019-26", P["year"] >= SPLIT)):
        Q = P[m]
        if Q.empty:
            continue
        print(f"\n   ── {per} · {len(Q)} pallini (rendimento a 3 mesi sul capitale previsto; tutto al pallino: "
              f"mediana {Q['r63_full'].median() * 100:.1f}% · media {Q['r63_full'].mean() * 100:.1f}%)")
        print(f"   {'seconda metà a':<14} │ {'sconto medio':>12} │ {'entra':>6} │ {'prezzo medio quando entra':>26} │ "
              f"{'rend. 3 mesi mediano':>20} {'medio':>7}")
        for nm, _, _ in DISCOUNTS:
            f = Q[nm + "_fill"]
            print(f"   {nm:<14} │ {Q[nm + '_d'].mean() * 100:>11.1f}% │ {f.mean() * 100:>5.0f}% │ "
                  f"{-(Q[nm + '_d'][f] / 2).mean() * 100:>25.1f}% │ {Q[nm + '_r'].median() * 100:>19.1f}% "
                  f"{Q[nm + '_r'].mean() * 100:>6.1f}%")


# ══════════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    data = load()
    px, sp = data["px"], data["sp"]
    rk = momentum_ranks(px, sp)
    disc = [t for t in DISCOVERY if t in px]
    others = [t for t in sp if t not in set(DISCOVERY) and t in px]
    if "--tech" in sys.argv:
        disc = [t for t in disc if t in TECH]
        others = [t for t in others if t in TECH]
        print(f"SOLO TECNOLOGICI: {len(disc)} in trend ({' '.join(disc)}) + {len(others)} altri")
    print(f"Preparo {len(disc)} titoli in trend + {len(others)} altri titoli S&P…")
    stocks = []
    for i, t in enumerate(disc + others, 1):
        S = prepare(t, px[t])
        if S is None:
            continue
        if t in disc:
            S["grp"], S["mask"] = "TREND", np.ones(len(S["c"]), bool)
        else:
            if t not in rk:
                continue
            r = rk[t].reindex(S["idx"]).values
            S["grp"], S["mask"] = "FORTI", r <= 100
        stocks.append(S)
        if i % 25 == 0:
            print(f"  {i}/{len(disc) + len(others)}", end="\r")
    print()
    W = 140
    p = DEF

    print("\n" + "═" * W)
    print("A · IL PALLINO NUOVO CONTRO GLI INGRESSI SENZA VOLUME  (stesse condizioni 1 e 2, primo segnale di ogni discesa)")
    print("    entro −2% / −5% = dopo l'ingresso il prezzo è sceso al massimo di tanto prima di risalire del 10%")
    print("═" * W)
    vA = [("PALLINO (F1 o F2 o F3)", lambda S: dots(S, **p)),
          ("senza volume: primo giorno vicino al fondo", lambda S: dots(S, **p, kind="prezzo")),
          ("senza volume: primo giorno verde vicino al fondo", lambda S: dots(S, **p, kind="verde"))]
    resA = block("Confronto", vA, stocks, None)

    print("\n" + "═" * W)
    print("B · QUALE FORMA DI ASSORBIMENTO FUNZIONA MEGLIO")
    print("═" * W)
    vB = [(f"solo {f}", (lambda S, f=f: dots(S, **dict(p, forms=f)))) for f in ("F1", "F2", "F3")] + \
         [("F1 o F2", lambda S: dots(S, **dict(p, forms="F1|F2"))), ("F1 o F3", lambda S: dots(S, **dict(p, forms="F1|F3"))),
          ("F1 o F2 o F3", lambda S: dots(S, **p))]
    block("Forme", vB, stocks, None)

    print("\n" + "═" * W)
    print("C · ROBUSTEZZA: le soglie spostate un po' (tutti i periodi e i titoli insieme)")
    print("    Se 'entro −5%' e 'fallimenti' restano simili, le soglie sono solide; se saltano, sono fragili")
    print("═" * W)
    print(HDR)
    grid = list(itertools.product([0.75, 1.0, 1.5], [1.0, 1.5, 2.0], [-0.3, -0.5, -0.8], [0.3, 0.5, 0.8]))
    rows = []
    for k, (pl, nr, br, rs) in enumerate(grid, 1):
        print(f"   {k}/{len(grid)}", end="\r")
        ev = collect(stocks, lambda S: dots(S, pl, nr, br, rs, "F1|F2|F3"))
        D = pd.concat([ev["TREND"], ev["FORTI"]])
        st = stats(D)
        if st:
            rows.append(dict(pull=pl, near=nr, bars=br, rise=rs, **st))
    R = pd.DataFrame(rows)
    R.to_csv("nxflow_pallino_tarature" + ("_tech" if "--tech" in sys.argv else "") + ".csv", index=False)
    print(" " * 20, end="\r")
    for col, nm in (("pull", "ritracciamento (× osc. mensile)"), ("near", "vicino al fondo (× mov. giornaliero)"),
                    ("bars", "soglia barrette"), ("rise", "risalita linea F1")):
        g = R.groupby(col)[["n", "e5", "med", "o15", "fail", "r42"]].mean()
        print(f"\n   {nm}:")
        for v, r in g.iterrows():
            print(f"     {v:>5} │ pallini {r['n']:>7.0f} │ entro −5% {r['e5'] * 100:>4.0f}% │ mediana scende {r['med'] * 100:>5.1f}% │ "
                  f"oltre −15% {r['o15'] * 100:>3.0f}% │ fallimenti {r['fail'] * 100:>4.1f}% │ rend. 2 mesi {r['r42'] * 100:>4.1f}%")
    print(f"\n   Su {len(R)} tarature: 'entro −5%' va da {R['e5'].min() * 100:.0f}% a {R['e5'].max() * 100:.0f}% · "
          f"fallimenti da {R['fail'].min() * 100:.1f}% a {R['fail'].max() * 100:.1f}%")
    best = R.sort_values("e5", ascending=False).head(5)
    print("   Le 5 più precise (attenzione: la migliore su tante prove è sempre un po' fortunata):")
    for _, r in best.iterrows():
        print(f"     ritr. {r['pull']} · vicino {r['near']} · barrette {r['bars']} · risalita {r['rise']} │ "
              f"{r['n']:.0f} pallini · entro −5% {r['e5'] * 100:.0f}% · fallimenti {r['fail'] * 100:.1f}%")

    print("\n" + "═" * W)
    print("D · PIANO A DUE METÀ: metà al pallino, metà con un ordine più sotto (valido 2 mesi)")
    print("    'mov.' = movimento giornaliero tipico del titolo (2 anni) · 'gradino 2' = discesa mediana passata del titolo")
    print("═" * W)
    P = plan(stocks, lambda S: dots(S, **p))
    for g, gname in (("TREND", "titoli in trend"), ("FORTI", "altri S&P tra i 100 più forti")):
        print(f"\n ▸ {gname}")
        print_plan(P[P["grp"] == g])

    print("\n" + "═" * W)
    print("E · DETTAGLIO DEL PALLINO NUOVO: ingresso, uscita, rischio")
    print("═" * W)
    ev = resA["PALLINO (F1 o F2 o F3)"]
    for g, gname in (("TREND", "titoli in trend"), ("FORTI", "altri S&P tra i 100 più forti")):
        for per, D in split(ev[g]).items():
            if len(D):
                detail(D, f"{gname} · {per}")
    print(f"\nFatto in {(time.time() - t0) / 60:.1f} minuti · tutte le tarature in nxflow_pallino_tarature.csv")


if __name__ == "__main__":
    main()
