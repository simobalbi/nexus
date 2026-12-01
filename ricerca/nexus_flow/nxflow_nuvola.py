"""
NEXUS Flow — TEST DELLA NUVOLA (quella attuale dell'indicatore, identica)
Domande:
  1. CALIBRAZIONE   le fasce dicono il vero? Dentro la fascia piena (50%) dovrebbe restare ~1 caso su 2,
                    entro la media (75%) ~3 su 4, entro tutta la nuvola (90%) ~9 su 10.
                    Confronta la nuvola del SINGOLO titolo (come ora) con una nuvola costruita su TUTTI i tech insieme.
  2. RESTRINGERLA   la profondità che resta dipende da quanto il titolo è GIÀ sceso, o dal mercato (S&P sopra/sotto
                    la media 200)? Se sì, la nuvola si può stringere in modo onesto.
  3. VANTAGGIO      comprare dentro la nuvola rende più che comprare al puntino? Ordini limite alle linee delle fasce,
                    validi per la durata della nuvola; se non eseguiti si compra alla fine (nessun trade perso) oppure
                    si rinuncia. Rendimento a 3 mesi dal puntino (stessa data di uscita per tutti).
Usa solo dati passati in ogni momento (nessun senno di poi). Delta stimato dalla candela.
Uso:  python3 nxflow_nuvola.py   (cartella NEXUS, venv attivo)
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_climax import episodes
from nxflow_spike import raw_osc
from nxflow_tech import SPLIT, TECH, load, prepare

warnings.filterwarnings("ignore")
ZMAX = 10           # orizzonte della nuvola (barre)
MINC = 15           # casi minimi per usare la storia del titolo
HOLD = 63           # uscita: 3 mesi dopo il puntino
PCTS = (50, 75, 90)
FALLBACK = {50: 1.2, 75: 2.0, 90: 3.0}


def bands(H, n_ok):
    """H: righe = casi conclusi, colonne = giorni 1..ZMAX (profondità in movimenti tipici). Come nell'indicatore."""
    out = {}
    for p in PCTS:
        dep = np.zeros(ZMAX + 1)
        for t in range(1, ZMAX + 1):
            d = np.percentile(H[:, t - 1], p, method="inverted_cdf") if n_ok else FALLBACK[p] * np.sqrt(t / ZMAX)
            dep[t] = max(d, dep[t - 1])
        out[p] = dep
    dEnd = max(out[90][ZMAX], 0.3)
    L = next((t for t in range(1, ZMAX + 1) if out[90][t] >= 0.95 * dEnd), ZMAX)
    return out, max(L, 3)


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    spx = px["^GSPC"]
    spx = spx[~spx.index.duplicated()].sort_index()["Close"].astype(float)
    spx_up = (spx > spx.rolling(200).mean())
    tickers = sorted(t for t in TECH if t in px)
    ev = []          # un record per puntino
    base = []        # rendimento a 3 mesi comprando in un giorno qualsiasi di ritracciamento (riferimento)
    print(f"Calcolo su {len(tickers)} titoli tecnologici…")
    for k, t in enumerate(tickers, 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index()
        S = prepare(t, d)
        if S is None:
            continue
        h, l, c, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Volume"))
        op = d["Open"].astype(float).values
        hv, lv, cv = h.values, l.values, c.values
        rng = (h - l).replace(0, np.nan)
        hist = (v * ((c - l) - (h - c)) / rng).fillna(0).rolling(21).sum().values
        osc = raw_osc(d).values
        osd = pd.Series(osc).rolling(50).std(ddof=0).values
        o1 = np.r_[np.nan, osc[:-1]]
        sig = S["sig"]
        with np.errstate(invalid="ignore"):
            pull = (S["dd"] >= sig * np.sqrt(21)) & ~np.isnan(sig)
            condA = (osc < 0) & (osc >= o1 - 0.1 * osd)
            condB = ((o1 < 0) & (osc > o1)) | (osc >= 0)
            absorb = pull & (hist < 0) & (condA | condB)
        dots = episodes(np.nan_to_num(absorb).astype(bool), pull, lv, sig)
        n = len(cv)
        up = spx_up.reindex(d.index).fillna(False).values
        valid = S["valid"]
        for i in np.flatnonzero(pull & valid):
            if i + HOLD < n:
                base.append(dict(year=S["year"][i], r=cv[i + HOLD] / cv[i] - 1))
        hist_rows = []   # (barra di conclusione, percorso)
        for i in np.flatnonzero(dots):
            if np.isnan(sig[i]) or sig[i] <= 0 or i + max(ZMAX, HOLD) >= n:
                continue
            path = np.maximum(1 - np.minimum.accumulate(lv[i + 1:i + ZMAX + 1]) / lv[i], 0) / sig[i]
            done = np.array([r for (cb, r) in hist_rows if cb <= i]) if hist_rows else np.zeros((0, ZMAX))
            hist_rows.append((i + ZMAX, path))
            if not valid[i]:
                continue
            ev.append(dict(t=t, i=i, date=d.index[i], year=S["year"][i], low=lv[i], close=cv[i], sig=sig[i],
                           path=path, own=done, ddM=S["dd"][i] / (sig[i] * np.sqrt(21)), mkt=bool(up[i]),
                           lows=lv[i + 1:i + ZMAX + 1], opens=op[i + 1:i + ZMAX + 1], closes=cv[i + 1:i + ZMAX + 1],
                           exitp=cv[i + HOLD], fullpath_min=np.min(lv[i + 1:i + HOLD + 1])))
        if k % 20 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    E = pd.DataFrame(ev).sort_values("date").reset_index(drop=True)
    print(f"Puntini: {len(E)}")

    # nuvola "tutti i tech": per ogni mese usa i casi conclusi prima dell'inizio del mese
    E["concl"] = E["date"] + pd.Timedelta(days=16)
    paths = np.vstack(E["path"].values)
    pool = {}
    for m in E["date"].dt.to_period("M").unique():
        start = m.start_time
        P = paths[(E["concl"] < start).values]
        pool[m] = P

    W = 150
    rows = []
    for j, r in E.iterrows():
        own = r["own"]
        bO, LO = bands(own, len(own) >= MINC)
        P = pool[r["date"].to_period("M")]
        bP, LP = bands(P, len(P) >= 100)
        rec = dict(year=r["year"], ownok=len(own) >= MINC, ddM=r["ddM"], mkt=r["mkt"])
        for nm, b, L in (("own", bO, LO), ("pool", bP, LP)):
            deepest = r["path"][L - 1]
            for p in PCTS:
                rec[f"{nm}_in{p}"] = deepest <= b[p][L]
                rec[f"{nm}_w{p}"] = b[p][L] * r["sig"]
            rec[f"{nm}_L"] = L
        rec["deep10"] = r["path"][ZMAX - 1]
        rec["sig"] = r["sig"]
        # strategie di ingresso (nuvola del titolo, come l'indicatore)
        R = lambda px_: r["exitp"] / px_ - 1
        rec["s_close"] = R(r["close"])
        for p in (50, 75):
            lim = r["low"] * (1 - bO[p][LO] * r["sig"])
            fill = np.nan
            for q in range(LO):
                if r["lows"][q] <= lim:
                    fill = min(lim, r["opens"][q])
                    break
            rec[f"f{p}"] = not np.isnan(fill)
            rec[f"s{p}_skip"] = R(fill) if not np.isnan(fill) else np.nan
            rec[f"s{p}_end"] = R(fill) if not np.isnan(fill) else R(r["closes"][LO - 1])
        rec["s_scale"] = (rec["s_close"] + rec["s50_end"] + rec["s75_end"]) / 3
        rows.append(rec)
    D = pd.DataFrame(rows)
    B = pd.DataFrame(base)

    for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
        X = D[f(D["year"])]
        print("\n" + "═" * W)
        print(f"1 · CALIBRAZIONE · {per} · {len(X)} puntini   (quota di casi il cui minimo è rimasto DENTRO la linea)")
        print("═" * W)
        for nm, lab in (("own", "nuvola del titolo (come ora)"), ("pool", "nuvola di tutti i tech")):
            Y = X if nm == "pool" else X[X["ownok"]]
            print(f"   {lab:<32} piena {Y[f'{nm}_in50'].mean() * 100:>3.0f}% (atteso 50) │ "
                  f"media {Y[f'{nm}_in75'].mean() * 100:>3.0f}% (75) │ tutta {Y[f'{nm}_in90'].mean() * 100:>3.0f}% (90) │ "
                  f"profondità tipica della nuvola {Y[f'{nm}_w90'].median() * 100:.1f}% · fascia piena {Y[f'{nm}_w50'].median() * 100:.1f}% │ n {len(Y)}")
        print(f"   (titoli senza abbastanza storia, nuvola standard: {(~X['ownok']).mean() * 100:.0f}% dei puntini)")

    print("\n" + "═" * W)
    print("2 · SI PUÒ STRINGERE? Discesa nei 10 giorni dopo il puntino (in % e in movimenti tipici), per gruppi")
    print("═" * W)
    D["ddB"] = pd.qcut(D["ddM"], 3, labels=["già sceso POCO", "già sceso MEDIO", "già sceso MOLTO"])
    for col, labs in (("ddB", None), ("mkt", {True: "S&P sopra media 200", False: "S&P sotto media 200"})):
        for g, Y in D.groupby(col):
            nm = labs[g] if labs else g
            dp = Y["deep10"] * Y["sig"] * 100
            print(f"   {nm:<22} n {len(Y):>5} │ mediana {dp.median():>4.1f}% │ 3 casi su 4 entro {dp.quantile(.75):>4.1f}% │ "
                  f"9 su 10 entro {dp.quantile(.9):>4.1f}% │ in movimenti tipici: mediana {Y['deep10'].median():.2f}, 90% {Y['deep10'].quantile(.9):.2f}")

    def s(x):
        x = x.dropna()
        return f"media {x.mean() * 100:>5.1f}% │ mediana {x.median() * 100:>5.1f}% │ peggior 10% {x.quantile(.1) * 100:>6.1f}% │ positivi {(x > 0).mean() * 100:>3.0f}%"
    for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
        X = D[f(D["year"])]
        Bx = B[f(B["year"])]
        print("\n" + "═" * W)
        print(f"3 · VANTAGGIO · {per} · rendimento dall'ingresso fino a 3 mesi dopo il puntino")
        print("═" * W)
        print(f"   {'riferimento: giorno qualsiasi in ritracciamento':<60} {s(Bx['r'])}")
        print(f"   {'compro alla chiusura del puntino':<60} {s(X['s_close'])}")
        for p, nm in ((50, "fascia piena"), (75, "fascia media")):
            print(f"   {f'limite al fondo {nm} · se non entra compro a fine nuvola':<60} {s(X[f's{p}_end'])}")
            print(f"   {f'limite al fondo {nm} · se non entra rinuncio':<60} {s(X[f's{p}_skip'])}   eseguiti {X[f'f{p}'].mean() * 100:.0f}%")
        print(f"   {'un terzo al puntino, un terzo a ogni linea':<60} {s(X['s_scale'])}")
    print("\nLEGGERE: 1) se 'piena/media/tutta' sono vicine a 50/75/90 la profondità è giusta; se sono più alte la nuvola")
    print("è troppo profonda (si può stringere), se più basse è troppo stretta.  2) se i gruppi hanno discese molto diverse,")
    print("la nuvola può adattarsi al contesto.  3) una strategia vale solo se batte 'compro al puntino' in ENTRAMBI i periodi;")
    print("attenzione a 'rinuncio': guadagna di più per trade ma perde proprio i casi che ripartono subito.")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
