"""
NEXUS Flow — PUNTINO ROSSO: si possono anticipare i crolli / i ritracciamenti lunghi?
Segnali provati (stesse barrette e stessa linea dell'indicatore, logica speculare all'arancione):
  ROSSO SPECULARE  titolo vicino ai massimi dei 3 mesi (entro mezza oscillazione mensile), barrette VERDI (si compra)
                   e la linea (a) nel verde che scende o resta ferma, oppure (b) passa dal verde verso zero / nel rosso:
                   si compra ma il prezzo sale MENO del previsto → i compratori vengono assorbiti (distribuzione)
  DIVERGENZA       nuovo massimo di chiusura dei 20 giorni, barrette verdi, ma la linea è almeno 1 sua deviazione sotto
                   il suo massimo degli ultimi 20 giorni (prezzo più alto, flusso più debole)
  ROSSO FORTE      speculare dell'assorbimento pieno: 2 giorni di linea in DISCESA, barrette verdi alte e in crescita,
                   prezzo che sale poco o niente
Riferimenti: un giorno qualsiasi vicino ai massimi · un giorno qualsiasi con nuovo massimo dei 20 giorni.
ESITI (nei 3 mesi dopo): discesa di almeno 1 / 2 oscillazioni mensili dalla chiusura del segnale (2 = crollo vero),
rendimento a 3 mesi, e quanto sale ancora prima di scendere. COPERTURA: dei veri massimi seguiti da un crollo,
quanti hanno avuto un puntino rosso nei 15 giorni prima (o fino a 3 dopo)?
Uso:  python3 nxflow_rosso.py   (cartella NEXUS, venv attivo)
"""

import time
import warnings

import numpy as np
import pandas as pd

from nxflow_spike import raw_osc
from nxflow_tech import SPLIT, TECH, load, prepare

warnings.filterwarnings("ignore")
HOLD = 63
REARM = 5


def episodes_hi(cond, zone, high, sig):
    """Come i puntini arancioni ma a specchio: un episodio = un puntino; nuovo puntino dopo 5 barre di pausa,
    un nuovo massimo nettamente più alto (2 movimenti), o una nuova fase vicino ai massimi."""
    out = np.zeros(len(cond), bool)
    armed, off, last = True, 0, np.nan
    for i in range(len(cond)):
        if not zone[i]:
            armed, last = True, np.nan
        if cond[i]:
            off = 0
            new = (not np.isnan(last)) and (not np.isnan(sig[i])) and high[i] > last * (1 + 2 * sig[i])
            if armed or new:
                out[i] = True
                armed, last = False, high[i]
        else:
            off += 1
            if off >= REARM:
                armed = True
    return out


def main():
    t0 = time.time()
    data = load()
    px = data["px"]
    tickers = sorted(t for t in TECH if t in px)
    rows, tops = [], []
    yrs = 0.0
    print(f"Calcolo su {len(tickers)} titoli tecnologici…")
    for k, t in enumerate(tickers, 1):
        d = px[t]
        d = d[~d.index.duplicated()].sort_index()
        S = prepare(t, d)
        if S is None:
            continue
        h, l, c, v = (d[x].astype(float) for x in ("High", "Low", "Close", "Volume"))
        hv, lv, cv = h.values, l.values, c.values
        rng = (h - l).replace(0, np.nan)
        histR = (v * ((c - l) - (h - c)) / rng).fillna(0).rolling(21).sum()
        hist = histR.values
        histN = (histR / histR.rolling(100).std()).values
        h1 = np.r_[np.nan, histN[:-1]]
        oscR = raw_osc(d)
        osc = oscR.values
        osdS = oscR.rolling(50).std(ddof=0)
        osd = osdS.values
        oN = oscR / osdS
        oscN = oN.values
        o1 = np.r_[np.nan, osc[:-1]]
        sig = S["sig"]
        oscM = sig * np.sqrt(21)
        n = len(cv)
        valid = S["valid"]
        sgS = pd.Series(sig, index=c.index)
        with np.errstate(invalid="ignore", divide="ignore"):
            near = (S["dd"] <= 0.5 * oscM) & ~np.isnan(sig)
            green = hist > 0
            condA = (osc > 0) & (osc <= o1 + 0.1 * osd)
            condB = ((o1 > 0) & (osc < o1)) | (osc <= 0)
            mirror = near & green & (condA | condB)
            newhi20 = (c >= c.shift(1).rolling(20).max()).values
            div = newhi20 & green & (oscN <= (oN.shift(1).rolling(20).max()).values - 1.0)
            dn = (oN < oN.shift(1))
            gS = pd.Series(hist > 0)
            dn2 = (dn & dn.shift(1, fill_value=False)).values & (gS & gS.shift(1, fill_value=False)).values
            pc2 = ((c / c.shift(2) - 1) / sgS).values
            strong = near & green & (histN > h1) & (histN >= 1.0) & dn2 & ((oN - oN.shift(2)).values <= -1.0) & \
                (pc2 >= -0.5) & (pc2 <= 1.5)
        zone_div = near | newhi20
        sigs = {"ROSSO SPECULARE": episodes_hi(np.nan_to_num(mirror).astype(bool), near, hv, sig),
                "DIVERGENZA": episodes_hi(np.nan_to_num(div).astype(bool), zone_div, hv, sig),
                "ROSSO FORTE": episodes_hi(np.nan_to_num(strong).astype(bool), near, hv, sig),
                "rif.: giorno qualsiasi vicino ai massimi": near,
                "rif.: giorno qualsiasi con nuovo max 20 gg": newhi20}
        yrs += valid.sum() / 252
        for nm, arr in sigs.items():
            for i in np.flatnonzero(arr & valid):
                if i + HOLD >= n or np.isnan(oscM[i]):
                    continue
                fl = lv[i + 1:i + HOLD + 1]
                dd = 1 - fl.min() / cv[i]
                jmin = int(np.argmin(fl))
                rows.append(dict(kind=nm, t=t, i=i, year=S["year"][i], dd1=float(dd >= oscM[i]), dd2=float(dd >= 2 * oscM[i]),
                                 r63=cv[i + HOLD] / cv[i] - 1, up_first=hv[i + 1:i + 2 + jmin].max() / cv[i] - 1))
        # veri massimi seguiti da un crollo: massimo dei 3 mesi dopo cui il prezzo scende ≥ 2 oscillazioni mensili
        hi63 = S["hi"]
        cand = np.flatnonzero((hv >= hi63) & valid)
        last_top = -999
        for j in cand:
            if j + HOLD >= n or j - last_top < 21 or np.isnan(oscM[j]):
                continue
            fut = hv[j + 1:j + 22]
            if len(fut) and fut.max() > hv[j]:          # non è il massimo: entro 1 mese fa un massimo più alto
                continue
            if 1 - lv[j + 1:j + HOLD + 1].min() / hv[j] >= 2 * oscM[j]:
                tops.append(dict(t=t, j=j, year=S["year"][j]))
                last_top = j
        if k % 20 == 0:
            print(f"  {k}/{len(tickers)}", end="\r")
    print()
    D = pd.DataFrame(rows)
    T = pd.DataFrame(tops)
    W = 150
    order = ["ROSSO SPECULARE", "DIVERGENZA", "ROSSO FORTE", "rif.: giorno qualsiasi vicino ai massimi",
             "rif.: giorno qualsiasi con nuovo max 20 gg"]
    pos = {nm: {t: np.array(sorted(g["i"])) for t, g in D[D["kind"] == nm].groupby("t")} for nm in order[:3]}
    for per, f in (("2006-18", lambda y: y < SPLIT), ("2019-26", lambda y: y >= SPLIT)):
        X = D[f(D["year"])]
        Tx = T[f(T["year"])]
        print("\n" + "═" * W)
        print(f"{per} · nei 3 mesi dopo il segnale   (veri massimi seguiti da crollo: {len(Tx)})")
        print("═" * W)
        for nm in order:
            Y = X[X["kind"] == nm]
            if len(Y) == 0:
                continue
            cov = ""
            if nm in pos:
                hit = 0
                for _, r in Tx.iterrows():
                    a = pos[nm].get(r["t"])
                    if a is not None and len(a) and ((a >= r["j"] - 15) & (a <= r["j"] + 3)).any():
                        hit += 1
                cov = f"│ crolli anticipati {hit / max(len(Tx), 1) * 100:>3.0f}%"
                freq = f"{len(D[D['kind'] == nm]) / max(yrs, 1):>4.1f}/anno"
            else:
                freq = "         "
            print(f"   {nm:<44} {freq} n {len(Y):>6} │ scende ≥1 osc. {Y['dd1'].mean() * 100:>3.0f}% │ CROLLO ≥2 osc. "
                  f"{Y['dd2'].mean() * 100:>3.0f}% │ rend.3m med. {Y['r63'].median() * 100:>5.1f}% │ "
                  f"prima sale ancora {Y['up_first'].median() * 100:>4.1f}% {cov}")
    print("\nLEGGERE: un puntino rosso serve se 'CROLLO' è nettamente più alto e 'rend.3m' più basso dei due riferimenti,")
    print("in ENTRAMBI i periodi. 'crolli anticipati' = quanti dei veri crolli aveva segnalato. 'prima sale ancora' = quanto")
    print("costa uscire al segnale (il titolo spesso sale ancora prima di scendere).")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
