"""
NEXUS Flow — IL PERCORSO PIÙ PROBABILE (non una linea dritta) e la prova se ha mai funzionato
=========================================================================================
Domanda: da oggi ai prossimi 12 mesi, che FORMA ha il percorso più probabile? (prima i minimi e poi su, o subito su,
ritracciamenti…). Quattro modi di disegnarlo, tutti costruiti SOLO con il passato:

  0  LINEA DRITTA      crescita media storica, nessuna forma (è il riferimento da battere)
  1  STAGIONALITÀ      media dei percorsi partiti nello stesso giorno dell'anno, in tutti gli anni
  2  CICLO ELETTORALE  come la 1 ma solo negli anni con la stessa posizione nel ciclo presidenziale USA
                       (oggi: anno delle elezioni di metà mandato → percorso fino all'anno pre-elettorale)
  3  ANALOGHI          i 40 giorni del passato più SIMILI a oggi (drawdown, trend, volatilità, distanza dalla media
                       a 200, e — dal 2000 — VIX, tassi a 10 anni, petrolio, dollaro) e cosa ha fatto il mercato dopo
  4  INSIEME           media di 1, 2 e 3

LA PROVA ("a occhi chiusi"): ogni mese dal 1960 (dal 2003 per gli analoghi macro) ogni modello disegna il percorso dei
12 mesi successivi usando SOLO i dati disponibili fino a quel giorno; poi si confronta con il percorso vero.
  · ABILITÀ    di quanto il modello sbaglia MENO della linea dritta (0% = uguale, positivo = meglio)
  · QUOTA      quanto della forma prevista si è poi realizzata (1 = tutta, 0 = niente, negativa = al contrario)
  · MESI GIUSTI  quante volte ha azzeccato se un mese sarebbe salito o sceso (la linea dritta dice sempre "sale")
  · PRIMA GIÙ   quante volte ha azzeccato se il minimo dei 12 mesi sarebbe venuto prima del massimo
I risultati sono divisi in tre epoche: una forma che funziona davvero deve funzionare in tutte e tre.

Uscite: tabella nel terminale + svolta_cache/percorso_oggi.png (grafico del percorso di oggi per ogni modello).
La prima volta scarica i dati (serve internet), poi li riusa.
Uso:  python3 nxflow_percorso.py            → S&P 500 (storia dal 1928) e Nasdaq 100
      python3 nxflow_percorso.py ^NDX       → un solo indice
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

CACHE = "svolta_cache"
H = 252
K_AN = 40
TICK = ["^GSPC", "^NDX", "^IXIC", "^VIX", "^TNX", "CL=F", "DX-Y.NYB"]


# ─────────────────────────────────────────── dati
def load():
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "percorso_dati.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    import yfinance as yf
    out = {}
    for t in TICK:
        print(f"scarico {t}…")
        d = yf.download(t, start="1927-01-01", auto_adjust=True, progress=False)
        if d is None or d.empty:
            continue
        c = d["Close"]
        if isinstance(c, pd.DataFrame):
            c = c.iloc[:, 0]
        out[t] = c.dropna()
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    return out


def features(px, macro):
    """Stato del mercato a ogni giorno (solo dati fino a quel giorno)."""
    lp = np.log(px)
    r = lp.diff()
    f = pd.DataFrame(index=px.index)
    f["dd52"] = px / px.rolling(252).max() - 1                       # distanza dal massimo di 1 anno
    f["r21"] = lp - lp.shift(21)                                     # ultimo mese
    f["r63"] = lp - lp.shift(63)                                     # ultimi 3 mesi
    f["r252"] = lp - lp.shift(252)                                   # ultimo anno
    f["d200"] = px / px.rolling(200).mean() - 1                      # distanza dalla media a 200
    f["volr"] = np.log(r.rolling(21).std() / r.rolling(252).std())   # volatilità ora vs normale
    base = list(f.columns)
    if macro:
        idx = px.index
        def al(t):
            return macro[t].reindex(idx).ffill() if t in macro else pd.Series(np.nan, index=idx)
        vix, tnx, oil, dxy = al("^VIX"), al("^TNX"), al("CL=F"), al("DX-Y.NYB")
        f["vix"] = np.log(vix)
        f["tnx63"] = tnx - tnx.shift(63)                             # variazione dei tassi a 10 anni (punti)
        f["oil63"] = np.log(oil.where(oil > 0)) - np.log(oil.where(oil > 0).shift(63))
        f["dxy63"] = np.log(dxy) - np.log(dxy.shift(63))
    return f, base


def fwd_paths(lp):
    """F[i, h-1] = log(P[i+h]/P[i]) per h = 1..H (nan oltre la fine)."""
    n = len(lp)
    a = lp.values
    F = np.full((n, H), np.nan)
    for h in range(1, H + 1):
        F[: n - h, h - 1] = a[h:] - a[: n - h]
    return F


# ─────────────────────────────────────────── modelli
def cal_starts(dates, t_date, cycle):
    """Indici di partenza: primo giorno di borsa ≥ stesso giorno/mese, in ogni anno passato (finestra già chiusa)."""
    out = []
    for y in range(dates[0].year, t_date.year):
        if cycle and (y % 4) != (t_date.year % 4):
            continue
        try:
            d0 = pd.Timestamp(year=y, month=t_date.month, day=min(t_date.day, 28))
        except ValueError:
            continue
        i = dates.searchsorted(d0)
        if i < len(dates) and (dates[i] - d0).days <= 7:
            out.append(i)
    return out


def predict(i, F, dates, Z, fcols, mu, drop_before=None):
    """Percorsi previsti (log) dal giorno i per i modelli 0-4, usando solo finestre chiuse prima di i."""
    lim = i - H                      # una finestra che parte in j è nota al giorno i solo se j + H <= i
    hh = np.arange(1, H + 1)
    out = {"0 linea dritta": mu * hh}
    for name, cyc in (("1 stagionalità", False), ("2 ciclo elettorale", True)):
        st = [j for j in cal_starts(dates, dates[i], cyc) if j <= lim]
        if len(st) >= (5 if cyc else 15):
            out[name] = np.nanmean(F[st], axis=0)
    # analoghi
    z0 = Z[i]
    if not np.isnan(z0).any():
        cand = np.arange(0, lim + 1)
        if drop_before is not None:
            cand = cand[cand >= drop_before]
        if len(cand) > 500:
            Zc = Z[cand]
            ok = ~np.isnan(Zc).any(axis=1) & ~np.isnan(F[cand, -1])
            cand, Zc = cand[ok], Zc[ok]
            d = np.sqrt(((Zc - z0) ** 2).sum(axis=1))
            order = np.argsort(d)
            pick = []
            for j in cand[order]:
                if all(abs(j - k) >= 21 for k in pick):   # analoghi distinti (almeno un mese di distanza)
                    pick.append(j)
                if len(pick) >= K_AN:
                    break
            if len(pick) >= 20:
                out["3 analoghi"] = np.nanmean(F[pick], axis=0)
                out["_analoghi_date"] = [dates[j] for j in pick]
    parts = [out[k] for k in ("1 stagionalità", "2 ciclo elettorale", "3 analoghi") if k in out]
    if len(parts) == 3:
        out["4 insieme"] = np.mean(parts, axis=0)
    return out


def zscore(f, cols, i_end):
    """Standardizza le caratteristiche con media/deviazione calcolate su tutto lo storico (scala, non direzione:
    l'effetto di sbirciare il futuro è trascurabile)."""
    x = f[cols]
    return ((x - x.mean()) / x.std()).values


# ─────────────────────────────────────────── prova
def evaluate(name, px, macro, use_macro, start_year):
    lp = np.log(px)
    dates = px.index
    F = fwd_paths(lp)
    f, base = features(px, macro if use_macro else None)
    cols = list(f.columns) if use_macro else base
    Z = zscore(f, cols, len(f))
    r = lp.diff().values
    tests = [i for i in range(300, len(px) - H, 21) if dates[i].year >= start_year]
    models = ["0 linea dritta", "1 stagionalità", "2 ciclo elettorale", "3 analoghi", "4 insieme"]
    rec = {m: [] for m in models}
    for i in tests:
        mu = np.nanmean(r[1: i - H + 1]) if i - H > 250 else np.nanmean(r[1:i])
        P = predict(i, F, dates, Z, cols, mu, drop_before=None)
        act = F[i]
        if np.isnan(act).any() or not all(m in P for m in models):
            continue
        for m in models:
            rec[m].append((dates[i], P[m], act, P["0 linea dritta"]))

    eras = [(start_year, 1989), (1990, 2007), (2008, 2030)]
    print(f"\n{'═' * 108}\n{name} · prova a occhi chiusi · {len(rec['0 linea dritta'])} partenze mensili dal {start_year}"
          f" · caratteristiche analoghi: {', '.join(cols)}\n{'═' * 108}")
    hdr = f"{'modello':<20}{'epoca':<12}{'n':>5}{'ABILITÀ':>10}{'QUOTA 1m':>10}{'QUOTA 3m':>10}{'QUOTA 6m':>10}{'QUOTA 12m':>10}{'MESI GIUSTI':>13}{'PRIMA GIÙ':>11}"
    print(hdr)
    summary = {}
    for m in models:
        for a, b in eras + [(start_year, 2030)]:
            rows = [x for x in rec[m] if a <= x[0].year <= b]
            if len(rows) < 24:
                continue
            pred = np.array([x[1] for x in rows])
            act = np.array([x[2] for x in rows])
            base_ = np.array([x[3] for x in rows])
            mse_m = np.mean((pred - act) ** 2)
            mse_b = np.mean((base_ - act) ** 2)
            skill = 1 - mse_m / mse_b
            quota = []
            for h in (21, 63, 126, 252):
                pd_ = pred[:, h - 1] - base_[:, h - 1]
                ad_ = act[:, h - 1] - base_[:, h - 1]
                quota.append(np.sum(pd_ * ad_) / np.sum(pd_ ** 2) if m != "0 linea dritta" and np.sum(pd_ ** 2) > 0 else np.nan)
            # mesi giusti: segno di ciascuno dei 12 mesi
            ix = np.arange(21, 253, 21) - 1
            pm = np.diff(np.concatenate([np.zeros((len(pred), 1)), pred[:, ix]], axis=1), axis=1)
            am = np.diff(np.concatenate([np.zeros((len(act), 1)), act[:, ix]], axis=1), axis=1)
            hit = np.mean(np.sign(pm) == np.sign(am))
            # prima giù: il minimo viene prima del massimo?
            pf = np.argmin(pred, axis=1) < np.argmax(pred, axis=1)
            af = np.argmin(act, axis=1) < np.argmax(act, axis=1)
            first = np.mean(pf == af)
            lab = "TUTTE" if (a, b) == (start_year, 2030) else f"{a}-{min(b, 2025)}"
            q = "".join(f"{v:>10.2f}" if not np.isnan(v) else f"{'—':>10}" for v in quota)
            print(f"{m:<20}{lab:<12}{len(rows):>5}{skill * 100:>9.1f}%{q}{hit * 100:>12.0f}%{first * 100:>10.0f}%")
            if lab == "TUTTE":
                summary[m] = dict(skill=skill, quota=quota, hit=hit, first=first, base_first=np.mean(af))
        print()
    bf = summary.get("0 linea dritta", {}).get("base_first", np.nan)
    print(f"Riferimenti: nella realtà il minimo è venuto prima del massimo nel {bf * 100:.0f}% dei casi. "
          f"La linea dritta dice sempre 'sale', quindi i suoi MESI GIUSTI = quota di mesi in salita.")
    print("Come leggere: ABILITÀ e QUOTA devono essere positive in TUTTE le epoche; ABILITÀ di 1-3% è già tanto "
          "(sui 12 mesi quasi tutto è rumore). QUOTA 0,3 = si realizza circa un terzo della forma disegnata.")
    return summary


# ─────────────────────────────────────────── oggi
def today(name, px, macro, use_macro, ax=None):
    lp = np.log(px)
    dates = px.index
    F = fwd_paths(lp)
    f, base = features(px, macro if use_macro else None)
    cols = list(f.columns) if use_macro else base
    Z = zscore(f, cols, len(f))
    i = len(px) - 1
    r = lp.diff().values
    mu = np.nanmean(r[1: i - H + 1])
    P = predict(i, F, dates, Z, cols, mu)
    S = px.iloc[-1]
    print(f"\n{name} · OGGI {dates[i].date()} · prezzo {S:,.1f}")
    st = f.iloc[-1]
    print("  stato: " + " · ".join(f"{c} {st[c]:+.3f}" for c in cols))
    if "_analoghi_date" in P:
        ds = sorted(P["_analoghi_date"])
        print("  analoghi più simili (anni): " + ", ".join(str(d.year) for d in ds))
    for m in ("0 linea dritta", "1 stagionalità", "2 ciclo elettorale", "3 analoghi", "4 insieme"):
        if m not in P:
            continue
        p = P[m]
        jmin, jmax = int(np.argmin(p)), int(np.argmax(p))
        pts = " · ".join(f"{lab} {np.expm1(p[h - 1]) * 100:+.1f}%" for lab, h in (("1m", 21), ("3m", 63), ("6m", 126), ("12m", 252)))
        print(f"  {m:<20} {pts}   minimo {np.expm1(p[jmin]) * 100:+.1f}% al giorno {jmin + 1} · massimo {np.expm1(p[jmax]) * 100:+.1f}% al giorno {jmax + 1}")
    if ax is not None:
        hist = px.iloc[-252:]
        x0 = np.arange(-len(hist) + 1, 1)
        ax.plot(x0, hist.values, color="#9598A1", lw=1.2, label="ultimi 12 mesi")
        col = {"0 linea dritta": "#5D606B", "1 stagionalità": "#4C9BE8", "2 ciclo elettorale": "#B39DDB", "3 analoghi": "#26A69A", "4 insieme": "#F23645"}
        for m, c in col.items():
            if m in P:
                ax.plot(np.arange(1, H + 1), S * np.exp(P[m]), color=c, lw=2.4 if m.startswith("4") else 1.3, label=m)
        ax.axvline(0, color="#363A45", lw=1)
        ax.set_title(f"{name} · percorso più probabile da {dates[i].date()} (ogni modello)", color="#D1D4DC", fontsize=11)
        ax.legend(facecolor="#1E222D", edgecolor="#363A45", labelcolor="#D1D4DC", fontsize=8)
        ax.set_facecolor("#131722")
        ax.tick_params(colors="#787B86")
        ax.grid(color="#2A2E39", lw=0.5)
    return P


def main():
    data = load()
    which = sys.argv[1:] or ["^GSPC", "^NDX"]
    res = {}
    for t in which:
        if t not in data:
            print(f"{t}: dati non disponibili")
            continue
        px = data[t]
        px = px[px > 0]
        nm = {"^GSPC": "S&P 500", "^NDX": "NASDAQ 100", "^IXIC": "NASDAQ COMPOSITE"}.get(t, t)
        res[(t, "prezzo")] = evaluate(nm + " · analoghi solo prezzo", px, data, False, 1960 if px.index[0].year < 1950 else px.index[0].year + 6)
        res[(t, "macro")] = evaluate(nm + " · analoghi con VIX/tassi/petrolio/dollaro", px[px.index >= "2000-01-01"], data, True, 2005)
        # CONTROLLO: stessi rendimenti giornalieri rimescolati a caso (stagionalità, cicli e analoghi distrutti).
        # Mostra quanto "sembra funzionare" il puro caso: i numeri veri devono stare chiaramente sopra questi.
        rr = np.log(px).diff().dropna().values.copy()
        np.random.default_rng(7).shuffle(rr)
        pxs = pd.Series(float(px.iloc[0]) * np.exp(np.concatenate([[0.0], np.cumsum(rr)])), index=px.index)
        evaluate(nm + " · CONTROLLO (giorni rimescolati a caso)", pxs, data, False, 1960 if px.index[0].year < 1950 else px.index[0].year + 6)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(len(which), 1, figsize=(13, 5.2 * len(which)), facecolor="#131722")
        axs = np.atleast_1d(axs)
        for ax, t in zip(axs, which):
            if t in data:
                px = data[t][data[t] > 0]
                nm = {"^GSPC": "S&P 500", "^NDX": "NASDAQ 100"}.get(t, t)
                today(nm, px, data, False, ax)
                today(nm + " (analoghi macro)", px[px.index >= "2000-01-01"], data, True, None)
        fig.tight_layout()
        out = os.path.join(CACHE, "percorso_oggi.png")
        fig.savefig(out, dpi=140, facecolor=fig.get_facecolor())
        print(f"\ngrafico: {out}")
    except Exception as e:
        print(f"grafico non creato: {e}")


if __name__ == "__main__":
    main()
