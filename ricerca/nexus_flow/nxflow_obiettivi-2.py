"""
NEXUS Flow — FINE PANICO: dove mettere l'obiettivo? (la "campana" dei guadagni)
=============================================================================
Per ogni triangolo FINE PANICO (stessa regola dell'indicatore: panico di mercato negli ultimi 10 gg + VIX −10% dal picco di
5 gg + chiusura sopra il massimo di ieri, uno per discesa, si riarma dopo un nuovo minimo nettamente più basso) su titoli
tipo NEXUS (momentum top 30%, trend regolare e sano prima del calo), entrata alla chiusura:
  1) CAMPANA: guadagno massimo raggiunto (massimo della giornata) nei 6 mesi dopo, ogni 1%
  2) CURVA DEGLI OBIETTIVI da +1% a +40%: % di volte preso, giorni, guadagno medio per operazione e PER MESE
     (se l'obiettivo non arriva si esce alla chiusura dopo 6 mesi) · senza stop / stop −10% / stop −15%
     (se nello stesso giorno si toccano obiettivo e stop, si conta lo STOP: prudente)
  3) gli stessi obiettivi in MOVIMENTI MENSILI del titolo (0,5 … 4) → vale per titoli calmi e nervosi
  4) CONFRONTO: lo stesso per un giorno QUALSIASI di ritracciamento degli stessi titoli (il merito vero del triangolo)
Universi: S&P 500 (svolta_cache) + S&P 400 ed Europa se hai già lanciato nxflow_allarga2.py.
Salva anche il grafico: svolta_cache/finepanico_obiettivi.png
Uso:  python3 nxflow_obiettivi.py   (cartella NEXUS, venv attivo) · qualche minuto
"""

import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_spike import raw_osc
from nxflow_tech import load

warnings.filterwarnings("ignore")
VOL_LEN = 504
H = 126                                   # 6 mesi
TGT = np.arange(1, 41) / 100.0            # +1% … +40%
KV = np.arange(0.5, 4.01, 0.25)           # movimenti mensili
STOPS = (None, 0.10, 0.15)
PERIODS = (("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))


def paths_for(px, mkt, label, rng):
    tick = sorted(t for t in px if not t.startswith("^"))
    M = px[mkt][~px[mkt].index.duplicated()].sort_index()
    idx = M.index
    N = len(idx)
    spx = M["Close"].astype(float)
    spr = spx.pct_change()
    vix = px["^VIX"][~px["^VIX"].index.duplicated()].sort_index()["Close"].astype(float).reindex(idx).ffill()
    vixPct = vix.rolling(252).rank(pct=True)
    vixOff5 = (vix / vix.rolling(5).max()).values
    spxDD = (1 - spx / spx.rolling(63).max())
    spx10 = spx / spx.shift(10) - 1
    closes = pd.DataFrame({t: px[t][~px[t].index.duplicated()].sort_index()["Close"].astype(float).reindex(idx) for t in tick})
    r_mom = (closes.shift(21) / closes.shift(252) - 1).rank(axis=1, pct=True)
    out = {"sig": [], "base": []}
    for k, t in enumerate(tick, 1):
        d = px[t][~px[t].index.duplicated()].sort_index().reindex(idx)
        if d["Close"].notna().sum() < VOL_LEN + 400:
            continue
        first = d["Close"].first_valid_index()
        d = d.copy()
        d.loc[first:] = d.loc[first:].ffill()          # giorni senza prezzo (festività locali, sospensioni): ultimo prezzo noto
        o, h, l, c, v = (d[x].astype(float) for x in ("Open", "High", "Low", "Close", "Volume"))
        r = c.pct_change()
        sig = r.rolling(VOL_LEN, min_periods=VOL_LEN).std()
        oscM = sig * np.sqrt(21)
        hi63 = h.rolling(63).max()
        pull = ((1 - c / hi63) >= oscM).values
        beta = r.rolling(252).cov(spr) / spr.rolling(252).var()
        r10 = c / c.shift(10) - 1
        msh = (beta * spx10 / r10).where(r10 < 0)
        atrR = (h - l).rolling(5).mean() / (h - l).rolling(50).mean()
        v50 = v.rolling(50).mean()
        dna = ((msh >= 0.31).astype(int) + (vixPct >= 0.869).astype(int) + (atrR >= 1.15).astype(int)
               + (v / v50 >= 0.961).astype(int) + (spxDD >= 0.025).astype(int) + (v.rolling(5).max() / v50 >= 1.31).astype(int))
        panRec = (dna >= 4).astype(int).rolling(10).max().fillna(0).values.astype(bool)
        cond = pull & panRec & (vixOff5 <= 0.90) & (c > h.shift(1)).values
        sma200 = c.rolling(200).mean()
        tr_r = np.log(c).rolling(126).corr(pd.Series(np.arange(N, dtype=float), index=idx)).shift(63).values
        healthy63 = ((c.shift(63) > sma200.shift(63)) & (sma200.shift(63) > sma200.shift(84))).fillna(False).values
        univ = (np.nan_to_num(r_mom[t].values) >= 0.7) & (np.nan_to_num(tr_r, nan=-1) >= 0.7) & healthy63
        cv, hv, lv, sg = c.values, h.values, l.values, sig.values
        # stessa logica dell'indicatore: uno per discesa, riarmo dopo un minimo nettamente più basso
        fire = np.zeros(N, bool)
        armed, fLow = True, np.nan
        for i in range(N):
            if not pull[i]:
                armed, fLow = True, np.nan
            if cond[i] and (armed or (not np.isnan(fLow) and not np.isnan(sg[i]) and lv[i] < fLow * (1 - 2 * sg[i]))):
                fire[i] = True
                armed, fLow = False, lv[i]
        ok = ~np.isnan(sg) & (np.arange(N) + H < N) & univ
        for kind, mask in (("sig", fire & ok), ("base", pull & ok)):
            ii = np.flatnonzero(mask)
            if kind == "base" and len(ii) > 40:
                ii = np.sort(rng.choice(ii, size=max(1, len(ii) // 10), replace=False))   # campione 1 su 10
            for i in ii:
                e = cv[i]
                if np.isnan(e) or np.isnan(cv[i + H]) or np.isnan(hv[i + 1:i + H + 1]).any() or np.isnan(lv[i + 1:i + H + 1]).any():
                    continue
                out[kind].append((label, idx.year[i], oscM.values[i],
                                  hv[i + 1:i + H + 1] / e - 1, lv[i + 1:i + H + 1] / e - 1, cv[i + H] / e - 1))
        if k % 100 == 0:
            print(f"  {label}: {k}/{len(tick)}", end="\r")
    print()
    return out


def evaluate(rows, targets, stop, volUnits=False):
    """per ogni obiettivo: % preso, giorni medi, guadagno medio, % in guadagno, guadagno al mese"""
    Hh = np.array([r[3] for r in rows])
    Ll = np.array([r[4] for r in rows])
    fin = np.array([r[5] for r in rows])
    om = np.array([r[2] for r in rows])
    res = []
    for T in targets:
        tg = (T * om) if volUnits else np.full(len(rows), T)
        hitT = Hh >= tg[:, None]
        dT = np.where(hitT.any(axis=1), hitT.argmax(axis=1), H)
        if stop is not None:
            hitS = Ll <= -stop
            dS = np.where(hitS.any(axis=1), hitS.argmax(axis=1), H)
        else:
            dS = np.full(len(rows), H)
        stopFirst = (dS <= dT) & (dS < H)
        tgtFirst = (dT < dS) & (dT < H)
        ret = np.where(tgtFirst, tg, np.where(stopFirst, -(stop or 0), fin))
        days = np.where(tgtFirst, dT + 1, np.where(stopFirst, dS + 1, H))
        res.append((T, tgtFirst.mean(), np.median(days[tgtFirst]) if tgtFirst.any() else np.nan, ret.mean(),
                    (ret > 0).mean(), ret.mean() / days.mean() * 21, np.percentile(ret, 10)))
    return pd.DataFrame(res, columns=["T", "preso", "giorni", "medio", "in_guad", "al_mese", "p10"])


def main():
    t0 = time.time()
    rng = np.random.default_rng(5)
    allS, allB = [], []
    data = load()
    o = paths_for(data["px"], "^GSPC", "S&P 500", rng)
    allS += o["sig"]
    allB += o["base"]
    for name, mkts in (("sp400", ("^GSPC",)), ("europa", ("^STOXX", "^STOXX50E"))):
        p = os.path.join("svolta_cache", f"allarga_{name}.pkl")
        if os.path.exists(p):
            with open(p, "rb") as fh:
                px = pickle.load(fh)
            mkt = next((m for m in mkts if m in px and len(px[m]) > 3000), mkts[-1])
            lab = "S&P 400" if name == "sp400" else "Europa"
            o = paths_for({t: v for t, v in px.items() if (not t.startswith("^")) or t in (mkt, "^VIX")}, mkt, lab, rng)
            allS += o["sig"]
            allB += o["base"]
    print(f"\nTriangoli fine panico: {len(allS):,} · giorni qualsiasi di ritracciamento (campione): {len(allB):,}")
    W = 150

    # ── 1 · campana ──
    mfe = np.array([np.nanmax(r[3]) for r in allS])
    mfeB = np.array([np.nanmax(r[3]) for r in allB])
    mae = np.array([np.nanmin(r[4][:max(1, int(np.nanargmax(r[3])) + 1)]) for r in allS])
    print("\n" + "═" * W)
    print("1 · LA CAMPANA: guadagno MASSIMO raggiunto nei 6 mesi dopo il triangolo (massimi della giornata) · % dei casi per fascia")
    print("═" * W)
    edges = [-1, 0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30, 0.40, 0.60, 10]
    print(f"   {'massimo raggiunto':<18}{'triangolo':>11}{'a caso':>10}   istogramma (triangolo)")
    for a, b in zip(edges[:-1], edges[1:]):
        pa = ((mfe > a) & (mfe <= b)).mean() * 100
        pb = ((mfeB > a) & (mfeB <= b)).mean() * 100
        lab = "mai sopra l'entrata" if a < 0 else (f"oltre +{a * 100:.0f}%" if b > 5 else f"+{a * 100:.0f}% … +{b * 100:.0f}%")
        print(f"   {lab:<18}{pa:>10.1f}%{pb:>9.1f}%   " + "█" * int(round(pa)))
    print(f"   mediana: triangolo +{np.median(mfe) * 100:.1f}% · a caso +{np.median(mfeB) * 100:.1f}%")
    print(f"   discesa massima PRIMA del picco (caso tipico): {np.median(mae) * 100:.1f}% · 10% peggiori oltre {np.percentile(mae, 10) * 100:.1f}%")

    # ── 2 · curva degli obiettivi ──
    def show(rows, rowsB, title, targets, vol):
        print("\n" + "═" * W)
        print(title)
        print("═" * W)
        for stop in STOPS:
            st = "SENZA STOP" if stop is None else f"STOP −{stop * 100:.0f}%"
            R = evaluate(rows, targets, stop, vol)
            RB = evaluate(rowsB, targets, stop, vol)
            bestT = R.loc[R["medio"].idxmax()]
            Rm = R[R["T"] >= (1.0 if vol else 0.05)]
            bestM = Rm.loc[Rm["al_mese"].idxmax()]
            unit = (lambda x: f"{x:.2f} mov.") if vol else (lambda x: f"+{x * 100:.0f}%")
            print(f"\n   {st} · migliore PER OPERAZIONE: obiettivo {unit(bestT['T'])} → {bestT['medio'] * 100:+.1f}% medio (preso {bestT['preso'] * 100:.0f}%)"
                  f" · migliore AL MESE (obiettivi da {unit(1.0 if vol else 0.05)} in su): {unit(bestM['T'])} → {bestM['al_mese'] * 100:+.2f}%/mese")
            print(f"   {'obiettivo':>10}{'preso':>8}{'giorni':>8}{'medio':>9}{'in guad.':>10}{'AL MESE':>9}{'peggior10%':>12} │{'a caso: preso':>14}{'medio':>8}{'AL MESE':>9}")
            for (_, a), (_, b) in zip(R.iterrows(), RB.iterrows()):
                Tl = f"{a['T']:.2f}" if vol else f"+{a['T'] * 100:.0f}%"
                if vol or int(round(a['T'] * 100)) in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 25, 30, 40):
                    print(f"   {Tl:>10}{a['preso'] * 100:>7.0f}%{a['giorni']:>8.0f}{a['medio'] * 100:>+8.1f}%{a['in_guad'] * 100:>9.0f}%{a['al_mese'] * 100:>+8.2f}%"
                          f"{a['p10'] * 100:>+11.1f}% │{b['preso'] * 100:>13.0f}%{b['medio'] * 100:>+7.1f}%{b['al_mese'] * 100:>+8.2f}%")
    show(allS, allB, "2 · OBIETTIVI IN % (tutti i mercati, 2007-2026) · se non arriva entro 6 mesi si esce alla chiusura del 6° mese", TGT, False)
    show(allS, allB, "3 · OBIETTIVI IN MOVIMENTI MENSILI DEL TITOLO (1 mov. ≈ +5% per Walmart, ≈ +15% per AMD)", KV, True)

    # ── 4 · stabilità: obiettivo migliore per mercato e periodo ──
    print("\n" + "═" * W)
    print("4 · STABILITÀ: l'obiettivo migliore cambia tra mercati e periodi? (senza stop · al mese, obiettivi da +5% / 1 mov. in su)")
    print("═" * W)
    for lab in sorted(set(r[0] for r in allS)):
        for per, lo, hi in PERIODS:
            rows = [r for r in allS if r[0] == lab and lo <= r[1] <= hi]
            if len(rows) < 50:
                continue
            R = evaluate(rows, TGT, None)
            RV = evaluate(rows, KV, None, True)
            Rm, RVm = R[R["T"] >= 0.05], RV[RV["T"] >= 1.0]
            b, bv = Rm.loc[Rm["al_mese"].idxmax()], RVm.loc[RVm["al_mese"].idxmax()]
            r10 = R[R["T"].round(2) == 0.10].iloc[0]
            r15 = R[R["T"].round(2) == 0.15].iloc[0]
            print(f"   {lab:<9}{per}  n {len(rows):>5} │ migliore +{b['T'] * 100:.0f}% ({b['al_mese'] * 100:+.2f}%/mese, preso {b['preso'] * 100:.0f}%)"
                  f" · migliore {bv['T']:.2f} mov. ({bv['al_mese'] * 100:+.2f}%/mese) │ +10%: preso {r10['preso'] * 100:.0f}%, {r10['al_mese'] * 100:+.2f}%/mese"
                  f" · +15%: preso {r15['preso'] * 100:.0f}%, {r15['al_mese'] * 100:+.2f}%/mese")

    # ── grafico ──
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bg, fg, grid, org, gry = "#1E1F22", "#D1D4DC", "#2E3035", "#FF9800", "#9598A1"
        fig, ax = plt.subplots(2, 2, figsize=(15, 10), facecolor=bg)
        for a in ax.flat:
            a.set_facecolor(bg)
            a.tick_params(colors=fg)
            for s_ in a.spines.values():
                s_.set_color(grid)
            a.grid(color=grid, lw=0.6)
        bins = np.arange(-0.02, 0.51, 0.01)
        ax[0, 0].hist(mfeB[mfeB <= 0.5], bins=bins, weights=np.full((mfeB <= 0.5).sum(), 100 / len(mfeB)), color=gry, alpha=0.45, label="giorno qualsiasi del calo")
        ax[0, 0].hist(mfe[mfe <= 0.5], bins=bins, weights=np.full((mfe <= 0.5).sum(), 100 / len(mfe)), color=org, alpha=0.75, label="triangolo fine panico")
        ax[0, 0].set_title(f"Guadagno massimo raggiunto entro 6 mesi (% dei casi per ogni 1%) · oltre +50%: {(mfe > 0.5).mean() * 100:.0f}% dei triangoli", color=fg, fontsize=10)
        ax[0, 0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax[0, 0].legend(facecolor=bg, labelcolor=fg, edgecolor=grid)
        for col, (stop, ls) in enumerate(((None, "-"), (0.15, "--"))):
            R, RB = evaluate(allS, TGT, stop), evaluate(allB, TGT, stop)
            ax[0, 1].plot(R["T"] * 100, R["preso"] * 100, color=org, ls=ls, label=f"triangolo · {'senza stop' if stop is None else 'stop −15%'}")
            ax[0, 1].plot(RB["T"] * 100, RB["preso"] * 100, color=gry, ls=ls, label=f"a caso · {'senza stop' if stop is None else 'stop −15%'}")
            ax[1, 0].plot(R["T"] * 100, R["al_mese"] * 100, color=org, ls=ls, label=f"triangolo · {'senza stop' if stop is None else 'stop −15%'}")
            ax[1, 0].plot(RB["T"] * 100, RB["al_mese"] * 100, color=gry, ls=ls, label=f"a caso · {'senza stop' if stop is None else 'stop −15%'}")
        ax[0, 1].set_title("Quante volte l'obiettivo viene preso (%)", color=fg)
        ax[0, 1].set_xlabel("obiettivo (+%)", color=fg)
        ax[1, 0].set_title("Guadagno medio AL MESE con quell'obiettivo (%)", color=fg)
        ax[1, 0].set_xlabel("obiettivo (+%)", color=fg)
        RV, RVB = evaluate(allS, KV, None, True), evaluate(allB, KV, None, True)
        ax[1, 1].plot(RV["T"], RV["al_mese"] * 100, color=org, label="triangolo")
        ax[1, 1].plot(RVB["T"], RVB["al_mese"] * 100, color=gry, label="a caso")
        ax[1, 1].set_title("Guadagno al mese con obiettivo in movimenti mensili del titolo", color=fg)
        ax[1, 1].set_xlabel("obiettivo (movimenti mensili)", color=fg)
        for a in (ax[0, 1], ax[1, 0], ax[1, 1]):
            a.legend(facecolor=bg, labelcolor=fg, edgecolor=grid, fontsize=8)
        fig.suptitle(f"NEXUS Flow · triangolo FINE PANICO · {len(allS):,} casi su titoli tipo NEXUS (S&P 500, S&P 400, Europa · 2007-2026)", color=fg)
        fig.tight_layout()
        out = os.path.join("svolta_cache", "finepanico_obiettivi.png")
        fig.savefig(out, dpi=130, facecolor=bg)
        print(f"\nGrafico salvato: {out}  → aprilo dal Finder e mandamelo se vuoi")
    except Exception as e:
        print(f"\n(grafico non creato: {e} · le tabelle bastano)")
    print("\nLEGGERE: 'AL MESE' tiene conto del tempo: un obiettivo piccolo preso in fretta può rendere più di uno grande preso tardi.")
    print("La differenza tra triangolo e 'a caso' è il merito del segnale; il resto è merito dei titoli (che salgono quasi sempre).")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
