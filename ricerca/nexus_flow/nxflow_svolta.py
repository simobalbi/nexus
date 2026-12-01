"""
NEXUS Flow — SVOLTA o CONTINUAZIONE?
Ogni volta che durante un ritracciamento compare un segnale (nuovo minimo del prezzo, oppure un puntino del volume),
a volte quello è il minimo vero (SVOLTA) e a volte il prezzo scende ancora parecchio (CONTINUAZIONE).
Questo studio cerca COSA DISTINGUE le due situazioni, usando solo informazioni note in quel momento:

  VOLUME      barrette CVD, linea di assorbimento, divergenze rispetto al segnale precedente della stessa discesa,
              puntini (zona / A / B), volumi anomali, quante volte il segnale è già uscito in questa discesa
  PREZZO      quanto è già sceso (in % e rispetto alla sua volatilità), da quanti giorni, a che velocità,
              ipervenduto (RSI), giorni di ribasso consecutivi, quanto è sotto il primo segnale della discesa
  MERCATO     S&P 500 anche lui in discesa?, VIX alto o in picco?, quanti titoli dell'S&P fanno nuovi minimi insieme
  CALENDARIO  mese, anno del ciclo presidenziale (midterm…), settimana delle scadenze, vicinanza agli utili

Etichette di ogni segnale (guardando dopo, solo per misurare):
  SVOLTA        dopo il segnale il prezzo scende al massimo del 5% prima di salire del 10%
  CONTINUAZIONE dopo il segnale scende ancora oltre il 10%

Metodo, per non ingannarsi:
  • SCOPERTA     su ~65 titoli in trend di lungo periodo (scelti col senno di poi, di proposito: Walmart, Coca-Cola,
                 Costco, Microsoft…), anni 2006-2018
  • VERIFICA 1   stessi titoli, anni 2019-2026 (mai visti durante la scoperta)
  • VERIFICA 2   ALTRI titoli dell'S&P 500, presi solo nei periodi in cui erano tra i 100 più forti (classifica rifatta
                 ogni giorno con i dati di quel giorno), anni 2019-2026. Anche qui solo anni nuovi: gli stessi giorni di
                 mercato della scoperta "insegnerebbero" al modello come è andata in quei giorni (test truccato).
  Una regola vale solo se funziona in tutte e tre.

Uso (cartella NEXUS, venv attivo, nxflow_lab.py e nxflow_minimi.py nella stessa cartella):
    pip install scikit-learn        (una volta sola, se non c'è)
    python3 nxflow_svolta.py        (prima volta 15-25 minuti per scaricare 20 anni; poi pochi minuti)
    python3 nxflow_svolta.py --aggiorna    per riscaricare i dati
Nota: su 20 anni il delta del volume è stimato dalla candela giornaliera (i dati orari gratuiti coprono solo 2 anni):
è lo stesso calcolo che l'indicatore fa sulle barre grigie.
"""

import glob
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

from nxflow_minimi import TARGETS, base_series, dots, outcomes, rolling_min

warnings.filterwarnings("ignore")

START = "2005-01-01"
SPLIT = 2019                  # scoperta fino al 2018, verifica dal 2019
LOW_LEN = 10                  # "nuovo minimo" = minimo degli ultimi 10 giorni
HI_LEN = 63                   # la discesa si misura dal massimo degli ultimi 3 mesi
DD_MIN = 0.05                 # è un ritracciamento solo se è già sceso almeno del 5% da quel massimo
OK_ERR, BAD_ERR = -0.05, -0.10
CACHE = "svolta_cache"

DISCOVERY = """AAPL MSFT NVDA AMZN GOOGL META AVGO ADBE INTU CDNS SNPS KLAC LRCX AMAT TXN ADI APH ACN
COST WMT KO PEP MNST MCD HD LOW TJX ORLY AZO ROST TSCO POOL CTAS ADP PAYX FAST CPRT WM RSG
PG CL CHD MKC HSY V MA SPGI MCO MSCI ICE CME BRK-B JPM UNH LLY ABT TMO DHR SYK ISRG ZTS IDXX
ROP AME ITW HON CAT DE LIN SHW ECL""".split()

LABELS = {
    "histS": "barrette CVD", "oscS": "linea assorbimento", "osc_chg5": "linea: variazione in 5 gg",
    "div_osc": "linea vs segnale precedente", "div_hist": "barrette vs segnale precedente",
    "vrat": "volume del giorno / media", "vmax5": "volume max 5 gg / media", "dot_zone": "puntino zona",
    "dot_A": "puntino A (assorbimento)", "dot_B": "puntino B (sweep)", "n_dot_leg": "n° zona nella discesa",
    "hist_min_leg": "barrette: minimo della discesa", "osc_min_leg": "linea: minimo della discesa",
    "dd63": "discesa dal max 3 mesi (%)", "dd252": "discesa dal max 12 mesi (%)",
    "dd_sig": "discesa in volatilità (sigma)", "days_hi": "giorni dal massimo", "speed": "velocità discesa (%/gg)",
    "down_streak": "giorni rossi consecutivi", "rsi14": "RSI 14 (ipervenduto)", "clv": "chiusura nel range del giorno",
    "drop_first": "sotto il 1° segnale della discesa", "drop_prev": "sotto il segnale precedente",
    "n_ev_leg": "n° segnale nella discesa", "ret252": "rendimento 12 mesi", "vol60": "volatilità 3 mesi",
    "spx_dd": "S&P 500: discesa dal max 3 mesi", "spx_ret5": "S&P 500: rendimento 5 gg", "vix": "VIX",
    "vix_spike": "VIX / sua media 50 gg", "breadth": "% S&P a nuovi minimi 20 gg", "breadth5": "% S&P nuovi minimi (max 5 gg)",
    "month": "mese", "cycle": "anno ciclo presidenziale", "opex": "settimana scadenze opzioni",
    "days_since_earn": "giorni dagli ultimi utili", "days_to_earn": "giorni ai prossimi utili",
}
VOL_F = ["histS", "oscS", "osc_chg5", "div_osc", "div_hist", "vrat", "vmax5", "dot_zone", "dot_A", "dot_B",
         "n_dot_leg", "hist_min_leg", "osc_min_leg"]
PRICE_F = ["dd63", "dd252", "dd_sig", "days_hi", "speed", "down_streak", "rsi14", "clv", "drop_first", "drop_prev",
           "n_ev_leg", "ret252", "vol60"]
MKT_F = ["spx_dd", "spx_ret5", "vix", "vix_spike", "breadth", "breadth5"]
CAL_F = ["month", "cycle", "opex"]
EARN_F = ["days_since_earn", "days_to_earn"]


# ══════════════════════════════════════════════════════════════════
#  DATI
# ══════════════════════════════════════════════════════════════════
def load(refresh):
    os.makedirs(CACHE, exist_ok=True)
    files = sorted(glob.glob(os.path.join(CACHE, "prezzi_*.pkl")), key=os.path.getmtime)
    if files and not refresh:
        print(f"Uso i dati già scaricati: {files[-1]}")
        with open(files[-1], "rb") as fh:
            return pickle.load(fh)
    from nxflow_lab import sp500, _batch
    import yfinance as yf
    sp = sp500()
    tickers = sorted(set(sp) | set(DISCOVERY))
    print(f"Scarico 20 anni di prezzi giornalieri per {len(tickers)} titoli + S&P 500 e VIX…")
    daily = _batch(tickers + ["^GSPC", "^VIX"], start=START, interval="1d")
    px = {}
    for t, d in daily.items():
        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if t not in ("^GSPC", "^VIX"):
            d = d[d["Volume"] > 0]
        px[t] = d
    print("Date degli utili (solo titoli della scoperta)…")
    earn = {}
    for i, t in enumerate(DISCOVERY, 1):
        try:
            e = yf.Ticker(t).get_earnings_dates(limit=100)
            if e is not None and len(e):
                idx = pd.to_datetime(e.index)
                idx = idx.tz_localize(None) if idx.tz is not None else idx
                earn[t] = pd.DatetimeIndex(sorted(set(idx.normalize())))
        except Exception:
            pass
        print(f"  {i}/{len(DISCOVERY)}", end="\r")
        time.sleep(0.4)
    print(f"\n  utili trovati per {len(earn)} titoli")
    data = dict(px=px, earn=earn, sp=[t for t in sp if t in px])
    key = os.path.join(CACHE, f"prezzi_{pd.Timestamp.today():%Y%m%d}.pkl")
    with open(key, "wb") as fh:
        pickle.dump(data, fh)
    return data


def market_context(px, sp):
    spx = px["^GSPC"]["Close"].astype(float)
    vix = px["^VIX"]["Close"].astype(float)
    lows = pd.DataFrame({t: px[t]["Low"].astype(float) for t in sp if t in px}).sort_index()
    newlow = lows.le(lows.rolling(20, min_periods=20).min()) & lows.notna()
    avail = lows.rolling(20, min_periods=20).min().notna()
    breadth = newlow.sum(axis=1) / avail.sum(axis=1).replace(0, np.nan)
    m = pd.DataFrame({
        "spx_dd": 1 - spx / spx.rolling(HI_LEN).max(),
        "spx_ret5": spx / spx.shift(5) - 1,
        "vix": vix,
        "vix_spike": vix / vix.ewm(span=50, adjust=False).mean(),
    })
    m = m.join(pd.DataFrame({"breadth": breadth, "breadth5": breadth.rolling(5).max()}), how="outer")
    return m.sort_index().ffill(limit=5)


def momentum_ranks(px, members):
    c = pd.DataFrame({t: px[t]["Close"].astype(float) for t in members if t in px}).sort_index().ffill(limit=5)
    mom = c.shift(21) / c.shift(252) - 1
    rk = mom.rank(axis=1, ascending=False, method="first")
    rk[mom.notna().sum(axis=1) < 0.6 * mom.shape[1]] = np.nan
    return rk


# ══════════════════════════════════════════════════════════════════
#  EVENTI E FOTOGRAFIA DI OGNI EVENTO
# ══════════════════════════════════════════════════════════════════
def stock_events(t, d, mkt, earn_dates):
    d = d[~d.index.duplicated()].sort_index()
    if len(d) < 600:
        return None
    s = base_series(d, pd.Series(np.nan, index=d.index))       # delta stimato (come le barre grigie)
    o = outcomes(s)
    idx = d.index
    n = len(idx)
    h, l, c = (d[k].astype(float) for k in ("High", "Low", "Close"))
    v = d["Volume"].astype(float)
    histS = pd.Series(s["histS"], idx)
    oscS = pd.Series(s["oscS"], idx)
    dz = pd.Series(dots(s, 10, 5.0, 0.2, "zona", 0)[0], idx)
    dA = pd.Series(dots(s, 10, 3.0, 0.2, "A", 0)[0], idx)
    dB = pd.Series(dots(s, 10, 3.0, 0.2, "B", 10)[0], idx)

    hi63 = h.rolling(HI_LEN, min_periods=HI_LEN).max()
    dd63 = 1 - c / hi63
    dd252 = 1 - c / h.rolling(252, min_periods=252).max()
    ar = np.arange(n, dtype=float)
    newhi = (h >= hi63).values
    last_hi = pd.Series(np.where(newhi, ar, np.nan)).ffill().values
    days_hi = pd.Series(ar - last_hi, idx)
    leg = pd.Series(np.cumsum(newhi), idx)
    ret = c.pct_change()
    vol60 = ret.rolling(60).std()
    down = c < c.shift(1)
    streak = down.astype(int).groupby((~down).cumsum()).cumsum()
    dlt = c.diff()
    up_ = dlt.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn_ = (-dlt.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up_ / dn_.replace(0, np.nan))
    rng = (h - l).replace(0, np.nan)
    vrat = v / v.ewm(span=50, adjust=False).mean()

    newlow = pd.Series(l.values <= rolling_min(l.values, LOW_LEN), idx)
    ev = (newlow | dz | dA | dB) & (dd63 >= DD_MIN) & pd.Series(o["valid"], idx) & (ar >= 260)
    zstart = dz & ~dz.shift(1, fill_value=False)

    def prev_in_leg(x):
        tmp = x.where(ev).groupby(leg).ffill()
        return tmp.groupby(leg).shift(1)

    F = pd.DataFrame(index=idx)
    F["histS"], F["oscS"], F["osc_chg5"] = histS, oscS, oscS - oscS.shift(5)
    F["div_osc"] = oscS - prev_in_leg(oscS)
    F["div_hist"] = histS - prev_in_leg(histS)
    F["vrat"], F["vmax5"] = vrat, vrat.rolling(5).max()
    F["dot_zone"], F["dot_A"], F["dot_B"] = dz.astype(float), dA.astype(float), dB.astype(float)
    F["n_dot_leg"] = zstart.groupby(leg).cumsum().astype(float)
    F["hist_min_leg"] = histS.groupby(leg).cummin()
    F["osc_min_leg"] = oscS.groupby(leg).cummin()
    F["dd63"], F["dd252"] = dd63, dd252
    F["dd_sig"] = dd63 / vol60
    F["days_hi"] = days_hi
    F["speed"] = dd63 / days_hi.clip(lower=1)
    F["down_streak"] = streak.astype(float)
    F["rsi14"] = rsi
    F["clv"] = ((c - l) / rng).fillna(0.5)
    F["drop_first"] = c / c.where(ev).groupby(leg).transform("first") - 1
    F["drop_prev"] = l / prev_in_leg(l) - 1
    F["n_ev_leg"] = ev.groupby(leg).cumsum().astype(float)
    F["ret252"] = c / c.shift(252) - 1
    F["vol60"] = vol60
    F = F.join(mkt.reindex(idx, method="ffill"))
    F["month"] = idx.month
    F["cycle"] = idx.year % 4          # 0 = anno elettorale, 1 = post, 2 = midterm, 3 = pre-elettorale
    F["opex"] = ((idx.day >= 15) & (idx.day <= 21)).astype(float)
    if earn_dates is not None and len(earn_dates):
        e = earn_dates.values
        pos = np.searchsorted(e, idx.values, side="right")
        prev_e = np.where(pos > 0, e[np.clip(pos - 1, 0, None)], np.datetime64("NaT"))
        next_e = np.where(pos < len(e), e[np.clip(pos, 0, len(e) - 1)], np.datetime64("NaT"))
        F["days_since_earn"] = (idx.values - prev_e) / np.timedelta64(1, "D")
        F["days_to_earn"] = (next_e - idx.values) / np.timedelta64(1, "D")
    else:
        F["days_since_earn"] = np.nan
        F["days_to_earn"] = np.nan

    # esiti
    F["err"], F["above"], F["fail"] = o["err"], o["above"], o["fail"].astype(float)
    F["under"], F["recov"], F["dayMin"] = o["under"], o["recov"], o["dayMin"]
    for T in TARGETS:
        F[f"t{int(T * 100)}"] = o["first"][T]
    F["ticker"] = t
    F["leg"] = t + ":" + leg.astype(str)
    F["year"] = idx.year
    E = F[ev.values].copy()
    E["date"] = E.index
    return E.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
#  STATISTICHE
# ══════════════════════════════════════════════════════════════════
def p_ok(df):
    return (df["err"] >= OK_ERR).mean()


def ci(p, n_legs):
    """Margine al 95% contando le discese (non i giorni), perché i segnali della stessa discesa non sono indipendenti."""
    return 1.96 * np.sqrt(max(p * (1 - p), 1e-9) / max(n_legs, 1))


def bins_for(train, f):
    x = train[f].dropna()
    u = np.sort(x.unique())
    if len(u) <= 6:
        return "cat", u
    if f in ("n_ev_leg", "n_dot_leg", "down_streak"):
        return "cut", np.array([-np.inf, 1.5, 2.5, 3.5, 5.5, np.inf])
    q = np.unique(np.quantile(x, [0, 0.2, 0.4, 0.6, 0.8, 1]))
    if len(q) < 3:
        return "cat", u
    q[0], q[-1] = -np.inf, np.inf
    return "cut", q


def table_for(df, f, kind, b):
    if kind == "cat":
        g = df[f]
        keys = list(b)
        grp = [df[g == k] for k in keys]
        names = [f"{k:g}" for k in keys]
    else:
        cat = pd.cut(df[f], b, include_lowest=True)
        cats = cat.cat.categories
        grp = [df[cat == k] for k in cats]
        names = [f"{k.left:.3g}…{k.right:.3g}".replace("-inf…", "≤").replace("…inf", "+") for k in cats]
    return names, [(p_ok(x) if len(x) else np.nan, len(x), x["leg"].nunique()) for x in grp]


def univariate(sets, feats):
    tr = sets["SCOPERTA"]
    rows = []
    for f in feats:
        if tr[f].notna().sum() < 300:
            continue
        kind, b = bins_for(tr, f)
        out = {}
        for nm, df in sets.items():
            if df[f].notna().sum() < 100:
                continue
            out[nm] = table_for(df, f, kind, b)
        spreads = {}
        for nm, (names, st) in out.items():
            ps = [p for p, n, nl in st if nl >= 30 and not np.isnan(p)]
            if len(ps) >= 2:
                valid = [(i, p) for i, (p, n, nl) in enumerate(st) if nl >= 30]
                spreads[nm] = valid[-1][1] - valid[0][1]
        if len(spreads) < 2:
            continue
        sv = np.array(list(spreads.values()))
        same = (np.all(sv > 0) or np.all(sv < 0))
        rows.append(dict(f=f, out=out, spreads=spreads, stable=same and np.min(np.abs(sv)) >= 0.05,
                         score=np.min(np.abs(sv)) if same else 0.0))
    return sorted(rows, key=lambda r: -r["score"])


def print_univariate(rows, base, top=15):
    for r in rows[:top]:
        f = r["f"]
        tag = "✅ STABILE" if r["stable"] else ("~ debole" if r["score"] > 0 else "✗ incoerente")
        print(f"\n ▸ {LABELS.get(f, f)}   [{tag}]")
        names = next(iter(r["out"].values()))[0]
        print(f"   {'':<10} " + " ".join(f"{x:>14}" for x in names))
        for nm, (nn, st) in r["out"].items():
            cells = []
            for p, n, nl in st:
                cells.append(f"{p * 100:>5.0f}% ±{ci(p, nl) * 100:>2.0f} ({nl:>4})" if nl >= 30 else f"{'—':>14}")
            print(f"   {nm:<10} " + " ".join(f"{c:>14}" for c in cells) + f"   base {base[nm] * 100:.0f}%")


def detail(df, label):
    n = len(df)
    print(f"\n── {label} · {n} segnali in {df['leg'].nunique()} discese ──")
    bins = [(-0.02, 1, "entro −2%"), (-0.05, -0.02, "−2/−5%"), (-0.10, -0.05, "−5/−10%"),
            (-0.15, -0.10, "−10/−15%"), (-np.inf, -0.15, "oltre −15%")]
    for lo, hi, lb in bins:
        m = (df["err"] >= lo) & (df["err"] < hi)
        print(f"  {lb:>11} │ {m.mean() * 100:>4.0f}   (giorni medi fino al minimo vero: "
              f"{df.loc[m, 'dayMin'].mean() if m.any() else float('nan'):.0f})")
    q = df["above"].quantile([0.25, 0.5, 0.75]) * 100
    print(f"  ingresso sopra il minimo vero: 1 su 4 entro {q[0.25]:.1f}% · la metà entro {q[0.5]:.1f}% · "
          f"3 su 4 entro {q[0.75]:.1f}%")
    print("  obiettivi:  " + " · ".join(
        f"+{int(T * 100)}% {df[f't{int(T * 100)}'].notna().mean() * 100:.0f}%"
        f" ({df[f't{int(T * 100)}'].median():.0f}gg)" for T in TARGETS))
    went = df["under"].notna()
    rec = df.loc[went, "recov"]
    print(f"  va oltre −5% sotto l'ingresso {went.mean() * 100:.0f} volte su 100 · torna all'ingresso entro 6 mesi il "
          f"{rec.notna().mean() * 100:.0f}% (mediana {rec.median():.0f} gg) · FALLIMENTI {df['fail'].mean() * 100:.1f} su 100")


def tree_rules(tree, feats, med):
    t = tree.tree_
    out = []

    def rec(node, conds):
        if t.children_left[node] == -1:
            out.append((node, conds))
            return
        f = feats[t.feature[node]]
        thr = t.threshold[node]
        rec(t.children_left[node], conds + [(f, "≤", thr)])
        rec(t.children_right[node], conds + [(f, ">", thr)])
    rec(0, [])
    return out


def fmt_rule(conds):
    parts = []
    for f, op, thr in conds:
        nm = LABELS.get(f, f)
        if f in ("dot_zone", "dot_A", "dot_B", "opex"):
            parts.append(f"{nm}: {'NO' if op == '≤' else 'SÌ'}")
        else:
            parts.append(f"{nm} {op} {thr:.3g}")
    return " E ".join(parts)


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import roc_auc_score
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        sys.exit("Manca scikit-learn: lancia  pip install scikit-learn  e riprova.")
    data = load("--aggiorna" in sys.argv)
    px, earn, sp = data["px"], data["earn"], data["sp"]
    if "^GSPC" not in px or "^VIX" not in px:
        sys.exit("Mancano S&P 500 o VIX nei dati: rilancia con --aggiorna")
    print("Contesto di mercato (S&P 500, VIX, titoli a nuovi minimi)…")
    mkt = market_context(px, sp)
    rk = momentum_ranks(px, sp)

    disc = [t for t in DISCOVERY if t in px]
    others = [t for t in sp if t not in set(DISCOVERY) and t in px]
    print(f"Segnali: {len(disc)} titoli della scoperta + {len(others)} altri titoli dell'S&P 500…")
    ED, EV = [], []
    for i, t in enumerate(disc + others, 1):
        E = stock_events(t, px[t], mkt, earn.get(t))
        if E is not None and len(E):
            if t in disc:
                ED.append(E)
            elif t in rk:
                r = rk[t].reindex(pd.DatetimeIndex(E["date"])).values
                E = E[r <= 100]
                if len(E):
                    EV.append(E)
        if i % 25 == 0:
            print(f"  {i}/{len(disc) + len(others)}", end="\r")
    print()
    D = pd.concat(ED, ignore_index=True)
    V = pd.concat(EV, ignore_index=True) if EV else D.iloc[:0]
    sets = {"SCOPERTA": D[D["year"] < SPLIT], "VERIFICA 1": D[D["year"] >= SPLIT], "VERIFICA 2": V[V["year"] >= SPLIT]}
    base = {k: p_ok(v) for k, v in sets.items()}

    W = 130
    print("\n" + "═" * W)
    print("0 · PUNTO DI PARTENZA: quanti segnali (nuovo minimo o puntino, in un ritracciamento ≥5%) sono una SVOLTA")
    print("═" * W)
    for k, v in sets.items():
        desc = {"SCOPERTA": f"{len(disc)} titoli in trend, {v['year'].min()}-{SPLIT - 1}",
                "VERIFICA 1": f"stessi titoli, {SPLIT}-{v['year'].max() if len(v) else ''}",
                "VERIFICA 2": f"altri titoli S&P tra i 100 più forti, {SPLIT}-"}[k]
        print(f"  {k:<10} {desc:<48} {len(v):>7} segnali  {v['leg'].nunique():>6} discese │ SVOLTA {p_ok(v) * 100:.0f}%"
              f" · CONTINUAZIONE (oltre −10%) {(v['err'] < BAD_ERR).mean() * 100:.0f}%")

    # ── 1. stesso segnale, momenti diversi della stessa discesa
    print("\n" + "═" * W)
    print("1 · LO STESSO SEGNALE A METÀ DISCESA O SUL MINIMO: cosa cambia?")
    print("    Discese in cui ci sono sia segnali di SVOLTA sia di CONTINUAZIONE (SCOPERTA + VERIFICA 1).")
    print("    Per ogni fattore: in quante discese il segnale di svolta aveva un valore PIÙ ALTO di quello di continuazione.")
    print("═" * W)
    lab = D.assign(cls=np.where(D["err"] >= OK_ERR, 1, np.where(D["err"] < BAD_ERR, 0, -1)))
    lab = lab[lab["cls"] >= 0]
    both = lab.groupby("leg")["cls"].nunique()
    legs = both[both == 2].index
    L = lab[lab["leg"].isin(legs)]
    feats_all = VOL_F + PRICE_F + MKT_F
    m1 = L[L["cls"] == 1].groupby("leg")[feats_all].mean()
    m0 = L[L["cls"] == 0].groupby("leg")[feats_all].mean()
    diff = (m1 - m0)
    rows = []
    for f in feats_all:
        dd = diff[f].dropna()
        if len(dd) < 50:
            continue
        rows.append((f, (dd > 0).mean(), dd.median(), len(dd)))
    rows.sort(key=lambda r: -abs(r[1] - 0.5))
    print(f"  {len(legs)} discese confrontate\n  {'fattore':<38} {'svolta più alto in':>20} {'differenza tipica':>18}")
    for f, share, med, nn in rows[:16]:
        print(f"  {LABELS.get(f, f):<38} {share * 100:>11.0f}% discese {med:>18.3g}")
    print("  (50% = nessuna differenza. ATTENZIONE: questa tabella confronta segnali della stessa discesa, quindi i fattori\n"
          "   di 'quanto è già sceso' (discesa, giorni, n° segnale, minimi della discesa) escono forti per costruzione:\n"
          "   il minimo arriva sempre dopo. Verrebbe così anche su dati casuali. La domanda vera è se, quando esce il\n"
          "   segnale, si può sapere che è sceso ABBASTANZA: la risposta onesta è nelle sezioni 2, 4 e 5.)")

    # ── 2. un fattore alla volta
    print("\n" + "═" * W)
    print("2 · UN FATTORE ALLA VOLTA: % di SVOLTE per fascia del fattore (± margine al 95%, tra parentesi le discese)")
    print("    STABILE = va nella stessa direzione in SCOPERTA e nelle due VERIFICHE, con almeno 5 punti di differenza")
    print("═" * W)
    uni = univariate(sets, VOL_F + PRICE_F + MKT_F)
    print_univariate(uni, base, top=16)
    st = [LABELS.get(r["f"], r["f"]) for r in uni if r["stable"]]
    print(f"\n  Fattori STABILI ({len(st)}): {', '.join(st) if st else 'nessuno'}")

    # ── 3. calendario e utili
    print("\n" + "═" * W)
    print("3 · CALENDARIO E UTILI (attenzione: pochi cicli in 20 anni → leggere con le pinze)")
    print("═" * W)
    unic = univariate(sets, CAL_F)
    print_univariate(unic, base, top=len(unic))
    De = D[D["days_since_earn"].notna()]
    if len(De) > 500:
        print("\n ▸ utili (solo titoli della scoperta, dove le date sono disponibili)")
        for f in EARN_F:
            g = pd.cut(De[f], [-1, 5, 15, 30, 60, 400])
            t_ = De.groupby(g).apply(lambda x: (p_ok(x), x["leg"].nunique()))
            print(f"   {LABELS[f]:<28} " + "  ".join(f"{k.left + 1:.0f}-{k.right:.0f}gg: {p * 100:.0f}% ({nl})"
                                                   for k, (p, nl) in t_.items()))

    # ── 4. tutto insieme
    print("\n" + "═" * W)
    print("4 · TUTTI I FATTORI INSIEME (modello allenato SOLO sulla SCOPERTA, giudicato sulle VERIFICHE)")
    print("    AUC: 0.50 = moneta, 0.55 = poco, 0.60 = utile, 0.65+ = buono")
    print("═" * W)
    y = {k: (v["err"] >= OK_ERR).astype(int).values for k, v in sets.items()}
    tr = sets["SCOPERTA"]

    def fit(feats):
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=300,
                                           l2_regularization=1.0, random_state=0)
        m.fit(tr[feats].values, y["SCOPERTA"])
        return m

    variants = {"solo VOLUME": VOL_F, "solo PREZZO": PRICE_F, "PREZZO + MERCATO": PRICE_F + MKT_F,
                "PREZZO + MERCATO + VOLUME": PRICE_F + MKT_F + VOL_F,
                "… + CALENDARIO": PRICE_F + MKT_F + VOL_F + CAL_F}
    models, aucs = {}, {}
    print(f"  {'fattori usati':<30} " + " ".join(f"{k:>12}" for k in sets))
    for nm, fs in variants.items():
        m = fit(fs)
        models[nm] = (m, fs)
        a = {}
        for k, v in sets.items():
            if len(v) and len(np.unique(y[k])) == 2:
                a[k] = roc_auc_score(y[k], m.predict_proba(v[fs].values)[:, 1])
        aucs[nm] = a
        print(f"  {nm:<30} " + " ".join(f"{a.get(k, np.nan):>12.3f}" for k in sets))
    vol_gain = {k: aucs["PREZZO + MERCATO + VOLUME"].get(k, 0) - aucs["PREZZO + MERCATO"].get(k, 0)
                for k in ("VERIFICA 1", "VERIFICA 2")}
    cal_gain = {k: aucs["… + CALENDARIO"].get(k, 0) - aucs["PREZZO + MERCATO + VOLUME"].get(k, 0)
                for k in ("VERIFICA 1", "VERIFICA 2")}
    print(f"\n  Il VOLUME aggiunge: {vol_gain['VERIFICA 1']:+.3f} (verifica 1) · {vol_gain['VERIFICA 2']:+.3f} (verifica 2)"
          f"  → {'SÌ, aiuta' if min(vol_gain.values()) >= 0.01 else 'no, non aggiunge in modo affidabile'}")
    print(f"  Il CALENDARIO aggiunge: {cal_gain['VERIFICA 1']:+.3f} · {cal_gain['VERIFICA 2']:+.3f}"
          f"  → {'SÌ' if min(cal_gain.values()) >= 0.01 else 'no'}")

    best_nm = max(["PREZZO + MERCATO", "PREZZO + MERCATO + VOLUME"],
                  key=lambda k: min(aucs[k].get("VERIFICA 1", 0), aucs[k].get("VERIFICA 2", 0)))
    m, fs = models[best_nm]
    sc = {k: m.predict_proba(v[fs].values)[:, 1] for k, v in sets.items() if len(v)}
    thr = np.quantile(sc["SCOPERTA"], 0.80)
    print(f"\n  Modello usato da qui: {best_nm}. Segnali col punteggio nel 20% più alto (soglia fissata sulla SCOPERTA):")
    for k, v in sets.items():
        sel = v[sc[k] >= thr]
        if len(sel):
            p = p_ok(sel)
            print(f"   {k:<10} {len(sel):>6} segnali │ SVOLTA {p * 100:>4.0f}% ±{ci(p, sel['leg'].nunique()) * 100:.0f}"
                  f" (base {base[k] * 100:.0f}%) · oltre −15% {(sel['err'] < -0.15).mean() * 100:.0f}%"
                  f" (base {(v['err'] < -0.15).mean() * 100:.0f}%) · fallimenti {sel['fail'].mean() * 100:.1f}%"
                  f" (base {v['fail'].mean() * 100:.1f}%)")
    pi = permutation_importance(m, sets["VERIFICA 1"][fs].values, y["VERIFICA 1"], scoring="roc_auc",
                                n_repeats=3, random_state=0)
    order = np.argsort(-pi.importances_mean)[:10]
    print("\n  Fattori che contano di più (verifica 1):")
    for j in order:
        print(f"   {LABELS.get(fs[j], fs[j]):<38} {pi.importances_mean[j]:+.4f}")

    # ── 5. regole leggibili
    print("\n" + "═" * W)
    print("5 · REGOLE LEGGIBILI (albero a 3 livelli allenato sulla SCOPERTA)")
    print("═" * W)
    med = tr[fs].median()
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(200, int(0.03 * len(tr))), random_state=0)
    tree.fit(tr[fs].fillna(med).values, y["SCOPERTA"])
    leaves = {k: tree.apply(v[fs].fillna(med).values) for k, v in sets.items() if len(v)}
    rules = tree_rules(tree, fs, med)
    res = []
    for node, conds in rules:
        r = {"node": node, "conds": conds}
        ok_all = True
        for k, v in sets.items():
            sel = v[leaves[k] == node]
            r[k] = (p_ok(sel) if len(sel) else np.nan, len(sel), sel["leg"].nunique())
            if sel["leg"].nunique() < 30 or not (p_ok(sel) - base[k] >= 0.05):
                ok_all = False
        r["good"] = ok_all
        res.append(r)
    res.sort(key=lambda r: -np.nanmean([r[k][0] - base[k] for k in sets if not np.isnan(r[k][0])]))
    for r in res:
        tag = "✅" if r["good"] else "  "
        print(f" {tag} SE {fmt_rule(r['conds'])}")
        print("      " + " · ".join(f"{k}: {r[k][0] * 100:.0f}% ({r[k][2]} disc.)" if r[k][1] else f"{k}: —"
                                   for k in sets) + "   [base " + "/".join(f"{base[k] * 100:.0f}" for k in sets) + "]")
    good = [r for r in res if r["good"]]

    # ── 6. dettaglio e verdetto
    print("\n" + "═" * W)
    print("6 · DETTAGLIO (VERIFICA 1 + VERIFICA 2: dati mai visti dal modello)")
    print("═" * W)
    test = pd.concat([sets["VERIFICA 1"], sets["VERIFICA 2"]])
    detail(test, "TUTTI I SEGNALI (punto di partenza)")
    tsc = np.r_[sc["VERIFICA 1"], sc.get("VERIFICA 2", np.array([]))]
    detail(test[tsc >= thr], f"SEGNALI COL PUNTEGGIO NEL 20% PIÙ ALTO ({best_nm})")
    if good:
        r = good[0]
        tl = np.r_[leaves["VERIFICA 1"], leaves.get("VERIFICA 2", np.array([]))]
        detail(test[tl == r["node"]], f"REGOLA MIGLIORE: SE {fmt_rule(r['conds'])}")

    print("\n" + "═" * W)
    a1 = aucs[best_nm].get("VERIFICA 1", 0.5)
    a2 = aucs[best_nm].get("VERIFICA 2", 0.5)
    lift = []
    for k in ("VERIFICA 1", "VERIFICA 2"):
        sel = sets[k][sc[k] >= thr]
        lift.append(p_ok(sel) - base[k] if len(sel) else 0)
    if min(a1, a2) >= 0.58 and min(lift) >= 0.08:
        verdict = "C'È QUALCOSA DI REALE: il punteggio separa svolte e continuazioni anche su dati mai visti."
    elif min(a1, a2) >= 0.54 and min(lift) >= 0.04:
        verdict = "EFFETTO PICCOLO MA PRESENTE: migliora le probabilità di qualche punto, non trasforma il segnale."
    else:
        verdict = "NIENTE DI ROBUSTO: quello che sembra funzionare sulla scoperta non regge sui dati nuovi."
    print(f"VERDETTO · AUC {a1:.3f} / {a2:.3f} · SVOLTE nel 20% migliore: {lift[0] * 100:+.0f} / {lift[1] * 100:+.0f} punti"
          f" rispetto alla base\n  {verdict}")
    print(f"  Volume: {'aggiunge' if min(vol_gain.values()) >= 0.01 else 'non aggiunge'} rispetto a prezzo + mercato.")
    print("═" * W)
    D.to_csv("nxflow_svolta_segnali.csv", index=False)
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti · tutti i segnali con i loro fattori in nxflow_svolta_segnali.csv")


if __name__ == "__main__":
    main()
