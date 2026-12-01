# ============================================================
#  NEXUS — modules/timing.py
#  Il TIMING di NEXUS Flow dentro NEXUS (solo calcolo): ritracciamento, DNA del minimo, triangolo di FINE PANICO,
#  mercato sano, debolezza rispetto al settore. Stesse regole e stesse soglie dell'indicatore TradingView e dei test.
#
#  Regole (candele giornaliere)
#   RITRACCIAMENTO   il titolo è sotto il massimo degli ultimi 3 mesi di almeno 1 "oscillazione mensile tipica"
#                    (volatilità giornaliera degli ultimi 2 anni × √21)
#   DNA DEL MINIMO   6 condizioni di panico di MERCATO (0-6): quota del calo spiegata dal mercato ≥ 31% · VIX nel 13% più alto
#                    dell'anno · candele 5 gg ≥ 1,15× quelle a 50 gg · volume ≥ 0,96× media 50 · indice ≥ 2,5% sotto il massimo
#                    a 3 mesi · un volume ≥ 1,31× media 50 negli ultimi 5 gg
#   FINE PANICO      in ritracciamento + DNA ≥ 4 almeno una volta negli ultimi 10 gg + VIX sceso ≥ 10% dal suo massimo di
#                    5 gg + chiusura sopra il massimo di ieri. Uno per discesa (si riarma dopo un nuovo minimo più basso di
#                    2 oscillazioni giornaliere).
#   MERCATO SANO     indice di riferimento sopra la sua media a 200 giorni
#   TITOLO DEBOLE    nei 20 giorni prima è sceso molto più del suo settore (differenza ≤ −0,83 oscillazioni a 20 giorni)
# ============================================================

import numpy as np
import pandas as pd

VOL_LEN = 504
SECTOR_ETF = {"Technology": "XLK", "Financial Services": "XLF", "Healthcare": "XLV", "Consumer Cyclical": "XLY",
              "Consumer Defensive": "XLP", "Industrials": "XLI", "Energy": "XLE", "Utilities": "XLU",
              "Basic Materials": "XLB", "Communication Services": "XLC", "Real Estate": "XLRE"}

# Numeri dei test (504 titoli S&P 500, 371 S&P 400, 416 europei · 2007-2026 · solo titoli in trend sano).
# Intervalli = minimo e massimo tra i 6 test (3 mercati × 2 periodi), segnali in mercato sano.
RESEARCH = {
    "min2m":   dict(tri=(0.46, 0.57), rnd=(0.24, 0.30), label="Prende il minimo dei 2 mesi successivi (±3 giorni)"),
    "early":   dict(tri=(0.18, 0.27), rnd=(0.44, 0.50), label="Troppo presto: il minimo vero arriva più di 3 giorni dopo"),
    "zone":    dict(tri=(0.30, 0.34), rnd=(0.24, 0.30), label="Prende il minimo vero di tutta la discesa (±3 giorni)"),
    "false":   dict(tri=(0.24, 0.33), rnd=(0.20, 0.25), label="Discesa che non torna al massimo entro un anno"),
}
RESEARCH_WEAK = dict(zone=(0.20, 0.21), false=(0.39, 0.44))        # triangolo con titolo debole rispetto al settore
RESEARCH_TARGETS = ((0.05, 0.90), (0.10, 0.79), (0.20, 0.68))      # obiettivo toccato dopo il triangolo, senza stop
POOL = dict(min2m=0.50, r42=0.042, r126=0.115, more_down=-0.065)   # valori centrali dei test, per stabilizzare i pochi casi del titolo
K_SHRINK = 30


def compute(df, mkt_close, vix_close, sector_close=None):
    """df: OHLCV giornaliero del titolo. Restituisce un DataFrame con le serie del timing, una riga per seduta."""
    d = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    d = d[~d.index.duplicated(keep="last")].sort_index().dropna(subset=["Close"])
    idx = d.index
    o, h, l, c, v = (d[x] for x in ("Open", "High", "Low", "Close", "Volume"))
    mk = pd.Series(mkt_close).astype(float)
    mk = mk[~mk.index.duplicated(keep="last")].sort_index().reindex(idx).ffill()
    vix = pd.Series(vix_close).astype(float)
    vix = vix[~vix.index.duplicated(keep="last")].sort_index().reindex(idx).ffill()
    r = c.pct_change()
    mr = mk.pct_change()
    sig = r.rolling(VOL_LEN, min_periods=VOL_LEN).std()
    osc_m = sig * np.sqrt(21)
    hi63 = h.rolling(63).max()
    dd = 1 - c / hi63
    ddm = dd / osc_m
    pull = (ddm >= 1.0)
    # DNA
    beta = r.rolling(252).cov(mr) / mr.rolling(252).var()
    r10 = c / c.shift(10) - 1
    m10 = mk / mk.shift(10) - 1
    msh = (beta * m10 / r10).where(r10 < 0)
    vix_pct = vix.rolling(252).rank(pct=True)
    atr_r = (h - l).rolling(5).mean() / (h - l).rolling(50).mean()
    v50 = v.rolling(50).mean()
    mk_dd = 1 - mk / mk.rolling(63).max()
    c1, c2, c3 = (msh >= 0.31), (vix_pct >= 0.869), (atr_r >= 1.15)
    c4, c5, c6 = (v / v50 >= 0.961), (mk_dd >= 0.025), (v.rolling(5).max() / v50 >= 1.31)
    dna = sum(x.astype(int) for x in (c1, c2, c3, c4, c5, c6))
    dna_recent = (dna >= 4).rolling(10).max().fillna(0).astype(bool)
    vix_off5 = vix / vix.rolling(5).max()
    up_close = c > h.shift(1)
    cond = (pull & dna_recent & (vix_off5 <= 0.90) & up_close).values
    # uno per discesa
    tri = np.zeros(len(d), bool)
    armed, fp_low = True, np.nan
    lv, sg, pl = l.values, sig.values, pull.values
    for i in range(len(d)):
        if not pl[i]:
            armed = True
            continue
        if not armed and np.isfinite(fp_low) and np.isfinite(sg[i]) and lv[i] < fp_low * (1 - 2 * sg[i]):
            armed = True
        if cond[i] and armed:
            tri[i] = True
            armed, fp_low = False, lv[i]
    sma200 = c.rolling(200).mean()
    out = pd.DataFrame({
        "close": c, "high": h, "low": l, "pull": pull, "dd": dd, "ddm": ddm, "dna": dna,
        "c_mkt": c1, "c_vix": c2, "c_range": c3, "c_vol": c4, "c_mktdd": c5, "c_climax": c6,
        "vix": vix, "vix_pct": vix_pct, "vix_off5": vix_off5, "tri": tri,
        "mkt_ok": mk > mk.rolling(200).mean(), "trend_ok": (c > sma200) & (sma200 > sma200.shift(21)),
        "sig": sig, "hi63": hi63,
    }, index=idx)
    if sector_close is not None and len(sector_close) > 100:
        sc = pd.Series(sector_close).astype(float)
        sc = sc[~sc.index.duplicated(keep="last")].sort_index().reindex(idx).ffill()
        rel = (np.log(c / c.shift(20)) - np.log(sc / sc.shift(20))) / (sig * np.sqrt(20))
        out["rel_sec"] = rel
        out["weak"] = rel <= -0.83
    else:
        out["rel_sec"] = np.nan
        out["weak"] = False
    return out


def _forward(T, j):
    """Cosa è successo dopo la seduta j (None se il futuro non c'è ancora)."""
    c, l, h = T["close"].values, T["low"].values, T["high"].values
    n = len(c)
    px = c[j]
    row = {}
    for hh in (21, 42, 126):
        row[f"r{hh}"] = c[j + hh] / px - 1 if j + hh < n else np.nan
    if j + 42 < n:
        a, b = max(0, j - 3), j + 43
        jm = a + int(np.argmin(l[a:b]))
        row["min2m"] = float(abs(jm - j) <= 3)
        row["more_down"] = l[j + 1:j + 43].min() / px - 1
    else:
        row["min2m"], row["more_down"] = np.nan, np.nan
    if j + 126 < n:
        mx = h[j + 1:j + 127].max() / px - 1
        row["t5"], row["t10"], row["t20"] = float(mx >= 0.05), float(mx >= 0.10), float(mx >= 0.20)
        row["max_up"] = mx
    else:
        row["t5"] = row["t10"] = row["t20"] = row["max_up"] = np.nan
    return row


def history(T):
    """Tutti i triangoli passati del titolo con l'esito, e il confronto con un giorno qualsiasi di ritracciamento."""
    idx = np.flatnonzero(T["tri"].values)
    rows = []
    for j in idx:
        row = dict(date=T.index[j], price=T["close"].iloc[j], dd=T["dd"].iloc[j], dna=int(T["dna"].iloc[max(0, j - 9):j + 1].max()),
                   mkt_ok=bool(T["mkt_ok"].iloc[j]), weak=bool(T["weak"].iloc[j]))
        row.update(_forward(T, j))
        rows.append(row)
    H = pd.DataFrame(rows)
    pj = np.flatnonzero(T["pull"].values)
    pj = pj[pj < len(T) - 127][::3]                                # un giorno su tre di ritracciamento, per confronto
    base = pd.DataFrame([_forward(T, j) for j in pj]) if len(pj) else pd.DataFrame()
    return H, base


def blend(own_mean, n, pool, k=K_SHRINK):
    """Stima stabilizzata: con pochi casi del titolo conta soprattutto il valore dei test, con molti il titolo."""
    if n <= 0 or own_mean is None or not np.isfinite(own_mean):
        return pool
    return (n * own_mean + k * pool) / (n + k)


def state(T):
    """Fotografia di oggi."""
    last = T.iloc[-1]
    tri_idx = np.flatnonzero(T["tri"].values)
    days_since = int(len(T) - 1 - tri_idx[-1]) if len(tri_idx) else None
    in_pull = bool(last["pull"])
    # da quanti giorni dura il ritracciamento e minimo della discesa in corso
    pl = T["pull"].values
    k = len(pl) - 1
    while k >= 0 and pl[k]:
        k -= 1
    dur = len(pl) - 1 - k if in_pull else 0
    low_leg = float(T["low"].iloc[k + 1:].min()) if in_pull else np.nan
    dna_now = int(last["dna"]) if np.isfinite(last["dna"]) else 0
    dna10 = int(np.nanmax(T["dna"].iloc[-10:].values)) if len(T) >= 10 else dna_now
    need = []
    if in_pull and not (days_since is not None and days_since <= 5):
        if dna10 < 4:
            need.append(f"panico di mercato (DNA ≥ 4 negli ultimi 10 giorni: ora il massimo è {dna10})")
        if not (last["vix_off5"] <= 0.90):
            need.append(f"VIX in calo di almeno il 10% dal suo picco di 5 giorni (ora {(1 - last['vix_off5']) * 100:.0f}%)")
        need.append("una chiusura sopra il massimo del giorno prima")
    return dict(in_pull=in_pull, dd=float(last["dd"]), ddm=float(last["ddm"]) if np.isfinite(last["ddm"]) else np.nan,
                dur=dur, low_leg=low_leg, dna=dna_now, dna10=dna10,
                conds=[("Calo spiegato dal mercato", bool(last["c_mkt"])), ("VIX nel 13% più alto dell'anno", bool(last["c_vix"])),
                       ("Candele più larghe del normale", bool(last["c_range"])), ("Volume sopra la media", bool(last["c_vol"])),
                       ("Indice ≥ 2,5% sotto il massimo a 3 mesi", bool(last["c_mktdd"])), ("Picco di volume negli ultimi 5 giorni", bool(last["c_climax"]))],
                vix=float(last["vix"]), vix_pct=float(last["vix_pct"]) if np.isfinite(last["vix_pct"]) else np.nan,
                mkt_ok=bool(last["mkt_ok"]), trend_ok=bool(last["trend_ok"]), weak=bool(last["weak"]),
                rel_sec=float(last["rel_sec"]) if np.isfinite(last["rel_sec"]) else np.nan,
                tri_today=bool(last["tri"]), days_since_tri=days_since,
                last_tri_date=T.index[tri_idx[-1]] if len(tri_idx) else None,
                last_tri_price=float(T["close"].iloc[tri_idx[-1]]) if len(tri_idx) else None,
                need=need, hi63=float(last["hi63"]), pull_level=float(last["hi63"] * (1 - last["sig"] * np.sqrt(21))) if np.isfinite(last["sig"]) else np.nan)
