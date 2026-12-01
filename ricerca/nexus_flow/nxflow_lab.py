"""
NEXUS Flow Lab — trova la regola di ingresso sui minimi con il vantaggio statistico più solido.

Cosa fa:
  1. Scarica TUTTE le azioni dell'S&P 500 (prezzi giornalieri 10 anni + candele a 60 minuti degli ultimi 2 anni).
     I dati vengono salvati su disco: le volte successive non si riscaricano (cartella nxlab_cache).
  2. Ricostruisce esattamente gli stessi dati dell'indicatore TradingView: delta, CVD, linea di assorbimento,
     esaurimento dei venditori, zona di sconto, fase di accumulo
  3. Prova ~160 regole di ingresso diverse e, per ognuna, misura sui 40 giorni dopo l'ingresso la DISTRIBUZIONE
     completa degli esiti: quanti ingressi su 100 sono arrivati a +5%, +10%, +15%, +20%, +30%, +50%, con la media
     di ogni fascia, e quanto sono scesi dopo l'ingresso (precisione sul minimo),
     sempre CONFRONTATO con l'entrare in un giorno qualsiasi sullo stesso titolo (il "vantaggio")
  4. Separa il passato (fino al 2021) dal periodo recente (dal 2022): una regola vale solo se il vantaggio
     c'è in ENTRAMBI i periodi
  5. Affidabilità calcolata per MESE: i crolli di mercato fanno scattare segnali su centinaia di titoli lo stesso
     giorno (marzo 2020…). Contarli come centinaia di prove indipendenti gonferebbe i risultati: li raggruppiamo.

Uso (dalla cartella NEXUS, con il venv attivo):
    python3 nxflow_lab.py            → tutto l'S&P 500 (la prima volta 15-30 minuti per scaricare i dati)
    python3 nxflow_lab.py --rapido   → 45 titoli rappresentativi (pochi minuti)
Alla fine stampa classifica e distribuzione e salva due file CSV con tutti i risultati.
"""

import io
import itertools
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    import yfinance as yf
except ImportError:
    sys.exit("Manca yfinance: attiva il venv di NEXUS (source venv/bin/activate)")

QUICK = ["AAPL", "MSFT", "NVDA", "AMD", "MU", "AVGO", "QCOM", "INTC", "TXN", "AMAT", "LRCX", "META", "GOOGL",
         "AMZN", "NFLX", "CRM", "ADBE", "ORCL", "CSCO", "TSLA", "WMT", "PEP", "KO", "PG", "COST", "MCD", "JNJ",
         "UNH", "LLY", "PFE", "ABBV", "MRK", "JPM", "BAC", "V", "MA", "CAT", "GE", "HON", "XOM", "CVX", "DIS",
         "NKE", "SBUX", "HD"]
H = 40                      # orizzonte: 40 giorni di borsa (~2 mesi)
SPLIT = "2022-01-01"        # passato / periodo recente
MIN_EVENTS = 60             # una regola con meno ingressi di così non è affidabile (S&P 500: soglia alta)
MIN_EDGE = 0.02             # vantaggio minimo che conta davvero: +2 punti % tra salita in più e discesa in meno
MIN_T = 2.0                 # affidabilità minima in ENTRAMBI i periodi
# Perché serve anche MIN_EDGE: con l'S&P 500 gli ingressi sono migliaia e anche un vantaggio minuscolo (+0,3%)
# diventa "statisticamente significativo". Provato su dati completamente casuali: la regola migliore su 160
# arriva a t≈3 con un vantaggio di +0,4%, cioè niente. Per i tuoi soldi conta che il vantaggio sia GRANDE e STABILE.
CACHE = "nxlab_cache"


# ══════════════════════════════════════════════════════════════════
#  UNIVERSO E DATI
# ══════════════════════════════════════════════════════════════════
def sp500():
    """Componenti attuali dell'S&P 500 da Wikipedia; se non raggiungibile, i 45 titoli rappresentativi."""
    try:
        import requests
        from bs4 import BeautifulSoup
        html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                            headers={"User-Agent": "Mozilla/5.0"}, timeout=25).text
        table = BeautifulSoup(html, "html.parser").find("table", {"id": "constituents"})
        syms = [tr.find_all("td")[0].get_text(strip=True).replace(".", "-") for tr in table.find_all("tr")[1:] if tr.find_all("td")]
        if len(syms) > 400:
            return syms
    except Exception as e:
        print(f"  Wikipedia non raggiungibile ({e}): uso i 45 titoli rappresentativi")
    return QUICK


def _flat_one(df):
    idx = pd.to_datetime(df.index)
    df.index = idx.tz_localize(None) if getattr(idx, "tz", None) is not None else idx
    return df


def _batch(tickers, **kw):
    """Scarica a blocchi; restituisce {ticker: DataFrame OHLCV}."""
    out = {}
    for i in range(0, len(tickers), 50):
        chunk = tickers[i:i + 50]
        for attempt in range(3):
            try:
                df = yf.download(chunk, group_by="ticker", auto_adjust=True, progress=False, threads=True, **kw)
                break
            except Exception:
                time.sleep(5)
                df = None
        if df is None or df.empty:
            continue
        for t in chunk:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                sub = _flat_one(sub.dropna(how="all"))
                if len(sub):
                    out[t] = sub
            except Exception:
                pass
        print(f"    {min(i + 50, len(tickers))}/{len(tickers)}", end="\r")
        time.sleep(1)
    print()
    return out


def load_all(tickers):
    os.makedirs(CACHE, exist_ok=True)
    key = os.path.join(CACHE, f"dati_{len(tickers)}_{pd.Timestamp.today():%Y%m%d}.pkl")
    if os.path.exists(key):
        print("  dati già scaricati oggi: li riuso dal disco")
        with open(key, "rb") as fh:
            return pickle.load(fh)
    print("  prezzi giornalieri (10 anni)…")
    daily = _batch(tickers, period="10y", interval="1d")
    print("  candele a 60 minuti (ultimi 730 giorni)…")
    hourly = _batch(tickers, period="730d", interval="60m")
    raw = {}
    for t, d in daily.items():
        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
        d = d[d["Volume"] > 0]
        if len(d) < 400:
            continue
        real = pd.Series(np.nan, index=d.index)
        h = hourly.get(t)
        if h is not None and len(h):
            h = h[["Open", "Close", "Volume"]].dropna()
            dirn = np.sign(h["Close"] - h["Open"])
            dirn = dirn.where(dirn != 0, np.sign(h["Close"] - h["Close"].shift(1))).fillna(0)
            day = h.index.normalize()
            buy = (h["Volume"] * ((dirn > 0) + 0.5 * (dirn == 0))).groupby(day).sum()
            tot = h["Volume"].groupby(day).sum()
            frac = (buy / tot.replace(0, np.nan)).reindex(d.index.normalize())
            frac.index = d.index
            real = frac
        raw[t] = (d, real)
    with open(key, "wb") as fh:
        pickle.dump(raw, fh)
    return raw


# ══════════════════════════════════════════════════════════════════
#  STESSE FORMULE DELL'INDICATORE
# ══════════════════════════════════════════════════════════════════
def zs(x, n):
    return (x - x.rolling(n).mean()) / x.rolling(n).std()


def ema(x, n):
    return x.ewm(span=n, adjust=False).mean()


def features(d, realfrac, use_real):
    h, l, c, v = (d[k] for k in ("High", "Low", "Close", "Volume"))
    rng = (h - l).replace(0, np.nan)
    clv = ((c - l) / rng).fillna(0.5)
    frac = realfrac.where(realfrac.notna(), clv) if use_real else clv
    delta = (2 * frac - 1) * v
    f = pd.DataFrame(index=d.index)
    f["real"] = realfrac.notna()
    f["delta"] = delta
    f["rvol"] = v / v.rolling(20).mean().shift(1)
    f["dz"] = zs(delta / v, 50)
    hist = delta.rolling(21).sum()
    histS = hist / hist.rolling(50).std()
    cvd = delta.cumsum()
    osc = (zs(ema(cvd, 14), 14) - zs(ema(c, 14), 14)) * (v / ema(v, 50))
    spike = osc < osc.rolling(50).mean() - 2.0 * osc.rolling(50).std()
    f["accum"] = delta.rolling(126).sum() > 0
    f["disc"] = 1 - c / h.rolling(60).max()
    f["volH"] = np.log(c / c.shift(1)).rolling(250).std() * np.sqrt(60)
    atLow = l <= l.rolling(10).min()
    f["ex_spike"] = atLow & spike
    f["ex_flowdiv"] = atLow & (histS > histS.rolling(10).min().shift(1) + 0.25)
    f["ex_climax"] = atLow & (f["rvol"] >= 2.5) & (clv >= 0.4)
    f["revBar"] = c > h.shift(1)
    # esiti nei 40 giorni dopo la chiusura del giorno del segnale
    fut_hi = h[::-1].rolling(H, min_periods=H).max()[::-1].shift(-1)
    fut_lo = l[::-1].rolling(H, min_periods=H).min()[::-1].shift(-1)
    f["mfe"] = fut_hi / c - 1                    # massimo guadagno toccato
    f["mae"] = fut_lo / c - 1                    # discesa massima dopo l'ingresso
    f["near"] = (c <= np.minimum(fut_lo, l) * 1.03).astype(float)
    f["r40"] = c.shift(-H) / c - 1
    # volatilità del momento: dopo una discesa QUALSIASI ingresso fa escursioni più ampie,
    # quindi il vantaggio si misura anche in unità di volatilità
    f["sig"] = np.log(c / c.shift(1)).rolling(60).std() * np.sqrt(H)
    f["mfe_n"] = f["mfe"] / f["sig"]
    f["mae_n"] = f["mae"] / f["sig"]
    f = f.dropna(subset=["volH", "r40", "sig", "mfe", "mae", "dz"])
    if use_real:
        f = f[f["real"]]
    return f


METRICS = ["mfe", "mae", "near", "r40", "mfe_n", "mae_n"]


def pack(f):
    """Array numpy pronti per provare le regole velocemente."""
    p = {k: f[k].values for k in ["disc", "volH", "accum", "ex_spike", "ex_flowdiv", "ex_climax", "delta", "dz", "rvol", "revBar"]}
    p["idx"] = f.index
    p["out"] = f[METRICS].values
    p["base"] = np.nanmean(p["out"], axis=0)
    return p


# ══════════════════════════════════════════════════════════════════
#  REGOLE
# ══════════════════════════════════════════════════════════════════
def rule_signal(p, disc_mult, phase, exh, trigger, dz_thr, rvol_thr, win=10):
    n = len(p["disc"])
    zone = p["disc"] >= np.maximum(0.03, disc_mult * p["volH"]) if disc_mult > 0 else np.ones(n, bool)
    ph = p["accum"] if phase else np.ones(n, bool)
    comp = {"spike": p["ex_spike"], "flowdiv": p["ex_flowdiv"], "climax": p["ex_climax"],
            "qualsiasi": p["ex_spike"] | p["ex_flowdiv"] | p["ex_climax"]}[exh]
    ex = zone & ph & comp
    if trigger == "punto":
        sig_idx = np.flatnonzero(ex)
    else:
        rev = (p["delta"] > 0) & (p["dz"] > dz_thr) & (p["rvol"] >= rvol_thr) & p["revBar"] & ph & ~ex
        rev_idx = np.flatnonzero(rev)
        ex_idx = np.flatnonzero(ex)
        sig_idx = []
        for j, e in enumerate(ex_idx):
            end = e + win
            if j + 1 < len(ex_idx):
                end = min(end, ex_idx[j + 1] - 1)          # un nuovo esaurimento riarma la finestra
            k = np.searchsorted(rev_idx, e + 1)
            if k < len(rev_idx) and rev_idx[k] <= end:
                sig_idx.append(rev_idx[k])
        sig_idx = np.array(sorted(set(sig_idx)), dtype=int)
    keep, last = [], -10 ** 9                              # niente doppioni: un ingresso ogni 10 giorni al massimo
    for i in sig_idx:
        if i - last > 10:
            keep.append(i)
            last = i
    return np.array(keep, dtype=int)


GRID = list(itertools.product([0.0, 0.3, 0.4, 0.6], [False, True], ["spike", "flowdiv", "climax", "qualsiasi"],
                              ["punto", "inversione"], [0.5, 1.0], [1.0, 1.2]))
GRID = [g for g in GRID if not (g[3] == "punto" and (g[4], g[5]) != (0.5, 1.0))]
MFE_BINS = [-np.inf, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, np.inf]
MFE_LBL = ["< +5%", "+5–10%", "+10–15%", "+15–20%", "+20–30%", "+30–50%", "> +50%"]
MAE_BINS = [-np.inf, -0.20, -0.12, -0.07, -0.03, np.inf]
MAE_LBL = ["oltre −20%", "−12/−20%", "−7/−12%", "−3/−7%", "meno di −3%"]


def events(packs, g):
    rows = []
    for t, p in packs.items():
        ii = rule_signal(p, *g)
        if len(ii) == 0:
            continue
        o = p["out"][ii]
        df = pd.DataFrame(o, columns=METRICS, index=p["idx"][ii])
        for k, m in enumerate(METRICS):
            df[m + "_x"] = o[:, k] - p["base"][k]
        df["ticker"] = t
        rows.append(df)
    return pd.concat(rows) if rows else pd.DataFrame()


def tstat_month(score):
    """Affidabilità con gli ingressi raggruppati per mese (i segnali dello stesso mese non sono prove indipendenti)."""
    s = score.dropna()
    if len(s) < 3:
        return np.nan
    m = s.groupby(s.index.to_period("M")).mean()
    if len(m) < 6 or m.std() == 0:
        return np.nan
    return m.mean() / (m.std() / np.sqrt(len(m)))


def evaluate(packs):
    rows = []
    for gi, g in enumerate(GRID):
        if gi % 20 == 0:
            print(f"    regola {gi + 1}/{len(GRID)}", end="\r")
        ev = events(packs, g)
        row = dict(zona=g[0], fase_accumulo=g[1], esaurimento=g[2], ingresso=g[3], dz=g[4], rvol=g[5])
        for per in ("past", "recent"):
            if len(ev):
                e = ev[ev.index < SPLIT] if per == "past" else ev[ev.index >= SPLIT]
            else:
                e = ev
            row[f"n_{per}"] = len(e)
            row[f"titoli_{per}"] = e["ticker"].nunique() if len(e) else 0
            for mt in METRICS:
                row[f"{mt}_{per}"] = e[mt].mean() if len(e) else np.nan
                row[f"{mt}_x_{per}"] = e[mt + "_x"].mean() if len(e) else np.nan
            sc = (e["mfe_n_x"] + e["mae_n_x"]) if len(e) else pd.Series(dtype=float)
            row[f"t_{per}"] = tstat_month(sc) if len(sc) else np.nan
            row[f"edge_{per}"] = (e["mfe_x"] + e["mae_x"]).mean() if len(e) else np.nan    # in punti %
        rows.append(row)
    print()
    return pd.DataFrame(rows)


def show(df, title, both):
    print("\n" + "═" * 112)
    print(title)
    print("═" * 112)
    if both:
        ok = df[(df.n_past >= MIN_EVENTS) & (df.n_recent >= MIN_EVENTS)].copy()
        ok["t_min"] = ok[["t_past", "t_recent"]].min(axis=1)
        ok["edge_min"] = ok[["edge_past", "edge_recent"]].min(axis=1)
    else:
        ok = df[df.n_recent >= MIN_EVENTS].copy()
        ok["t_min"] = ok["t_recent"]
        ok["edge_min"] = ok["edge_recent"]
    if ok.empty:
        print("Nessuna regola con abbastanza ingressi.")
        return ok
    ok["valida"] = (ok["t_min"] >= MIN_T) & (ok["edge_min"] >= MIN_EDGE)
    nv = int(ok["valida"].sum())
    if nv:
        print(f"✅ {nv} regole superano TUTTI i criteri (affidabilità ≥ {MIN_T} e vantaggio ≥ +{MIN_EDGE * 100:.0f} punti"
              f"{' in entrambi i periodi' if both else ''}). Classifica per vantaggio nel periodo peggiore:")
        ok = ok[ok["valida"]].sort_values("edge_min", ascending=False).head(12)
    else:
        print(f"❌ NESSUNA regola supera i criteri (affidabilità ≥ {MIN_T} e vantaggio ≥ +{MIN_EDGE * 100:.0f} punti"
              f"{' in entrambi i periodi' if both else ''}). Le migliori, solo per riferimento:")
        ok = ok.sort_values("t_min", ascending=False).head(12)
    hdr = f"{'#':>2} {'zona':>4} {'acc':>3} {'esaurimento':>11} {'ingresso':>10} {'dz':>3} {'rvol':>4} │"
    if both:
        hdr += f" {'n':>5} {'t':>4} {'vant.':>6} │"
    hdr += f" {'n':>5} {'t':>4} {'vant.':>6} {'max salita':>11} {'vs base':>8} {'discesa':>8} {'vs base':>8} {'rend40':>7} {'vs base':>8}"
    print(hdr)
    for i, (_, r) in enumerate(ok.iterrows(), 1):
        line = f"{i:>2} {r.zona:>4.1f} {('sì' if r.fase_accumulo else 'no'):>3} {r.esaurimento:>11} {r.ingresso:>10} {r.dz:>3.1f} {r.rvol:>4.1f} │"
        if both:
            line += f" {int(r.n_past):>5} {r.t_past:>4.1f} {r.edge_past * 100:>+5.1f} │"
        line += (f" {int(r.n_recent):>5} {r.t_recent:>4.1f} {r.edge_recent * 100:>+5.1f} {r.mfe_recent * 100:>+10.1f}% {r.mfe_x_recent * 100:>+7.1f}"
                 f" {r.mae_recent * 100:>+7.1f}% {r.mae_x_recent * 100:>+7.1f} {r.r40_recent * 100:>+6.1f}% {r.r40_x_recent * 100:>+7.1f}")
        print(line)
    return ok


def distribution(packs, frames, g, label):
    ev = events(packs, g)
    if ev.empty:
        return
    base = pd.concat([f[METRICS] for f in frames.values()])

    def dist(x, bins, lbl):
        cat = pd.cut(x, bins=bins, labels=lbl)
        cnt = cat.value_counts(normalize=True).reindex(lbl).fillna(0) * 100
        avg = x.groupby(cat).mean().reindex(lbl) * 100
        return cnt, avg

    print(f"\n── Distribuzione degli esiti · {label} · {len(ev)} ingressi su {ev['ticker'].nunique()} titoli ──")
    print("Massimo guadagno raggiunto entro 40 giorni (su 100 ingressi):")
    print(f"  {'fascia':>11} │ {'segnale':>8} {'media':>7} │ {'giorno qualsiasi':>16}")
    c1, a1 = dist(ev["mfe"], MFE_BINS, MFE_LBL)
    c0, _ = dist(base["mfe"], MFE_BINS, MFE_LBL)
    for lb in MFE_LBL:
        print(f"  {lb:>11} │ {c1[lb]:>7.0f}  {('—' if pd.isna(a1[lb]) else f'{a1[lb]:+.0f}%'):>7} │ {c0[lb]:>15.0f}")
    print("Discesa massima dopo l'ingresso (su 100 ingressi):")
    c1, a1 = dist(ev["mae"], MAE_BINS, MAE_LBL)
    c0, _ = dist(base["mae"], MAE_BINS, MAE_LBL)
    for lb in MAE_LBL:
        print(f"  {lb:>11} │ {c1[lb]:>7.0f}  {('—' if pd.isna(a1[lb]) else f'{a1[lb]:+.0f}%'):>7} │ {c0[lb]:>15.0f}")
    q = ev["mfe"].quantile([0.25, 0.5, 0.75]) * 100
    print(f"  un ingresso su 4 sale meno di {q[0.25]:+.0f}% · la metà almeno {q[0.5]:+.0f}% · uno su 4 oltre {q[0.75]:+.0f}%")
    yrs = ev.groupby(ev.index.year)["mfe_x"].agg(["count", "mean"])
    print("  per anno (ingressi · vantaggio medio sul massimo guadagno): "
          + " · ".join(f"{y} {int(r['count'])}/{r['mean'] * 100:+.1f}" for y, r in yrs.iterrows()))


def main():
    t0 = time.time()
    tickers = QUICK if "--rapido" in sys.argv else sp500()
    print(f"Universo: {len(tickers)} titoli")
    raw = load_all(tickers)
    print(f"Dati validi per {len(raw)} titoli. Calcolo gli indicatori…")
    est = {t: features(d, r, False) for t, (d, r) in raw.items()}
    rea = {t: features(d, r, True) for t, (d, r) in raw.items()}
    rea = {t: f for t, f in rea.items() if len(f) >= 100}
    pE = {t: pack(f) for t, f in est.items() if len(f) > 300}
    pR = {t: pack(f) for t, f in rea.items()}
    print(f"Provo {len(GRID)} regole · A) 10 anni, delta stimato…")
    A = evaluate(pE)
    print(f"Provo {len(GRID)} regole · B) 2 anni, delta vero…")
    B = evaluate(pR)
    A.to_csv("nxflow_lab_risultati_10anni.csv", index=False)
    B.to_csv("nxflow_lab_risultati_deltavero.csv", index=False)
    print("\nLEGENDA")
    print("  max salita = massimo guadagno toccato entro 40 giorni · discesa = quanto scende al peggio dopo l'ingresso")
    print("  vs base    = differenza rispetto a entrare in un giorno qualsiasi dello stesso titolo (punti %)")
    print("  t          = affidabilità del vantaggio (salire di più E scendere di meno, in unità di volatilità),")
    print("               calcolata per mese: sopra 2 difficilmente è fortuna · tra 1 e 2 promettente · sotto 1 rumore")
    print("  vant.      = vantaggio totale in punti %: salita in più + discesa in meno rispetto a un giorno qualsiasi")
    print(f"  Una regola è VALIDA solo con affidabilità ≥ {MIN_T} E vantaggio ≥ +{MIN_EDGE * 100:.0f} punti (in entrambi i periodi per la A)")
    okA = show(A, "A) 10 ANNI, delta stimato · passato (fino al 2021) │ recente (dal 2022) · classifica sul periodo peggiore", True)
    okB = show(B, "B) ULTIMI 2 ANNI, delta vero dalle candele a 60 minuti (come su TradingView)", False)
    for ok, packs, frames, lab in ((okA, pE, est, "migliore regola A"), (okB, pR, rea, "migliore regola B")):
        if ok is not None and len(ok):
            r = ok.iloc[0]
            distribution(packs, frames, (r.zona, bool(r.fase_accumulo), r.esaurimento, r.ingresso, r.dz, r.rvol), lab)
    print(f"\nFatto in {(time.time() - t0) / 60:.1f} minuti. Risultati completi nei due file CSV nella cartella NEXUS.")


if __name__ == "__main__":
    main()
