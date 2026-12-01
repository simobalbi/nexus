"""
NEXUS Flow 2 · FASE 1 — protocollo di ricerca pre-registrato sui minimi di mercato
===================================================================================
Obiettivo: capire quali ingredienti, scelti PRIMA di guardare i risultati e con una ragione economica, aiutano davvero
a entrare vicino ai minimi su candele GIORNALIERE, SETTIMANALI e MENSILI, e se l'effetto è generale.

Regole del protocollo (non si cambiano dopo aver visto i numeri):
  · tutte le soglie sono in UNITÀ DI VOLATILITÀ dello strumento (valgono uguali su ogni mercato e ogni scala)
  · tre insiemi: SVILUPPO 1990-2010 · VALIDAZIONE 2011-2018 · MAI VISTO 2019-oggi + mercati non USA (SIGILLATO in fase 1)
  · ogni candidato è confrontato con la BASE: un giorno qualsiasi dello stesso ribasso (stessa scala, stesso periodo)
  · le statistiche sono raggruppate per EPISODIO di ribasso (non si contano 10 volte gli stessi giorni)
  · un candidato passa la fase 1 solo se batte la base con lo stesso segno in sviluppo E in validazione
    su almeno 2 scale su 3, con t ≥ 2 nel complesso (soglia severa t ≥ 3 riportata a parte, Harvey-Liu-Zhu)

Uso (dalla cartella NEXUS, con l'ambiente attivo):   python ricerca/nxflow2/nxflow2.py
Scarica i dati una volta sola (cartella cache accanto allo script) e stampa un riepilogo da copiare.
"""
import os, sys, json, math, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)

# ═══════════════════════════════ PRE-REGISTRAZIONE ═══════════════════════════════
DEV = ("1990-01-01", "2010-12-31")
VAL = ("2011-01-01", "2018-12-31")
HOLD = ("2019-01-01", "2100-01-01")          # sigillato in fase 1
US = ["^GSPC", "^NDX", "^DJI", "^RUT", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU"]
NON_US = ["^STOXX50E", "^GDAXI", "FTSEMIB.MI", "^FCHI", "^FTSE", "^N225", "^HSI", "EEM", "EWZ", "EWJ"]   # solo fase finale
TF = {  # barre al mese, finestra volatilità, massimo di riferimento, media lunga, orizzonte, ritorno breve, finestra "recente"
    "D": dict(bpm=21, vol=504, peak=63, ma=200, hz=63, short=5, rec=10, fwd=[21, 63, 126, 252]),
    "W": dict(bpm=52 / 12, vol=104, peak=26, ma=40, hz=26, short=2, rec=3, fwd=[4, 13, 26, 52]),
    "M": dict(bpm=1, vol=36, peak=12, ma=10, hz=12, short=1, rec=2, fwd=[1, 3, 6, 12]),
}
K_DD = 1.5        # ribasso: almeno 1,5 oscillazioni mensili sotto il massimo di riferimento
END_DD = 0.25     # fine episodio: torna entro 0,25 oscillazioni dal massimo
REARM = 1.0       # nuovo segnale nello stesso episodio solo dopo un minimo più basso di 1 oscillazione
TB_UP, TB_DN = 2.0, 1.5   # tre barriere: obiettivo +2, stop −1,5 oscillazioni mensili, scadenza = orizzonte
COST = 0.001

CANDIDATES = {
    "C1 primo giorno del ribasso": "la regola ingenua 'compra appena scende'",
    "C2 capitolazione (crollo breve ≤ −2σ)": "vendite forzate concentrate in pochi giorni (Jegadeesh 1990, Lehmann 1990)",
    "C3 inversione di prezzo": "nuovo minimo negli ultimi 3 periodi e chiusura sopra il massimo del periodo prima",
    "C4 capitolazione + inversione": "C2 recente e poi C3: le vendite forzate finiscono e il prezzo gira",
    "C5 fine panico VIX": "VIX nel 20% più alto dell'anno di recente, poi −10% dal picco e chiusura sopra il massimo precedente",
    "C6 fine panico VIX + trend lungo": "C5 solo se il trend di lungo periodo è positivo (Moskowitz-Ooi-Pedersen 2012)",
    "C7 fine stress del credito": "spread high yield nel 20% più alto dell'anno di recente, poi −5% dal picco, e prezzo che gira",
    "C8 climax di volume + inversione": "volume ≥ 2σ sopra la norma negli ultimi 3 periodi e poi inversione",
    "C9 indice di panico (pesi uguali) + inversione": "media semplice di 4 misure di panico nel 20% più alto e inversione",
}


# ═══════════════════════════════ DATI ═══════════════════════════════
def _yf(t):
    f = os.path.join(CACHE, t.replace("^", "_").replace(".", "_") + ".pkl")
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < 7 * 86400:
        return pd.read_pickle(f)
    import yfinance as yf
    d = yf.download(t, start="1985-01-01", auto_adjust=True, progress=False, threads=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    d.to_pickle(f)
    return d


def _fred(sid):
    f = os.path.join(CACHE, sid + ".pkl")
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < 7 * 86400:
        return pd.read_pickle(f)
    import io, requests
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=30)
    s = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True).iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.to_pickle(f)
    return s


def resample(d, tf):
    if tf == "D":
        return d
    rule = "W-FRI" if tf == "W" else "ME"
    o = d.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    return o.dropna(subset=["Close"])


# ═══════════════════════════════ INGREDIENTI (solo dati noti alla chiusura) ═══════════════════════════════
def features(d, tf, vix, hy):
    p = TF[tf]
    f = pd.DataFrame(index=d.index)
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"].replace(0, np.nan)
    lr = np.log(c).diff()
    sig_bar = lr.rolling(p["vol"], min_periods=p["vol"] // 2).std()
    f["sig_m"] = sig_bar * math.sqrt(p["bpm"])
    peak = h.rolling(p["peak"], min_periods=1).max()
    f["dd"] = (np.log(c) - np.log(peak)) / f["sig_m"]
    f["short_z"] = (np.log(c) - np.log(c.shift(p["short"]))) / (sig_bar * math.sqrt(p["short"]))
    ma = c.rolling(p["ma"], min_periods=p["ma"]).mean()
    f["trend_up"] = (c > ma) & (ma > ma.shift(p["short"] * 4))
    lv = np.log(v)
    vw = max(p["vol"] // 2, 24)
    f["vol_z"] = (lv - lv.rolling(vw, min_periods=12).mean()) / lv.rolling(vw, min_periods=12).std()
    low3 = l.rolling(3).min()
    f["new_low3"] = low3 <= l.rolling(p["peak"], min_periods=1).min()
    f["rev"] = f["new_low3"] & (c > h.shift(1))
    f["close"], f["low"] = c, l
    # mercato: VIX e credito, allineati alla scala
    if vix is not None:
        vx = (vix["Close"] if tf == "D" else vix["Close"].resample("W-FRI" if tf == "W" else "ME").last()).reindex(d.index, method="ffill")
        win = {"D": 252, "W": 52, "M": 12}[tf]
        f["vix_pct"] = vx.rolling(win, min_periods=win // 2).rank(pct=True)
        f["vix_hot_rec"] = (f["vix_pct"] >= 0.8).rolling(p["rec"], min_periods=1).max().astype(bool)
        f["vix_off_peak"] = vx / vx.rolling(max(p["short"], 2), min_periods=1).max() - 1
    if hy is not None:
        hs = hy.resample({"D": "B", "W": "W-FRI", "M": "ME"}[tf]).last().reindex(d.index, method="ffill")
        win = {"D": 252, "W": 52, "M": 12}[tf]
        f["hy_pct"] = hs.rolling(win, min_periods=win // 2).rank(pct=True)
        f["hy_hot_rec"] = (f["hy_pct"] >= 0.8).rolling(p["rec"], min_periods=1).max().astype(bool)
        f["hy_off_peak"] = hs / hs.rolling(max(p["short"], 2), min_periods=1).max() - 1
    return f


def episodes(f):
    """Episodio di ribasso: inizia quando dd ≤ −K_DD, finisce quando dd ≥ −END_DD."""
    ep = np.full(len(f), -1)
    cur, k = -1, -1
    dd = f["dd"].values
    for i in range(len(f)):
        if np.isnan(dd[i]):
            continue
        if cur < 0 and dd[i] <= -K_DD:
            k += 1
            cur = k
        elif cur >= 0 and dd[i] >= -END_DD:
            cur = -1
        ep[i] = cur
    f["ep"] = ep
    f["ep_low"] = f.groupby("ep")["low"].transform("min").where(f["ep"] >= 0)
    return f


def raw_signals(f, panic_cut):
    s = {}
    inep = f["ep"] >= 0
    first = inep & (f["ep"] != f["ep"].shift(1))
    s["C1 primo giorno del ribasso"] = first
    cap = f["short_z"] <= -2
    s["C2 capitolazione (crollo breve ≤ −2σ)"] = cap
    s["C3 inversione di prezzo"] = f["rev"]
    s["C4 capitolazione + inversione"] = cap.rolling(3, min_periods=1).max().astype(bool) & f["rev"]
    if "vix_pct" in f:
        c5 = f["vix_hot_rec"] & (f["vix_off_peak"] <= -0.10) & f["rev_up"]
        s["C5 fine panico VIX"] = c5
        s["C6 fine panico VIX + trend lungo"] = c5 & f["trend_up"].shift(1).fillna(False)
    if "hy_pct" in f:
        s["C7 fine stress del credito"] = f["hy_hot_rec"] & (f["hy_off_peak"] <= -0.05) & f["rev_up"]
    s["C8 climax di volume + inversione"] = (f["vol_z"] >= 2).rolling(3, min_periods=1).max().astype(bool) & f["rev"]
    if panic_cut is not None and "panic" in f:
        s["C9 indice di panico (pesi uguali) + inversione"] = (f["panic"].rolling(3, min_periods=1).max() >= panic_cut) & f["rev_up"]
    return {k: (v.fillna(False) & inep) for k, v in s.items()}


def one_per_episode(f, mask):
    """Primo segnale per episodio; un altro solo dopo un minimo più basso di REARM oscillazioni."""
    out = np.zeros(len(f), bool)
    last_ep, last_low = None, None
    m, ep, lo, sm = mask.values, f["ep"].values, f["low"].values, f["sig_m"].values
    run_low = np.inf
    for i in range(len(f)):
        if ep[i] != last_ep:
            run_low = np.inf
        run_low = min(run_low, lo[i]) if ep[i] >= 0 else np.inf
        if not m[i]:
            continue
        if ep[i] != last_ep or (last_low is not None and run_low < last_low * math.exp(-REARM * sm[i])):
            out[i] = True
            last_ep, last_low = ep[i], run_low
    return pd.Series(out, index=f.index)


# ═══════════════════════════════ ETICHETTE ═══════════════════════════════
def labels(f, tf):
    p = TF[tf]
    c, lo, hi = f["close"].values, f["low"].values, f["hi"].values
    sm, ep, epl = f["sig_m"].values, f["ep"].values, f["ep_low"].values
    n, hz = len(f), p["hz"]
    L = {k: np.full(n, np.nan) for k in ["mae", "bottom", "grave", "tb", "tbret"] + [f"r{h}" for h in p["fwd"]]}
    for i in range(n):
        if ep[i] < 0 or np.isnan(sm[i]):
            continue
        e = c[i] * (1 + COST)
        j = min(n, i + 1 + hz)
        if j - i < 2:
            continue
        mae = (np.min(lo[i + 1:j]) / e - 1) / sm[i]
        L["mae"][i] = mae
        L["grave"][i] = float(mae < -1.0)
        L["bottom"][i] = float((c[i] / epl[i] - 1) / sm[i] <= 0.5) if not np.isnan(epl[i]) else np.nan
        up, dn, res, rr = e * math.exp(TB_UP * sm[i]), e * math.exp(-TB_DN * sm[i]), 0.0, c[j - 1] / e - 1
        for k in range(i + 1, j):
            if lo[k] <= dn:
                res, rr = -1.0, dn / e - 1
                break
            if hi[k] >= up:
                res, rr = 1.0, up / e - 1
                break
        L["tb"][i], L["tbret"][i] = res, rr
        for h in p["fwd"]:
            if i + h < n:
                L[f"r{h}"][i] = c[i + h] / e - 1
    for k, v in L.items():
        f[k] = v
    return f


# ═══════════════════════════════ VALUTAZIONE ═══════════════════════════════
def by_episode_diff(sig, base, col):
    """Differenza candidato − base calcolata episodio per episodio (stesso ribasso), poi t sugli episodi."""
    b = base.groupby(["sym", "ep"])[col].mean()
    s = sig.groupby(["sym", "ep"])[col].mean()
    j = pd.concat([s, b], axis=1, keys=["s", "b"]).dropna()
    d = j["s"] - j["b"]
    if len(d) < 5:
        return np.nan, np.nan, len(d)
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d))) if d.std(ddof=1) > 0 else np.nan
    return d.mean(), t, len(d)


def evaluate(panel, sigs, tf, span):
    """Base di confronto ABBINATA: giorni dello stesso ribasso in cui il prezzo è anch'esso vicino al minimo corrente
    (nuovo minimo negli ultimi 3 periodi). Così un segnale non 'vince' solo perché compra dopo un calo."""
    a, b = span
    allb = panel[(panel["ep"] >= 0) & (panel.index >= a) & (panel.index <= b)]
    base = allb[allb["new_low3"].fillna(False)]
    rows = {}
    mid = f"r{TF[tf]['fwd'][2]}"
    for name in sigs:
        s = allb[allb[name]]
        if len(s) < 8:
            rows[name] = dict(n=len(s))
            continue
        r = dict(n=len(s), eps=s.groupby(["sym", "ep"]).ngroups,
                 bottom=s["bottom"].mean(), grave=s["grave"].mean(), tbwin=(s["tb"] == 1).mean(), mae=s["mae"].median(),
                 ret=s[mid].median(),
                 base_bottom=base["bottom"].mean(), base_grave=base["grave"].mean(), base_tbwin=(base["tb"] == 1).mean(), base_ret=base[mid].median(),
                 all_bottom=allb["bottom"].mean(), all_grave=allb["grave"].mean(), all_tbwin=(allb["tb"] == 1).mean())
        for col, key in (("bottom", "d_bottom"), ("grave", "d_grave"), ("tbret", "d_tbret"), (mid, "d_ret")):
            dm, t, ne = by_episode_diff(s, base, col)
            r[key], r[key + "_t"] = dm, t
        rows[name] = r
    return rows


def run(symbols, test_mode=None):
    vix = hy = None
    try:
        vix = test_mode["vix"] if test_mode else _yf("^VIX")
    except Exception as e:
        print("VIX non disponibile:", e)
    try:
        hy = test_mode["hy"] if test_mode else _fred("BAMLH0A0HYM2")
    except Exception as e:
        print("Spread high yield non disponibile:", e)
    results = {}
    for tf in ("D", "W", "M"):
        frames = []
        for sym in symbols:
            try:
                d = test_mode["px"][sym] if test_mode else _yf(sym)
            except Exception as e:
                print(f"  {sym}: dati non disponibili ({e})")
                continue
            d = resample(d, tf)
            if len(d) < TF[tf]["vol"] + 50:
                continue
            f = features(d, tf, vix, hy)
            f["hi"] = d["High"]
            f["rev_up"] = f["new_low3"] & (d["Close"] > d["High"].shift(1))
            f = episodes(f)
            f = labels(f, tf)
            f["sym"] = sym
            frames.append(f)
        if not frames:
            continue
        panel = pd.concat(frames)
        # indice di panico a pesi uguali: z calcolati SOLO sul periodo di sviluppo
        comps = pd.DataFrame({"a": -panel["dd"], "b": -panel["short_z"], "c": panel.get("vix_pct"), "d": panel["vol_z"]})
        dev = comps[(panel.index >= DEV[0]) & (panel.index <= DEV[1]) & (panel["ep"] >= 0)]
        z = (comps - dev.mean()) / dev.std()
        panel["panic"] = z.mean(axis=1, skipna=True)
        cut = panel.loc[dev.index.intersection(panel.index), "panic"].quantile(0.8) if len(dev) else None
        sig_names = []
        parts = []
        for sym, g in panel.groupby("sym"):
            g = g.copy()
            raw = raw_signals(g, cut)
            for k, m in raw.items():
                g[k] = one_per_episode(g, m)
            parts.append(g)
            sig_names = list(raw)
        panel = pd.concat(parts)
        results[tf] = {"DEV": evaluate(panel, sig_names, tf, DEV), "VAL": evaluate(panel, sig_names, tf, VAL),
                       "n_ep": {"DEV": int(panel[(panel.index <= DEV[1]) & (panel.ep >= 0)].groupby(["sym", "ep"]).ngroups),
                                "VAL": int(panel[(panel.index >= VAL[0]) & (panel.index <= VAL[1]) & (panel.ep >= 0)].groupby(["sym", "ep"]).ngroups)}}
    return results


def fmt(x, pct=True, d=0):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "  —  "
    return f"{x * 100:+.{d}f}" if pct else f"{x:+.{d}f}"


def report(res):
    print("\n" + "═" * 112)
    print(" NEXUS FLOW 2 · FASE 1 · riepilogo (incolla tutto questo testo in chat)")
    print("═" * 112)
    verdict = {}
    for tf, R in res.items():
        print(f"\n■ SCALA {dict(D='GIORNALIERA', W='SETTIMANALE', M='MENSILE')[tf]} · episodi di ribasso: sviluppo {R['n_ep']['DEV']}, validazione {R['n_ep']['VAL']}")
        print(f"  {'candidato':48s} {'set':4s} {'N':>4s} {'fondo%':>7s} {'Δfondo':>7s} {'t':>5s} {'grave%':>7s} {'Δgrave':>7s} {'t':>5s} {'TBwin%':>7s} {'ΔTBret':>7s} {'t':>5s} {'Δrend':>7s} {'t':>5s}")
        for name in R["DEV"]:
            for st in ("DEV", "VAL"):
                r = R[st].get(name, {})
                if r.get("n", 0) < 8:
                    print(f"  {name[:48]:48s} {st:4s} {r.get('n', 0):4d}   pochi casi")
                    continue
                print(f"  {name[:48]:48s} {st:4s} {r['n']:4d} {r['bottom'] * 100:6.0f}% {fmt(r['d_bottom']):>7s} {fmt(r['d_bottom_t'], False, 1):>5s} "
                      f"{r['grave'] * 100:6.0f}% {fmt(r['d_grave']):>7s} {fmt(r['d_grave_t'], False, 1):>5s} {r['tbwin'] * 100:6.0f}% "
                      f"{fmt(r['d_tbret'], True, 1):>7s} {fmt(r['d_tbret_t'], False, 1):>5s} {fmt(r['d_ret'], True, 1):>7s} {fmt(r['d_ret_t'], False, 1):>5s}")
                ok = ((r.get("d_bottom_t") or 0) >= 2 and (r.get("d_grave") or 0) <= 0) or ((r.get("d_grave_t") or 0) <= -2 and (r.get("d_ret") or 0) >= 0)
                verdict.setdefault(name, {}).setdefault(tf, []).append(ok)
            b = R["DEV"][name]
        r0 = next((x for x in R["DEV"].values() if x.get("n", 0) >= 8), None)
        if r0:
            print(f"  {'BASE ABBINATA: giorno vicino al minimo corrente':48s} DEV       {r0['base_bottom'] * 100:6.0f}%                {r0['base_grave'] * 100:6.0f}%                {r0['base_tbwin'] * 100:6.0f}%")
            print(f"  {'(riferimento: giorno qualsiasi del ribasso)':48s} DEV       {r0['all_bottom'] * 100:6.0f}%                {r0['all_grave'] * 100:6.0f}%                {r0['all_tbwin'] * 100:6.0f}%")
    print("\nLegenda: fondo% = entrata entro 0,5 oscillazioni dal minimo del ribasso · grave% = dopo l'entrata scende ancora più di 1 oscillazione ·")
    print("TBwin% = arriva prima a +2 oscillazioni che a −1,5 · Δ = differenza contro la base abbinata nello STESSO ribasso · t = robustezza (≥2 buono, ≥3 severo)")
    print("\n■ ESITO FASE 1 (passa se, in sviluppo E validazione e su almeno 2 scale: più vicino al fondo con t ≥ 2 senza più errori gravi,\n   oppure meno errori gravi con t ≥ 2 senza rendimento peggiore)")
    for name, d in verdict.items():
        scales = [tf for tf, v in d.items() if len(v) == 2 and all(v)]
        print(f"  {'✔' if len(scales) >= 2 else '✘'} {name}  ·  scale superate: {', '.join(scales) or 'nessuna'}")
    print("\nSet MAI VISTO (2019-oggi e mercati non USA): sigillato, si apre solo in fase finale.")
    with open(os.path.join(HERE, "risultati_fase1.json"), "w") as fh:
        json.dump(res, fh, default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else o, indent=1)


if __name__ == "__main__":
    print("NEXUS Flow 2 · fase 1 · scarico dati (la prima volta qualche minuto)…")
    res = run(US)
    report(res)
