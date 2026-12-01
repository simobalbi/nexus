"""
NX PULSE — laboratorio day trading sul Nasdaq 100 CFD (stop SEMPRE messo, costi veri)
=====================================================================================
Prova 4 idee sulla sessione USA (15:30-22:00 italiane = 9:30-16:00 New York), minuto per minuto:

  A5 / A15  OPENING RANGE      la prima candela da 5 (o 15) minuti decide la direzione · entrata alla sua chiusura ·
                               stop all'altro estremo della candela · obiettivo 10R o chiusura a fine giornata
                               (Zarattini & Aziz 2023, testata su QQQ)
  B         RUMORE ROTTO       bande = movimento medio dall'apertura, minuto per minuto, negli ultimi 14 giorni ·
                               controlli ogni mezz'ora: fuori dalla banda → entra · esce se torna sotto
                               max(banda, VWAP) a un controllo, o allo stop di emergenza (1 banda), o a fine giornata
                               (Zarattini, Aziz & Barbon 2024, "Beat the Market")
  C         SWEEP + ASSORBIMENTO  candela da 5 minuti che buca un livello chiave (massimo/minimo di ieri, della notte,
                               dei primi 15 minuti) e chiude DENTRO, nella metà giusta della candela, con volume alto
                               per quell'ora → entrata alla chiusura · stop oltre l'ombra · obiettivo 1R / 2R / 3R
  C0        come C senza il filtro di volume (per vedere se il volume a tick serve)

CONTROLLO per ogni setup: stesse entrate, stessi stop e obiettivi, ma DIREZIONE A CASO (media di 20 estrazioni).
Un setup ha un vantaggio solo se batte il suo controllo, in ENTRAMBI i periodi (2019-2022 e 2023-oggi).

COSTI: spread vero (si compra all'ASK, si vende al BID) + SLIP punti di scivolamento a ogni entrata/uscita a mercato.
Se nello stesso minuto vengono toccati stop e obiettivo, si assume lo STOP (ipotesi prudente).
R = risultato in multipli del rischio iniziale (1R = distanza entrata-stop). Con rischio 1% per operazione,
+0,10R di media a operazione = +0,1% a operazione.

Uso:  python3 nxday_dati.py   (una volta, scarica i dati)
      python3 nxday_lab.py    (2-5 minuti) → tabella + svolta_cache/nxday_equity.png
"""

import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

CACHE = "svolta_cache"
SLIP = 0.5          # punti di scivolamento per ogni ordine a mercato (entrata, stop, uscita a fine giornata)
MINRISK = 5.0       # rischio minimo in punti: stop più vicini di così vengono allargati a 5 punti
BUF = 2.0           # punti oltre l'ombra per lo stop del setup C e per riconoscere un vero "buco" del livello
VOLK = 1.3          # setup C: volume della candela ≥ 1,3 × media dello stesso orario negli ultimi 20 giorni
PERIODS = (("2019-2022", 2019, 2022), ("2023-oggi", 2023, 2100))
NMIN = 390          # minuti di sessione USA


# ─────────────────────────────────────────── dati
def load_days():
    path = os.path.join(CACHE, "nas100_m1.pkl")
    if not os.path.exists(path):
        raise SystemExit("Mancano i dati: lancia prima  python3 nxday_dati.py")
    with open(path, "rb") as fh:
        df = pickle.load(fh)
    ny = df.tz_convert("America/New_York")
    mins = ny.index.hour * 60 + ny.index.minute
    ny = ny.assign(_m=mins - (9 * 60 + 30), _d=ny.index.normalize())
    rth = ny[(ny["_m"] >= 0) & (ny["_m"] < NMIN)]
    eth = ny[(ny["_m"] < 0) | (ny["_m"] >= NMIN)].sort_index()
    days = []
    grid = np.arange(NMIN)
    prev = None
    for d, g in rth.groupby("_d"):
        if len(g) < 300 or g["_m"].iloc[0] > 2:
            continue
        g = g.set_index("_m").reindex(grid)
        g[["bc", "ac"]] = g[["bc", "ac"]].ffill()
        for p in ("b", "a"):
            for c in ("o", "h", "l"):
                g[p + c] = g[p + c].fillna(g[p + "c"])
        g["v"] = g["v"].fillna(0.0)
        if g[["bo", "ao"]].isna().any().any():
            continue
        D = {k: g[k].values.astype(float) for k in ("bo", "bh", "bl", "bc", "ao", "ah", "al", "ac", "v")}
        D["mo"], D["mh"], D["ml"], D["mc"] = [(D["b" + c] + D["a" + c]) / 2 for c in ("o", "h", "l", "c")]
        D["date"] = d
        # notte: dalle 16:00 del giorno di borsa precedente alle 9:29 di oggi
        if prev is not None:
            a_ = eth.index.searchsorted(prev["date"] + pd.Timedelta(hours=16), "right")
            b_ = eth.index.searchsorted(d + pd.Timedelta(hours=9, minutes=30), "left")
            on = eth.iloc[a_:b_]
            if len(on) > 30:
                D["onh"] = float(((on["bh"] + on["ah"]) / 2).max())
                D["onl"] = float(((on["bl"] + on["al"]) / 2).min())
            D["pdh"], D["pdl"], D["pdc"] = prev["mh"].max(), prev["ml"].min(), prev["mc"][-1]
        days.append(D)
        prev = D
    print(f"Giorni di borsa USA utilizzabili: {len(days)} · dal {days[0]['date']:%Y-%m-%d} al {days[-1]['date']:%Y-%m-%d}")
    hasvol = sum(D["v"].sum() for D in days[-50:]) > 0
    return days, hasvol


# ─────────────────────────────────────────── esecuzione di un'operazione (minuto per minuto, bid/ask veri)
def sim(D, i, side, stop, tgtR, iend=NMIN - 1):
    """Entra all'apertura del minuto i. side +1 long / −1 short. tgtR = obiettivo in R (None = solo fine giornata)."""
    if i >= NMIN:
        return None
    if side > 0:
        entry = D["ao"][i] + SLIP
        stop = min(stop, entry - MINRISK)
        risk = entry - stop
    else:
        entry = D["bo"][i] - SLIP
        stop = max(stop, entry + MINRISK)
        risk = stop - entry
    tgt = None if tgtR is None else entry + side * tgtR * risk
    px = None
    for k in range(i, iend + 1):
        if side > 0:
            hitS = D["bl"][k] <= stop
            hitT = tgt is not None and D["bh"][k] >= tgt
            if hitS:
                px = (min(stop, D["bo"][k]) if k > i else stop) - SLIP
                break
            if hitT:
                px = max(tgt, D["bo"][k]) if k > i else tgt
                break
        else:
            hitS = D["ah"][k] >= stop
            hitT = tgt is not None and D["al"][k] <= tgt
            if hitS:
                px = (max(stop, D["ao"][k]) if k > i else stop) + SLIP
                break
            if hitT:
                px = min(tgt, D["ao"][k]) if k > i else tgt
                break
    if px is None:
        px = D["bc"][iend] - SLIP if side > 0 else D["ac"][iend] + SLIP
        k = iend
    return side * (px - entry) / risk, risk, k - i


# ─────────────────────────────────────────── setup
def setup_A(days, n):
    out = []
    for D in days:
        hi, lo = D["mh"][:n].max(), D["ml"][:n].min()
        mv = D["mc"][n - 1] - D["mo"][0]
        if abs(mv) < 1e-9:
            continue
        side = 1 if mv > 0 else -1
        stop = lo if side > 0 else hi
        out.append((D, n, side, stop, 10.0))
    return out


def setup_C(days, use_vol, hasvol):
    """Sweep + assorbimento su candele da 5 minuti."""
    nb = NMIN // 5
    V5 = np.array([D["v"][: nb * 5].reshape(nb, 5).sum(axis=1) for D in days])
    out = []
    for di, D in enumerate(days):
        if "pdh" not in D:
            continue
        slot = V5[max(0, di - 20):di].mean(axis=0) if di >= 5 else None
        o5 = D["mo"][: nb * 5].reshape(nb, 5)[:, 0]
        h5 = D["mh"][: nb * 5].reshape(nb, 5).max(axis=1)
        l5 = D["ml"][: nb * 5].reshape(nb, 5).min(axis=1)
        c5 = D["mc"][: nb * 5].reshape(nb, 5)[:, -1]
        orh, orl = h5[:3].max(), l5[:3].min()
        lows = {"min ieri": D["pdl"], "min notte": D.get("onl"), "min 15'": orl}
        highs = {"max ieri": D["pdh"], "max notte": D.get("onh"), "max 15'": orh}
        used = set()
        busy_until = -1
        ntr = 0
        for b in range(3, 66):                       # dalle 9:45 alle 15:00
            if b * 5 <= busy_until or ntr >= 3:
                continue
            rng = h5[b] - l5[b]
            if rng <= 0:
                continue
            clv = (c5[b] - l5[b]) / rng
            volok = True
            if use_vol and hasvol and slot is not None and slot[b] > 0:
                volok = V5[di, b] >= VOLK * slot[b]
            if not volok:
                continue
            sig = None
            for name, L in lows.items():
                if L is not None and name not in used and l5[b] < L - BUF and c5[b] > L and clv >= 0.5:
                    sig = (name, 1, l5[b] - BUF)
                    break
            if sig is None:
                for name, L in highs.items():
                    if L is not None and name not in used and h5[b] > L + BUF and c5[b] < L and clv <= 0.5:
                        sig = (name, -1, h5[b] + BUF)
                        break
            if sig is None:
                continue
            name, side, stop = sig
            used.add(name)
            i = (b + 1) * 5
            out.append((D, i, side, stop, name))
            r = sim(D, i, side, stop, 2.0)
            busy_until = i + (r[2] if r else 0)
            ntr += 1
    return out


def run_B(days):
    """Rumore rotto: restituisce lista di (data, R, rischio, minuti, lato, entrata)."""
    mv = np.array([np.abs(D["mc"] / D["mo"][0] - 1) for D in days])
    res = []
    for di, D in enumerate(days):
        if di < 14 or "pdc" not in D:
            continue
        sig = mv[di - 14:di].mean(axis=0)
        O, PC = D["mo"][0], D["pdc"]
        up = max(O, PC) * (1 + sig)
        dn = min(O, PC) * (1 - sig)
        tp = (D["mh"] + D["ml"] + D["mc"]) / 3
        w = D["v"] if D["v"].sum() > 0 else np.ones(NMIN)
        vwap = np.cumsum(tp * w) / np.maximum(np.cumsum(w), 1e-9)
        pos, entry, risk, stop, t0 = 0, 0.0, 0.0, 0.0, 0
        m = 29
        k = 0
        while k < NMIN:
            # stop di emergenza dentro il minuto
            if pos > 0 and D["bl"][k] <= stop:
                px = min(stop, D["bo"][k]) - SLIP
                res.append((D["date"], (px - entry) / risk, risk, k - t0, 1)); pos = 0
            elif pos < 0 and D["ah"][k] >= stop:
                px = max(stop, D["ao"][k]) + SLIP
                res.append((D["date"], (entry - px) / risk, risk, k - t0, -1)); pos = 0
            if k == m and k + 1 < NMIN:
                c = D["mc"][k]
                if pos > 0 and c < max(up[k], vwap[k]):
                    px = D["bo"][k + 1] - SLIP
                    res.append((D["date"], (px - entry) / risk, risk, k + 1 - t0, 1)); pos = 0
                elif pos < 0 and c > min(dn[k], vwap[k]):
                    px = D["ao"][k + 1] + SLIP
                    res.append((D["date"], (entry - px) / risk, risk, k + 1 - t0, -1)); pos = 0
                if pos == 0 and k <= 359:
                    band = sig[k] * O
                    if c > up[k]:
                        pos, entry, t0 = 1, D["ao"][k + 1] + SLIP, k + 1
                        risk = max(band, MINRISK); stop = entry - risk
                    elif c < dn[k]:
                        pos, entry, t0 = -1, D["bo"][k + 1] - SLIP, k + 1
                        risk = max(band, MINRISK); stop = entry + risk
                m += 30
            k += 1
        if pos != 0:
            px = D["bc"][-1] - SLIP if pos > 0 else D["ac"][-1] + SLIP
            res.append((D["date"], pos * (px - entry) / risk, risk, NMIN - 1 - t0, pos))
    return res


# ─────────────────────────────────────────── statistiche
def stats(dates, R):
    R = np.asarray(R, float)
    if len(R) < 30:
        return None
    eq = np.cumsum(R)
    dd = (np.maximum.accumulate(eq) - eq).max()
    pos, neg = R[R > 0].sum(), -R[R < 0].sum()
    months = max(1, (pd.Timestamp(max(dates)) - pd.Timestamp(min(dates))).days / 30.4)
    return dict(n=len(R), win=(R > 0).mean(), avg=R.mean(), se=R.std(ddof=1) / np.sqrt(len(R)),
                pf=pos / neg if neg > 0 else np.inf, tot=R.sum(), dd=dd, perm=len(R) / months)


def line(name, s, ctrl=None):
    if s is None:
        return f"{name:<34}   troppo poche operazioni"
    c = f"{ctrl:>+9.3f}R" if ctrl is not None else f"{'':>10}"
    t = (s["avg"] - (ctrl or 0)) / s["se"] if ctrl is not None and s["se"] > 0 else np.nan
    return (f"{name:<34}{s['n']:>6}{s['perm']:>7.1f}{s['win'] * 100:>7.0f}%{s['avg']:>+9.3f}R ±{1.96 * s['se']:.3f}"
            f"{s['pf']:>7.2f}{s['tot']:>+9.0f}R{s['dd']:>8.0f}R{c}{t:>8.1f}")


def report(title, trades, ctrl_fn=None):
    """trades: lista di (data, R). ctrl_fn(period_filter) → media R del controllo."""
    print(f"\n{title}")
    print(f"{'periodo':<34}{'oper.':>6}{'/mese':>7}{'vinte':>8}{'media':>10}{'':>7}{'PF':>7}{'totale':>10}{'max DD':>8}{'controllo':>10}{'t vs c':>8}")
    out = {}
    for lab, a, b in PERIODS + (("TUTTO", 1900, 2100),):
        sel = [(d, r) for d, r in trades if a <= d.year <= b]
        if not sel:
            continue
        s = stats([d for d, _ in sel], [r for _, r in sel])
        cm = ctrl_fn(a, b) if ctrl_fn else None
        print(line("  " + lab, s, cm))
        out[lab] = (s, cm)
    return out


def main():
    t0 = time.time()
    global SLIP
    if len(sys.argv) > 1:
        SLIP = float(sys.argv[1].replace(",", "."))      # es. python3 nxday_lab.py 0  → senza scivolamento
    days, hasvol = load_days()
    if not hasvol:
        print("Volume assente: il setup C userà solo la forma della candela.")
    rng = np.random.default_rng(11)
    allres = {}

    def eval_setup(name, sigs, tgts):
        for tg in tgts:
            tr, raw = [], []
            for D, i, side, stop, extra in sigs:
                t = tg if tg != "setup" else extra
                r = sim(D, i, side, stop, t if isinstance(t, (int, float)) else 2.0)
                if r:
                    tr.append((D["date"], r[0]))
                    raw.append((D, i, side, stop, t if isinstance(t, (int, float)) else 2.0, r[1]))

            def ctrl(a, b, raw=raw):
                rs = []
                for D, i, side, stop, tgv, risk in raw:
                    if not (a <= D["date"].year <= b):
                        continue
                    for s in rng.choice([-1, 1], 20):
                        st = (D["ao"][i] + SLIP - risk) if s > 0 else (D["bo"][i] - SLIP + risk)
                        rr = sim(D, i, s, st, tgv)
                        if rr:
                            rs.append(rr[0])
                return float(np.mean(rs)) if rs else None
            lab = f"{name} · obiettivo {tg}R" if tg != "setup" else name
            allres[lab] = (tr, report(lab, tr, ctrl))

    print("\n" + "═" * 120)
    print("NX PULSE · Nasdaq 100 CFD · sessione USA · stop sempre · spread vero + slippage "
          f"{SLIP} punti · rischio minimo {MINRISK:.0f} punti")
    print("media = R medio a operazione al netto dei costi (±: margine d'errore 95%) · PF = profitti/perdite · "
          "controllo = stesse entrate, direzione a caso · t vs c > 2 = vantaggio sul caso probabilmente vero")
    print("═" * 120)
    eval_setup("A5  opening range 5 minuti", setup_A(days, 5), [10.0])
    eval_setup("A15 opening range 15 minuti", setup_A(days, 15), [10.0])
    print("\nB   rumore rotto (uscita dinamica: banda/VWAP ai controlli di mezz'ora, stop di emergenza 1 banda)")
    rb = run_B(days)
    trb = [(d, r) for d, r, *_ in rb]
    allres["B rumore rotto"] = (trb, report("B   rumore rotto", trb))
    for use_vol, nm in ((True, "C   sweep + assorbimento (volume alto)"), (False, "C0  sweep senza filtro volume")):
        sigs = setup_C(days, use_vol, hasvol)
        eval_setup(nm, sigs, [1.0, 2.0, 3.0])
        lv = pd.Series([e for *_, e in sigs]).value_counts()
        print("   segnali per livello: " + " · ".join(f"{k} {v}" for k, v in lv.items()))

    # grafico
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(13, 6), facecolor="#131722")
        ax.set_facecolor("#131722")
        pal = ["#D1D4DC", "#9598A1", "#F23645", "#FF9800", "#26A69A", "#4C9BE8", "#B39DDB", "#787B86", "#FFD54F", "#5D606B"]
        for (lab, (tr, _)), col in zip(allres.items(), pal):
            if len(tr) < 30:
                continue
            s = pd.Series([r for _, r in tr], index=pd.to_datetime([d.tz_localize(None) if getattr(d, "tzinfo", None) else d for d, _ in tr]))
            s = s.groupby(level=0).sum().cumsum()
            ax.plot(s.index, s.values, color=col, lw=1.4, label=lab)
        ax.axhline(0, color="#363A45", lw=1)
        ax.set_title("NX PULSE · risultato cumulato in R (al netto di spread e slippage)", color="#D1D4DC")
        ax.tick_params(colors="#787B86")
        ax.grid(color="#2A2E39", lw=0.5)
        ax.legend(facecolor="#1E222D", edgecolor="#363A45", labelcolor="#D1D4DC", fontsize=8, ncol=2)
        fig.tight_layout()
        out = os.path.join(CACHE, "nxday_equity.png")
        fig.savefig(out, dpi=140, facecolor=fig.get_facecolor())
        print(f"\ngrafico: {out}")
    except Exception as e:
        print(f"grafico non creato: {e}")
    print(f"Fatto in {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
