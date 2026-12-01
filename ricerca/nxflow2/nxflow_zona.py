"""
NEXUS Flow · fase 4 · LA ZONA DEL MINIMO (solo titoli sani in trend)
=====================================================================
Cambio di domanda. Le fasi 2-3 hanno mostrato che la DIREZIONE (quando gira) non si legge nei prezzi. Ma la
PROFONDITÀ di un ritracciamento dipende soprattutto dalla volatilità, e la volatilità È prevedibile (si raggruppa:
alta oggi → alta domani). Quindi invece di indovinare il giorno, stimo FIN DOVE arriverà il ritracciamento:
una ZONA (bolla) di prezzo dove statisticamente cade il minimo, con probabilità verificate.

Titoli ammessi (tutto noto al momento): al massimo prima del calo il titolo era sopra la media a 200 giorni
crescente e con rendimento a 12 mesi positivo. Niente titoli in bear market.
Episodio: il titolo scende di 1 oscillazione mensile sotto il massimo dei 3 mesi → SEGNALE (oggi, chiusura).
Da lì misuro quanto scende ancora prima di tornare sul massimo (o entro 6 mesi) = profondità extra (in oscillazioni).

  A · MODELLO DELLA ZONA: regressione per quantili (20°, 50°, 80°, 90°) della profondità extra, con 16 ingredienti
      decisi prima (volatilità, VIX, ampiezza, trend, forza del calo, utili, RSI…). Confronto con la zona "fissa"
      (stessi quantili senza ingredienti, come la vecchia nuvola). Vince se in VALIDAZIONE sbaglia meno (perdita
      quantilica) e la copertura è corretta (il minimo sta sotto il quantile 80 circa l'80% delle volte).
  B · COME OPERAZIONE: 3 ordini limite uguali dentro la zona (quantili 25/50/75 previsti) contro: tutto subito al
      segnale · 3 ordini sulla zona fissa · 3 ordini a −0,5/−1/−1,5 oscillazioni. Gli ordini non eseguiti comprano a
      fine episodio. Giudice: rendimento a 9 mesi dal segnale (costi e tasse 26% inclusi) e distanza media dal minimo.
"""
import os, sys, glob, json, math, pickle, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nxflow_scoperta as S

DEV, VAL, SEAL = S.DEV, S.VAL, S.SEAL
EP_MAX = {"D": 126, "W": 26}
HOR = {"D": 189, "W": 39}
QS = [0.2, 0.5, 0.8, 0.9]
LAD = [0.25, 0.5, 0.75]
TAX = 0.26
FEATS = ["x_atr5_50", "x_vol10_60", "mk_vix_pct", "mk_vix_sopra_ma20", "mk_spx_dd", "mk_spx_sopra_ma200", "z_ampiezza",
         "m_pend_ma_lunga", "z_mom12", "o_rsi14", "x_barre_dal_max", "z_vel", "r_beta", "z_utili_recenti", "v_z20", "v_cvd21",
         "z_vol_relativa"]


def load(test=None):
    if test is not None:
        return test, {}
    for c in S.CACHES:
        f = sorted(glob.glob(os.path.join(c, "prezzi_*.pkl")), key=os.path.getmtime)
        if f:
            print(f"Uso i prezzi già scaricati: {os.path.abspath(f[-1])}")
            d = pickle.load(open(f[-1], "rb"))
            return (d["px"], d.get("earn", {})) if "px" in d else (d, {})
    sys.exit("Non trovo i prezzi (prezzi_*.pkl).")


def episodes(F, tf, earn):
    s = {"D": 1, "W": 5}[tf]
    L, H, C, sm, dd = (F[k].values for k in ("_low", "_high", "_close", "_sig_m", "dd_sig"))
    idx = F.index
    ma = pd.Series(C).rolling({"D": 200, "W": 40}[tf], min_periods={"D": 200, "W": 40}[tf]).mean().values
    k12 = {"D": 252, "W": 52}[tf]
    mom = np.r_[np.full(k12, np.nan), C[k12:] / C[:-k12] - 1]
    lv = np.log(np.nan_to_num(F["_sig_m"].values, nan=np.nan))
    sm_hist = pd.Series(sm).rolling(k12 * 3, min_periods=k12).median().values
    ed = set(pd.DatetimeIndex(earn).normalize()) if earn is not None and len(earn) else set()
    lb = {"D": 63, "W": 13}[tf]
    out, t, n = [], lb + k12, len(C)
    while t < n - 1:
        if not (dd[t] <= -S.PULL_K and dd[t - 1] > -S.PULL_K) or np.isnan(sm[t]):
            t += 1; continue
        pk = t - lb + 1 + int(np.nanargmax(H[t - lb + 1:t + 1]))
        ok = (not np.isnan(ma[pk])) and C[pk] > ma[pk] and ma[pk] > ma[max(0, pk - 21 // s)] and mom[pk] > 0
        # fine episodio: ritorno sul massimo o tempo massimo
        end = min(t + EP_MAX[tf], n - 1)
        for k in range(t + 1, end + 1):
            if C[k] >= H[pk]:
                end = k; break
        if ok and t + HOR[tf] < n:
            mn = np.nanmin(L[t:end + 1])
            e = dict(_t=idx[t], _pk=idx[pk], _c0=C[t], _sm=sm[t], _min=mn, _end=idx[end], _cend=C[end],
                     _cT=C[t + HOR[tf]], _Lpath=L[t:end + 1].copy(), _endi=end - t)
            e["y_extra"] = max(0.0, math.log(C[t] / mn) / sm[t])
            row = F.iloc[t]
            for f in FEATS:
                if f in F.columns:
                    e[f] = row[f]
            e["z_mom12"] = mom[pk]
            e["z_vel"] = dd[t] / (t - pk + 1)
            e["z_utili_recenti"] = float(any(x in ed for x in idx[max(0, t - 10 // s):t + 1].normalize())) if ed else np.nan
            e["z_vol_relativa"] = sm[t] / sm_hist[t] if sm_hist[t] > 0 else np.nan
            out.append(e)
        t = end + 1 if ok else t + 1
    return out


def build(px, earn, tf):
    mkt = S.market_features(px, tf)
    names = [t for t in px if not t.startswith("^")]
    rows, above, cnt = [], None, None
    for q, tk in enumerate(names):
        d = px[tk]
        if d is None or len(d) < 600:
            continue
        d = S.resample(d[["Open", "High", "Low", "Close", "Volume"]].dropna(), tf)
        F = S.stock_features(d, tf, mkt)
        if mkt is not None:
            F = F.join(mkt.drop(columns=["spx"]), how="left")
        m = F["_close"].rolling({"D": 50, "W": 10}[tf]).mean()
        ab = (F["_close"] > m).astype(float).where(m.notna())
        above = ab.fillna(0) if above is None else above.add(ab.fillna(0), fill_value=0)
        cnt = ab.notna().astype(float) if cnt is None else cnt.add(ab.notna().astype(float), fill_value=0)
        for e in episodes(F, tf, earn.get(tk)):
            e["_sym"] = tk
            rows.append(e)
        if q % 50 == 0:
            print(f"  {tf}: {q}/{len(names)} titoli", end="\r")
    E = pd.DataFrame(rows)
    E["z_ampiezza"] = (above / cnt.where(cnt >= 20)).reindex(E["_t"]).values
    return E


# ─────────── regressione per quantili (discesa del gradiente sulla perdita quantilica, con penalità) ───────────
def qfit(X, y, q, lam=1e-3, it=3000, lr=0.05):
    X1 = np.c_[np.ones(len(X)), X]
    w = np.zeros(X1.shape[1]); w[0] = np.quantile(y, q)
    m = np.zeros_like(w); v = np.zeros_like(w)
    for k in range(1, it + 1):
        r = y - X1 @ w
        g = -X1.T @ np.where(r > 0, q, q - 1) / len(y) + lam * np.r_[0, w[1:]]
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
    return w


def pinball(y, p, q):
    r = y - p
    return np.mean(np.maximum(q * r, (q - 1) * r))


def ladder(E, levels_sig, tax=True):
    """levels_sig: array (n_ep, 3) profondità extra in oscillazioni per i 3 ordini. Ritorna metriche per episodio."""
    res, dist = [], []
    for k, (_, e) in enumerate(E.iterrows()):
        c0, sm, path = e["_c0"], e["_sm"], e["_Lpath"]
        entries = []
        for lv in levels_sig[k]:
            px_ = c0 * math.exp(-max(lv, 0) * sm)
            hit = np.where(path < px_ * 0.999)[0]
            entries.append(px_ if len(hit) else e["_cend"])
        entries = np.array(entries) * (1 + S.COST)
        r = e["_cT"] * (1 - S.COST) / entries - 1
        if tax:
            r = np.where(r > 0, r * (1 - TAX), r)
        res.append(r.mean())
        dist.append(np.mean(entries) / e["_min"] - 1)
    return np.array(res), np.array(dist)


def by_week_t(a, b, dates):
    d = pd.Series(a - b, index=pd.DatetimeIndex(dates)).groupby(lambda x: x.to_period("W")).mean()
    return d.mean(), d.mean() / (d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 10 and d.std(ddof=1) > 0 else np.nan


def main(test=None):
    px, earn = load(test)
    print("\n" + "═" * 118)
    print(" NEXUS FLOW · FASE 4 · LA ZONA DEL MINIMO · solo titoli in trend sano · incolla tutto in chat")
    print("═" * 118)
    out = {}
    for tf in ("D", "W"):
        E = build(px, earn, tf)
        E = E[E["_t"] < SEAL].reset_index(drop=True)
        dev = E[(E._t >= DEV[0]) & (E._t <= DEV[1])].reset_index(drop=True)
        val = E[(E._t >= VAL[0]) & (E._t <= VAL[1])].reset_index(drop=True)
        name = dict(D="GIORNALIERA", W="SETTIMANALE")[tf]
        print(f"\n■ SCALA {name} · ritracciamenti di titoli sani: sviluppo {len(dev)} · validazione {len(val)}")
        print(f"  quanto scende ancora DOPO il segnale (in oscillazioni mensili), validazione: mediana {val.y_extra.median():.2f} · "
              f"20° {val.y_extra.quantile(.2):.2f} · 80° {val.y_extra.quantile(.8):.2f} · 90° {val.y_extra.quantile(.9):.2f} · "
              f"il segnale stesso è il minimo (±0,1) nel {(val.y_extra < 0.1).mean() * 100:.0f}% dei casi")
        fs = [f for f in FEATS if f in E.columns and dev[f].notna().mean() > 0.5]
        mu, sd = dev[fs].mean(), dev[fs].std().replace(0, 1)
        X = lambda Q: ((Q[fs] - mu) / sd).clip(-4, 4).fillna(0).values
        Xd, Xv = X(dev), X(val)
        print(f"\n  A · ZONA PREVISTA contro ZONA FISSA (validazione) · perdita più bassa = zona più precisa")
        print(f"  {'quantile':>9s} {'perdita fissa':>14s} {'perdita modello':>16s} {'miglioramento':>14s} {'copertura fissa':>16s} {'copertura modello':>18s}")
        W, PV, PD = {}, {}, {}
        for q in QS:
            w = qfit(Xd, dev.y_extra.values, q)
            W[q] = w
            pv = np.c_[np.ones(len(Xv)), Xv] @ w
            pdv = np.c_[np.ones(len(Xd)), Xd] @ w
            PV[q], PD[q] = np.maximum(pv, 0), np.maximum(pdv, 0)
            c = np.quantile(dev.y_extra, q)
            lf, lm = pinball(val.y_extra.values, c, q), pinball(val.y_extra.values, PV[q], q)
            print(f"  {int(q * 100):>8d}° {lf:14.4f} {lm:16.4f} {(1 - lm / lf) * 100:13.1f}% {(val.y_extra <= c).mean() * 100:15.0f}% {(val.y_extra.values <= PV[q]).mean() * 100:17.0f}%")
        # nitidezza: larghezza della zona 20-80 e se si stringe dove serve
        wd = PV[0.8] - PV[0.2]
        cf = np.quantile(dev.y_extra, 0.8) - np.quantile(dev.y_extra, 0.2)
        inside = ((val.y_extra.values >= PV[0.2]) & (val.y_extra.values <= PV[0.8])).mean()
        print(f"  zona 20°-80°: larghezza media {wd.mean():.2f} osc. (fissa {cf:.2f}) · contiene il minimo nel {inside * 100:.0f}% (atteso 60%)")
        # quinti di larghezza prevista: la zona larga deve davvero corrispondere a cali più incerti
        qq = pd.qcut(wd, 5, labels=False, duplicates="drop")
        rr = pd.DataFrame({"w": wd, "y": val.y_extra.values, "q": qq}).groupby("q").agg(w=("w", "mean"), y80=("y", lambda x: x.quantile(.8)), y50=("y", "median"))
        print("  per quinti di zona prevista (larghezza → mediana e 80° veri): " + " · ".join(f"{a:.2f}→{b:.2f}/{c:.2f}" for a, b, c in zip(rr.w, rr.y50, rr.y80)))
        imp = sorted(zip(fs, W[0.8][1:]), key=lambda z: -abs(z[1]))
        print("  ingredienti che allargano(+)/stringono(−) la zona al quantile 80: " + " · ".join(f"{k} {v:+.2f}" for k, v in imp[:10]))
        print(f"\n  B · COME OPERAZIONE (rendimento netto a {HOR[tf]} barre dal segnale, costi e tasse 26% inclusi · validazione · t per settimana)")
        # strategie
        allin = np.zeros((len(val), 3))
        fixed = np.tile([np.quantile(dev.y_extra, q) for q in LAD], (len(val), 1))
        steps = np.tile([0.5, 1.0, 1.5], (len(val), 1))
        wl = {q: qfit(Xd, dev.y_extra.values, q) for q in LAD}
        model = np.c_[[np.maximum(np.c_[np.ones(len(Xv)), Xv] @ wl[q], 0) for q in LAD]].T
        R = {}
        for lab, lv in (("tutto subito al segnale", allin), ("3 ordini sulla zona FISSA", fixed),
                        ("3 ordini a −0,5/−1/−1,5 osc.", steps), ("3 ordini sulla zona PREVISTA", model)):
            r, dist = ladder(val, lv)
            R[lab] = r
            print(f"    {lab:32s} rendimento medio {r.mean() * 100:+6.2f}% · mediano {np.median(r) * 100:+6.2f}% · prezzo medio sopra il minimo vero {np.median(dist) * 100:5.1f}%")
        b = R["tutto subito al segnale"]
        for lab in list(R)[1:]:
            dmean, tt = by_week_t(R[lab], b, val["_t"].values)
            print(f"    {lab:32s} contro tutto subito: {dmean * 100:+.2f} punti (t {tt:+.1f})")
        dmean, tt = by_week_t(R["3 ordini sulla zona PREVISTA"], R["3 ordini sulla zona FISSA"], val["_t"].values)
        print(f"    zona PREVISTA contro zona FISSA: {dmean * 100:+.2f} punti (t {tt:+.1f})")
        out[tf] = dict(feats=fs, mu=mu.tolist(), sd=sd.tolist(), w={str(q): W[q].tolist() for q in QS},
                       wl={str(q): wl[q].tolist() for q in LAD})
    print("\nLegenda: oscillazione mensile = volatilità tipica di un mese del titolo · perdita quantilica = errore della zona")
    print("(più bassa = meglio) · copertura = quante volte il minimo vero NON scende oltre quel livello (deve essere ≈ il quantile)")
    print("Titoli: oggi nell'S&P 500, solo in trend sano al momento del calo. 2019-oggi, S&P 400, Europa: SIGILLATI.")
    json.dump(out, open(os.path.join(HERE, "risultati_zona.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
