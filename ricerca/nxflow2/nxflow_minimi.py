"""
NEXUS Flow · fase 3 · MINIMI VERI CONTRO MINIMI FALSI ("poco dopo che è successo qualcosa")
================================================================================================
Ogni volta che un titolo in ritracciamento fa il minimo degli ultimi 3 mesi (13 settimane / 6 mesi) e poi RIMBALZA di
mezza oscillazione mensile senza rompere quel minimo, nasce un "minimo candidato", segnalato alla chiusura del rimbalzo.
  VERO  = quel minimo non viene più rotto nei 3 mesi successivi (26 settimane / 12 mesi)
  FALSO = viene rotto: il titolo continua a scendere (e il motore segnala un nuovo candidato più in basso)
Per ogni candidato misuro ~140 caratteristiche NOTE AL MOMENTO DEL SEGNALE, in quattro blocchi:
  · la DISCESA: profondità (in % e in oscillazioni), quanto è insolita PER QUEL TITOLO rispetto alla sua storia passata,
    durata, velocità, quanto del rally precedente si è mangiata, utili dentro il calo, quanti minimi falsi prima
  · la CANDELA DEL MINIMO: ombra, chiusura, volume, ampiezza, RSI, divergenza del flusso, VIX e ampiezza quel giorno
  · il RIMBALZO: quanto è veloce, con che volume rispetto alla discesa, flusso stimato dal minimo, forza contro l'S&P,
    se ha già superato il massimo della candela del minimo, VIX che si sgonfia
  · la STORIA DEL TITOLO: quante volte i suoi minimi passati confermati così hanno tenuto (solo quelli già conclusi)
Poi: confronto di ogni caratteristica tra veri e falsi, poi tutti gli INCROCI a due (es. "assorbimento sul minimo E
calo raro per quel titolo"), con controllo dei falsi positivi e replica obbligatoria nel periodo di validazione,
poi un modello combinato. Valutazione anche come operazione: compro alla chiusura del segnale, stop sotto il minimo.
Periodi: SVILUPPO 2007-2014 · VALIDAZIONE 2015-2018 · 2019-oggi, S&P 400, Europa SIGILLATI.
Opzioni (put/call, volatilità implicita del titolo): non esistono storici gratuiti → non testabili qui; uso il VIX.
"""
import os, sys, glob, json, math, pickle, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nxflow_scoperta as S

DEV, VAL, SEAL = S.DEV, S.VAL, S.SEAL
LB = {"D": 63, "W": 13, "M": 6}       # minimo di quante barre
KC = {"D": 15, "W": 4, "M": 2}        # entro quante barre deve arrivare il rimbalzo di conferma
HV = {"D": 63, "W": 26, "M": 12}      # per quanto deve tenere per essere VERO
REB = 0.5                             # rimbalzo di conferma: mezza oscillazione mensile sopra il minimo
TP = 2.0                              # obiettivo dell'operazione: +2 oscillazioni mensili prima di rompere il minimo
LOWBAR = ["c_ombra_inf", "c_chiusura_pos", "c_corpo", "c_ampiezza_atr", "v_z20", "v_climax5", "v_div_cvd", "v_div_obv",
          "v_assorbimento", "o_rsi2", "o_rsi14", "l_sweep_20", "l_sweep_63", "l_sweep_252", "l_sweep_1", "l_sweep_4",
          "l_sweep_13", "l_sweep_3", "l_sweep_12", "m_dist_ma200_atr", "m_dist_ma40_atr", "m_dist_ma20_atr", "c_gap_sig",
          "mk_vix_pct", "mk_spx_dd", "mk_vix_sopra_ma20"]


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


def events_for(F, d, tf, earn, spx):
    L, Hh, C, V = F["_low"].values, F["_high"].values, F["_close"].values, d["Volume"].reindex(F.index).values
    O = d["Open"].reindex(F.index).values
    sm, dd = F["_sig_m"].values, F["dd_sig"].values
    idx = F.index
    n, lb, kc, hv = len(L), LB[tf], KC[tf], HV[tf]
    rng = np.where(Hh - L > 0, Hh - L, np.nan)
    delta = V * (2 * (C - L) / rng - 1)
    ddp = F["_close"] / F["_high"].rolling(lb, min_periods=1).max() - 1
    hist_rank = ddp.expanding(min_periods=lb * 4).rank(pct=True).values      # quanto è insolito questo calo per il titolo
    spx_c = spx.reindex(idx, method="ffill").values if spx is not None else None
    e_dates = set(pd.DatetimeIndex(earn).normalize()) if earn is not None and len(earn) else set()
    out, last_j = [], -1
    rollmin = pd.Series(L).rolling(lb, min_periods=lb).min().values
    for i in range(lb + {"D": 260, "W": 52, "M": 24}[tf], n - 1):
        if not (L[i] <= rollmin[i] + 1e-12 and dd[i] <= -S.PULL_K) or np.isnan(sm[i]):
            continue
        thr = L[i] * math.exp(REB * sm[i])
        j = None
        for k in range(i + 1, min(i + kc, n - 1) + 1):
            if L[k] < L[i]:
                break
            if C[k] >= thr:
                j = k
                break
        if j is None or j <= last_j:
            continue
        last_j = j
        pk = i - lb + 1 + int(np.nanargmax(Hh[i - lb + 1:i + 1]))
        pre_lo = np.nanmin(L[max(0, pk - 252 // {"D": 1, "W": 5, "M": 21}[tf]):pk + 1])
        fut = L[j + 1:j + 1 + hv]
        e = dict(_sym=None, _i=idx[i], _j=idx[j], _low=L[i], _entry=C[j])
        complete = len(fut) == hv
        e["y_vero"] = float(fut.min() > L[i]) if complete else np.nan
        # quanto spesso "terrebbe" PER PURO CASO a questa distanza dal minimo (passeggiata casuale, principio di riflessione):
        # più l'entrata è lontana dal minimo, più è facile che tenga, ma l'entrata è peggiore. Si misura solo l'ECCESSO.
        sH = sm[i] * math.sqrt(hv * {"D": 1, "W": 5, "M": 21}[tf] / 21)
        e["_pnull"] = math.erf(math.log(C[j] / L[i]) / (sH * math.sqrt(2))) if sH > 0 else np.nan
        e["y_ecc"] = e["y_vero"] - e["_pnull"] if complete else np.nan
        # operazione: stop sotto il minimo, obiettivo +TP oscillazioni
        tgt = C[j] * math.exp(TP * sm[i])
        res = np.nan
        for k in range(j + 1, min(j + hv, n - 1) + 1):
            if L[k] <= L[i]:
                res = L[i] * 0.999 / C[j] - 1; break
            if Hh[k] >= tgt:
                res = tgt / C[j] - 1; break
        else:
            if complete:
                res = C[j + hv] / C[j] - 1 if j + hv < n else np.nan
        e["y_trade"] = res - 2 * S.COST if not np.isnan(res) else np.nan
        e["y_hold"] = C[j + hv] / C[j] - 1 - 2 * S.COST if j + hv < n else np.nan
        e["y_dist_min_pct"] = C[j] / L[i] - 1
        # ── la discesa
        e["d_prof_pct"] = L[i] / Hh[pk] - 1
        e["d_prof_sig"] = dd[i]
        e["d_rarita_storica"] = hist_rank[i]
        e["d_durata"] = i - pk
        e["d_velocita"] = dd[i] / (i - pk + 1)
        e["d_quota_rally_mangiata"] = (Hh[pk] - L[i]) / max(Hh[pk] - pre_lo, 1e-9)
        e["d_rally_prima_pct"] = Hh[pk] / pre_lo - 1
        e["d_utili_nel_calo"] = float(any(t in e_dates for t in idx[pk + 1:i + 1].normalize())) if e_dates else np.nan
        gaps = (O[pk + 1:i + 1] / C[pk:i] - 1)
        e["d_gap_peggiore"] = np.nanmin(gaps) / sm[i] if len(gaps) else np.nan
        e["d_vol_calo"] = np.nanmean(V[pk:i + 1]) / np.nanmean(V[max(0, pk - 60):pk + 1])
        e["d_minimi_falsi_prima"] = sum(1 for x in out if (idx[i] - x["_j"]).days < {"D": 183, "W": 183, "M": 400}[tf])
        if spx_c is not None:
            e["d_calo_spx_pct"] = spx_c[i] / np.nanmax(spx_c[pk:i + 1]) - 1
            e["d_calo_relativo"] = e["d_prof_pct"] - e["d_calo_spx_pct"]
        # ── la candela del minimo
        row_i = F.iloc[i]
        for f in LOWBAR:
            if f in F.columns:
                e["b_" + f] = row_i[f]
        # ── il rimbalzo
        e["r_barre"] = j - i
        e["r_vol_rimbalzo_su_calo"] = np.nanmean(V[i + 1:j + 1]) / np.nanmean(V[pk:i + 1])
        e["r_flusso_dal_minimo"] = np.nansum(delta[i + 1:j + 1]) / np.nansum(V[i + 1:j + 1])
        e["r_sopra_max_candela_min"] = float(C[j] > Hh[i])
        e["r_forza_su_spx"] = ((C[j] / C[i] - 1) - (spx_c[j] / spx_c[i] - 1)) / sm[i] if spx_c is not None else np.nan
        e["r_minimo_dopo_utili"] = float(any(t in e_dates for t in idx[max(0, i - 3):i + 1].normalize())) if e_dates else np.nan
        out.append(e)
    E = pd.DataFrame(out)
    if E.empty:
        return E
    # stato completo del titolo al giorno del segnale (tutti gli ingredienti della fase 2)
    feats = [c for c in F.columns if not c.startswith(("_", "y_"))]
    E = E.join(F.loc[E["_j"], feats].reset_index(drop=True))
    # storia del titolo: quota di minimi passati confermati che hanno tenuto, solo quelli già conclusi
    hist, prev = [], []
    for k, r in E.iterrows():
        done = [p for p in prev if p[0] < r["_j"]]
        hist.append(np.mean([p[1] for p in done]) if len(done) >= 3 else np.nan)
        prev.append((idx[min(idx.get_loc(r["_j"]) + hv, n - 1)], r["y_vero"]))
    E["s_storia_minimi_tenuti"] = hist
    return E


def build(px, earn, tf):
    mkt = S.market_features(px, tf)
    spx = mkt["spx"] if mkt is not None else None
    names = [t for t in px if not t.startswith("^")]
    allE, above, cnt = [], None, None
    ma = {"D": 50, "W": 10, "M": 3}[tf]
    for q, t in enumerate(names):
        d = px[t]
        if d is None or len(d) < 600:
            continue
        d = S.resample(d[["Open", "High", "Low", "Close", "Volume"]].dropna(), tf)
        F = S.stock_features(d, tf, mkt)
        if mkt is not None:
            F = F.join(mkt.drop(columns=["spx"]), how="left")
        m = F["_close"].rolling(ma, min_periods=ma).mean()
        ab = (F["_close"] > m).astype(float).where(m.notna())
        above = ab.fillna(0) if above is None else above.add(ab.fillna(0), fill_value=0)
        cnt = ab.notna().astype(float) if cnt is None else cnt.add(ab.notna().astype(float), fill_value=0)
        E = events_for(F, d, tf, earn.get(t), spx)
        if len(E):
            E["_sym"] = t
            allE.append(E)
        if q % 50 == 0:
            print(f"  {tf}: {q}/{len(names)} titoli", end="\r")
    E = pd.concat(allE, ignore_index=True)
    br = (above / cnt.where(cnt >= 20))
    E["b_ampiezza"] = br.reindex(E["_i"]).values
    E["r_ampiezza_ora"] = br.reindex(E["_j"]).values
    E["r_ampiezza_spinta"] = E["r_ampiezza_ora"] - E["b_ampiezza"]
    if "mk_vix_pct" in E:
        E["r_vix_sgonfio"] = E["mk_vix_pct"] - E["b_mk_vix_pct"]
    return E


# ─────────── statistica: tutto raggruppato per settimana del segnale (Δ e t sulla stessa base) ───────────
def cl(E, mask, col):
    a = E[mask].dropna(subset=[col])
    if len(a) < 40:
        return np.nan, np.nan, len(a)
    w = E["_j"].dt.to_period("W")
    gb = E.dropna(subset=[col]).groupby(w)[col].mean()
    ga = a.groupby(a["_j"].dt.to_period("W"))[col].mean()
    dd = (ga - gb.reindex(ga.index)).dropna()
    if len(dd) < 20 or dd.std(ddof=1) == 0:
        return np.nan, np.nan, len(a)
    return dd.mean(), dd.mean() / (dd.std(ddof=1) / math.sqrt(len(dd))), len(a)


def _logit(p):
    p = np.clip(np.nan_to_num(p, nan=0.5), 0.01, 0.99)
    return np.log(p / (1 - p))


def per(E, span):
    return E[(E["_j"] >= span[0]) & (E["_j"] <= span[1])].reset_index(drop=True)


def conditions(dev, feats):
    cs = []
    for f in feats:
        x = dev[f].dropna()
        if x.nunique() < 2:
            continue
        if set(x.unique()) <= {0.0, 1.0}:
            cs.append((f"{f}=1", f, "eq", 1.0)); cs.append((f"{f}=0", f, "eq", 0.0))
        else:
            lo, hi = x.quantile(0.2), x.quantile(0.8)
            cs.append((f"{f} basso", f, "le", lo)); cs.append((f"{f} alto", f, "ge", hi))
    return cs


def mask(E, c):
    _, f, op, v = c
    x = E[f]
    return (x == v) if op == "eq" else (x <= v) if op == "le" else (x >= v)


def screen(dev, val, conds, ycol="y_ecc"):
    R = []
    for c in conds:
        d, t, n = cl(dev, mask(dev, c).fillna(False), ycol)
        dv, tv, nv = cl(val, mask(val, c).fillna(False), ycol)
        R.append(dict(cond=c[0], c=c, n=n, d=d, t=t, p=S.p_from_t(t), dv=dv, tv=tv, nv=nv))
    R = pd.DataFrame(R)
    R["fdr"] = S.bh(R["p"].values)
    R["replica"] = R["fdr"] & (np.sign(R["d"]) == np.sign(R["dv"])) & (R["tv"].abs() >= 2)
    return R


def show_sel(E, m, lab):
    s = E[m]
    if len(s) < 20:
        return f"{lab}: troppi pochi casi"
    return (f"{lab}: casi {len(s):5d} · minimo VERO {s.y_vero.mean() * 100:4.0f}% (per caso {s._pnull.mean() * 100:.0f}%; tutti {E.y_vero.mean() * 100:.0f}%) · "
            f"operazione con stop: vince {(s.y_trade > 0).mean() * 100:3.0f}%, media {s.y_trade.mean() * 100:+.1f}% (tutti {E.y_trade.mean() * 100:+.1f}%) · "
            f"tenendo {HVlab}: {s.y_hold.mean() * 100:+.1f}% (tutti {E.y_hold.mean() * 100:+.1f}%) · entrata sopra il minimo di {s.y_dist_min_pct.median() * 100:.1f}%")


HVlab = ""


def main(test=None):
    global HVlab
    px, earn = load(test)
    print("\n" + "═" * 118)
    print(" NEXUS FLOW · FASE 3 · MINIMI VERI CONTRO FALSI, SEGNALATI SUBITO DOPO IL RIMBALZO · incolla tutto in chat")
    print("═" * 118)
    res = {}
    for tf in ("D", "W", "M"):
        HVlab = {"D": "3 mesi", "W": "6 mesi", "M": "12 mesi"}[tf]
        E = build(px, earn, tf)
        E = E[E["_j"] < SEAL].dropna(subset=["y_vero"]).reset_index(drop=True)
        dev, val = per(E, DEV), per(E, VAL)
        name = dict(D="GIORNALIERA", W="SETTIMANALE", M="MENSILE")[tf]
        print(f"\n■ SCALA {name} · minimi candidati: sviluppo {len(dev)} · validazione {len(val)}")
        print("  " + show_sel(dev, dev.index >= 0, "TUTTI svil "))
        print("  " + show_sel(val, val.index >= 0, "TUTTI valid"))
        feats = [c for c in E.columns if not c.startswith(("_", "y_")) and E[c].dtype != object and E[c].notna().mean() > 0.5]
        conds = conditions(dev, feats)
        R = screen(dev, val, conds)
        print(f"\n  A · OGNI CARATTERISTICA (20% più estremo) · Δ = punti di minimo VERO in più contro tutti i candidati, al netto della distanza dal minimo")
        print(f"  {'caratteristica':40s} {'N svil':>7s} {'Δ svil':>7s} {'t':>6s} {'Δ valid':>8s} {'t':>6s}  esito")
        top = R.sort_values("t", key=lambda s: -s.abs()).head(25)
        for _, r in top.iterrows():
            es = "✔ REPLICA" if r.replica else ("solo sviluppo" if r.fdr else "caso")
            print(f"  {r.cond[:40]:40s} {int(r.n):7d} {S.sg(r.d):>7s} {S.sg(r.t, 1, False):>6s} {S.sg(r.dv):>8s} {S.sg(r.tv, 1, False):>6s}  {es}")
        print(f"  condizioni provate {len(R)} · passano il filtro falsi positivi {int(R.fdr.sum())} · replicano {int(R.replica.sum())}")
        # ── incroci a due tra le 40 condizioni più forti in sviluppo
        base = R[R.n >= 80].sort_values("t", key=lambda s: -s.abs()).head(40)
        cs = [r.c for _, r in base.iterrows() if r.t > 0] + [r.c for _, r in base.iterrows() if r.t < 0]
        pairs = []
        for a in range(len(cs)):
            for b in range(a + 1, len(cs)):
                if cs[a][1] == cs[b][1]:
                    continue
                md = (mask(dev, cs[a]) & mask(dev, cs[b])).fillna(False)
                if md.sum() < 60:
                    continue
                mv = (mask(val, cs[a]) & mask(val, cs[b])).fillna(False)
                d, t, n = cl(dev, md, "y_ecc")
                dv, tv, nv = cl(val, mv, "y_ecc")
                # l'incrocio deve battere ANCHE ciascuna delle due condizioni da sola
                d1, _, _ = cl(dev, mask(dev, cs[a]).fillna(False), "y_ecc")
                d2, _, _ = cl(dev, mask(dev, cs[b]).fillna(False), "y_ecc")
                pairs.append(dict(cond=f"{cs[a][0]}  E  {cs[b][0]}", ca=cs[a], cb=cs[b], n=n, d=d, t=t, p=S.p_from_t(t), dv=dv, tv=tv, nv=nv,
                                  extra=d - max(d1 if not np.isnan(d1) else -9, d2 if not np.isnan(d2) else -9)))
        P = pd.DataFrame(pairs)
        if len(P):
            P["fdr"] = S.bh(P["p"].values)
            P["replica"] = P["fdr"] & (np.sign(P.d) == np.sign(P.dv)) & (P.tv.abs() >= 2) & (P.extra > 0)
            print(f"\n  B · INCROCI A DUE (provati {len(P)}) · i migliori che REPLICANO e aggiungono qualcosa rispetto alle singole condizioni:")
            good = P[P.replica & (P.d > 0)].sort_values("dv", ascending=False).head(12)
            bad = P[P.replica & (P.d < 0)].sort_values("dv").head(6)
            for lab, G in (("→ più minimi VERI", good), ("→ più minimi FALSI (da evitare)", bad)):
                print(f"  {lab}")
                for _, r in G.iterrows():
                    print(f"    {r.cond[:78]:78s} N {int(r.n):5d}/{int(r.nv):5d}  Δ {S.sg(r.d)}/{S.sg(r.dv)}  t {S.sg(r.t, 1, False)}/{S.sg(r.tv, 1, False)}")
                if G.empty:
                    print("    nessuno")
        # ── modello combinato con le condizioni singole che replicano
        keep = list(dict.fromkeys(r.c[1] for _, r in R[R.replica].iterrows()))
        print(f"\n  C · MODELLO COMBINATO ({len(keep)} caratteristiche che replicano · allenato solo sullo sviluppo)")
        mres = None
        if len(keep) >= 2:
            mu, sd = dev[keep].mean(), dev[keep].std().replace(0, 1)
            X = lambda Q: ((Q[keep] - mu) / sd).clip(-5, 5).fillna(0).values
            w = S.logit_fit(np.c_[X(dev), _logit(dev["_pnull"].values)], dev["y_vero"].values, lam=5.0)
            pr = lambda Q: 1 / (1 + np.exp(-(np.c_[np.ones(len(Q)), X(Q), _logit(Q["_pnull"].values)] @ w)))
            pdv, pvl = pr(dev), pr(val)
            for qq in (0.8, 0.9):
                th = np.quantile(pdv, qq)
                print("  " + show_sel(dev, pdv >= th, f"top {int((1 - qq) * 100)}% svil "))
                print("  " + show_sel(val, pvl >= th, f"top {int((1 - qq) * 100)}% valid"))
            th = np.quantile(pdv, 0.2)
            print("  " + show_sel(val, pvl <= th, "peggior 20% valid (da evitare)"))
            dec = pd.qcut(pvl, 5, labels=False, duplicates="drop")
            cal = pd.DataFrame({"p": pvl, "y": val["y_vero"].values, "d": dec}).groupby("d").mean()
            print(f"    calibrazione validazione per quinti (prevista → vera): {[(round(a * 100), round(b * 100)) for a, b in zip(cal.p, cal.y)]}")
            wt = sorted(zip(keep + ["(distanza dal minimo)"], w[1:]), key=lambda z: -abs(z[1]))
            print("    pesi principali: " + " · ".join(f"{k} {v:+.2f}" for k, v in wt[:14]))
            mres = dict(keep=keep, w=w.tolist(), mu=mu.tolist(), sd=sd.tolist(), th80=float(np.quantile(pdv, 0.8)))
        res[tf] = dict(model=mres, top=top.drop(columns=["c"]).to_dict("records"))
    print("\nLegenda: minimo VERO = non più rotto nell'orizzonte · operazione = compro alla chiusura del segnale, stop appena sotto il minimo,")
    print("obiettivo +2 oscillazioni mensili, altrimenti esco a fine orizzonte (costi inclusi, tasse no) · Δ e t per settimana del segnale.")
    print("Universo: titoli oggi nell'S&P 500 (chi è uscito manca). 2019-oggi, S&P 400, Europa: SIGILLATI.")
    json.dump(res, open(os.path.join(HERE, "risultati_minimi.json"), "w"), default=lambda o: None if isinstance(o, float) and np.isnan(o) else (o.item() if hasattr(o, "item") else str(o)), indent=1)


build_cache = {}

if __name__ == "__main__":
    main()
