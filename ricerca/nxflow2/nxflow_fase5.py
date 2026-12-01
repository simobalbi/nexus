"""
NEXUS Flow · fase 5 · ZONA DI MINIMO CON DATI NUOVI (insider, struttura della paura, credito)
==============================================================================================
Obiettivo (definito da Simone): entro a MERCATO alla chiusura, senza stop né ordini limite. Il giorno è una
"ZONA DI MINIMO" riuscita se, da lì, il titolo sale di 1 oscillazione mensile PRIMA di scendere più di mezza
oscillazione sotto il prezzo d'entrata (entro 3 mesi; sul settimanale entro 13 settimane).
Titoli ammessi ogni giorno (noto in quel giorno): media a 200 giorni crescente e rendimento a 12 mesi positivo,
in ritracciamento di almeno 1 oscillazione dal massimo dei 3 mesi. Niente bear market.

Ingredienti nuovi (tutti con la data in cui l'informazione è diventata PUBBLICA, mai prima):
  insider  · quanti dirigenti/consiglieri hanno comprato a mercato negli ultimi 30 e 90 giorni, quanti soldi
             rispetto agli scambi del titolo, acquisti a grappolo (≥2 persone diverse), acquisti di CEO/CFO
  paura    · VIX contro VIX a 3 mesi (struttura rovesciata = panico), SKEW (prezzo della protezione da crolli)
  credito (s_) · spread Baa e alto rendimento: livello rispetto all'ultimo anno e variazione a 1 mese
+ tutti gli ~100 ingredienti delle fasi 2-3 (candela, livelli, volume/assorbimento, oscillatori, medie, volatilità,
  forza relativa, calendario, VIX, ampiezza).
Metodo: screening con controllo dei falsi positivi + replica, incroci a due, modello combinato; la misura finale è la
PRECISIONE: quando il modello è molto sicuro (5%, 2% e 1% dei giorni più probabili), quante volte ha ragione davvero.
"""
import os, sys, math, json, pickle, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nxflow_scoperta as S

DEV, VAL, SEAL = S.DEV, S.VAL, S.SEAL
UP, DN = 1.0, 0.5
HZN = {"D": 63, "W": 13}


def load(test=None):
    if test is not None:
        return test
    px = S.load_universe()
    p = os.path.join(HERE, "cache", "extra.pkl")
    if not os.path.exists(p):
        sys.exit("Mancano i dati nuovi: lancia prima  python3 ricerca/nxflow2/scarica_extra.py")
    ex = pickle.load(open(p, "rb"))
    return px, ex


def market_extra(mk, idx, tf):
    out = pd.DataFrame(index=idx)
    win = {"D": 252, "W": 52}[tf]
    ff = lambda s: (S.resample(pd.DataFrame({c: s for c in ("Open", "High", "Low", "Close")} | {"Volume": 1.0}), tf)["Close"]
                    if tf != "D" else s).reindex(idx, method="ffill")
    vix = mk.get("_vix")
    if "^VIX3M" in mk and vix is not None:
        r = ff(vix) / ff(mk["^VIX3M"])
        out["p_vix_su_vix3m"] = r
        out["p_struttura_rovesciata"] = (r > 1).astype(float).where(r.notna())
        out["p_rovesciata_e_rientra"] = ((r.rolling(max(2, 10 // (5 if tf == "W" else 1))).max() > 1.05) & (r < 1)).astype(float).where(r.notna())
    if "^SKEW" in mk:
        sk = ff(mk["^SKEW"])
        out["p_skew_pct"] = sk.rolling(win, min_periods=win // 2).rank(pct=True)
    for sid, nm in (("BAA10Y", "baa"), ("BAMLH0A0HYM2", "hy")):
        if sid in mk:
            s = ff(mk[sid])
            k = {"D": 21, "W": 4}[tf]
            out[f"s_{nm}_pct"] = s.rolling(win, min_periods=win // 2).rank(pct=True)
            out[f"s_{nm}_var1m"] = s - s.shift(k)
            out[f"s_{nm}_dal_picco"] = s - s.rolling(k * 3, min_periods=k).max()
    return out


def insider_feats(ins, sym, idx, dvol):
    out = pd.DataFrame(index=idx)
    if ins is None or len(ins) == 0:
        return out
    g = ins[ins["sym"] == sym]
    if g.empty:
        for c in ("i_n30", "i_n90", "i_valore90", "i_grappolo30", "i_capo30", "i_qualcuno90"):
            out[c] = 0.0
        return out
    g = g.copy()
    g["d"] = g["filing_date"].dt.normalize()
    isboss = g["title"].fillna("").str.upper().str.contains("CEO|CHIEF EXEC|CFO|CHIEF FIN|PRESIDENT")
    day = pd.DataFrame({"n": g.groupby("d")["owner"].nunique(), "v": g.groupby("d")["value"].sum(),
                        "b": g[isboss].groupby("d")["owner"].nunique()}).fillna(0)
    cal = pd.date_range(min(day.index.min(), idx.min()), idx.max(), freq="D")
    day = day.reindex(cal, fill_value=0)
    r30, r90 = day.rolling(30, min_periods=1).sum(), day.rolling(90, min_periods=1).sum()
    out["i_n30"] = r30["n"].reindex(idx).values
    out["i_n90"] = r90["n"].reindex(idx).values
    out["i_valore90"] = (r90["v"].reindex(idx).values / dvol.values)
    out["i_grappolo30"] = (out["i_n30"] >= 2).astype(float)
    out["i_capo30"] = (r30["b"].reindex(idx).values >= 1).astype(float)
    out["i_qualcuno90"] = (out["i_n90"] >= 1).astype(float)
    return out


def label(F, tf):
    h = HZN[tf]
    L, H, C, sm = F["_low"].values, F["_high"].values, F["_close"].values, F["_sig_m"].values
    n = len(C)
    y = np.full(n, np.nan); mae = np.full(n, np.nan); r = np.full(n, np.nan)
    for t in np.where(F["_amm"].values)[0]:
        if t + h >= n or np.isnan(sm[t]):
            continue
        up, dn = C[t] * math.exp(UP * sm[t]), C[t] * math.exp(-DN * sm[t])
        hh, ll = H[t + 1:t + h + 1], L[t + 1:t + h + 1]
        iu = np.argmax(hh >= up) if (hh >= up).any() else h + 1
        idn = np.argmax(ll <= dn) if (ll <= dn).any() else h + 1
        y[t] = float(iu < idn)                     # stessa candela: conta come fallito (prudente)
        mae[t] = math.log(ll.min() / C[t]) / sm[t]
        r[t] = C[t + h] / C[t] - 1
    F["y_zona"], F["y_mae"], F["y_rend"] = y, mae, r
    return F


def build(px, ex, tf):
    mkt = S.market_features(px, tf)
    mk = dict(ex["market"]); mk["_vix"] = px["^VIX"]["Close"] if "^VIX" in px else None
    mex = market_extra(mk, mkt.index, tf) if mkt is not None else None
    ins = ex.get("insider")
    rows, above, cnt = [], None, None
    names = [t for t in px if not t.startswith("^")]
    for q, tk in enumerate(names):
        d = px[tk]
        if d is None or len(d) < 600:
            continue
        d = S.resample(d[["Open", "High", "Low", "Close", "Volume"]].dropna(), tf)
        F = S.stock_features(d, tf, mkt)
        c = F["_close"]
        ma = c.rolling({"D": 200, "W": 40}[tf]).mean()
        k12 = {"D": 252, "W": 52}[tf]
        F["z_mom12"] = c / c.shift(k12) - 1
        F["_amm"] = (ma > ma.shift({"D": 21, "W": 4}[tf])) & (F["z_mom12"] > 0) & (F["dd_sig"] <= -S.PULL_K)
        m50 = c.rolling({"D": 50, "W": 10}[tf]).mean()
        ab = (c > m50).astype(float).where(m50.notna())
        above = ab.fillna(0) if above is None else above.add(ab.fillna(0), fill_value=0)
        cnt = ab.notna().astype(float) if cnt is None else cnt.add(ab.notna().astype(float), fill_value=0)
        F = label(F, tf)
        pos = np.arange(len(F))
        am = F["_amm"].values
        ep = np.cumsum(np.r_[True, np.diff(pos[am]) > 5]) if am.any() else np.array([])
        F = F[am]
        # gruppo statistico = titolo × blocco di 2 orizzonti: i giorni che condividono lo stesso futuro non contano doppio
        F["_ep"] = pos[am] // (2 * HZN[tf]) + q * 100000
        F = F[F["y_zona"].notna()]
        if F.empty:
            continue
        dvol = (d["Close"] * d["Volume"]).rolling({"D": 20, "W": 4}[tf], min_periods=3).mean().reindex(F.index) * {"D": 63, "W": 13}[tf]
        F = F.join(insider_feats(ins, tk, F.index, dvol))
        F = F.join(mkt.drop(columns=["spx"]).reindex(F.index))
        if mex is not None:
            F = F.join(mex.reindex(F.index))
        F["_sym"] = tk
        num = F.select_dtypes("number").columns
        F[num] = F[num].astype("float32")
        rows.append(F)
        if q % 50 == 0:
            print(f"  {tf}: {q}/{len(names)} titoli", end="\r")
    P = pd.concat(rows)
    P["z_ampiezza"] = (above / cnt.where(cnt >= 20)).reindex(P.index).values
    return P[P.index < SEAL]


def cl(P, m, col="y_zona"):
    """Δ contro la media della stessa settimana; errore raggruppato DUE volte e si tiene il più prudente:
    per settimana (tanti titoli che rimbalzano insieme) e per titolo × blocco di 2 orizzonti (giorni che condividono lo stesso futuro)."""
    a = P[m]
    if len(a) < 150 or a["_ep"].nunique() < 50:
        return np.nan, np.nan, len(a)
    wk = P.index.to_period("W")
    base = P.groupby(wk)[col].transform("mean")
    dlt = (P[col] - base)[m]
    ts = []
    for g in (dlt.groupby(dlt.index.to_period("W")).mean(), dlt.groupby(a["_ep"].values).mean()):
        if len(g) < 20 or g.std(ddof=1) == 0:
            return np.nan, np.nan, len(a)
        ts.append(g.mean() / (g.std(ddof=1) / math.sqrt(len(g))))
    t = min(ts, key=abs)
    return dlt.groupby(dlt.index.to_period("W")).mean().mean(), t, len(a)


def conds(dev, feats):
    cs = []
    for f in feats:
        x = dev[f].dropna()
        if x.nunique() < 2:
            continue
        if set(np.unique(x)) <= {0.0, 1.0}:
            cs.append((f"{f}=1", f, "eq", 1.0))
        else:
            for qq, op, lab in ((0.1, "le", "basso 10%"), (0.9, "ge", "alto 10%"), (0.25, "le", "basso 25%"), (0.75, "ge", "alto 25%")):
                cs.append((f"{f} {lab}", f, op, float(x.quantile(qq))))
    return cs


def M(P, c):
    x = P[c[1]]
    return ((x == c[3]) if c[2] == "eq" else (x <= c[3]) if c[2] == "le" else (x >= c[3])).fillna(False).values


def screen_all(dev, val, feats, C, verbose=True):
    R = []
    for c in C:
        d, t, n = cl(dev, M(dev, c)); dv, tv, nv = cl(val, M(val, c))
        R.append(dict(cond=c[0], c=c, n=n, d=d, t=t, p=S.p_from_t(t), dv=dv, tv=tv, nv=nv, nuovo=c[1][:2] in ("i_", "p_", "s_")))
    R = pd.DataFrame(R)
    R["fdr"] = S.bh(R.p.values)
    R["rep"] = R.fdr & (np.sign(R.d) == np.sign(R.dv)) & (R.tv.abs() >= 2)
    pos = R[(R.t > 0) & (R.n >= 200)].sort_values("t", ascending=False)
    base = pd.concat([pos.head(30), pos[pos.nuovo].head(15)]).drop_duplicates("cond")
    cs = [r.c for _, r in base.iterrows()]
    Ms = {c[0]: (M(dev, c), M(val, c)) for c in cs}
    dmap = dict(zip(R.cond, R.d))
    pr = []
    for a in range(len(cs)):
        for b in range(a + 1, len(cs)):
            if cs[a][1] == cs[b][1]:
                continue
            md = Ms[cs[a][0]][0] & Ms[cs[b][0]][0]
            if md.sum() < 150:
                continue
            d, t, n = cl(dev, md)
            dv, tv, nv = cl(val, Ms[cs[a][0]][1] & Ms[cs[b][0]][1])
            pr.append(dict(cond=f"{cs[a][0]}  E  {cs[b][0]}", n=n, d=d, t=t, p=S.p_from_t(t), dv=dv, tv=tv, nv=nv,
                           extra=d - max(dmap[cs[a][0]], dmap[cs[b][0]])))
    Q = pd.DataFrame(pr)
    if len(Q):
        Q["fdr"] = S.bh(Q.p.values)
        Q["pv"] = [S.p_from_t(x) for x in Q.tv]
        Q["rep"] = False
        cand = Q.fdr & (Q.dv > 0) & (Q.extra > 0)
        if cand.any():
            Q.loc[cand, "rep"] = S.bh(Q.loc[cand, "pv"].values)
    return R, Q


def placebo(Z, seed):
    """Stessi giorni e stessi ingredienti, ma l'esito è preso da un altro momento dello stesso titolo
    (spostato di metà della sua storia): ogni legame vero sparisce, la struttura statistica resta."""
    Z = Z.copy()
    for col in ("y_zona", "y_mae", "y_rend"):
        Z[col] = Z.groupby("_sym")[col].transform(lambda x: np.roll(x.values, max(1, len(x) // 2)))
    return Z


def summary(P, m, lab):
    s = P[m]
    if len(s) < 25:
        return f"    {lab:24s} troppi pochi casi ({len(s)})"
    return (f"    {lab:24s} casi {len(s):6d} · ZONA RIUSCITA {s.y_zona.mean() * 100:5.1f}% (tutti {P.y_zona.mean() * 100:.1f}%) · "
            f"discesa max dopo l'entrata mediana {s.y_mae.median():+.2f} osc. (tutti {P.y_mae.median():+.2f}) · "
            f"rendimento a 3 mesi medio {s.y_rend.mean() * 100:+.1f}% (tutti {P.y_rend.mean() * 100:+.1f}%)")


def main(test=None):
    px, ex = load(test) if test is None else test
    print("\n" + "═" * 118)
    print(" NEXUS FLOW · FASE 5 · ZONA DI MINIMO CON INSIDER, PAURA E CREDITO · incolla tutto in chat")
    print("═" * 118)
    ins = ex.get("insider")
    print(f"Acquisti insider: {0 if ins is None else len(ins)} · dati di mercato nuovi: {', '.join(k for k in ex['market'])}")
    res = {}
    for tf in ("D", "W"):
        P = build(px, ex, tf)
        dev, val = P[(P.index >= DEV[0]) & (P.index <= DEV[1])], P[(P.index >= VAL[0]) & (P.index <= VAL[1])]
        nm = dict(D="GIORNALIERA", W="SETTIMANALE")[tf]
        print(f"\n■ SCALA {nm} · giorni ammessi (titoli sani in ritracciamento): sviluppo {len(dev):,} · validazione {len(val):,}".replace(",", "."))
        print(summary(dev, np.ones(len(dev), bool), "TUTTI sviluppo"))
        print(summary(val, np.ones(len(val), bool), "TUTTI validazione"))
        feats = [c for c in P.columns if not c.startswith(("_", "y_")) and dev[c].notna().mean() > 0.4 and c != "dd_sig"]
        new = [f for f in feats if f[:2] in ("i_", "p_", "s_")]
        print(f"  ingredienti: {len(feats)} (di cui nuovi: {', '.join(new) or 'nessuno — controlla extra.pkl'})")
        C = conds(dev, feats)
        R, Q = screen_all(dev, val, feats, C)
        Rn, Qn = screen_all(placebo(dev, 1), placebo(val, 2), feats, C)
        print(f"\n  CONTROLLO PLACEBO (stessi dati, esiti spostati nel tempo: qui ogni 'scoperta' è per forza falsa): "
              f"singole che replicano {int(Rn.rep.sum())} · incroci che replicano {int(Qn.rep.sum()) if len(Qn) else 0}")
        print(f"\n  A · SINGOLE CONDIZIONI · Δ = punti di zona riuscita in più (t prudente) · provate {len(R)} · filtro {int(R.fdr.sum())} · replicano {int(R.rep.sum())}")
        print(f"  {'condizione':44s} {'N svil':>7s} {'Δ svil':>7s} {'t':>6s} {'N val':>7s} {'Δ val':>7s} {'t':>6s}  esito")
        show = pd.concat([R[R.rep].sort_values("dv", ascending=False).head(15), R[R.nuovo].sort_values("t", key=lambda s: -s.abs()).head(12)]).drop_duplicates("cond")
        for _, r in show.iterrows():
            es = "✔ REPLICA" if r.rep else ("solo sviluppo" if r.fdr else "caso")
            print(f"  {('★ ' if r.nuovo else '  ') + r.cond[:42]:44s} {int(r.n):7d} {S.sg(r.d):>7s} {S.sg(r.t, 1, False):>6s} {int(r.nv):7d} {S.sg(r.dv):>7s} {S.sg(r.tv, 1, False):>6s}  {es}")
        print("  (★ = ingrediente nuovo)")
        if len(Q):
            print(f"\n  B · INCROCI A DUE (provati {len(Q)}) · replicano e battono le singole: {int(Q.rep.sum())} · i migliori in validazione:")
            for _, r in Q[Q.rep].sort_values("dv", ascending=False).head(12).iterrows():
                print(f"    {r.cond[:84]:84s} N {int(r.n):5d}/{int(r.nv):5d}  Δ {S.sg(r.d)}/{S.sg(r.dv)}  t {S.sg(r.t, 1, False)}/{S.sg(r.tv, 1, False)}")
        # modello combinato: tutti gli ingredienti, penalità forte, allenato SOLO su sviluppo
        keep = list(dict.fromkeys(r.c[1] for _, r in R[R.fdr].iterrows()))
        print(f"\n  C · MODELLO COMBINATO ({len(keep)} ingredienti che passano il filtro in sviluppo; allenato solo sullo sviluppo)")
        if len(keep) >= 2:
            mu, sd = dev[keep].mean(), dev[keep].std().replace(0, 1)
            X = lambda Z: ((Z[keep] - mu) / sd).clip(-5, 5).fillna(0).values.astype(float)
            Xd = X(dev); yd = dev.y_zona.values.astype(float)
            if len(Xd) > 400_000:
                ix = np.random.default_rng(0).choice(len(Xd), 400_000, replace=False); Xd, yd = Xd[ix], yd[ix]
            w = S.logit_fit(Xd, yd, lam=10.0)
            pf = lambda Z: 1 / (1 + np.exp(-(np.c_[np.ones(len(Z)), X(Z)] @ w)))
            pd_, pv = pf(dev), pf(val)
            for qq in (0.80, 0.95, 0.98, 0.99):
                th = np.quantile(pd_, qq)
                print(summary(dev, pd_ >= th, f"top {100 - qq * 100:.0f}% svil"))
                print(summary(val, pv >= th, f"top {100 - qq * 100:.0f}% valid"))
                dm, tt, _ = cl(val, pv >= th)
                print(f"      → validazione contro tutti: {S.sg(dm)} punti (t {S.sg(tt, 1, False)})")
            dec = pd.qcut(pv, 10, labels=False, duplicates="drop")
            cal = pd.DataFrame({"p": pv, "y": val.y_zona.values, "d": dec}).groupby("d").mean()
            print(f"    calibrazione validazione per decili (prevista → vera %): {[(round(a * 100), round(b * 100)) for a, b in zip(cal.p, cal.y)]}")
            wt = sorted(zip(keep, w[1:]), key=lambda z: -abs(z[1]))
            print("    pesi principali: " + " · ".join(f"{k} {v:+.2f}" for k, v in wt[:16]))
            # quanto aggiungono i dati nuovi: stesso modello senza ingredienti nuovi
            old = [k for k in keep if k[:2] not in ("i_", "p_", "s_")]
            if len(old) >= 2 and len(old) < len(keep):
                mu2, sd2 = dev[old].mean(), dev[old].std().replace(0, 1)
                X2 = lambda Z: ((Z[old] - mu2) / sd2).clip(-5, 5).fillna(0).values.astype(float)
                w2 = S.logit_fit(X2(dev) if len(dev) <= 400_000 else X2(dev)[ix], yd, lam=10.0)
                pv2 = 1 / (1 + np.exp(-(np.c_[np.ones(len(val)), X2(val)] @ w2)))
                th2 = np.quantile(1 / (1 + np.exp(-(np.c_[np.ones(len(dev)), X2(dev)] @ w2))), 0.95)
                print("    SENZA i dati nuovi →" + summary(val, pv2 >= th2, "top 5% valid")[4:])
            res[tf] = dict(keep=keep, w=w.tolist(), mu=mu.tolist(), sd=sd.tolist())
    print("\nLegenda: ZONA RIUSCITA = dal prezzo di chiusura il titolo sale di 1 oscillazione mensile prima di scendere di mezza")
    print("(entro 3 mesi / 13 settimane) · osc. = oscillazione mensile tipica del titolo · t per settimana (≥2 buono, ≥3 severo)")
    print("Insider: data di PUBBLICAZIONE del modulo, mai prima. Universo: oggi nell'S&P 500. 2019-oggi, S&P 400, Europa: SIGILLATI.")
    json.dump(res, open(os.path.join(HERE, "risultati_fase5.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
