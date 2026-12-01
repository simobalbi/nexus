"""
NEXUS Flow · ULTIMO GRANDE TENTATIVO · avvicinarsi il più possibile al minimo
================================================================================
Bersaglio principale "VICINO AL MINIMO": compro a mercato alla chiusura; il prezzo è entro 0,5 oscillazioni mensili
dal minimo più basso dei 3 mesi successivi E poi il titolo sale di almeno 1 oscillazione (entro 3 mesi).
Secondari: zona riuscita (fase 5), rendimento a 3 mesi, distanza mediana dal minimo vero.
Tutti i numeri sono GREZZI (quota dei casi selezionati contro quota di tutti i giorni ammessi), t raggruppato per MESE.

Ingredienti NUOVI (oltre ai ~110 delle fasi precedenti):
  MINIMI DI MERCATO (dai titoli dell'universo): quota di titoli in rialzo, volume in rialzo/ribasso, giorni "90% giù"
  e "90% su" (Lowry), 90% su dopo 90% giù, spinta di ampiezza di Zweig, McClellan, quota ai minimi a 20 g e a 52
  settimane, divergenza dei nuovi minimi (indice più basso ma meno titoli ai minimi), volume aggregato di capitolazione
  LIVELLI DEL TITOLO: VWAP ancorato al massimo, nodo di volume dell'ultimo anno più vicino sotto il prezzo (e sua forza),
  ritracciamenti di Fibonacci 50% e 61,8% del rally, minimo di swing più vicino e sua presa-e-richiusura oggi
  UTILI: giorni dagli ultimi utili, giorni ai prossimi (calendario annunciato in anticipo)
Metodo: (A) indicatori classici dei minimi, uno per uno · (B) modello ad alberi che vede tutti gli incroci, allenato a
finestre che avanzano (2007-12→13-14, 07-14→15-16, 07-16→17-18) con 3 mesi di distacco · (C) stesso modello con esiti
spostati (placebo: deve dare zero) · (D) modello finale allenato 2007-2018, provato su S&P 500 2019-oggi, S&P 400,
Europa. ATTENZIONE: questi dati li abbiamo già aperti una volta (esame della paura); è un secondo sguardo, dichiarato.
"""
import os, sys, glob, math, pickle, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nxflow_scoperta as S
import nxflow_fase5 as F5

H = 63
EARN_OK = [0]
WF = [("2007-01-01", "2012-12-31", "2013-01-01", "2014-12-31"), ("2007-01-01", "2014-12-31", "2015-01-01", "2016-12-31"),
      ("2007-01-01", "2016-12-31", "2017-01-01", "2018-12-31")]


def load(test=None):
    if test is not None:
        return test
    for c in S.CACHES:
        f = sorted(glob.glob(os.path.join(c, "prezzi_*.pkl")), key=os.path.getmtime)
        if f:
            d = pickle.load(open(f[-1], "rb"))
            break
    else:
        sys.exit("Non trovo i prezzi.")
    ex = pickle.load(open(os.path.join(HERE, "cache", "extra.pkl"), "rb"))
    return d["px"], d.get("earn", {}), ex


# ───────────── livelli del titolo, calcolati solo nei giorni ammessi ─────────────
def levels(F, d, earn, rows):
    L, Hh, C, V, sm = F["_low"].values, F["_high"].values, F["_close"].values, d["Volume"].reindex(F.index).values, F["_sig_m"].values
    tp = (Hh + L + C) / 3
    idx = F.index
    ed = (pd.DatetimeIndex(earn).normalize().unique().sort_values().values.astype("datetime64[D]")) if earn is not None and len(earn) else np.array([], dtype="datetime64[D]")
    # minimi di swing (frattali a 2 barre), noti 2 barre dopo
    sw = np.full(len(L), False)
    sw[2:-2] = (L[2:-2] < L[1:-3]) & (L[2:-2] < L[:-4]) & (L[2:-2] <= L[3:-1]) & (L[2:-2] <= L[4:])
    out = {k: np.full(len(L), np.nan) for k in ("n_avwap", "n_nodo_dist", "n_nodo_forza", "n_fib50", "n_fib618", "n_swing_dist",
                                               "n_swing_presa", "u_dagli_utili", "u_ai_utili")}
    for t in rows:
        if t < 260 or np.isnan(sm[t]) or sm[t] <= 0:
            continue
        s = sm[t] * C[t]
        pk = t - 62 + int(np.nanargmax(Hh[t - 62:t + 1]))
        vv = np.nansum(V[pk:t + 1])
        if vv > 0:
            out["n_avwap"][t] = (C[t] - np.nansum(tp[pk:t + 1] * V[pk:t + 1]) / vv) / s
        a, b = t - 251, t + 1
        cw, vw = C[a:b], V[a:b]
        ok = ~np.isnan(cw) & ~np.isnan(vw)
        if ok.sum() > 100:
            hist, edges = np.histogram(cw[ok], bins=40, weights=vw[ok])
            mids = (edges[:-1] + edges[1:]) / 2
            below = mids <= C[t]
            if below.any():
                hb = np.where(below, hist, -1)
                j = int(np.argmax(hb))
                out["n_nodo_dist"][t] = (C[t] - mids[j]) / s
                out["n_nodo_forza"][t] = hist[j] / hist.sum()
        lo = np.nanmin(L[max(0, pk - 252):pk + 1])
        rng = Hh[pk] - lo
        if rng > 0:
            out["n_fib50"][t] = (C[t] - (Hh[pk] - 0.5 * rng)) / s
            out["n_fib618"][t] = (C[t] - (Hh[pk] - 0.618 * rng)) / s
        cand = np.where(sw[t - 252:t - 1])[0] + (t - 252)
        cand = cand[cand <= t - 3]
        if len(cand):
            lv = L[cand]
            inside = lv[(lv > L[t]) & (lv < C[t])]
            if len(inside):
                lev, pres = inside.max(), 1.0
            elif (lv <= C[t]).any():
                lev, pres = lv[lv <= C[t]].max(), 0.0
            else:
                lev, pres = lv.min(), 0.0
            out["n_swing_dist"][t] = (C[t] - lev) / s
            out["n_swing_presa"][t] = pres
    for k, v in out.items():
        F[k] = v
    # utili: come nel vecchio motore (date ordinate, ricerca binaria), in giorni di calendario
    if earn is not None and len(earn):
        e = np.sort(pd.DatetimeIndex(earn).tz_localize(None).normalize().values.astype("datetime64[D]"))
        x = idx.tz_localize(None).values.astype("datetime64[D]") if idx.tz is not None else idx.values.astype("datetime64[D]")
        k = np.searchsorted(e, x, side="right")
        prev = np.where(k > 0, e[np.maximum(k - 1, 0)], np.datetime64("NaT"))
        nxt = np.where(k < len(e), e[np.minimum(k, len(e) - 1)], np.datetime64("NaT"))
        F["u_dagli_utili"] = (x - prev) / np.timedelta64(1, "D")
        F["u_ai_utili"] = (nxt - x) / np.timedelta64(1, "D")
        EARN_OK[0] += 1
    return F


def build(px, earn, ex):
    tf = "D"
    mkt = S.market_features(px, tf)
    mk = dict(ex["market"]); mk["_vix"] = px["^VIX"]["Close"] if "^VIX" in px else None
    mex = F5.market_extra(mk, mkt.index, tf)
    ins = ex.get("insider")
    agg = {}
    def acc(k, s):
        agg[k] = s.fillna(0) if k not in agg else agg[k].add(s.fillna(0), fill_value=0)
    rows = []
    names = [t for t in px if not t.startswith("^")]
    for q, tk in enumerate(names):
        d = px[tk]
        if d is None or len(d) < 600:
            continue
        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
        F = S.stock_features(d, tf, mkt)
        c, l, v = F["_close"], F["_low"], d["Volume"].reindex(F.index)
        # aggregati di mercato dall'universo
        ch = c.diff()
        ok = ch.notna().astype(float)
        acc("n", ok); acc("adv", (ch > 0).astype(float)); acc("dec", (ch < 0).astype(float))
        dv = (c * v)
        acc("upv", dv.where(ch > 0, 0)); acc("dnv", dv.where(ch < 0, 0)); acc("dvol", dv)
        acc("low20", (l <= l.rolling(20).min()).astype(float).where(l.rolling(20).min().notna()))
        acc("low252", (l <= l.rolling(252).min()).astype(float).where(l.rolling(252).min().notna()))
        m20 = c.rolling(20).mean()
        acc("sotto20", (c < m20).astype(float).where(m20.notna()))
        # ammissione come fase 5
        ma = c.rolling(200).mean()
        F["z_mom12"] = c / c.shift(252) - 1
        F["_amm"] = (ma > ma.shift(21)) & (F["z_mom12"] > 0) & (F["dd_sig"] <= -S.PULL_K)
        F = F5.label(F, tf)
        Lv, Cv, Hv, smv = F["_low"].values, F["_close"].values, F["_high"].values, F["_sig_m"].values
        n = len(Cv)
        yv = np.full(n, np.nan); dist = np.full(n, np.nan); distp = np.full(n, np.nan)
        for t in np.where(F["_amm"].values)[0]:
            if t + H >= n or np.isnan(smv[t]):
                continue
            fm = np.nanmin(Lv[t + 1:t + H + 1])
            mn = min(fm, Lv[t])
            dist[t] = math.log(Cv[t] / mn) / smv[t]
            distp[t] = Cv[t] / mn - 1
            yv[t] = float(math.log(Cv[t] / fm) / smv[t] <= 0.5 and np.nanmax(Hv[t + 1:t + H + 1]) >= Cv[t] * math.exp(smv[t]))
        F["y_vicino"], F["y_dist"], F["y_distp"] = yv, dist, distp
        rws = np.where(F["_amm"].values & ~np.isnan(yv))[0]
        if len(rws) == 0:
            continue
        F = levels(F, d, earn.get(tk) if earn else None, rws)
        F = F.iloc[rws]
        dvol = (d["Close"] * d["Volume"]).rolling(20, min_periods=3).mean().reindex(F.index) * 63
        F = F.join(F5.insider_feats(ins, tk, F.index, dvol))
        F = F.join(mkt.drop(columns=["spx"]).reindex(F.index)).join(mex.reindex(F.index))
        F["_sym"] = tk
        F["_mese"] = F.index.to_period("M").astype(str)
        num = F.select_dtypes("number").columns
        F[num] = F[num].astype("float32")
        rows.append(F)
        if q % 50 == 0:
            print(f"  {q}/{len(names)} titoli", end="\r")
    P = pd.concat(rows)
    A = pd.DataFrame(agg)
    nn = A["n"].where(A["n"] >= 20)
    B = pd.DataFrame(index=A.index)
    B["b_quota_rialzo"] = A["adv"] / nn
    B["b_vol_su_quota"] = A["upv"] / (A["upv"] + A["dnv"]).replace(0, np.nan)
    B["b_90_giu"] = (B["b_vol_su_quota"] <= 0.10).astype(float)
    B["b_90_su"] = (B["b_vol_su_quota"] >= 0.90).astype(float)
    B["b_90su_dopo_90giu"] = ((B["b_90_su"] == 1) & (B["b_90_giu"].rolling(10).max() == 1)).astype(float)
    B["b_90giu_in_5g"] = B["b_90_giu"].rolling(5).sum()
    e10 = B["b_quota_rialzo"].ewm(span=10, adjust=False).mean()
    B["b_zweig"] = ((e10 > 0.615) & (e10.rolling(10).min() < 0.40)).astype(float)
    B["b_zweig_livello"] = e10
    na = (A["adv"] - A["dec"]) / nn
    B["b_mcclellan"] = (na.ewm(span=19, adjust=False).mean() - na.ewm(span=39, adjust=False).mean()) * 1000
    B["b_quota_minimi20"] = A["low20"] / nn
    B["b_quota_minimi52s"] = A["low252"] / nn
    B["b_quota_sotto_ma20"] = A["sotto20"] / nn
    spx = px["^GSPC"]["Close"].reindex(B.index, method="ffill") if "^GSPC" in px else None
    if spx is not None:
        newlow = spx <= spx.rolling(20).min()
        B["b_divergenza_minimi"] = (newlow & (B["b_quota_minimi20"] < 0.7 * B["b_quota_minimi20"].rolling(20).max())).astype(float)
    lv = np.log(A["dvol"].replace(0, np.nan))
    B["b_volume_aggregato_z"] = (lv - lv.rolling(50).mean()) / lv.rolling(50).std()
    B["b_capitolazione"] = ((B["b_volume_aggregato_z"] > 2) & (B["b_quota_minimi20"] > 0.4)).astype(float)
    BB = B.reindex(P.index)
    for c_ in B.columns:
        P[c_] = BB[c_].values.astype("float32")
    return P


# ───────────── statistica grezza, t per mese ─────────────
def raw(P, m, col):
    s = P[m]
    if len(s) < 100 or s["_mese"].nunique() < 8:
        return np.nan, np.nan, len(s), s["_mese"].nunique() if len(s) else 0
    base = P[col].mean()
    g = s.groupby("_mese")[col].mean() - base
    t = g.mean() / (g.std(ddof=1) / math.sqrt(len(g))) if g.std(ddof=1) > 0 else np.nan
    return s[col].mean() - base, t, len(s), len(g)


def row(P, m, lab):
    s = P[m]
    if len(s) < 100:
        return f"    {lab:44s} troppo pochi casi ({len(s)})"
    d1, t1, n, nm = raw(P, m, "y_vicino")
    d3, t3, _, _ = raw(P, m, "y_rend")
    return (f"    {lab:44s} casi {n:7d} · mesi {nm:3d} · VICINO AL MINIMO {s.y_vicino.mean() * 100:5.1f}% (tutti {P.y_vicino.mean() * 100:4.1f}%; "
            f"{S.sg(d1)} t {S.sg(t1, 1, False)}) · distanza mediana dal minimo {s.y_distp.median() * 100:4.1f}% (tutti {P.y_distp.median() * 100:.1f}%) · "
            f"rend. 3m {s.y_rend.mean() * 100:+.1f}% ({S.sg(d3)} t {S.sg(t3, 1, False)})")


CLASSIC = [("90% giù negli ultimi 5 giorni", lambda P: P.b_90giu_in_5g >= 1), ("90% su dopo un 90% giù (Lowry)", lambda P: P.b_90su_dopo_90giu == 1),
           ("spinta di ampiezza di Zweig", lambda P: P.b_zweig == 1), ("McClellan sotto −80", lambda P: P.b_mcclellan < -80),
           (">40% dei titoli ai minimi di 20 giorni", lambda P: P.b_quota_minimi20 > 0.40), (">10% ai minimi di 52 settimane", lambda P: P.b_quota_minimi52s > 0.10),
           (">85% dei titoli sotto la media 20", lambda P: P.b_quota_sotto_ma20 > 0.85), ("divergenza dei nuovi minimi", lambda P: P.b_divergenza_minimi == 1),
           ("capitolazione di volume", lambda P: P.b_capitolazione == 1), ("VIX rovesciato", lambda P: P.p_struttura_rovesciata == 1),
           ("titolo sul VWAP ancorato al massimo (±0,25)", lambda P: P.n_avwap.abs() <= 0.25), ("titolo su nodo di volume forte (±0,25)", lambda P: (P.n_nodo_dist.abs() <= 0.25) & (P.n_nodo_forza >= 0.05)),
           ("titolo sul Fibonacci 61,8% (±0,25)", lambda P: P.n_fib618.abs() <= 0.25), ("titolo sul Fibonacci 50% (±0,25)", lambda P: P.n_fib50.abs() <= 0.25),
           ("presa e richiusura di un minimo di swing", lambda P: P.n_swing_presa == 1), ("entro 10 giorni DOPO gli utili", lambda P: P.u_dagli_utili <= 10),
           ("entro 10 giorni PRIMA degli utili", lambda P: P.u_ai_utili <= 10)]


def gbm():
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError:
        sys.exit("Manca scikit-learn: lancia  python3 -m pip install scikit-learn  e riprova.")
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=250, min_samples_leaf=800, l2_regularization=1.0, random_state=0)


def features(P):
    return [c for c in P.columns if not c.startswith(("_", "y_")) and c != "dd_sig" and P[c].dtype.kind == "f"]


def evaluate(P_tr, P_te, feats, lab, y="y_vicino"):
    md = gbm()
    tr = P_tr.dropna(subset=[y])
    if len(tr) > 600_000:
        tr = tr.sample(600_000, random_state=0)
    feats = [f for f in feats if tr[f].nunique() > 2]
    evaluate.last_feats = feats
    md.fit(tr[feats].values, tr[y].values.astype(int))
    p = md.predict_proba(P_te[feats].values)[:, 1]
    ptr = md.predict_proba(tr[feats].values)[:, 1]
    out = [f"  {lab}"]
    for qq in (0.80, 0.95, 0.99):
        th = np.quantile(ptr, qq)
        out.append(row(P_te, p >= th, f"modello: top {100 - qq * 100:.0f}% (soglia dall'allenamento)"))
    dec = pd.qcut(p, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"p": p, "y": P_te[y].values, "d": dec}).groupby("d").mean()
    out.append(f"    calibrazione (prevista → vera %): {[(round(a * 100), round(b * 100)) for a, b in zip(cal.p, cal.y)]}")
    return "\n".join(out), md, p


def placebo(P):
    Z = P.copy()
    for col in ("y_vicino", "y_rend", "y_distp", "y_dist", "y_zona"):
        Z[col] = Z.groupby("_sym")[col].transform(lambda x: np.roll(x.values, max(1, len(x) // 2)))
    return Z


def main(test=None):
    px, earn, ex = load(test)
    print("\n" + "═" * 118)
    print(" NEXUS FLOW · ULTIMO GRANDE TENTATIVO: AVVICINARSI AL MINIMO · incolla tutto in chat")
    print("═" * 118)
    P = build(px, earn, ex)
    feats = features(P)
    print(f"\nGiorni ammessi S&P 500: {len(P):,} · ingredienti: {len(feats)} · titoli con date degli utili: {EARN_OK[0]}".replace(",", "."))
    old = P[P.index <= "2018-12-31"]
    new = P[P.index >= "2019-01-01"]
    print("\n■ A · INDICATORI CLASSICI DEI MINIMI E LIVELLI, uno per uno (2007-2018 · poi 2019-oggi)")
    print(row(old, np.ones(len(old), bool), "TUTTI 2007-2018"))
    print(row(new, np.ones(len(new), bool), "TUTTI 2019-oggi"))
    for nm, f in CLASSIC:
        try:
            print(row(old, f(old).fillna(False).values, nm + " · 07-18"))
            print(row(new, f(new).fillna(False).values, nm + " · 19-oggi"))
        except Exception as e:
            print(f"    {nm}: non calcolabile ({e})")
    if os.environ.get("SOLO_CONFERMA"):
        WF_ = []
    else:
        WF_ = WF
    print("\n■ B · MODELLO AD ALBERI (vede tutti gli incroci) · finestre che avanzano, 3 mesi di distacco tra allenamento e prova")
    for a, b, c, d in WF_:
        tr = P[(P.index >= a) & (P.index <= pd.Timestamp(b) - pd.Timedelta(days=95))]
        te = P[(P.index >= c) & (P.index <= d)]
        txt, _, _ = evaluate(tr, te, feats, f"allenato {a[:4]}-{b[:4]} → provato {c[:4]}-{d[:4]}")
        print(row(te, np.ones(len(te), bool), "  tutti i giorni del periodo di prova"))
        print(txt)
    if not os.environ.get("SOLO_CONFERMA"):
      print("\n■ C · PLACEBO (stesso modello, esiti spostati nel tempo: il top deve essere uguale a tutti)")
      Z = placebo(P)
      txt, _, _ = evaluate(Z[Z.index <= "2014-09-30"], Z[(Z.index >= "2015-01-01") & (Z.index <= "2018-12-31")], feats, "placebo 2007-2014 → 2015-2018")
      print(txt)
    print("\n■ D · MODELLO FINALE allenato 2007-2018 → provato su dati usati una sola volta (secondo sguardo, dichiarato)")
    txt, md, p = evaluate(old[old.index <= "2018-09-30"], new, feats, "S&P 500 2019-oggi")
    print(row(new, np.ones(len(new), bool), "  tutti 2019-oggi"))
    print(txt)
    try:
        from sklearn.inspection import permutation_importance
        sm = new.dropna(subset=["y_vicino"]).sample(min(40000, len(new)), random_state=1)
        feats = evaluate.last_feats
        imp = permutation_importance(md, sm[feats].values, sm["y_vicino"].values.astype(int), n_repeats=3, random_state=0, scoring="roc_auc")
        top = sorted(zip(feats, imp.importances_mean), key=lambda z: -z[1])[:15]
        print("    ingredienti che contano di più per il modello: " + " · ".join(f"{k} {v * 100:.2f}" for k, v in top))
    except Exception:
        pass
    for name, title in (("sp400", "S&P 400"), ("europa", "EUROPA")):
        f = [os.path.join(c, f"allarga_{name}.pkl") for c in S.CACHES if os.path.exists(os.path.join(c, f"allarga_{name}.pkl"))]
        if not f:
            continue
        other = {k: v for k, v in pickle.load(open(f[0], "rb")).items() if isinstance(v, pd.DataFrame) and not k.startswith("^")}
        for k in ("^GSPC", "^VIX"):
            other[k] = px[k]
        Q = build(other, {}, ex)
        Q = Q[Q.index >= "2007-01-01"]
        feats = evaluate.last_feats
        for c_ in feats:
            if c_ not in Q:
                Q[c_] = np.nan
        pq = md.predict_proba(Q[feats].values)[:, 1]
        ptr = md.predict_proba(old[feats].values)[:, 1]
        for lab, msk in (("STESSE DATE dell'allenamento 2007-2018 (il modello conosce già quei momenti di mercato)", Q.index <= "2018-12-31"),
                         ("SOLO 2019-oggi (date mai viste: questa è la prova pulita)", Q.index >= "2019-01-01")):
            Qs, ps = Q[msk], pq[msk]
            print(f"  {title} · {lab}")
            print(row(Qs, np.ones(len(Qs), bool), "  tutti"))
            for qq in (0.80, 0.95, 0.99):
                print(row(Qs, ps >= np.quantile(ptr, qq), f"modello: top {100 - qq * 100:.0f}%"))
    print("\nLegenda: VICINO AL MINIMO = il prezzo d'entrata è entro 0,5 oscillazioni mensili dal minimo dei 3 mesi successivi e poi il")
    print("titolo sale di almeno 1 oscillazione · distanza mediana = quanto sopra il minimo vero hai comprato · numeri GREZZI, t per mese.")


if __name__ == "__main__":
    main()
