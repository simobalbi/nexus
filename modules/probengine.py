# ============================================================
#  NEXUS — modules/probengine.py
#  Motore probabilistico sui PERCORSI a 12 mesi (solo calcolo, niente interfaccia)
#
#  Modello
#   1. Due fonti di rischio: MERCATO (indice di riferimento) e SPECIFICO del titolo (r = β·m + e).
#   2. Volatilità che cambia nel tempo per entrambe: GJR-GARCH(1,1) (Glosten, Jagannathan & Runkle 1993),
#      stimato a quasi-massima verosimiglianza con varianza di lungo periodo fissata al campione.
#      L'effetto leva (i ribassi alzano la volatilità più dei rialzi) è nel termine γ.
#   3. Simulazione storica filtrata CONGIUNTA (Barone-Adesi, Giannopoulos & Vosper 1999): ogni giorno simulato
#      pesca un giorno VERO della storia e ne prende insieme lo shock di mercato, lo shock specifico e le ombre
#      della candela; così code spesse, asimmetrie e legame titolo-mercato nei giorni estremi restano quelli veri.
#   4. Trimestrali: i giorni di risultati sono tolti dal campione "normale" e rimessi come salti nei giorni
#      delle prossime trimestrali, pescando dai movimenti reali del titolo sulle sue trimestrali passate.
#   5. Incertezza sul livello di volatilità di lungo periodo: il GARCH da solo sottostima quanto può cambiare la
#      volatilità di un anno intero; la dispersione mancante è misurata sullo storico e aggiunta ai percorsi.
#   6. Deriva: imposta il rendimento ATTESO (media) scelto dall'esterno; la mediana risulta più bassa della
#      media di circa metà della varianza (il "costo della volatilità").
#   7. Verifica walk-forward: il modello viene fatto girare su decine di date passate usando solo i dati
#      disponibili allora; si misura quante volte il prezzo vero è finito nelle fasce e quanto erano giuste le
#      probabilità di toccare un livello. Da quegli errori si ricava una correzione di ampiezza per orizzonte
#      (calibrazione conforme, Vovk et al. 2005), a sua volta verificata fuori campione.
# ============================================================

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

TD = 252
HZ = (21, 63, 126, 252)                 # 1, 3, 6, 12 mesi in sedute
HZ_NAME = {21: "1 mese", 63: "3 mesi", 126: "6 mesi", 252: "12 mesi"}
QS = (2.5, 5, 10, 25, 50, 75, 90, 95, 97.5)
TOUCH_TESTS = ((-0.10, 63), (0.10, 63), (-0.20, 252), (0.20, 252))   # (livello, sedute) verificati nel walk-forward
MIN_OBS = 756                           # 3 anni
FIT_WIN = 2520                          # 10 anni al massimo per le stime


# ══════════════════════════════════════════════════════════
#  GJR-GARCH
# ══════════════════════════════════════════════════════════
def gjr_filter(eps, omega, alpha, gamma, beta, h0):
    """Varianze condizionate h[0..n]: h[t] vale per eps[t]; h[n] è la previsione per il giorno dopo."""
    e2 = eps * eps
    x = np.empty(len(eps) + 1)
    x[0] = h0
    x[1:] = omega + (alpha + gamma * (eps < 0)) * e2
    return np.maximum(lfilter([1.0], [1.0, -beta], x), 1e-12)


def fit_gjr(eps):
    """Stima (α, γ, β) con ω fissato dalla varianza del campione. eps in unità qualsiasi (viene riscalato)."""
    eps = np.asarray(eps, float)
    eps = eps - eps.mean()
    sc = eps.std()
    if not np.isfinite(sc) or sc <= 0:
        raise ValueError("serie costante")
    x = eps / sc
    s2 = 1.0

    def nll(th):
        a, g, b = th
        pers = a + 0.5 * g + b
        if pers >= 0.9985:
            return 1e6 + 1e6 * (pers - 0.9985)
        h = gjr_filter(x, s2 * (1 - pers), a, g, b, s2)[:-1]
        return 0.5 * float(np.sum(np.log(h) + x * x / h))

    best = None
    for st in ((0.03, 0.08, 0.90), (0.05, 0.04, 0.88), (0.02, 0.10, 0.93), (0.08, 0.00, 0.85)):
        try:
            res = minimize(nll, st, method="L-BFGS-B", bounds=((0.0, 0.25), (0.0, 0.35), (0.50, 0.995)))
            if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
                best = res
        except Exception:
            pass
    if best is None or best.fun >= 1e6:
        a, g, b = 0.03, 0.08, 0.90
        ok = False
    else:
        a, g, b = (float(v) for v in best.x)
        ok = True
    pers = a + 0.5 * g + b
    var = sc * sc
    return dict(omega=var * (1 - pers), alpha=a, gamma=g, beta=b, var=var, pers=pers, ok=ok)


# ══════════════════════════════════════════════════════════
#  PREPARAZIONE DEI DATI
# ══════════════════════════════════════════════════════════
class Prep:
    """Serie allineate del titolo e del mercato + giorni di trimestrale."""

    def __init__(self, dates, o, h, l, c, mkt, earn_mask):
        self.dates = dates
        self.o, self.h, self.l, self.c = o, h, l, c
        self.mkt = mkt
        self.r = np.r_[0.0, np.diff(np.log(c))]
        self.m = np.r_[0.0, np.diff(np.log(mkt))]
        self.earn = earn_mask
        self.n = len(c)


def make_prep(df, mkt_close, earn_dates=None):
    """df: DataFrame con Open/High/Low/Close (rettificati) indicizzato per data. mkt_close: Series dell'indice."""
    d = df[["Open", "High", "Low", "Close"]].astype(float).dropna()
    d = d[(d["Close"] > 0) & (d["Low"] > 0)]
    d = d[~d.index.duplicated(keep="last")].sort_index()
    mk = pd.Series(mkt_close).astype(float).dropna()
    mk = mk[~mk.index.duplicated(keep="last")].sort_index().reindex(d.index).ffill()
    ok = mk.notna().values
    d, mk = d[ok], mk[ok]
    if len(d) < MIN_OBS:
        raise ValueError("Storico insufficiente: servono almeno 3 anni di prezzi giornalieri.")
    c = d["Close"].values
    h = np.maximum(d["High"].values, c)
    l = np.minimum(d["Low"].values, c)
    p = Prep(d.index, d["Open"].values, h, l, c, mk.values, np.zeros(len(d), bool))
    # giorno di reazione alla trimestrale: tra il giorno dell'annuncio e il successivo, quello col movimento
    # specifico più grande (l'annuncio può arrivare prima dell'apertura o dopo la chiusura)
    if earn_dates:
        b = _ols_beta(p.r[1:], p.m[1:])
        e = np.abs(p.r - b * p.m)
        idx = d.index
        for ed in sorted(set(pd.Timestamp(x).normalize() for x in earn_dates)):
            i = int(idx.searchsorted(ed))
            if i <= 0 or i >= p.n or (idx[i] - ed).days > 4:
                continue
            j = i + 1 if (i + 1 < p.n and e[i + 1] > e[i]) else i
            p.earn[j] = True
    return p


def _ols_beta(r, m):
    v = np.var(m)
    return float(np.cov(r, m)[0, 1] / v) if v > 0 else 1.0


def beta_est(r, m, win=756):
    """Beta sugli ultimi ~3 anni, avvicinato a 1 (Blume 1971) perché i beta estremi tendono a rientrare."""
    r, m = r[-win:], m[-win:]
    b = _ols_beta(r, m)
    return float(np.clip(0.67 * b + 0.33, 0.2, 2.5)), b


# ══════════════════════════════════════════════════════════
#  STIMA E STATO A UNA CERTA DATA
# ══════════════════════════════════════════════════════════
def fit_at(p, t):
    """Parametri stimati con i soli dati fino all'indice t (compreso)."""
    a = max(1, t + 1 - FIT_WIN)
    r, m, ea = p.r[a:t + 1], p.m[a:t + 1], p.earn[a:t + 1]
    beta, beta_raw = beta_est(r, m)
    e = r - beta * m
    sd = e[~ea].std() if (~ea).sum() > 50 else e.std()
    e_fit = np.where(ea, np.clip(e, -2.0 * sd, 2.0 * sd), e)
    gm = fit_gjr(m)
    ge = fit_gjr(e_fit)
    return dict(t_fit=t, beta=beta, beta_raw=beta_raw, gm=gm, ge=ge, sd_e=float(sd), mu_m=float(m.mean()))


def state_at(p, par, t):
    """Filtra le varianze fino a t con i parametri dati; restituisce il campione di shock e lo stato di partenza."""
    a = max(1, t + 1 - FIT_WIN)
    r, m, ea = p.r[a:t + 1], p.m[a:t + 1], p.earn[a:t + 1]
    c, h, l = p.c[a:t + 1], p.h[a:t + 1], p.l[a:t + 1]
    beta, gm, ge, sd = par["beta"], par["gm"], par["ge"], par["sd_e"]
    e = r - beta * m
    e_fit = np.where(ea, np.clip(e, -2.0 * sd, 2.0 * sd), e)
    mc = m - m.mean()
    ec = e_fit - e_fit.mean()
    hm = gjr_filter(mc, gm["omega"], gm["alpha"], gm["gamma"], gm["beta"], gm["var"])
    he = gjr_filter(ec, ge["omega"], ge["alpha"], ge["gamma"], ge["beta"], ge["var"])
    sm, se = np.sqrt(hm[:-1]), np.sqrt(he[:-1])
    stot = np.sqrt(beta * beta * hm[:-1] + he[:-1])
    zm, ze = mc / sm, ec / se
    uh = np.log(h / c) / stot
    ul = np.log(l / c) / stot
    keep = ~ea
    keep[:20] = False                               # scarta l'avvio del filtro
    zm, ze, uh, ul = zm[keep], ze[keep], uh[keep], ul[keep]
    zm = (zm - zm.mean()) / zm.std()
    ze = (ze - ze.mean()) / ze.std()
    em = e[ea]
    em = em - em.mean() if len(em) else em          # la direzione della sorpresa non è prevedibile
    return dict(zm=zm, ze=ze, uh=np.clip(uh, 0, 12), ul=np.clip(ul, -12, 0), hm0=float(hm[-1]), he0=float(he[-1]),
                earn_moves=em, t=t, spot=float(p.c[t]),
                vol_now=float(math.sqrt((beta * beta * hm[-1] + he[-1]) * TD)),
                vol_long=float(math.sqrt((beta * beta * gm["var"] + ge["var"]) * TD)),
                vol_mkt_now=float(math.sqrt(hm[-1] * TD)), vol_mkt_long=float(math.sqrt(gm["var"] * TD)))


def hist_logrv_sd(p, t):
    """Dispersione storica della volatilità annua: dev. std del log della varianza realizzata su finestre di 1 anno."""
    a = max(1, t + 1 - FIT_WIN)
    r2 = p.r[a:t + 1] ** 2
    if len(r2) < 4 * TD:
        return np.nan
    cs = np.r_[0.0, np.cumsum(r2)]
    starts = np.arange(0, len(r2) - TD + 1, 21)
    rv = cs[starts + TD] - cs[starts]
    return float(np.std(np.log(np.maximum(rv, 1e-12))))


# ══════════════════════════════════════════════════════════
#  SIMULAZIONE
# ══════════════════════════════════════════════════════════
def simulate(st, par, n, T, rng, mu_d=0.0, earn_days=(), vov=0.0, keep_paths=True):
    """n percorsi di T sedute. Restituisce i log-rendimenti cumulati (chiusure), gli scostamenti di massimo e minimo
    di giornata, il log-rendimento cumulato del mercato a fine orizzonte e la varianza realizzata del primo anno."""
    beta, gm, ge = par["beta"], par["gm"], par["ge"]
    zm_p, ze_p, uh_p, ul_p = st["zm"], st["ze"], st["uh"], st["ul"]
    npool = len(zm_p)
    hm = np.full(n, st["hm0"])
    he = np.full(n, st["he0"])
    if vov > 0:                                     # livello di lungo periodo incerto, comune a mercato e specifico
        k = np.exp(vov * rng.standard_normal(n) - 0.5 * vov * vov)
    else:
        k = np.ones(n)
    om_m, om_e = gm["omega"] * k, ge["omega"] * k
    em_pool = st["earn_moves"]
    earn_days = set(int(x) for x in earn_days)
    cum = np.zeros(n)
    mcum = np.zeros(n)
    rv = np.zeros(n)
    C = np.empty((n, T), np.float32) if keep_paths else None
    HO = np.empty((n, T), np.float32) if keep_paths else None
    LO = np.empty((n, T), np.float32) if keep_paths else None
    MC = np.empty((n, len(HZ)), np.float32)
    CE = np.empty((n, len(HZ)), np.float32)         # chiusure agli orizzonti (sempre disponibili)
    RH = np.full(n, -np.inf)
    RL = np.full(n, np.inf)
    TH = {}                                         # (livello, sedute) → tocco entro l'orizzonte (solo senza percorsi)
    hz_pos = {h: i for i, h in enumerate(HZ)}
    for t in range(T):
        j = rng.integers(0, npool, n)
        sm, se = np.sqrt(hm), np.sqrt(he)
        xm = sm * zm_p[j]
        xe = se * ze_p[j]
        stot = np.sqrt(beta * beta * hm + he)
        if t in earn_days:
            if len(em_pool) >= 6:
                je = em_pool[rng.integers(0, len(em_pool), n)]
            else:
                je = 3.0 * xe
            ret = mu_d + beta * xm + je
            amp = np.maximum(1.0, np.abs(je) / np.maximum(se, 1e-9) / 3.0)
        else:
            ret = mu_d + beta * xm + xe
            amp = 1.0
        cum = cum + ret
        mcum = mcum + xm
        if t < TD:
            rv = rv + ret * ret
        ho = uh_p[j] * stot * amp
        lo = ul_p[j] * stot * amp
        if keep_paths:
            C[:, t] = cum
            HO[:, t] = ho
            LO[:, t] = lo
        else:
            RH = np.maximum(RH, cum + ho)
            RL = np.minimum(RL, cum + lo)
            for lv, hh in TOUCH_TESTS:
                if t + 1 == hh:
                    TH[(lv, hh)] = (RH >= math.log1p(lv)) if lv > 0 else (RL <= math.log1p(lv))
        if t + 1 in hz_pos:
            MC[:, hz_pos[t + 1]] = mcum
            CE[:, hz_pos[t + 1]] = cum
        hm = om_m + (gm["alpha"] + gm["gamma"] * (xm < 0)) * xm * xm + gm["beta"] * hm
        he = om_e + (ge["alpha"] + ge["gamma"] * (xe < 0)) * xe * xe + ge["beta"] * he
    return dict(C=C, HO=HO, LO=LO, MC=MC, CE=CE, rv=rv, touch=TH)


def calibrate_vov(p, par, st, t, rng):
    """Quanta incertezza sul livello di volatilità di lungo periodo serve perché la dispersione della volatilità
    annua simulata eguagli quella storica."""
    sd_h = hist_logrv_sd(p, t)
    sim = simulate(st, par, 1500, TD, rng, keep_paths=False)
    sd_s = float(np.std(np.log(np.maximum(sim["rv"], 1e-12))))
    yrs = (t + 1 - max(1, t + 1 - FIT_WIN)) / TD
    if not np.isfinite(sd_h):
        return 0.30, sd_h, sd_s
    raw = math.sqrt(max(sd_h * sd_h - sd_s * sd_s, 0.0))
    w = float(np.clip((yrs - 3) / 7, 0.0, 1.0))
    return float(np.clip(w * raw + (1 - w) * 0.30, 0.0, 0.70)), sd_h, sd_s


def _mean_fix(C, mu_ann):
    """Impone che il prezzo atteso cresca al tasso mu_ann a ogni data (correzione di martingala)."""
    T = C.shape[1]
    m = np.log(np.mean(np.exp(C.astype(np.float64)), axis=0))
    tgt = math.log1p(mu_ann) * np.arange(1, T + 1) / TD
    return (C + (tgt - m).astype(np.float32)[None, :]).astype(np.float32)


def _scale(C, cvec):
    """Allarga/stringe i percorsi attorno al percorso mediano: x → med + c(t)·(x − med)."""
    med = np.median(C, axis=0)
    return (med[None, :] + (C - med[None, :]) * cvec[None, :].astype(np.float32)).astype(np.float32)


def scale_curve(c_by_h, T):
    hs = [0] + list(HZ)
    cs = [c_by_h.get(HZ[0], 1.0)] + [c_by_h.get(h, 1.0) for h in HZ]
    return np.interp(np.arange(1, T + 1), hs, cs)


# ══════════════════════════════════════════════════════════
#  VERIFICA WALK-FORWARD
# ══════════════════════════════════════════════════════════
def _future_earn_offsets(p, t, T):
    idx = np.flatnonzero(p.earn[t + 1:t + 1 + T])
    return list(idx)


def backtest(p, t_end=None, step=21, n_paths=1500, max_origins=120, refit_every=12, rf=0.04, erp=0.05, seed=7,
             progress=None):
    """Fa girare il modello su date passate (una ogni `step` sedute) usando solo i dati fino a quella data."""
    t_end = p.n - 1 if t_end is None else t_end
    first = MIN_OBS
    origins = list(range(first, t_end - HZ[0] + 1, step))[-max_origins:]
    rng = np.random.default_rng(seed)
    rows = []
    par, vov = None, 0.3
    for k, t in enumerate(origins):
        if par is None or k % refit_every == 0:
            par = fit_at(p, t)
            st0 = state_at(p, par, t)
            vov, _, _ = calibrate_vov(p, par, st0, t, rng)
        st = state_at(p, par, t)
        mu = rf + par["beta"] * erp
        mu_d = (math.log1p(mu) - 0.5 * st["vol_now"] ** 2) / TD       # deriva del logaritmo (approssimata) per i tocchi
        sim = simulate(st, par, n_paths, TD, rng, mu_d=mu_d, earn_days=_future_earn_offsets(p, t, TD), vov=vov,
                       keep_paths=False)
        row = dict(t=t, date=p.dates[t], vol=st["vol_now"])
        lc = math.log(p.c[t])
        sig_h = np.std(p.r[max(1, t - 251):t + 1])
        for i, h in enumerate(HZ):
            x = sim["CE"][:, i].astype(np.float64)
            x = x - math.log(np.mean(np.exp(x))) + math.log1p(mu) * h / TD
            q = np.percentile(x, QS)
            for qq, v in zip(QS, q):
                row[f"q{qq}_{h}"] = v
            row[f"nq10_{h}"] = mu * h / TD - 1.2816 * sig_h * math.sqrt(h)       # confronto: normale a vol. costante
            row[f"nq90_{h}"] = mu * h / TD + 1.2816 * sig_h * math.sqrt(h)
            if t + h <= t_end:
                y = math.log(p.c[t + h]) - lc
                row[f"y_{h}"] = y
                row[f"pit_{h}"] = float((x <= y).mean())
        for lv, hh in TOUCH_TESTS:
            key = f"{'dn' if lv < 0 else 'up'}{abs(int(lv * 100))}_{hh}"
            row[f"p_{key}"] = float(sim["touch"][(lv, hh)].mean())
            if t + hh <= t_end:
                if lv > 0:
                    row[f"y_{key}"] = float(np.max(np.log(p.h[t + 1:t + hh + 1])) - lc >= math.log1p(lv))
                else:
                    row[f"y_{key}"] = float(np.min(np.log(p.l[t + 1:t + hh + 1])) - lc <= math.log1p(lv))
        rows.append(row)
        if progress:
            progress((k + 1) / len(origins))
    B = pd.DataFrame(rows)
    return B


def _norm_err(B, h):
    y, q50 = B.get(f"y_{h}"), B[f"q50_{h}"]
    if y is None:
        return None
    up = (B[f"q90_{h}"] - q50).values
    dn = (q50 - B[f"q10_{h}"]).values
    d = (y - q50).values
    return np.where(d >= 0, d / np.maximum(up, 1e-9), -d / np.maximum(dn, 1e-9))    # |errore| in unità di semi-fascia 80%


def _shrunk_scale(e_abs, h, step):
    n = len(e_abs)
    if n < 12:
        return 1.0
    raw = float(np.quantile(e_abs, 0.80))
    n_eff = n * min(1.0, step / h)
    w = n_eff / (n_eff + 8.0)
    return float(np.clip(1.0 + w * (raw - 1.0), 0.6, 2.2))


def summarize_backtest(B, step=21, t_cut=None):
    """Copertura delle fasce, correzione di ampiezza per orizzonte (verificata fuori campione), PIT,
    affidabilità delle probabilità di tocco, confronto col metodo ingenuo."""
    out = dict(n_origins=int(len(B)), hz={}, touch={}, scale={})
    if t_cut is not None:
        B = B[B["t"] <= t_cut]
    for h in HZ:
        if f"y_{h}" not in B:
            out["scale"][h] = 1.0
            continue
        ok = B[f"y_{h}"].notna().to_numpy().copy()
        if t_cut is not None:
            ok &= (B["t"].values + h <= t_cut)
        D = B[ok]
        n = len(D)
        if n < 8:
            out["scale"][h] = 1.0
            continue
        e = np.abs(_norm_err(D, h))
        y, q50 = D[f"y_{h}"].values, D[f"q50_{h}"].values
        tt = D["t"].values

        def cover(lo_q, hi_q, c):
            lo = q50 - c * (q50 - D[f"q{lo_q}_{h}"].values)
            hi = q50 + c * (D[f"q{hi_q}_{h}"].values - q50)
            return (y >= lo) & (y <= hi)

        raw = {50: float(cover(25, 75, 1.0).mean()), 80: float(cover(10, 90, 1.0).mean()), 95: float(cover(2.5, 97.5, 1.0).mean())}
        # correzione stimata SOLO con gli esiti già noti alla data di ogni previsione → copertura fuori campione
        c_oos = np.ones(n)
        for i in range(n):
            prior = e[(tt + h) <= tt[i]]
            c_oos[i] = _shrunk_scale(prior, h, step)
        oos = {50: float(cover(25, 75, c_oos).mean()), 80: float(cover(10, 90, c_oos).mean()), 95: float(cover(2.5, 97.5, c_oos).mean())}
        c_fin = _shrunk_scale(e, h, step)
        # confronto col metodo ingenuo (normale, volatilità dell'ultimo anno): punteggio di Winkler all'80%
        def winkler(lo, hi):
            return (hi - lo) + 10.0 * np.maximum(lo - y, 0) + 10.0 * np.maximum(y - hi, 0)
        lo_m = q50 - c_oos * (q50 - D[f"q10_{h}"].values)
        hi_m = q50 + c_oos * (D[f"q90_{h}"].values - q50)
        w_m = float(winkler(lo_m, hi_m).mean())
        w_n = float(winkler(D[f"nq10_{h}"].values, D[f"nq90_{h}"].values).mean())
        cov_n = float(((y >= D[f"nq10_{h}"].values) & (y <= D[f"nq90_{h}"].values)).mean())
        out["hz"][h] = dict(n=n, n_indep=max(1, int(round(n * min(1.0, step / h)))), raw=raw, oos=oos, scale=c_fin,
                            pit=D[f"pit_{h}"].values, winkler_model=w_m, winkler_naive=w_n, cover_naive=cov_n,
                            width_model=float(np.mean(hi_m - lo_m)), width_naive=float(np.mean(D[f"nq90_{h}"].values - D[f"nq10_{h}"].values)))
        out["scale"][h] = c_fin
    for lv, hh in TOUCH_TESTS:
        key = f"{'dn' if lv < 0 else 'up'}{abs(int(lv * 100))}_{hh}"
        if f"y_{key}" not in B:
            continue
        ok = B[f"y_{key}"].notna().to_numpy().copy()
        if t_cut is not None:
            ok &= (B["t"].values + hh <= t_cut)
        D = B[ok]
        if len(D) < 12:
            continue
        pr, yy = D[f"p_{key}"].values, D[f"y_{key}"].values
        base = float(yy.mean())
        brier = float(np.mean((pr - yy) ** 2))
        brier0 = float(np.mean((base - yy) ** 2))
        bins = []
        for a, b in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0001)):
            mk = (pr >= a) & (pr < b)
            if mk.sum() >= 3:
                bins.append((float(pr[mk].mean()), float(yy[mk].mean()), int(mk.sum())))
        out["touch"][(lv, hh)] = dict(n=int(len(D)), pred=float(pr.mean()), real=base, brier=brier,
                                      skill=(1 - brier / brier0) if brier0 > 0 else np.nan, bins=bins)
    return out


# ══════════════════════════════════════════════════════════
#  PREVISIONE E STATISTICHE DI PERCORSO
# ══════════════════════════════════════════════════════════
class Forecast:
    """Risultato di una simulazione: percorsi + funzioni per interrogare qualunque livello."""

    def __init__(self, p, par, st, C, HO, LO, MC, info):
        self.p, self.par, self.st = p, par, st
        self.spot = st["spot"]
        self.C = C                                              # log(P_t / P_0), chiusure
        self.DH = C + HO                                        # massimo di giornata
        self.DL = C + LO                                        # minimo di giornata
        self.RH = np.maximum.accumulate(self.DH, axis=1)       # massimo raggiunto finora (con le ombre)
        self.RL = np.minimum.accumulate(self.DL, axis=1)       # minimo raggiunto finora
        self.MC = MC
        self.info = info
        self.n, self.T = C.shape
        self.t0 = st["t"]

    # ── ventaglio ──
    def fan(self, pcts=(5, 10, 25, 50, 75, 90, 95)):
        q = np.percentile(self.C, pcts, axis=0)
        return {pc: self.spot * np.exp(q[i]) for i, pc in enumerate(pcts)}

    def sample_paths(self, k=60, seed=3):
        idx = np.random.default_rng(seed).choice(self.n, size=min(k, self.n), replace=False)
        return self.spot * np.exp(self.C[idx])

    # ── orizzonti ──
    def horizon(self, h):
        x = self.C[:, h - 1].astype(np.float64)
        q = np.percentile(x, [5, 10, 25, 50, 75, 90, 95])
        e = np.exp(x)
        dd = self.max_drawdown(h)
        return dict(h=h, p5=self.spot * math.exp(q[0]), p10=self.spot * math.exp(q[1]), p25=self.spot * math.exp(q[2]),
                    p50=self.spot * math.exp(q[3]), p75=self.spot * math.exp(q[4]), p90=self.spot * math.exp(q[5]),
                    p95=self.spot * math.exp(q[6]), mean=self.spot * float(e.mean()), p_up=float((x > 0).mean()),
                    p_dn10=float((e < 0.90).mean()), p_dn20=float((e < 0.80).mean()), p_up10=float((e > 1.10).mean()),
                    p_up20=float((e > 1.20).mean()), es5=float(e[e <= np.quantile(e, 0.05)].mean() - 1),
                    dd_med=float(np.median(dd)), dd_p10=float(np.quantile(dd, 0.10)))

    def end_dist(self, h):
        return self.spot * np.exp(self.C[:, h - 1].astype(np.float64))

    # ── livelli ──
    def _lv(self, price):
        return math.log(price / self.spot)

    def touch(self, price, h):
        """Probabilità che il livello venga TOCCATO entro h sedute (contano massimi e minimi di giornata)."""
        x = self._lv(price)
        if x >= 0:
            return float((self.RH[:, h - 1] >= x).mean())
        return float((self.RL[:, h - 1] <= x).mean())

    def end_beyond(self, price, h):
        """Probabilità che a h sedute il prezzo sia OLTRE il livello (sopra se è sopra il prezzo di oggi, sotto se sotto)."""
        x = self._lv(price)
        c = self.C[:, h - 1]
        return float((c >= x).mean()) if x >= 0 else float((c <= x).mean())

    def first_touch(self, price):
        """Seduta del primo tocco per ogni percorso (T+1 = mai)."""
        x = self._lv(price)
        hit = (self.RH >= x) if x >= 0 else (self.RL <= x)
        ft = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, self.T + 1)
        return ft

    def touch_curve(self, price):
        ft = self.first_touch(price)
        return np.array([(ft <= t).mean() for t in range(1, self.T + 1)])

    def race(self, low_price, high_price, h):
        """Chi arriva prima entro h sedute: il livello basso, quello alto o nessuno. A parità di giorno vince il basso
        (ipotesi prudente per chi è long)."""
        fl, fh = self.first_touch(low_price), self.first_touch(high_price)
        fl = np.where(fl > h, self.T + 2, fl)
        fh = np.where(fh > h, self.T + 2, fh)
        lo_first = (fl <= h) & (fl <= fh)
        hi_first = (fh <= h) & (fh < fl)
        nei = ~(lo_first | hi_first)
        days_lo = float(np.median(fl[lo_first])) if lo_first.any() else np.nan
        days_hi = float(np.median(fh[hi_first])) if hi_first.any() else np.nan
        end_nei = float(np.mean(np.exp(self.C[nei, h - 1]))) - 1 if nei.any() else np.nan
        return dict(p_low=float(lo_first.mean()), p_high=float(hi_first.mean()), p_none=float(nei.mean()),
                    days_low=days_lo, days_high=days_hi, end_none=end_nei)

    def trade(self, entry, stop, target, h):
        """Operazione long con stop e obiettivo entro h sedute: probabilità, valore atteso in R e in %, tempi.
        Se l'entrata è sotto il prezzo di oggi è un ordine limite: l'operazione parte solo se il prezzo ci arriva.
        Se stop e obiettivo cadono nello stesso giorno si assume lo stop (ipotesi prudente)."""
        if not (stop < entry < target):
            return None
        cols = np.arange(1, self.T + 1)[None, :]
        if abs(entry / self.spot - 1) < 1e-6:
            filled = np.ones(self.n, bool)
            start = np.zeros(self.n, int)
        else:
            xe = self._lv(entry)
            hit_e = ((self.DL <= xe) if xe < 0 else (self.DH >= xe)) & (cols <= h)
            filled = hit_e.any(axis=1)
            start = np.where(filled, hit_e.argmax(axis=1) + 1, self.T + 2)
        after = (cols >= start[:, None]) & (cols <= h)
        hit_s = (self.DL <= self._lv(stop)) & after
        hit_t = (self.DH >= self._lv(target)) & after
        # nel giorno dell'entrata a limite l'obiettivo non può essere stato toccato dopo l'entrata con certezza: lo si ignora
        if abs(entry / self.spot - 1) >= 1e-6:
            hit_t &= cols > start[:, None]
        fs = np.where(hit_s.any(axis=1), hit_s.argmax(axis=1) + 1, self.T + 2)
        ft = np.where(hit_t.any(axis=1), hit_t.argmax(axis=1) + 1, self.T + 2)
        stop_first = filled & (fs <= h) & (fs <= ft)
        tgt_first = filled & (ft <= h) & (ft < fs)
        open_ = filled & ~(stop_first | tgt_first)
        risk = entry - stop
        rr = (target - entry) / risk
        r_open = (self.spot * np.exp(self.C[:, h - 1].astype(np.float64)) - entry) / risk
        nf = max(int(filled.sum()), 1)
        ev_r = (tgt_first.sum() * rr - stop_first.sum() + r_open[open_].sum()) / nf
        return dict(p_fill=float(filled.mean()), p_target=float(tgt_first.sum() / nf), p_stop=float(stop_first.sum() / nf),
                    p_open=float(open_.sum() / nf), rr=float(rr), ev_r=float(ev_r), ev_pct=float(ev_r * risk / entry),
                    breakeven=1.0 / (1.0 + rr),
                    days_target=float(np.median((ft - start)[tgt_first])) if tgt_first.any() else np.nan,
                    days_stop=float(np.median((fs - start)[stop_first])) if stop_first.any() else np.nan,
                    open_mean_r=float(r_open[open_].mean()) if open_.any() else np.nan)

    def max_drawdown(self, h):
        """Discesa massima dal picco entro h sedute (sulle chiusure, partendo dal prezzo di oggi)."""
        c = self.C[:, :h]
        peak = np.maximum(np.maximum.accumulate(c, axis=1), 0.0)
        return np.exp((c - peak).min(axis=1).astype(np.float64)) - 1

    def underwater(self):
        return (self.C < 0).mean(axis=0)

    def buy_lower(self, drops=(0.03, 0.05, 0.10, 0.15), hs=(21, 63)):
        """Probabilità di poter comprare più in basso entro 1 e 3 mesi."""
        return {(d, h): self.touch(self.spot * (1 - d), h) for d in drops for h in hs}

    def market_scenarios(self, h=252):
        """Esito del titolo a seconda di cosa fa il mercato nello stesso periodo."""
        i = HZ.index(h)
        mc = self.MC[:, i].astype(np.float64)
        m = np.exp(mc - math.log(np.mean(np.exp(mc))) + self.info.get("mu_mkt", 0.0) * h / TD) - 1
        s = np.exp(self.C[:, h - 1].astype(np.float64)) - 1
        out = []
        for name, mk in (("Mercato giù oltre il 15%", m <= -0.15), ("Mercato tra −15% e −5%", (m > -0.15) & (m <= -0.05)),
                         ("Mercato tra −5% e +10%", (m > -0.05) & (m <= 0.10)), ("Mercato tra +10% e +25%", (m > 0.10) & (m <= 0.25)),
                         ("Mercato su oltre il 25%", m > 0.25)):
            if mk.sum() >= 30:
                x = s[mk]
                out.append(dict(name=name, prob=float(mk.mean()), med=float(np.median(x)), p10=float(np.quantile(x, 0.10)),
                                p90=float(np.quantile(x, 0.90)), p_loss=float((x < 0).mean()), p_dn20=float((x < -0.20).mean())))
        corr = float(np.corrcoef(self.MC[:, i], self.C[:, h - 1])[0, 1])
        return out, corr

    def risk_split(self, h=252):
        """Quanta parte della varianza del risultato a h sedute viene dal mercato, dal titolo e dalle trimestrali."""
        i = HZ.index(h)
        vt = float(np.var(self.C[:, h - 1]))
        vm = float(np.var(self.par["beta"] * self.MC[:, i]))
        em = self.st["earn_moves"]
        ne = sum(1 for d in self.info.get("earn_days", []) if d < h)
        ve = float(ne * np.var(em)) if len(em) >= 6 else 0.0
        vm, ve = min(vm, vt), min(ve, max(vt - min(vm, vt), 0))
        return dict(market=vm / vt, earnings=ve / vt, specific=max(0.0, 1 - vm / vt - ve / vt))

    def percentile_of(self, price, h):
        return float((self.C[:, h - 1] <= self._lv(price)).mean())


def project_earnings(p, t, T, next_date=None):
    """Sedute (da 0) delle prossime trimestrali entro T: la prossima data nota, poi una ogni ~63 sedute."""
    last_date = p.dates[t]
    offs = []
    first = None
    if next_date is not None:
        nd = pd.Timestamp(next_date).normalize()
        if nd > last_date:
            first = max(0, int(np.busday_count(last_date.date(), nd.date())) - 1)
    if first is None:
        past = np.flatnonzero(p.earn[:t + 1])
        if len(past):
            gap = int(np.median(np.diff(past))) if len(past) >= 3 else 63
            gap = int(np.clip(gap, 55, 70))
            first = (past[-1] + gap) - t - 1
            while first < 0:
                first += gap
        else:
            return []
    d = first
    while d < T:
        offs.append(int(d))
        d += 63
    return offs


def forecast(p, mu_ann, t=None, n=10000, T=TD, scale=None, next_earn=None, seed=11, par=None, mu_mkt_ann=0.08, vol0=None):
    """Simulazione completa alla data t (default: ultima). mu_ann = rendimento di prezzo ATTESO a 12 mesi.
    scale = correzione di ampiezza per orizzonte dalla verifica walk-forward ({21: c, 63: c, ...}).
    vol0 = volatilità annua da cui PARTIRE (es. quella implicita nelle opzioni) al posto di quella stimata dal modello:
    cambia solo il punto di partenza, poi la volatilità torna verso il suo livello di lungo periodo come sempre."""
    t = p.n - 1 if t is None else t
    rng = np.random.default_rng(seed)
    par = par or fit_at(p, t)
    st = state_at(p, par, t)
    vol_model = st["vol_now"]
    if vol0 is not None and np.isfinite(vol0) and vol0 > 0 and vol_model > 0:
        k = float(np.clip((vol0 / vol_model) ** 2, 0.25, 4.0))
        st = dict(st, hm0=st["hm0"] * k, he0=st["he0"] * k, vol_now=vol_model * math.sqrt(k), vol_mkt_now=st["vol_mkt_now"] * math.sqrt(k))
    vov, sd_h, sd_s = calibrate_vov(p, par, st, t, rng)
    if t < p.n - 1:
        earn_days = _future_earn_offsets(p, t, T)
    else:
        earn_days = project_earnings(p, t, T, next_earn)
    sim = simulate(st, par, n, T, rng, mu_d=0.0, earn_days=earn_days, vov=vov, keep_paths=True)
    C = sim["C"]
    cvec = scale_curve(scale or {}, T)
    if scale:
        C = _scale(C, cvec)
    C = _mean_fix(C, mu_ann)
    info = dict(vov=vov, sd_logrv_hist=sd_h, sd_logrv_sim=sd_s, earn_days=earn_days, mu=mu_ann, scale=scale or {},
                mu_mkt=math.log1p(mu_mkt_ann), n=n, date=p.dates[t], vol_model=vol_model,
                vol0=vol0)
    return Forecast(p, par, st, C, sim["HO"], sim["LO"], sim["MC"], info)
