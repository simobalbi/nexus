"""
NEXUS · Salute finanziaria — la ragnatela
=========================================
Otto dimensioni della salute di un'azienda, ognuna da 0 a 100, costruite SOLO dai bilanci annuali (niente prezzo di
borsa: la salute non è la valutazione). Ogni dimensione è la media pesata di 2-4 indicatori; ogni indicatore prende
0 punti a un livello "scarso", 50 a un livello "nella norma" e 100 a un livello "eccellente" (in mezzo si interpola).

  Redditività · Crescita · Cassa · Debito · Liquidità · Stabilità · Qualità degli utili · Uso del capitale

Interattiva: scegli l'anno, confronta con un anno prima / il primo anno / i concorrenti, clicca un vertice (o scegli
la dimensione) per vedere gli indicatori che la compongono con valore, punteggio, soglie e andamento negli anni.
Banche e assicurazioni: bilanci diversi → dimensioni adattate (niente EBITDA, liquidità corrente, cassa operativa).
Le soglie sono regole pratiche uguali per tutti i settori: per il contesto vero c'è il confronto con i concorrenti.
"""
import math
import re

import numpy as np
import plotly.graph_objects as go
import streamlit as st

C = dict(card="#0A0F1A", card2="#0B101C", border="#131B2C", text="#E2E8F0", muted="#94A3B8",
         dim="#64748B", accent="#6384FF", green="#7C9BFF", red="#8C96A8", amber="#E3A857", violet="#9DB2FF")
FIN_SECTORS = {"Financial Services", "Financials"}
MONO = "'JetBrains Mono', ui-monospace, monospace"
RMAX = 118.0          # raggio massimo del grafico (100 = punteggio pieno; il resto è spazio per i numeri)


# ─────────────────────────────────────────── utilità
def _it(x, d=1):
    if x is None or not math.isfinite(x):
        return "—"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def _col(score):
    """Colore su scala rosso → ambra → verde per un punteggio 0-100."""
    if score is None:
        return C["dim"]
    t = min(max(score / 100.0, 0.0), 1.0)
    stops = [(0.0, (110, 120, 140)), (0.5, (227, 168, 87)), (1.0, (99, 132, 255))]
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
        if t <= t1:
            w = (t - t0) / (t1 - t0)
            return "#%02X%02X%02X" % tuple(int(c0[i] + (c1[i] - c0[i]) * w) for i in range(3))
    return "#7C9BFF"


def _pw(x, lo, mid, hi):
    """0 punti a 'lo', 50 a 'mid', 100 a 'hi' (vale anche se la scala è al contrario: lo > hi)."""
    if x is None or not math.isfinite(x):
        return None
    if lo > hi:
        x, lo, mid, hi = -x, -lo, -mid, -hi
    if x <= lo:
        return 0.0
    if x >= hi:
        return 100.0
    return 50.0 * (x - lo) / (mid - lo) if x < mid else 50.0 + 50.0 * (x - mid) / (hi - mid)


def _fmt(v, kind):
    if v is None or not math.isfinite(v):
        return "—"
    if kind == "pct":
        return _it(v * 100, 1) + "%"
    if kind == "pct0":
        return _it(v * 100, 0) + "%"
    if kind == "x":
        return _it(v, 1) + "x"
    if kind == "pp":
        return _it(v * 100, 1) + " punti"
    return _it(v, 2)


def _verdict(s):
    if s is None:
        return "N/D"
    return "ECCELLENTE" if s >= 80 else "SOLIDA" if s >= 65 else "NELLA NORMA" if s >= 50 else "FRAGILE" if s >= 35 else "CRITICA"


def _word(s):
    if s is None:
        return "dato mancante"
    return "eccellente" if s >= 80 else "buono" if s >= 65 else "nella norma" if s >= 45 else "debole" if s >= 25 else "scarso"


# ─────────────────────────────────────────── definizione di dimensioni e indicatori
# (chiave, etichetta, formato, scarso, norma, eccellente, peso, cosa misura)
AXES = [
    ("prof", "Redditività", "Quanto guadagna rispetto al capitale e alle vendite.", [
        ("roic", "ROIC", "pct", 0.00, 0.10, 0.25, 1.5, "Utile operativo dopo le tasse diviso il capitale investito: quanto rende ogni euro messo nell'azienda."),
        ("op_margin", "Margine operativo", "pct", 0.00, 0.12, 0.30, 1.0, "Quanto resta di ogni euro di ricavi dopo i costi operativi."),
        ("roe", "ROE", "pct", 0.00, 0.12, 0.30, 0.7, "Utile netto diviso il patrimonio degli azionisti. Gonfiato dal debito: va letto insieme alla dimensione Debito."),
    ]),
    ("growth", "Crescita", "Se ricavi e utili operativi stanno aumentando.", [
        ("rev_g", "Crescita dei ricavi (anno)", "pct", -0.10, 0.05, 0.25, 1.2, "Variazione dei ricavi rispetto all'anno prima."),
        ("rev_cagr", "Crescita media dei ricavi (3 anni)", "pct", -0.05, 0.05, 0.20, 1.0, "Crescita media annua composta sugli ultimi 3 anni: meno sensibile a un anno eccezionale."),
        ("oi_g", "Crescita dell'utile operativo", "pct", -0.20, 0.05, 0.30, 0.8, "Se l'utile operativo cresce più dei ricavi, l'azienda sta diventando più efficiente."),
    ]),
    ("cash", "Cassa", "Quanta cassa vera produce, non solo utile contabile.", [
        ("fcf_margin", "Margine di cassa libera (FCF)", "pct", 0.00, 0.08, 0.25, 1.4, "Cassa che resta dopo gli investimenti, in % dei ricavi: è quella che paga debiti, dividendi e riacquisti."),
        ("cash_conv", "Utile che diventa cassa", "x", 0.50, 1.00, 1.50, 1.0, "Cassa operativa diviso utile netto. Sotto 1 in modo stabile: una parte dell'utile resta sulla carta."),
        ("capex_cov", "Copertura degli investimenti", "x", 1.00, 2.50, 6.00, 0.6, "Quante volte la cassa operativa copre gli investimenti: più è alta, meno l'azienda dipende da soldi esterni."),
    ]),
    ("debt", "Debito", "Quanto pesa il debito e quanto facilmente lo sostiene.", [
        ("nd_ebitda", "Debito netto / EBITDA", "x", 5.00, 2.00, 0.00, 1.4, "In quanti anni di margine operativo lordo si ripagherebbe il debito al netto della cassa. Negativo = più cassa che debito."),
        ("int_cov", "Copertura degli interessi", "x", 1.50, 6.00, 20.0, 1.2, "Quante volte l'utile operativo copre gli interessi: sotto 2-3 l'azienda è vulnerabile a un anno storto."),
        ("debt_assets", "Debito / attivo", "pct", 0.60, 0.30, 0.05, 0.7, "Quota dell'attivo finanziata a debito."),
        ("eq_assets", "Patrimonio / attivo", "pct", 0.04, 0.08, 0.14, 1.5, "Per banche e assicurazioni: il cuscinetto di capitale proprio rispetto al totale dell'attivo."),
    ]),
    ("liq", "Liquidità", "Se riesce a pagare i conti dei prossimi 12 mesi.", [
        ("current", "Liquidità corrente", "x", 0.70, 1.50, 3.00, 1.2, "Attivo a breve diviso passivo a breve. Sotto 1: i debiti dell'anno superano ciò che si incassa nell'anno."),
        ("quick", "Liquidità immediata", "x", 0.50, 1.00, 2.00, 1.0, "Come sopra ma senza il magazzino, che non sempre si vende in fretta."),
        ("cash_cl", "Cassa / debiti a breve", "x", 0.10, 0.40, 1.00, 0.8, "Quanta parte dei debiti a breve è coperta dalla sola cassa già disponibile."),
    ]),
    ("stab", "Stabilità", "Quanto sono regolari i risultati negli anni disponibili.", [
        ("pos_ni", "Anni chiusi in utile", "pct0", 0.25, 0.75, 1.00, 1.2, "Quota degli anni disponibili chiusi con utile netto positivo."),
        ("pos_fcf", "Anni con cassa libera positiva", "pct0", 0.25, 0.75, 1.00, 1.0, "Quota degli anni in cui la cassa libera è stata positiva."),
        ("margin_sd", "Oscillazione del margine operativo", "pp", 0.10, 0.04, 0.01, 1.0, "Di quanti punti si muove in media il margine operativo da un anno all'altro: meno oscilla, più il business è prevedibile."),
        ("worst_rev", "Peggior anno dei ricavi", "pct", -0.25, -0.05, 0.03, 0.8, "La variazione dei ricavi nell'anno peggiore del periodo: misura quanto soffre nei momenti difficili."),
    ]),
    ("eq", "Qualità degli utili", "Se l'utile dichiarato è sostenuto da cassa e non da artifici contabili.", [
        ("accruals", "Utile non incassato / attivo", "pct", 0.10, 0.02, -0.05, 1.4, "Utile netto meno cassa operativa, in % dell'attivo. Alto e positivo = molto utile 'di carta' (crediti, rimanenze, stime)."),
        ("rec_gap", "Crediti che crescono più dei ricavi", "pp", 0.30, 0.05, -0.05, 1.0, "Crescita dei crediti verso clienti meno crescita dei ricavi: se i crediti corrono, si sta vendendo a chi paga tardi (o mai)."),
        ("inv_gap", "Magazzino che cresce più dei ricavi", "pp", 0.30, 0.05, -0.05, 0.7, "Crescita del magazzino meno crescita dei ricavi: scorte che si accumulano possono anticipare svalutazioni."),
    ]),
    ("cap", "Uso del capitale", "Come tratta i soldi degli azionisti.", [
        ("dilution", "Variazione del numero di azioni", "pct", 0.05, 0.00, -0.03, 1.2, "Più azioni = la tua fetta si riduce (diluizione). Meno azioni = riacquisti che aumentano la tua quota."),
        ("payout_cov", "Dividendi e riacquisti / cassa libera", "x", 1.60, 1.00, 0.40, 1.0, "Sopra 1 l'azienda distribuisce più cassa di quanta ne produce: lo fa a debito o consumando riserve."),
        ("nd_trend", "Variazione del debito netto / EBITDA", "x", 1.00, 0.00, -0.50, 0.8, "Di quanto è cresciuto (o sceso) il debito netto nell'anno, in anni di margine lordo."),
    ]),
]
AX_KEYS = [a[0] for a in AXES]
AX_NAME = {a[0]: a[1] for a in AXES}
AX_DESC = {a[0]: a[2] for a in AXES}
FIN_SKIP_AXES = {"liq", "cash", "eq"}
FIN_SKIP_METRICS = {"roic", "op_margin", "nd_ebitda", "int_cov", "debt_assets", "oi_g", "margin_sd", "pos_fcf", "nd_trend", "payout_cov"}
NONFIN_SKIP_METRICS = {"eq_assets"}


# ─────────────────────────────────────────── estrazione dai bilanci
def _g(fin, key, y, zero_ok=False):
    v = fin.get(key) or []
    if y >= len(v) or v[y] is None:
        return None
    x = float(v[y])
    if not math.isfinite(x) or (x == 0 and not zero_ok):
        return None
    return x


def _raw_year(fin, y, tax):
    """Indicatori grezzi dell'esercizio y (0 = il più recente). Restituisce {chiave: valore} e {chiave: punteggio forzato}."""
    r, forced = {}, {}
    g = lambda k, yy=y, z=False: _g(fin, k, yy, z)
    rev, rev1 = g("revenue_annual"), g("revenue_annual", y + 1)
    oi = g("operating_income_annual") or g("ebit_annual")
    oi1 = g("operating_income_annual", y + 1) or g("ebit_annual", y + 1)
    ni, ebitda = g("net_income_annual"), g("ebitda_annual")
    ta, eq = g("total_assets_annual"), g("total_equity_annual")
    debt, cash = g("total_debt_annual", y, True), g("cash_annual", y, True)
    ca, cl = g("current_assets_annual"), g("current_liabilities_annual")
    inv, inv1 = g("inventory_annual"), g("inventory_annual", y + 1)
    rec, rec1 = g("receivables_annual"), g("receivables_annual", y + 1)
    ic = g("invested_capital_annual")
    ocf, capex, fcf = g("operating_cf_annual"), g("capex_annual"), g("fcf_annual")
    sh, sh1 = g("shares_annual"), g("shares_annual", y + 1)
    interest = g("interest_expense_annual")
    buyb, divs = g("buybacks_annual", y, True), g("dividends_paid_annual", y, True)
    # redditività
    if oi is not None and ic and ic > 0:
        r["roic"] = oi * (1 - tax) / ic
    if oi is not None and rev:
        r["op_margin"] = oi / rev
    if ni is not None and eq and eq > 0:
        r["roe"] = ni / eq
    # crescita
    if rev and rev1:
        r["rev_g"] = rev / rev1 - 1
    rev3 = g("revenue_annual", y + 3)
    if rev and rev3 and rev3 > 0 and rev > 0:
        r["rev_cagr"] = (rev / rev3) ** (1 / 3) - 1
    if oi is not None and oi1 is not None and oi1 != 0:
        r["oi_g"] = float(np.clip((oi - oi1) / abs(oi1), -2, 2))
    # cassa
    if fcf is not None and rev:
        r["fcf_margin"] = fcf / rev
    if ocf is not None and ni is not None and ni > 0:
        r["cash_conv"] = ocf / ni
    if ocf is not None and capex is not None and capex != 0:
        r["capex_cov"] = ocf / abs(capex)
    # debito
    if debt is not None and cash is not None:
        nd = debt - cash
        if ebitda and ebitda > 0:
            r["nd_ebitda"] = nd / ebitda
        elif ebitda is not None and nd > 0:
            r["nd_ebitda"] = float("nan")
            forced["nd_ebitda"] = 0.0                       # debito netto con margine lordo negativo
        nd1 = None
        d1, c1 = g("total_debt_annual", y + 1, True), g("cash_annual", y + 1, True)
        if d1 is not None and c1 is not None:
            nd1 = d1 - c1
        if nd1 is not None and ebitda and ebitda > 0:
            r["nd_trend"] = (nd - nd1) / ebitda
    if oi is not None and interest:
        r["int_cov"] = oi / abs(interest)
    elif oi is not None and oi > 0 and debt is not None and debt == 0:
        r["int_cov"] = float("inf")
        forced["int_cov"] = 100.0                           # nessun debito, nessun interesse
    if debt is not None and ta:
        r["debt_assets"] = debt / ta
    if eq is not None and ta:
        r["eq_assets"] = eq / ta
    # liquidità
    if ca and cl:
        r["current"] = ca / cl
        r["quick"] = (ca - (inv or 0.0)) / cl
    if cash is not None and cl:
        r["cash_cl"] = cash / cl
    # qualità degli utili
    if ni is not None and ocf is not None and ta:
        r["accruals"] = (ni - ocf) / ta
    if rec and rec1 and "rev_g" in r:
        r["rec_gap"] = (rec / rec1 - 1) - r["rev_g"]
    if inv and inv1 and "rev_g" in r:
        r["inv_gap"] = (inv / inv1 - 1) - r["rev_g"]
    # uso del capitale
    if sh and sh1:
        r["dilution"] = sh / sh1 - 1
    pay = abs(buyb or 0.0) + abs(divs or 0.0)
    if pay > 0 and fcf is not None:
        if fcf > 0:
            r["payout_cov"] = pay / fcf
        else:
            r["payout_cov"] = float("nan")
            forced["payout_cov"] = 0.0                      # distribuisce cassa che non produce
    return r, forced


def _stability(fin, n):
    """Indicatori calcolati sull'intero periodo disponibile."""
    r = {}
    ni = [_g(fin, "net_income_annual", y) for y in range(n)]
    ni = [x for x in ni if x is not None]
    if len(ni) >= 3:
        r["pos_ni"] = sum(x > 0 for x in ni) / len(ni)
    fc = [_g(fin, "fcf_annual", y) for y in range(n)]
    fc = [x for x in fc if x is not None]
    if len(fc) >= 3:
        r["pos_fcf"] = sum(x > 0 for x in fc) / len(fc)
    mg = []
    for y in range(n):
        oi = _g(fin, "operating_income_annual", y) or _g(fin, "ebit_annual", y)
        rv = _g(fin, "revenue_annual", y)
        if oi is not None and rv:
            mg.append(oi / rv)
    if len(mg) >= 3:
        r["margin_sd"] = float(np.mean(np.abs(np.diff(mg))))
    rv = [_g(fin, "revenue_annual", y) for y in range(n)]
    gs = [rv[y] / rv[y + 1] - 1 for y in range(n - 1) if rv[y] and rv[y + 1]]
    if len(gs) >= 2:
        r["worst_rev"] = float(min(gs))
    return r


def compute(data):
    """Punteggi per anno. Restituisce None se i bilanci non bastano."""
    fin = (data or {}).get("financials") or {}
    info = (data or {}).get("info") or {}
    dates = fin.get("dates_annual") or []
    n = min(len(fin.get("revenue_annual") or []), len(dates)) if dates else len(fin.get("revenue_annual") or [])
    if n < 2:
        return None
    financial = info.get("sector") in FIN_SECTORS
    tx, pt = fin.get("tax_provision_annual") or [], fin.get("pretax_income_annual") or []
    rates = [a / b for a, b in zip(tx, pt) if b and b > 0 and a is not None]
    tax = float(np.clip(np.median(rates), 0.0, 0.35)) if rates else 0.21
    stab = _stability(fin, n)
    years = []
    for y in range(n):
        raw, forced = _raw_year(fin, y, tax)
        raw.update(stab)
        axes = {}
        for key, name, _, metrics in AXES:
            if financial and key in FIN_SKIP_AXES:
                continue
            rows, num, den = [], 0.0, 0.0
            for mk, lab, kind, lo, mid, hi, w, desc in metrics:
                if (financial and mk in FIN_SKIP_METRICS) or (not financial and mk in NONFIN_SKIP_METRICS):
                    continue
                v = raw.get(mk)
                sc = forced.get(mk) if mk in forced else _pw(v, lo, mid, hi) if v is not None else None
                rows.append(dict(key=mk, label=lab, kind=kind, value=v, score=sc, lo=lo, mid=mid, hi=hi, weight=w, desc=desc))
                if sc is not None:
                    num += sc * w
                    den += w
            axes[key] = dict(score=num / den if den > 0 else None, metrics=rows)
        have = [a["score"] for a in axes.values() if a["score"] is not None]
        label = str(dates[y])[:4] if y < len(dates) else f"-{y}"
        years.append(dict(y=y, label=label, date=str(dates[y]) if y < len(dates) else "", axes=axes,
                          overall=float(np.mean(have)) if len(have) >= 4 else None, n_axes=len(have)))
    need = [k for k in AX_KEYS if k in years[0]["axes"] and years[0]["axes"][k]["score"] is not None]
    if len(need) < 4:
        return None
    usable = []
    for yy in years:
        if all(yy["axes"][k]["score"] is not None for k in need):
            yy["overall"] = float(np.mean([yy["axes"][k]["score"] for k in need]))
            yy["n_axes"] = len(need)
            usable.append(yy)
        else:
            break                                         # gli anni devono essere consecutivi a partire dall'ultimo
    met = (data or {}).get("metrics") or {}
    return dict(years=usable, keys=need, financial=financial,
                altman=None if financial else met.get("altman_z"), piotroski=met.get("piotroski_f"),
                name=info.get("name") or "", sector=info.get("sector") or "")


# ─────────────────────────────────────────── grafico
NOTE = {"nd_ebitda": "EBITDA negativo", "payout_cov": "cassa libera negativa", "int_cov": "nessun debito"}


def _val(m):
    if m["value"] is not None and math.isfinite(m["value"]):
        return _fmt(m["value"], m["kind"])
    return NOTE.get(m["key"], "—") if m["score"] is not None else "—"


def _hover(ax):
    parts = [f"{m['label']}: <b>{_val(m)}</b>" for m in ax["metrics"]]
    return "<br>".join(parts)


def _poly(H, yr, keys):
    r = [yr["axes"][k]["score"] if yr["axes"].get(k) and yr["axes"][k]["score"] is not None else 0.0 for k in keys]
    return r + r[:1]


def radar(H, yi, ghost=None, ghost_name="", peers=None, sel=None):
    keys = H["keys"]
    yr = H["years"][yi]
    names = [AX_NAME[k] for k in keys]
    theta = names + names[:1]
    fig = go.Figure()
    # anelli di riferimento
    ring = [names[i % len(names)] for i in range(len(names) + 1)]
    for lvl, colr, dash, wd in ((50, _rgba(C["muted"], 0.45), "dot", 1.2), (100, _rgba(C["muted"], 0.40), "solid", 1.2)):
        fig.add_trace(go.Scatterpolar(r=[lvl] * len(ring), theta=ring, mode="lines", hoverinfo="skip", showlegend=False,
                                      line=dict(color=colr, width=wd, dash=dash, shape="spline", smoothing=0)))
    if peers:
        fig.add_trace(go.Scatterpolar(r=[peers.get(k) or 0 for k in keys] + [peers.get(keys[0]) or 0], theta=theta, mode="lines", name="mediana concorrenti",
                                      line=dict(color=C["violet"], width=2, dash="dash"), fill="toself", fillcolor=_rgba(C["violet"], 0.06),
                                      hovertemplate="%{theta}: <b>%{r:.0f}</b><extra>mediana concorrenti</extra>"))
    if ghost is not None:
        fig.add_trace(go.Scatterpolar(r=_poly(H, ghost, keys), theta=theta, mode="lines", name=ghost_name,
                                      line=dict(color=_rgba(C["muted"], 0.75), width=1.6, dash="dash"), fill="toself", fillcolor=_rgba(C["muted"], 0.05),
                                      hovertemplate="%{theta}: <b>%{r:.0f}</b><extra>" + ghost_name + "</extra>"))

    def main(y_):
        sc = [y_["axes"][k]["score"] for k in keys]
        return go.Scatterpolar(
            r=_poly(H, y_, keys), theta=theta, mode="lines+markers+text", name=y_["label"],
            line=dict(color=C["accent"], width=2.6), fill="toself", fillcolor=_rgba(C["accent"], 0.16),
            marker=dict(size=[15 if k == sel else 10 for k in keys] + [15 if keys[0] == sel else 10],
                        color=[_col(s) for s in sc] + [_col(sc[0])], line=dict(color="#05080F", width=2)),
            text=[f"<b>{s:.0f}</b>" if s is not None else "n/d" for s in sc] + [""], textposition="top center",
            textfont=dict(size=12, color=C["text"], family="JetBrains Mono, monospace"),
            hoverinfo="skip")

    fig.add_trace(main(yr))
    idx_main = len(fig.data) - 1
    # vertici cliccabili: punti invisibili su assi cartesiani sovrapposti alla ragnatela (i clic sui grafici polari non
    # vengono riportati a Streamlit); portano anche il riquadro con i dettagli al passaggio del mouse
    n = len(keys)
    ang = [math.radians(90 - 360.0 * i / n) for i in range(n)]
    rr = [yr["axes"][k]["score"] or 0.0 for k in keys]
    fig.add_trace(go.Scatter(
        x=[r_ * math.cos(a) for r_, a in zip(rr, ang)], y=[r_ * math.sin(a) for r_, a in zip(rr, ang)], mode="markers", showlegend=False,
        marker=dict(size=30, color="rgba(0,0,0,0)", line=dict(width=0)), selected=dict(marker=dict(opacity=0)), unselected=dict(marker=dict(opacity=0)),
        customdata=[[AX_NAME[k], yr["axes"][k]["score"] or 0.0, _hover(yr["axes"][k])] for k in keys],
        hovertemplate="<b>%{customdata[0]} · %{customdata[1]:.0f}/100</b><br>%{customdata[2]}<extra>" + yr["label"] + " · clicca per aprire</extra>"))
    idx_click = len(fig.data) - 1
    older = [i for i in range(len(H["years"]) - 1, yi, -1)]
    if older:                                             # animazione: dal primo anno disponibile a quello scelto
        fig.frames = [go.Frame(data=[main(H["years"][i])], traces=[idx_main], name=H["years"][i]["label"]) for i in older + [yi]]
        fig.update_layout(updatemenus=[dict(
            type="buttons", showactive=False, x=0.0, y=1.12, xanchor="left", yanchor="top", bgcolor="#0B101C", bordercolor=C["border"],
            font=dict(color=C["text"], size=11), pad=dict(l=6, r=6, t=3, b=3),
            buttons=[dict(label=f"▶  Evoluzione {H['years'][older[0]]['label']} → {yr['label']}", method="animate",
                          args=[None, dict(frame=dict(duration=900, redraw=True), transition=dict(duration=650, easing="cubic-in-out"), fromcurrent=False)])])])
    fig.update_layout(
        height=520, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=70, r=70, t=64, b=44), clickmode="event+select", dragmode=False,
        xaxis=dict(range=[-RMAX, RMAX], visible=False, fixedrange=True, domain=[0, 1], constrain="domain"),
        yaxis=dict(range=[-RMAX, RMAX], visible=False, fixedrange=True, domain=[0, 1], scaleanchor="x", scaleratio=1, constrain="domain"),
        font=dict(family="Inter, -apple-system, sans-serif", color=C["muted"], size=12),
        hoverlabel=dict(bgcolor="#0A0F1A", bordercolor=C["border"], font=dict(color=C["text"], size=12), align="left"),
        showlegend=bool(ghost is not None or peers), legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.08, font=dict(size=11, color=C["muted"]), bgcolor="rgba(0,0,0,0)"),
        polar=dict(bgcolor="rgba(0,0,0,0)", domain=dict(x=[0, 1], y=[0, 1]), gridshape="linear",
                   radialaxis=dict(range=[0, RMAX], tickvals=[25, 50, 75, 100], tickfont=dict(size=9, color=C["dim"]), angle=90, tickangle=90,
                                   gridcolor="rgba(148,163,184,0.10)", linecolor="rgba(0,0,0,0)", showline=False),
                   angularaxis=dict(tickfont=dict(size=13, color=C["text"]), gridcolor="rgba(148,163,184,0.12)", linecolor="rgba(0,0,0,0)", rotation=90, direction="clockwise")))
    return fig, idx_click


# ─────────────────────────────────────────── pezzi HTML
def _spark(vals, kind, lo, hi):
    """Mini-andamento dal più vecchio al più recente."""
    pts = [(i, v) for i, v in enumerate(vals) if v is not None and math.isfinite(v)]
    if len(pts) < 2:
        return ""
    vs = [v for _, v in pts]
    a, b = min(vs), max(vs)
    if b - a < 1e-12:
        a, b = a - 1, b + 1
    W, Hh, n = 96, 26, len(vals)
    xy = [(4 + (W - 8) * i / (n - 1), Hh - 4 - (Hh - 8) * (v - a) / (b - a)) for i, v in pts]
    better = (vs[-1] - vs[0]) * (1 if hi > lo else -1)
    col = C["green"] if better > 0 else C["red"] if better < 0 else C["muted"]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
    return (f"<svg width='{W}' height='{Hh}' viewBox='0 0 {W} {Hh}' style='display:block'><polyline points='{path}' fill='none' stroke='{col}' "
            f"stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/><circle cx='{xy[-1][0]:.1f}' cy='{xy[-1][1]:.1f}' r='2.6' fill='{col}'/></svg>")


def _metric_card(m, hist, labels):
    sc = m["score"]
    col = _col(sc)
    val = _val(m)
    bar = (f"<div style='position:relative;height:7px;border-radius:4px;background:#131B2C;margin:10px 0 4px'>"
           f"<div style='position:absolute;left:0;top:0;height:7px;border-radius:4px;width:{sc or 0:.0f}%;background:{col}'></div>"
           f"<div style='position:absolute;left:50%;top:-3px;width:1px;height:13px;background:{C['dim']}'></div></div>") if sc is not None else ""
    scale = (f"<div style='display:flex;justify-content:space-between;font-size:0.66rem;color:{C['dim']};font-family:{MONO}'>"
             f"<span>{_fmt(m['lo'], m['kind'])}</span><span>{_fmt(m['mid'], m['kind'])}</span><span>{_fmt(m['hi'], m['kind'])}</span></div>"
             f"<div style='display:flex;justify-content:space-between;font-size:0.62rem;color:{C['dim']};text-transform:uppercase;letter-spacing:0.8px'>"
             f"<span>scarso</span><span>norma</span><span>eccellente</span></div>") if sc is not None else ""
    sp = _spark(hist, m["kind"], m["lo"], m["hi"])
    trend = (f"<div style='display:flex;align-items:center;gap:8px;margin-top:10px'>{sp}<span style='font-size:0.68rem;color:{C['dim']}'>"
             f"{labels[0]} → {labels[-1]}</span></div>") if sp else ""
    return (f"<div style='background:{C['card']};border:1px solid {C['border']};border-radius:12px;padding:14px 16px;height:100%'>"
            f"<div style='display:flex;justify-content:space-between;align-items:baseline;gap:8px'>"
            f"<div style='font-size:0.8rem;color:{C['muted']};font-weight:600'>{m['label']}</div>"
            f"<div style='font-size:0.7rem;color:{col};font-weight:700;white-space:nowrap'>{f'{sc:.0f}/100 · {_word(sc)}' if sc is not None else 'dato mancante'}</div></div>"
            f"<div style='font-size:1.45rem;font-weight:700;color:{C['text']};font-family:{MONO};margin-top:4px'>{val}</div>"
            f"{bar}{scale}{trend}"
            f"<div style='font-size:0.76rem;color:{C['dim']};line-height:1.45;margin-top:10px'>{m['desc']}</div></div>")


def _ring(score, sub):
    col = _col(score)
    pct = 0 if score is None else score
    return (f"<div style='display:flex;align-items:center;gap:18px'>"
            f"<div style='width:118px;height:118px;border-radius:50%;background:conic-gradient({col} {pct * 3.6:.0f}deg, #131B2C 0deg);display:flex;align-items:center;justify-content:center;flex:none'>"
            f"<div style='width:94px;height:94px;border-radius:50%;background:#070B14;display:flex;flex-direction:column;align-items:center;justify-content:center'>"
            f"<div style='font-size:2rem;font-weight:700;color:{col};font-family:{MONO};line-height:1'>{'—' if score is None else f'{score:.0f}'}</div>"
            f"<div style='font-size:0.58rem;color:{C['dim']};letter-spacing:1.4px;margin-top:3px'>SU 100</div></div></div>"
            f"<div><div style='font-size:0.66rem;color:{C['dim']};text-transform:uppercase;letter-spacing:1.6px'>Salute finanziaria</div>"
            f"<div style='font-size:1.25rem;font-weight:700;color:{col};letter-spacing:0.5px'>{_verdict(score)}</div>"
            f"<div style='font-size:0.78rem;color:{C['muted']};margin-top:2px'>{sub}</div></div></div>")


def _chip(txt, col):
    return (f"<span style='display:inline-block;border:1px solid {_rgba(col, 0.55)};color:{col};background:{_rgba(col, 0.08)};border-radius:50px;"
            f"padding:3px 11px;font-size:0.74rem;margin:0 6px 6px 0'>{txt}</span>")


def _diagnosis(H, yi):
    yr, keys = H["years"][yi], H["keys"]
    sc = sorted([(yr["axes"][k]["score"], k) for k in keys if yr["axes"][k]["score"] is not None], reverse=True)
    out = []
    if sc:
        top = [f"<b style='color:{C['text']}'>{AX_NAME[k]}</b> ({s:.0f})" for s, k in sc[:2] if s >= 60]
        if top:
            out.append(("Punti di forza", " e ".join(top), C["green"]))
        low = [f"<b style='color:{C['text']}'>{AX_NAME[k]}</b> ({s:.0f})" for s, k in sc[::-1][:2] if s < 50]
        if low:
            out.append(("Da tenere d'occhio", " e ".join(low), C["red"]))
        elif sc[-1][0] < 65:
            out.append(("Il lato meno forte", f"<b style='color:{C['text']}'>{AX_NAME[sc[-1][1]]}</b> ({sc[-1][0]:.0f}), comunque nella norma", C["amber"]))
    if len(H["years"]) > yi + 1:
        old = H["years"][-1]
        ch = [(yr["axes"][k]["score"] - old["axes"][k]["score"], k) for k in keys
              if yr["axes"][k]["score"] is not None and old["axes"].get(k) and old["axes"][k]["score"] is not None and k != "stab"]
        if ch:
            up, dn = max(ch), min(ch)
            bits = []
            if up[0] >= 5:
                bits.append(f"migliora <b style='color:{C['text']}'>{AX_NAME[up[1]]}</b> (+{up[0]:.0f})")
            if dn[0] <= -5:
                bits.append(f"peggiora <b style='color:{C['text']}'>{AX_NAME[dn[1]]}</b> ({dn[0]:.0f})")
            if bits:
                out.append((f"Dal {old['label']}", " · ".join(bits), C["accent"]))
    return "".join(f"<div style='margin-top:9px;font-size:0.84rem;color:{C['muted']};line-height:1.5'><span style='color:{c};font-weight:700;font-size:0.68rem;"
                   f"text-transform:uppercase;letter-spacing:1.2px'>{t}</span><br>{b}</div>" for t, b, c in out)


def _matrix(H):
    keys, yrs = H["keys"], H["years"][::-1]
    th = "".join(f"<th style='padding:7px 10px;font-size:0.68rem;color:{C['dim']};text-transform:uppercase;letter-spacing:1px;text-align:center'>{y['label']}</th>" for y in yrs)
    rows = ""
    for k in keys + ["__all"]:
        nm = "Salute complessiva" if k == "__all" else AX_NAME[k]
        tds = ""
        for y in yrs:
            s = y["overall"] if k == "__all" else y["axes"][k]["score"]
            c = _col(s)
            tds += (f"<td style='padding:6px 10px;text-align:center'><span style='display:inline-block;min-width:44px;padding:3px 0;border-radius:6px;"
                    f"background:{_rgba(c, 0.14)};color:{c};font-family:{MONO};font-weight:700;font-size:0.82rem'>{'—' if s is None else f'{s:.0f}'}</span></td>")
        bt = f"border-top:1px solid {C['border']};" if k == "__all" else ""
        rows += f"<tr style='{bt}'><td style='padding:6px 10px;font-size:0.82rem;color:{C['text'] if k == '__all' else C['muted']};font-weight:{700 if k == '__all' else 400}'>{nm}</td>{tds}</tr>"
    return f"<table style='width:100%;border-collapse:collapse;background:{C['card']};border:1px solid {C['border']};border-radius:12px'><tr><th></th>{th}</tr>{rows}</table>"


# ─────────────────────────────────────────── concorrenti
def _peer_scores(ticker):
    from modules.peers import auto_peers
    from dataengine.fetcher import fetch_all
    res = auto_peers(ticker, 6)
    tickers = (res[0] if isinstance(res, tuple) else res) or []
    out = []
    for pt in tickers[:6]:
        try:
            Hp = compute(fetch_all(pt, force_refresh=False))
            if Hp:
                y0 = Hp["years"][0]
                out.append(dict(ticker=pt, name=Hp["name"] or pt, overall=y0["overall"], axes={k: y0["axes"][k]["score"] for k in Hp["keys"]}))
        except Exception:
            continue
    return out


# ─────────────────────────────────────────── blocco per la scheda Overview
def render_health_block(ticker, data):
    H = compute(data)
    st.markdown("#### 🕸️ Salute finanziaria")
    if H is None:
        st.caption("Bilanci annuali insufficienti per costruire la ragnatela (servono almeno due esercizi completi).")
        return
    years, keys = H["years"], H["keys"]
    labels = [y["label"] for y in years]
    k_ = lambda s: f"hl_{s}_{ticker}"

    c_y, c_cmp = st.columns([1, 1.6])
    with c_y:
        opts = labels[::-1]
        if hasattr(st, "segmented_control"):
            ylab = st.segmented_control("Esercizio", opts, default=opts[-1], key=k_("year")) or opts[-1]
        else:
            ylab = st.radio("Esercizio", opts, index=len(opts) - 1, horizontal=True, key=k_("year"))
    yi = labels.index(ylab)
    yr = years[yi]
    with c_cmp:
        cmp_opts = ["Nessun confronto"]
        if yi + 1 < len(years):
            cmp_opts.append(f"Anno prima ({years[yi + 1]['label']})")
        if yi + 2 < len(years):
            cmp_opts.append(f"Primo anno ({years[-1]['label']})")
        cmp_opts.append("Concorrenti")
        if hasattr(st, "segmented_control"):
            cmp = st.segmented_control("Confronta con", cmp_opts, default=cmp_opts[1] if len(cmp_opts) > 2 else cmp_opts[0], key=k_("cmp")) or cmp_opts[0]
        else:
            cmp = st.radio("Confronta con", cmp_opts, index=1 if len(cmp_opts) > 2 else 0, horizontal=True, key=k_("cmp"))
    ghost, gname, peers_med, peers = None, "", None, None
    if cmp.startswith("Anno prima"):
        ghost, gname = years[yi + 1], years[yi + 1]["label"]
    elif cmp.startswith("Primo anno"):
        ghost, gname = years[-1], years[-1]["label"]
    elif cmp == "Concorrenti":
        pk = k_("peers")
        if pk not in st.session_state:
            with st.spinner("Scarico i bilanci dei concorrenti…"):
                try:
                    st.session_state[pk] = _peer_scores(ticker)
                except Exception:
                    st.session_state[pk] = []
        peers = st.session_state[pk]
        if peers:
            peers_med = {k: (float(np.median(v)) if (v := [p["axes"].get(k) for p in peers if p["axes"].get(k) is not None]) else None) for k in keys}
        else:
            st.caption("Concorrenti non disponibili per questo titolo.")

    sel_key, wkey = k_("axis"), k_("axis_w")
    names = [AX_NAME[k] for k in keys]
    if st.session_state.get(sel_key) not in keys:
        weakest = min((yr["axes"][k]["score"], k) for k in keys if yr["axes"][k]["score"] is not None)[1]
        st.session_state[sel_key] = weakest
    w_now = st.session_state.get(wkey)
    if w_now in names and w_now != st.session_state.get(k_("axis_synced")):
        st.session_state[sel_key] = keys[names.index(w_now)]          # l'utente ha scelto la dimensione dai pulsanti
    left, right = st.columns([1.45, 1])
    with left:
        fig, idx_click = radar(H, yi, ghost, gname, peers_med, st.session_state[sel_key])
        fkey = "hl_fig_" + re.sub(r"[^A-Za-z0-9_-]", "_", str(ticker))
        # la ragnatela non deve intercettare il mouse: i clic arrivano ai vertici cliccabili sovrapposti
        st.markdown(f"<style>.st-key-{fkey} .polarlayer .maindrag, .st-key-{fkey} .polarlayer .radialdrag, .st-key-{fkey} .polarlayer .angulardrag, "
                    f".st-key-{fkey} .polarlayer .bg {{pointer-events:none !important}} .st-key-{fkey} .nsewdrag {{cursor:default !important}} "
                    f".st-key-{fkey} .scatterlayer .points path {{cursor:pointer}}</style>", unsafe_allow_html=True)
        ev = None
        try:
            ev = st.plotly_chart(fig, key=fkey, on_select="rerun", selection_mode="points", config=dict(displayModeBar=False), width="stretch")
        except TypeError:
            try:
                ev = st.plotly_chart(fig, key=fkey, on_select="rerun", selection_mode="points", config=dict(displayModeBar=False), use_container_width=True)
            except TypeError:
                st.plotly_chart(fig, key=fkey, config=dict(displayModeBar=False), use_container_width=True)
        try:                                              # clic su un vertice → apre quella dimensione
            pts = (ev or {}).get("selection", {}).get("points", []) if isinstance(ev, dict) else ev.selection.points
            if pts:
                p0 = pts[0]
                sig = (p0.get("curve_number"), p0.get("point_index"), ylab)
                if p0.get("curve_number") == idx_click and sig != st.session_state.get(k_("lastclick")):
                    st.session_state[k_("lastclick")] = sig
                    st.session_state[sel_key] = keys[int(p0.get("point_index", 0)) % len(keys)]
                    st.rerun()
        except Exception:
            pass
    with right:
        sub = f"esercizio {yr['label']} · media di {yr['n_axes']} dimensioni"
        if yi + 1 < len(years) and years[yi + 1]["overall"] is not None:
            d = yr["overall"] - years[yi + 1]["overall"]
            sub += f" · <span style='color:{C['green'] if d > 0.5 else C['red'] if d < -0.5 else C['muted']}'>{'+' if d > 0 else ''}{d:.0f} sul {years[yi + 1]['label']}</span>"
        chips = ""
        if H["altman"] is not None:
            z = H["altman"]
            chips += _chip(f"Altman Z {_it(z, 1)} · {'zona sicura' if z >= 3 else 'zona grigia' if z >= 1.8 else 'zona di rischio'}", C["green"] if z >= 3 else C["amber"] if z >= 1.8 else C["red"])
        if H["piotroski"] is not None:
            f_ = H["piotroski"]
            chips += _chip(f"Piotroski {f_}/9 · {'forte' if f_ >= 7 else 'medio' if f_ >= 4 else 'debole'}", C["green"] if f_ >= 7 else C["amber"] if f_ >= 4 else C["red"])
        if peers:
            rank = sorted([p["overall"] for p in peers if p["overall"] is not None] + [yr["overall"]], reverse=True).index(yr["overall"]) + 1
            chips += _chip(f"{rank}ª su {len(peers) + 1} tra i concorrenti", C["violet"])
        if H["financial"]:
            chips += _chip("Banca / assicurazione: dimensioni adattate", C["muted"])
        st.markdown(f"<div style='background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:18px 20px'>"
                    f"{_ring(yr['overall'], sub)}<div style='margin-top:14px'>{chips}</div>{_diagnosis(H, yi)}</div>", unsafe_allow_html=True)
        if peers:
            rows = "".join(
                f"<tr><td style='padding:5px 8px;font-size:0.8rem;color:{C['muted']}'>{p['name'][:26]} <span style='color:{C['dim']};font-size:0.7rem'>{p['ticker']}</span></td>"
                f"<td style='padding:5px 8px;text-align:right;font-family:{MONO};font-weight:700;color:{_col(p['overall'])}'>{p['overall']:.0f}</td></tr>"
                for p in sorted(peers, key=lambda p: -(p["overall"] or 0)) if p["overall"] is not None)
            st.markdown(f"<div style='margin-top:10px;background:{C['card']};border:1px solid {C['border']};border-radius:12px;padding:8px 10px'>"
                        f"<div style='font-size:0.66rem;color:{C['dim']};text-transform:uppercase;letter-spacing:1.4px;padding:4px 8px'>Salute dei concorrenti (ultimo bilancio)</div>"
                        f"<table style='width:100%;border-collapse:collapse'>{rows}</table></div>", unsafe_allow_html=True)

    # ── dimensione scelta ──
    cur = AX_NAME[st.session_state[sel_key]]
    st.session_state[wkey] = cur
    st.session_state[k_("axis_synced")] = cur
    if hasattr(st, "segmented_control"):
        st.segmented_control("Dimensione (oppure clicca un vertice della ragnatela)", names, key=wkey)
    else:
        st.radio("Dimensione", names, horizontal=True, key=wkey)
    ak = st.session_state[sel_key]
    ax = yr["axes"][ak]
    s = ax["score"]
    st.markdown(f"<div style='margin:6px 0 12px'><span style='font-size:1.05rem;font-weight:700;color:{C['text']}'>{AX_NAME[ak]}</span> "
                f"<span style='font-family:{MONO};font-weight:700;color:{_col(s)};font-size:1.05rem;margin-left:8px'>{'—' if s is None else f'{s:.0f}/100'}</span>"
                f"<span style='color:{C['muted']};font-size:0.86rem;margin-left:10px'>{AX_DESC[ak]}</span></div>", unsafe_allow_html=True)
    ms = ax["metrics"]
    cols = st.columns(len(ms)) if ms else []
    for col, m in zip(cols, ms):
        hist = []
        for y in years[::-1]:
            mm = next((q for q in y["axes"][ak]["metrics"] if q["key"] == m["key"]), None)
            hist.append(mm["value"] if mm and mm["value"] is not None and math.isfinite(mm["value"]) else None)
        with col:
            st.markdown(_metric_card(m, hist, labels[::-1]), unsafe_allow_html=True)

    with st.expander("Storico per anno · come si legge · limiti"):
        st.markdown(_matrix(H), unsafe_allow_html=True)
        st.markdown(
            "**Come si legge.** Ogni vertice è una dimensione da 0 a 100: più la figura è larga e regolare, più l'azienda è sana su tutti i fronti. "
            "Una punta rientrata è il punto debole. L'anello a 50 è «nella norma», quello a 75 è «ottimo». Il punteggio di ogni indicatore vale 0 al livello "
            "*scarso*, 50 alla *norma* e 100 all'*eccellente* indicati sotto la barra; la dimensione è la media pesata dei suoi indicatori, la salute "
            "complessiva è la media delle dimensioni.\n\n"
            "**Cosa non è.** Non guarda il prezzo: un'azienda sanissima può essere cara e una fragile può essere a sconto (per quello ci sono Valuation, DCF e Scenari). "
            "È costruita sui bilanci **annuali** (ultimo esercizio chiuso), quindi può differire dai numeri degli ultimi 12 mesi delle altre schede.\n\n"
            "**Limiti.** Le soglie sono regole pratiche uguali per tutti i settori: utility, telecom e chi ha molti impianti hanno per natura più debito e meno "
            "liquidità; il software ha margini alti per natura. Per il contesto giusto usa «Confronta con → Concorrenti». *Stabilità* è calcolata su tutti gli anni "
            "disponibili ed è quindi uguale in ogni esercizio. Per banche e assicurazioni cassa operativa, liquidità corrente ed EBITDA non hanno significato: "
            "quelle dimensioni vengono tolte e il debito è misurato come patrimonio su attivo. Yahoo fornisce di solito 4 esercizi: la storia è corta.")
