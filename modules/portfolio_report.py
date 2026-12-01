"""
NEXUS — Report PDF del Portfolio Lab
Sintesi professionale del portafoglio: composizione, diversificazione, valore, rischio, storico, stress test,
proiezioni e metodo. Riceve un dizionario `ctx` raccolto da portfolio_pro._render_lab.
"""

import io
import math
from datetime import datetime

import numpy as np
import pandas as pd

from modules.tearsheet import _fonts, _f, _it, _pc
from modules.dcf_pro import MESI_IT
from modules.report_pro import SETTORI_IT, NAVY, INK, MUTED, DIM, LINE, SOFT, ACC, GREEN, RED, AMBER, VIOLET, W, H, MX, CW

from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, CondPageBreak
from reportlab.graphics.shapes import Drawing, Line, Rect, String, PolyLine, Wedge

PALETTE = ["#4C6FE0", "#9DB2FF", "#5E80F0", "#C98F3E", "#DB2777", "#4C6FE0", "#65A30D", "#7A8599", "#0D9488", "#9333EA", "#CA8A04", "#475569"]


def _eur(x, d=0):
    return "—" if x is None or not math.isfinite(x) else f"€{_it(x, d)}"


# ═══════════════════════════════ osservazioni ═══════════════════════════════
def _robust_value(c):
    """Mediana pesata della distanza prezzo/valore DCF (resistente ai valori estremi) e conteggio sopra/sotto."""
    rows = []
    for t, wt in zip(c["tickers"], c["w"]):
        h = c["H"].get(t, {})
        if h.get("kind") == "dcf" and h.get("price"):
            rows.append((h["fv_med"] / h["price"] - 1, wt))
    if not rows:
        return None, 0, 0
    rows.sort()
    tot, acc = sum(w_ for _, w_ in rows), 0
    med = rows[-1][0]
    for g, w_ in rows:
        acc += w_
        if acc >= tot / 2:
            med = g
            break
    return med, sum(1 for g, _ in rows if g > 0), len(rows)


def _observations(c):
    good, warn = [], []
    w, tk, rc = np.asarray(c["w"]), c["tickers"], np.asarray(c["rc"])
    ne = c["n_eff"]
    if ne >= 8:
        good.append(f"Ben diversificato: equivale a circa {_it(ne, 1)} titoli di uguale peso.")
    elif ne < 5:
        warn.append(f"Concentrato: equivale a soli {_it(ne, 1)} titoli di uguale peso.")
    i = int(np.argmax(w))
    if w[i] > 0.25:
        warn.append(f"{tk[i]} pesa il {_pc(w[i], 0)} del portafoglio.")
    sec = pd.Series(w, index=[SETTORI_IT.get(c["sector_of"].get(t), c["sector_of"].get(t, "—")) for t in tk]).groupby(level=0).sum().sort_values(ascending=False)
    if len(sec) and sec.iloc[0] > 0.40:
        warn.append(f"Settore dominante: {sec.index[0]} con il {_pc(sec.iloc[0], 0)} del capitale.")
    elif len(sec) >= 4 and sec.iloc[0] < 0.30:
        good.append(f"Nessun settore supera il 30%: {len(sec)} settori rappresentati.")
    j = int(np.argmax(rc))
    if rc[j] > 1.6 * w[j] and rc[j] > 0.2:
        warn.append(f"{tk[j]} pesa il {_pc(w[j], 0)} ma genera il {_pc(rc[j], 0)} del rischio.")
    corr = np.asarray(c["corr"])
    if corr.shape[0] > 1:
        avg = (corr.sum() - np.trace(corr)) / (corr.size - corr.shape[0])
        c["avg_corr"] = avg
        if avg > 0.6:
            warn.append(f"Titoli molto legati tra loro: correlazione media {_it(avg, 2)}.")
        elif avg < 0.35:
            good.append(f"Titoli poco correlati tra loro (media {_it(avg, 2)}): la diversificazione funziona.")
    pv = c["pvol"]
    if pv > 0.25:
        warn.append(f"Volatilità attesa elevata: {_pc(pv, 0)} l'anno.")
    elif pv < 0.15:
        good.append(f"Volatilità attesa contenuta: {_pc(pv, 0)} l'anno.")
    med, n_up, n_dcf = _robust_value(c)
    c["vmed"] = med
    if med is not None:
        if med > 0.10:
            good.append(f"{n_up} titoli su {n_dcf} quotano sotto il valore DCF; il titolo «mediano» ha un potenziale del {_pc(med, 0)}.")
        elif med < -0.15:
            warn.append(f"{n_dcf - n_up} titoli su {n_dcf} quotano sopra il valore DCF; il titolo «mediano» è il {_pc(-med, 0)} sopra il valore stimato.")
    S = c["S"]
    if _f(S.get("sharpe")) is not None:
        if S["sharpe"] > 0.8:
            good.append(f"Buon rendimento corretto per il rischio nel periodo storico: Sharpe {_it(S['sharpe'], 2)}.")
        elif S["sharpe"] < 0.3:
            warn.append(f"Rendimento corretto per il rischio modesto nel periodo storico: Sharpe {_it(S['sharpe'], 2)}.")
    if _f(S.get("mdd")) is not None and S["mdd"] < -0.35:
        warn.append(f"Nel periodo storico la perdita massima dal picco è stata del {_pc(-S['mdd'], 0)}.")
    ccy = c.get("ccy") or {}
    fx = sum(wt for t, wt in zip(tk, w) if ccy.get(t, "EUR") != "EUR")
    if fx > 0.5:
        warn.append(f"Il {_pc(fx, 0)} è in valute diverse dall'euro: il cambio pesa sui risultati.")
    return good, warn


# ═══════════════════════════════ grafici ═══════════════════════════════
def _nav_chart(nav, bnav, blabel, w=CW, h=150, R="NX"):
    d = Drawing(w, h)
    s = nav.dropna()
    if len(s) < 10:
        return d
    step = max(1, len(s) // 400)
    s = s.iloc[::step]
    b = bnav.reindex(s.index).ffill() if bnav is not None else None
    vals = list(s.values) + (list(b.dropna().values) if b is not None else [])
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.06 or 0.1
    lo, hi = lo - pad, hi + pad
    L, B, PW, PH = 4, 16, w - 44, h - 26
    X = lambda i: L + PW * i / (len(s) - 1)
    Y = lambda v: B + PH * (v - lo) / (hi - lo)
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        d.add(Line(L, Y(v), L + PW, Y(v), strokeColor=HexColor(LINE), strokeWidth=0.4))
        d.add(String(L + PW + 4, Y(v) - 2.5, _pc(v - 1, 0, True), fontName=R, fontSize=6.3, fillColor=HexColor(DIM)))
    if b is not None:
        pts = []
        for i, v in enumerate(b.values):
            if math.isfinite(v):
                pts += [X(i), Y(v)]
        if len(pts) > 4:
            d.add(PolyLine(pts, strokeColor=HexColor("#94A3B8"), strokeWidth=1, strokeDashArray=[3, 2]))
    pts = []
    for i, v in enumerate(s.values):
        pts += [X(i), Y(v)]
    d.add(PolyLine(pts, strokeColor=HexColor(ACC), strokeWidth=1.4))
    d.add(String(L + 2, h - 8, f"— portafoglio   - - {blabel}", fontName=R, fontSize=6.6, fillColor=HexColor(MUTED)))
    for frac in (0, 0.25, 0.5, 0.75, 1):
        i = int(frac * (len(s) - 1))
        dt = s.index[i]
        d.add(String(X(i), 4, f"{MESI_IT[dt.month - 1]} {str(dt.year)[2:]}", fontName=R, fontSize=6.3, fillColor=HexColor(DIM), textAnchor="middle"))
    return d


def _donut(labels, vals, w=CW / 2, h=150, R="NX"):
    d = Drawing(w, h)
    cx, cy, r = 62, h / 2, 56
    a = 90
    tot = sum(vals) or 1
    for i, (lab, v) in enumerate(zip(labels, vals)):
        ang = 360 * v / tot
        d.add(Wedge(cx, cy, r, a - ang, a, fillColor=HexColor(PALETTE[i % len(PALETTE)]), strokeColor=white, strokeWidth=1, radius1=30))
        a -= ang
    for i, (lab, v) in enumerate(list(zip(labels, vals))[:9]):
        y = h - 18 - i * 14
        d.add(Rect(134, y, 8, 8, fillColor=HexColor(PALETTE[i % len(PALETTE)]), strokeColor=None))
        d.add(String(146, y + 1, f"{lab[:22]}  {_pc(v / tot, 0)}", fontName=R, fontSize=6.8, fillColor=HexColor(INK)))
    return d


def _weight_risk(tk, w, rc, wd=CW / 2, R="NX"):
    n = len(tk)
    h = max(60, 20 + n * 15)
    d = Drawing(wd, h)
    mx = max(max(w), max(rc)) or 1
    LW, PW = 58, wd - 58 - 30
    for i, (t, a, b) in enumerate(zip(tk, w, rc)):
        y = h - 18 - i * 15
        d.add(String(0, y + 1, t[:10], fontName=R, fontSize=6.8, fillColor=HexColor(INK)))
        d.add(Rect(LW, y + 4, PW * a / mx, 5, fillColor=HexColor("#A9BCFF"), strokeColor=None))
        d.add(Rect(LW, y - 2, PW * max(b, 0) / mx, 5, fillColor=HexColor(RED if b > 1.4 * a else ACC), strokeColor=None))
        d.add(String(LW + PW * max(a, b) / mx + 3, y, f"{_it(a * 100, 0)}% / {_it(b * 100, 0)}%", fontName=R, fontSize=6, fillColor=HexColor(MUTED)))
    d.add(String(LW, h - 6, "azzurro = peso · scuro = quota del rischio", fontName=R, fontSize=6.3, fillColor=HexColor(MUTED)))
    return d


# ═══════════════════════════════ PDF ═══════════════════════════════
def build(c):
    R, Bf, _ = _fonts()
    tk, w, Hh, ER = c["tickers"], np.asarray(c["w"]), c["H"], c["ER"]
    good, warn = _observations(c)
    score = (len(good) - len(warn)) / max(len(good) + len(warn), 1)
    verdict, vcol = ("Portafoglio solido", GREEN) if score >= 0.25 and len(good) >= 3 else ("Portafoglio da riequilibrare", RED) if score <= -0.25 and len(warn) >= 3 else ("Portafoglio equilibrato, con punti da sorvegliare", AMBER)
    oggi = datetime.now()
    dstr = f"{oggi.day} {MESI_IT[oggi.month - 1]} {oggi.year}"
    cap = c.get("capital") or 10000
    S = c["S"]

    st = lambda size=8.4, col=INK, bold=False, lead=None, al=0, sa=0: ParagraphStyle(
        "s", fontName=Bf if bold else R, fontSize=size, textColor=col if not isinstance(col, str) else HexColor(col),
        leading=lead or size * 1.38, alignment=al, spaceAfter=sa)
    small, tiny, h2 = st(7.4, MUTED), st(6.6, DIM), st(10.5, NAVY, True, sa=2)

    def hr():
        t = Table([[""]], colWidths=[CW], rowHeights=[1.2])
        t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, HexColor(ACC))]))
        return t

    def sec(t):
        return [Spacer(1, 7), Paragraph(t.upper(), st(7.6, ACC, True)), hr(), Spacer(1, 3)]

    def grid(head, rows, colw, right):
        t = Table([[Paragraph(f"<b>{x}</b>", st(7, white, True, al=2 if i in right else 0)) for i, x in enumerate(head)]] +
                  [[Paragraph(str(x), st(7.2, INK, al=2 if i in right else 0)) for i, x in enumerate(r)] for r in rows], colWidths=colw, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), HexColor(NAVY)), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor(SOFT)]),
                               ("LINEBELOW", (0, 1), (-1, -1), 0.3, HexColor(LINE)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6)]))
        return t

    def kv(rows, cols=2):
        data = []
        for i in range(0, len(rows), cols):
            r = []
            for lab, v, *cc in rows[i:i + cols]:
                r += [Paragraph(lab, st(7.6, MUTED)), Paragraph(f"<b>{v}</b>", st(7.8, cc[0] if cc else INK, al=2))]
            while len(r) < cols * 2:
                r += ["", ""]
            data.append(r)
        t = Table(data, colWidths=[CW / cols * 0.64, CW / cols * 0.36] * cols)
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, HexColor(LINE)), ("TOPPADDING", (0, 0), (-1, -1), 2.2),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]))
        return t

    def on_page(cv, doc):
        cv.saveState()
        if doc.page == 1:
            cv.setFillColor(HexColor(NAVY)); cv.rect(0, H - 30 * mm, W, 30 * mm, stroke=0, fill=1)
            cv.setFillColor(HexColor("#6384FF")); cv.rect(0, H - 30 * mm - 2, W, 2, stroke=0, fill=1)
            cv.setFillColor(HexColor("#A9BCFF")); cv.setFont(Bf, 7); cv.drawString(MX, H - 11 * mm, "NEXUS · ANALISI DI PORTAFOGLIO")
            cv.setFillColor(white); cv.setFont(Bf, 18); cv.drawString(MX, H - 19 * mm, f"Portafoglio di {len(tk)} titoli")
            cv.setFillColor(HexColor("#94A3B8")); cv.setFont(R, 7.4)
            cv.drawString(MX, H - 25 * mm, f"Dati al {dstr} · valori in euro · benchmark {c['bench_lbl']} · capitale di riferimento {_eur(cap)}")
            cv.setFillColor(HexColor(vcol if vcol != AMBER else "#E8BC74")); cv.setFont(Bf, 9); cv.drawRightString(W - MX, H - 19 * mm, verdict.upper())
        else:
            cv.setFillColor(HexColor(NAVY)); cv.rect(0, H - 12 * mm, W, 12 * mm, stroke=0, fill=1)
            cv.setFillColor(white); cv.setFont(Bf, 8.5); cv.drawString(MX, H - 7.6 * mm, f"Analisi di portafoglio · {len(tk)} titoli")
            cv.setFillColor(HexColor("#94A3B8")); cv.setFont(R, 7); cv.drawRightString(W - MX, H - 7.6 * mm, f"NEXUS · {dstr}")
        cv.setStrokeColor(HexColor(LINE)); cv.setLineWidth(0.5); cv.line(MX, 13 * mm, W - MX, 13 * mm)
        cv.setFillColor(HexColor(DIM)); cv.setFont(R, 6.2)
        cv.drawString(MX, 9 * mm, "Elaborazione automatica a scopo di studio, generata da NEXUS. Non è una raccomandazione d'investimento né consulenza finanziaria.")
        cv.drawRightString(W - MX, 9 * mm, f"Pagina {doc.page}")
        cv.restoreState()

    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=MX, rightMargin=MX, topMargin=16 * mm, bottomMargin=17 * mm, title="NEXUS · Portafoglio")
    f1 = Frame(MX, 17 * mm, CW, H - 30 * mm - 17 * mm - 6, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f2 = Frame(MX, 17 * mm, CW, H - 12 * mm - 17 * mm - 8, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate("a", [f1], onPage=on_page, autoNextPageTemplate="b"), PageTemplate("b", [f2], onPage=on_page)])
    E = []

    # ══ SINTESI ══
    strip = [("Titoli", str(len(tk))), ("Equivalenti", _it(c["n_eff"], 1)), ("Rend. atteso", _pc(c["exp_r"], 1)), ("Volatilità attesa", _pc(c["pvol"], 1)),
             ("Rend. / rischio", _it(c["exp_r"] / c["pvol"], 2) if c["pvol"] else "—"),
             ("Potenziale mediano", _pc(c["vmed"], 0, True) if c.get("vmed") is not None else "n.d."),
             ("CAGR storico", _pc(_f(S.get("cagr")), 1)), ("Perdita max", _pc(_f(S.get("mdd")), 0))]
    t = Table([[Paragraph(a, st(6.2, MUTED, al=1)) for a, _ in strip], [Paragraph(f"<b>{b}</b>", st(8.8, INK, True, al=1)) for _, b in strip]],
              colWidths=[CW / len(strip)] * len(strip))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), HexColor(SOFT)), ("BOX", (0, 0), (-1, -1), 0.5, HexColor(LINE)),
                           ("LINEAFTER", (0, 0), (-2, -1), 0.4, HexColor(LINE)), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    E += [t, Spacer(1, 4), Paragraph("«Equivalenti»: numero di titoli di uguale peso con la stessa concentrazione. «Potenziale mediano»: distanza tra valore DCF e prezzo del titolo mediano, pesato per i pesi "
                                     "(la mediana non si lascia distorcere da un singolo valore estremo).", tiny), Spacer(1, 4)]
    vt = Table([[Paragraph(f"<b>{verdict}</b>", st(11, vcol, True)), Paragraph(
        f"{len(good)} punti di forza e {len(warn)} punti di attenzione secondo le regole descritte in fondo al report. "
        "Il giudizio riguarda costruzione e rischio del portafoglio, non la previsione dei rendimenti.", st(8, INK))]], colWidths=[62 * mm, CW - 62 * mm])
    vt.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, HexColor(vcol)), ("LINEBEFORE", (0, 0), (0, -1), 4, HexColor(vcol)),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    E.append(vt)
    E += sec("Punti di forza e punti di attenzione")

    def bl(items, col):
        rows = [[Paragraph("●", st(7, col)), Paragraph(x, st(7.9, INK))] for x in items] or [[Paragraph("—", small), Paragraph("Nessuno con le regole attuali.", small)]]
        tb = Table(rows, colWidths=[9, CW / 2 - 16])
        tb.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 1.4), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.4)]))
        return tb
    pc = Table([[Paragraph("<b>PUNTI DI FORZA</b>", st(7.2, GREEN, True)), Paragraph("<b>PUNTI DI ATTENZIONE</b>", st(7.2, RED, True))],
                [bl(good, GREEN), bl(warn, RED)]], colWidths=[CW / 2, CW / 2])
    pc.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    E.append(pc)
    E += sec("Composizione")
    sec_w = pd.Series(w, index=[SETTORI_IT.get(c["sector_of"].get(x), c["sector_of"].get(x, "—")) for x in tk]).groupby(level=0).sum().sort_values(ascending=False)
    ch = Table([[_donut(list(sec_w.index), list(sec_w.values), R=R), _weight_risk(tk, w, c["rc"], R=R)]], colWidths=[CW / 2, CW / 2])
    ch.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    E.append(ch)
    rows = []
    for t_, wt, r_ in sorted(zip(tk, w, c["rc"]), key=lambda x: -x[1]):
        h_ = Hh.get(t_, {})
        dg = (h_["fv_med"] / h_["price"] - 1) if h_.get("kind") == "dcf" and h_.get("price") else None
        mu = float(ER.loc[t_, "mu"]) if t_ in ER.index else None
        sc = h_.get("score")
        rows.append([t_, (h_.get("name") or t_)[:26], SETTORI_IT.get(c["sector_of"].get(t_), c["sector_of"].get(t_) or "—")[:24], _pc(wt, 1), _pc(r_, 1),
                     _pc(mu, 1, True) if mu is not None else "—", _pc(dg, 0, True) if dg is not None else "n.d.", _it(sc, 0) if sc is not None else "—"])
    E.append(grid(["Ticker", "Società", "Settore", "Peso", "Quota rischio", "Rend. atteso", "Valore DCF vs prezzo", "Score"], rows,
                  [18 * mm, 40 * mm, 30 * mm, 14 * mm, 18 * mm, 18 * mm, 24 * mm, CW - 162 * mm], right={3, 4, 5, 6, 7}))

    # ══ STORICO ══
    E += [CondPageBreak(90 * mm)]
    E += sec(f"Andamento storico in euro · dal {c['first'].strftime('%d/%m/%Y')}")
    E.append(_nav_chart(c["nav"], c.get("bnav"), c["bench_lbl"], R=R))
    E.append(kv([("Rendimento annuo composto (CAGR)", _pc(_f(S.get("cagr")), 1)), ("Rendimento totale", _pc(_f(S.get("total")), 0, True)),
                 ("Volatilità annua", _pc(_f(S.get("vol")), 1)), ("Perdita massima dal picco", _pc(_f(S.get("mdd")), 1), RED),
                 ("Sharpe", _it(_f(S.get("sharpe")), 2)), ("Sortino", _it(_f(S.get("sortino")), 2)),
                 ("Calmar", _it(_f(S.get("calmar")), 2)), ("Mesi positivi", _pc(_f(S.get("pos_m")), 0)),
                 ("Mese migliore", _pc(_f(S.get("best_m")), 1, True), GREEN), ("Mese peggiore", _pc(_f(S.get("worst_m")), 1, True), RED),
                 ("VaR 95% a 1 giorno", _pc(_f(S.get("var1d_95")), 2), RED), ("CVaR 95% a 1 giorno", _pc(_f(S.get("cvar1d_95")), 2), RED),
                 ("VaR 95% a 1 mese", _pc(_f(S.get("var1m_95")), 1), RED), ("Perdita a 1 mese sul capitale (VaR 95%)", _eur(abs(_f(S.get("var1m_95")) or 0) * cap), RED)]))
    E.append(Paragraph("Il portafoglio è ricostruito con i pesi attuali applicati al passato: mostra come si sarebbe comportato, non come è andato davvero.", tiny))
    if c.get("stress"):
        E += sec("Stress test: come avrebbe reagito nelle crisi")
        rows = [[r["name"], _pc(r["port"], 0, True), _pc(r["bench"], 0, True) if r.get("bench") is not None else "—",
                 _eur(r["port"] * cap), _pc(r["real"], 0)] for r in c["stress"]]
        E.append(grid(["Episodio", "Portafoglio", c["bench_lbl"][:18], "Effetto sul capitale", "Quota con prezzi reali"], rows,
                      [60 * mm, 24 * mm, 26 * mm, 30 * mm, CW - 140 * mm], right={1, 2, 3, 4}))
        E.append(Paragraph("Per i titoli non quotati all'epoca il rendimento è stimato con il loro beta: l'ultima colonna indica quanto del portafoglio usa prezzi veri.", tiny))

    # ══ PROIEZIONI ══
    hs = c.get("hs") or {}
    hz = [h for h in (1, 3, 5, 10) if h in hs]
    if hz:
        E += [CondPageBreak(70 * mm)]
        E += sec(f"Proiezioni del capitale ({_eur(cap)})")
        rows = []
        for h_ in hz:
            p = hs[h_]["pct"]
            rows.append([f"{h_} {'anno' if h_ == 1 else 'anni'}", _eur(p[10] * cap), _eur(p[50] * cap), _eur(p[90] * cap), _pc(hs[h_]["prob"], 0)])
        E.append(grid(["Orizzonte", "Scenario sfavorevole (10°)", "Scenario centrale (mediana)", "Scenario favorevole (90°)", "Probabilità di guadagno"], rows,
                      [24 * mm, (CW - 24 * mm) / 4, (CW - 24 * mm) / 4, (CW - 24 * mm) / 4, (CW - 24 * mm) / 4], right={1, 2, 3, 4}))
        E.append(Paragraph("Simulazione Monte Carlo «completa» di NEXUS: rendimenti attesi dei titoli, covarianze stimate e regime di volatilità del mercato. "
                           "Il 10° e il 90° percentile delimitano l'80% degli esiti simulati; non sono limiti garantiti.", tiny))

    # ══ TITOLI ══
    if c.get("rows_t"):
        E += [CondPageBreak(60 * mm)]
        E += sec("I singoli titoli nel periodo storico, in euro")
        keys = ["Valuta", "Peso", "CAGR in euro", "Effetto cambio/anno", "Volatilità", "Max drawdown", "Beta (S&P 500)", "Contributo rendimento"]
        rows = [[r["Titolo"]] + [r.get(k, "—") for k in keys] for r in c["rows_t"]]
        E.append(grid(["Titolo", "Valuta", "Peso", "CAGR €", "Cambio/anno", "Volatilità", "Max DD", "Beta", "Contributo"], rows,
                      [20 * mm] + [(CW - 20 * mm) / 8] * 8, right=set(range(2, 9))))

    # ══ METODO ══
    E += [CondPageBreak(60 * mm)]
    E += sec("Come è costruito il giudizio")
    for t_ in ["Punti di forza: titoli equivalenti almeno 8; nessun settore oltre il 30% con almeno 4 settori; correlazione media sotto 0,35; volatilità attesa sotto il 15%; "
               "titolo mediano oltre il 10% sotto il valore DCF; Sharpe storico sopra 0,8.",
               "Punti di attenzione: titoli equivalenti sotto 5; un titolo oltre il 25%; un settore oltre il 40%; un titolo che genera oltre 1,6 volte il suo peso in rischio; "
               "correlazione media sopra 0,6; volatilità attesa oltre il 25%; titolo mediano oltre il 15% sopra il valore DCF; Sharpe sotto 0,3; perdita massima oltre il 35%; "
               "oltre metà del capitale in valute diverse dall'euro.",
               "Giudizio: solido se i punti di forza superano quelli di attenzione di almeno un quarto del totale e sono almeno 3; da riequilibrare nel caso opposto, con almeno 3 punti di attenzione; equilibrato negli altri casi."]:
        E.append(Paragraph(f"▸ {t_}", st(7.6, INK, lead=10.4, sa=1)))
    E += sec("Le formule usate in questo report")
    try:
        from reportlab.platypus import Image as _Img
        from PIL import Image as _PI
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as _plt

        def _fx(tex):
            with matplotlib.rc_context({"mathtext.fontset": "cm"}):
                fig = _plt.figure(figsize=(0.01, 0.01)); fig.text(0, 0, f"${tex}$", fontsize=11, color=NAVY)
                b = io.BytesIO(); fig.savefig(b, format="png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.03); _plt.close(fig)
            w_, h_ = _PI.open(io.BytesIO(b.getvalue())).size; b.seek(0)
            k_ = min(1.0, (CW * 0.5) / (w_ * 72 / 300))
            return _Img(b, width=w_ * 72 / 300 * k_, height=h_ * 72 / 300 * k_)
        FX = [(r"CAGR=\left(V_T/V_0\right)^{1/anni}-1", "Rendimento medio composto annuo."),
              (r"\sigma_p=\sqrt{w^{\top}\Sigma w}\cdot\sqrt{252}", "Volatilità del portafoglio: dipende dai pesi e da quanto i titoli si muovono insieme."),
              (r"Sharpe=\frac{r_p-r_f}{\sigma_p}\qquad Sortino=\frac{r_p-r_f}{\sigma_{\downarrow}}", "Rendimento per unità di rischio; il Sortino conta solo le oscillazioni al ribasso."),
              (r"Calmar=\frac{CAGR}{|MDD|}", "Rendimento annuo diviso la peggior caduta dal massimo."),
              (r"CVaR_{95\%}=\mathbb{E}[r\mid r\leq VaR_{95\%}]", "Perdita media nel 5% dei periodi peggiori."),
              (r"RC_i=w_i\frac{(\Sigma w)_i}{\sigma_p}", "Contributo di ogni titolo al rischio totale: con pesi uguali, i titoli nervosi pesano di più."),
              (r"N_{eq}=1/\sum_i w_i^2", "Titoli equivalenti: quanti titoli di uguale peso darebbero la stessa concentrazione.")]
        ft = Table([[_fx(a), Paragraph(b_, st(7.4, INK))] for a, b_ in FX], colWidths=[CW * 0.55, CW * 0.45])
        ft.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.3, HexColor(LINE)),
                                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        E.append(ft)
    except Exception:
        pass
    E += sec("Fonti e limiti")
    E.append(Paragraph("Prezzi e cambi da Yahoo Finance, convertiti in euro. Rischio stimato sugli ultimi 2 anni con covarianze «ristrette» per ridurre l'errore di stima. "
                       "Rendimento atteso per titolo: media pesata di DCF, CAPM e consenso degli analisti. Tutte le stime dipendono dai dati passati e da ipotesi: "
                       "servono a confrontare scelte di costruzione del portafoglio, non a prevedere il futuro.", small))
    doc.build(E)
    return buf.getvalue()
