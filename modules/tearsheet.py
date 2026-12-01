"""
NEXUS — Tear sheet PDF
Una pagina A4 con tutto l'essenziale del titolo: prezzo e grafico a 1 anno, score NEXUS, multipli, fondamentali,
fair value DCF, target degli analisti, rischio, qualità degli utili, allocazione del capitale e descrizione.
Richiede reportlab (pip install reportlab). I grafici sono disegnati direttamente nel PDF (vettoriali).
"""

import io
import re
import math
import os
from datetime import datetime

import numpy as np
import pandas as pd

from modules.dcf_pro import MESI_IT

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    OK = True
except Exception:          # reportlab non installato
    OK = False

INK, MUTED, DIM, LINE = "#0A0F1A", "#475569", "#94A3B8", "#E2E8F0"
ACC, GREEN, RED, AMBER, VIOLET = "#4C6FE0", "#5E80F0", "#7A8599", "#C98F3E", "#9DB2FF"
SAFE_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "CHF": "CHF ", "CAD": "C$", "AUD": "A$", "HKD": "HK$"}

_FONTS = None


def _fonts():
    """Font Unicode se disponibile (₩, ₹…), altrimenti Helvetica."""
    global _FONTS
    if _FONTS is not None:
        return _FONTS
    cands = [("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", None),
             ("/Library/Fonts/Arial Unicode.ttf", None),
             ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
             ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
             ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf")]
    for reg, bold in cands:
        try:
            if os.path.exists(reg):
                pdfmetrics.registerFont(TTFont("NX", reg))
                if bold and os.path.exists(bold):
                    pdfmetrics.registerFont(TTFont("NXB", bold))
                else:
                    pdfmetrics.registerFont(TTFont("NXB", reg))
                _FONTS = ("NX", "NXB", reg.endswith("Unicode.ttf") or "DejaVu" in reg)
                return _FONTS
        except Exception:
            continue
    _FONTS = ("Helvetica", "Helvetica-Bold", False)
    return _FONTS


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _it(x, d=2):
    if x is None or not math.isfinite(x):
        return "—"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _pc(x, d=1, sign=False, already=False):
    if x is None or not math.isfinite(x):
        return "—"
    v = x if already else x * 100
    return ("+" if sign and v > 0 else "") + _it(v, d) + "%"


def _big(x, sym):
    if x is None or not math.isfinite(x):
        return "—"
    a = abs(x)
    for lim, suf in ((1e12, " T"), (1e9, " mld"), (1e6, " mln")):
        if a >= lim:
            return f"{sym}{_it(x / lim, 1 if lim < 1e12 else 2)}{suf}"
    return f"{sym}{_it(x, 0)}"


class Sheet:
    def __init__(self, buf):
        self.c = canvas.Canvas(buf, pagesize=A4)
        self.W, self.H = A4
        self.R, self.B, self.uni = _fonts()

    def text(self, x, y, s, size=8, color=INK, bold=False, anchor="l"):
        c = self.c
        c.setFillColor(HexColor(color))
        c.setFont(self.B if bold else self.R, size)
        s = str(s)
        if anchor == "r":
            c.drawRightString(x, y, s)
        elif anchor == "c":
            c.drawCentredString(x, y, s)
        else:
            c.drawString(x, y, s)

    def width(self, s, size, bold=False):
        return pdfmetrics.stringWidth(str(s), self.B if bold else self.R, size)

    def rect(self, x, y, w, h, fill=None, stroke=None, r=0, lw=0.6):
        c = self.c
        if fill:
            c.setFillColor(HexColor(fill))
        if stroke:
            c.setStrokeColor(HexColor(stroke))
            c.setLineWidth(lw)
        if r:
            c.roundRect(x, y, w, h, r, stroke=1 if stroke else 0, fill=1 if fill else 0)
        else:
            c.rect(x, y, w, h, stroke=1 if stroke else 0, fill=1 if fill else 0)

    def line(self, x1, y1, x2, y2, color=LINE, lw=0.6, dash=None):
        c = self.c
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(lw)
        c.setDash(*(dash or ([], 0)))
        c.line(x1, y1, x2, y2)
        c.setDash([], 0)

    def wrap(self, x, y, s, width, size=7.6, color=MUTED, leading=10, max_lines=8):
        words, line, n = str(s).split(), "", 0
        for w in words:
            t = (line + " " + w).strip()
            if self.width(t, size) > width:
                self.text(x, y, line, size, color)
                y -= leading
                n += 1
                line = w
                if n >= max_lines - 1:
                    rest = " ".join(words[words.index(w):])
                    while self.width(rest + "…", size) > width and len(rest) > 3:
                        rest = rest[:-4]
                    self.text(x, y, rest + ("…" if rest != " ".join(words[words.index(w):]) else ""), size, color)
                    return y - leading
            else:
                line = t
        if line:
            self.text(x, y, line, size, color)
            y -= leading
        return y

    def section(self, x, y, w, title):
        self.text(x, y, title.upper(), 7, ACC, bold=True)
        self.line(x, y - 3, x + w, y - 3, ACC, 0.8)
        return y - 14

    def kv(self, x, y, w, label, value, color=INK, sub=None):
        self.text(x, y, label, 7.4, MUTED)
        self.text(x + w, y, value, 7.8, color, bold=True, anchor="r")
        if sub:
            self.text(x + w, y - 8, sub, 6.2, DIM, anchor="r")
            return y - 18
        self.line(x, y - 4, x + w, y - 4, "#F1F5F9", 0.5)
        return y - 12.5

    def price_chart(self, x, y, w, h, dates, closes, sym):
        if len(closes) < 10:
            return
        s = np.array(closes, float)
        lo, hi = s.min(), s.max()
        pad = (hi - lo) * 0.08 or hi * 0.05
        lo, hi = lo - pad, hi + pad
        X = lambda i: x + i / (len(s) - 1) * w
        Y = lambda v: y + (v - lo) / (hi - lo) * h
        for k in range(5):
            v = lo + (hi - lo) * k / 4
            self.line(x, Y(v), x + w, Y(v), "#F1F5F9", 0.5)
            self.text(x + w + 3, Y(v) - 2.5, _it(v, 0 if v > 100 else 2), 6, DIM)
        c = self.c
        col = GREEN if s[-1] >= s[0] else RED
        p = c.beginPath()
        p.moveTo(X(0), y)
        for i, v in enumerate(s):
            p.lineTo(X(i), Y(v))
        p.lineTo(X(len(s) - 1), y)
        p.close()
        c.setFillColor(HexColor(col))
        c.setFillAlpha(0.08)
        c.drawPath(p, stroke=0, fill=1)
        c.setFillAlpha(1)
        p = c.beginPath()
        p.moveTo(X(0), Y(s[0]))
        for i, v in enumerate(s):
            p.lineTo(X(i), Y(v))
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(1.2)
        c.drawPath(p, stroke=1, fill=0)
        for i, v, lab in ((int(np.argmax(s)), s.max(), "max"), (int(np.argmin(s)), s.min(), "min")):
            c.setFillColor(HexColor(INK))
            c.circle(X(i), Y(v), 1.6, stroke=0, fill=1)
            self.text(X(i), Y(v) + (4 if lab == "max" else -9), f"{lab} {sym}{_it(v, 2)}", 6, MUTED, anchor="c")
        # etichette mesi
        d = pd.to_datetime(pd.Series(dates))
        seen = set()
        for i, dt in enumerate(d):
            key = (dt.year, dt.month)
            if key not in seen and dt.day <= 7 and i > 3 and dt.month % 2 == 1:
                seen.add(key)
                self.text(X(i), y - 9, f"{MESI_IT[dt.month - 1]} {str(dt.year)[2:]}", 6, DIM, anchor="c")

    def bar(self, x, y, w, label, val, maxv=100):
        self.text(x, y, label, 7.4, MUTED)
        bx, bw = x + 70, w - 100
        self.rect(bx, y - 1, bw, 6, fill="#F1F5F9", r=2)
        if val is not None:
            col = GREEN if val >= 65 else AMBER if val >= 45 else RED
            self.rect(bx, y - 1, max(bw * min(val, maxv) / maxv, 2), 6, fill=col, r=2)
            self.text(x + w, y, _it(val, 0), 7.6, col, bold=True, anchor="r")
        return y - 13


def build(ticker, data, scores=None, dcf=None, eq=None, cap=None, sym=None):
    """Ritorna i byte del PDF. scores: dict compute_absolute_score; dcf: dict analyze_one; eq/cap: dict opzionali."""
    if not OK:
        raise RuntimeError("reportlab non installato: esegui  pip install reportlab")
    info, m, px = data.get("info") or {}, data.get("metrics") or {}, data.get("prices") or {}
    cur = info.get("currency") or "USD"
    R, Bf, uni = _fonts()
    if sym is None or (not uni and sym.strip() not in SAFE_SYMBOLS.values() and sym.strip() not in ("$", "€", "£", "¥")):
        sym = SAFE_SYMBOLS.get(cur, cur + " ")
    buf = io.BytesIO()
    S = Sheet(buf)
    W, H = S.W, S.H
    M = 30
    # ── TESTATA ───────────────────────────────────────────
    S.rect(0, H - 92, W, 92, fill="#070B14")
    S.rect(0, H - 94, W, 2, fill="#6384FF")
    S.text(M, H - 30, "NEXUS · SCHEDA SINTETICA DEL TITOLO", 7, "#A9BCFF", bold=True)
    name = info.get("name") or ticker
    S.text(M, H - 52, name[:48], 18, "#F8FAFC", bold=True)
    sub = " · ".join(x for x in [ticker, info.get("exchange"), info.get("sector"), info.get("industry"), info.get("country")] if x and x != "N/A")
    S.text(M, H - 68, sub[:110], 7.6, "#94A3B8")
    oggi = datetime.now()
    S.text(M, H - 82, f"Dati al {oggi.day} {MESI_IT[oggi.month - 1]} {oggi.year} · valuta {cur}", 6.8, "#64748B")
    price = _f(info.get("current_price"))
    prev = _f(info.get("previous_close"))
    S.text(W - M, H - 44, f"{sym}{_it(price, 2)}", 20, "#F8FAFC", bold=True, anchor="r")
    if price and prev:
        ch = price / prev - 1
        arrow = ("▲" if ch >= 0 else "▼") if uni else ("+" if ch >= 0 else "-")
        S.text(W - M, H - 58, f"{arrow} {_pc(abs(ch), 2)} oggi", 8, "#A9BCFF" if ch >= 0 else "#A3ACBD", anchor="r")
    fs = (scores or {}).get("final_score")
    if fs is not None:
        col = "#A9BCFF" if fs >= 60 else "#E8BC74" if fs >= 45 else "#A3ACBD"
        S.text(W - M, H - 76, f"Punteggio NEXUS {_it(fs, 0)}/100", 9, col, bold=True, anchor="r")

    # ── MULTIPLI (fascia) ─────────────────────────────────
    y0 = H - 128
    boxes = [("Capitalizzazione", _big(_f(info.get("market_cap")), sym)), ("Valore d'impresa", _big(_f(info.get("enterprise_value")), sym)),
             ("P/E", _it(_f(info.get("pe_trailing")), 1)), ("P/E atteso", _it(_f(info.get("pe_forward")), 1)),
             ("EV/EBITDA", _it(_f(info.get("ev_ebitda")), 1)), ("P/FCF", _it(_f(m.get("p_fcf")), 1)),
             ("Rendimento div.", _pc(_f(info.get("dividend_yield")), 2)), ("Beta", _it(_f(info.get("beta")), 2))]
    bw = (W - 2 * M - 7 * 6) / 8
    for i, (lab, val) in enumerate(boxes):
        bx = M + i * (bw + 6)
        S.rect(bx, y0, bw, 30, fill="#F8FAFC", stroke=LINE, r=4)
        S.text(bx + bw / 2, y0 + 19, lab, 6.2, MUTED, anchor="c")
        S.text(bx + bw / 2, y0 + 7, val, 9, INK, bold=True, anchor="c")

    # ── COLONNA SINISTRA ──────────────────────────────────
    L, CW = M, (W - 2 * M - 20) * 0.58
    R_ = M + CW + 20
    RW = W - M - R_
    y = H - 150
    y = S.section(L, y, CW, "Prezzo · ultimo anno")
    d, c = px.get("dates") or [], px.get("closes") or []
    S.price_chart(L, y - 118, CW - 26, 112, d[-252:], c[-252:], sym)
    y -= 136
    rets = [("1 mese", px.get("return_1m")), ("3 mesi", px.get("return_3m")), ("6 mesi", px.get("return_6m")),
            ("Da inizio anno", px.get("ytd_return")), ("12 mesi", px.get("return_12m"))]
    cw5 = CW / 5
    for i, (lab, v) in enumerate(rets):
        v = _f(v)
        S.text(L + i * cw5 + cw5 / 2, y, lab, 6.6, MUTED, anchor="c")
        S.text(L + i * cw5 + cw5 / 2, y - 11, _pc(v, 1, True, already=True), 9, GREEN if v and v > 0 else RED if v and v < 0 else INK,
               bold=True, anchor="c")
    y -= 30

    y = S.section(L, y, CW, "Valutazione")
    half = (CW - 16) / 2
    yl = yr = y
    if dcf and dcf.get("kind") == "dcf":
        fsym = sym
        yl = S.kv(L, yl, half, "Valore DCF (mediana)", f"{fsym}{_it(dcf['fv_med'], 2)}", ACC)
        yl = S.kv(L, yl, half, "Intervallo 10° – 90° pct", f"{fsym}{_it(dcf['fv_p10'], 0)} – {_it(dcf['fv_p90'], 0)}")
        pu = dcf["prob_under"]
        yl = S.kv(L, yl, half, "Probabilità sottovalutato", _pc(pu, 0), GREEN if pu >= 0.6 else RED if pu <= 0.4 else AMBER)
        yl = S.kv(L, yl, half, "WACC", _pc(dcf.get("wacc"), 1))
    else:
        yl = S.kv(L, yl, half, "Valore DCF", "n.d.", DIM)
    tl, tm, th = (_f(info.get(k)) for k in ("target_low_price", "target_mean_price", "target_high_price"))
    yr = S.kv(L + half + 16, yr, half, "Prezzo obiettivo medio", f"{sym}{_it(tm, 2)}" if tm else "—", ACC)
    yr = S.kv(L + half + 16, yr, half, "Potenziale", _pc(tm / price - 1, 1, True) if tm and price else "—",
              GREEN if tm and price and tm > price else RED)
    yr = S.kv(L + half + 16, yr, half, "Forchetta obiettivi", f"{sym}{_it(tl, 0)} – {_it(th, 0)}" if tl and th else "—")
    from modules.report_pro import RACC_IT
    rec = (info.get("recommendation") or "—").replace("_", " ")
    rec = RACC_IT.get(rec.lower(), rec)
    yr = S.kv(L + half + 16, yr, half, "Consenso", f"{rec} · {info.get('number_of_analysts') or '—'}")
    y = min(yl, yr) - 8

    y = S.section(L, y, CW, "Fondamentali")
    yl = yr = y
    rows_l = [("Crescita ricavi (a/a)", _pc(_f(info.get("revenue_growth")), 1, True)),
              ("Crescita ricavi 3 anni (CAGR)", _pc(_f(m.get("revenue_cagr_3y")), 1, True, already=True)),
              ("Margine lordo", _pc(_f(m.get("gross_margin")), 1, already=True)),
              ("Margine operativo", _pc(_f(m.get("operating_margin")), 1, already=True)),
              ("Margine netto", _pc(_f(m.get("net_margin")), 1, already=True)),
              ("Margine FCF", _pc(_f(m.get("fcf_margin")), 1, already=True))]
    rows_r = [("ROIC", _pc(_f(m.get("roic")), 1, already=True)), ("ROE", _pc(_f(m.get("roe")), 1, already=True)),
              ("Debito netto / EBITDA", (_it(_f(m.get("net_debt_ebitda")), 2) + "×") if _f(m.get("net_debt_ebitda")) is not None else "—"),
              ("Copertura interessi", (_it(_f(m.get("interest_coverage")), 1) + "×") if _f(m.get("interest_coverage")) is not None else "—"),
              ("Piotroski F-score", f"{_it(_f(m.get('piotroski_f')), 0)}/9" if _f(m.get("piotroski_f")) is not None else "—"),
              ("Altman Z-score", _it(_f(m.get("altman_z")), 2))]
    for (a, b), (c_, d_) in zip(rows_l, rows_r):
        yl = S.kv(L, yl, half, a, b)
        yr = S.kv(L + half + 16, yr, half, c_, d_)
    y = min(yl, yr) - 8

    # tesi in breve: gli stessi punti a favore e contro del report completo
    try:
        from modules.report_pro import _kind, _valuation, _thesis
        k_ = _kind(info)
        val_ = _valuation(k_, info, m, None, dcf, sym)
        P_, C_, _ = _thesis(k_, info, m, px, val_, eq, cap, dict(rows=[], pe_med=None))
        y = S.section(L, y, CW, "Punti a favore e contro")
        strip_ = lambda t_: re.sub(r"<[^>]+>", "", t_)
        yl = yr = y
        S.text(L, yl, "A FAVORE", 6.6, GREEN, bold=True); yl -= 11
        S.text(L + half + 16, yr, "CONTRO E RISCHI", 6.6, RED, bold=True); yr -= 11
        for _, t_ in P_[:3]:
            S.text(L, yl, "•", 7.5, GREEN)
            yl = S.wrap(L + 8, yl, strip_(t_), half - 10, 7.1, INK, 9, 3) - 3
        for _, t_ in C_[:3]:
            S.text(L + half + 16, yr, "•", 7.5, RED)
            yr = S.wrap(L + half + 24, yr, strip_(t_), half - 10, 7.1, INK, 9, 3) - 3
        y = min(yl, yr) - 8
    except Exception:
        pass
    y = S.section(L, y, CW, "Profilo")
    S.wrap(L, y, info.get("description") or "", CW, 7.2, MUTED, 9.4, max_lines=max(6, int((y - 50) // 9.4)))

    # ── COLONNA DESTRA ────────────────────────────────────
    y = H - 150
    y = S.section(R_, y, RW, "Punteggi NEXUS")
    if scores:
        for k, lab in (("quality_score", "Qualità"), ("value_score", "Valore"), ("profitability_score", "Redditività"),
                       ("momentum_score", "Slancio"), ("low_vol_score", "Bassa volatilità")):
            y = S.bar(R_, y, RW, lab, _f(scores.get(k)))
        y -= 2
        if fs is not None:
            y = S.kv(R_, y, RW, "Punteggio complessivo", f"{_it(fs, 0)}/100", GREEN if fs >= 60 else AMBER if fs >= 45 else RED)
    y -= 6
    y = S.section(R_, y, RW, "Rischio")
    y = S.kv(R_, y, RW, "Volatilità annua (1 anno)", _pc(_f(px.get("volatility_252d")), 1, already=True))
    y = S.kv(R_, y, RW, "Discesa massima (1 anno)", _pc(_f(px.get("max_drawdown_1y")), 1, already=True), RED)
    cl = np.array(c[-260:], float) if len(c) > 30 else None
    if cl is not None:
        r = np.diff(cl) / cl[:-1]
        v95 = np.percentile(r, 5)
        y = S.kv(R_, y, RW, "VaR 95% · 1 giorno (storico)", _pc(v95, 2), RED)
        y = S.kv(R_, y, RW, "CVaR 95% · 1 giorno", _pc(r[r <= v95].mean(), 2), RED)
    y = S.kv(R_, y, RW, "Sharpe (1 anno)", _it(_f(px.get("sharpe_1y")), 2))
    y = S.kv(R_, y, RW, "Beta", _it(_f(info.get("beta")), 2))
    y -= 6
    if eq:
        y = S.section(R_, y, RW, "Qualità degli utili")
        sc = eq.get("score")
        y = S.kv(R_, y, RW, "Punteggio qualità", f"{sc}/100" if sc is not None else "—",
                 GREEN if sc and sc >= 70 else AMBER if sc and sc >= 45 else RED)
        if eq.get("m") is not None:
            mm = eq["m"]
            y = S.kv(R_, y, RW, "Beneish M-score", _it(mm, 2), RED if mm > -1.78 else AMBER if mm > -2.22 else GREEN)
        if eq.get("cfo_ni") is not None:
            y = S.kv(R_, y, RW, "Cassa operativa / utile (3a)", _it(eq["cfo_ni"], 2) + "×")
        y -= 6
    if cap:
        y = S.section(R_, y, RW, "Allocazione del capitale")
        for lab, key, kind in (("Shareholder yield", "sh_y", "p"), ("Payout su FCF", "payout_fcf", "p"),
                               ("Capex / ammortamenti", "capex_da", "x"), ("Variazione azioni / anno", "sh_ch", "ps")):
            v = cap.get(key)
            if v is None:
                continue
            txt = _pc(v, 1, kind == "ps") if kind != "x" else _it(v, 2) + "×"
            y = S.kv(R_, y, RW, lab, txt)
        y -= 6
    y = S.section(R_, y, RW, "Dati di mercato")
    y = S.kv(R_, y, RW, "Min – max 52 settimane", f"{sym}{_it(_f(info.get('week52_low')), 2)} – {_it(_f(info.get('week52_high')), 2)}")
    y = S.kv(R_, y, RW, "Volume medio", _it(_f(info.get("avg_volume")), 0))
    y = S.kv(R_, y, RW, "Dipendenti", _it(_f(info.get("employees")), 0))

    # ── PIÈ DI PAGINA ─────────────────────────────────────
    S.line(M, 34, W - M, 34, LINE, 0.6)
    S.text(M, 22, "Elaborazione automatica NEXUS a scopo di studio · fonte dati: Yahoo Finance · non è una raccomandazione d'investimento né consulenza finanziaria.",
           6.2, DIM)
    S.text(W - M, 22, ticker, 6.2, DIM, anchor="r")
    S.c.showPage()
    S.c.save()
    return buf.getvalue()


def prepare(ticker, data, scores=None):
    """Raccoglie DCF, qualità degli utili e allocazione del capitale e costruisce il PDF."""
    from modules.ticker_tools import cur_symbol
    info = data.get("info") or {}
    dcf = eq = cap = None
    try:
        from modules.portfolio_forward import analyze_one
        dcf = analyze_one(ticker)
    except Exception:
        pass
    try:
        from modules.earnings_quality import load_statements, analyse, checks, quality_score
        S = load_statements(ticker)
        _, df, ms = analyse(S)
        if not df.empty:
            t3 = df.tail(3)
            ni3 = t3["ni"].sum()
            eq = dict(score=quality_score(checks(df, ms)), m=ms[-1]["m"] if ms else None,
                      cfo_ni=float(t3["cfo"].sum() / ni3) if ni3 and ni3 > 0 else None)
        from modules.capital_alloc import extract, dividend_stats
        cdf = extract(S)
        if not cdf.empty:
            t3 = cdf.tail(3)
            mcap = _f(info.get("market_cap"))
            same = (info.get("financial_currency") or info.get("currency")) == info.get("currency")
            ds = dividend_stats(S.get("div"), _f(info.get("current_price")))
            div_y = ds["yld"] if ds and ds.get("yld") is not None else None
            bb_y = float(t3["buyback"].mean()) / mcap if mcap and same else None
            fcf3 = t3["fcf"].sum()
            sh = cdf["shares"].dropna()
            yrs = max((sh.index[-1] - sh.index[0]).days / 365.25, 0.5) if len(sh) >= 2 else None
            cap = dict(sh_y=((div_y or 0) + (bb_y or 0)) if (div_y is not None or bb_y is not None) else None,
                       payout_fcf=float(t3["div"].sum() / fcf3) if fcf3 > 0 and t3["div"].sum() > 0 else None,
                       capex_da=float(t3["capex"].sum() / t3["dep"].sum()) if t3["dep"].sum() > 0 else None,
                       sh_ch=float((sh.iloc[-1] / sh.iloc[0]) ** (1 / yrs) - 1) if yrs else None)
    except Exception:
        pass
    try:                                                   # profilo in italiano, come nel report completo
        from modules.profilo import traduci_it
        d_it = traduci_it(info.get("description") or "")
        if d_it:
            data = dict(data, info=dict(info, description=d_it))
    except Exception:
        pass
    return build(ticker, data, scores=scores, dcf=dcf, eq=eq, cap=cap, sym=cur_symbol(info.get("currency")))
