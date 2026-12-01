"""
NEXUS — Report di ricerca azionaria (PDF, 4 pagine)
Struttura ispirata alle note di ricerca delle banche d'affari:
  1. Sintesi: giudizio argomentato, tesi, intervallo di valore, punti a favore e contro, rischi
  2. Valutazione e scenari: metodo adatto al tipo di società, scenari, confronto con i concorrenti
  3. Bilancio e qualità: serie storiche, qualità degli utili, allocazione del capitale
  4. Rischio e metodo: indicatori di rischio, rischi di settore, come è calcolato ogni numero
Il giudizio è un riepilogo trasparente di regole esplicite (elencate a pagina 4), non una raccomandazione.
Richiede reportlab.
"""

import io
import math
from datetime import datetime

import numpy as np
import pandas as pd

from modules.tearsheet import _fonts, _f, _it, _pc, _big, SAFE_SYMBOLS
from modules.dcf_pro import MESI_IT, RF_BY_CCY, ERP, USD_LIKE

from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, KeepTogether, CondPageBreak)
from reportlab.graphics.shapes import Drawing, Line, Rect, String, PolyLine, Polygon, Circle

NAVY, INK, MUTED, DIM, LINE, SOFT = "#070B14", "#0A0F1A", "#475569", "#94A3B8", "#E2E8F0", "#F8FAFC"
ACC, GREEN, RED, AMBER, VIOLET = "#4C6FE0", "#5E80F0", "#7A8599", "#C98F3E", "#9DB2FF"
W, H = A4
MX = 16 * mm
CW = W - 2 * MX


# ═══════════════════════════════ dati di supporto ═══════════════════════════════
def _row(df, names):
    if df is None:
        return None
    for n in names:
        if n in df.index:
            s = df.loc[n]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[0]
            s = pd.to_numeric(s, errors="coerce")
            try:
                s.index = pd.to_datetime(s.index)
            except Exception:
                pass
            s = s.sort_index().dropna()
            if len(s):
                return s
    return None


def _kind(info):
    sec, ind = (info.get("sector") or ""), (info.get("industry") or "").lower()
    if "bank" in ind or ind.startswith("banks"):
        return "bank"
    if "insurance" in ind:
        return "insurance"
    if sec == "Real Estate" and "reit" in ind:
        return "reit"
    return "corp"


SETTORI_IT = {"Technology": "Tecnologia", "Financial Services": "Servizi finanziari", "Healthcare": "Sanità", "Energy": "Energia",
              "Utilities": "Servizi di pubblica utilità", "Consumer Cyclical": "Beni di consumo ciclici", "Consumer Defensive": "Beni di consumo difensivi",
              "Industrials": "Industria", "Communication Services": "Comunicazioni", "Basic Materials": "Materie prime", "Real Estate": "Immobiliare"}
RACC_IT = {"strong buy": "acquisto forte", "buy": "acquisto", "hold": "mantenere", "sell": "vendita", "strong sell": "vendita forte",
           "underperform": "sottoperformance", "outperform": "sovraperformance", "none": "—"}


SECTOR_RISKS = {
    "bank": ["Qualità del credito: in una recessione aumentano i crediti deteriorati e gli accantonamenti, che riducono gli utili.",
             "Tassi d'interesse: i tassi in calo comprimono il margine d'interesse, la principale fonte di ricavi.",
             "Regolamentazione: requisiti di capitale più severi possono limitare dividendi e riacquisti.",
             "Debito sovrano: le banche detengono molti titoli del proprio Stato; un aumento dello spread riduce il loro valore."],
    "insurance": ["Eventi catastrofali e sinistri superiori alle attese.", "Mercati finanziari: il valore degli investimenti dipende da tassi e spread.",
                  "Riscatti delle polizze Vita quando i tassi salgono rapidamente.", "Requisiti di capitale Solvency II."],
    "Technology": ["Valutazioni elevate, sensibili ai tassi d'interesse e alle attese di crescita.", "Concorrenza e rapidità del cambiamento tecnologico.",
                   "Regolamentazione su dati, antitrust e intelligenza artificiale.", "Dipendenza da fornitori e catene di produzione in Asia."],
    "Energy": ["Prezzo di petrolio e gas, molto volatile e legato alla geopolitica.", "Transizione energetica e regole sulle emissioni.",
               "Tassazione straordinaria sugli extraprofitti.", "Rischi operativi e ambientali degli impianti."],
    "Utilities": ["Tassi d'interesse: società molto indebitate e valutate come obbligazioni.", "Regolazione delle tariffe da parte delle autorità.",
                  "Investimenti elevati per la transizione energetica.", "Rischio politico su prezzi e concessioni."],
    "Healthcare": ["Esito delle sperimentazioni cliniche e approvazioni regolatorie.", "Scadenza dei brevetti e concorrenza dei generici.",
                   "Pressione politica sui prezzi dei farmaci.", "Contenziosi legali sui prodotti."],
    "Consumer Cyclical": ["Domanda legata al ciclo economico e alla fiducia dei consumatori.", "Costi delle materie prime e della logistica.",
                          "Concorrenza e cambiamento delle abitudini di acquisto.", "Effetti di cambio per chi vende all'estero."],
    "Consumer Defensive": ["Costi delle materie prime che comprimono i margini.", "Concorrenza dei marchi del distributore.",
                           "Crescita lenta: il valore dipende dalla stabilità dei flussi.", "Effetti di cambio."],
    "Industrials": ["Ciclo economico e ordini dei clienti.", "Costi di energia e materie prime.", "Esecuzione di grandi commesse.", "Dazi e catene di fornitura."],
    "Communication Services": ["Concorrenza e pressione sui prezzi.", "Regolamentazione e antitrust.", "Investimenti elevati nelle reti o nei contenuti.", "Calo della pubblicità nelle recessioni."],
    "Basic Materials": ["Prezzi delle materie prime ciclici.", "Costi energetici.", "Regole ambientali.", "Domanda cinese."],
    "Real Estate": ["Tassi d'interesse e costo del debito.", "Valori degli immobili e tassi di occupazione.", "Rifinanziamento del debito in scadenza.", "Domanda di uffici e spazi commerciali."],
}


# ═══════════════════════════════ motore della tesi ═══════════════════════════════
def _thesis(k, info, m, px, val, eq, cap, peers):
    """Ritorna (pro, contro, punteggio). Ogni punto: (peso, testo). Regole elencate nel metodo."""
    P, C = [], []
    price = _f(info.get("current_price"))

    def add(cond_pro, cond_con, w, tpro, tcon):
        if cond_pro:
            P.append((w, tpro))
        elif cond_con:
            C.append((w, tcon))

    # Valutazione
    base = val.get("base")
    if base and price:
        up = base / price - 1
        add(up > 0.15, up < -0.15, 3, f"Il valore centrale stimato ({val['sym']}{_it(base, 2)}) è superiore al prezzo del {_pc(up, 0)}.",
            f"Il valore centrale stimato ({val['sym']}{_it(base, 2)}) è inferiore al prezzo del {_pc(-up, 0)}.")
    sc_ = val.get("scen")
    if sc_ and sc_[0][1] and sc_[0][1] > 0 and sc_[2][1] / sc_[0][1] > 3:
        C.append((1, f"Valutazione molto incerta: tra lo scenario sfavorevole e quello favorevole il valore varia di oltre {_it(sc_[2][1] / sc_[0][1], 0)} volte."))
    tm = _f(info.get("target_mean_price"))
    if tm and price:
        up = tm / price - 1
        n = info.get("number_of_analysts") or "—"
        add(up > 0.15, up < 0, 1, f"Il prezzo obiettivo medio di {n} analisti implica un potenziale del {_pc(up, 0)}.",
            f"Il prezzo obiettivo medio degli analisti è sotto il prezzo attuale ({_pc(up, 0, True)}).")
    pe, pm = _f(info.get("pe_trailing")), peers.get("pe_med")
    if pe and pm and pe > 0:
        r = pe / pm
        add(r < 0.8, r > 1.25, 1, f"P/E di {_it(pe, 1)} contro una mediana dei concorrenti di {_it(pm, 1)}: sconto del {_pc(1 - r, 0)}.",
            f"P/E di {_it(pe, 1)} contro una mediana dei concorrenti di {_it(pm, 1)}: premio del {_pc(r - 1, 0)}.")
    # Redditività e crescita
    if k == "bank":
        roe, coe = _f(m.get("roe")), val.get("coe")
        if roe is not None and coe:
            add(roe / 100 > coe + 0.02, roe / 100 < coe, 3, f"ROE del {_it(roe, 1)}%, sopra il costo del capitale stimato ({_pc(coe, 1)}): la banca crea valore.",
                f"ROE del {_it(roe, 1)}%, sotto il costo del capitale stimato ({_pc(coe, 1)}): la banca non remunera il rischio.")
        dy, po = _f(info.get("dividend_yield")), _f(info.get("payout_ratio"))
        if dy:
            add(dy > 0.05 and (po is None or po < 0.8), po is not None and po > 0.9, 1,
                f"Rendimento da dividendo del {_pc(dy, 1)}" + (f", con un payout del {_pc(po, 0)}." if po else "."),
                f"Payout del {_pc(po, 0)}: dividendo poco coperto dagli utili.")
    else:
        roic = _f(m.get("roic"))
        if roic is not None:
            add(roic > 12, roic < 6, 2, f"Rendimento del capitale investito (ROIC) del {_it(roic, 1)}%: attività molto redditizia.",
                f"ROIC del {_it(roic, 1)}%: probabilmente sotto il costo del capitale.")
        nd = _f(m.get("net_debt_ebitda"))
        if nd is not None:
            add(nd < 1, nd > 3, 2, (f"Liquidità netta: la cassa supera i debiti (debito netto pari a {_it(nd, 1)} volte l'EBITDA)." if nd < 0 else
                                    f"Debito contenuto: debito netto pari a {_it(nd, 1)} volte l'EBITDA."),
                f"Debito elevato: debito netto pari a {_it(nd, 1)} volte l'EBITDA.")
        ic = _f(m.get("interest_coverage"))
        if ic is not None and ic < 3:
            C.append((2, f"Copertura degli interessi di sole {_it(ic, 1)} volte."))
    g = _f(info.get("revenue_growth"))
    if g is not None:
        add(g > 0.08, g < 0, 2, f"Ricavi in crescita del {_pc(g, 1)} nell'ultimo anno.", f"Ricavi in calo del {_pc(-g, 1)} nell'ultimo anno.")
    # Qualità e capitale
    if eq:
        pf = _f(m.get("piotroski_f"))
        if pf is not None and k == "corp":
            add(pf >= 7, pf <= 3, 1, f"Piotroski F-score {int(pf)}/9: bilancio in miglioramento su quasi tutti i fronti.",
                f"Piotroski F-score {int(pf)}/9: segnali di peggioramento del bilancio.")
        mm_ = eq.get("m")
        if mm_ is not None and k == "corp" and mm_ > -1.78:
            C.append((2, f"Beneish M-score di {_it(mm_, 2)}: sopra la soglia che segnala possibili forzature contabili, da approfondire."))
        cn = eq.get("cfo_ni")
        if cn is not None and k == "corp":
            add(cn > 1.1, cn < 0.8, 1, f"Utili coperti dalla cassa: flusso operativo pari a {_it(cn, 2)} volte l'utile negli ultimi 3 anni.",
                f"Flusso di cassa operativo pari a solo {_it(cn, 2)} volte l'utile: utili poco convertiti in cassa.")
    if cap:
        sy, sc = cap.get("sh_y"), cap.get("sh_ch")
        if sy is not None and sy > 0.04:
            P.append((1, f"Restituisce agli azionisti circa il {_pc(sy, 1)} l'anno tra dividendi e riacquisti."))
        if sc is not None and sc > 0.02:
            C.append((1, f"Numero di azioni in crescita del {_pc(sc, 1)} l'anno: diluizione degli azionisti."))
    # Andamento e rischio
    r12, c = _f(px.get("return_12m")), px.get("closes") or []
    ma200 = float(np.mean(c[-200:])) if len(c) >= 200 else None
    if r12 is not None and ma200 and price:
        add(r12 > 15 and price > ma200, r12 < -15 and price < ma200, 1, f"Tendenza positiva: +{_it(r12, 0)}% in 12 mesi, prezzo sopra la media a 200 giorni.",
            f"Tendenza negativa: {_it(r12, 0)}% in 12 mesi, prezzo sotto la media a 200 giorni.")
    vol, dd, beta = _f(px.get("volatility_252d")), _f(px.get("max_drawdown_1y")), _f(info.get("beta"))
    if vol is not None and vol > 40:
        C.append((1, f"Volatilità elevata: {_it(vol, 0)}% annuo."))
    if dd is not None and dd < -35:
        C.append((1, f"Perdita massima dal picco del {_it(abs(dd), 0)}% nell'ultimo anno."))
    if beta is not None and beta > 1.4:
        C.append((1, f"Beta di {_it(beta, 2)}: amplifica i movimenti del mercato."))
    P.sort(key=lambda x: -x[0])
    C.sort(key=lambda x: -x[0])
    sp, sc_ = sum(w for w, _ in P), sum(w for w, _ in C)
    score = (sp - sc_) / max(sp + sc_, 1)
    return P, C, score


def _verdict(score, val_ok):
    if not val_ok:
        return "Quadro da approfondire", AMBER, "Dati di valutazione insufficienti: il giudizio si basa solo su redditività, bilancio e andamento."
    if score >= 0.25:
        return "Quadro favorevole", GREEN, "Gli elementi a favore prevalgono su quelli contrari, valutazione inclusa."
    if score <= -0.25:
        return "Quadro sfavorevole", RED, "Gli elementi contrari prevalgono, valutazione inclusa."
    return "Quadro equilibrato", AMBER, "Elementi a favore e contrari si bilanciano: il prezzo sembra riflettere i fondamentali."


# ═══════════════════════════════ valutazione ═══════════════════════════════
def _valuation(k, info, m, S, dcf, sym):
    """Ritorna dict con metodo, scenari (bear/base/bull) e righe per il grafico a intervalli."""
    price = _f(info.get("current_price"))
    cur = info.get("financial_currency") or info.get("currency") or "USD"
    rf = 0.042 if cur in USD_LIKE else RF_BY_CCY.get(cur, (0.042, ""))[0]
    beta = _f(info.get("beta")) or 1.0
    coe = rf + max(beta, 0.6) * ERP
    out = dict(sym=sym, rf=rf, coe=coe, beta=beta, ranges=[], scen=None, base=None, method="", notes=[])
    if k in ("bank", "insurance"):
        bs, inc = (S or {}).get("bs"), (S or {}).get("inc")
        tbv = _row(bs, ["Tangible Book Value"])
        eqy = _row(bs, ["Common Stock Equity", "Stockholders Equity"])
        sh = _row(bs, ["Ordinary Shares Number", "Share Issued"])
        ni = _row(inc, ["Net Income Common Stockholders", "Net Income"])
        shares = _f(info.get("shares_outstanding")) or (float(sh.iloc[-1]) if sh is not None else None)
        book = tbv if tbv is not None else eqy
        if book is not None and ni is not None and shares:
            bv = float(book.iloc[-1])
            rote = float(ni.iloc[-1]) / bv if bv > 0 else None
            if rote and bv > 0:
                bvps = bv / shares
                g = 0.02
                fair = lambda r: max((r - g) / (coe - g), 0.2) * bvps
                ptbv = price / bvps if price else None
                out.update(method="pb", bvps=bvps, rote=rote, ptbv=ptbv, just=(rote - g) / (coe - g), g=g, book_kind="tangibile" if tbv is not None else "contabile")
                out["scen"] = [("Sfavorevole", fair(rote - 0.03), f"Redditività del patrimonio al {_pc(rote - 0.03, 1)}: più accantonamenti su crediti, tassi più bassi."),
                               ("Centrale", fair(rote), f"Redditività attuale ({_pc(rote, 1)}) mantenuta nel tempo."),
                               ("Favorevole", fair(rote + 0.02), f"Redditività al {_pc(rote + 0.02, 1)}: efficienza e margini in miglioramento.")]
                out["base"] = fair(rote)
                out["ranges"].append(("Prezzo/patrimonio giustificato", fair(rote - 0.03), fair(rote + 0.02), fair(rote)))
    elif dcf and dcf.get("kind") == "dcf":
        out.update(method="dcf", wacc=dcf.get("wacc"), prob=dcf.get("prob_under"))
        p10, p50, p90 = dcf["fv_p10"], dcf["fv_med"], dcf["fv_p90"]
        out["scen"] = [("Sfavorevole", p10, "10° percentile delle simulazioni: crescita e margini sotto le ipotesi."),
                       ("Centrale", p50, "Mediana delle simulazioni del DCF."),
                       ("Favorevole", p90, "90° percentile delle simulazioni: crescita e margini sopra le ipotesi.")]
        out["base"] = p50
        out["ranges"].append(("DCF (10°–90° percentile)", p10, p90, p50))
    eps, fe = _f(info.get("earnings_per_share")), _f(info.get("forward_eps"))
    out["eps"], out["feps"] = eps, fe
    tl, tm, th = (_f(info.get(x)) for x in ("target_low_price", "target_mean_price", "target_high_price"))
    if tl and th:
        out["ranges"].append(("Prezzi obiettivo degli analisti", tl, th, tm))
    lo, hi = _f(info.get("week52_low")), _f(info.get("week52_high"))
    if lo and hi:
        out["ranges"].append(("Minimo e massimo a 52 settimane", lo, hi, None))
    return out


def _peers(ticker, info):
    """Multipli dei concorrenti (usa la cache di fetch_all). Silenzioso se non disponibili."""
    rows, pes = [], []
    try:
        from modules.peers import auto_peers
        from dataengine.fetcher import fetch_all
        lst, _src = auto_peers(ticker, n=5)
        for t in [x for x in lst if x != ticker][:5]:
            try:
                d = fetch_all(t)
                i, mm_ = d.get("info") or {}, d.get("metrics") or {}
                pe, pf, ev = _f(i.get("pe_trailing")), _f(i.get("pe_forward")), _f(i.get("ev_ebitda"))
                fc, qc = i.get("financial_currency"), i.get("currency")
                # dati incoerenti: bilancio e quotazione in valute diverse (Yahoo mescola i due), multipli che si contraddicono
                bad = bool((fc and qc and fc != qc) or (pe and ev is not None and pe > 0 and ev <= 0) or (pe and pe < 3)
                           or (pe and pf and pf > 0 and not 0.25 < pe / pf < 4))
                rows.append([(i.get("name") or t) + (" *" if bad else ""), t, pe, _f(i.get("price_to_book")), ev, _f(mm_.get("roe")), _f(i.get("dividend_yield"))])
                if not bad and pe and 0 < pe < 80:
                    pes.append(pe)
            except Exception:
                continue
    except Exception:
        pass
    return dict(rows=rows, pe_med=float(np.median(pes)) if len(pes) >= 2 else None)


# ═══════════════════════════════ grafici ═══════════════════════════════
def _price_chart(px, sym, w=CW, h=150, R="NX"):
    d = Drawing(w, h)
    c = [x for x in (px.get("closes") or [])][-252:]
    dates = (px.get("dates") or [])[-252:]
    if len(c) < 30:
        d.add(String(w / 2, h / 2, "Serie storica non disponibile", fontName=R, fontSize=8, fillColor=HexColor(DIM), textAnchor="middle"))
        return d
    full = px.get("closes") or []
    off = len(full) - len(c)
    ma = [float(np.mean(full[off + i - 199:off + i + 1])) for i in range(len(c))] if off >= 199 else None
    lo, hi = min(c), max(c)
    if ma:
        lo, hi = min(lo, min(ma)), max(hi, max(ma))
    pad = (hi - lo) * 0.08 or 1
    lo, hi = lo - pad, hi + pad
    L, B, PW, PH = 4, 16, w - 46, h - 22
    X = lambda i: L + PW * i / (len(c) - 1)
    Y = lambda v: B + PH * (v - lo) / (hi - lo)
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        d.add(Line(L, Y(v), L + PW, Y(v), strokeColor=HexColor(LINE), strokeWidth=0.4))
        d.add(String(L + PW + 4, Y(v) - 2.5, _it(v, 2), fontName=R, fontSize=6.3, fillColor=HexColor(DIM)))
    pts = []
    for i, v in enumerate(c):
        pts += [X(i), Y(v)]
    d.add(Polygon(pts + [X(len(c) - 1), B, X(0), B], fillColor=HexColor("#E0F2F7"), strokeColor=None))
    d.add(PolyLine(pts, strokeColor=HexColor(ACC), strokeWidth=1.3))
    if ma:
        mp = []
        for i, v in enumerate(ma):
            mp += [X(i), Y(v)]
        d.add(PolyLine(mp, strokeColor=HexColor(AMBER), strokeWidth=0.9, strokeDashArray=[3, 2]))
        d.add(String(L + 4, h - 8, "— prezzo   - - media mobile a 200 giorni", fontName=R, fontSize=6.3, fillColor=HexColor(MUTED)))
    for frac in (0, 0.25, 0.5, 0.75, 1):
        i = int(frac * (len(c) - 1))
        try:
            dt = pd.to_datetime(dates[i])
            lab = f"{MESI_IT[dt.month - 1]} {str(dt.year)[2:]}"
        except Exception:
            lab = ""
        d.add(String(X(i), 4, lab, fontName=R, fontSize=6.3, fillColor=HexColor(DIM), textAnchor="middle"))
    return d


def _football(ranges, price, sym, w=CW, R="NX", B_="NXB"):
    n = len(ranges)
    h = 26 + n * 26
    d = Drawing(w, h)
    if not n:
        return d
    vals = [v for r in ranges for v in r[1:4] if v] + ([price] if price else [])
    lo, hi = min(vals) * 0.9, max(vals) * 1.08
    LW = 150
    PW = w - LW - 10
    X = lambda v: LW + PW * (v - lo) / (hi - lo)
    cols = [ACC, VIOLET, "#64748B", GREEN]
    for i, (lab, a, b, mid) in enumerate(ranges):
        y = h - 22 - i * 26
        d.add(String(0, y + 3, lab, fontName=R, fontSize=7.4, fillColor=HexColor(INK)))
        d.add(Rect(X(min(a, b)), y - 2, max(X(max(a, b)) - X(min(a, b)), 2), 12, fillColor=HexColor(cols[i % 4]), strokeColor=None, rx=2, ry=2))
        d.add(String(X(min(a, b)) - 3, y + 2, _it(min(a, b), 0), fontName=R, fontSize=6.5, fillColor=HexColor(MUTED), textAnchor="end"))
        d.add(String(X(max(a, b)) + 3, y + 2, _it(max(a, b), 0), fontName=R, fontSize=6.5, fillColor=HexColor(MUTED)))
        if mid:
            d.add(Rect(X(mid) - 1, y - 4, 2, 16, fillColor=HexColor(INK), strokeColor=None))
    if price:
        d.add(Line(X(price), 4, X(price), h - 6, strokeColor=HexColor(RED), strokeWidth=1, strokeDashArray=[3, 2]))
        d.add(String(X(price), h - 4, f"prezzo {sym}{_it(price, 2)}", fontName=B_, fontSize=6.8, fillColor=HexColor(RED), textAnchor="middle"))
    return d


def _bars(years, a, b, la, lb, w=CW, h=130, R="NX", sym=""):
    d = Drawing(w, h)
    vals = [v for v in list(a) + list(b) if v is not None and math.isfinite(v)]
    if not years or not vals:
        return d
    top = max(max(vals), 0) * 1.15 or 1
    bot = min(min(vals), 0) * 1.15
    L, B, PW, PH = 6, 18, w - 12, h - 34
    Y = lambda v: B + PH * (v - bot) / (top - bot)
    gw = PW / len(years)
    bw = gw * 0.3
    d.add(Line(L, Y(0), L + PW, Y(0), strokeColor=HexColor(DIM), strokeWidth=0.5))
    for i, yr in enumerate(years):
        x0 = L + i * gw + gw * 0.18
        for j, (s, col) in enumerate(((a, "#A9BCFF"), (b, ACC))):
            v = s[i]
            if v is None or not math.isfinite(v):
                continue
            x = x0 + j * (bw + 3)
            d.add(Rect(x, min(Y(0), Y(v)), bw, abs(Y(v) - Y(0)), fillColor=HexColor(col), strokeColor=None))
            d.add(String(x + bw / 2, max(Y(0), Y(v)) + 2, _big(v, sym).replace(sym, ""), fontName=R, fontSize=5.8, fillColor=HexColor(MUTED), textAnchor="middle"))
        d.add(String(x0 + bw, 4, str(yr), fontName=R, fontSize=6.6, fillColor=HexColor(MUTED), textAnchor="middle"))
    d.add(Rect(L, h - 10, 8, 6, fillColor=HexColor("#A9BCFF"), strokeColor=None))
    d.add(String(L + 11, h - 10, la, fontName=R, fontSize=6.6, fillColor=HexColor(MUTED)))
    d.add(Rect(L + 120, h - 10, 8, 6, fillColor=HexColor(ACC), strokeColor=None))
    d.add(String(L + 131, h - 10, lb, fontName=R, fontSize=6.6, fillColor=HexColor(MUTED)))
    return d


# ═══════════════════════════════ costruzione del PDF ═══════════════════════════════
def build(ticker, data, scores=None, dcf=None, eq=None, cap=None, S=None, peers=None, desc_it=None, sym=None):
    info, m, px = data.get("info") or {}, data.get("metrics") or {}, data.get("prices") or {}
    R, Bf, uni = _fonts()
    cur = info.get("currency") or "USD"
    if sym is None or (not uni and sym.strip() not in SAFE_SYMBOLS.values()):
        sym = SAFE_SYMBOLS.get(cur, cur + " ")
    k = _kind(info)
    price = _f(info.get("current_price"))
    peers = peers or dict(rows=[], pe_med=None)
    val = _valuation(k, info, m, S, dcf, sym)
    P, C, score = _thesis(k, info, m, px, val, eq, cap, peers)
    verdict, vcol, vtxt = _verdict(score, bool(val.get("base")))
    name = info.get("name") or ticker
    oggi = datetime.now()
    dstr = f"{oggi.day} {MESI_IT[oggi.month - 1]} {oggi.year}"

    st = lambda size=8.4, col=INK, bold=False, lead=None, al=0, sa=0: ParagraphStyle(
        "s", fontName=Bf if bold else R, fontSize=size, textColor=col if not isinstance(col, str) else HexColor(col), leading=lead or size * 1.38, alignment=al, spaceAfter=sa)
    body, small, tiny = st(8.4, INK), st(7.4, MUTED), st(6.6, DIM)
    h2 = st(10.5, NAVY, True, sa=2)

    def sec(t):
        # il titolo di sezione non resta mai da solo in fondo alla pagina
        return [CondPageBreak(32 * mm), Spacer(1, 7), Paragraph(t.upper(), st(7.6, ACC, True)), _hr(), Spacer(1, 3)]

    SB, GAP = 55 * mm, 6 * mm
    LW_ = CW - SB - GAP
    Wc = [LW_]                                   # larghezza corrente: colonna principale a pagina 1, piena dopo

    def _hr():
        t = Table([[""]], colWidths=[Wc[0]], rowHeights=[1.2])
        t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, HexColor(ACC))]))
        return t

    def kvtable(rows, cols=2, colw=None):
        data_ = []
        for i in range(0, len(rows), cols):
            r = []
            for lab, v, *c in rows[i:i + cols]:
                r += [Paragraph(lab, st(7.6, MUTED)), Paragraph(f"<b>{v}</b>", st(7.8, c[0] if c else INK, al=2))]
            while len(r) < cols * 2:
                r += ["", ""]
            data_.append(r)
        cw_ = colw or [Wc[0] / cols * 0.62, Wc[0] / cols * 0.38] * cols
        t = Table(data_, colWidths=cw_)
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, HexColor(LINE)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                               ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]))
        return t

    def grid(head, rows, colw, align_right_from=1, right=None):
        rset = set(right) if right is not None else set(range(align_right_from, len(head)))
        t = Table([[Paragraph(f"<b>{x}</b>", st(7.2, white, True, al=2 if i in rset else 0)) for i, x in enumerate(head)]] +
                  [[Paragraph(str(x), st(7.4, INK, al=2 if i in rset else 0)) for i, x in enumerate(r)] for r in rows], colWidths=colw, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), HexColor(NAVY)), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor(SOFT)]),
                               ("LINEBELOW", (0, 1), (-1, -1), 0.3, HexColor(LINE)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        return t

    def bullets(items, col):
        rows = [[Paragraph("●", st(7, col)), Paragraph(t, st(8, INK))] for _, t in items] or [[Paragraph("—", small), Paragraph("Nessun elemento rilevante con le regole attuali.", small)]]
        t = Table(rows, colWidths=[9, Wc[0] / 2 - 18])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
        return t

    # ── pagine ──
    def on_page(c, doc):
        c.saveState()
        if doc.page == 1:
            c.setFillColor(HexColor(NAVY)); c.rect(0, H - 34 * mm, W, 34 * mm, stroke=0, fill=1)
            c.setFillColor(HexColor("#6384FF")); c.rect(0, H - 34 * mm - 2, W, 2, stroke=0, fill=1)
            c.setFillColor(HexColor("#A9BCFF")); c.setFont(Bf, 7); c.drawString(MX, H - 11 * mm, "NEXUS · NOTA DI RICERCA AZIONARIA")
            c.setFillColor(white); c.setFont(Bf, 19); c.drawString(MX, H - 19.5 * mm, name[:44])
            sub = " · ".join(x for x in [ticker, info.get("exchange"), SETTORI_IT.get(info.get("sector"), info.get("sector")), info.get("industry"), info.get("country")] if x and x != "N/A")
            c.setFillColor(HexColor("#94A3B8")); c.setFont(R, 7.6); c.drawString(MX, H - 25 * mm, sub[:105])
            c.setFillColor(HexColor("#64748B")); c.setFont(R, 6.8); c.drawString(MX, H - 30 * mm, f"Dati al {dstr} · valuta {cur} · fonte: Yahoo Finance")
            c.setFillColor(white); c.setFont(Bf, 20); c.drawRightString(W - MX, H - 16 * mm, f"{sym}{_it(price, 2)}")
            c.setFillColor(HexColor(vcol if vcol != AMBER else "#E8BC74")); c.setFont(Bf, 9.5); c.drawRightString(W - MX, H - 24 * mm, verdict.upper())
        else:
            c.setFillColor(HexColor(NAVY)); c.rect(0, H - 12 * mm, W, 12 * mm, stroke=0, fill=1)
            c.setFillColor(white); c.setFont(Bf, 8.5); c.drawString(MX, H - 7.6 * mm, f"{name[:50]}  ·  {ticker}")
            c.setFillColor(HexColor("#94A3B8")); c.setFont(R, 7); c.drawRightString(W - MX, H - 7.6 * mm, f"NEXUS · nota di ricerca · {dstr}")
        c.setStrokeColor(HexColor(LINE)); c.setLineWidth(0.5); c.line(MX, 13 * mm, W - MX, 13 * mm)
        c.setFillColor(HexColor(DIM)); c.setFont(R, 6.2)
        c.drawString(MX, 9 * mm, "Elaborazione automatica a scopo di studio, generata da NEXUS. Non è una raccomandazione d'investimento né consulenza finanziaria.")
        c.drawRightString(W - MX, 9 * mm, f"Pagina {doc.page}")
        c.restoreState()

    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=MX, rightMargin=MX, topMargin=16 * mm, bottomMargin=17 * mm,
                          title=f"NEXUS · {name}", author="NEXUS")
    f1s = Frame(MX + LW_ + GAP, 17 * mm, SB, H - 34 * mm - 17 * mm - 6, id="side", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f1 = Frame(MX, 17 * mm, LW_, H - 34 * mm - 17 * mm - 6, id="p1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f2 = Frame(MX, 17 * mm, CW, H - 12 * mm - 17 * mm - 8, id="pn", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate("first", [f1s, f1], onPage=on_page, autoNextPageTemplate="next"),
                          PageTemplate("next", [f2], onPage=on_page)])
    E = []

    # ══ PAGINA 1 · SINTESI ══
    up = val["base"] / price - 1 if val.get("base") and price else None
    tm_ = _f(info.get("target_mean_price"))
    hi52, lo52 = _f(info.get("week52_high")), _f(info.get("week52_low"))
    rec_ = RACC_IT.get((info.get("recommendation") or "").replace("_", " ").lower(), (info.get("recommendation") or "—").replace("_", " "))
    vol_, mdd_ = _f(px.get("volatility_252d")), _f(px.get("max_drawdown_1y"))
    pct_m = lambda x: (_it(x, 1) + "%") if x is not None else "—"
    blocks = [
        ("Giudizio NEXUS", [("Prezzo", f"{sym}{_it(price, 2)}"), ("Valore centrale", f"{sym}{_it(val.get('base'), 2)}" if val.get("base") else "n.d."),
                            ("Potenziale", _pc(up, 0, True) if up is not None else "—"), ("Punteggio tesi", f"{_it(score * 100, 0)} / 100")]),
        ("Consenso", [("Prezzo obiettivo", f"{sym}{_it(tm_, 2)}" if tm_ else "—"), ("Potenziale", _pc(tm_ / price - 1, 0, True) if tm_ and price else "—"),
                      ("Giudizio", str(rec_)), ("Analisti", str(info.get("number_of_analysts") or "—"))]),
        ("Dati di mercato", [("Capitalizzazione", _big(_f(info.get("market_cap")), sym)), ("Min – max 52 sett.", f"{_it(lo52, 0)} – {_it(hi52, 0)}" if lo52 and hi52 else "—"),
                             ("Beta", _it(_f(info.get("beta")), 2)), ("Volatilità annua", _pc(vol_, 0, already=True) if vol_ is not None else "—"),
                             ("Discesa max 1 anno", _pc(mdd_, 0, already=True) if mdd_ is not None else "—"), ("Rendimento div.", _pc(_f(info.get("dividend_yield")), 1))]),
        ("Multipli", [("P/E", _it(_f(info.get("pe_trailing")), 1)), ("P/E atteso", _it(_f(info.get("pe_forward")), 1)),
                      ("EV/EBITDA", _it(_f(info.get("ev_ebitda")), 1)), ("P/patrimonio", _it(_f(info.get("price_to_book")), 2))]),
        ("Qualità", [("ROIC", pct_m(_f(m.get("roic")))), ("ROE", pct_m(_f(m.get("roe")))), ("Margine netto", pct_m(_f(m.get("net_margin")))),
                     ("Debito netto/EBITDA", _it(_f(m.get("net_debt_ebitda")), 2)), ("Piotroski (0-9)", _it(_f(m.get("piotroski_f")), 0))]),
        ("Andamento", [(a, _pc(_f(b), 1, True, already=True)) for a, b in (("1 mese", px.get("return_1m")), ("3 mesi", px.get("return_3m")),
                       ("6 mesi", px.get("return_6m")), ("Da inizio anno", px.get("ytd_return")), ("12 mesi", px.get("return_12m")))]),
    ]
    for ttl, rows_ in blocks:
        tb = [[Paragraph(ttl.upper(), st(6.6, ACC, True)), ""]] + [[Paragraph(a, st(7.1, MUTED)), Paragraph(f"<b>{b}</b>", st(7.3, INK, al=2))] for a, b in rows_]
        t = Table(tb, colWidths=[SB * 0.56, SB * 0.44])
        sty = [("BACKGROUND", (0, 0), (-1, -1), HexColor(SOFT)), ("SPAN", (0, 0), (1, 0)), ("LINEBELOW", (0, 0), (-1, 0), 0.6, HexColor(ACC)),
               ("LINEBELOW", (0, 1), (-1, -2), 0.3, HexColor(LINE)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
               ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]
        if ttl == "Giudizio NEXUS":
            sty += [("LINEBEFORE", (0, 0), (0, -1), 3, HexColor(vcol))]
        t.setStyle(TableStyle(sty))
        E += [t, Spacer(1, 5)]
    E.append(Paragraph("Fonte: Yahoo Finance, elaborazioni NEXUS. Prezzi alla chiusura precedente.", st(6, DIM)))
    from reportlab.platypus import FrameBreak
    E.append(FrameBreak())
    # giudizio
    vt = Table([[Paragraph(f"<b>{verdict}</b>", st(12, vcol, True)), Paragraph(
        f"{vtxt} Punteggio della tesi: <b>{_it(score * 100, 0)}</b> su una scala da −100 a +100 ({len(P)} elementi a favore, {len(C)} contrari). "
        "Le regole sono elencate nella sezione «Come è costruito il giudizio».", st(8, INK))]], colWidths=[40 * mm, LW_ - 40 * mm])
    vt.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, HexColor(vcol)), ("LINEBEFORE", (0, 0), (0, -1), 4, HexColor(vcol)),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                            ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    E.append(vt)
    # tesi
    E += sec("La tesi in breve")
    top3 = [t_ for _, t_ in sorted(P + C, key=lambda x: -x[0])[:3]]
    for t_ in top3:
        E.append(Paragraph(f"▸ {t_}", st(8.4, INK, lead=11.6, sa=1.5)))
    # intervallo di valore
    E += sec("Intervallo di valore per azione")
    E.append(_football(val["ranges"], price, sym, w=LW_, R=R, B_=Bf))
    E.append(Paragraph("Le barre mostrano l'intervallo di ciascun metodo; la tacca scura il valore centrale; la linea tratteggiata il prezzo attuale.", tiny))
    # pro / contro
    E += sec("Punti a favore e punti contrari")
    srisk = SECTOR_RISKS.get(k if k in SECTOR_RISKS else (info.get("sector") or ""), [])
    Cshow = C[:5] + [(0, f"<i>Rischio di settore:</i> {t_}") for t_ in srisk[:max(0, 4 - len(C[:5]))]]
    pc = Table([[Paragraph("<b>A FAVORE</b>", st(7.4, GREEN, True)), Paragraph("<b>CONTRO E RISCHI</b>", st(7.4, RED, True))],
                [bullets(P[:5], GREEN), bullets(Cshow, RED)]], colWidths=[LW_ / 2, LW_ / 2])
    pc.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    E.append(pc)
    # grafico prezzo
    E += sec("Prezzo nell'ultimo anno")
    E.append(_price_chart(px, sym, w=LW_, h=130, R=R))
    E.append(PageBreak())
    Wc[0] = CW

    # ══ PAGINA 2 · VALUTAZIONE ══
    E.append(Paragraph("Valutazione e scenari", h2))
    if val["method"] == "pb":
        E.append(Paragraph(
            f"Per una banca il flusso di cassa non è un buon indicatore, perché il denaro è la sua materia prima. Il metodo usato è quello del "
            f"<b>prezzo sul patrimonio giustificato</b>: una banca vale più del suo patrimonio solo se lo fa rendere più di quanto costa. "
            f"Formula: P/patrimonio giustificato = (ROE − g) ÷ (costo del capitale − g). Con un rendimento del patrimonio {val['book_kind']} del "
            f"<b>{_pc(val['rote'], 1)}</b>, un costo del capitale del <b>{_pc(val['coe'], 1)}</b> e una crescita di lungo periodo del {_pc(val['g'], 0)}, "
            f"il multiplo giustificato è <b>{_it(val['just'], 2)}×</b> il patrimonio, contro un multiplo attuale di <b>{_it(val.get('ptbv'), 2)}×</b>.", body))
    elif val["method"] == "dcf":
        E.append(Paragraph(
            f"Il valore è stimato con un <b>modello di flussi di cassa scontati</b> (DCF) simulato migliaia di volte facendo variare crescita, margini e "
            f"reinvestimenti intorno alle ipotesi centrali, scontati al costo medio del capitale (WACC) del <b>{_pc(val.get('wacc'), 1)}</b>. "
            f"Nel <b>{_pc(val.get('prob') or 0, 0)}</b> delle simulazioni il valore risulta superiore al prezzo attuale.", body))
    else:
        E.append(Paragraph("Per questo titolo non è stato possibile calcolare una valutazione fondamentale affidabile con i dati disponibili: "
                           "restano i riferimenti degli analisti e dei multipli dei concorrenti.", body))
    E.append(Spacer(1, 2))
    E.append(Paragraph(f"Costo del capitale proprio = tasso privo di rischio ({_pc(val['rf'], 2)}) + beta ({_it(val['beta'], 2)}) × premio per il rischio "
                       f"azionario ({_pc(ERP, 1)}) = <b>{_pc(val['coe'], 1)}</b>.", small))
    if val.get("scen"):
        E += sec("Tre scenari")
        rows = [[n_, f"{sym}{_it(v, 2)}", _pc(v / price - 1, 0, True) if price else "—", d_] for n_, v, d_ in val["scen"]]
        E.append(grid(["Scenario", "Valore", "Rispetto al prezzo", "Ipotesi"], rows, [24 * mm, 24 * mm, 26 * mm, CW - 74 * mm], right=[1, 2]))
        E.append(Paragraph("Gli scenari non hanno probabilità assegnate: indicano quanto il valore dipende dalle ipotesi.", tiny))
    E += sec("Confronto con i concorrenti")
    if peers.get("rows"):
        me = [name, ticker, _f(info.get("pe_trailing")), _f(info.get("price_to_book")), _f(info.get("ev_ebitda")), _f(m.get("roe")), _f(info.get("dividend_yield"))]
        fmt = lambda r: [r[0][:30], r[1], _it(r[2], 1), _it(r[3], 2), _it(r[4], 1), (_it(r[5], 1) + "%") if r[5] is not None else "—", _pc(r[6], 1)]
        rows = [fmt(me)] + [fmt(r) for r in peers["rows"]]
        rows[0] = [f"<b>{x}</b>" for x in rows[0]]
        E.append(grid(["Società", "Ticker", "P/E", "P/patrim.", "EV/EBITDA", "ROE", "Rend. div."], rows,
                      [52 * mm, 20 * mm] + [(CW - 72 * mm) / 5] * 5, align_right_from=2))
        if peers.get("pe_med"):
            E.append(Paragraph(f"P/E mediano dei concorrenti: {_it(peers['pe_med'], 1)}. Concorrenti scelti automaticamente per settore e dimensione.", tiny))
        if any(str(r[0]).endswith(" *") for r in peers["rows"]):
            E.append(Paragraph("* Dati non coerenti (bilancio e prezzo in valute diverse, oppure multipli che si contraddicono): mostrati ma esclusi dalla mediana.", tiny))
    else:
        E.append(Paragraph("Dati sui concorrenti non disponibili al momento della generazione.", small))
    E += sec("Il consenso degli analisti")
    tl, tm, th = (_f(info.get(x)) for x in ("target_low_price", "target_mean_price", "target_high_price"))
    rec = (info.get("recommendation") or "—").replace("_", " ")
    rec = RACC_IT.get(rec.lower(), rec)
    E.append(kvtable([("Prezzo obiettivo medio", f"{sym}{_it(tm, 2)}" if tm else "—"), ("Forchetta", f"{sym}{_it(tl, 0)} – {_it(th, 0)}" if tl and th else "—"),
                      ("Potenziale implicito", _pc(tm / price - 1, 1, True) if tm and price else "—"), ("Giudizio prevalente", f"{rec} · {info.get('number_of_analysts') or '—'} analisti"),
                      ("Utile per azione (ultimo anno)", _it(val.get("eps"), 2)), ("Utile per azione atteso", _it(val.get("feps"), 2))]))
    E.append(Paragraph("Il consenso è riportato come riferimento esterno e pesa poco nel giudizio NEXUS: gli analisti tendono a essere ottimisti.", tiny))
    E += [CondPageBreak(110 * mm), Spacer(1, 10)]

    # ══ BILANCIO ══
    E.append(Paragraph("Bilancio e qualità degli utili", h2))
    inc, bs = (S or {}).get("inc"), (S or {}).get("bs")
    rev = _row(inc, ["Total Revenue", "Operating Revenue"])
    ni = _row(inc, ["Net Income Common Stockholders", "Net Income"])
    nii = _row(inc, ["Net Interest Income"]) if k == "bank" else None
    if rev is not None and ni is not None:
        idx = sorted(set(rev.index) & set(ni.index))[-4:]
        yrs = [d_.year for d_ in idx]
        E.append(_bars(yrs, [float(rev[d_]) for d_ in idx], [float(ni[d_]) for d_ in idx], "Ricavi", "Utile netto", h=125, R=R, sym=sym))
        rows = []
        eqs = _row(bs, ["Common Stock Equity", "Stockholders Equity"])
        for d_ in idx:
            r_ = [str(d_.year), _big(float(rev[d_]), sym), _big(float(ni[d_]), sym), _pc(float(ni[d_]) / float(rev[d_]), 1) if rev[d_] else "—"]
            if k == "bank":
                r_.append(_big(float(nii[d_]), sym) if nii is not None and d_ in nii.index else "—")
            e_ = float(eqs[d_]) if eqs is not None and d_ in eqs.index else None
            r_.append(_pc(float(ni[d_]) / e_, 1) if e_ else "—")
            rows.append(r_)
        head = ["Esercizio", "Ricavi", "Utile netto", "Margine netto"] + (["Margine d'interesse"] if k == "bank" else []) + ["ROE"]
        E.append(grid(head, rows, [22 * mm] + [(CW - 22 * mm) / (len(head) - 1)] * (len(head) - 1)))
    else:
        E.append(Paragraph("Serie storiche di bilancio non disponibili.", small))
    E += sec("Indicatori chiave")
    if k == "bank":
        rows = [("ROE", (_it(_f(m.get("roe")), 1) + "%") if _f(m.get("roe")) is not None else "—"), ("Costo del capitale stimato", _pc(val["coe"], 1)),
                ("Prezzo/patrimonio", _it(val.get("ptbv"), 2) + "×" if val.get("ptbv") else "—"), ("P/patrimonio giustificato", _it(val.get("just"), 2) + "×" if val.get("just") else "—"),
                ("Rendimento div.", _pc(_f(info.get("dividend_yield")), 1)), ("Payout", _pc(_f(info.get("payout_ratio")), 0)),
                ("Crescita ricavi (a/a)", _pc(_f(info.get("revenue_growth")), 1, True)), ("Margine netto", (_it(_f(m.get("net_margin")), 1) + "%") if _f(m.get("net_margin")) is not None else "—")]
        E.append(kvtable(rows))
        E.append(Paragraph("Per le banche margine lordo, EBITDA, flusso di cassa libero e debito netto non hanno significato e non sono riportati. "
                           "Indicatori come CET1, costo del rischio e rapporto costi/ricavi vanno letti nelle relazioni trimestrali della banca: Yahoo Finance non li fornisce.", tiny))
    else:
        pct = lambda key: (_it(_f(m.get(key)), 1) + "%") if _f(m.get(key)) is not None else "—"
        rows = [("Crescita ricavi (a/a)", _pc(_f(info.get("revenue_growth")), 1, True)), ("Crescita ricavi 3 anni", _pc(_f(m.get("revenue_cagr_3y")), 1, True, already=True)),
                ("Margine lordo", pct("gross_margin")), ("Margine operativo", pct("operating_margin")), ("Margine netto", pct("net_margin")), ("Margine FCF", pct("fcf_margin")),
                ("ROIC", pct("roic")), ("ROE", pct("roe")),
                ("Debito netto / EBITDA", (_it(_f(m.get("net_debt_ebitda")), 2) + "×") if _f(m.get("net_debt_ebitda")) is not None else "—"),
                ("Copertura interessi", (_it(_f(m.get("interest_coverage")), 1) + "×") if _f(m.get("interest_coverage")) is not None else "—")]
        E.append(kvtable(rows))
    if eq and k == "corp":
        E += sec("Qualità degli utili")
        rows = [("Punteggio qualità NEXUS", f"{eq.get('score')}/100" if eq.get("score") is not None else "—"),
                ("Beneish M-score", _it(eq.get("m"), 2) if eq.get("m") is not None else "—"),
                ("Cassa operativa / utile (3 anni)", (_it(eq["cfo_ni"], 2) + "×") if eq.get("cfo_ni") is not None else "—"),
                ("Piotroski F-score", f"{int(_f(m.get('piotroski_f')))}/9" if _f(m.get("piotroski_f")) is not None else "—")]
        E.append(kvtable(rows))
    if cap:
        E += sec("Allocazione del capitale")
        rows = [("Rendimento per l'azionista", _pc(cap.get("sh_y"), 1) if cap.get("sh_y") is not None else "—"),
                ("Variazione azioni / anno", _pc(cap.get("sh_ch"), 1, True) if cap.get("sh_ch") is not None else "—")]
        if k == "corp":
            rows += [("Payout sul flusso di cassa libero", _pc(cap.get("payout_fcf"), 0) if cap.get("payout_fcf") is not None else "—"),
                     ("Investimenti / ammortamenti", (_it(cap["capex_da"], 2) + "×") if cap.get("capex_da") is not None else "—")]
        E.append(kvtable(rows))
    E += sec("Profilo della società")
    _d = (desc_it or info.get("description") or "—")
    if len(_d) > 1100:                                 # taglio all'ultima frase intera, non a metà parola
        _cut = _d[:1100]
        _d = _cut[:_cut.rfind(".") + 1] if "." in _cut[200:] else _cut.rsplit(" ", 1)[0] + "…"
    E.append(Paragraph(_d, small))
    E += [CondPageBreak(90 * mm), Spacer(1, 10)]

    # ══ RISCHIO E METODO ══
    E.append(Paragraph("Rischi", h2))
    c_ = np.array((px.get("closes") or [])[-260:], float)
    v95 = cv95 = None
    if len(c_) > 30:
        r_ = np.diff(c_) / c_[:-1]
        v95 = float(np.percentile(r_, 5)); cv95 = float(r_[r_ <= v95].mean())
    E.append(kvtable([("Volatilità annua", _pc(_f(px.get("volatility_252d")), 1, already=True)), ("Perdita massima dal picco (1 anno)", _pc(_f(px.get("max_drawdown_1y")), 1, already=True), RED),
                      ("VaR 95% a 1 giorno", _pc(v95, 2) if v95 is not None else "—", RED), ("CVaR 95% a 1 giorno", _pc(cv95, 2) if cv95 is not None else "—", RED),
                      ("Beta", _it(_f(info.get("beta")), 2)), ("Sharpe (1 anno)", _it(_f(px.get("sharpe_1y")), 2))]))
    E.append(Paragraph("VaR 95%: perdita giornaliera superata solo nel 5% dei giorni dell'ultimo anno. CVaR: perdita media in quel 5% di giorni peggiori.", tiny))
    E += sec("Rischi del settore")
    for t_ in SECTOR_RISKS.get(k if k in SECTOR_RISKS else (info.get("sector") or ""), ["Rischi specifici del settore da approfondire nella documentazione della società."]):
        E.append(Paragraph(f"▸ {t_}", st(8, INK, lead=11, sa=1)))
    E += sec("Come è costruito il giudizio")
    rules = [
        "Ogni regola, se soddisfatta, aggiunge un punto a favore o contro con un peso da 1 a 3. Punteggio = (pesi a favore − pesi contro) ÷ totale dei pesi.",
        "Peso 3: valore centrale stimato oltre il 15% sopra o sotto il prezzo; per le banche, ROE oltre 2 punti sopra il costo del capitale o sotto di esso.",
        "Peso 2: ROIC oltre il 12% o sotto il 6%; debito netto sotto 1 o sopra 3 volte l'EBITDA; copertura degli interessi sotto 3 volte; ricavi in crescita oltre l'8% o in calo; Beneish M-score sopra −1,78.",
        "Peso 1: potenziale degli analisti; P/E oltre il 20% sotto o il 25% sopra la mediana dei concorrenti; Piotroski 7 o più, 3 o meno; conversione degli utili in cassa; rendimento per l'azionista oltre il 4%; diluizione oltre il 2% l'anno; tendenza a 12 mesi; volatilità oltre il 40%; perdita dal picco oltre il 35%; beta oltre 1,4; per le banche dividendo e payout.",
        "Giudizio: favorevole con punteggio da +25 in su, sfavorevole da −25 in giù, equilibrato in mezzo; «da approfondire» se manca una valutazione fondamentale.",
    ]
    for t_ in rules:
        E.append(Paragraph(f"▸ {t_}", st(7.6, INK, lead=10.4, sa=1)))
    E += [PageBreak(), Paragraph("Appendice · metodo, formule e avvertenze", h2)]
    E += sec("Le formule usate in questa nota")
    try:
        from reportlab.platypus import Image as _Img
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as _plt

        def _fx(tex, size=11):
            with matplotlib.rc_context({"mathtext.fontset": "cm"}):
                fig = _plt.figure(figsize=(0.01, 0.01))
                fig.text(0, 0, f"${tex}$", fontsize=size, color=NAVY)
                b = io.BytesIO()
                fig.savefig(b, format="png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.03)
                _plt.close(fig)
            b.seek(0)
            from PIL import Image as _PI
            w_, h_ = _PI.open(io.BytesIO(b.getvalue())).size
            b.seek(0)
            k_ = min(1.0, (CW * 0.52) / (w_ * 72 / 300))
            return _Img(b, width=w_ * 72 / 300 * k_, height=h_ * 72 / 300 * k_)
        FX = [
            (r"k_e=r_f+\beta\,(ERP)", "Costo del capitale proprio (CAPM): rendimento privo di rischio più il premio per il rischio azionario, scalato per il beta."),
            (r"WACC=\frac{E}{E+D}k_e+\frac{D}{E+D}k_d(1-t)", "Costo medio del capitale: media pesata del costo di azionisti e debito, quest'ultimo al netto del vantaggio fiscale."),
            (r"FCFF=EBIT(1-t)-(\mathrm{Capex}-\mathrm{Amm.})-\Delta NWC", "Flusso di cassa libero per l'impresa: utile operativo dopo le tasse meno il reinvestimento netto."),
            (r"V_0=\sum_{t=1}^{10}\frac{FCFF_t}{(1+WACC)^t}+\frac{FCFF_{11}/(WACC-g)}{(1+WACC)^{10}}", "Valore dell'impresa: flussi dei prossimi 10 anni più il valore terminale (crescita perpetua g), scontati a oggi."),
            (r"\frac{P}{B}^{*}=\frac{ROE-g}{k_e-g}", "Prezzo sul patrimonio giustificato, usato per banche e assicurazioni al posto del DCF."),
            (r"ROIC=\frac{EBIT(1-t)}{\mathrm{Debito}+\mathrm{Patrimonio}-\mathrm{Cassa}}", "Rendimento del capitale investito: crea valore solo se supera il WACC."),
            (r"CVaR_{95\%}=\mathbb{E}\left[r\mid r\leq VaR_{95\%}\right]", "Perdita media nel 5% dei giorni peggiori: misura la profondità delle code, non solo il loro bordo."),
        ]
        rows = [[_fx(t_), Paragraph(d_, st(7.4, INK))] for t_, d_ in FX]
        ft = Table(rows, colWidths=[CW * 0.55, CW * 0.45])
        ft.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.3, HexColor(LINE)),
                                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        E.append(ft)
    except Exception:
        E.append(Paragraph("Formule non disponibili in questa versione.", small))
    E += sec("Fonti e limiti")
    E.append(Paragraph(
        "Prezzi, bilanci, multipli e consenso degli analisti provengono da Yahoo Finance e possono contenere ritardi, errori o dati mancanti. "
        "Il tasso privo di rischio è quello dei titoli di Stato a 10 anni nella valuta del bilancio; il premio per il rischio azionario è "
        f"{_pc(ERP, 1)}, in linea con le stime di Damodaran. Per le società di paesi con rischio sovrano più alto non è aggiunto un premio paese, "
        "il che può sovrastimare il valore. I modelli semplificano la realtà: il valore stimato è un ordine di grandezza, non un prezzo obiettivo.", small))
    doc.build(E)
    return buf.getvalue()


def prepare(ticker, data, scores=None):
    """Raccoglie DCF, bilanci, qualità degli utili, allocazione del capitale, concorrenti e traduzione, poi costruisce il PDF."""
    from modules.ticker_tools import cur_symbol
    info = data.get("info") or {}
    dcf = eq = cap = S = desc = None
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
    except Exception:
        pass
    try:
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
    try:
        from modules.profilo import traduci_it
        desc = traduci_it(info.get("description") or "")
    except Exception:
        pass
    peers = _peers(ticker, info)
    return build(ticker, data, scores=scores, dcf=dcf, eq=eq, cap=cap, S=S, peers=peers, desc_it=desc, sym=cur_symbol(info.get("currency")))
