"""
NEXUS Flow · NOTA DI RICERCA SETTIMANALE (PDF, stile nota di banca d'affari)
==============================================================================
Ogni venerdì sera l'avviso la genera da solo in data/note/; si può creare anche dalla pagina.
Pagina 1: sintesi, mercato e paura, termometro del rischio di calo, settori. Pagina 2: i titoli da guardare con la zona,
chi è entrato e uscito rispetto alla settimana prima, registro dei segnali, cosa è verificato e cosa no.
"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

import modules.nexus_flow as NF

NOTE_DIR = os.path.join(NF.ROOT, "data", "note")
STATE = os.path.join(NF.ROOT, "data", "nota_stato.json")


def gather():
    uni = NF._universe()
    px = NF._download(tuple(uni + list(NF.SECTORS) + ["^GSPC", "^VIX", "^VIX3M"]))
    states = {t: NF.stock_state(d) for t, d in px.items() if not t.startswith("^") and t in uni}
    ab = pd.concat({t: (S["c"] > S["c"].rolling(50).mean()).where(S["c"].rolling(50).mean().notna()) for t, S in states.items()}, axis=1)
    breadth = ab.mean(axis=1).where(ab.notna().sum(axis=1) >= 20)
    M = NF.market_state(px["^GSPC"], px["^VIX"]["Close"], px["^VIX3M"]["Close"] if "^VIX3M" in px else None, breadth)
    m = M.dropna(subset=["vix5"]).iloc[-1]
    mp = int(m["paura"])
    rows = []
    for t, S in states.items():
        s = S.iloc[-1]
        if bool(s["sano"]) and s["dd"] <= -1 and not pd.isna(s["trig_c"]):
            Z = NF.zone_levels(s["trig_c"], s["trig_sm"])
            sc = mp + int(s["stoc"] <= NF.TH["stoc"]) + int(s["dmin20"] <= NF.TH["dmin20"])
            rows.append(dict(t=t, calo=s["c"] / s["peak"] - 1, osc=s["dd"], punteggio=sc, fascia=NF.BANDS[NF.zone_band(s["c"], Z)][0], z50=Z[50], z80=Z[80], prezzo=s["c"]))
    try:
        cache = json.load(open(NF.SCORE_FILE))
        for r in rows:
            r["score"] = cache.get(r["t"], {}).get("s")
    except Exception:
        pass
    sect = []
    for etf, nm in NF.SECTORS.items():
        if etf in px:
            S = NF.stock_state(px[etf]); s = S.iloc[-1]
            sect.append((nm, s["c"] / s["peak"] - 1, s["dd"], bool(s["sano"]), float(S["c"].iloc[-1] / S["c"].iloc[-6] - 1)))
    therm = None
    try:
        import modules.nexus_flow_macro as MC
        mk, fred = MC.load_macro()
        F = MC.features(mk, fred)
        T = MC.thermometer(F, str(F.index[-1].date()))
        therm = (T["p_today"], T["base"], T["auc"])
    except Exception:
        pass
    reg = None
    rp = os.path.join(NF.ROOT, "data", "nexus_flow_registro.csv")
    if os.path.exists(rp):
        G = pd.read_csv(rp)
        G["data"] = pd.to_datetime(G["data"])
        reg = (len(G), int((G["data"] >= G["data"].max() - pd.Timedelta(days=7)).sum()), str(G["data"].min().date()))
    return dict(M=M, m=m, mp=mp, rows=rows, sect=sect, therm=therm, reg=reg, n=len(states))


def build_note(g=None):
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
    from reportlab.graphics.shapes import Drawing, Rect, PolyLine, String
    try:
        from modules.tearsheet import _fonts
        FN, FB, _ = _fonts()
    except Exception:
        FN, FB = "Helvetica", "Helvetica-Bold"
    g = g or gather()
    M, m, mp, rows = g["M"], g["m"], g["mp"], g["rows"]
    today = m.name
    os.makedirs(NOTE_DIR, exist_ok=True)
    path = os.path.join(NOTE_DIR, f"NEXUS_Flow_nota_{today:%Y-%m-%d}.pdf")
    try:
        prev = json.load(open(STATE))
    except Exception:
        prev = {}
    INK, MUT, ACC, LINE = HexColor("#0B1F3A"), HexColor("#64748B"), HexColor("#3B5BDB"), HexColor("#CBD5E1")
    H = ParagraphStyle("h", fontName=FB, fontSize=18, leading=22, textColor=INK)
    SUB = ParagraphStyle("s", fontName=FN, fontSize=9, textColor=MUT, spaceAfter=8)
    H2 = ParagraphStyle("h2", fontName=FB, fontSize=11.5, textColor=INK, spaceBefore=10, spaceAfter=5)
    B = ParagraphStyle("b", fontName=FN, fontSize=9.2, leading=13.2, textColor=HexColor("#131B2C"))
    SM = ParagraphStyle("sm", fontName=FN, fontSize=7.8, leading=10.5, textColor=MUT)
    spx = M["spx"].dropna()
    w = spx.iloc[-1] / spx.iloc[-6] - 1 if len(spx) > 6 else np.nan
    vix = float(m["vix"]); vix_w = float(M["vix"].dropna().iloc[-6]) if len(M["vix"].dropna()) > 6 else np.nan
    conds = [nm for nm, f in (("VIX su in 5 giorni", "f1"), ("VIX sopra la sua media", "f2"), ("S&P giù in 5 giorni", "f3"), ("VIX rovesciato", "f4"), ("ampiezza bassa", "f5")) if m[f]]
    names_now = sorted(r["t"] for r in rows)
    new_in = sorted(set(names_now) - set(prev.get("titoli", [])))
    out = sorted(set(prev.get("titoli", [])) - set(names_now))
    lab = ["calma", "lieve", "paura", "paura forte", "panico", "panico estremo"][mp]
    bullets = [f"<b>S&amp;P 500</b> {w:+.1%} nella settimana · <b>VIX</b> {vix:.1f} (era {vix_w:.1f}).",
               f"<b>Paura di mercato {mp}/5 ({lab})</b>" + (f": {', '.join(conds)}." if conds else ": nessuna condizione accesa."),
               f"<b>{len(rows)} titoli sani in ritracciamento</b> su {g['n']} dell'S&amp;P 500" + (f" · entrati {len(new_in)}, usciti {len(out)} rispetto alla nota precedente." if prev else ".")]
    if g["therm"]:
        p, base, auc = g["therm"]
        bullets.append(f"<b>Termometro del rischio di calo ≥ 10% entro 6 mesi: {p:.0%}</b> (media storica {base:.0%}, {p / base:.1f}× la media). "
                       f"Capacità di distinguere in verifica in avanti: AUC {auc:.2f}.")
    el = [Paragraph("NEXUS Flow · Nota settimanale", H),
          Paragraph(f"Settimana chiusa il {today:%d/%m/%Y} · S&amp;P 500, settori USA, titoli in ritracciamento · generata automaticamente", SUB)]
    box = Table([[Paragraph("<br/>".join("• " + b for b in bullets), B)]], colWidths=[523])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), HexColor("#F1F5F9")), ("BOX", (0, 0), (-1, -1), 0.6, LINE), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                             ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    el += [Paragraph("In sintesi", H2), box]
    # grafico vettoriale: S&P 500 un anno con fasce di paura
    s1 = M.dropna(subset=["spx"]).iloc[-252:]
    W_, Hh = 523, 170
    dr = Drawing(W_, Hh)
    lo, hi = s1["spx"].min() * 0.98, s1["spx"].max() * 1.01
    sx = lambda i: 34 + (W_ - 44) * i / max(1, len(s1) - 1)
    sy = lambda v: 14 + (Hh - 24) * (v - lo) / (hi - lo)
    for i, (d, r) in enumerate(s1.iterrows()):
        if r["paura"] >= 2:
            a_ = {2: "#FDE7C8", 3: "#FBD3A0", 4: "#F8B878", 5: "#F49D50"}.get(int(r["paura"]), "#FDE7C8")
            dr.add(Rect(sx(i) - 0.9, 14, 1.8, Hh - 24, fillColor=HexColor(a_), strokeColor=None))
    pts = [v for i, x in enumerate(s1["spx"].values) for v in (sx(i), sy(x))]
    dr.add(PolyLine(pts, strokeColor=INK, strokeWidth=1))
    for v in np.linspace(lo, hi, 4):
        dr.add(String(0, sy(v) - 3, f"{v:,.0f}".replace(",", "."), fontName=FN, fontSize=6.5, fillColor=MUT))
    el += [Paragraph("S&amp;P 500 nell'ultimo anno · in arancio i giorni di paura (più intenso = più paura)", H2), dr]
    if g["sect"]:
        data = [["Settore", "Settimana", "Calo dal massimo 3 mesi", "In oscillazioni", "Stato"]] + \
               [[n, f"{wk:+.1%}", f"{c:.1%}", f"{o:.2f}", ("ritracciamento" if o <= -1 else "normale") + ("" if s else " · non sano")] for n, c, o, s, wk in sorted(g["sect"], key=lambda z: z[2])]
        t = Table(data, colWidths=[140, 70, 125, 85, 103])
        t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), FN), ("FONTNAME", (0, 0), (-1, 0), FB), ("FONTSIZE", (0, 0), (-1, -1), 8.3),
                               ("LINEBELOW", (0, 0), (-1, 0), 0.6, LINE), ("ALIGN", (1, 0), (3, -1), "RIGHT"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#FFFFFF"), HexColor("#F8FAFC")])]))
        el += [Paragraph("Settori USA", H2), t]
    el.append(PageBreak())
    el.append(Paragraph("I titoli da guardare · sani, in ritracciamento, ordinati per punteggio di paura e profondità", H2))
    top = sorted(rows, key=lambda r: (-r["punteggio"], r["osc"]))[:14]
    if top:
        data = [["Titolo", "Prezzo", "Calo 3 mesi", "Osc.", "Punteggio", "Posizione nella zona", "Mediana", "80%", "Score NEXUS"]]
        for r in top:
            sc = r.get("score")
            data.append([r["t"] + (" •" if r["t"] in new_in else ""), f"{r['prezzo']:.2f}", f"{r['calo']:.1%}", f"{r['osc']:.2f}", f"{r['punteggio']}/7",
                         r["fascia"].split(" (")[0], f"{r['z50']:.2f}", f"{r['z80']:.2f}", f"{sc:.0f}" if isinstance(sc, (int, float)) and not np.isnan(sc) else "—"])
        t = Table(data, colWidths=[52, 50, 56, 36, 50, 112, 52, 52, 63])
        t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), FN), ("FONTNAME", (0, 0), (-1, 0), FB), ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                               ("LINEBELOW", (0, 0), (-1, 0), 0.6, LINE), ("ALIGN", (1, 0), (4, -1), "RIGHT"), ("ALIGN", (6, 0), (-1, -1), "RIGHT"),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#FFFFFF"), HexColor("#F8FAFC")])]))
        el += [t, Paragraph("• = entrato in ritracciamento rispetto alla nota precedente. Score NEXUS presente solo se calcolato in giornata dalla pagina.", SM)]
    if prev:
        el.append(Paragraph("Cambiamenti rispetto alla nota precedente", H2))
        el.append(Paragraph(f"<b>Entrati ({len(new_in)}):</b> {', '.join(new_in[:40]) or '—'}<br/><b>Usciti ({len(out)}):</b> {', '.join(out[:40]) or '—'}", B))
    if g["reg"]:
        n, nw, since = g["reg"]
        el.append(Paragraph("Registro dei segnali (prova in avanti)", H2))
        el.append(Paragraph(f"{n} segnali registrati dal {since}, di cui {nw} nell'ultima settimana, ognuno con lo score NEXUS del giorno: "
                            f"servono per misurare senza senno di poi se le fasce di score fanno differenza.", B))
    el.append(Paragraph("Cosa è verificato e cosa no", H2))
    el.append(Paragraph("<b>Verificato su dati mai visti:</b> la zona del minimo è calibrata (su oltre 20.000 ritracciamenti il minimo è caduto nelle fasce attese); "
                        "il cono degli analoghi ha fasce calibrate; comprare titoli sani quando il mercato ha paura ha reso un po' di più in assoluto. "
                        "<b>Non verificato:</b> nessun segnale (assorbimenti, paura, analoghi) aggiunge rendimento dopo aver tolto il mercato e i fattori di Fama-French, "
                        "e nessuno supera la correzione per i circa 4.000 tentativi della ricerca. Le zone servono a dimensionare il rischio, non a prevedere la direzione.", B))
    el.append(Spacer(1, 8))
    el.append(Paragraph("Documento informativo generato automaticamente da NEXUS; non è una raccomandazione d'investimento.", SM))
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=34, bottomMargin=34, title="NEXUS Flow · Nota settimanale")
    doc.build(el)
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump({"data": f"{today:%Y-%m-%d}", "titoli": names_now}, open(STATE, "w"))
    return path


def list_notes():
    if not os.path.isdir(NOTE_DIR):
        return []
    return sorted([f for f in os.listdir(NOTE_DIR) if f.endswith(".pdf")], reverse=True)
