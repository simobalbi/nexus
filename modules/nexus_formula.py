"""NEXUS · carta della formula.
Sotto ogni grafico: davanti la formula (tipografia matematica, resa in SVG sul posto, niente internet),
cliccando la carta si gira e dietro c'è la spiegazione, che scorre dentro la carta se è lunga."""
import html
import io
import re
from functools import lru_cache

INK = "#DCE3EE"
SOFT = "#8A96AB"
BG = "#070B14"
BLUE = "99,132,255"


@lru_cache(maxsize=512)
def tex_svg(tex, size=17, color=INK):
    """Formula LaTeX → SVG con matplotlib (font Computer Modern, come nei paper)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with matplotlib.rc_context({"mathtext.fontset": "cm", "svg.fonttype": "path"}):
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${tex}$", fontsize=size, color=color)
        buf = io.StringIO()
        fig.savefig(buf, format="svg", transparent=True, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    s = buf.getvalue()
    s = s[s.find("<svg"):]
    return re.sub(r'(width|height)="([\d.]+)pt"', lambda m: f'{m.group(1)}="{float(m.group(2)) * 1.333:.1f}px"', s, count=2)


def _inline_math(text, size=10):
    """Nel testo della spiegazione, $...$ diventa formula piccola in linea."""
    text = text.replace("\\$", "\u0001")           # \$ = simbolo del dollaro, non formula
    out, last = [], 0
    for m in re.finditer(r"\$(.+?)\$", text):
        out.append(html.escape(text[last:m.start()]).replace("\n\n", "</p><p>").replace("**", ""))
        out.append(f'<span class="im">{tex_svg(m.group(1), size, INK)}</span>')
        last = m.end()
    out.append(html.escape(text[last:]).replace("\n\n", "</p><p>"))
    t = "".join(out).replace("\u0001", "$")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)


def card_html(tex, params="", spiegazione="", titolo="", height=150, size=19):
    front = tex_svg(tex, size)
    par = _inline_math(params, 8.5) if params else ""
    back = _inline_math(spiegazione) if spiegazione else "Nessuna spiegazione."
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:transparent;font-family:-apple-system,'Inter','Helvetica Neue',sans-serif;}}
.wrap{{perspective:1400px;height:{height}px;cursor:pointer;-webkit-user-select:none;user-select:none}}
.card{{position:relative;width:100%;height:100%;transition:transform .75s cubic-bezier(.2,.7,.15,1);transform-style:preserve-3d}}
.wrap.on .card{{transform:rotateY(180deg)}}
.face{{position:absolute;inset:0;backface-visibility:hidden;-webkit-backface-visibility:hidden;border-radius:10px;
      border:1px solid rgba({BLUE},.10);background:linear-gradient(180deg,rgba(13,19,34,.65),rgba(7,11,20,.65));box-sizing:border-box}}
.front{{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px}}
.front .p{{color:{SOFT};font-size:11.5px;letter-spacing:.2px}}
.front .p svg{{vertical-align:middle}}
.hint{{position:absolute;right:12px;bottom:8px;color:rgba({BLUE},.55);font-size:10.5px;letter-spacing:1.2px;text-transform:uppercase;transition:color .3s}}
.wrap:hover .hint{{color:rgba({BLUE},.95)}}
.back{{transform:rotateY(180deg);display:flex;flex-direction:column;color:{INK};font-size:13px;line-height:1.55}}
.sc{{flex:1;overflow-y:auto;padding:14px 18px 4px 18px;-webkit-mask-image:linear-gradient(180deg,#000 85%,transparent);mask-image:linear-gradient(180deg,#000 85%,transparent)}}
.ft{{height:24px;flex:none;position:relative}}
.back h4{{margin:0 0 6px 0;font-weight:500;font-size:10.5px;letter-spacing:1.6px;text-transform:uppercase;color:rgba({BLUE},.9)}}
.back p{{margin:0 0 8px 0}} .back b{{font-weight:600;color:#fff}}
.im svg{{vertical-align:middle;margin:0 1px}}
.sc::-webkit-scrollbar{{width:5px}} .sc::-webkit-scrollbar-thumb{{background:rgba({BLUE},.35);border-radius:3px}}
.sc{{scrollbar-width:thin;scrollbar-color:rgba({BLUE},.35) transparent}}
</style></head><body>
<div class="wrap" onclick="this.classList.toggle('on')"><div class="card">
 <div class="face front">{front}{f'<div class="p">{par}</div>' if par else ''}<div class="hint">↻ spiegazione</div></div>
 <div class="face back"><div class="sc"><h4>{html.escape(titolo or 'Come si legge')}</h4><p>{back}</p></div><div class="ft"><div class="hint">↺ formula</div></div></div>
</div></div></body></html>"""


def formula_card(tex, params="", spiegazione="", titolo="", height=150, size=19):
    import streamlit.components.v1 as components
    components.html(card_html(tex, params, spiegazione, titolo, height, size), height=height + 4)


# ════════════════════════ carte metrica e glossario ════════════════════════
FORMULE = {
    "pe_trailing": r"P/E=\frac{\mathrm{Prezzo}}{EPS_{\,12m\ passati}}",
    "pe_forward": r"P/E_{fwd}=\frac{\mathrm{Prezzo}}{EPS_{\,12m\ stimati}}",
    "peg_ratio": r"PEG=\frac{P/E}{g_{EPS}\times100}",
    "ev_ebitda": r"\frac{EV}{EBITDA},\quad EV=\mathrm{Cap}+\mathrm{Debito}-\mathrm{Cassa}",
    "ev_sales": r"\frac{EV}{\mathrm{Ricavi}}",
    "price_to_book": r"P/B=\frac{\mathrm{Cap}}{\mathrm{Patrimonio\ netto}}",
    "p_fcf": r"P/FCF=\frac{\mathrm{Cap}}{FCF}",
    "earnings_yield": r"E/P=\frac{EPS}{\mathrm{Prezzo}}",
    "fcf_yield": r"\frac{FCF}{\mathrm{Cap}}",
    "shareholder_yield": r"\frac{\mathrm{Dividendi}+\mathrm{Riacquisti\ netti}}{\mathrm{Cap}}",
    "graham_number": r"\sqrt{22.5\cdot EPS\cdot BVPS}",
    "roic": r"ROIC=\frac{EBIT\,(1-t)}{\mathrm{Debito}+\mathrm{Patrimonio}-\mathrm{Cassa}}",
    "roe": r"ROE=\frac{\mathrm{Utile\ netto}}{\mathrm{Patrimonio\ netto}}",
    "roa": r"ROA=\frac{\mathrm{Utile\ netto}}{\mathrm{Totale\ attivo}}",
    "debt_to_equity": r"\frac{\mathrm{Debito}}{\mathrm{Patrimonio\ netto}}",
    "interest_coverage": r"\frac{EBIT}{\mathrm{Interessi\ passivi}}",
    "current_ratio": r"\frac{\mathrm{Attivo\ corrente}}{\mathrm{Passivo\ corrente}}",
    "fcf_margin": r"\frac{FCF}{\mathrm{Ricavi}},\quad FCF=\mathrm{Cassa\ operativa}-\mathrm{Capex}",
    "gross_margin": r"\frac{\mathrm{Ricavi}-\mathrm{Costo\ del\ venduto}}{\mathrm{Ricavi}}",
    "operating_margin": r"\frac{EBIT}{\mathrm{Ricavi}}",
    "net_margin": r"\frac{\mathrm{Utile\ netto}}{\mathrm{Ricavi}}",
    "ebitda_margin": r"\frac{EBITDA}{\mathrm{Ricavi}}",
    "asset_turnover": r"\frac{\mathrm{Ricavi}}{\mathrm{Totale\ attivo}}",
    "altman_z": r"Z=1.2A+1.4B+3.3C+0.6D+1.0E",
    "piotroski_f": r"F=\sum_{i=1}^{9}\mathbf{1}[\mathrm{criterio}_i]",
    "rule_of_40": r"g_{\mathrm{ricavi}}\,\%+\mathrm{margine\ FCF}\,\%\geq40",
    "return_12_1m": r"\frac{P_{t-21}}{P_{t-252}}-1",
    "volatility_252d": r"\sigma_{anno}=\sigma_{giorno}\sqrt{252}",
    "beta": r"\beta=\frac{\mathrm{Cov}(r,r_m)}{\mathrm{Var}(r_m)}",
    "max_drawdown_1y": r"\min_t\left(\frac{P_t}{\max_{s\leq t}P_s}-1\right)",
    "sharpe_1y": r"\frac{r-r_f}{\sigma}",
    "sortino": r"\frac{r-r_f}{\sigma_{\downarrow}}",
    "net_debt_ebitda": r"\frac{\mathrm{Debito}-\mathrm{Cassa}}{EBITDA}",
    "revenue_cagr_3y": r"\left(\frac{R_t}{R_{t-3}}\right)^{1/3}-1",
    "var_1d": r"\Pr(r\leq VaR_\alpha)=\alpha",
    "cvar": r"CVaR_\alpha=\mathbb{E}[\,r\mid r\leq VaR_\alpha]",
    "ann_ret": r"\left(\frac{V_T}{V_0}\right)^{1/anni}-1",
    "ann_vol": r"\sigma_{giorno}\sqrt{252}",
    "sharpe_port": r"\frac{r_p-r_f}{\sigma_p}",
    "sortino_port": r"\frac{r_p-r_f}{\sigma_{p\downarrow}}",
    "calmar_port": r"\frac{r_p}{|MDD|}",
    "alpha_port": r"\alpha=r_p-\left[r_f+\beta\,(r_m-r_f)\right]",
    "beta_port": r"\beta_p=\frac{\mathrm{Cov}(r_p,r_m)}{\mathrm{Var}(r_m)}",
    "info_ratio_port": r"IR=\frac{r_p-r_b}{\sigma(r_p-r_b)}",
    "tracking_error": r"TE=\sigma(r_p-r_b)\sqrt{252}",
    "hhi_port": r"HHI=\sum_i w_i^2",
    "omega_port": r"\Omega=\frac{\sum\max(r,0)}{\sum\max(-r,0)}",
    "up_capture": r"\frac{\bar r_p\ |\ r_m>0}{\bar r_m\ |\ r_m>0}",
    "down_capture": r"\frac{\bar r_p\ |\ r_m<0}{\bar r_m\ |\ r_m<0}",
    "skew_port": r"\mathbb{E}\left[\left(\frac{r-\mu}{\sigma}\right)^3\right]",
    "kurt_port": r"\mathbb{E}\left[\left(\frac{r-\mu}{\sigma}\right)^4\right]-3",
    "risk_contrib": r"RC_i=w_i\,\frac{(\Sigma w)_i}{\sigma_p}",
    "efficient_frontier": r"\min_w\ w^{\top}\Sigma w\ \ \mathrm{con}\ \ w^{\top}\mu=\mu^*",
}


def _md_html(t):
    """Testo dei tooltip (markdown semplice) → HTML. Niente formule qui: i $ restano simboli di valuta."""
    t = html.escape(t.strip())
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", t)
    out, ul, tb = [], False, []
    lines = t.split("\n") + [""]
    for line in lines:
        s = line.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                tb.append(cells)
            continue
        if tb:
            head, body = tb[0], tb[1:]
            out.append("<table class='tb'><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body) + "</table>")
            tb = []
        if s in ("---", "***"):
            continue
        if s.startswith("#"):
            out.append(f"<p><b>{s.lstrip('#').strip()}</b></p>")
            continue
        if re.match(r"^\d+\.\s", s):
            s = "<span class='num'>" + s.split(".", 1)[0] + ".</span>" + s.split(".", 1)[1]
        if s.startswith(("- ", "• ")):
            if not ul:
                out.append("<ul>"); ul = True
            out.append(f"<li>{s[2:]}</li>")
            continue
        if ul:
            out.append("</ul>"); ul = False
        out.append(f"<p>{s}</p>" if s else "")
    if ul:
        out.append("</ul>")
    return "".join(out)


def _split_title(tip):
    m = re.match(r"\s*\*\*(.+?)\*\*\s*\n", tip or "")
    return (m.group(1), tip[m.end():]) if m else (None, tip or "")


_BASE_CSS = f"""
html,body{{margin:0;background:transparent;font-family:-apple-system,'Inter','Helvetica Neue',sans-serif;}}
.wrap{{perspective:1400px;height:100%;cursor:pointer;-webkit-user-select:none;user-select:none}}
.card{{position:relative;width:100%;height:100%;transition:transform .7s cubic-bezier(.2,.7,.15,1);transform-style:preserve-3d}}
.wrap.on .card{{transform:rotateY(180deg)}}
.face{{position:absolute;inset:0;backface-visibility:hidden;-webkit-backface-visibility:hidden;border-radius:10px;box-sizing:border-box;
      border:1px solid rgba({BLUE},.10);background:linear-gradient(180deg,rgba(13,19,34,.65),rgba(7,11,20,.65))}}
.wrap:hover .face{{border-color:rgba({BLUE},.24)}}
.front{{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:5px;padding:8px 12px;text-align:center}}
.lab{{font-size:10.5px;letter-spacing:1.6px;text-transform:uppercase;color:#56627A;font-weight:500}}
.val{{font-family:'JetBrains Mono','SF Mono',Menlo,monospace;font-size:21px;color:{INK};font-weight:400}}
.sub{{font-size:11px;color:{SOFT}}}
.hint{{position:absolute;right:10px;bottom:6px;color:rgba({BLUE},.5);font-size:10px;letter-spacing:1.2px;text-transform:uppercase}}
.wrap:hover .hint{{color:rgba({BLUE},.95)}}
.back{{transform:rotateY(180deg);display:flex;flex-direction:column;color:{INK};font-size:12.5px;line-height:1.55}}
.sc{{flex:1;overflow-y:auto;padding:12px 16px 4px 16px;-webkit-mask-image:linear-gradient(180deg,#000 88%,transparent);mask-image:linear-gradient(180deg,#000 88%,transparent)}}
.sc h4{{margin:0 0 6px 0;font-weight:500;font-size:10.5px;letter-spacing:1.6px;text-transform:uppercase;color:rgba({BLUE},.95)}}
.sc p{{margin:0 0 7px 0}} .sc ul{{margin:0 0 7px 0;padding-left:16px}} .sc li{{margin:0 0 3px 0}} .sc b{{color:#fff;font-weight:600}}
.fx{{text-align:center;margin:4px 0 10px 0}} .fx svg{{max-width:100%;height:auto}}
.ft{{height:20px;flex:none;position:relative}}
.sc::-webkit-scrollbar{{width:5px}} .sc::-webkit-scrollbar-thumb{{background:rgba({BLUE},.35);border-radius:3px}}
.sc{{scrollbar-width:thin;scrollbar-color:rgba({BLUE},.35) transparent}}
.key{{border-color:rgba({BLUE},.45)!important}}
.tb{{border-collapse:collapse;margin:4px 0 9px;font-size:11.5px;width:100%}} .tb th{{text-align:left;color:#56627A;font-weight:500;border-bottom:1px solid rgba({BLUE},.2);padding:3px 6px}} .tb td{{padding:3px 6px;border-bottom:1px solid rgba(140,160,210,.07)}}
.num{{color:rgba({BLUE},.9);margin-right:4px}}
"""


def flip_html(front_inner, back_title, back_html, tex=None, key=False, has_back=True):
    fx = f"<div class='fx'>{tex_svg(tex, 12.5)}</div>" if tex else ""
    click = "onclick=\"this.classList.toggle('on')\" style='height:100vh'" if has_back else "style='height:100vh;cursor:default'"
    hint = "<div class='hint'>↻</div>" if has_back else ""
    return (f"<!doctype html><html><head><meta charset='utf-8'><style>{_BASE_CSS}</style></head><body style='height:100%'>"
            f"<div class='wrap' {click}><div class='card'>"
            f"<div class='face front{' key' if key else ''}'>{front_inner}{hint}</div>"
            f"<div class='face back'><div class='sc'><h4>{html.escape(back_title or '')}</h4>{fx}{back_html}</div>"
            f"<div class='ft'><div class='hint'>↺</div></div></div></div></div></body></html>")


def metric_card(label, value, sub="", tip="", key_name=None, key_metric=False, height=150, tex=None):
    import streamlit.components.v1 as components
    if not tip and not key_name:
        try:
            from modules.spiegazioni_extra import EXTRA
            tex, tip = EXTRA.get(str(label), (None, ""))
        except Exception:
            pass
    title, body = _split_title(tip)
    tex = tex or (FORMULE.get(key_name) if key_name else None)
    front = (f"<div class='lab'>{html.escape(str(label))}</div><div class='val'>{html.escape(str(value))}</div>"
             + (f"<div class='sub'>{sub}</div>" if sub else ""))
    has = bool(tip) or bool(tex)
    components.html(flip_html(front, title or label, _md_html(body) if body else "", tex, key_metric, has), height=height)


def glossary_cards(items, tooltips, cols=3, height=190):
    """Glossario fatto di carte: davanti nome e formula, dietro la spiegazione completa che scorre."""
    import streamlit as st
    import streamlit.components.v1 as components
    items = [(n, k) for n, k in items if tooltips.get(k)]
    for i in range(0, len(items), cols):
        cc = st.columns(cols)
        for c, (name, k) in zip(cc, items[i:i + cols]):
            title, body = _split_title(tooltips[k])
            tex = FORMULE.get(k)
            front = (f"<div class='lab' style='font-size:11.5px;color:#B8C2D3'>{html.escape(name)}</div>"
                     + (f"<div class='fx' style='margin:8px 0 0'>{tex_svg(tex, 13)}</div>" if tex else ""))
            with c:
                components.html(flip_html(front, title or name, _md_html(body)), height=height)


def guide_cards(items, title="Guida a questa scheda", cols=4, height=210, open_=False):
    """Le spiegazioni della scheda come carte girevoli, raccolte in un riquadro richiudibile in cima."""
    import streamlit as st
    import streamlit.components.v1 as components
    items = [(h, b) for h, b in items if b]
    if not items:
        return
    with st.expander(f"📖 {title} · {len(items)} carte da girare", expanded=open_):
        for i in range(0, len(items), cols):
            cc = st.columns(cols)
            for c, (head, body) in zip(cc, items[i:i + cols]):
                front = (f"<div class='lab' style='font-size:11px;color:#B8C2D3;line-height:1.5;letter-spacing:1.2px'>{html.escape(head)}</div>")
                with c:
                    components.html(flip_html(front, head, _md_html(body)), height=height)
