"""
NEXUS — stile "quant" unico per tutta l'app.
install(): ogni grafico Plotly viene rifinito prima di essere mostrato (sfondo, assi sottili, griglia quasi invisibile,
           un'unica famiglia di blu, titoli e legende senza sovrapposizioni).
css():     stile globale dell'interfaccia (caratteri, schede, tabelle, schede a tendina, pulsanti).
Palette:   blu su blu notte; ambra solo per attenzione, arancio solo per gli assorbimenti. Niente verde, niente rosso.
"""

import streamlit as st

# ── palette ─────────────────────────────────────────────────────
BG = "#05080F"
PANEL = "#0A0F1A"
INK = "#DCE3EE"          # testo principale
SOFT = "#8A96AB"         # testo secondario
FAINT = "#56627A"        # etichette
BLUE = "#6384FF"         # colore guida
BLUE_RGB = "99,132,255"
BLUE_LIGHT = "#A9BCFF"
SLATE = "#8C96A8"        # negativo
AMBER = "#E3A857"        # attenzione
ORANGE = "#FF9F43"       # assorbimenti
GRID = "rgba(140,160,210,0.07)"
AXIS = "rgba(140,160,210,0.16)"
FONT = "Inter, -apple-system, 'Helvetica Neue', sans-serif"
MATH = "'STIX Two Text', 'Latin Modern Roman', Georgia, serif"
MONO = "'JetBrains Mono', 'SF Mono', Menlo, monospace"
COLORWAY = [BLUE, BLUE_LIGHT, "#C5D2FF", AMBER, SLATE, "#4C6FE0", "#E5E9F0", ORANGE]
OLD_BG = {"#080C18", "#0E1525", "#0B1120", "#111827", "#0F172A", "#0A0E1A", "#05080F", "#070B14", "#0A0F1A", "#0B101C",
          "#0D1320", "#0B1222", "#0A1120", "#131B2C", "rgba(0,0,0,0)", "rgba(0, 0, 0, 0)", "#0B1220"}

TITLE_COLOR = INK
LEGEND_COLOR = "#B8C2D3"


def _quant(fig):
    """Stile comune: stessi caratteri, stessi assi, griglia appena accennata, sfondo trasparente sul fondo della pagina."""
    lay = fig.layout
    upd = dict(font_family=FONT, colorway=COLORWAY,
               hoverlabel=dict(bgcolor="#0B1222", bordercolor=f"rgba({BLUE_RGB},0.35)", font=dict(family=FONT, color=INK, size=12)))
    if lay.font.color is None or str(lay.font.color).upper() in ("#94A3B8", "#64748B", "#475569"):
        upd["font_color"] = SOFT
    for k in ("paper_bgcolor", "plot_bgcolor"):
        v = getattr(lay, k)
        if v is None or str(v).upper() in {c.upper() for c in OLD_BG}:
            upd[k] = "rgba(0,0,0,0)"
    if lay.legend is not None and lay.legend.bgcolor in (None, "rgba(0,0,0,0)"):
        upd["legend_bgcolor"] = "rgba(0,0,0,0)"
        upd["legend_borderwidth"] = 0
    if not (lay.title and lay.title.text):
        upd["title_text"] = ""           # niente scritta 'undefined' quando il titolo manca
    fig.update_layout(**upd)
    ax = dict(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS, tickcolor=AXIS, griddash="solid")
    fig.update_xaxes(**ax, tickfont_color=SOFT, title_font_color=SOFT, title_font_size=11)
    fig.update_yaxes(**ax, tickfont_color=SOFT, title_font_color=SOFT, title_font_size=11)
    # grafici 3D: fondo pulito, assi sottili, niente pareti grigie
    for sc in [k for k in lay if str(k).startswith("scene")]:
        s3 = dict(showbackground=False, gridcolor="rgba(140,160,210,0.06)", zerolinecolor=AXIS, linecolor=AXIS,
                  tickfont=dict(color=SOFT, size=10), title=dict(font=dict(color=SOFT, family=MATH, size=13)))
        fig.update_layout(**{sc: dict(xaxis=s3, yaxis=s3, zaxis=s3, bgcolor="rgba(0,0,0,0)")})
    # tracce: barre senza bordi, linee leggermente più sottili
    for tr in fig.data:
        try:
            if tr.type == "bar" and tr.marker.line.width is None:
                tr.marker.line.width = 0
            if tr.type == "scatter" and tr.line is not None and tr.line.width is not None and tr.line.width > 2.6:
                tr.line.width = 2.2
        except Exception:
            pass
    return fig


def polish(fig):
    lay = fig.layout
    title = lay.title.text if lay.title is not None else None
    upd = {}
    if title:
        import re as _re
        clean = _re.sub(r"</?b>", "", title)
        if clean != title:
            upd["title_text"] = clean
        if lay.title.x is None:
            upd.update(title_x=0.01, title_xanchor="left")
        upd["title_font_color"] = TITLE_COLOR
        upd["title_font_family"] = FONT
        upd["title_font_weight"] = 500
        if lay.title.font.size is None or lay.title.font.size > 15:
            upd["title_font_size"] = 13.5
        mt = lay.margin.t
        if mt is None or mt < 56:
            upd["margin_t"] = 56
    # legenda sopra il grafico + titolo = sovrapposizione → la spostiamo sotto
    leg = lay.legend
    named = [tr for tr in fig.data if getattr(tr, "showlegend", None) is not False and getattr(tr, "name", None)]
    if title and leg is not None and leg.y is not None and leg.y >= 0.98 and len(named) > 1 and lay.showlegend is not False:
        upd.update(legend_orientation="h", legend_yanchor="top", legend_y=-0.12, legend_xanchor="left", legend_x=0)
        mb = lay.margin.b
        if mb is None or mb < 64:
            upd["margin_b"] = 64
    if leg is not None:
        upd["legend_font_color"] = LEGEND_COLOR
    if upd:
        fig.update_layout(**upd)
    # pulsanti in alto a sinistra sopra al titolo → a destra
    if title and lay.updatemenus:
        menus = []
        moved = False
        for m in lay.updatemenus:
            if (m.x is None or m.x <= 0.35) and (m.y is None or m.y >= 0.98):
                m = m.update(x=1.0, xanchor="right")
                moved = True
            menus.append(m)
        if moved:
            fig.update_layout(updatemenus=menus)
            if (lay.margin.t or 0) < 70:
                fig.update_layout(margin_t=70)
    return _quant(fig)


def install():
    if getattr(st.plotly_chart, "_nexus_polished", False):
        return
    original = st.plotly_chart

    def plotly_chart(figure_or_data, *args, **kwargs):
        try:
            if hasattr(figure_or_data, "layout") and hasattr(figure_or_data, "update_layout"):
                polish(figure_or_data)
        except Exception:
            pass
        kwargs.setdefault("config", {})
        if isinstance(kwargs["config"], dict):
            kwargs["config"].setdefault("displaylogo", False)
        return original(figure_or_data, *args, **kwargs)

    plotly_chart._nexus_polished = True
    st.plotly_chart = plotly_chart


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=STIX+Two+Text:ital,wght@0,400;0,500;1,400&family=JetBrains+Mono:wght@400;500&display=swap');
:root {{ --bg:{BG}; --bg2:{PANEL}; --bg3:#0D1320; --bg4:#111A2C; --border:#162038; --border2:#1E2A46;
        --accent:{BLUE}; --accent2:{BLUE_LIGHT}; --green:{BLUE}; --green2:#5E80F0; --red:{SLATE}; --yellow:{AMBER};
        --text:{INK}; --text2:{SOFT}; --text3:{FAINT}; --glow:rgba({BLUE_RGB},0.10); }}
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
  background:{BG} !important; color:{INK} !important; font-family:{FONT} !important;
  -webkit-font-smoothing:antialiased; font-feature-settings:"tnum" 1, "cv11" 1; }}
[data-testid="stAppViewContainer"] {{
  background: radial-gradient(1200px 600px at 70% -10%, rgba({BLUE_RGB},0.06), transparent 60%), {BG} !important; }}
[data-testid="stSidebar"] {{ background:#04070D !important; border-right:1px solid rgba({BLUE_RGB},0.08) !important; }}
[data-testid="stSidebar"]::after {{ display:none !important; }}
[data-testid="stSidebar"] > div {{ border-right:none !important; }}
[data-testid="stAlert"], [data-testid="stNotification"] {{ background:rgba({BLUE_RGB},0.06) !important; border:1px solid rgba({BLUE_RGB},0.14) !important; color:#C3CBDA !important; border-radius:10px !important; }}
[data-testid="stAlert"] * {{ color:#C3CBDA !important; }}
h1, h2, h3, h4 {{ font-family:{FONT} !important; font-weight:500 !important; letter-spacing:-0.01em; color:{INK} !important; }}
h1 {{ font-weight:400 !important; letter-spacing:-0.02em; }}
p, li, label, .stMarkdown {{ color:#C3CBDA; }}
code, .metric-value, .data-table td {{ font-family:{MONO} !important; }}
/* schede */
.nexus-card, .metric-box, .pillar-pill, .ticker-hero {{
  background:linear-gradient(180deg, rgba(13,19,34,0.55), rgba(7,11,20,0.55)) !important;
  border:1px solid rgba({BLUE_RGB},0.09) !important; border-radius:10px !important; box-shadow:none !important; }}
.nexus-card:hover, .metric-box:hover, .pillar-pill:hover {{ border-color:rgba({BLUE_RGB},0.22) !important; transform:none !important; }}
.metric-box::before, .ticker-hero::before {{ display:none !important; }}
.metric-label {{ color:{FAINT} !important; font-size:0.64rem !important; letter-spacing:1.6px !important; font-weight:500 !important; }}
.metric-value {{ font-weight:400 !important; font-size:1.2rem !important; color:{INK} !important; }}
/* avvisi: ambra per attenzione, blu per i punti di forza */
.red-flag, .flag-red {{ background:rgba(227,168,87,0.05) !important; border:1px solid rgba(227,168,87,0.16) !important; border-left:2px solid {AMBER} !important; }}
.green-flag, .flag-green {{ background:rgba({BLUE_RGB},0.05) !important; border:1px solid rgba({BLUE_RGB},0.14) !important; border-left:2px solid {BLUE} !important; }}
/* tabelle */
.data-table th {{ background:transparent !important; color:{FAINT} !important; font-weight:500 !important; letter-spacing:1.2px !important;
  border-bottom:1px solid rgba({BLUE_RGB},0.14) !important; }}
.data-table td {{ border-bottom:1px solid rgba(140,160,210,0.06) !important; color:{INK} !important; }}
.data-table tr:hover td {{ background:rgba({BLUE_RGB},0.04) !important; }}
[data-testid="stDataFrame"] {{ border:1px solid rgba({BLUE_RGB},0.08); border-radius:8px; }}
/* schede a tendina */
.stTabs [data-baseweb="tab-list"] {{ background:transparent !important; border-bottom:1px solid rgba({BLUE_RGB},0.10) !important; gap:6px !important; }}
.stTabs [data-baseweb="tab"] {{ color:{FAINT} !important; font-weight:500 !important; letter-spacing:0.3px; background:transparent !important; }}
.stTabs [aria-selected="true"] {{ color:{INK} !important; background:transparent !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{BLUE} !important; height:1px !important; }}
/* pulsanti e campi */
.stButton > button, .stDownloadButton > button {{ background:transparent !important; color:{INK} !important;
  border:1px solid rgba({BLUE_RGB},0.35) !important; border-radius:8px !important; font-weight:500 !important; box-shadow:none !important; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color:{BLUE} !important; background:rgba({BLUE_RGB},0.08) !important; }}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] {{
  background:rgba({BLUE_RGB},0.12) !important; background-image:none !important; border:1px solid rgba({BLUE_RGB},0.55) !important;
  color:{INK} !important; box-shadow:none !important; }}
button[data-testid="stBaseButton-primary"]:hover {{ background:rgba({BLUE_RGB},0.22) !important; }}
[data-baseweb="select"] > div, [data-baseweb="input"] > div, .stTextInput input, .stNumberInput input {{
  background:#080D18 !important; border-color:rgba({BLUE_RGB},0.14) !important; }}
[data-testid="stExpander"] {{ border:1px solid rgba({BLUE_RGB},0.09) !important; border-radius:10px !important; background:transparent !important; }}
[data-testid="stMetricValue"] {{ font-family:{MONO} !important; font-weight:400 !important; }}
hr {{ border-color:rgba({BLUE_RGB},0.08) !important; }}
::-webkit-scrollbar {{ width:7px; height:7px; }} ::-webkit-scrollbar-thumb {{ background:rgba({BLUE_RGB},0.22); border-radius:4px; }}
.nx-math {{ font-family:{MATH}; font-style:italic; }}
</style>
"""


def css():
    st.markdown(CSS, unsafe_allow_html=True)
    # niente traduzione automatica del browser: cambia le parole (MRVL → MRLV, "Impostazioni" → "Soluzioni") e manda in errore la pagina
    import streamlit.components.v1 as components
    components.html("<script>try{const d=window.parent.document;d.documentElement.setAttribute('lang','it');d.documentElement.setAttribute('translate','no');"
                    "d.documentElement.classList.add('notranslate');if(!d.querySelector('meta[name=google]')){const m=d.createElement('meta');m.name='google';m.content='notranslate';d.head.appendChild(m);}}catch(e){}</script>", height=0)
