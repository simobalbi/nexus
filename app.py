# ============================================================
#  NEXUS — Professional Equity Research Platform
#  app.py — Entry point Streamlit
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent))

import os as _os, shutil as _sh
_cfg = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "config")
if not _os.path.exists(_os.path.join(_cfg, "settings.py")):      # prima installazione da GitHub: parte dall'esempio
    _sh.copy(_os.path.join(_cfg, "settings_example.py"), _os.path.join(_cfg, "settings.py"))
from config.settings import DEFAULT_UNIVERSE, MY_PORTFOLIO
from dataengine.fetcher import fetch_all, fetch_universe
from modules.factor_screener import compute_factor_scores, get_signal_label, get_top_n, compute_absolute_score
from modules.fundamental import run_dcf, compute_red_green_flags
from modules.dcf_pro import render_dcf_tab
from modules.portfolio_pro import render_portfolio_lab
from modules.forecast import render_forecast_tab
from modules.profilo import render_profile_block, traduci_it
from modules.health import render_health_block
from modules.scenari import render_scenari_tab
from modules.nexus_style import install as _nexus_style_install
_nexus_style_install()          # titoli, legende e pulsanti dei grafici allineati e senza sovrapposizioni
from modules.ticker_tools import (cur_symbol, search as ticker_search, looks_like_name, data_quality,
                                  quality_badge, render_quality_details, fix_dividend_yield)
from modules.stock_risk import render_risk_tab
from modules.earnings_quality import render_quality_tab
from modules.stock_street import render_street_tab
from modules.capital_alloc import render_capital_tab
from modules.peers import auto_peers
from modules.portfolio_lab import (
    fetch_returns, markowitz_optimize, efficient_frontier,
    monte_carlo, compute_var_cvar, correlation_matrix
)

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="NEXUS — Equity Research",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=STIX+Two+Text:ital,wght@0,400;0,500;1,400&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg:       #05080F;
  --bg2:      #0A0F1A;
  --bg3:      #0D1320;
  --bg4:      #111A2C;
  --border:   #162038;
  --border2:  #1E2A46;
  --accent:   #6384FF;
  --accent2:  #9DB2FF;
  --green:    #7C9BFF;
  --green2:   #5E80F0;
  --red:      #8C96A8;
  --yellow:   #E3A857;
  --text:     #E2E8F0;
  --text2:    #94A3B8;
  --text3:    #475569;
  --glow:     rgba(99,132,255,0.15);
}

html, body, [data-testid="stAppViewContainer"] {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: 'Inter', sans-serif !important;
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0A0F1A 0%, #05080F 100%) !important;
  border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"]::after {
  content: '';
  position: absolute;
  top: 0; right: 0;
  width: 1px; height: 100%;
  background: linear-gradient(180deg, transparent, var(--accent), transparent);
  opacity: 0.3;
}

.block-container { padding: 1.5rem 2rem !important; max-width: 100% !important; }
h1,h2,h3 { font-family: 'Inter', sans-serif !important; font-weight: 600 !important; }

/* ── CARDS ── */
.nexus-card {
  background: linear-gradient(135deg, var(--bg2) 0%, var(--bg3) 100%);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 20px;
  margin-bottom: 16px;
  transition: border-color 0.3s, box-shadow 0.3s;
}
.nexus-card:hover {
  border-color: var(--border2);
  box-shadow: 0 0 20px rgba(99,132,255,0.05);
}

/* ── METRIC BOX ── */
.metric-box {
  background: linear-gradient(135deg, var(--bg3) 0%, var(--bg4) 100%);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  text-align: center;
  margin-bottom: 8px;
  transition: all 0.25s ease;
  position: relative;
  overflow: hidden;
}
.metric-box::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(99,132,255,0.3), transparent);
  opacity: 0;
  transition: opacity 0.3s;
}
.metric-box:hover::before { opacity: 1; }
.metric-box:hover {
  border-color: var(--border2);
  transform: translateY(-1px);
  box-shadow: 0 4px 15px rgba(0,0,0,0.3);
}
.metric-label {
  font-size: 0.68rem;
  color: var(--text2);
  text-transform: uppercase;
  letter-spacing: 1px;
  margin-bottom: 6px;
  font-weight: 500;
}
.metric-value {
  font-size: 1.15rem;
  font-weight: 600;
  font-family: 'JetBrains Mono', monospace;
  color: var(--text);
}
.metric-sub {
  font-size: 0.67rem;
  color: var(--text3);
  margin-top: 3px;
}

/* ── FLAGS ── */
.red-flag {
  background: linear-gradient(135deg, rgba(140,150,168,0.08) 0%, rgba(140,150,168,0.04) 100%);
  border: 1px solid rgba(140,150,168,0.25);
  border-left: 3px solid #8C96A8;
  border-radius: 10px;
  padding: 14px 18px;
  margin-bottom: 10px;
  transition: border-color 0.2s;
}
.red-flag:hover { border-color: rgba(140,150,168,0.5); }
.green-flag {
  background: linear-gradient(135deg, rgba(124,155,255,0.08) 0%, rgba(124,155,255,0.04) 100%);
  border: 1px solid rgba(124,155,255,0.25);
  border-left: 3px solid #7C9BFF;
  border-radius: 10px;
  padding: 14px 18px;
  margin-bottom: 10px;
  transition: border-color 0.2s;
}
.green-flag:hover { border-color: rgba(124,155,255,0.5); }

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
  background: var(--bg2);
  border-bottom: 1px solid var(--border);
  gap: 2px;
  padding: 0 4px;
}
.stTabs [data-baseweb="tab"] {
  color: var(--text3);
  font-size: 0.82rem;
  font-weight: 500;
  border-radius: 8px 8px 0 0;
  padding: 10px 18px;
  transition: color 0.2s;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--text2); }
.stTabs [aria-selected="true"] {
  background: var(--bg3) !important;
  color: var(--accent) !important;
  border-bottom: 2px solid var(--accent) !important;
}

/* ── BUTTONS ── */
.stButton button {
  background: linear-gradient(135deg, #6384FF 0%, #0099CC 100%) !important;
  color: #000 !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  font-family: 'Inter', sans-serif !important;
  letter-spacing: 0.3px !important;
  transition: all 0.2s !important;
  box-shadow: 0 4px 15px rgba(99,132,255,0.2) !important;
}
.stButton button:hover {
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 20px rgba(99,132,255,0.35) !important;
}

/* ── EXPANDER ── */
.streamlit-expanderHeader {
  background: var(--bg3) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--text2) !important;
  font-weight: 500 !important;
  transition: all 0.2s !important;
}
.streamlit-expanderHeader:hover {
  border-color: var(--border2) !important;
  color: var(--text) !important;
}

/* ── INPUT ── */
.stTextInput input, .stTextArea textarea, .stSelectbox select {
  background: var(--bg3) !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
  border-radius: 10px !important;
  font-family: 'Inter', sans-serif !important;
  transition: border-color 0.2s !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 2px rgba(99,132,255,0.15) !important;
}

/* ── POPOVER ── */
[data-testid="stPopover"] {
  background: var(--bg2) !important;
  border: 1px solid var(--border2) !important;
  border-radius: 14px !important;
  box-shadow: 0 20px 60px rgba(0,0,0,0.6) !important;
}

/* ── PROGRESS / SPINNER ── */
.stProgress .st-bo { background: var(--accent) !important; }

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* ── HIDE DEFAULT ── */
#MainMenu, footer, header { visibility: hidden; }

.ticker-hero::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: linear-gradient(90deg, transparent, var(--accent), var(--accent2), var(--accent), transparent);
  opacity: 0.8;
}
.ticker-hero::after {
  content: '';
  position: absolute;
  bottom: -80px; right: -80px;
  width: 200px; height: 200px;
  background: radial-gradient(circle, rgba(99,132,255,0.06) 0%, transparent 70%);
  border-radius: 50%;
}

/* ── DATA TABLE ── */
.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.82rem;
}
.data-table th {
  background: var(--bg4);
  color: var(--text3);
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 1px;
  padding: 10px 14px;
  text-align: left;
  border-bottom: 1px solid var(--border);
  font-weight: 600;
}
.data-table td {
  padding: 9px 14px;
  border-bottom: 1px solid var(--bg3);
  color: var(--text);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.8rem;
  transition: background 0.15s;
}
.data-table tr:hover td { background: var(--bg3); }

/* ── SECTION TITLE ── */
.section-title {
  font-size: 0.95rem;
  font-weight: 600;
  color: var(--text);
  margin: 24px 0 14px 0;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  gap: 8px;
  letter-spacing: 0.3px;
}

/* ── PORT HEADER ── */
.port-header {
  background: linear-gradient(135deg, #0A0F1A 0%, #0F1626 100%);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: 14px;
  padding: 22px 28px;
  margin-bottom: 24px;
  position: relative;
  overflow: hidden;
}
.port-header::after {
  content: '';
  position: absolute;
  top: -40px; right: -40px;
  width: 120px; height: 120px;
  background: radial-gradient(circle, rgba(99,132,255,0.08) 0%, transparent 70%);
}

/* ── SCREENER HEADER ── */
.screener-header {
  background: linear-gradient(135deg, #0A0F1A 0%, #0F1626 100%);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent2);
  border-radius: 14px;
  padding: 22px 28px;
  margin-bottom: 24px;
}
/* Nasconde freccetta popover e stilizza pulsante info */
button[kind="secondary"] div svg { display:none !important; }
[data-testid="stPopoverTrigger"] > button {
    background: #162038 !important;
    border-radius: 50% !important;
    width: 20px !important;
    height: 20px !important;
    min-width: 0 !important;
    padding: 0 !important;
    border: none !important;
    color: #94A3B8 !important;
    font-size: 0.65rem !important;
    font-family: Arial, sans-serif !important;
    font-weight: 900 !important;
    line-height: 1 !important;
}
[data-testid="stPopoverTrigger"] > button:hover {
    background: #6384FF !important;
    color: #000 !important;
}
/* Nasconde freccetta popover e stilizza pulsante info */
[data-testid="stPopoverTrigger"] > button {
    background: #162038 !important;
    border-radius: 50% !important;
    width: 20px !important;
    height: 20px !important;
    min-width: 0 !important;
    padding: 0 !important;
    border: none !important;
    color: #94A3B8 !important;
    font-size: 0.65rem !important;
    font-family: Arial, sans-serif !important;
    font-weight: 900 !important;
    line-height: 1 !important;
}
[data-testid="stPopoverTrigger"] > button:hover {
    background: #6384FF !important;
    color: #000 !important;
}
[data-testid="stPopoverTrigger"] > button > div > svg {
    display: none !important;
}
[data-testid="stPopoverTrigger"] > button > div {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}
</style>
""", unsafe_allow_html=True)
from modules.nexus_style import css as _nexus_css
_nexus_css()          # stile quant unico (sovrascrive il CSS sopra)


st.markdown("""
<div id="nexus-modal-overlay" onclick="closeNexusModal()" style="display:none;position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(0,0,0,0.75);z-index:999998;"></div>
<div id="nexus-modal" style="display:none;position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);width:480px;max-width:90vw;max-height:70vh;background:linear-gradient(135deg,#0A0F1A,#0B101C);border:1px solid #1E2A46;border-radius:16px;padding:24px;z-index:999999;box-shadow:0 25px 80px rgba(0,0,0,0.9);overflow-y:auto;font-family:'Inter',Arial,sans-serif;">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:16px;gap:12px;">
        <span id="nexus-modal-title" style="font-size:1rem;font-weight:700;color:#6384FF;line-height:1.3;"></span>
        <button onclick="closeNexusModal()" style="cursor:pointer;color:#475569;font-size:1.3rem;background:none;border:none;line-height:1;padding:0 4px;">&times;</button>
    </div>
    <hr style="border:none;border-top:1px solid #162038;margin-bottom:14px;">
    <div id="nexus-modal-body" style="font-size:0.78rem;color:#94A3B8;line-height:1.8;"></div>
</div>
<script>
function closeNexusModal() {
    document.getElementById('nexus-modal').style.display='none';
    document.getElementById('nexus-modal-overlay').style.display='none';
}
window.addEventListener('message', function(e) {
    if(e.data && e.data.type === 'nexus_tooltip') {
        document.getElementById('nexus-modal-title').textContent = e.data.label;
        document.getElementById('nexus-modal-body').innerHTML = e.data.content;
        document.getElementById('nexus-modal').style.display='block';
        document.getElementById('nexus-modal-overlay').style.display='block';
    }
});
document.addEventListener('keydown', function(e) {
    if(e.key === 'Escape') closeNexusModal();
});
</script>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  TOOLTIPS
# ══════════════════════════════════════════════════════════════

TOOLTIPS = {
    # ── VALUATION ──────────────────────────────────────────────
    "pe_trailing": """**P/E Trailing (Price-to-Earnings Trailing)**

Il P/E Trailing è il multiplo di valutazione più usato al mondo. Risponde a una domanda semplice: quanto sta pagando il mercato per ogni euro di utile che l'azienda ha già guadagnato negli ultimi 12 mesi?

**Formula:** Prezzo dell'azione ÷ EPS TTM (Earnings Per Share degli ultimi 12 mesi)

**Esempio concreto:**
Un'azione quota a 100€. L'azienda ha guadagnato 5€ per azione nell'ultimo anno.
P/E = 100 ÷ 5 = 20x
Significa: stai pagando 20€ per ogni 1€ di utile annuo. Se l'azienda distribuisse tutto l'utile come dividendo senza crescere, recupereresti l'investimento in 20 anni.

**Come interpretarlo:**
- P/E < 12: potenzialmente molto economico — ma spesso c'è un motivo (business in declino, settore ciclico in picco, problemi strutturali)
- P/E 12-20: fascia normale per aziende mature e stabili
- P/E 20-35: fascia "crescita" — il mercato si aspetta utili in forte aumento
- P/E > 35: valutazione molto ottimistica — richiede crescita eccezionale per anni
- P/E negativo: l'azienda è in perdita — il P/E non ha significato economico

**Confronto settoriale (fondamentale):**
Non esiste un P/E "giusto" in assoluto — dipende sempre dal settore:
- Banche e assicurazioni: 8-14x (business maturo, regolato)
- Utility: 12-18x (cash flow stabili ma crescita bassa)
- Consumer staples: 18-26x (difensivi, crescita prevedibile)
- Healthcare: 20-30x (crescita strutturale, protezione brevetti)
- Tech growth: 25-60x+ (mercato sconta anni di crescita futura)
- Semiconduttori: 15-40x (ciclici, varia enormemente con il ciclo)

**Errori comuni:**
1. Confrontare P/E di settori diversi — una banca con P/E 10 non è più economica di una tech con P/E 30
2. Ignorare la qualità degli utili — utili gonfiati da eventi non ricorrenti danno P/E falsamente basso
3. Usarlo da solo — va sempre abbinato a P/E Forward, PEG e crescita attesa

**Limitazioni importanti:**
- Guarda al passato: gli utili TTM riflettono quello che è già successo, non quello che succederà
- Non considera il debito: due aziende identiche con debiti diversi avranno P/E diversi ma EV/EBITDA simile
- Sensibile alla contabilità: le scelte contabili influenzano gli utili
- Inutile per aziende in perdita o in forte transizione ciclica

**Nota su NEXUS:** il P/E trailing proviene direttamente da yfinance (dato TTM). Per aziende cicliche in anni di transizione può essere anomalo — in quel caso guarda il P/E Forward.""",

    "pe_forward": """**P/E Forward (Price-to-Earnings Forward)**

Il P/E Forward usa le stime degli analisti sugli utili futuri invece degli utili già realizzati. È il multiplo preferito dai professionisti perché i mercati finanziari guardano sempre avanti, non indietro.

**Formula:** Prezzo attuale ÷ EPS stimato per i prossimi 12 mesi

**Esempio concreto:**
Un'azione quota a 100€. Gli analisti stimano che l'anno prossimo l'azienda guadagnerà 8€ per azione (contro i 5€ degli ultimi 12 mesi).
P/E Forward = 100 ÷ 8 = 12.5x vs P/E Trailing di 20x.
La differenza segnala che il mercato si aspetta una forte crescita degli utili (+60%).

**Come leggere il rapporto Trailing/Forward:**
- P/E Forward molto < P/E Trailing: forte crescita attesa degli utili → positivo se le stime sono credibili
- P/E Forward ≈ P/E Trailing: crescita attesa modesta o nulla
- P/E Forward > P/E Trailing: calo degli utili atteso → segnale d'allerta
- Gap molto ampio (es. trailing 50x, forward 15x): tipico di aziende cicliche in ripresa

**Il problema delle stime degli analisti:**
Le stime di consenso tendono sistematicamente all'ottimismo. Studi accademici mostrano un errore medio del 25-35% sulle stime a 12 mesi. Per questo i professionisti applicano un "haircut" del 10-20% alle stime di consenso.

**Soglie orientative per settore:**
- Banche: 8-12x
- Consumer staples: 15-22x
- Healthcare: 16-24x
- Tech mature (MSFT, AAPL): 25-35x
- Tech growth (high growth SaaS): 30-60x
- Semiconduttori (ciclici): 10-25x in anni normali

**Come si forma il consenso:**
Gli analisti sell-side pubblicano regolarmente report con le loro stime di EPS. Il "consenso" è la media o mediana di queste stime. Quando un'azienda riporta risultati trimestrali, il confronto col consenso muove il titolo — non il risultato assoluto, ma la sorpresa rispetto alle aspettative.

**Nota su NEXUS:** proviene da yfinance che aggrega le stime degli analisti. Potrebbe non essere aggiornato in tempo reale per tutti i titoli.""",

    "peg_ratio": """**PEG Ratio (Price/Earnings-to-Growth)**

Il PEG Ratio è una versione "corretta" del P/E che tiene conto della crescita attesa degli utili. Inventato e reso famoso da Peter Lynch, leggendario gestore del Magellan Fund (1977-1990, rendimento annuo del 29%).

**Formula:** P/E ÷ Tasso di crescita annuo atteso degli utili (espresso in %)

**La logica di Peter Lynch:**
Lynch sosteneva che un'azienda che cresce del 15% all'anno "merita" un P/E di 15x — e non di più. Se il P/E è uguale al tasso di crescita, stai pagando il "giusto prezzo". Se è inferiore, hai un'opportunità. Se è superiore, stai pagando troppo.

**Esempi numerici:**
- Azienda A: P/E 30, crescita utili 30% → PEG = 1.0 → valutazione equa
- Azienda B: P/E 30, crescita utili 10% → PEG = 3.0 → cara nonostante P/E "normale"
- Azienda C: P/E 12, crescita utili 5% → PEG = 2.4 → non è economica come sembra
- Azienda D: P/E 20, crescita utili 40% → PEG = 0.5 → potenzialmente sottovalutata

**Scala interpretativa:**
- PEG < 0.5: molto economico rispetto alla crescita (raro — spesso nasconde un rischio)
- PEG 0.5-1.0: economico — area di potenziale opportunità
- PEG 1.0-1.5: valutazione equa
- PEG 1.5-2.0: leggermente caro
- PEG > 2.0: caro rispetto alla crescita attesa

**Limitazioni:**
1. Non funziona per aziende in perdita (P/E negativo → PEG negativo → privo di significato)
2. Dipende totalmente dalla qualità delle stime di crescita
3. Non distingue tra crescita organica (genuina) e crescita da acquisizioni (meno affidabile)
4. Non considera la qualità del business — due aziende con stesso PEG ma ROIC diverso sono molto diverse
5. Non tiene conto del debito — un'azienda molto indebitata può avere PEG basso ma rischio elevato

**Nota su NEXUS:** il tasso di crescita usato è quello delle stime degli analisti. Per aziende senza stime disponibili il PEG potrebbe risultare N/A.""",

    "ev_ebitda": """**EV/EBITDA (Enterprise Value to EBITDA)**

L'EV/EBITDA è il multiplo preferito dai professionisti del M&A, degli analisti sell-side e dei fondi di private equity. Permette confronti equi tra aziende con strutture di capitale molto diverse.

**Formula:** Enterprise Value ÷ EBITDA
- **EV (Enterprise Value)** = Capitalizzazione di mercato + Debito finanziario netto − Cassa. Rappresenta il "prezzo totale" per comprare l'intera azienda, debiti inclusi.
- **EBITDA** = Earnings Before Interest, Taxes, Depreciation and Amortization = Utile operativo + Ammortamenti (D&A)

**Perché è superiore al P/E — esempio numerico:**
Due aziende identiche nel business operativo, EBITDA = 100M€ entrambe:
Azienda A: nessun debito, equity 1B€, utile netto 67M€ → P/E = 15x
Azienda B: debito 500M€, equity 500M€, utile netto 42M€ → P/E = 12x
Il P/E farebbe sembrare B più economica. L'EV/EBITDA per entrambe è ~10x — riconosce che sono identiche nel business. B appare più economica solo perché è più indebitata.

**Benchmark per settore:**
- Software/SaaS: 20-40x
- Tech hardware: 12-20x
- Healthcare/Pharma: 15-25x
- Consumer goods branded: 12-18x
- Industriali: 8-14x
- Retail: 5-10x
- Utility: 8-13x
- Telecom: 6-10x
- Energia: 4-8x

**Uso nel M&A:**
Nelle acquisizioni il prezzo viene quasi sempre espresso come multiplo dell'EBITDA. Il multiplo pagato sopra quello di mercato è il "premio di controllo" (tipicamente 20-40%).

**La critica di Buffett all'EBITDA:**
Warren Buffett e Charlie Munger criticano l'EBITDA perché ignora gli ammortamenti — che rappresentano il consumo reale degli asset aziendali. Come disse Munger: "Show me the capex, not the EBITDA." Per questo il FCF e l'EV/FCF sono spesso preferibili.

**Nota su NEXUS:** l'EV/EBITDA è calcolato usando l'EBITDA TTM più recente disponibile da yfinance.""",

    "ev_sales": """**EV/Sales (Enterprise Value to Revenue)**

L'EV/Sales confronta il valore totale dell'azienda (capitalizzazione + debito netto) con il suo fatturato. È il multiplo di riferimento quando gli utili sono negativi o irrilevanti.

**Formula:** Enterprise Value ÷ Ricavi totali annui (TTM)

**Quando si usa:**
Per aziende in fase di crescita rapida che ancora non hanno utili positivi — startup tech, biotech pre-approvazione, SaaS in fase di espansione aggressiva. Il P/E e l'EV/EBITDA non hanno senso se gli utili sono negativi.

**La logica sottostante:**
EV/Sales alto è giustificato solo se l'azienda: (1) cresce rapidamente (>25% annuo), (2) ha margini lordi molto alti (>60%) — indica che i ricavi futuri si convertiranno in utili significativi, (3) ha un percorso credibile verso la profittabilità.

**Esempio:**
Azienda SaaS con 100M€ di ricavi, crescita 50%, gross margin 80%, ancora in perdita.
EV = 1 miliardo € → EV/Sales = 10x. Può essere giustificato: crescita alta + margini alti = quando la crescita rallenterà, i margini operativi esploderanno.

**Benchmark:**
- SaaS/Software cloud in forte crescita: 8-25x
- SaaS maturo: 4-10x
- Biotech con prodotti approvati: 5-15x
- E-commerce: 1-4x (margini bassi)
- Fintech: 5-15x
- Manifatturiero: 0.5-2x
- Retail: 0.3-1x

**Segnale d'allerta:**
EV/Sales alto (>10x) combinato con crescita che decelera è pericoloso. Il mercato paga un premio per la crescita — quando rallenta, il multiplo crolla violentemente (de-rating). È il meccanismo che ha distrutto molti titoli tech nel 2022.

**Nota su NEXUS:** proviene direttamente da yfinance (EV_Revenue).""",

    "price_to_book": """**P/B Ratio (Price-to-Book)**

Il P/B confronta il prezzo di mercato dell'azione con il suo valore contabile (patrimonio netto per azione). Misura quanto il mercato paga rispetto a ciò che è scritto nel bilancio.

**Formula:** Prezzo ÷ (Patrimonio netto ÷ Azioni in circolazione)

**Cos'è il Book Value:**
Il patrimonio netto (book value) è la differenza tra totale attivo e totale passivo. Teoricamente, è quanto rimarrebbe agli azionisti se l'azienda vendesse tutti i suoi asset e pagasse tutti i debiti ai valori di bilancio.

**Quando è fondamentale:**
Il P/B è lo strumento principale per valutare banche e istituzioni finanziarie:
- P/B < 1: il mercato ritiene che gli asset valgano meno di quanto dichiarato → sfiducia nella qualità del portafoglio crediti
- P/B = 1: il mercato valuta l'azienda esattamente quanto il suo patrimonio contabile
- P/B > 1: il mercato riconosce che il ROE supererà il costo del capitale nel tempo

**Perché è meno rilevante per le tech:**
Le aziende tech creano valore attraverso asset intangibili che il bilancio contabile non cattura: brevetti, brand, talenti, effetti di rete, posizione di mercato. Per questo Microsoft, Apple, Google hanno P/B di 10-50x — non perché siano "care", ma perché il loro valore è negli intangibili non contabilizzati.

**Benchmark:**
- Banche: 0.7-2x
- Assicurazioni: 1-2x
- Industriali/Manifatturiero: 2-5x
- Consumer staples: 5-15x
- Tech/Software: 5-30x+
- Farmaceutico: 4-12x

**Il P/B nel Value Investing classico:**
Benjamin Graham cercava azioni con P/B < 1.5 come "margine di sicurezza". Questa strategia funzionava nell'economia industriale del '900. Nell'economia digitale moderna, dove il valore sta negli intangibili, questa regola escluderebbe quasi tutte le grandi aziende di qualità.

**Nota su NEXUS:** calcolato direttamente da yfinance (price_to_book).""",

    "p_fcf": """**P/FCF (Price-to-Free Cash Flow)**

Il P/FCF è considerato da molti analisti professionisti il multiplo più onesto e difficilmente manipolabile. Misura quanto stai pagando per la cassa reale che l'azienda genera.

**Formula:** Capitalizzazione di mercato ÷ Free Cash Flow
**FCF = Cash Flow operativo − Capex** (investimenti in conto capitale)

**La differenza fondamentale rispetto al P/E:**
Gli utili contabili (EPS) possono essere influenzati da scelte contabili (metodo di ammortamento, timing del riconoscimento dei ricavi, capitalizzazione vs spesa immediata dei costi R&D, accantonamenti e svalutazioni). Il Free Cash Flow è molto più difficile da manipolare: o i soldi entrano nel conto corrente, o non entrano. Come diceva Charlie Munger: "Show me the cash flow."

**Esempio:**
Azienda con ricavi 1B€, utile netto 200M€ (Net Margin 20%), ma FCF di soli 50M€.
Questo gap suggerisce che l'azienda sta investendo molto in capex, ha crediti commerciali in crescita, o sta capitalizzando costi che dovrebbero essere spese.

**Benchmark:**
- P/FCF < 10x: potenzialmente molto economico
- P/FCF 10-20x: nella media per aziende mature
- P/FCF 20-30x: premium — richiede crescita del FCF
- P/FCF 30-50x: caro — solo per aziende con FCF in forte espansione
- P/FCF > 50x: molto caro o dati anomali (FCF basso temporaneo)

**Quando il FCF è basso ma giustificato:**
Amazon per anni aveva FCF quasi zero — reinvestiva tutto nella crescita. Il mercato pagava per il FCF futuro, non quello attuale. La sfida è distinguere tra FCF basso per investimenti in crescita (buono) e FCF basso per inefficienze operative (cattivo).

**Nota su NEXUS:** usa il free_cashflow TTM di yfinance (Cash Flow operativo − Capex degli ultimi 12 mesi). Per aziende cicliche come i semiconduttori, questo valore varia enormemente con il ciclo.""",

    "earnings_yield": """**Earnings Yield (Rendimento degli Utili)**

L'Earnings Yield è l'inverso del P/E espresso in percentuale. Trasforma il multiplo in un "rendimento" comparabile con quello delle obbligazioni e dei conti deposito.

**Formula:** (EPS ÷ Prezzo) × 100 = 100 ÷ P/E

**Esempio:**
P/E = 20 → Earnings Yield = 100 ÷ 20 = 5%
Significa: per ogni 100€ investiti, l'azienda genera 5€ di utili all'anno — il "rendimento implicito" dell'azione.

**Il confronto con le obbligazioni — il Fed Model:**
L'Earnings Yield permette di rispondere alla domanda: "Conviene comprare azioni o obbligazioni?"
Se l'Earnings Yield delle azioni (5%) è maggiore del rendimento del BTP decennale (4%), le azioni offrono un premio del 1% per il rischio aggiuntivo assunto. Questo confronto è alla base del "Fed Model".

**Equity Risk Premium (ERP):**
ERP = Earnings Yield − Rendimento risk-free
Rappresenta il premio che gli investitori ricevono per il rischio di detenere azioni invece di titoli di Stato. Storicamente l'ERP medio è stato 3-5%. Quando è molto basso (< 1%) le azioni sono care rispetto ai bond.

**Scala interpretativa:**
- Earnings Yield > 8%: azioni potenzialmente molto attraenti vs bond
- Earnings Yield 5-8%: buon equilibrio rischio/rendimento
- Earnings Yield 3-5%: nella media storica
- Earnings Yield < 3%: azioni care rispetto ai bond (specialmente con tassi al 4-5%)

**Nota su NEXUS:** calcolato come 100 ÷ P/E trailing. Disponibile solo quando il P/E è positivo.""",

    "fcf_yield": """**FCF Yield (Rendimento del Free Cash Flow)**

Il FCF Yield misura il "rendimento in cassa reale" che un'azienda genera rispetto al prezzo pagato. È la versione più onesta dell'Earnings Yield perché usa il FCF invece dell'utile contabile.

**Formula:** Free Cash Flow ÷ Capitalizzazione di mercato × 100

**Esempio:**
Azienda con capitalizzazione 1B€ e FCF di 80M€.
FCF Yield = 80M ÷ 1B × 100 = 8%
Ogni 100€ investiti, l'azienda genera 8€ di cassa reale disponibile all'anno.

**Come lo usano i professionisti:**
Molti gestori value usano il FCF Yield come filtro primario:
- FCF Yield > 8%: spesso considerato "cheap" per un'azienda di qualità
- FCF Yield 5-8%: valutazione ragionevole
- FCF Yield 3-5%: nella media del mercato
- FCF Yield < 2%: caro — tipico delle growth stock dove si paga la crescita futura

**Confronto con i bond:**
Se il FCF Yield è 6% e il BTP rende 4%, le azioni offrono un premio del 2% + la crescita futura del FCF. Se il FCF Yield è 2% e i BTP rendono 4%, i bond sono più attraenti a parità di rischio.

**Quando il FCF Yield è basso ma accettabile:**
Le aziende in forte crescita reinvestono tutto il FCF nel business. Un FCF Yield basso (1-3%) è accettabile se: l'azienda cresce >20% annuo, il FCF è destinato a espandersi rapidamente, il ROIC è molto alto.

**Nota su NEXUS:** calcolato come FCF TTM ÷ Market Cap. Il FCF proviene da yfinance (free_cashflow).""",

    "shareholder_yield": """**Shareholder Yield (Rendimento per gli Azionisti)**

Lo Shareholder Yield misura il rendimento totale che l'azienda restituisce agli azionisti attraverso tutti i canali disponibili — non solo i dividendi, ma anche i riacquisti di azioni proprie.

**Formula:** (Dividendi pagati + Buyback netti) ÷ Capitalizzazione × 100

**I componenti:**
1. **Dividend Yield:** dividendi cash distribuiti agli azionisti
2. **Buyback Yield:** valore delle azioni riacquistate / capitalizzazione
3. **Dilution (negativo):** nuove azioni emesse per stock compensation o acquisizioni — riduce il valore per gli azionisti esistenti

**Perché è superiore al solo Dividend Yield:**
Apple ha un Dividend Yield di circa 0.5% — sembra irrilevante. Ma Apple ha riacquistato oltre 700 miliardi di dollari di azioni proprie nell'ultimo decennio. Il Buyback Yield è circa 3-4%. Lo Shareholder Yield totale supera il 4-5%. Guardare solo il Dividend Yield di Apple e concludere che "non remunera gli azionisti" è un errore madornale.

**Perché le aziende preferiscono i buyback ai dividendi:**
1. I dividendi creano aspettative permanenti — tagliarli è un segnale terribile
2. I buyback sono flessibili — si possono ridurre senza impatto reputazionale grave
3. Fiscalmente più efficienti in molti paesi
4. Aumentano l'EPS meccanicamente — con meno azioni in circolazione, lo stesso utile produce EPS più alto

**Quando i buyback creano valore (e quando no):**
Creano valore quando le azioni sono sottovalutate (compri a sconto il tuo stesso business). Distruggono valore quando le azioni sono sopravvalutate, o quando finanziati con debito invece che con FCF.

**Scala interpretativa:**
- > 7%: molto generosa — verifica sostenibilità con FCF
- 4-7%: ottima restituzione del capitale
- 2-4%: nella media
- < 2%: bassa — normale per growth company che reinvestono tutto

**Nota su NEXUS:** calcolato come Dividend Yield + (Buyback annuale ÷ Market Cap).""",

    "graham_number": """**Graham Number**

Il Graham Number è la formula di valutazione sviluppata da Benjamin Graham — il padre del value investing, professore di Warren Buffett e autore di "The Intelligent Investor" (1949), considerato ancora oggi la bibbia dell'investimento in valore.

**Formula:** √(22.5 × EPS × Book Value per azione)

**La logica matematica:**
Graham riteneva ragionevole pagare al massimo: P/E ≤ 15 (non pagare più di 15 volte gli utili) e P/B ≤ 1.5 (non pagare più di 1.5 volte il valore contabile). Moltiplicando i due limiti: 15 × 1.5 = 22.5. La radice quadrada ricava un prezzo equo che rispetta entrambi i vincoli simultaneamente.

**Esempio numerico:**
EPS = 5€, Book Value per azione = 40€
Graham Number = √(22.5 × 5 × 40) = √4.500 = 67.08€
Se il prezzo attuale è 50€ → il titolo è potenzialmente sottovalutato del 25%.
Se il prezzo attuale è 90€ → il titolo è potenzialmente sopravvalutato del 34%.

**Contesto storico:**
Graham sviluppò questa formula negli anni '40-'60, quando le obbligazioni rendevano 4-6% e le aziende erano prevalentemente manifatturiere con asset fisici. Era un'era di capitalismo industriale — molto diversa dall'economia digitale attuale.

**Quando funziona:**
Aziende manifatturiere mature con asset fisici significativi, business stabili con utili prevedibili, contesto di tassi d'interesse normali (3-6%).

**Quando non funziona:**
Aziende tech/software (il valore è negli intangibili non contabilizzati), aziende in perdita (EPS negativo → Graham Number impossibile), periodi di tassi molto bassi o molto alti, aziende con buyback massicci (il book value si riduce artificialmente).

**La verità scomoda:**
Applicato oggi, il Graham Number escluderebbe quasi tutte le grandi aziende di qualità (Apple, Microsoft, Google, LVMH) — non perché siano "care", ma perché il loro valore è negli intangibili che il bilancio non cattura. Va usato come strumento orientativo, non come verdetto assoluto.

**Nota su NEXUS:** calcolato come √(22.5 × EPS TTM × Book Value per azione).""",

    # ── QUALITY ────────────────────────────────────────────────
    "roic": """**ROIC — Return on Invested Capital (Rendimento sul Capitale Investito)**

Il ROIC è universalmente considerato il miglior indicatore singolo della qualità di un business. Misura quanto rendimento genera l'azienda per ogni euro di capitale effettivamente impiegato nel business operativo.

**Formula:** NOPAT ÷ Capitale Investito × 100
- **NOPAT** = Net Operating Profit After Tax = EBIT × (1 − aliquota fiscale). Rappresenta il profitto operativo al netto delle tasse, ma prima degli interessi.
- **Capitale Investito** = Equity + Debito finanziario netto. Esclude i debiti operativi spontanei (fornitori, ratei) — considera solo il capitale che ha un costo.

**Perché è il migliore:**
A differenza del ROE, il ROIC non viene distorto dalla leva finanziaria. Un'azienda può avere ROE molto alto semplicemente indebitandosi molto — il ROIC misura invece la redditività "pura" del business operativo, indipendentemente da come è finanziato.

**La regola d'oro — ROIC vs WACC:**
- **ROIC > WACC:** l'azienda crea valore economico reale. Ogni euro investito genera più di un euro di valore. Il business ha un vantaggio competitivo.
- **ROIC = WACC:** pareggio economico. L'azienda non crea né distrugge valore.
- **ROIC < WACC:** l'azienda distrugge valore per gli azionisti, anche se mostra profitti contabili positivi.

Il WACC (Weighted Average Cost of Capital) è il costo medio del capitale — quanto devono rendere gli investimenti per soddisfare azionisti e creditori.

**Esempio:**
Azienda con ROIC del 20% e WACC del 10% → crea 10 centesimi di valore per ogni euro investito → eccellente.
Azienda con ROIC dell'8% e WACC del 10% → distrugge 2 centesimi per ogni euro investito → problematica.

**Il ROIC come misura del "moat":**
Un ROIC elevato e stabile nel tempo (per 5-10 anni) è la prova concreta di un vantaggio competitivo durevole. Aziende come Visa (~30%), Microsoft (~25%), Hermès (~30%) mantengono ROIC altissimi per decenni grazie a vantaggi strutturali che la concorrenza non riesce a erodere.

**Benchmark per settore:**
- Tech/Software: eccellente >25%, buono 15-25%
- Healthcare/Pharma: eccellente >20%, buono 12-20%
- Consumer branded: eccellente >20%, buono 12-20%
- Industriali: eccellente >12%, buono 7-12%
- Retail: eccellente >15%, buono 8-15%
- Utility/Real Estate: eccellente >8%, buono 5-8%
- Banche: metrica diversa (ROE più appropriata)

**Come usarlo nell'analisi:**
Guarda il ROIC nel tempo, non solo il valore puntuale. Un ROIC in crescita costante è il segnale più potente che il business sta migliorando strutturalmente. Un ROIC in calo persistente è un segnale d'allerta anche se i profitti crescono in valore assoluto.

**Nota su NEXUS:** calcolato come Net Income ÷ Invested Capital (annuale). Può essere distorto per aziende con poco capitale investito (asset-light) che generano ROIC apparentemente elevatissimi.""",

    "roe": """**ROE — Return on Equity (Rendimento sul Patrimonio Netto)**

Il ROE misura quanto l'azienda guadagna per ogni euro di patrimonio netto degli azionisti. È la misura di redditività più usata insieme al ROIC.

**Formula:** Utile netto ÷ Patrimonio netto medio × 100

**La decomposizione DuPont — il modo professionale di analizzare il ROE:**
ROE = Net Margin × Asset Turnover × Leva Finanziaria
- **Net Margin** = Utile netto ÷ Ricavi → misura l'efficienza dei costi
- **Asset Turnover** = Ricavi ÷ Totale attivo → misura l'efficienza nell'uso degli asset
- **Leva Finanziaria** = Totale attivo ÷ Patrimonio netto → misura l'uso del debito

Questa scomposizione rivela la fonte del ROE — fondamentale perché non tutti i ROE alti sono uguali.

**Esempio DuPont — due aziende con ROE 20%:**
Azienda A: Net Margin 10%, Asset Turnover 2x, Leva 1x → ROE alto grazie all'efficienza operativa ✓
Azienda B: Net Margin 2%, Asset Turnover 2x, Leva 5x → ROE alto grazie al debito elevato ✗
L'Azienda B è enormemente più rischiosa nonostante lo stesso ROE.

**Quando il ROE è fuorviante:**
1. **Buyback massicci:** Apple ha ROE di oltre 100% non perché sia eccezionalmente redditizia, ma perché i buyback hanno ridotto il patrimonio netto a valori quasi negativi.
2. **Indebitamento elevato:** leva alta gonfia il ROE — ma aumenta il rischio finanziario.
3. **Perdite passate:** le perdite accumulate riducono il patrimonio netto, gonfiando il ROE futuro.

**Benchmark:**
- < 10%: basso — difficilmente crea valore per gli azionisti
- 10-15%: nella media
- 15-25%: buono
- > 25%: eccellente (se non distorto da leva o buyback)

**Warren Buffett e il ROE:**
Buffett cerca aziende con ROE > 15% costantemente per almeno 10 anni consecutivi, senza ricorrere a debito eccessivo. Questo segnala un vantaggio competitivo durevole.

**Nota su NEXUS:** proviene direttamente da yfinance (return_on_equity × 100).""",

    "roa": """**ROA — Return on Assets (Rendimento sugli Asset)**

Il ROA misura quanto l'azienda rende su tutti i suoi asset, indipendentemente da come sono stati finanziati (debito o equity). Elimina il problema della leva finanziaria che distorce il ROE.

**Formula:** Utile netto ÷ Totale attivo × 100

**Variante professionale (ROA operativo):**
EBIT × (1 − aliquota fiscale) ÷ Totale attivo. Usa l'EBIT invece dell'utile netto per eliminare anche l'effetto degli interessi passivi — così il ROA non dipende dalla struttura del capitale.

**Perché è utile rispetto al ROE:**
Due aziende identiche nel business ma con diverso indebitamento avranno ROE molto diversi ma ROA simili. Il ROA confronta l'efficienza operativa in modo più equo.

**Esempio:**
Azienda A: Utile 10M€, Asset 100M€ → ROA = 10%
Azienda B: Utile 10M€, Asset 500M€ → ROA = 2%
La B ha la stessa redditività assoluta ma richiede 5 volte più asset per generarla — molto meno efficiente.

**Benchmark per settore:**
- Banche: > 1% è ottimo (hanno asset enormi per definizione)
- Grande distribuzione: > 5% buono (alta rotazione)
- Tech/Software: > 10% eccellente (pochi asset fisici)
- Industriali/Manifatturiero: > 6% buono
- Utility: > 3% buono (molto capital intensive)
- Healthcare: > 8% eccellente

**Come si migliora il ROA:**
1. Aumentare i margini (più utile a parità di asset)
2. Aumentare la rotazione degli asset (più ricavi con gli stessi asset)
3. Dismettere asset non produttivi

**Nota su NEXUS:** proviene da yfinance (return_on_assets × 100).""",

    "debt_to_equity": """**Debt/Equity (Rapporto Debito/Patrimonio Netto)**

Il Debt/Equity misura quanti euro di debito finanziario ci sono per ogni euro di patrimonio netto — la leva finanziaria dell'azienda.

**Formula:** Debito finanziario totale ÷ Patrimonio netto

**Interpretazione base:**
- D/E = 0.5: per ogni 1€ di equity, 0.5€ di debito → leva bassa
- D/E = 1.0: debito uguale all'equity → leva moderata
- D/E = 2.0: il doppio del debito rispetto all'equity → leva alta

**Il debito non è sempre negativo:**
Il debito ha un costo (gli interessi) ma permette all'azienda di amplificare i rendimenti per gli azionisti quando il ROIC supera il tasso d'interesse. Esempio: se un'azienda guadagna il 15% sul capitale e paga interessi al 5%, il debito crea valore economico (spread del 10%). Il problema emerge quando gli utili calano e il debito diventa un peso fisso da onorare comunque.

**Benchmark per settore:**
- Tech/Software: ideale < 0.5, > 1 da monitorare
- Healthcare: < 0.8 buono
- Consumer goods: < 1.5 accettabile
- Industriali: < 2 normale
- Utility/Infrastrutture: 1-3 normale (cash flow stabili supportano più debito)
- Real Estate (REIT): 1-2 normale (asset fisici come collaterale)
- Banche: > 10 strutturale (non confrontabile con altri settori)

**Segnali d'allerta:**
- D/E che cresce rapidamente senza crescita parallela dell'EBITDA
- D/E alto in settori ciclici (rischio di distress nelle recessioni)
- D/E alto combinato con Interest Coverage basso

**Variante preferita dai professionisti:**
Net Debt/EBITDA = (Debito − Cassa) ÷ EBITDA. Più preciso perché considera la cassa disponibile e normalizza per la generazione di cassa operativa.

**Nota su NEXUS:** calcolato come Total Debt ÷ Total Equity (dati annuali da yfinance).""",

    "interest_coverage": """**Interest Coverage Ratio (Indice di Copertura degli Interessi)**

L'Interest Coverage Ratio misura quante volte l'azienda riesce a pagare gli interessi passivi con il suo utile operativo. È il termometro della salute finanziaria di breve-medio periodo.

**Formula:** EBIT ÷ Interessi passivi annui

**Interpretazione:**
- < 1x: l'azienda non riesce a coprire gli interessi → situazione critica
- 1-2x: margine ristrettissimo → alta vulnerabilità a qualsiasi shock
- 2-3x: accettabile ma da monitorare attentamente
- 3-5x: buono — c'è buffer sufficiente
- 5-10x: molto solido
- > 10x: eccellente — pressochè nessun rischio finanziario

**Esempio concreto:**
EBIT = 500M€, Interessi passivi = 100M€ → Interest Coverage = 5x
L'azienda guadagna 5 volte quello che deve pagare di interessi — solida.

**Varianti più usate dai professionisti:**
- **EBITDA Coverage:** EBITDA ÷ Interessi → più generoso, include gli ammortamenti
- **Cash Coverage:** (EBITDA − Capex) ÷ Interessi → più conservativo, meglio per aziende capital intensive

**L'impatto dei tassi d'interesse:**
Con tassi al 2% (era post-2008), un coverage di 3x era più che sufficiente. Con tassi al 5-6% (2023-2024), molte aziende con debito a tasso variabile hanno visto l'interest coverage deteriorarsi rapidamente, non per problemi nel business ma per l'aumento del costo del debito. Sempre verificare se il debito è a tasso fisso o variabile.

**Nota su NEXUS:** calcolato usando l'EBIT TTM dai dati trimestrali disponibili.""",

    "current_ratio": """**Current Ratio (Rapporto Corrente)**

Il Current Ratio misura la capacità dell'azienda di far fronte alle obbligazioni a breve termine (entro 12 mesi) con le risorse a breve termine disponibili.

**Formula:** Attivo corrente ÷ Passivo corrente
- **Attivo corrente:** cassa, titoli liquidi, crediti commerciali, scorte, altri asset liquidabili in < 12 mesi
- **Passivo corrente:** debiti verso fornitori, debiti bancari a breve, quota corrente del debito a lungo termine

**Interpretazione:**
- > 2: ottima liquidità — l'azienda ha il doppio delle risorse rispetto ai debiti a breve
- 1.5-2: buona liquidità
- 1-1.5: sufficiente ma poco margine di sicurezza
- < 1: più debiti a breve che risorse liquide → potenziale crisi di liquidità

**Quando un Current Ratio basso non è un problema:**
Alcune aziende strutturalmente efficienti hanno Current Ratio < 1 perché incassano dai clienti subito ma pagano i fornitori in 60-90 giorni (grande distribuzione come Walmart), hanno linee di credito revolving garantite, o hanno business con cash flow molto prevedibili.

**Variante più conservativa — Quick Ratio (Acid Test):**
(Attivo corrente − Scorte) ÷ Passivo corrente. Esclude le scorte perché potrebbero non essere vendibili rapidamente. È preferibile nei settori con scorte difficili da liquidare.

**Segnali d'allerta:**
- Current Ratio in calo rapido (3+ trimestri consecutivi)
- Current Ratio < 1 combinato con Interest Coverage basso
- Current Ratio basso in settori dove i clienti pagano lentamente

**Nota su NEXUS:** calcolato con dati annuali da yfinance. Potrebbe differire dal dato trimestrale più recente.""",

    "fcf_margin": """**FCF Margin (Margine di Free Cash Flow)**

Il FCF Margin misura quanta parte dei ricavi si trasforma in cassa reale liberamente disponibile — dopo aver pagato tutti i costi operativi e gli investimenti necessari per mantenere e far crescere il business.

**Formula:** Free Cash Flow ÷ Ricavi × 100
**FCF = Cash Flow operativo − Capex**

**La cascata dal Revenue al FCF — esempio con numeri semplici:**
Revenue: 100€ → tolgo costi diretti → Gross Profit: 60€ → tolgo spese operative → EBIT: 35€ → tolgo tasse → NOPAT: 27€ → aggiungo ammortamenti (non cash) → CF operativo: 32€ → tolgo Capex → FCF: 22€ → FCF Margin: 22%

**Perché è la metrica più importante della serie:**
È difficilmente manipolabile (la cassa entra o non entra), mostra la "qualità" degli utili (un'azienda con Net Margin 20% e FCF Margin 5% ha qualcosa che non va), e determina quanto l'azienda può fare: dividendi, buyback, riduzione debito, acquisizioni, R&D.

**Benchmark per settore:**
- Software/SaaS: eccellente >25%, buono 15-25%
- Healthcare: eccellente >20%, buono 12-20%
- Consumer branded: eccellente >15%, buono 8-15%
- Industriali: eccellente >10%, buono 5-10%
- Semiconduttori: eccellente >20%, buono 10-20% (molto variabile con il ciclo)
- Retail: eccellente >6%, buono 3-6%

**Confronto FCF Margin vs Net Margin:**
- FCF Margin > Net Margin: ottimo segnale — la cassa supera l'utile contabile
- FCF Margin ≈ Net Margin: normale, business equilibrato
- FCF Margin < Net Margin × 0.5: attenzione — possibile aggressività contabile o capex elevato

**Nota su NEXUS:** usa il free_cashflow TTM di yfinance diviso per il Revenue TTM. Per aziende cicliche questo valore può variare enormemente da anno ad anno.""",

    "altman_z": """**Altman Z-Score**

L'Altman Z-Score è un modello di previsione del fallimento aziendale sviluppato nel 1968 dal professor Edward Altman della New York University, basato su un'analisi statistica multivariata su un campione di aziende manifatturiere quotate.

**Formula originale:**
Z = 1.2×X1 + 1.4×X2 + 3.3×X3 + 0.6×X4 + 1.0×X5
- **X1** = Capitale circolante netto ÷ Totale attivo → liquidità relativa
- **X2** = Utili non distribuiti ÷ Totale attivo → redditività cumulata nel tempo
- **X3** = EBIT ÷ Totale attivo → produttività degli asset (simile al ROA operativo)
- **X4** = Capitalizzazione di mercato ÷ Valore contabile del debito → quanto il mercato "protegge" i creditori
- **X5** = Ricavi ÷ Totale attivo → efficienza nell'uso degli asset (Asset Turnover)

**Zone di rischio:**
- **Z > 3.0:** Zona sicura — bassa probabilità di difficoltà finanziarie nei 2 anni successivi
- **1.8 < Z < 3.0:** Zona grigia — incertezza, monitorare attentamente
- **Z < 1.8:** Zona distress — alta probabilità di difficoltà finanziarie

**Accuratezza storica:**
Il modello originale aveva un'accuratezza dell'88% nel predire fallimenti 1 anno prima e del 72% due anni prima.

**Varianti per diversi tipi di aziende:**
- **Z' (primo):** per aziende non quotate — usa Book Value of Equity invece della capitalizzazione di mercato
- **Z'' (doppio primo):** per aziende non manifatturiere — elimina X5
- **EM Score:** per mercati emergenti

**Limitazioni importanti:**
1. Pensato per aziende manifatturiere quotate USA degli anni '60 — meno preciso per banche, assicurazioni, utility, tech
2. Le aziende tech con pochi asset fisici e giovani possono avere Z-Score basso strutturalmente senza essere in difficoltà
3. Non cattura eventi improvvisi (frodi contabili, shock esogeni)
4. Un Z-Score basso non è una condanna — è un segnale d'allerta che richiede approfondimento

**Nota su NEXUS per i semiconduttori:** Aziende come MU (Micron) possono avere Z-Score molto alto nei periodi di superciclo (capitalizzazione altissima → X4 altissimo). Non è il modello ideale per settori ad alta ciclicità.""",

    "piotroski_f": """**Piotroski F-Score**

Il Piotroski F-Score è un sistema di scoring da 0 a 9 sviluppato nel 2000 dal professor Joseph Piotroski della Stanford University. L'obiettivo originale era identificare le aziende finanziariamente più solide tra quelle con basso P/B per costruire strategie di investimento value più efficaci.

**Come si costruisce — 9 criteri binari (1 = soddisfatto, 0 = non soddisfatto):**

**Gruppo A — Profittabilità (massimo 4 punti):**
1. ROA positivo nell'anno corrente
2. Cash Flow operativo positivo nell'anno corrente
3. ROA in miglioramento rispetto all'anno precedente
4. Cash Flow operativo > Utile netto (misura la qualità degli utili)

**Gruppo B — Leva, Liquidità e Finanziamento (massimo 3 punti):**
5. Rapporto debito a lungo termine ÷ totale asset in calo (leva in riduzione)
6. Current Ratio in miglioramento rispetto all'anno precedente
7. Nessuna nuova emissione di azioni ordinarie nell'ultimo anno (no diluzione)

**Gruppo C — Efficienza operativa (massimo 2 punti):**
8. Gross Margin in miglioramento rispetto all'anno precedente
9. Asset Turnover in miglioramento rispetto all'anno precedente

**Scala di interpretazione:**
- 0-2: azienda debole su quasi tutti i fronti — segnale molto negativo
- 3-4: sotto la media — cauto
- 5-6: nella media — neutrale
- 7-8: solida — segnale positivo
- 9: eccellente su tutti i criteri — rarissimo nella pratica

**Risultati dello studio originale (Piotroski, 2000):**
Portafoglio long su F-Score 8-9 e short su F-Score 0-1 → extra-rendimento di circa 23% annuo su campione 1976-1996.

**Come usarlo correttamente:**
Non è pensato per aziende growth ad alta valutazione — nasce per il value investing. È retrospettivo: usa dati dell'anno appena concluso, non previsioni. Combinalo con ROIC e FCF Margin per una valutazione completa.

**Nota su NEXUS:** calcolato usando i dati annuali disponibili da yfinance. Per aziende con dati limitati, alcuni criteri potrebbero non essere calcolabili.""",

    # ── PROFITABILITY ───────────────────────────────────────────
    "gross_margin": """**Gross Margin (Margine Lordo)**

Il Gross Margin è la percentuale del fatturato che rimane dopo aver sottratto solo i costi diretti di produzione. È il primo indicatore della forza competitiva di un'azienda — misura il "pricing power".

**Formula:** (Ricavi − Costo del Venduto) ÷ Ricavi × 100

**Cosa include il Costo del Venduto (COGS):** materie prime e componenti, manodopera diretta di produzione, costi di fabbricazione diretti. Per il retail: costo di acquisto delle merci.

**Cosa NON include:** marketing e pubblicità, stipendi degli uffici amministrativi, Ricerca e Sviluppo, affitti degli uffici, ammortamenti degli asset non produttivi. (Questi sono spese operative — SG&A, R&D)

**Cosa misura davvero — il "pricing power":**
Un Gross Margin alto significa che l'azienda può vendere i propri prodotti a un prezzo molto superiore al costo di produzione. Questo è possibile solo con un vantaggio competitivo:
- **Brand fortissimo:** LVMH (GM ~70%), Hermès (~70%)
- **Tecnologia proprietaria:** ASML (~50%) — unica al mondo per litografi EUV
- **Effetti di rete:** Visa (~80%)
- **Switching costs:** Adobe (~88%)
- **Brevetti:** Pfizer nei farmaci blockbuster (~80%)

**Benchmark settoriale:**
- Software/SaaS: 70-90%
- Farmaceutico (brand): 70-85%
- Medtech: 55-72%
- Semiconduttori di design (fabless): 50-70%
- Semiconduttori integrati: 40-60%
- Consumer goods premium: 55-70%
- Automotive: 15-25%
- Grande distribuzione: 20-30%
- Ristorazione (food cost): 25-35%

**Come interpretare il trend:**
- GM in espansione: pricing power in crescita → ottimo
- GM stabile: vantaggio competitivo difeso → buono
- GM in contrazione (-100-200 basis points/anno): segnale d'allerta → indaga le cause

**Attenzione alle manipolazioni:**
Alcune aziende classificano costi che potrebbero stare nel COGS come spese operative, gonfiando artificialmente il GM. Confronta sempre con i competitor del settore.""",

    "operating_margin": """**Operating Margin (Margine Operativo / EBIT Margin)**

L'Operating Margin misura la profittabilità del business operativo dopo tutti i costi di gestione — produzione, marketing, R&D, amministrazione, ammortamenti. È la metrica che gli analisti professionali monitorano più attentamente trimestre per trimestre.

**Formula:** EBIT ÷ Ricavi × 100
**EBIT** = Revenues − COGS − SG&A − R&D − D&A

**Regola fondamentale:** L'Operating Margin DEVE essere inferiore al Gross Margin — sempre. Se in NEXUS vedi Operating Margin > Gross Margin per un titolo, è un dato anomalo di yfinance (problema di classificazione contabile), non una realtà aziendale possibile.

**Perché è fondamentale:**
Una variazione di soli 50-100 basis points (0.5-1%) nell'operating margin può cambiare il fair value di un titolo del 10-20% nei modelli DCF professionali. I mercati reagiscono fortemente alle sorprese di operating margin nei risultati trimestrali.

**Leva operativa — il concetto chiave:**
Le aziende con alta leva operativa hanno molti costi fissi (affitti, stipendi, ammortamenti) e pochi costi variabili. Quando i ricavi crescono, i costi fissi rimangono stabili → il margine si espande velocemente. Quando calano, i costi fissi rimangono → il margine crolla altrettanto velocemente. Esempio: un'azienda software con 70% costi fissi che cresce del 20% vede l'operating margin espandersi dal 15% al 23% in un anno.

**Benchmark:**
- Software enterprise: 20-40%
- Healthcare: 15-30%
- Tech hardware: 10-20%
- Consumer goods branded: 15-25%
- Industriali: 8-16%
- Retail: 3-8%
- Utility: 15-25%

**GAAP vs Non-GAAP:**
Molte aziende tech pubblicano un "Non-GAAP Operating Margin" che esclude stock-based compensation (SBC) e costi one-time. Gli analisti guardano entrambi — se il gap è > 10%, l'azienda sta compensando massicciamente i dipendenti in azioni, diluendo gli azionisti.""",

    "net_margin": """**Net Margin (Margine Netto)**

Il Net Margin è la percentuale di ogni euro di ricavi che rimane come profitto finale per gli azionisti, dopo aver sottratto assolutamente tutto: costi operativi, ammortamenti, interessi sul debito e tasse.

**Formula:** Utile netto ÷ Ricavi × 100

**La cascata dei margini:**
Revenue (100%) → sottrai COGS → Gross Margin → sottrai SG&A, R&D, D&A → Operating Margin → sottrai interessi e tasse → Net Margin

**Perché è meno affidabile dell'Operating Margin:**
Il Net Margin è influenzato da variabili che dipendono dalle scelte finanziarie e fiscali, non dalla qualità del business operativo:
1. Aliquota fiscale (varia per paese, struttura societaria, crediti d'imposta)
2. Interessi passivi (dipendono dal debito, non dall'efficienza operativa)
3. Elementi non ricorrenti (plusvalenze da cessioni, svalutazioni, costi di ristrutturazione)
4. Differenze GAAP/IFRS

**Quando è utile:**
Confrontare aziende simili nello stesso paese con strutture di capitale simili. Analizzare il trend storico della stessa azienda nel tempo.

**Benchmark:**
- Software/SaaS: 15-35%
- Healthcare/Pharma: 15-25%
- Tech hardware: 10-20%
- Consumer branded: 12-20%
- Industriali: 5-12%
- Retail: 2-6%
- Banche: 20-30% (struttura diversa)
- Utility: 8-15%

**Net Margin normalizzato:**
I professionisti calcolano il Net Margin "normalizzato" su 3-5 anni, escludendo gli elementi non ricorrenti, per ottenere il margine strutturale del business.""",

    "ebitda_margin": """**EBITDA Margin (Margine EBITDA)**

L'EBITDA Margin misura la redditività operativa dell'azienda prima di ammortamenti, interessi e tasse. È lo strumento di confronto standard nel M&A e nei settori capital intensive.

**Formula:** EBITDA ÷ Ricavi × 100
**EBITDA** = Utile operativo (EBIT) + Ammortamenti tangibili (D) + Ammortamenti intangibili (A)

**Perché si usa:**
Rimuovendo ammortamenti (dipendono dalle scelte contabili e dall'età degli asset), interessi (dipendono dalla struttura del capitale) e tasse (variano per paese), permette confronti più equi tra aziende con asset di età molto diversa, con diversi livelli di debito, e in diversi paesi con aliquote fiscali diverse.

**Il grande dibattito sull'EBITDA:**
Warren Buffett e Charlie Munger lo criticano duramente. Munger ha coniato il termine "bullshit earnings" per l'EBITDA. Il motivo: gli ammortamenti non sono una finzione contabile — rappresentano il consumo reale degli asset. Se un'azienda non reinveste almeno quanto l'ammortamento, i suoi asset si deteriorano. "Does management think the tooth fairy pays for capital expenditures?" — Buffett.

**Quando l'EBITDA è utile e quando no:**
Utile per confronti M&A, settori con D&A alta, analisi cross-settoriali. Non utile come sostituto del FCF, per aziende capital intensive dove il capex supera gli ammortamenti.

**Il multiplo EV/EBITDA nel M&A:**
- Aziende mature/industriali: 6-10x
- Consumer goods: 10-15x
- Tech: 15-25x
- SaaS di qualità: 20-40x

**Benchmark dell'EBITDA Margin:**
- Software/SaaS: 25-50%
- Healthcare: 20-35%
- Telecom: 30-45%
- Industriali: 12-22%
- Retail: 5-12%""",

    "asset_turnover": """**Asset Turnover (Rotazione degli Asset)**

L'Asset Turnover misura l'efficienza con cui l'azienda usa i suoi asset per generare fatturato. È uno dei tre driver fondamentali del ROE nella decomposizione DuPont.

**Formula:** Ricavi totali annui ÷ Totale attivo medio

**Interpretazione:**
Asset Turnover di 1.5x → per ogni 1€ di asset, l'azienda genera 1.5€ di ricavi annui. Più è alto, più l'azienda "lavora" bene i suoi asset.

**Il trade-off fondamentale con i margini:**
Esiste una relazione inversa naturale tra Asset Turnover e Net Margin:
- **Alta rotazione + bassi margini:** retail, distribuzione, grande distribuzione alimentare. Guadagnano poco su ogni euro venduto ma vendono moltissimo.
- **Bassa rotazione + alti margini:** luxury, farmaceutico, software. Vendono poco in termini di rotazione ma guadagnano tantissimo su ogni vendita.

Entrambi i modelli possono generare ROA elevato: ROA = Net Margin × Asset Turnover

**Benchmark per settore:**
- Grande distribuzione: 2.5-4x
- Retail specializzato: 1.5-2.5x
- Manifatturiero: 0.8-1.5x
- Healthcare: 0.6-1.2x
- Tech hardware: 0.8-1.5x
- Software/SaaS: 0.4-1.0x (pochi asset fisici ma intangibili alti)
- Utility: 0.2-0.4x (enorme base di asset)
- Real Estate: 0.1-0.2x

**Nella decomposizione DuPont:**
ROE = Net Margin × Asset Turnover × Leva finanziaria. Un ROE in crescita guidato dall'Asset Turnover è il segnale più "pulito" di miglioramento — senza aumentare il rischio finanziario.""",

    "rule_of_40": """**Rule of 40 (Regola del 40)**

La Rule of 40 è il KPI più usato nel mondo del venture capital e del SaaS investing per valutare la salute complessiva di un'azienda tech in crescita. Bilancia crescita e profittabilità in un unico numero.

**Formula:** Tasso di crescita dei ricavi (%) + FCF Margin (%)

**La logica:**
Un'azienda tech può scegliere due strategie: (1) crescere veloce bruciando cassa (alta crescita, margini negativi), o (2) essere profittevole crescendo lentamente. La Rule of 40 dice che la somma dei due deve essere almeno 40 perché l'azienda sia considerata "di qualità".

**Esempi pratici:**
- Crescita 50%, FCF Margin −10% → Rule of 40 = 40 ✓ (accettabile)
- Crescita 20%, FCF Margin 25% → Rule of 40 = 45 ✓ (buono)
- Crescita 60%, FCF Margin 20% → Rule of 40 = 80 ✓✓ (eccellente)
- Crescita 10%, FCF Margin 5% → Rule of 40 = 15 ✗ (preoccupante)

**Scala interpretativa:**
- > 60: eccellente
- 40-60: buono
- 20-40: nella media
- < 20: preoccupante

**Quando si applica:**
Solo per aziende tech/SaaS con modello subscription o ricavi ricorrenti. Non ha senso per manifatturiero, retail, utility, finanziari.

**Limitazioni:**
Una Rule of 40 alta da sola non basta — verifica la qualità della crescita (organica vs acquisizioni) e la sostenibilità dei margini. Una crescita che decelera rapidamente con margini che non si espandono è un segnale negativo anche con Rule of 40 > 40.

**Nota su NEXUS:** calcolato come Revenue Growth (YoY) + FCF Margin. Per aziende non SaaS il valore può essere estremo o fuorviante.""",

    # ── MOMENTUM & RISK ────────────────────────────────────────
    "return_12_1m": """**Momentum 12-1 Mesi**

Il Momentum 12-1 mesi è il fattore quantitativo più studiato e documentato in letteratura accademica. Misura la performance del titolo negli ultimi 12 mesi, escludendo l'ultimo mese.

**Formula:** Rendimento percentuale dal giorno −252 al giorno −21

**Il paper fondamentale:**
Jegadeesh e Titman (1993) — "Returns to Buying Winners and Selling Losers" — Journal of Finance. I titoli che hanno performato meglio negli ultimi 6-12 mesi tendono a continuare a performare bene nei successivi 3-6 mesi. È una delle anomalie di mercato più robuste e replicate su dati internazionali.

**Perché si esclude l'ultimo mese:**
Nel brevissimo termine (1-4 settimane) esiste un effetto opposto chiamato "short-term reversal": i titoli molto saliti tendono a correggere leggermente. Escludendo l'ultimo mese si cattura il trend di medio termine senza il rumore di breve periodo.

**Perché funziona — teorie principali:**
1. **Underreaction:** gli investitori non reagiscono abbastanza rapidamente alle buone notizie
2. **Herding comportamentale:** i gestori istituzionali tendono a comprare i "winner" per mostrare performance
3. **Inertia degli analisti:** le revisioni delle stime sono gradualmente aggiornate

**Rischio del momentum — i "crash":**
Il momentum funziona bene ma crasha violentemente nelle inversioni di mercato. Nelle crisi (2008, COVID 2020) i titoli "winner" vengono venduti per coprire le perdite → il momentum si inverte bruscamente. Questo è il "momentum crash" documentato da Daniel e Moskowitz (2016).

**Nota su NEXUS:** calcolato sui dati di prezzo storici. È un fattore di conferma — non un segnale di acquisto autonomo.""",

    "volatility_252d": """**Volatilità Annualizzata (252 giorni)**

La Volatilità Annualizzata misura l'ampiezza tipica delle oscillazioni giornaliere del titolo, espressa su base annua. È la misura di rischio più usata in finanza quantitativa.

**Formula:** Deviazione standard dei rendimenti giornalieri × √252 × 100
(252 = numero approssimativo di giorni di borsa aperta in un anno)

**Cosa misura davvero:**
La volatilità misura l'incertezza del rendimento futuro, non solo il rischio di perdita. Alta volatilità = il prezzo oscilla molto in entrambe le direzioni.

**La distribuzione normale e la volatilità:**
Con volatilità del 20%: nel 68% dei casi il rendimento annuo sarà entro ±20% dalla media, nel 95% entro ±40%. Attenzione: i mercati reali hanno "fat tails" — eventi estremi più frequenti della distribuzione normale.

**Benchmark di riferimento:**
- S&P 500 (indice): 13-18% storicamente
- Blue chip large cap: 15-25%
- Tech growth (NVDA, TSLA): 35-60%
- Biotech: 50-100%+
- Utility: 10-18%

**Volatilità storica vs implicita:**
- **Storica** (quella in NEXUS): calcolata dai movimenti passati
- **Implicita** (dai prezzi delle opzioni): riflette le aspettative future del mercato. Il VIX è la volatilità implicita dell'S&P 500.

**Volatilità come opportunità:**
Alta volatilità non è sempre negativa. Crea opportunità di acquistare buone aziende a prezzi temporaneamente bassi.

**Nota su NEXUS:** calcolata sui rendimenti giornalieri degli ultimi 252 giorni di trading.""",

    "beta": """**Beta**

Il Beta misura la sensibilità del titolo ai movimenti del mercato di riferimento (tipicamente S&P 500 per i titoli USA). Quantifica il "rischio sistematico" — la parte di rischio che non si elimina con la diversificazione.

**Formula:** Covarianza(Rendimenti titolo, Rendimenti mercato) ÷ Varianza(Rendimenti mercato)

**Interpretazione:**
- **Beta = 1.0:** si muove esattamente come il mercato
- **Beta = 1.5:** amplifica i movimenti del 50% (mercato +10% → titolo +15%)
- **Beta = 0.5:** attutisce i movimenti del 50% (mercato −10% → titolo −5%)
- **Beta = 0:** nessuna correlazione con il mercato
- **Beta negativo:** si muove in direzione opposta (molto raro per azioni normali)

**Beta tipici per settore:**
- Utility: 0.3-0.6 (business difensivo)
- Consumer staples: 0.4-0.7
- Healthcare: 0.6-0.9
- Tech mature: 0.9-1.3
- Finanziari: 1.0-1.5
- Tech growth: 1.2-2.0
- Semiconduttori: 1.3-2.5 (ciclici e speculativi)
- Biotech: 1.5-3.0

**Il Beta nel CAPM (Capital Asset Pricing Model):**
Rendimento atteso = Risk Free Rate + Beta × (Market Premium) = 4% + 1.5 × 6% = 13% (per Beta 1.5 e Market Premium 6%). Il modello dice: vuoi più rischio (Beta alto)? Il mercato ti deve compensare con rendimento atteso più alto.

**Limitazioni:**
Il Beta è instabile nel tempo. Nelle crisi le correlazioni aumentano → il Beta effettivo è più alto di quello storico. Beta calcolato su S&P 500 non è adatto per titoli non USA.

**Nota su NEXUS:** calcolato come covarianza con l'indice di riferimento sugli ultimi 252 giorni.""",

    "max_drawdown_1y": """**Maximum Drawdown (Massimo Ribasso)**

Il Maximum Drawdown misura la perdita massima dal picco al minimo successivo nel periodo considerato. È la misura di rischio più intuitiva e psicologicamente rilevante.

**Formula:**
1. Per ogni giorno t, calcola il massimo valore raggiunto fino a quel giorno (running maximum)
2. Calcola la perdita: (Valore giorno t − Massimo storico) ÷ Massimo storico
3. Il Maximum Drawdown è il valore più negativo trovato

**Perché è la misura più importante dal punto di vista comportamentale:**
Non è la volatilità a far vendere gli investitori nel momento peggiore — è il drawdown. Un investitore che vede il proprio portafoglio scendere del 40% dal picco spesso vende proprio al minimo, cristallizzando la perdita.

**La matematica asimmetrica delle perdite:**
- Perdita 10% → serve +11.1% per recuperare
- Perdita 20% → serve +25.0% per recuperare
- Perdita 30% → serve +42.9% per recuperare
- Perdita 50% → serve +100% per recuperare
- Perdita 80% → serve +400% per recuperare

**Drawdown storici di riferimento:**
- S&P 500 COVID 2020: −33.9% in 33 giorni
- S&P 500 crisi 2008-09: −56.8%
- Nasdaq 2000-2002 (dot-com): −78%
- Singoli titoli tech nel 2022: spesso −60/−80%

**Nota su NEXUS:** calcolato sull'ultimo anno (252 giorni) di dati di prezzo.""",

    "sharpe_1y": """**Sharpe Ratio**

Lo Sharpe Ratio è la misura di performance aggiustata per il rischio più usata in finanza. Risponde alla domanda: quanto rendimento extra ottengo per ogni unità di rischio (volatilità) assunto?

**Formula:** (Rendimento annualizzato − Tasso Risk Free) ÷ Volatilità annualizzata

**Interpretazione:**
- Sharpe < 0: rendimento inferiore al risk-free → non vale la pena assumersi questo rischio
- Sharpe 0-0.5: mediocre
- Sharpe 0.5-1.0: accettabile
- Sharpe 1.0-1.5: buono
- Sharpe 1.5-2.0: molto buono
- Sharpe > 2.0: eccellente (difficile da mantenere nel lungo periodo)

**Sharpe dei migliori gestori della storia:**
- Jim Simons (Medallion Fund): ~2.0+ per decenni (il migliore in assoluto)
- Peter Lynch (Magellan Fund, 1977-1990): ~0.9
- Warren Buffett (Berkshire): ~0.76 su 50 anni
- S&P 500 lungo periodo: ~0.4-0.6

**Limitazioni fondamentali:**
1. Assume normalità: penalizza ugualmente volatilità positiva e negativa
2. Fat tails: sottostima il rischio in scenari estremi
3. Sensibile al periodo: su 1 anno è poco significativo statisticamente
4. Può essere "manipolato": strategie che vendono opzioni hanno Sharpe alto ma rischio catastrofico nascosto

**Nota su NEXUS:** calcolato sull'ultimo anno di dati di prezzo disponibili.""",

    "sortino": """**Sortino Ratio**

Il Sortino Ratio è una versione migliorata dello Sharpe che penalizza solo la volatilità verso il basso (le perdite), ignorando quella verso l'alto (i guadagni). È più rappresentativo del rischio reale percepito dall'investitore.

**Formula:** (Rendimento annualizzato − Tasso Risk Free) ÷ Downside Deviation
La **Downside Deviation** è la deviazione standard calcolata solo sui rendimenti inferiori alla soglia (di solito zero o il risk-free rate).

**Perché è superiore allo Sharpe:**
Lo Sharpe penalizza ugualmente un giorno con +5% e un giorno con −5%. Ma per un investitore il giorno con +5% non è un problema — è benvenuto. Il Sortino penalizza solo i giorni negativi.

**Esempio chiarificatore:**
Due portafogli con Sharpe identico di 1.0:
- Portfolio A: molti giorni con −2%, rarissimi giorni con +8% → Sortino basso (perdite frequenti)
- Portfolio B: molti giorni con +0.5%, rarissimi giorni con −0.3% → Sortino alto (perdite rare)
Il Portfolio B è chiaramente preferibile. Il Sortino lo riconosce, lo Sharpe no.

**Scala interpretativa:**
- Sortino < 1: insoddisfacente
- Sortino 1-2: buono
- Sortino > 2: ottimo
- Sortino > 3: eccellente

**Quando è particolarmente utile:**
Confrontare strategie con payoff asimmetrico (opzioni, obbligazioni convertibili), portafogli income dove le perdite sono molto più problematiche dei guadagni.

**Nota su NEXUS:** calcolato sull'ultimo anno di dati di prezzo disponibili.""",

    # ── PORTFOLIO ───────────────────────────────────────────────
    "total_ret": """**Rendimento Totale**

Il Rendimento Totale mostra la crescita o perdita percentuale complessiva del portafoglio dall'inizio del periodo analizzato, includendo variazioni di prezzo e dividendi reinvestiti.

**Formula:** (Valore finale − Valore iniziale) ÷ Valore iniziale × 100

**Rendimento totale vs rendimento di prezzo:**
- **Rendimento di prezzo:** considera solo la variazione del prezzo
- **Rendimento totale:** include i dividendi reinvestiti — è il rendimento reale dell'investitore

L'importanza dei dividendi reinvestiti è enorme nel lungo periodo grazie al compounding. Dal 1926 al 2023, circa il 40% del rendimento totale dell'S&P 500 proveniva dai dividendi reinvestiti.

**La dipendenza dal punto di partenza:**
Il rendimento totale dipende fortemente dal momento di inizio dell'analisi. Chi ha iniziato nel 2009 (fondo del mercato) avrà rendimenti straordinari. Chi ha iniziato nel 2021 (picco) avrà rendimenti deludenti. Per questo guardare sempre più periodi (1Y, 3Y, 5Y) è essenziale.

**Il compounding nel tempo:**
Un rendimento del 10% annuo composto su 30 anni moltiplica il capitale per 17.4x. Un rendimento del 8% su 30 anni moltiplica per 10.1x. La differenza del 2% annuo sembra piccola ma porta a differenze enormi nel lungo periodo.

**Nota su NEXUS:** calcolato sui dati storici del portafoglio nel periodo selezionato.""",

    "ann_ret": """**Rendimento Annualizzato (CAGR)**

Il Rendimento Annualizzato converte il rendimento totale in un tasso annuo equivalente (CAGR — Compound Annual Growth Rate). Permette confronti omogenei tra investimenti con periodi diversi.

**Formula:** (1 + Rendimento totale)^(1/anni) − 1 × 100

**Perché NON usare la media aritmetica:**
La media aritmetica semplice sovrastima sistematicamente il rendimento reale — è uno degli errori più comuni in finanza.

Esempio:
- Anno 1: +50%, Anno 2: −50%
- Media aritmetica: 0% (sembra pareggio)
- CAGR reale: (1.5 × 0.5)^(1/2) − 1 = −13.4% (perdita reale del 13.4%!)

La differenza è dovuta alla "volatility drag" — l'effetto per cui la volatilità riduce il rendimento composto.

**Benchmark storici:**
- S&P 500 (1926-2023): ~10% nominale, ~7% reale (dopo inflazione)
- MSCI World: ~9% nominale
- Obbligazioni governative USA long term: ~5% nominale
- Cash/monetario: ~2-3% (varia con i tassi)
- Inflazione USA: ~3% annuo

**Obiettivi realistici:**
- Battere l'inflazione: rendimento minimo per preservare il potere d'acquisto
- Battere il mercato (S&P 500): molto difficile — >85% dei fondi attivi non ci riesce nel lungo periodo
- 15%+ annuo per 10+ anni: classe mondiale, pochissimi ci riescono sistematicamente

**Nota su NEXUS:** calcolato come CAGR nel periodo selezionato.""",

    "ann_vol": """**Volatilità Annualizzata del Portafoglio**

La Volatilità Annualizzata del portafoglio misura l'ampiezza tipica delle oscillazioni quotidiane su base annua. Per un portafoglio, è sempre inferiore alla media ponderata delle volatilità dei singoli titoli grazie alla diversificazione.

**Formula:** Deviazione standard dei rendimenti giornalieri del portafoglio × √252 × 100

**Il beneficio matematico della diversificazione:**
Con due titoli A e B entrambi con volatilità 30% e correlazione ρ:
- ρ = +1: portafoglio 50/50 → volatilità 30% (nessun beneficio)
- ρ = 0: portafoglio 50/50 → volatilità 21.2% (riduzione del 29%!)
- ρ = −1: portafoglio 50/50 → volatilità 0% (copertura perfetta — teorica)

Questo è il principio fondamentale della portfolio theory di Markowitz (Nobel 1990).

**Range di riferimento:**
- Portafoglio molto conservativo (bond + equity): 5-10%
- Portafoglio bilanciato classico 60/40: 10-14%
- Portafoglio 100% azionario diversificato: 14-20%
- Portafoglio azionario concentrato: 20-35%

**Volatilità e orizzonte temporale:**
La volatilità si riduce nel tempo grazie al compounding. Un titolo con volatilità annua 30% ha volatilità mensile ~8.7% e settimanale ~4.2%. Più lungo è l'orizzonte, meno "pesa" la volatilità di breve periodo.

**Nota su NEXUS:** calcolata sui rendimenti giornalieri del portafoglio nel periodo selezionato.""",

    "sharpe_port": """**Sharpe Ratio del Portafoglio**

Lo Sharpe Ratio del portafoglio misura il rendimento extra (rispetto al risk-free) ottenuto per ogni unità di rischio totale assunto.

**Formula:** (Rendimento annuo portafoglio − Tasso risk-free) ÷ Volatilità annua portafoglio

**Target professionale:**
- Hedge fund top tier: Sharpe > 1.0 è l'obiettivo standard
- Fondi long-only attivi di qualità: Sharpe > 0.7
- ETF passivi: Sharpe ~0.4-0.6 (ma costi minimi)
- Portafogli retail ben gestiti: Sharpe > 0.5 è già un buon risultato

**Sharpe ratio dei gestori leggendari:**
- Jim Simons (Medallion Fund): ~2.0-2.5
- Peter Lynch (Magellan, 1977-90): ~0.9
- S&P 500 long term: ~0.4-0.5

**Come confrontarlo con il benchmark:**
Se il tuo portafoglio ha Sharpe 0.8 e l'S&P 500 nello stesso periodo ha Sharpe 0.6, stai ottenendo più rendimento per unità di rischio — stai aggiungendo valore.

**Limitazione fondamentale — i fat tails:**
Lo Sharpe assume che i rendimenti siano normalmente distribuiti. I mercati reali hanno code pesanti — eventi estremi molto più frequenti. Lo Sharpe sistematicamente sottostima il rischio in scenari estremi.

**Nota su NEXUS:** calcolato nel periodo selezionato con tasso risk-free configurato dall'utente.""",

    "sortino_port": """**Sortino Ratio del Portafoglio**

Il Sortino Ratio del portafoglio considera solo la volatilità negativa (downside deviation), ignorando le oscillazioni positive.

**Formula:** (Rendimento annuo − Risk-free) ÷ (Deviazione standard dei soli rendimenti negativi × √252)

**Perché è più rilevante dello Sharpe:**
Un investitore privato non si preoccupa quando il portafoglio sale del 5% — lo celebra. Si preoccupa quando scende del 5%. Il Sortino cattura questa asimmetria psicologica.

**Quando la differenza Sharpe-Sortino è informativa:**
- Sortino >> Sharpe: la volatilità del portafoglio è principalmente verso l'alto → ottimo segnale
- Sortino ≈ Sharpe: rendimenti abbastanza simmetrici → normale

**Scala interpretativa:**
- < 1: insoddisfacente
- 1-2: buono
- > 2: ottimo
- > 3: eccellente

**Nota su NEXUS:** calcolato nel periodo selezionato.""",

    "calmar_port": """**Calmar Ratio**

Il Calmar Ratio misura il rendimento annualizzato rispetto al maximum drawdown. È la misura di efficienza preferita dai trader sistematici e dai CTA (Commodity Trading Advisors).

**Formula:** Rendimento annualizzato ÷ |Maximum Drawdown|

**La domanda a cui risponde:**
"Per ogni punto percentuale di perdita massima che ho rischiato, quanti punti di rendimento ho guadagnato all'anno?"

**Interpretazione:**
- Calmar < 0.5: il rendimento non compensa il drawdown subito
- Calmar 0.5-1.0: accettabile
- Calmar 1.0-2.0: buono
- Calmar > 2.0: eccellente
- S&P 500 tipico: Calmar ~0.5-0.8

**Esempi:**
- Rendimento 15%, Max DD −10% → Calmar = 1.5 → ottimo
- Rendimento 20%, Max DD −40% → Calmar = 0.5 → il drawdown era enorme rispetto al rendimento

**Limitazione principale:**
Dipende fortemente dal periodo di calcolo. Calcolare sempre su periodi che includono almeno una fase di ribasso significativa.

**Nota su NEXUS:** calcolato nel periodo selezionato.""",

    "alpha_port": """**Alpha**

L'Alpha misura il rendimento "in eccesso" rispetto a quello che ci si aspetterebbe dato il rischio di mercato assunto (misurato dal Beta). È la misura della "skill" del gestore.

**Formula (Jensen's Alpha):**
Alpha = Rendimento portafoglio − [Risk-free + Beta × (Rendimento mercato − Risk-free)]

**Interpretazione:**
- Alpha > 0: il gestore ha aggiunto valore rispetto al benchmark risk-adjusted → bravura
- Alpha = 0: rendimento esattamente in linea con il rischio assunto
- Alpha < 0: sarebbe stato meglio un ETF passivo con lo stesso beta

**La grande sfida dell'alpha:**
Studi accademici sistematici mostrano che oltre l'85-90% dei fondi attivi non genera alpha positivo nel lungo periodo dopo commissioni.

**Fonti di alpha sostenibile:**
1. **Edge analitico:** analisi fondamentale superiore (il tipo più "legittimo" e sostenibile)
2. **Edge comportamentale:** sfruttare gli errori cognitivi sistematici del mercato (value, momentum)
3. **Edge informativo:** accesso a informazioni prima degli altri (legalmente)
4. **Edge strutturale:** accesso a opportunità inaccessibili agli altri (private equity, credito illiquido)

**Significatività statistica:**
Un alpha positivo su 12 mesi potrebbe essere fortuna. Servono statisticamente almeno 36-60 mesi per distinguere skill dalla fortuna.

**Nota su NEXUS:** calcolato nel periodo selezionato rispetto al benchmark scelto.""",

    "beta_port": """**Beta del Portafoglio**

Il Beta del portafoglio misura la sensibilità complessiva rispetto al mercato di riferimento (benchmark). È la media ponderata dei Beta dei singoli titoli.

**Formula:** Covarianza(Rendimenti portafoglio, Rendimenti benchmark) ÷ Varianza(Rendimenti benchmark)

**Come interpretarlo:**
- Beta = 1.0: si muove esattamente come il benchmark
- Beta = 1.3: amplifica i movimenti del 30% → più rischioso del mercato
- Beta = 0.7: attutisce i movimenti del 30% → più difensivo del mercato

**Come costruire un portafoglio a Beta target:**
Beta portafoglio = Σ (peso_i × Beta_i). Per Beta 0.8 con titoli A (Beta 1.2) e B (Beta 0.4): peso A = 50%, peso B = 50%.

**Beta e gestione tattica:**
I gestori professionali variano dinamicamente il Beta: aumentano in mercati toro, riducono in mercati orso. Questa gestione si chiama "market timing" — è nota per essere estremamente difficile da fare sistematicamente con profitto.

**Il problema del Beta nelle crisi:**
Il Beta storico è calcolato su periodi normali. Durante le crisi, le correlazioni tra titoli aumentano → il Beta effettivo è più alto di quello storico.

**Nota su NEXUS:** calcolato rispetto al benchmark selezionato nel periodo analizzato.""",

    "info_ratio_port": """**Information Ratio**

L'Information Ratio misura la capacità di generare rendimento extra rispetto al benchmark per ogni unità di rischio attivo assunto. È la misura di performance preferita dagli allocatori istituzionali.

**Formula:** (Rendimento portafoglio − Rendimento benchmark) ÷ Tracking Error
**Tracking Error** = Deviazione standard della differenza di rendimenti (portafoglio − benchmark)

**Differenza con lo Sharpe:**
- **Sharpe:** rendimento extra vs risk-free ÷ volatilità totale → efficienza assoluta
- **Information Ratio:** rendimento extra vs benchmark ÷ volatilità relativa → qualità della gestione attiva

**Interpretazione:**
- < 0: il gestore distrugge valore rispetto al benchmark
- 0-0.3: povero
- 0.3-0.5: medio
- 0.5-0.75: buono
- > 0.75: eccellente (difficile da mantenere)

**Il problema del "closet indexing":**
Molti fondi hanno Tracking Error basso (2-3%) ma addebitano commissioni da gestione attiva (1-2%). Con IR quasi certamente negativo dopo commissioni. Si comportano quasi come un ETF passivo ma costano 10 volte di più.

**Perché gli istituzionali lo usano:**
I fondi pensione valutano i gestori sull'IR perché normalizza l'alpha per il rischio attivo assunto. Un IR > 0.5 su 5+ anni è il benchmark per essere considerati eccellenti.

**Nota su NEXUS:** calcolato nel periodo selezionato rispetto al benchmark scelto.""",

    "up_capture": """**Up Capture Ratio**

L'Up Capture Ratio misura quanto dei rialzi del benchmark il portafoglio riesce a catturare nei periodi positivi.

**Formula:** Rendimento medio portafoglio nei mesi con benchmark > 0 ÷ Rendimento medio benchmark in quei stessi mesi × 100

**Interpretazione:**
- Up Capture 120%: nei mesi positivi il portafoglio guadagna il 20% in più del benchmark
- Up Capture 100%: cattura esattamente i rialzi del benchmark
- Up Capture 80%: cattura solo l'80% dei rialzi

**Il profilo ideale — letto insieme al Down Capture:**
- Up Capture > 100%, Down Capture < 100% → eccellente (cattura più dei rialzi, perde meno nei ribassi)
- Up Capture > 100%, Down Capture > 100% → aggressivo (amplifica in entrambe le direzioni)
- Up Capture < 100%, Down Capture < 100% → difensivo (attenua in entrambe le direzioni)
- Up Capture < 100%, Down Capture > 100% → pessimo (peggiora in entrambe le direzioni)

**Limitazione:** Un Up Capture elevato ottenuto con alta leva o Beta alto non è skill — è solo più rischio. L'Up Capture genuino è quello ottenuto con selezione superiore dei titoli.

**Nota su NEXUS:** calcolato nel periodo selezionato rispetto al benchmark scelto.""",

    "down_capture": """**Down Capture Ratio**

Il Down Capture Ratio misura quanto delle perdite del benchmark subisce il portafoglio nei periodi negativi per il mercato.

**Formula:** Rendimento medio portafoglio nei mesi con benchmark < 0 ÷ Rendimento medio benchmark in quei stessi mesi × 100

**Interpretazione:**
- Down Capture 60%: nei mesi negativi il portafoglio perde solo il 60% di quello che perde il benchmark
- Down Capture 100%: scende esattamente quanto il benchmark
- Down Capture 120%: scende il 20% in più del benchmark

**Perché è la metrica più importante dal punto di vista pratico:**
1. **Matematica:** perdere meno richiede meno per recuperare (perdita −30% richiede +42.9% per recuperare vs −20% che richiede +25%)
2. **Psicologia:** drawdown contenuti mantengono la disciplina — chi perde il 50% spesso vende al minimo
3. **Compounding:** preservare il capitale nelle crisi permette di comprare a prezzi bassi

**Come si ottiene un buon Down Capture:**
Selezione di aziende con business difensivi e bilanci solidi (consumer staples, healthcare), aziende con valutazioni ragionevoli (le sopravvalutate crashano di più nelle crisi), diversificazione tra settori e geografie non correlati.

**Nota su NEXUS:** calcolato nel periodo selezionato rispetto al benchmark scelto.""",

    "omega_port": """**Omega Ratio**

L'Omega Ratio è una misura di performance più completa di Sharpe e Sortino perché considera l'intera distribuzione dei rendimenti — incluse asimmetria e code pesanti.

**Formula:**
Omega(L) = Somma di tutti i guadagni sopra la soglia L ÷ Somma di tutte le perdite sotto la soglia L
La soglia L è tipicamente il tasso risk-free o zero.

**In parole semplici:** Omega = (Rendimenti buoni totali) ÷ (Rendimenti cattivi totali)

**Perché è superiore a Sharpe e Sortino:**
Sharpe e Sortino assumono che i rendimenti siano normalmente distribuiti. L'Omega non fa nessuna assunzione sulla distribuzione — usa tutti i dati reali, catturando anche asimmetria (skewness) e code pesanti (kurtosis).

**Interpretazione:**
- Omega > 1: i guadagni superano le perdite rispetto alla soglia → rendimento positivo atteso
- Omega = 1: pareggio
- Omega < 1: le perdite superano i guadagni → rendimento negativo atteso
- Omega > 1.5: buono
- Omega > 2.0: ottimo
- Omega > 3.0: eccellente

**Quando usarlo:**
Particolarmente utile per strategie con rendimenti non normali: vendita di opzioni, strategie momentum, portafogli con derivati.

**Nota su NEXUS:** calcolato nel periodo selezionato con soglia pari al tasso risk-free.""",

    "win_rate_port": """**Win Rate (Percentuale di Giorni Positivi)**

Il Win Rate misura la percentuale di giorni (o periodi) in cui il portafoglio ha chiuso in territorio positivo.

**Formula:** Numero di giorni con rendimento > 0 ÷ Totale giorni × 100

**La trappola del Win Rate — l'errore più comune:**
Un Win Rate alto NON implica necessariamente buona performance. L'unica cosa che conta è il rapporto tra la dimensione media dei guadagni e la dimensione media delle perdite.

**Esempio estremo:**
- Strategia A: Win Rate 90%, guadagni medi +0.1%, perdite medie −2.0% → perde denaro sistematicamente
- Strategia B: Win Rate 40%, guadagni medi +3.0%, perdite medie −0.5% → guadagna molto

La Strategia B è enormemente migliore nonostante vinca meno spesso.

**Il Profit Factor:**
Profit Factor = (Win Rate × Guadagno medio) ÷ ((1 − Win Rate) × Perdita media)
Profit Factor > 1 = strategia profittevole nel lungo periodo.

**Win Rate tipici per strategia:**
- Buy and hold S&P 500: ~53% giorni positivi, ~65% mesi positivi, ~75% anni positivi
- Trend following (CTA): 35-45% (pochi grandi guadagni, molte piccole perdite)
- Mean reversion / arbitraggio: 65-75% (molti piccoli guadagni, rari grandi perdite)

**Nota su NEXUS:** calcolato sui rendimenti giornalieri del portafoglio nel periodo selezionato.""",

    "ulcer_port": """**Ulcer Index**

L'Ulcer Index misura lo stress combinato di profondità e durata dei drawdown — in pratica, quanto "brucia" psicologicamente stare investiti in quel portafoglio durante le fasi negative.

**Formula:** √(Media dei quadrati di tutti i drawdown giornalieri percentuali)

**Il nome "Ulcer":**
Peter Martin lo sviluppò nel 1987 proprio perché i drawdown prolungati causano stress psicologico cronico agli investitori — come le ulcere allo stomaco. Voleva una misura che catturasse non solo la profondità del peggior ribasso (Max Drawdown) ma anche la durata della sofferenza.

**Differenza fondamentale con il Max Drawdown:**
Il Max Drawdown guarda solo al caso peggiore assoluto. L'Ulcer Index considera TUTTI i periodi di drawdown e la loro durata.

**Esempio:**
- Portfolio A: un singolo drawdown di −25% recuperato in 30 giorni → Ulcer Index basso
- Portfolio B: 8 drawdown di −10% ciascuno, ognuno durato 90 giorni → Ulcer Index alto nonostante Max Drawdown minore

**Interpretazione:**
- < 5: molto stabile
- 5-10: moderato
- 10-15: significativo
- > 15: molto stressante psicologicamente

**Nota su NEXUS:** calcolato nel periodo selezionato.""",

    "pain_ratio_port": """**Pain Ratio**

Il Pain Ratio è il rendimento annualizzato diviso l'Ulcer Index — misura il rendimento ottenuto per ogni unità di "dolore psicologico" sopportata dai drawdown.

**Formula:** Rendimento annualizzato ÷ Ulcer Index

**Perché è più robusto del Calmar Ratio:**
Il Calmar usa solo il Max Drawdown (il peggior caso assoluto). L'Ulcer Index considera tutti i drawdown e la loro durata — è una misura più completa del "disagio" reale vissuto dall'investitore nel corso del periodo.

**Interpretazione:**
- < 0.5: il rendimento non compensa il disagio dei drawdown
- 0.5-1.0: accettabile
- 1.0-2.0: buono
- > 2.0: ottimo
- > 3.0: eccellente

**Nota su NEXUS:** calcolato nel periodo selezionato.""",

    "hhi_port": """**HHI — Indice di Concentrazione (Herfindahl-Hirschman Index)**

L'HHI misura la concentrazione del portafoglio — quanto è concentrato su pochi titoli rispetto a quanto è diversificato.

**Formula:** Σ(peso_i)² × 10000
Dove peso_i è il peso decimale di ogni posizione.

**Esempio:**
- 5 titoli al 20% ciascuno: HHI = 5 × (0.20)² × 10000 = 2000
- 10 titoli al 10% ciascuno: HHI = 10 × (0.10)² × 10000 = 1000
- 1 titolo al 100%: HHI = 10000 (massima concentrazione)

**Scale di interpretazione:**
- HHI < 1000: portafoglio diversificato
- 1000-2500: concentrazione moderata
- 2500-5000: concentrazione alta
- > 5000: portafoglio molto concentrato

**Concentrazione: male o bene?**
Warren Buffett: "Diversification is protection against ignorance. It makes little sense if you know what you are doing."
La concentrazione non è intrinsecamente negativa — richiede alta conviction su ogni posizione. I migliori gestori tendono a essere concentrati (20-30 posizioni) su aziende analizzate in profondità. La diversificazione eccessiva ("diworsification") può diluire i rendimenti includendo posizioni mediocri.

**Nota su NEXUS:** calcolato sui pesi percentuali del portafoglio inserito.""",

    "tracking_error": """**Tracking Error**

Il Tracking Error misura quanto il portafoglio si discosta dal benchmark nel tempo — è la "distanza" media annua dalla performance del benchmark.

**Formula:** Deviazione standard della differenza di rendimenti giornalieri (portafoglio − benchmark) × √252 × 100

**Interpretazione:**
- TE = 0%: replica perfetta del benchmark (un ETF passivo)
- TE = 2-3%: gestione attiva "closet indexer" — si discosta poco dal benchmark
- TE = 5-8%: gestione attiva moderata
- TE = 10-15%: gestione molto attiva
- TE > 20%: portafoglio completamente slegato dal benchmark

**Il problema del "closet indexing":**
Molti fondi hanno Tracking Error bassissimo (2-3%) ma addebitano commissioni da gestione attiva (1-2%). Si comportano quasi come il benchmark ma costano come un gestore attivo. L'Information Ratio in questo caso è quasi certamente negativo.

**Relazione con l'Information Ratio:**
IR = Alpha ÷ Tracking Error. Un alto tracking error ha senso solo se genera alpha proporzionale.

**Nota su NEXUS:** calcolato nel periodo selezionato rispetto al benchmark scelto.""",

    "skew_port": """**Skewness (Asimmetria della Distribuzione)**

La Skewness misura quanto la distribuzione dei rendimenti del portafoglio si discosta dalla simmetria della distribuzione normale.

**Formula:** Terzo momento standardizzato della distribuzione dei rendimenti.

**Interpretazione:**
- Skewness = 0: distribuzione simmetrica (come la normale)
- Skewness positiva (> 0): "coda destra" più pesante — molte piccole perdite bilanciate da rare grandi vincite
- Skewness negativa (< 0): "coda sinistra" più pesante — molti piccoli guadagni con rare grandi perdite

**Per un investitore, cosa è preferibile?**
Skewness positiva è preferibile. Una distribuzione con coda destra pesante significa che le sorprese positive sono più grandi delle sorprese negative.

**Esempi di strategie con diversa skewness:**
- Skewness positiva: trend following, acquisto di opzioni call, buy and hold di titoli growth
- Skewness negativa: vendita di opzioni (raccogliere premium con rare perdite catastrofiche), carry trade — la famosa strategia "raccogliere monetine davanti a un rullo compressore"

**Nota su NEXUS:** calcolato sui rendimenti giornalieri del portafoglio nel periodo selezionato.""",

    "kurt_port": """**Kurtosis (Code della Distribuzione)**

La Kurtosis in eccesso misura lo spessore delle "code" della distribuzione dei rendimenti rispetto a una distribuzione normale.

**Formula:** Quarto momento standardizzato − 3
(Si sottrae 3 perché la distribuzione normale ha kurtosis esatta di 3, e si vuole la "kurtosis in eccesso")

**Interpretazione:**
- Kurtosis = 0: code identiche alla normale
- Kurtosis > 0 (leptokurtica): code più pesanti della normale — eventi estremi più frequenti del previsto
- Kurtosis < 0 (platikurtica): code più leggere della normale — eventi estremi più rari

**Il fatto empirico fondamentale:**
I mercati finanziari hanno QUASI SEMPRE kurtosis positiva (fat tails). Questo è documentato su tutti i mercati, tutti i periodi storici e tutti gli strumenti finanziari. Gli eventi estremi (crash, rally violenti) sono sistematicamente più frequenti di quanto il modello normale preveda.

**Implicazioni pratiche:**
Tutti i modelli che assumono normalità (VaR classico, Sharpe Ratio, ottimizzazione di Markowitz) sottostimano il rischio reale. La crisi del 2008: secondo i modelli delle banche era un evento "25 sigma" — teoricamente impossibile in miliardi di anni. In realtà era l'inevitabile conseguenza di ignorare i fat tails.

**Nota su NEXUS:** calcolato sui rendimenti giornalieri del portafoglio nel periodo selezionato.""",

    "avg_recovery": """**Tempo Medio di Recovery**

Il Tempo Medio di Recovery misura in media quanti giorni di mercato aperto impiega il portafoglio a recuperare da un drawdown e tornare al massimo precedente.

**Formula:** Media della durata (in giorni lavorativi) di tutti i periodi di drawdown "completi" nel periodo analizzato. Un periodo di drawdown è "completo" quando il portafoglio torna al massimo precedente.

**Perché è importante:**
Un drawdown non è doloroso solo per la sua profondità ma anche per quanto a lungo si rimane "sott'acqua" rispetto al massimo. Restare 3 anni sotto il proprio massimo è psicologicamente devastante anche se il drawdown non era enorme.

**Dati storici di riferimento (S&P 500):**
- Crisi 2000-2002 (dot-com): ~7 anni per recuperare in termini nominali
- Crisi 2008-2009: ~4-5 anni per recuperare
- COVID 2020: ~5 mesi per recuperare (eccezionalmente rapido)

**Come interpretarlo:**
- Recovery medio < 30 giorni: portafoglio molto resiliente
- 30-90 giorni: normale
- 90-250 giorni: lento — verifica se il business dei titoli è cambiato
- > 1 anno: molto lento — potrebbero esserci problemi strutturali

**Relazione con l'orizzonte di investimento:** Il tempo medio di recovery deve essere confrontato con il tuo orizzonte. Se investi per 2 anni ma il recovery storico è 3 anni, il portafoglio non è adatto al tuo profilo temporale.

**Nota su NEXUS:** calcolato nel periodo selezionato.""",

    "max_recovery": """**Tempo Massimo di Recovery**

Il Tempo Massimo di Recovery è il periodo più lungo che il portafoglio ha impiegato per recuperare da un drawdown nel periodo analizzato.

**Formula:** Massimo tra tutte le durate dei periodi di drawdown completi.

**Perché è importante:**
Rappresenta lo scenario peggiore storico — per quanto tempo saresti rimasto "in perdita" rispetto al tuo massimo precedente. Questo valore deve essere confrontato con il tuo orizzonte temporale di investimento.

**La domanda chiave:** "Se il prossimo drawdown dura quanto il peggiore che ho già visto, riesco a non vendere e ad aspettare il recupero?"

**Applicazione pratica:**
- Orizzonte 1 anno, Max Recovery 6 mesi: compatibile
- Orizzonte 1 anno, Max Recovery 18 mesi: incompatibile — potresti doverli liquidare in perdita
- Orizzonte 5 anni, Max Recovery 2 anni: compatibile (hai il doppio del tempo di buffer)

**Il Max Recovery e l'età dell'investitore:**
Per chi è vicino alla pensione, il Max Recovery è particolarmente critico. Se hai 62 anni e il portafoglio impiega 5 anni a recuperare dal prossimo crash, potresti dover attingere ai risparmi in fase di ribasso, cristallizzando le perdite — il cosiddetto "sequence of returns risk".

**Nota su NEXUS:** calcolato nel periodo selezionato.""",

    "var_1d": """**VaR — Value at Risk**

Il VaR stima la perdita massima che il portafoglio probabilmente non supererà in un giorno con un dato livello di confidenza statistico.

**Come si calcola in NEXUS (metodo storico):**
Ordina tutti i rendimenti giornalieri storici dal peggiore al migliore.
VaR 95% = il 5° percentile di questa distribuzione (il 5% dei giorni peggiori).
VaR 99% = il 1° percentile.

**Esempio pratico:**
VaR 95% = −1.5% su €10.000 = −€150.
Significa: nel 95% dei giorni la perdita sarà inferiore a €150.
Nell'altro 5% (circa 12 giorni lavorativi all'anno) la perdita supererà €150.

**I tre metodi di calcolo del VaR:**
1. **Parametrico (normale):** assume distribuzione normale — più semplice ma sottostima le code
2. **Storico (NEXUS):** usa la distribuzione reale osservata — più accurato, non assume normalità
3. **Monte Carlo:** simula migliaia di scenari — il più accurato ma computazionalmente intenso

**Cosa il VaR NON dice:**
Il VaR non dice nulla su quello che succede nel 5% dei casi peggiori. Un VaR di −1.5% con distribuzione normale implica perdite di −2% nei giorni peggiori. Ma con fat tails potrebbe significare −5%, −10% o anche −30% in scenari estremi.

**Per questo esiste il CVaR:**
Il CVaR (o Expected Shortfall) misura la perdita media nei giorni peggiori oltre il VaR. È la misura che la regolamentazione bancaria (Basilea III) ha adottato proprio per correggere i limiti del VaR.

**Nota su NEXUS:** calcolato con metodo storico nel periodo selezionato.""",

    "cvar": """**CVaR — Conditional Value at Risk (Expected Shortfall)**

Il CVaR misura la perdita media attesa nelle situazioni peggiori che vanno oltre il VaR. È la misura di rischio preferita dalla regolamentazione bancaria (Basilea III).

**Come si calcola:**
Media di tutti i rendimenti che sono peggiori del VaR.
CVaR 95% = media del 5% peggiore dei giorni storici.

**La differenza fondamentale con il VaR:**
- VaR 95% = −1.5%: "nel 95% dei giorni perdo meno dell'1.5%"
- CVaR 95% = −2.8%: "nei giorni peggiori (quel 5%), perdo in media il 2.8%"

Il CVaR risponde alla domanda cruciale che il VaR ignora: "Quanto perdo quando le cose vanno davvero male?"

**Perché Basilea III ha adottato il CVaR:**
Dopo la crisi del 2008, i regolatori bancari globali hanno sostituito il VaR con il CVaR (Expected Shortfall) come misura di rischio principale per le banche. Il VaR aveva fallito perché ignorava completamente cosa succedeva nel 5% degli scenari peggiori — esattamente il 2008.

**CVaR e fat tails:**
Con distribuzione normale, CVaR ≈ 1.3 × VaR. Con fat tails (come nei mercati reali), CVaR può essere 2-3× il VaR. Un CVaR molto più grande del VaR è un segnale che la distribuzione ha code pesanti.

**Come usarlo praticamente:**
Confronta sempre VaR e CVaR. Se CVaR = 2× VaR, c'è molta incertezza in coda. Per un portafoglio conservativo, CVaR dovrebbe essere < 3% su base giornaliera. Per un portafoglio aggressivo, fino al 5-6% è accettabile.

**Nota su NEXUS:** calcolato con metodo storico nel periodo selezionato.""",

    "net_debt_ebitda": """**Net Debt/EBITDA (Leva Finanziaria)**

Il Net Debt/EBITDA misura quanti anni di generazione di EBITDA sarebbero necessari per ripagare completamente il debito netto dell'azienda.

**Formula:** (Debito totale − Cassa e equivalenti) ÷ EBITDA

**Perché il debito netto e non il debito lordo:**
La cassa disponibile può essere usata immediatamente per ripagare il debito — solo il debito in eccesso rispetto alla cassa è "realmente" problematico. Un'azienda con $10B di debito e $8B di cassa ha solo $2B di debito netto reale.

**Scale di interpretazione:**
- Debito netto negativo: l'azienda ha più cassa che debito → "fortress balance sheet"
- 0-1x: indebitamento trascurabile, massima flessibilità finanziaria
- 1-2x: leva bassa e gestibile
- 2-3x: leva moderata, normale per aziende solide
- 3-4x: leva significativa, richiede EBITDA stabile
- 4-5x: leva alta, monitorare attentamente
- > 5x: leva elevata, vulnerabilità in caso di shock

**Il benchmark del private equity:**
Le operazioni di leveraged buyout (LBO) tipicamente partono con Net Debt/EBITDA di 5-7x, con l'obiettivo di ridurlo a 3-4x in 3-5 anni usando i flussi di cassa dell'azienda.

**Variazioni per settore:**
- Tech: ideale < 1x
- Healthcare: 1-3x accettabile
- Industriali: 1.5-3x normale
- Utility/Telecom: 2-4x accettabile (cash flow stabili e prevedibili)
- Real Estate: 3-6x normale (asset fisici come collaterale)
- Ciclici: meglio < 2x (EBITDA volatile)

**Trend nel tempo:** Un Net Debt/EBITDA in calo sistematico mostra che l'azienda usa i suoi flussi di cassa per ridurre il debito — segnale di salute finanziaria. In aumento senza crescita dell'EBITDA è allarmante.

**Nota su NEXUS:** calcolato come (Total Debt − Cash) ÷ EBITDA usando dati da yfinance.""",

    "revenue_cagr_3y": """**Revenue CAGR 3 Anni (Tasso di Crescita Annuo Composto dei Ricavi)**

Il Revenue CAGR a 3 anni misura il tasso di crescita annuo composto dei ricavi nell'arco di 3 anni. È la misura più affidabile della traiettoria di crescita strutturale di un'azienda.

**Formula:** (Ricavi anno finale ÷ Ricavi anno iniziale)^(1/3) − 1 × 100

**Perché il CAGR e non la crescita semplice:**
La crescita media aritmetica semplice è fuorviante perché ignora l'effetto del compounding. Esempio:
Anno 1: +50%, Anno 2: −30%, Anno 3: +40%
- Media aritmetica: (+50−30+40)÷3 = +20% (sembra ottimo)
- CAGR reale: (1.5 × 0.7 × 1.4)^(1/3) − 1 = +13.4% (molto più basso)
Il CAGR è il tasso di crescita reale che avrebbe prodotto lo stesso risultato se crescesse in modo uniforme ogni anno.

**Perché 3 anni e non 1:**
Un anno di crescita può essere casuale, stagionale o distorto da eventi non ricorrenti. Il CAGR a 3 anni elimina la volatilità annuale e mostra il trend strutturale del business.

**Benchmark per settore:**
- Tech/Software (growth): CAGR > 25% eccellente, 15-25% buono, 10-15% nella media
- Healthcare: > 10% eccellente, 7-10% buono
- Consumer: > 8% eccellente, 5-8% buono
- Industriali: > 7% eccellente, 4-7% buono
- Utility/Telecom: > 4% buono, 2-4% nella media

**La legge dei grandi numeri:**
Man mano che un'azienda cresce, diventa sempre più difficile mantenere alti tassi di crescita. Amazon a $1B di ricavi poteva crescere del 50%. A $500B è matematicamente molto più difficile. Il CAGR deve essere sempre contestualizzato rispetto alle dimensioni dell'azienda.

**Qualità della crescita:**
Non tutta la crescita è uguale. Crescita organica (nuovi clienti, nuovi prodotti) > crescita acquisitiva (comprare altre aziende). Crescita dei ricavi ricorrenti (SaaS, abbonamenti) > crescita dei ricavi transazionali (vendite one-shot).

**Nota su NEXUS:** calcolato dai dati annuali di yfinance.""",

    "monte_carlo_port": """**Simulazione Monte Carlo**

La Simulazione Monte Carlo è un metodo computazionale che genera migliaia di possibili percorsi futuri del portafoglio per stimare la distribuzione dei possibili risultati.

**Come funziona in NEXUS:**
1. Calcola i rendimenti storici giornalieri di ogni titolo nel portafoglio
2. Calcola la matrice di covarianza (che cattura le correlazioni tra i titoli)
3. Per ogni simulazione, genera 252 giorni di rendimenti casuali ma correlati tra loro secondo la struttura storica
4. Calcola il valore finale del portafoglio per ogni simulazione
5. Ripete 5000 volte → ottieni 5000 possibili "futuri" del portafoglio

**Come leggere i percentili:**
- P5: nel 5% degli scenari più negativi, il portafoglio varrà meno di questo
- P50: scenario mediano (metà dei risultati sono migliori, metà peggiori)
- P95: nel 5% degli scenari migliori

**Differenza tra P50 e rendimento atteso:**
La media (rendimento atteso) è sempre maggiore del mediano (P50) quando i rendimenti hanno skewness positiva. Il P50 rappresenta lo scenario "in cui la metà dei risultati possibili sono migliori di questo e metà peggiori".

**La limitazione fondamentale:**
La simulazione assume che il futuro abbia la stessa struttura statistica del passato. Questo fallisce in presenza di cambiamenti strutturali del business, shock di mercato senza precedenti storici, cambiamenti nei regimi di correlazione (le correlazioni aumentano nelle crisi).

**Come usarla correttamente:**
Usa la Monte Carlo per capire l'ampiezza dell'incertezza e pianificare scenari, non come previsione del futuro. La probabilità di profitto e le perdite nei percentili bassi sono le informazioni più utili.

**Nota su NEXUS:** calcolato nel periodo e con il numero di simulazioni selezionati.""",

    "efficient_frontier": """**Frontiera Efficiente di Markowitz**

La Frontiera Efficiente è il concetto fondamentale della Modern Portfolio Theory (MPT), sviluppata da Harry Markowitz nel 1952 (Nobel per l'Economia 1990).

**Il concetto base:**
Per ogni livello di rischio (volatilità), esiste un portafoglio che massimizza il rendimento atteso. L'insieme di questi portafogli ottimali forma la "frontiera efficiente". Nessun portafoglio razionale dovrebbe stare sotto questa frontiera — significherebbe accettare più rischio per meno rendimento, o meno rendimento per lo stesso rischio.

**Come si costruisce:**
Per ogni target di rendimento: (1) minimizza la varianza del portafoglio usando la matrice di covarianza, (2) soggetto a: pesi sommano a 1, rendimento atteso = target, pesi ≥ 0. Ripetendo per tutti i livelli di rendimento si ottiene la curva della frontiera.

**I portafogli speciali sulla frontiera:**
- **Minimum Variance Portfolio (MVP):** il portafoglio meno volatile di tutti quelli sulla frontiera
- **Maximum Sharpe Portfolio (Tangency Portfolio):** il portafoglio con il miglior Sharpe Ratio
- **Maximum Return Portfolio:** massimo rendimento possibile con pesi non negativi

**Critiche e limitazioni pratiche:**
1. Sensibilità agli input: piccole variazioni nelle stime di rendimento atteso producono grandi variazioni nei pesi ottimali
2. Rendimenti storici ≠ rendimenti futuri
3. Correlazioni non stabili: nelle crisi le correlazioni aumentano, vanificando i benefici della diversificazione
4. Nessun transaction cost nella teoria

**Come usarla in NEXUS:**
La frontiera è uno strumento di riflessione, non un oracolo. Usala per capire il trade-off rendimento/rischio del tuo portafoglio attuale rispetto ai portafogli ottimali teorici.

**Nota su NEXUS:** calcolata con ottimizzazione quadratica sui rendimenti storici del periodo selezionato.""",

    "corr_matrix": """**Matrice di Correlazione**

La Matrice di Correlazione mostra il coefficiente di correlazione lineare di Pearson tra ogni coppia di titoli del portafoglio, calcolato sulla serie storica dei rendimenti giornalieri.

**Formula:**
Per ogni coppia (A, B): ρ(A,B) = Covarianza(A,B) ÷ (Deviazione standard A × Deviazione standard B)
Il risultato va da −1 a +1.

**Interpretazione dei valori:**
- +1.0: correlazione perfetta positiva — si muovono identicamente (nessun beneficio di diversificazione)
- +0.7 a +0.9: alta correlazione — poca diversificazione
- +0.4 a +0.7: correlazione moderata — qualche beneficio di diversificazione
- 0 a +0.4: bassa correlazione — buona diversificazione
- Negativo: si muovono in direzioni opposte — eccellente diversificazione (raro tra azioni)

**Perché la diversificazione funziona matematicamente:**
Con due titoli A e B ugualmente pesati e correlazione ρ = 0 (indipendenti): la volatilità del portafoglio è √[(σA² + σB²) / 4]. Se σA = σB = 20%: volatilità portafoglio = 14.1% (riduzione del 30% rispetto ai singoli titoli!).

**Il problema delle correlazioni nelle crisi:**
In condizioni normali, molti titoli hanno correlazioni moderate (0.3-0.6). Nelle crisi finanziarie, le correlazioni tendono ad avvicinarsi a 1 perché tutti i titoli vengono venduti indiscriminatamente. La diversificazione funziona meno proprio quando servirebbe di più.

**Nota su NEXUS:** calcolata sui rendimenti giornalieri del periodo selezionato.""",

    "risk_contrib": """**Contributo al Rischio**

Il Contributo al Rischio misura quanta parte della volatilità totale del portafoglio è "responsabilità" di ogni singolo titolo, tenendo conto non solo del peso ma anche della volatilità e delle correlazioni.

**Come si calcola:**
Per ogni titolo i: Risk Contribution_i = peso_i × (Covarianza(titolo_i, portafoglio) ÷ Varianza totale portafoglio)

**La differenza fondamentale dal semplice peso:**
Un titolo al 5% del portafoglio potrebbe contribuire al 15% del rischio totale se ha volatilità molto più alta degli altri titoli, o è altamente correlato con molti altri titoli del portafoglio.
Un titolo al 20% potrebbe contribuire solo al 10% del rischio se ha volatilità bassa o è negativamente correlato con gli altri titoli.

**Risk Parity — un approccio alternativo:**
Alcuni gestori costruiscono portafogli dove ogni titolo contribuisce UGUALMENTE al rischio totale (invece di avere pesi uguali). Questo approccio, detto "Risk Parity", è usato da fondi come Bridgewater e AQR.

**Applicazione pratica:**
1. Calcola il Risk Contribution di ogni titolo
2. Confronta con il suo peso nel portafoglio
3. Se Risk Contribution >> peso: considera di ridurre quella posizione
4. Se Risk Contribution << peso: quel titolo è un buon diversificatore

**Nota su NEXUS:** calcolato con metodo Component VaR nel periodo selezionato.""",

    "rolling_metrics": """**Metriche Rolling**

Le Metriche Rolling calcolano gli indicatori di performance e rischio su una finestra mobile che avanza nel tempo (tipicamente 252 giorni lavorativi = 1 anno), mostrando come cambiano nel corso del periodo analizzato.

**Come funziona:**
Invece di calcolare lo Sharpe Ratio sull'intero periodo (che produce un unico numero), il calcolo rolling: (1) prende i primi 252 giorni → calcola Sharpe → plotta il punto, (2) avanza di 1 giorno → calcola Sharpe → plotta il punto, (3) ripete fino alla fine → produce una serie temporale dello Sharpe.

**Cosa rivela che la statistica aggregata non mostra:**
- Periodi di forza e debolezza: un portafoglio con Sharpe 0.8 su 5 anni potrebbe avere avuto Sharpe 1.5 per 3 anni e 0.0 per 2 anni — informazione persa nella media
- Stabilità della performance: un gestore con rolling Sharpe stabile è più affidabile di uno con Sharpe volatile
- Regime changes: cambiamenti nel profilo di rischio/rendimento nel tempo

**Le tre metriche rolling principali in NEXUS:**
1. **Rolling Sharpe:** mostra se il rapporto rischio/rendimento migliora o peggiora nel tempo
2. **Rolling Volatilità:** mostra i periodi di alta e bassa turbolenza del portafoglio
3. **Rolling Beta:** mostra come cambia la sensibilità al mercato nel tempo

**Come interpretare i pattern:**
- Rolling Sharpe in trend crescente: il portafoglio migliora nel tempo → ottimo
- Rolling Sharpe in trend decrescente: il portafoglio perde efficienza → analizzare le cause
- Rolling Volatility spike: identifica i periodi di crisi e come il portafoglio ha reagito

**Nota su NEXUS:** calcolato con finestra mobile di 252 giorni nel periodo selezionato.""",

    "qq_plot": """**Q-Q Plot (Quantile-Quantile Plot)**

Il Q-Q Plot è uno strumento diagnostico grafico che confronta la distribuzione empirica dei rendimenti del portafoglio con una distribuzione teorica di riferimento (solitamente la normale).

**Come si costruisce:**
1. Ordina i rendimenti osservati dal più piccolo al più grande
2. Calcola i quantili teorici corrispondenti della distribuzione normale
3. Plotta i punti: asse X = quantili teorici normali, asse Y = rendimenti osservati
4. Disegna la linea diagonale (y = x) che rappresenta la corrispondenza perfetta con la normale

**Come si legge:**
- Punti sulla diagonale: i rendimenti seguono la distribuzione normale
- Punti SOPRA la diagonale nelle code: fat tails positivi (guadagni estremi più frequenti)
- Punti SOTTO la diagonale nelle code: fat tails negativi (perdite estreme più frequenti)
- Forma a "S": distribuzione con code pesanti su entrambi i lati (leptokurtica)

**Il pattern più comune nei mercati finanziari:**
Quasi tutti i portafogli azionari mostrano la forma a "S" con entrambe le code pesanti — guadagni estremi e perdite estreme più frequenti di quanto previsto dalla normale. La coda sinistra (perdite estreme) è solitamente più accentuata.

**Implicazioni pratiche:**
Se il Q-Q plot mostra fat tails significativi: il VaR calcolato con metodo parametrico (normale) sottostima il rischio reale → usa il VaR storico; lo Sharpe Ratio è meno rappresentativo → usa il Sortino o l'Omega; la simulazione Monte Carlo con distribuzione normale è ottimistica → usa bootstrap storico.

**Nota su NEXUS:** visualizzato nel periodo selezionato.""",

    "stress_test": """**Stress Test**

Lo Stress Test simula l'impatto che eventi storici estremi avrebbero avuto sul portafoglio attuale, basandosi sui movimenti del mercato durante queste crisi e sul Beta del portafoglio.

**Come si calcola in NEXUS:**
Perdita stimata = Calo del mercato durante la crisi × Beta del portafoglio
Esempio: COVID crash 2020 → mercato −33.9%, Beta portafoglio 1.2 → perdita stimata = −40.7%

**Gli scenari storici inclusi:**
- **Grande Recessione 2008-09:** −56.8% per S&P 500 (crisi subprime, crollo Lehman Brothers)
- **COVID Crash Marzo 2020:** −33.9% in soli 33 giorni di borsa (il più rapido crash della storia)
- **Bear Market 2022:** −19.4% (inflazione + rialzo tassi Fed)
- **Bolla Dot-com 2000-02:** −49.1% in 2.5 anni
- **Flash Crash Agosto 2015:** −11.2% in pochi giorni
- **Crisi Europea 2011:** −19.4%

**Limitazioni importanti:**
1. Il Beta non è stabile: nelle crisi il Beta di molti titoli aumenta → le perdite reali potrebbero essere peggiori
2. Le correlazioni cambiano: asset che sembrano decorrelati si correlano nelle crisi
3. Crisi future ≠ crisi passate: ogni crisi è diversa

**Come usarlo correttamente:**
Non usarlo per calcolare la perdita esatta — è una stima approssimativa. Usalo per fare questa domanda: "Se perdessi il 40% del mio portafoglio, potrei far fronte finanziariamente e psicologicamente?" Se la risposta è no, il portafoglio è troppo rischioso per il tuo profilo.

**Nota su NEXUS:** calcolato rispetto al benchmark selezionato.""",

    "up_down_capture": """**Up/Down Capture — Profilo di Asimmetria del Portafoglio**

Up Capture e Down Capture insieme descrivono il profilo completo di asimmetria del portafoglio rispetto al benchmark — come si comporta nei mercati rialzisti vs ribassisti.

**Il portafoglio ideale:**
Up Capture > 100% + Down Capture < 100%
Cattura più dei rialzi e meno dei ribassi del benchmark — la definizione di buona gestione attiva.

**I quattro profili possibili:**
1. **Aggressivo** (Up >100%, Down >100%): amplifica i movimenti in entrambe le direzioni. Tipico di portafogli ad alto Beta, small cap, settori ciclici. In mercati toro eccelle, in mercati orso soffre molto.
2. **Difensivo** (Up <100%, Down <100%): attenua i movimenti in entrambe le direzioni. Tipico di portafogli con utility, consumer staples. Perde parte dei rialzi ma protegge nei ribassi.
3. **Ideale — "Asimmetrico positivo"** (Up >100%, Down <100%): il portafoglio del sogno. Difficile da ottenere sistematicamente. I migliori gestori value buying quality at discount lo raggiungono nel lungo periodo.
4. **Peggiore — "Asimmetrico negativo"** (Up <100%, Down >100%): perde parte dei rialzi e amplifica i ribassi. In questo caso un ETF passivo avrebbe fatto meglio.

**L'aritmetica che favorisce il Down Capture basso:**
Un portafoglio che perde il 20% in una crisi (contro il −30% del benchmark) deve recuperare il 25% invece del 43%. Il capitale risparmiato nei ribassi compone nel tempo.

**Nota su NEXUS:** calcolato nel periodo selezionato rispetto al benchmark scelto.""",
}


# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#94A3B8", size=11),
    xaxis=dict(gridcolor="#162038", showgrid=True, zeroline=False),
    yaxis=dict(gridcolor="#162038", showgrid=True, zeroline=False),
    margin=dict(l=40, r=20, t=40, b=40),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#162038"),
)

def fmt(val, prefix="", suffix="", decimals=2, billions=False):
    if val is None:
        return "N/A"
    if isinstance(val, str):
        return val
    if isinstance(val, float) and np.isnan(val):
        return "N/A"
    try:
        if billions:
            return f"{prefix}{round(float(val)/1e9, 2)}B{suffix}"
        return f"{prefix}{round(float(val), decimals)}{suffix}"
    except:
        return "N/A"

def color_val(val, good_above=None, bad_below=None):
    if val is None:
        return "#94A3B8"
    if good_above and val >= good_above:
        return "#7C9BFF"
    if bad_below and val <= bad_below:
        return "#8C96A8"
    return "#E2E8F0"

def metric_html(label, value, sub="", tooltip_key=None, key_metric=False):
    """Card metrica senza pulsante info — usare metric_with_popover per avere la ℹ️"""
    sub_html = f"<div class='metric-sub'>{sub}</div>" if sub else ""
    if key_metric:
        style = """position:relative;background:linear-gradient(135deg,#0D1320,#111A2C);
            border:1.5px solid rgba(99,132,255,0.5);border-radius:10px;
            box-shadow:0 0 12px rgba(99,132,255,0.12), inset 0 0 20px rgba(99,132,255,0.03);"""
        badge = '<div style="position:absolute;top:5px;right:6px;font-size:0.55rem;color:#6384FF;letter-spacing:0.5px;font-weight:700;opacity:0.8;">KEY</div>'
    else:
        style = ""
        badge = ""
    return f"""<div class="metric-box" style="{style}">{badge}<div class="metric-label">{label}</div><div class="metric-value">{value}</div>{sub_html}</div>"""

def metric_with_popover(label, value, sub="", tooltip_key=None, key_metric=False):
    """Carta metrica: davanti il valore, cliccandola si gira e dietro c'è formula e spiegazione completa (scorre dentro la carta)."""
    from modules.nexus_formula import metric_card
    metric_card(label, value, sub, TOOLTIPS.get(tooltip_key, "") if tooltip_key else "", tooltip_key, key_metric)

def _guida(k, titolo="Guida a questa scheda", extra=()):
    """Carte-guida in cima alla scheda (hanno sostituito la pagina Glossario)."""
    try:
        from modules.guide_testi import GUIDE
        from modules.nexus_formula import guide_cards, _split_title
        items = list(GUIDE.get(k, []))
        for kk in extra:
            t, b = _split_title(TOOLTIPS.get(kk, ""))
            if b:
                items.append((t or kk, b))
        guide_cards(items, titolo)
    except Exception:
        pass

def score_color(score):
    if score is None or np.isnan(score):
        return "#888"
    if score >= 75: return "#7C9BFF"
    if score >= 60: return "#A9BCFF"
    if score >= 45: return "#E3A857"
    if score >= 30: return "#FF9F43"
    return "#8C96A8"

# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown(f"""
    <div style="text-align:center; padding: 20px 0 10px 0;">
        <div style="font-size:1.8rem; font-weight:700; color:#6384FF; letter-spacing:3px;">NEXUS</div>
        <div style="font-size:0.7rem; color:#475569; letter-spacing:2px; text-transform:uppercase;">Equity Research Platform</div>
    </div>
    <hr style="border-color:#162038; margin: 10px 0 20px 0;">
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigazione",
        ["🔍 Analisi Singolo Titolo", "💼 Portfolio Lab", "📉 NEXUS Flow"],
        label_visibility="collapsed", key="nexus_page"
    )

    st.markdown("<hr style='border-color:#162038; margin: 20px 0;'>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.7rem; color:#475569; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>Impostazioni</div>", unsafe_allow_html=True)
    force_refresh = st.checkbox("Forza aggiornamento dati", value=False)
    if st.button("🔄 Cambia Ticker", use_container_width=True):
        for key in ["nexus_ticker","nexus_data"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()


# ══════════════════════════════════════════════════════════════
#  PAGINA 1 — ANALISI SINGOLO TITOLO
# ══════════════════════════════════════════════════════════════

if page == "🔍 Analisi Singolo Titolo":

    # ── CSS AGGIUNTIVO ────────────────────────────────────
    st.markdown("""
    <style>
    .ticker-hero {
        background: linear-gradient(135deg, #0A1120 0%, #0B101C 50%, #0A1120 100%);
        border: 1px solid #162038;
        border-radius: 16px;
        padding: 28px 32px;
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
    }
    .ticker-hero::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, #6384FF, transparent);
    }
    .score-ring {
        width: 90px; height: 90px;
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        flex-direction: column;
        border: 3px solid;
        font-family: 'JetBrains Mono', monospace;
    }
    .pillar-pill {
        background: #0F1626;
        border: 1px solid #162038;
        border-radius: 10px;
        padding: 12px 16px;
        text-align: center;
        transition: all 0.2s;
        cursor: default;
    }
    .pillar-pill:hover { border-color: #6384FF; transform: translateY(-2px); }
    .data-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.82rem;
    }
    .data-table th {
        background: #0F1626;
        color: #475569;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        padding: 10px 14px;
        text-align: left;
        border-bottom: 1px solid #162038;
    }
    .data-table td {
        padding: 9px 14px;
        border-bottom: 1px solid #0B101C;
        color: #E2E8F0;
        font-family: 'JetBrains Mono', monospace;
    }
    .data-table tr:hover td { background: #0F1626; }
    .flag-red {
        background: rgba(140,150,168,0.07);
        border: 1px solid rgba(140,150,168,0.25);
        border-left: 3px solid #8C96A8;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .flag-green {
        background: rgba(124,155,255,0.07);
        border: 1px solid rgba(124,155,255,0.25);
        border-left: 3px solid #7C9BFF;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    /* ── INFO TOOLTIP ── */
    .info-wrap {
        position: absolute;
        top: 6px;
        right: 6px;
        z-index: 999;
    }
    .info-btn {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 16px;
        height: 16px;
        background: #162038;
        border-radius: 50%;
        font-size: 0.62rem;
        color: #94A3B8;
        font-weight: 900;
        font-family: Arial, sans-serif;
        cursor: help;
        line-height: 1;
        transition: background 0.2s;
    }
    .info-btn:hover { background: #6384FF; color: #000; }
    .info-tooltip {
        display: none;
        position: absolute;
        top: 22px;
        right: 0;
        width: 280px;
        background: #0A0F1A;
        border: 1px solid #1E2A46;
        border-radius: 10px;
        padding: 14px 16px;
        font-size: 0.75rem;
        color: #94A3B8;
        line-height: 1.6;
        z-index: 9999;
        box-shadow: 0 10px 40px rgba(0,0,0,0.6);
        font-family: 'Inter', sans-serif;
        font-weight: 400;
    }
    .info-wrap:hover .info-tooltip { display: block; }
    .info-wrap.active .info-tooltip { display: block !important; }
    .info-tooltip::before {
        content: '';
        position: absolute;
        top: -6px;
        right: 6px;
        width: 10px;
        height: 10px;
        background: #0A0F1A;
        border-left: 1px solid #1E2A46;
        border-top: 1px solid #1E2A46;
        transform: rotate(45deg);
    }
    </style>
    """, unsafe_allow_html=True)

    # ── SEARCH BAR ────────────────────────────────────────
    def _load_ticker(tk):
        tk = tk.strip().upper()
        if st.session_state.get("nexus_ticker") != tk:
            st.session_state.pop("nexus_data", None)
        with st.spinner(f"Scaricamento dati per {tk}..."):
            d = fetch_all(tk, force_refresh=force_refresh)
        if not d or not d.get("info") or not d.get("prices"):
            return False
        d["info"] = fix_dividend_yield(dict(d["info"]))
        st.session_state["nexus_ticker"] = tk
        st.session_state["nexus_data"] = d
        st.session_state.pop("nexus_cands", None)
        return True


    col_s, col_b = st.columns([5,1])
    with col_s:
        ticker_input = st.text_input("Ticker", placeholder="Ticker o nome della società (es. AAPL, ENI.MI, ASML, SK Hynix, Ferrari)...",
                                     label_visibility="collapsed", key="ticker_input")
    with col_b:
        search_btn = st.button("🔍 Analizza", use_container_width=True)

    if ticker_input and search_btn:
        _q = ticker_input.strip()
        if looks_like_name(_q):
            _c = ticker_search(_q)
            if len(_c) == 1:
                _load_ticker(_c[0][0])
            elif _c:
                st.session_state["nexus_cands"] = (_q, _c)
            else:
                st.error(f"Nessun titolo trovato per «{_q}».")
        elif not _load_ticker(_q):
            _c = ticker_search(_q)
            if _c:
                st.session_state["nexus_cands"] = (_q, _c)
            else:
                st.error(f"Ticker «{_q.upper()}» non trovato e nessun titolo simile. Per i titoli esteri aggiungi il suffisso "
                         "di borsa (es. ENI.MI, SAP.DE, 000660.KS) oppure scrivi il nome della società.")
                st.stop()

    if st.session_state.get("nexus_cands"):
        _q, _c = st.session_state["nexus_cands"]
        st.markdown(f"<div style='font-size:0.85rem;color:#94A3B8;margin:4px 0 8px'>Risultati per «{_q}»: scegli il titolo "
                    "(stessa società quotata su più borse = stesso titolo in valute diverse; di solito conviene la borsa principale).</div>",
                    unsafe_allow_html=True)
        _cols = st.columns(4)
        for _i, (_s, _n, _e, _t) in enumerate(_c[:8]):
            with _cols[_i % 4]:
                if st.button(f"{_s} · {_n[:26]}" + (f" · {_e}" if _e else ""), key=f"cand_{_s}", use_container_width=True):
                    if _load_ticker(_s):
                        st.rerun()
                    else:
                        st.error(f"Dati non disponibili per {_s}.")

    if "nexus_data" not in st.session_state:
        st.info("Inserisci un ticker e clicca Analizza per iniziare.")
        st.stop()

    ticker  = st.session_state["nexus_ticker"]
    data    = st.session_state["nexus_data"]
    info    = data["info"]
    metrics = data["metrics"]
    prices  = data["prices"]
    fin     = data["financials"]
    CUR  = cur_symbol(info.get("currency"))                                   # valuta di quotazione
    CURF = cur_symbol(info.get("financial_currency") or info.get("currency"))  # valuta del bilancio

    # Score assoluto basato su soglie settoriali
    abs_scores = compute_absolute_score(data)
    has_scores = abs_scores.get("final_score") is not None

    class ScoreRow:
        def __init__(self, d):
            self._d = d
        def get(self, key, default=None):
            return self._d.get(key, default)

    row_scores = ScoreRow(abs_scores)
    final_score = abs_scores.get("final_score")

    price      = info.get("current_price") or 0
    prev_close = info.get("previous_close") or price
    chg_pct    = round((price - prev_close) / prev_close * 100, 2) if prev_close else 0
    chg_color  = "#7C9BFF" if chg_pct >= 0 else "#8C96A8"
    arrow      = "▲" if chg_pct >= 0 else "▼"
    mc         = info.get("market_cap") or 0
    ev         = info.get("enterprise_value") or 0
    w52h       = info.get("week52_high") or 0
    w52l       = info.get("week52_low") or 0
    dist_52h   = round((price/w52h-1)*100, 1) if w52h else None
    dist_52l   = round((price/w52l-1)*100, 1) if w52l else None

    rec = (info.get("recommendation") or "N/A").upper()
    rec_color = {"STRONG_BUY":"#7C9BFF","BUY":"#A9BCFF","HOLD":"#E3A857",
                    "UNDERPERFORM":"#FF9F43","SELL":"#8C96A8"}.get(rec, "#94A3B8")

    
    sc_color = score_color(final_score) if final_score else "#888"
    sig_label, sig_color = get_signal_label(final_score) if final_score else ("N/A","#888")

    # ── HERO HEADER ──────────────────────────────────
    st.markdown(f"""
    <div class="ticker-hero">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:20px;">
            <div style="flex:1; min-width:250px;">
                <div style="font-size:0.72rem; color:#475569; text-transform:uppercase; letter-spacing:2px; margin-bottom:6px;">
                    {info.get('exchange','N/A')} · {info.get('sector','N/A')} · {info.get('industry','N/A')} · {info.get('country','N/A')}
                </div>
                <div style="font-size:2rem; font-weight:700; color:#E2E8F0; line-height:1.1;">{info.get('name', ticker)}</div>
                <div style="font-size:0.85rem; color:#475569; margin-top:4px; font-family:'JetBrains Mono',monospace;">{ticker} · {info.get('currency','USD')}</div>
                <div style="margin-top:16px; display:flex; gap:20px; flex-wrap:wrap;">
                    <div>
                        <div style="font-size:0.65rem; color:#475569; text-transform:uppercase; letter-spacing:1px;">Prezzo</div>
                        <div style="font-size:1.8rem; font-weight:700; color:#E2E8F0; font-family:'JetBrains Mono',monospace;">{CUR}{fmt(price)}</div>
                        <div style="color:{chg_color}; font-weight:600; font-size:0.95rem;">{arrow} {abs(chg_pct)}%</div>
                    </div>
                    <div>
                        <div style="font-size:0.65rem; color:#475569; text-transform:uppercase; letter-spacing:1px;">Market Cap</div>
                        <div style="font-size:1.1rem; font-weight:600; color:#E2E8F0; font-family:'JetBrains Mono',monospace;">{CUR}{fmt(mc/1e9, decimals=1)}B</div>
                        <div style="font-size:0.72rem; color:#475569;">EV: {CUR}{fmt(ev/1e9, decimals=1)}B</div>
                    </div>
                    <div>
                        <div style="font-size:0.65rem; color:#475569; text-transform:uppercase; letter-spacing:1px;">52W Range</div>
                        <div style="font-size:0.9rem; font-weight:600; color:#E2E8F0; font-family:'JetBrains Mono',monospace;">{CUR}{fmt(w52l)} – {CUR}{fmt(w52h)}</div>
                        <div style="font-size:0.72rem; color:{chg_color};">vs High: {dist_52h}% · vs Low: +{dist_52l}%</div>
                    </div>
                    <div>
                        <div style="font-size:0.65rem; color:#475569; text-transform:uppercase; letter-spacing:1px;">Consensus</div>
                        <div style="font-size:1rem; font-weight:700; color:{rec_color};">{rec}</div>
                        <div style="font-size:0.72rem; color:#475569;">{info.get('number_of_analysts','N/A')} analisti · Target: {CUR}{fmt(info.get('target_mean_price'))}</div>
                    </div>
                </div>
            </div>
            <div style="display:flex; flex-direction:column; align-items:center; gap:12px;">
                <div class="score-ring" style="border-color:{sc_color}; width:100px; height:100px;">
                    <div style="font-size:1.8rem; font-weight:700; color:{sc_color};">{fmt(final_score, decimals=0) if final_score else 'N/A'}</div>
                    <div style="font-size:0.55rem; color:#475569; text-transform:uppercase; letter-spacing:1px;">/ 100</div>
                </div>
                <div style="background:{sig_color}22; border:1px solid {sig_color}; color:{sig_color}; padding:5px 16px; border-radius:50px; font-weight:700; font-size:0.78rem; letter-spacing:1px;">{sig_label}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── STRUMENTI: qualità dei dati · tear sheet ──
    _dq = data_quality(data)
    _fc = info.get("financial_currency")
    st.markdown("""<style>
    [data-testid="stPopover"] button {background:#0B101C !important;color:#E2E8F0 !important;border:1px solid #162038 !important;}
    [data-testid="stPopover"] button p {color:#E2E8F0 !important;}
    [data-testid="stPopover"] button:hover {border-color:#6384FF !important;}
    </style>""", unsafe_allow_html=True)
    _tb1, _tb2, _tb4 = st.columns([3.0, 1.2, 1.3])
    with _tb1:
        st.markdown("<div style='display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding-top:6px'>" + quality_badge(_dq)
                    + f"<span style='font-size:0.74rem;color:#64748B'>Prezzi in {info.get('currency', 'USD')}"
                    + (f" · bilancio in {_fc}" if _fc and _fc != info.get("currency") else "") + "</span></div>", unsafe_allow_html=True)
    with _tb2:
        with st.popover("🔎 Controllo dati", use_container_width=True):
            render_quality_details(_dq)
    with _tb4:
        _ts_key = f"tearsheet_{ticker}"
        if st.session_state.get(_ts_key):
            st.download_button("⬇️ Scarica PDF", st.session_state[_ts_key], file_name=f"NEXUS_{ticker}_report.pdf",
                               mime="application/pdf", use_container_width=True, key=f"dl_{_ts_key}")
        elif st.button("📄 Report PDF", use_container_width=True, key=f"btn_{_ts_key}"):
            try:
                from modules.report_pro import prepare as _ts_prepare
                with st.spinner("Preparo il report (valutazione, bilanci, concorrenti)…"):
                    st.session_state[_ts_key] = _ts_prepare(ticker, data, abs_scores)
                st.rerun()
            except Exception as _e:
                st.error(f"Report non disponibile: {_e}")
        _ts1 = f"scheda1_{ticker}"
        if st.session_state.get(_ts1):
            st.download_button("⬇️ Scheda 1 pagina", st.session_state[_ts1], file_name=f"NEXUS_{ticker}_scheda.pdf",
                               mime="application/pdf", use_container_width=True, key=f"dl_{_ts1}")
        elif st.button("🗒️ Scheda 1 pagina", use_container_width=True, key=f"btn_{_ts1}",
                       help="Sintesi del titolo in una sola pagina: prezzo, valutazione, fondamentali, rischio, punti a favore e contro."):
            try:
                from modules.tearsheet import prepare as _one_prepare
                with st.spinner("Preparo la scheda…"):
                    st.session_state[_ts1] = _one_prepare(ticker, data, abs_scores)
                st.rerun()
            except Exception as _e:
                st.error(f"Scheda non disponibile: {_e}")

    # ── PILLAR SCORES ─────────────────────────────────
    if has_scores:
        c1,c2,c3,c4,c5 = st.columns(5)
        for col, key, label, tip in zip(
            [c1,c2,c3,c4,c5],
            ["quality_score","value_score","profitability_score","momentum_score","low_vol_score"],
            ["🏆 Quality","💰 Value","📊 Profitability","⚡ Momentum","🛡️ Low Vol"],
            ["roic","ev_ebitda","gross_margin","return_12_1m","volatility_252d"]
        ):
            sc = row_scores.get(key)
            sc_c = score_color(sc)
            tip_txt = TOOLTIPS.get(tip, "")
            with col:
                st.markdown(f"""
                <div class="pillar-pill">
                    <div style="font-size:0.7rem; color:#475569; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:6px;">{label}</div>
                    <div style="font-size:1.5rem; font-weight:700; color:{sc_c}; font-family:'JetBrains Mono',monospace;">{fmt(sc, decimals=1) if sc else 'N/A'}</div>
                    <div style="font-size:0.65rem; color:#475569; margin-top:2px;">/ 100</div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── TABS PRINCIPALI ───────────────────────────────
    tabs = st.tabs([
        "📊 Overview",
        "💰 Valuation",
        "🏆 Quality",
        "📈 Profitability",
        "⚡ Momentum",
        "🎯 DCF",
        "🔮 Previsione",
        "🎲 Scenari",
        "🛡️ Rischio",
        "🧾 Qualità utili",
        "🏦 Analisti & Eventi",
        "💵 Capitale",
        "👥 Peer",
        "📉 Grafici",
        "⚠️ Flag",
        "📊 Score Trend",
    ])
    # NEXUS v4: 'Scenari' è mostrata subito dopo 'Previsione' ma per il codice resta l'ultima scheda,
    # così i numeri delle altre schede non cambiano
    tabs = list(tabs)
    tabs = tabs[:7] + tabs[8:] + [st.container(), tabs[7]]   # [15] = ex Glossario (vuoto), [16] = Scenari
    with tabs[16]:
        try:
            render_scenari_tab(ticker, data)
        except Exception as _e:
            st.error(f"La scheda Scenari non è riuscita a caricarsi: {_e}")
    def _safe_tab(fn, *args):
        try:
            fn(*args)
        except Exception as _e:
            st.error(f"Questa scheda non è riuscita a caricarsi: {_e}")

    with tabs[6]:
        _guida("previsione", "Guida: range di prezzo e previsione")
        _safe_tab(render_forecast_tab, ticker)
    with tabs[7]:
        _guida("rischio", "Guida: VaR, drawdown e rischio", extra=("var_1d", "cvar"))
        _safe_tab(render_risk_tab, ticker, data)
    with tabs[8]:
        _guida("qualita_utili", "Guida: qualità degli utili")
        _safe_tab(render_quality_tab, ticker, data)
    with tabs[9]:
        _guida("analisti", "Guida: analisti ed eventi")
        _safe_tab(render_street_tab, ticker, data)
    with tabs[10]:
        _guida("capitale", "Guida: allocazione del capitale")
        _safe_tab(render_capital_tab, ticker, data)

    # ════════════════════════════════════════════════
    # TAB 0: OVERVIEW
    # ════════════════════════════════════════════════
    with tabs[0]:
        _guida("overview", "Guida: punteggi, titoli esteri e qualità dei dati")
        try:
            render_profile_block(ticker, data)
        except Exception as _e:
            st.caption(f"Scheda dell'azienda non disponibile: {_e}")
        st.markdown("<br>", unsafe_allow_html=True)
        try:
            render_health_block(ticker, data)
        except Exception as _e:
            st.caption(f"Salute finanziaria non disponibile: {_e}")
        st.markdown("<br>", unsafe_allow_html=True)
        c1,c2 = st.columns([2,1])
        with c1:
            # Tabella metriche chiave
            st.markdown("#### 📋 Dati Chiave")
            key_data = [
                ("Market Cap",          f"{CUR}{fmt(mc/1e9, decimals=2)}B",          None),
                ("Enterprise Value",    f"{CUR}{fmt(ev/1e9, decimals=2)}B",          None),
                ("Revenue TTM",         f"{CURF}{fmt((info.get('revenue_ttm') or 0)/1e9, decimals=2)}B", None),
                ("EBITDA",              f"{CURF}{fmt((info.get('ebitda') or 0)/1e9, decimals=2)}B", None),
                ("Net Income",          f"{CURF}{fmt((info.get('net_income') or 0)/1e9, decimals=2)}B", None),
                ("Free Cash Flow",      f"{CURF}{fmt((info.get('free_cashflow') or 0)/1e9, decimals=2)}B", None),
                ("P/E Trailing",        fmt(info.get("pe_trailing")),              "pe_trailing"),
                ("P/E Forward",         fmt(info.get("pe_forward")),               "pe_forward"),
                ("EV/EBITDA",           fmt(info.get("ev_ebitda")),               "ev_ebitda"),
                ("P/FCF",               fmt(metrics.get("p_fcf")),                "p_fcf"),
                ("ROIC",                fmt(metrics.get("roic"), suffix="%"),      "roic"),
                ("FCF Margin",          fmt(metrics.get("fcf_margin"), suffix="%"),"fcf_margin"),
                ("Net Margin",          fmt(metrics.get("net_margin"), suffix="%"),"net_margin"),
                ("Dividend Yield",      fmt((info.get("dividend_yield") or 0)*100, suffix="%"), None),
                ("Beta",                fmt(info.get("beta")),                     "beta"),
                ("Shares Outstanding",  f"{fmt((info.get('shares_outstanding') or 0)/1e9, decimals=2)}B", None),
                ("Float",               f"{fmt((info.get('float_shares') or 0)/1e9, decimals=2)}B", None),
                ("Dipendenti",          f"{info.get('employees', 'N/A'):,}" if info.get('employees') else "N/A", None),
            ]
            rows_html = ""
            for label, value, tip in key_data:
                tip_short = label if tip else ""
                tip_icon = ""
                rows_html += f"<tr><td style='color:#94A3B8;'>{label}{tip_icon}</td><td style='text-align:right;'>{value}</td></tr>"
            st.markdown(f'<table class="data-table">{rows_html}</table>', unsafe_allow_html=True)

        with c2:
            # Descrizione
            st.markdown("#### 🏢 Descrizione")
            desc = traduci_it(info.get("description","N/A"))
            st.markdown(f'<div style="font-size:0.8rem; color:#94A3B8; line-height:1.6; max-height:300px; overflow-y:auto;">{desc[:800]}{"..." if len(desc)>800 else ""}</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### 🔗 Info")
            info_items = [
                ("Settore",    info.get("sector","N/A")),
                ("Industry",   info.get("industry","N/A")),
                ("Paese",      info.get("country","N/A")),
                ("Exchange",   info.get("exchange","N/A")),
                ("Valuta",     info.get("currency","N/A")),
                ("Sito Web",   info.get("website","N/A")),
            ]
            info_html = ""
            for label, value in info_items:
                info_html += f"<tr><td style='color:#475569; font-size:0.78rem;'>{label}</td><td style='font-size:0.78rem; text-align:right; color:#94A3B8;'>{value}</td></tr>"
            st.markdown(f'<table class="data-table">{info_html}</table>', unsafe_allow_html=True)

        def _safe_roce(fin):
            try:
                ebit = (fin.get("ebit_annual") or [None])[0]
                ta   = (fin.get("total_assets_annual") or [None])[0]
                cl   = (fin.get("current_liabilities_annual") or [0])[0] or 0
                if ebit and ta and (ta - cl) != 0:
                    return round(ebit / max(ta - cl, 1) * 100, 2)
                return None
            except:
                return None
        
    # ════════════════════════════════════════════════
    # TAB 1: VALUATION
    # ════════════════════════════════════════════════
    with tabs[1]:
        _guida("valuation", "Guida: il grafico della valutazione storica")
        st.markdown("#### 💰 Multipli di Valutazione Completi")

                    # ── MEDIE SETTORIALI PER CONFRONTO ───────────
        SECTOR_MULTIPLES_AVG = {
            "Technology":             {"pe": 28, "fwd_pe": 22, "ev_ebitda": 22, "ps": 6,  "pb": 7,  "pfcf": 28},
            "Financials":             {"pe": 13, "fwd_pe": 11, "ev_ebitda": 11, "ps": 2,  "pb": 1.4,"pfcf": 14},
            "Healthcare":             {"pe": 22, "fwd_pe": 17, "ev_ebitda": 18, "ps": 3,  "pb": 4,  "pfcf": 22},
            "Energy":                 {"pe": 11, "fwd_pe": 9,  "ev_ebitda": 6,  "ps": 1.2,"pb": 1.8,"pfcf": 10},
            "Consumer Cyclical":      {"pe": 18, "fwd_pe": 14, "ev_ebitda": 13, "ps": 1.2,"pb": 4,  "pfcf": 18},
            "Consumer Defensive":     {"pe": 20, "fwd_pe": 17, "ev_ebitda": 14, "ps": 1.5,"pb": 5,  "pfcf": 20},
            "Industrials":            {"pe": 20, "fwd_pe": 16, "ev_ebitda": 14, "ps": 1.8,"pb": 4,  "pfcf": 22},
            "Utilities":              {"pe": 17, "fwd_pe": 15, "ev_ebitda": 12, "ps": 2,  "pb": 1.8,"pfcf": 18},
            "Real Estate":            {"pe": 35, "fwd_pe": 28, "ev_ebitda": 22, "ps": 4,  "pb": 2,  "pfcf": 28},
            "Communication Services": {"pe": 18, "fwd_pe": 15, "ev_ebitda": 16, "ps": 2.5,"pb": 3,  "pfcf": 20},
            "Basic Materials":        {"pe": 13, "fwd_pe": 11, "ev_ebitda": 7,  "ps": 1.2,"pb": 2,  "pfcf": 14},
        }
        sector_avgs = SECTOR_MULTIPLES_AVG.get(info.get("sector",""), {})

        def fmt_vs_sector(value, sector_avg, lower_is_better=True):
            """Mostra valore con confronto vs media settore"""
            if not value or value == "N/A" or not sector_avgs or not sector_avg:
                return fmt(value) if value else "N/A"
            try:
                v = float(value)
                avg = float(sector_avg)
                pct_diff = (v - avg) / avg * 100
                if lower_is_better:
                    color = "#7C9BFF" if pct_diff < -15 else "#E3A857" if pct_diff < 15 else "#8C96A8"
                    arrow = "↓" if pct_diff < -15 else "~" if pct_diff < 15 else "↑"
                else:
                    color = "#7C9BFF" if pct_diff > 15 else "#E3A857" if pct_diff > -15 else "#8C96A8"
                    arrow = "↑" if pct_diff > 15 else "~" if pct_diff > -15 else "↓"
                return f'{fmt(v)} <span style="font-size:0.65rem;color:{color};margin-left:4px;">{arrow} vs {fmt(avg)}x settore</span>'
            except:
                return fmt(value)
        
        c1,c2,c3 = st.columns(3)

        val_metrics = [
            ("P/E Trailing",       fmt_vs_sector(info.get("pe_trailing"), sector_avgs.get("pe")),           "pe_trailing"),
            ("P/E Forward",        fmt_vs_sector(info.get("pe_forward"), sector_avgs.get("fwd_pe")),        "pe_forward"),
            ("PEG Ratio",          fmt(info.get("peg_ratio")),                                               "peg_ratio"),
            ("EV/EBITDA",          fmt_vs_sector(info.get("ev_ebitda"), sector_avgs.get("ev_ebitda")),      "ev_ebitda"),
            ("EV/EBIT", fmt(round(ev/max((fin.get("oi_ttm_values") or [None])[-1] or ((fin.get("ebit_annual") or [None])[0] or 1),1),2) if (fin.get("oi_ttm_values") or fin.get("ebit_annual")) else "N/A"), "ev_ebitda"),
            ("EV/Sales",           fmt(info.get("ev_revenue")),                                              "ev_sales"),
            ("P/Sales",            fmt_vs_sector(info.get("price_to_sales"), sector_avgs.get("ps")),        "ev_sales"),
            ("P/Book",             fmt_vs_sector(info.get("price_to_book"), sector_avgs.get("pb")),         "price_to_book"),
            ("P/FCF",              fmt_vs_sector(metrics.get("p_fcf"), sector_avgs.get("pfcf")),            "p_fcf"),
            ("P/Cash Flow",        fmt(round(mc/(info.get("operating_cashflow") or 1),2) if info.get("operating_cashflow") else "N/A"), "p_fcf"),
            ("Earnings Yield",     fmt(metrics.get("earnings_yield"), suffix="%"),                           "earnings_yield"),
            ("FCF Yield",          fmt(metrics.get("fcf_yield"), suffix="%"),                                "fcf_yield"),
            ("Shareholder Yield",  fmt(metrics.get("shareholder_yield"), suffix="%"),                        "shareholder_yield"),
            ("Graham Number",      fmt(metrics.get("graham_number"), prefix=CUR),                            "graham_number"),
            ("EPS TTM",            fmt(info.get("earnings_per_share"), prefix=CUR),                          None),
            ("EPS Forward",        fmt(info.get("forward_eps"), prefix=CUR),                                 None),
            ("Revenue/Share",      fmt(round((info.get("revenue_ttm") or 0)/(info.get("shares_outstanding") or 1),2), prefix=CURF), None),
            ("FCF/Share",          fmt(round((info.get("free_cashflow") or 0)/(info.get("shares_outstanding") or 1),2), prefix=CURF), None),
            ("Book Value/Share",   fmt(round(((fin.get("total_equity_annual") or [0])[0] or 0)/(info.get("shares_outstanding") or 1),2), prefix=CURF), None),
            ("Cash/Share",         fmt(round((info.get("total_cash") or 0)/(info.get("shares_outstanding") or 1),2), prefix=CURF), None),
            ("Dividend/Share",     fmt(info.get("dividend_rate"), prefix=CUR),                               None),
            ("Payout Ratio",       fmt((info.get("payout_ratio") or 0)*100, suffix="%"),                    None),
        ]

        KEY_METRICS_VAL = {"EV/EBITDA", "P/FCF", "FCF Yield", "P/E Trailing", "Earnings Yield"}
        for i, (label, value, tip) in enumerate(val_metrics):
            with [c1,c2,c3][i%3]:
                metric_with_popover(label, value, tooltip_key=tip, key_metric=label in KEY_METRICS_VAL)

        # Analyst section
        st.markdown("---")
        st.markdown("#### 👨‍💼 Consensus Analisti")
        c1,c2,c3,c4,c5,c6 = st.columns(6)
        c1.markdown(metric_html("Raccomandazione", f'<span style="color:{rec_color}">{rec}</span>'), unsafe_allow_html=True)
        c2.markdown(metric_html("# Analisti", fmt(info.get("number_of_analysts"), decimals=0)), unsafe_allow_html=True)
        c3.markdown(metric_html("Target Medio", fmt(info.get("target_mean_price"), prefix=CUR)), unsafe_allow_html=True)
        c4.markdown(metric_html("Target Min", fmt(info.get("target_low_price"), prefix=CUR)), unsafe_allow_html=True)
        c5.markdown(metric_html("Target Max", fmt(info.get("target_high_price"), prefix=CUR)), unsafe_allow_html=True)
        c6.markdown(metric_html("Upside vs Target", fmt(metrics.get("analyst_upside"), suffix="%"), tooltip_key=None), unsafe_allow_html=True)

    # ════════════════════════════════════════════════
    # TAB 2: QUALITY & HEALTH
    # ════════════════════════════════════════════════
    with tabs[2]:
        st.markdown("#### 🏆 Qualità & Salute Finanziaria")
        c1,c2,c3 = st.columns(3)

        q_metrics = [
            ("ROIC",               fmt(metrics.get("roic"), suffix="%"),             "roic"),
            ("ROE",                fmt(metrics.get("roe"), suffix="%"),               "roe"),
            ("ROA",                fmt(metrics.get("roa"), suffix="%"),               "roa"),
            ("ROCE", fmt(_safe_roce(fin), suffix="%"), None),
            ("Debt/Equity",        fmt(metrics.get("debt_to_equity")),                "debt_to_equity"),
            ("Net Debt/EBITDA",    fmt(metrics.get("net_debt_ebitda"), suffix="x"),   "net_debt_ebitda"),
            ("Interest Coverage",  fmt(metrics.get("interest_coverage"), suffix="x"), "interest_coverage"),
            ("Current Ratio",      fmt(metrics.get("current_ratio"), suffix="x"),     "current_ratio"),
            ("Quick Ratio", fmt(round(((fin.get("current_assets_annual") or [0])[0]-(fin.get("inventory_annual") or [0])[0])/max((fin.get("current_liabilities_annual") or [1])[0],1),2) if (fin.get("current_assets_annual") and fin.get("current_liabilities_annual")) else "N/A"), None),
            ("FCF Margin",         fmt(metrics.get("fcf_margin"), suffix="%"),        "fcf_margin"),
            ("Net Debt",           fmt(metrics.get("net_debt"), prefix=CURF, suffix="B"), None),
            ("Cash",               fmt((info.get("total_cash") or 0)/1e9, prefix=CURF, suffix="B"), None),
            ("Total Debt",         fmt((info.get("total_debt") or 0)/1e9, prefix=CURF, suffix="B"), None),
            ("Altman Z-Score",     fmt(metrics.get("altman_z")),                      "altman_z"),
            ("Piotroski F-Score",  fmt(metrics.get("piotroski_f"), suffix="/9"),      "piotroski_f"),
            ("Asset Turnover",     fmt(metrics.get("asset_turnover"), suffix="x"),    "asset_turnover"),
            ("Receivables T/O",    fmt(round((info.get("revenue_ttm") or 0)/((fin.get("receivables_annual") or [1])[0] or 1),2) if fin.get("receivables_annual") else "N/A"), None),
            ("Inventory T/O", fmt(round((info.get("revenue_ttm") or 0)/max(float((fin.get("inventory_annual") or [1])[0] or 1),1),2) if (fin.get("inventory_annual") and len(fin["inventory_annual"])>0 and fin["inventory_annual"][0]) else "N/A"), None),
        ]

        KEY_METRICS_Q = {"ROIC", "FCF Margin", "Interest Coverage", "Altman Z-Score", "Piotroski F-Score"}
        for i, (label, value, tip) in enumerate(q_metrics):
            with [c1,c2,c3][i%3]:
                metric_with_popover(label, value, tooltip_key=tip, key_metric=label in KEY_METRICS_Q)

        # Altman Z gauge
        z = metrics.get("altman_z")
        if z:
            st.markdown("---")
            col1, col2 = st.columns(2)
            with col1:
                z_color = "#7C9BFF" if z > 3 else "#E3A857" if z > 1.8 else "#8C96A8"
                z_label = "Zona Sicura (>3.0)" if z > 3 else "Zona Grigia (1.8-3.0)" if z > 1.8 else "Zona Distress (<1.8)"
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=min(z, 6),
                    title={"text": f"Altman Z-Score — {z_label}", "font": {"color":"#94A3B8","size":12}},
                    gauge={
                        "axis": {"range":[0,6], "tickcolor":"#475569"},
                        "bar":  {"color": z_color},
                        "steps":[
                            {"range":[0,1.8],  "color":"rgba(140,150,168,0.15)"},
                            {"range":[1.8,3.0],"color":"rgba(227,168,87,0.15)"},
                            {"range":[3.0,6],  "color":"rgba(124,155,255,0.15)"},
                        ],
                        "threshold":{"line":{"color":"#fff","width":2},"thickness":0.8,"value":z},
                        "bgcolor":"rgba(0,0,0,0)",
                    },
                    number={"font":{"color":z_color,"size":28}},
                ))
                fig.update_layout(**PLOT_LAYOUT, height=250)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                pf = metrics.get("piotroski_f") or 0
                pf_color = "#7C9BFF" if pf >= 7 else "#E3A857" if pf >= 4 else "#8C96A8"
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=pf,
                    title={"text":"Piotroski F-Score (0-9)", "font":{"color":"#94A3B8","size":12}},
                    gauge={
                        "axis":{"range":[0,9],"tickcolor":"#475569"},
                        "bar":{"color":pf_color},
                        "steps":[
                            {"range":[0,3],"color":"rgba(140,150,168,0.15)"},
                            {"range":[3,7],"color":"rgba(227,168,87,0.15)"},
                            {"range":[7,9],"color":"rgba(124,155,255,0.15)"},
                        ],
                        "bgcolor":"rgba(0,0,0,0)",
                    },
                    number={"font":{"color":pf_color,"size":28}},
                ))
                fig.update_layout(**PLOT_LAYOUT, height=250)
                st.plotly_chart(fig, use_container_width=True)

    # ════════════════════════════════════════════════
    # TAB 3: PROFITABILITY
    # ════════════════════════════════════════════════
    with tabs[3]:
        st.markdown("#### 📈 Profittabilità & Crescita")
        c1,c2,c3 = st.columns(3)

        prof_metrics = [
            ("Gross Margin",       fmt(metrics.get("gross_margin"), suffix="%"),      "gross_margin"),
            ("Operating Margin",   fmt(metrics.get("operating_margin"), suffix="%"),  "operating_margin"),
            ("EBITDA Margin",      fmt(metrics.get("ebitda_margin"), suffix="%"),     "ebitda_margin"),
            ("Net Margin",         fmt(metrics.get("net_margin"), suffix="%"),        "net_margin"),
            ("FCF Margin",         fmt(metrics.get("fcf_margin"), suffix="%"),        "fcf_margin"),
            ("Asset Turnover",     fmt(metrics.get("asset_turnover"), suffix="x"),    "asset_turnover"),
            ("Revenue Growth",     fmt((info.get("revenue_growth") or 0)*100, suffix="%"), None),
            ("Earnings Growth",    fmt((info.get("earnings_growth") or 0)*100, suffix="%"), None),
            ("Revenue CAGR 3Y",    fmt(metrics.get("revenue_cagr_3y"), suffix="%"),   "revenue_cagr_3y"),
            ("Revenue CAGR 5Y",    fmt(metrics.get("revenue_cagr_5y"), suffix="%"),   "revenue_cagr_3y"),
            ("EPS Growth Fwd",     fmt(round((info.get("forward_eps") / info.get("earnings_per_share") - 1) * 100, 1) if info.get("forward_eps") and info.get("earnings_per_share") and info.get("earnings_per_share") > 0 else None, suffix="%"), None),
            ("Rule of 40",         fmt(metrics.get("rule_of_40")),                    "rule_of_40"),
            ("Shareholder Yield",  fmt(metrics.get("shareholder_yield"), suffix="%"), "shareholder_yield"),
            ("FCF/Net Income",     fmt(round((info.get("free_cashflow") or 0)/(info.get("net_income") or 1),2) if info.get("net_income") else "N/A"), None),
            ("Operating Leverage", "Alta" if (metrics.get("operating_margin") or 0) > 25 else "Media" if (metrics.get("operating_margin") or 0) > 10 else "Bassa", None),
        ]

        KEY_METRICS_P = {"Gross Margin", "Operating Margin", "FCF Margin", "EBITDA Margin"}
        for i, (label, value, tip) in enumerate(prof_metrics):
            with [c1,c2,c3][i%3]:
                metric_with_popover(label, value, tooltip_key=tip)
        from modules.coerenza import render as _coerenza
        _coerenza(metrics, info)

        # Grafici storici margini
        st.markdown("---")
        dates_a = fin.get("dates_annual", [])
        rv_a    = fin.get("revenue_annual", [])
        gp_a    = fin.get("gross_profit_annual", [])
        oi_a    = fin.get("operating_income_annual", [])
        ni_a    = fin.get("net_income_annual", [])
        fcf_a   = fin.get("fcf_annual", [])

        if dates_a and rv_a:
            n = min(len(dates_a), len(rv_a))
            col1, col2 = st.columns(2)

            with col1:
                fig = go.Figure()
                if gp_a:
                    m = min(n, len(gp_a))
                    fig.add_trace(go.Scatter(x=dates_a[:m], y=[round(g/r*100,1) if r else 0 for g,r in zip(gp_a[:m],rv_a[:m])], name="Gross", line=dict(color="#6384FF")))
                if oi_a:
                    m = min(n, len(oi_a))
                    fig.add_trace(go.Scatter(x=dates_a[:m], y=[round(o/r*100,1) if r else 0 for o,r in zip(oi_a[:m],rv_a[:m])], name="Operating", line=dict(color="#7C9BFF")))
                if ni_a:
                    m = min(n, len(ni_a))
                    fig.add_trace(go.Scatter(x=dates_a[:m], y=[round(n2/r*100,1) if r else 0 for n2,r in zip(ni_a[:m],rv_a[:m])], name="Net", line=dict(color="#E3A857")))
                if fcf_a:
                    m = min(n, len(fcf_a))
                    fig.add_trace(go.Scatter(x=dates_a[:m], y=[round(f/r*100,1) if r else 0 for f,r in zip(fcf_a[:m],rv_a[:m])], name="FCF", line=dict(color="#9DB2FF", dash="dash")))
                fig.update_layout(**PLOT_LAYOUT, height=320, title="Margini Storici (%)")
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_trace(go.Bar(x=dates_a[:n], y=[v/1e9 for v in rv_a[:n]], name=("Revenue (" + CURF.strip() + " mld)"), marker_color="#6384FF", opacity=0.8), secondary_y=False)
                if ni_a:
                    m = min(n, len(ni_a))
                    fig.add_trace(go.Scatter(x=dates_a[:m], y=[v/1e9 for v in ni_a[:m]], name=("Net Income (" + CURF.strip() + " mld)"), line=dict(color="#7C9BFF", width=2)), secondary_y=True)
                if fcf_a:
                    m = min(n, len(fcf_a))
                    fig.add_trace(go.Scatter(x=dates_a[:m], y=[v/1e9 for v in fcf_a[:m]], name=("FCF (" + CURF.strip() + " mld)"), line=dict(color="#E3A857", width=2, dash="dash")), secondary_y=True)
                fig.update_layout(**PLOT_LAYOUT, height=320, title=("Revenue, Net Income & FCF (" + CURF.strip() + " mld)"))
                st.plotly_chart(fig, use_container_width=True)
            # FCF vs Net Income
            if fcf_a and ni_a:
                with st.expander("💰 FCF vs Net Income — Qualità degli Utili"):
                    m = min(len(dates_a), len(fcf_a), len(ni_a))
                    fig = go.Figure()
                    fig.add_trace(go.Bar(x=dates_a[:m], y=[v/1e9 for v in fcf_a[:m]], name=("FCF (" + CURF.strip() + " mld)"), marker_color="#7C9BFF"))
                    fig.add_trace(go.Bar(x=dates_a[:m], y=[v/1e9 for v in ni_a[:m]], name=("Net Income (" + CURF.strip() + " mld)"), marker_color="#6384FF", opacity=0.8))
                    conv_ratio = [round(f/n*100,1) if n and n != 0 else 0 for f,n in zip(fcf_a[:m], ni_a[:m])]
                    fig.add_trace(go.Scatter(x=dates_a[:m], y=conv_ratio, name="FCF Conversion %", line=dict(color="#E3A857"), yaxis="y2"))
                    fig.update_layout(**PLOT_LAYOUT, height=350, title="FCF vs Net Income & Conversion Rate",
                        yaxis2=dict(overlaying="y", side="right", gridcolor="#162038", title="Conversion %"))
                    st.plotly_chart(fig, use_container_width=True)

    # ════════════════════════════════════════════════
    # TAB 4: MOMENTUM & RISK
    # ════════════════════════════════════════════════
    with tabs[4]:
        st.markdown("#### ⚡ Momentum & Rischio")
        c1,c2,c3 = st.columns(3)

        mom_metrics = [
            ("Return 1W",          fmt(prices.get("return_1w"), suffix="%"),          None),
            ("Return 1M",          fmt(prices.get("return_1m"), suffix="%"),          None),
            ("Return 3M",          fmt(prices.get("return_3m"), suffix="%"),          None),
            ("Return 6M",          fmt(prices.get("return_6m"), suffix="%"),          None),
            ("Return 12M",         fmt(prices.get("return_12m"), suffix="%"),         None),
            ("YTD Return",         fmt(prices.get("ytd_return"), suffix="%"),         None),
            ("Momentum 12-1M",     fmt(prices.get("return_12_1m"), suffix="%"),       "return_12_1m"),
            ("Volatilità 30G",     fmt(prices.get("volatility_30d"), suffix="%"),     "volatility_252d"),
            ("Volatilità 60G",     fmt(prices.get("volatility_60d"), suffix="%"),     "volatility_252d"),
            ("Volatilità 90G",     fmt(prices.get("volatility_90d"), suffix="%"),     "volatility_252d"),
            ("Volatilità 252G",    fmt(prices.get("volatility_252d"), suffix="%"),    "volatility_252d"),
            ("Beta",               fmt(info.get("beta")),                              "beta"),
            ("Max Drawdown 1Y",    fmt(prices.get("max_drawdown_1y"), suffix="%"),    "max_drawdown_1y"),
            ("Sharpe 1Y",          fmt(prices.get("sharpe_1y")),                      "sharpe_1y"),
            ("Sortino 1Y",         fmt(prices.get("sortino_1y")),                     "sortino"),
            ("52W High",           fmt(w52h, prefix=CUR),                             None),
            ("52W Low",            fmt(w52l, prefix=CUR),                             None),
            ("Dist. da 52W High",  fmt(dist_52h, suffix="%"),                        None),
        ]

        for i, (label, value, tip) in enumerate(mom_metrics):
            with [c1,c2,c3][i%3]:
                metric_with_popover(label, value, tooltip_key=tip)

        # Grafico rendimenti per periodo
        st.markdown("---")
        periods_labels = ["1W","1M","3M","6M","12M","YTD"]
        periods_values = [
            prices.get("return_1w") or 0,
            prices.get("return_1m") or 0,
            prices.get("return_3m") or 0,
            prices.get("return_6m") or 0,
            prices.get("return_12m") or 0,
            prices.get("ytd_return") or 0,
        ]
        colors_p = ["#7C9BFF" if v >= 0 else "#8C96A8" for v in periods_values]
        fig = go.Figure(go.Bar(
            x=periods_labels, y=periods_values,
            marker_color=colors_p,
            text=[f"{v}%" for v in periods_values],
            textposition="outside"
        ))
        fig.add_hline(y=0, line_color="#475569", line_width=1)
        fig.update_layout(**PLOT_LAYOUT, height=300, title="Rendimenti per Periodo (%)")
        st.plotly_chart(fig, use_container_width=True)

    # ════════════════════════════════════════════════
    # TAB 5: DCF & FAIR VALUE
    # ════════════════════════════════════════════════
    with tabs[5]:
        _guida("dcf", "Guida: come funziona il DCF Monte Carlo")
        render_dcf_tab(ticker, data)


    # ════════════════════════════════════════════════
    # TAB 6: GRAFICI
    # ════════════════════════════════════════════════
    with tabs[12]:
        _guida("grafici", "Guida: come leggere ogni grafico")
        st.markdown("#### 📉 Grafici Interattivi")

        dates  = prices.get("dates", [])
        closes = prices.get("closes", [])
        volumes= prices.get("volumes", [])

        if dates and closes:
            import pandas as pd_local
            price_series = pd_local.Series(closes, index=pd_local.to_datetime(dates))

            # 0. Grafico prezzo colorato per valuation multi-metrica
            with st.expander("🎨 Grafico Valuation Storica — Backtesting Visivo", expanded=True):
                st.markdown("""
                <div style="font-size:0.82rem; color:#94A3B8; margin-bottom:16px; line-height:1.6;">
                Seleziona le metriche di valuation da combinare. Il grafico colora il prezzo storico in base al 
                <b style="color:#6384FF;">punteggio combinato</b> di tutte le metriche selezionate in quel momento.
                <br>Utile per verificare se la valuation era predittiva dei movimenti futuri.
                </div>
                """, unsafe_allow_html=True)

                # ── SELEZIONE METRICHE ────────────────────────
                st.markdown("**Seleziona metriche da combinare:**")
                mc1,mc2,mc3,mc4,mc5 = st.columns(5)
                with mc1:
                    use_pe       = st.checkbox("P/E", value=True, key="use_pe")
                    use_ps       = st.checkbox("P/Sales", value=False, key="use_ps")
                    use_pb       = st.checkbox("P/Book", value=False, key="use_pb")
                    use_peg      = st.checkbox("PEG Ratio", value=False, key="use_peg")
                with mc2:
                    use_pfcf     = st.checkbox("P/FCF", value=False, key="use_pfcf")
                    use_ey       = st.checkbox("Earnings Yield", value=False, key="use_ey")
                    use_evebitda = st.checkbox("EV/EBITDA", value=False, key="use_evebitda")
                    use_evebit   = st.checkbox("EV/EBIT", value=False, key="use_evebit")
                with mc3:
                    use_opcf     = st.checkbox("P/Op. Cash Flow", value=False, key="use_opcf")
                    use_evgp     = st.checkbox("EV/Gross Profit", value=False, key="use_evgp")
                    use_roic_wacc= st.checkbox("ROIC vs WACC", value=False, key="use_roic_wacc")
                    use_fcf_conv = st.checkbox("FCF Conversion", value=False, key="use_fcf_conv")
                with mc4:
                    use_ma50     = st.checkbox("Dist. da MA50", value=False, key="use_ma50")
                    use_ma200    = st.checkbox("Dist. da MA200", value=False, key="use_ma200")
                    use_rsi      = st.checkbox("RSI (14)", value=False, key="use_rsi")
                    use_52w      = st.checkbox("Posizione 52W", value=False, key="use_52w")
                with mc5:
                    use_fcfm     = st.checkbox("FCF Margin", value=False, key="use_fcfm")
                    use_gm       = st.checkbox("Gross Margin", value=False, key="use_gm")
                    use_gm_trend = st.checkbox("GM Trend (3Y)", value=False, key="use_gm_trend")
                    use_mom      = st.checkbox("Momentum 3M", value=False, key="use_mom")

                show_ma200_ov = st.checkbox("Mostra MA200 sul grafico", value=True, key="show_ma200_ov")

                import pandas as pd_v
                price_sv = pd_v.Series(closes, index=pd_v.to_datetime(dates))
                sh_v     = info.get("shares_outstanding") or 1
                sector_v = info.get("sector", "default")

                # ── SOGLIE PER SETTORE ─────────────────────────
                # Per ogni metrica: (eccellente=100, buono=75, medio=50, scarso=25)
                # Valori invertiti = meno è meglio
                THRESH = {
                    "Technology": {
                        "pe":    {"v": (15,25,35,50),   "inv": True},
                        "ps":    {"v": (5,10,15,25),    "inv": True},
                        "pb":    {"v": (3,6,10,20),     "inv": True},
                        "peg":   {"v": (0.5,1,1.5,2.5), "inv": True},
                        "pfcf":  {"v": (12,20,35,55),   "inv": True},
                        "ey":    {"v": (6,4,2.5,1.5),   "inv": False},
                        "fcfm":  {"v": (25,15,8,2),     "inv": False},
                        "gm":    {"v": (70,55,40,25),   "inv": False},
                    },
                    "Financials": {
                        "pe":    {"v": (8,12,18,25),    "inv": True},
                        "ps":    {"v": (1,2,4,7),       "inv": True},
                        "pb":    {"v": (0.8,1.2,2,3.5), "inv": True},
                        "peg":   {"v": (0.5,1,1.5,2.5), "inv": True},
                        "pfcf":  {"v": (8,15,25,40),    "inv": True},
                        "ey":    {"v": (8,6,4,2),       "inv": False},
                        "fcfm":  {"v": (20,12,6,1),     "inv": False},
                        "gm":    {"v": (60,45,30,15),   "inv": False},
                    },
                    "Healthcare": {
                        "pe":    {"v": (18,28,40,60),   "inv": True},
                        "ps":    {"v": (2,4,8,15),      "inv": True},
                        "pb":    {"v": (2,4,8,15),      "inv": True},
                        "peg":   {"v": (0.8,1.2,2,3),   "inv": True},
                        "pfcf":  {"v": (15,25,40,60),   "inv": True},
                        "ey":    {"v": (5,3.5,2.5,1.5), "inv": False},
                        "fcfm":  {"v": (20,12,6,1),     "inv": False},
                        "gm":    {"v": (75,60,45,30),   "inv": False},
                    },
                    "Energy": {
                        "pe":    {"v": (8,12,18,28),    "inv": True},
                        "ps":    {"v": (0.5,1,2,4),     "inv": True},
                        "pb":    {"v": (0.8,1.5,2.5,4), "inv": True},
                        "peg":   {"v": (0.5,1,1.5,2.5), "inv": True},
                        "pfcf":  {"v": (6,10,18,30),    "inv": True},
                        "ey":    {"v": (10,7,5,3),      "inv": False},
                        "fcfm":  {"v": (15,8,3,0),      "inv": False},
                        "gm":    {"v": (50,35,22,10),   "inv": False},
                    },
                    "Consumer Cyclical": {
                        "pe":    {"v": (12,20,30,45),   "inv": True},
                        "ps":    {"v": (0.5,1,2,4),     "inv": True},
                        "pb":    {"v": (1,2,4,8),       "inv": True},
                        "peg":   {"v": (0.5,1,1.5,2.5), "inv": True},
                        "pfcf":  {"v": (10,18,30,50),   "inv": True},
                        "ey":    {"v": (7,5,3.5,2),     "inv": False},
                        "fcfm":  {"v": (12,7,3,0),      "inv": False},
                        "gm":    {"v": (50,38,25,12),   "inv": False},
                    },
                    "Industrials": {
                        "pe":    {"v": (13,20,28,40),   "inv": True},
                        "ps":    {"v": (0.8,1.5,3,5),   "inv": True},
                        "pb":    {"v": (1.5,2.5,4,7),   "inv": True},
                        "peg":   {"v": (0.5,1,1.5,2.5), "inv": True},
                        "pfcf":  {"v": (12,20,32,50),   "inv": True},
                        "ey":    {"v": (7,5,3.5,2.5),   "inv": False},
                        "fcfm":  {"v": (10,6,2,0),      "inv": False},
                        "gm":    {"v": (40,30,20,10),   "inv": False},
                    },
                    "Consumer Defensive": {
                        "pe":    {"v": (15,22,30,40),   "inv": True},
                        "ps":    {"v": (0.5,1,2,4),     "inv": True},
                        "pb":    {"v": (1,2,4,8),       "inv": True},
                        "peg":   {"v": (0.8,1.2,2,3),   "inv": True},
                        "pfcf":  {"v": (12,20,32,50),   "inv": True},
                        "ey":    {"v": (6,4.5,3,2),     "inv": False},
                        "fcfm":  {"v": (12,7,3,0),      "inv": False},
                        "gm":    {"v": (45,35,25,15),   "inv": False},
                    },
                    "Utilities": {
                        "pe":    {"v": (12,17,22,30),   "inv": True},
                        "ps":    {"v": (1,2,3,5),       "inv": True},
                        "pb":    {"v": (0.8,1.5,2.5,4), "inv": True},
                        "peg":   {"v": (0.8,1.2,2,3),   "inv": True},
                        "pfcf":  {"v": (10,16,25,38),   "inv": True},
                        "ey":    {"v": (7,5,4,3),       "inv": False},
                        "fcfm":  {"v": (10,6,2,-2),     "inv": False},
                        "gm":    {"v": (35,25,15,5),    "inv": False},
                    },
                    "Real Estate": {
                        "pe":    {"v": (15,22,32,50),   "inv": True},
                        "ps":    {"v": (2,4,7,12),      "inv": True},
                        "pb":    {"v": (0.8,1.2,2,3.5), "inv": True},
                        "peg":   {"v": (0.8,1.2,2,3),   "inv": True},
                        "pfcf":  {"v": (12,20,32,50),   "inv": True},
                        "ey":    {"v": (6,4,3,2),       "inv": False},
                        "fcfm":  {"v": (15,8,2,-5),     "inv": False},
                        "gm":    {"v": (55,42,30,18),   "inv": False},
                    },
                    "Communication Services": {
                        "pe":    {"v": (15,25,38,55),   "inv": True},
                        "ps":    {"v": (3,6,10,18),     "inv": True},
                        "pb":    {"v": (2,4,8,15),      "inv": True},
                        "peg":   {"v": (0.5,1,1.5,2.5), "inv": True},
                        "pfcf":  {"v": (12,22,35,55),   "inv": True},
                        "ey":    {"v": (6,4,2.5,1.5),   "inv": False},
                        "fcfm":  {"v": (22,14,7,1),     "inv": False},
                        "gm":    {"v": (60,48,35,20),   "inv": False},
                    },
                    "Basic Materials": {
                        "pe":    {"v": (8,13,20,30),    "inv": True},
                        "ps":    {"v": (0.5,1,2,4),     "inv": True},
                        "pb":    {"v": (0.8,1.5,2.5,4), "inv": True},
                        "peg":   {"v": (0.5,1,1.5,2.5), "inv": True},
                        "pfcf":  {"v": (8,14,22,35),    "inv": True},
                        "ey":    {"v": (10,7,5,3),      "inv": False},
                        "fcfm":  {"v": (12,6,2,-2),     "inv": False},
                        "gm":    {"v": (40,28,18,8),    "inv": False},
                    },
                }
                THRESH["default"] = THRESH["Industrials"]
                thresh = THRESH.get(sector_v, THRESH["default"])

                def score_val(v, t, inv):
                    """Converte un valore in score 0-100"""
                    if v is None or np.isnan(v): return None
                    e,b,m,s = t
                    if not inv:
                        if v >= e: return 100
                        if v >= b: return 75 + (v-b)/(e-b)*25
                        if v >= m: return 50 + (v-m)/(b-m)*25
                        if v >= s: return 25 + (v-s)/(m-s)*25
                        return max(0, 25*v/s) if s!=0 else 0
                    else:
                        if v <= e: return 100
                        if v <= b: return 75 + (b-v)/(b-e)*25
                        if v <= m: return 50 + (m-v)/(m-b)*25
                        if v <= s: return 25 + (s-v)/(s-m)*25
                        return max(0, 25-(v-s)/max(s,0.01)*10)

                def score_to_color(sc):
                    """Converte score 0-100 in colore"""
                    if sc is None: return "#475569"
                    if sc >= 80: return "#4C6FE0"
                    if sc >= 65: return "#7C9BFF"
                    if sc >= 55: return "#A9BCFF"
                    if sc >= 45: return "#E3A857"
                    if sc >= 35: return "#FF9F43"
                    if sc >= 20: return "#8C96A8"
                    return "#5A6478"

                def score_to_label(sc):
                    if sc is None: return "N/D"
                    if sc >= 80: return "Molto economico"
                    if sc >= 65: return "Economico"
                    if sc >= 55: return "Lievemente economico"
                    if sc >= 45: return "Nella media"
                    if sc >= 35: return "Lievemente caro"
                    if sc >= 20: return "Caro"
                    return "Molto caro"

                # ── CALCOLA SERIE STORICHE ─────────────────────
                ni_q_v  = fin.get("net_income_quarterly", [])
                dt_q_v  = fin.get("dates_quarterly", [])
                rv_q_v  = fin.get("revenue_quarterly", [])
                eq_v    = fin.get("total_equity_annual", [])
                fcf_v   = fin.get("fcf_annual", [])
                rv_v    = fin.get("revenue_annual", [])
                gp_v    = fin.get("gross_profit_annual", [])
                dt_a_v  = fin.get("dates_annual", [])
                eps_fwd = info.get("forward_eps") or info.get("earnings_per_share") or 0

                # EPS TTM — combina dati annuali (storia lunga) + trimestrali (precisione recente)
                ni_ttm_dates  = fin.get("ni_ttm_dates", [])
                ni_ttm_values = fin.get("ni_ttm_values", [])
                dates_a_v     = fin.get("dates_annual", [])
                ni_a_v        = fin.get("net_income_annual", [])

                try:
                    series_list = []
                    # Prima priorità: dati TTM trimestrali (più accurati)
                    if ni_ttm_dates and ni_ttm_values:
                        ttm_s = pd_v.Series(
                            [n/sh_v for n in ni_ttm_values],
                            index=pd_v.to_datetime(ni_ttm_dates)
                        ).sort_index()
                        # Filtra valori anomali (EPS > 500 o < -500 per titolo)
                        ttm_s = ttm_s[(ttm_s > -500) & (ttm_s < 500)]
                        ttm_daily = ttm_s.reindex(
                            pd_v.date_range(ttm_s.index.min(), price_sv.index.max(), freq='D'),
                            method='ffill'
                        )
                        series_list.append(ttm_daily)
                    elif ni_q_v and dt_q_v:
                        ni_q_s = pd_v.Series(
                            [n/sh_v for n in ni_q_v],
                            index=pd_v.to_datetime(dt_q_v)
                        ).sort_index()
                        ni_q_ttm = ni_q_s.rolling(4, min_periods=1).sum()
                        ttm_daily = ni_q_ttm.reindex(
                            pd_v.date_range(ni_q_ttm.index.min(), price_sv.index.max(), freq='D'),
                            method='ffill'
                        )
                        series_list.append(ttm_daily)

                    # Seconda priorità: dati annuali per storia più lunga
                    if ni_a_v and dates_a_v:
                        n_a = min(len(ni_a_v), len(dates_a_v))
                        annual_s = pd_v.Series(
                            [n/sh_v for n in ni_a_v[:n_a]],
                            index=pd_v.to_datetime(dates_a_v[:n_a])
                        ).sort_index()
                        full_idx = pd_v.date_range(annual_s.index.min(), price_sv.index.max(), freq='D')
                        annual_reindexed = annual_s.reindex(full_idx)
                        if (annual_s > 0).all():
                            annual_daily = annual_reindexed.interpolate(method='time')
                        else:
                            annual_daily = annual_reindexed.ffill().bfill()
                        series_list.append(annual_daily)

                    if series_list:
                        # I dati TTM (primo nella lista) hanno priorità sui dati annuali
                        combined = series_list[0]
                        for s in series_list[1:]:
                            # combine_first: usa combined dove ha dati, s dove combined è NaN
                            combined = combined.combine_first(s)
                        eps_daily_s = combined.reindex(price_sv.index, method='ffill')
                    else:
                        eps_daily_s = pd_v.Series(np.nan, index=price_sv.index)
                except:
                    eps_daily_s = pd_v.Series(np.nan, index=price_sv.index)

                                # Revenue TTM — combina annuali + trimestrali
                rv_ttm_dates  = fin.get("rv_ttm_dates", [])
                rv_ttm_values = fin.get("rv_ttm_values", [])
                rv_a_v        = fin.get("revenue_annual", [])

                try:
                    series_list_r = []
                    if rv_a_v and dates_a_v:
                        n_a = min(len(rv_a_v), len(dates_a_v))
                        annual_rv = pd_v.Series(
                            [r/sh_v for r in rv_a_v[:n_a]],
                            index=pd_v.to_datetime(dates_a_v[:n_a])
                        ).sort_index()
                        full_idx = pd_v.date_range(annual_rv.index.min(), price_sv.index.max(), freq='D')
                        annual_rv_daily = annual_rv.reindex(full_idx).interpolate(method='time')
                        series_list_r.append(annual_rv_daily)

                    if rv_ttm_dates and rv_ttm_values:
                        rv_ttm_s = pd_v.Series(
                            [r/sh_v for r in rv_ttm_values],
                            index=pd_v.to_datetime(rv_ttm_dates)
                        ).sort_index()
                        rv_ttm_daily = rv_ttm_s.reindex(
                            pd_v.date_range(rv_ttm_s.index.min(), price_sv.index.max(), freq='D'),
                            method='ffill'
                        )
                        series_list_r.append(rv_ttm_daily)
                    elif rv_q_v and dt_q_v:
                        rv_q_s = pd_v.Series(
                            [r/sh_v for r in rv_q_v],
                            index=pd_v.to_datetime(dt_q_v)
                        ).sort_index()
                        rv_q_ttm = rv_q_s.rolling(4, min_periods=1).sum()
                        rv_ttm_daily = rv_q_ttm.reindex(
                            pd_v.date_range(rv_q_ttm.index.min(), price_sv.index.max(), freq='D'),
                            method='ffill'
                        )
                        series_list_r.append(rv_ttm_daily)

                    if series_list_r:
                        combined_r = series_list_r[0]
                        for s in series_list_r[1:]:
                            combined_r = combined_r.combine_first(s)
                        rev_daily_s = combined_r.reindex(price_sv.index, method='ffill')
                    else:
                        rev_daily_s = pd_v.Series(np.nan, index=price_sv.index)
                except:
                    rev_daily_s = pd_v.Series(np.nan, index=price_sv.index)

                # Book Value per share (annuale interpolato)
                try:
                    if eq_v and dt_a_v:
                        n_eq = min(len(eq_v), len(dt_a_v))
                        bvps_s = pd_v.Series(
                            [e/sh_v for e in eq_v[:n_eq]],
                            index=pd_v.to_datetime(dt_a_v[:n_eq])
                        ).sort_index()
                        bvps_daily_s = bvps_s.reindex(price_sv.index, method="ffill")
                    else:
                        bvps_daily_s = pd_v.Series(np.nan, index=price_sv.index)
                except:
                    bvps_daily_s = pd_v.Series(np.nan, index=price_sv.index)

                # FCF per share (annuale)
                try:
                    if fcf_v and dt_a_v:
                        n_fcf = min(len(fcf_v), len(dt_a_v))
                        fcfps_s = pd_v.Series(
                            [f/sh_v for f in fcf_v[:n_fcf]],
                            index=pd_v.to_datetime(dt_a_v[:n_fcf])
                        ).sort_index()
                        fcfps_daily_s = fcfps_s.reindex(price_sv.index, method="ffill")
                    else:
                        fcfps_daily_s = pd_v.Series(np.nan, index=price_sv.index)
                except:
                    fcfps_daily_s = pd_v.Series(np.nan, index=price_sv.index)

                # FCF Margin (annuale)
                try:
                    if fcf_v and rv_v and dt_a_v:
                        n_f = min(len(fcf_v), len(rv_v), len(dt_a_v))
                        fcfm_s = pd_v.Series(
                            [f/r*100 if r and r!=0 else np.nan for f,r in zip(fcf_v[:n_f], rv_v[:n_f])],
                            index=pd_v.to_datetime(dt_a_v[:n_f])
                        ).sort_index()
                        fcfm_daily_s = fcfm_s.reindex(price_sv.index, method="ffill")
                    else:
                        fcfm_daily_s = pd_v.Series(np.nan, index=price_sv.index)
                except:
                    fcfm_daily_s = pd_v.Series(np.nan, index=price_sv.index)

                # Gross Margin (annuale)
                try:
                    if gp_v and rv_v and dt_a_v:
                        n_g = min(len(gp_v), len(rv_v), len(dt_a_v))
                        gm_s = pd_v.Series(
                            [g/r*100 if r and r!=0 else np.nan for g,r in zip(gp_v[:n_g], rv_v[:n_g])],
                            index=pd_v.to_datetime(dt_a_v[:n_g])
                        ).sort_index()
                        gm_daily_s = gm_s.reindex(price_sv.index, method="ffill")
                    else:
                        gm_daily_s = pd_v.Series(np.nan, index=price_sv.index)
                except:
                    gm_daily_s = pd_v.Series(np.nan, index=price_sv.index)

                # MA50, MA200
                ma50_s  = price_sv.rolling(50).mean()
                ma200_s = price_sv.rolling(200).mean()

                # RSI 14
                delta_r = price_sv.diff()
                gain_r  = delta_r.clip(lower=0).rolling(14).mean()
                loss_r  = (-delta_r.clip(upper=0)).rolling(14).mean()
                rs_r    = gain_r / loss_r.replace(0, np.nan)
                rsi_s   = 100 - 100/(1+rs_r)

                # Momentum 3M (% change 66 giorni)
                mom3m_s = price_sv.pct_change(66) * 100

                # ── CALCOLA SCORE COMBINATO ────────────────────
                score_components = []
                active_metrics   = []

                try:
                    if use_pe and not eps_daily_s.isna().all():
                        pe_hist = (price_sv / eps_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                        pe_hist = pe_hist[(pe_hist > 0) & (pe_hist < 200)]
                        pe_score = pe_hist.reindex(price_sv.index).apply(
                            lambda v: score_val(v, thresh["pe"]["v"], thresh["pe"]["inv"]) if v and not np.isnan(v) else None)
                        score_components.append(pe_score)
                        active_metrics.append("P/E")
                except: pass

                try:
                    if use_ps and not rev_daily_s.isna().all():
                        ps_hist = (price_sv / rev_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                        ps_hist = ps_hist[ps_hist > 0]
                        ps_score = ps_hist.reindex(price_sv.index).apply(
                            lambda v: score_val(v, thresh["ps"]["v"], thresh["ps"]["inv"]) if v and not np.isnan(v) else None)
                        score_components.append(ps_score)
                        active_metrics.append("P/Sales")
                except: pass

                try:
                    if use_pb and not bvps_daily_s.isna().all():
                        pb_hist = (price_sv / bvps_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                        pb_hist = pb_hist[pb_hist > 0]
                        pb_score = pb_hist.reindex(price_sv.index).apply(
                            lambda v: score_val(v, thresh["pb"]["v"], thresh["pb"]["inv"]) if v and not np.isnan(v) else None)
                        score_components.append(pb_score)
                        active_metrics.append("P/Book")
                except: pass

                try:
                    if use_peg and not eps_daily_s.isna().all():
                        pe_hist2 = (price_sv / eps_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                        g_est = max((info.get("revenue_growth") or 0.10) * 100, 1)
                        peg_hist = (pe_hist2 / g_est).replace([np.inf,-np.inf], np.nan)
                        peg_hist = peg_hist[peg_hist > 0]
                        peg_score = peg_hist.reindex(price_sv.index).apply(
                            lambda v: score_val(v, thresh["peg"]["v"], thresh["peg"]["inv"]) if v and not np.isnan(v) else None)
                        score_components.append(peg_score)
                        active_metrics.append("PEG")
                except: pass

                try:
                    if use_pfcf and not fcfps_daily_s.isna().all():
                        pfcf_hist = (price_sv / fcfps_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                        pfcf_hist = pfcf_hist[pfcf_hist > 0]
                        pfcf_score = pfcf_hist.reindex(price_sv.index).apply(
                            lambda v: score_val(v, thresh["pfcf"]["v"], thresh["pfcf"]["inv"]) if v and not np.isnan(v) else None)
                        score_components.append(pfcf_score)
                        active_metrics.append("P/FCF")
                except: pass

                try:
                    if use_ey and not eps_daily_s.isna().all():
                        pe_hist3 = (price_sv / eps_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                        ey_hist  = (100 / pe_hist3).replace([np.inf,-np.inf], np.nan)
                        ey_score = ey_hist.reindex(price_sv.index).apply(
                            lambda v: score_val(v, thresh["ey"]["v"], thresh["ey"]["inv"]) if v and not np.isnan(v) else None)
                        score_components.append(ey_score)
                        active_metrics.append("Earnings Yield")
                except: pass

                try:
                    if use_ma50:
                        dist_ma50 = ((price_sv - ma50_s) / ma50_s * 100).replace([np.inf,-np.inf], np.nan)
                        ma50_score = dist_ma50.apply(
                            lambda v: score_val(-v, (20,10,0,-10), False) if v is not None and not np.isnan(v) else None)
                        score_components.append(ma50_score)
                        active_metrics.append("Dist. MA50")
                except: pass

                try:
                    if use_ma200:
                        dist_ma200 = ((price_sv - ma200_s) / ma200_s * 100).replace([np.inf,-np.inf], np.nan)
                        ma200_score = dist_ma200.apply(
                            lambda v: score_val(-v, (30,15,0,-15), False) if v is not None and not np.isnan(v) else None)
                        score_components.append(ma200_score)
                        active_metrics.append("Dist. MA200")
                except: pass

                try:
                    if use_rsi:
                        rsi_score = rsi_s.apply(
                            lambda v: score_val(100-v, (70,60,50,30), False) if v is not None and not np.isnan(v) else None)
                        score_components.append(rsi_score)
                        active_metrics.append("RSI")
                except: pass

                try:
                    if use_fcfm and not fcfm_daily_s.isna().all():
                        fcfm_score = fcfm_daily_s.apply(
                            lambda v: score_val(v, thresh["fcfm"]["v"], thresh["fcfm"]["inv"]) if v is not None and not np.isnan(v) else None)
                        score_components.append(fcfm_score)
                        active_metrics.append("FCF Margin")
                except: pass

                try:
                    if use_gm and not gm_daily_s.isna().all():
                        gm_score = gm_daily_s.apply(
                            lambda v: score_val(v, thresh["gm"]["v"], thresh["gm"]["inv"]) if v is not None and not np.isnan(v) else None)
                        score_components.append(gm_score)
                        active_metrics.append("Gross Margin")
                except: pass

                try:
                    if use_mom:
                        mom_score = mom3m_s.apply(
                            lambda v: score_val(v, (30,15,5,-10), False) if v is not None and not np.isnan(v) else None)
                        score_components.append(mom_score)
                        active_metrics.append("Momentum 3M")
                except: pass

                if use_ps and not rev_daily_s.isna().all():
                    ps_hist = (price_sv / rev_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                    ps_score = ps_hist.apply(lambda v: score_val(v, thresh["ps"]["v"], thresh["ps"]["inv"]))
                    score_components.append(ps_score)
                    active_metrics.append("P/Sales")

                if use_pb and not bvps_daily_s.isna().all():
                    pb_hist = (price_sv / bvps_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                    pb_score = pb_hist.apply(lambda v: score_val(v, thresh["pb"]["v"], thresh["pb"]["inv"]))
                    score_components.append(pb_score)
                    active_metrics.append("P/Book")

                if use_peg and not eps_daily_s.isna().all() and eps_fwd > 0:
                    pe_hist2 = (price_sv / eps_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                    g_est = (info.get("revenue_growth") or 0.10) * 100
                    peg_hist = pe_hist2 / max(g_est, 1)
                    peg_score = peg_hist.apply(lambda v: score_val(v, thresh["peg"]["v"], thresh["peg"]["inv"]))
                    score_components.append(peg_score)
                    active_metrics.append("PEG")

                if use_pfcf and not fcfps_daily_s.isna().all():
                    pfcf_hist = (price_sv / fcfps_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                    pfcf_score = pfcf_hist.apply(lambda v: score_val(v, thresh["pfcf"]["v"], thresh["pfcf"]["inv"]))
                    score_components.append(pfcf_score)
                    active_metrics.append("P/FCF")

                if use_ey and not eps_daily_s.isna().all():
                    pe_hist3 = (price_sv / eps_daily_s.abs()).replace([np.inf,-np.inf], np.nan)
                    ey_hist  = (100 / pe_hist3).replace([np.inf,-np.inf], np.nan)
                    ey_score = ey_hist.apply(lambda v: score_val(v, thresh["ey"]["v"], thresh["ey"]["inv"]))
                    score_components.append(ey_score)
                    active_metrics.append("Earnings Yield")

                if use_ma50:
                    dist_ma50 = ((price_sv - ma50_s) / ma50_s * 100).replace([np.inf,-np.inf], np.nan)
                    # Score: distanza negativa = economico (sotto MA = potenziale buy)
                    ma50_score = dist_ma50.apply(lambda v: score_val(-v, (20,10,0,-10), False) if v is not None and not np.isnan(v) else None)
                    score_components.append(ma50_score)
                    active_metrics.append("Dist. MA50")

                if use_ma200:
                    dist_ma200 = ((price_sv - ma200_s) / ma200_s * 100).replace([np.inf,-np.inf], np.nan)
                    ma200_score = dist_ma200.apply(lambda v: score_val(-v, (30,15,0,-15), False) if v is not None and not np.isnan(v) else None)
                    score_components.append(ma200_score)
                    active_metrics.append("Dist. MA200")

                if use_rsi:
                    # RSI: 30=oversold(verde), 70=overbought(rosso)
                    rsi_score = rsi_s.apply(lambda v: score_val(100-v, (70,60,50,30), False) if v is not None and not np.isnan(v) else None)
                    score_components.append(rsi_score)
                    active_metrics.append("RSI")

                if use_fcfm and not fcfm_daily_s.isna().all():
                    fcfm_score = fcfm_daily_s.apply(lambda v: score_val(v, thresh["fcfm"]["v"], thresh["fcfm"]["inv"]))
                    score_components.append(fcfm_score)
                    active_metrics.append("FCF Margin")

                if use_gm and not gm_daily_s.isna().all():
                    gm_score = gm_daily_s.apply(lambda v: score_val(v, thresh["gm"]["v"], thresh["gm"]["inv"]))
                    score_components.append(gm_score)
                    active_metrics.append("Gross Margin")

                if use_mom:
                    mom_score = mom3m_s.apply(lambda v: score_val(v, (30,15,5,-10), False) if v is not None and not np.isnan(v) else None)
                    score_components.append(mom_score)
                    active_metrics.append("Momentum 3M")
                    try:
                        if use_evebitda:
                            ebitda_a_v = fin.get("ebitda_annual", [])
                            debt_v = info.get("total_debt") or 0
                            cash_v = info.get("total_cash") or 0
                            mc_v   = info.get("market_cap") or 0
                            ev_v   = mc_v + debt_v - cash_v
                            if ebitda_a_v and dates_a_v and ev_v > 0:
                                n_e = min(len(ebitda_a_v), len(dates_a_v))
                                ebitda_s = pd_v.Series(
                                    [e for e in ebitda_a_v[:n_e]],
                                    index=pd_v.to_datetime(dates_a_v[:n_e])
                                ).sort_index()
                                ebitda_daily = ebitda_s.reindex(
                                    pd_v.date_range(ebitda_s.index.min(), price_sv.index.max(), freq='D')
                                ).interpolate(method='time')
                                ev_hist = price_sv * (info.get("shares_outstanding") or 1) + debt_v - cash_v
                                evebitda_hist = (ev_hist / ebitda_daily.reindex(price_sv.index, method='ffill')).replace([np.inf,-np.inf], np.nan)
                                evebitda_hist = evebitda_hist[evebitda_hist > 0]
                                evebitda_score = evebitda_hist.reindex(price_sv.index).apply(
                                    lambda v: score_val(v, thresh.get("ev_ebitda", {"v":(10,15,20,30),"inv":True})["v"], True) if v and not np.isnan(v) else None)
                                score_components.append(evebitda_score)
                                active_metrics.append("EV/EBITDA")
                    except: pass

                    try:
                        if use_opcf:
                            opcf_a_v = fin.get("operating_cf_annual", [])
                            sh_v2 = info.get("shares_outstanding") or 1
                            if opcf_a_v and dates_a_v:
                                n_o = min(len(opcf_a_v), len(dates_a_v))
                                opcf_s = pd_v.Series(
                                    [o/sh_v2 for o in opcf_a_v[:n_o]],
                                    index=pd_v.to_datetime(dates_a_v[:n_o])
                                ).sort_index()
                                opcf_daily = opcf_s.reindex(
                                    pd_v.date_range(opcf_s.index.min(), price_sv.index.max(), freq='D')
                                ).interpolate(method='time')
                                opcf_daily_r = opcf_daily.reindex(price_sv.index, method='ffill')
                                popcf_hist = (price_sv / opcf_daily_r.abs()).replace([np.inf,-np.inf], np.nan)
                                popcf_hist = popcf_hist[popcf_hist > 0]
                                popcf_score = popcf_hist.reindex(price_sv.index).apply(
                                    lambda v: score_val(v, thresh.get("pfcf", {"v":(12,20,35,55),"inv":True})["v"], True) if v and not np.isnan(v) else None)
                                score_components.append(popcf_score)
                                active_metrics.append("P/Op.Cash Flow")
                    except: pass

                    try:
                        if use_52w:
                            w52h = info.get("week52_high") or 0
                            w52l = info.get("week52_low") or 0
                            if w52h > 0 and w52l > 0 and w52h != w52l:
                                pos_52w = ((price_sv - w52l) / (w52h - w52l) * 100).clip(0, 100)
                                pos_52w_score = pos_52w.apply(
                                    lambda v: score_val(100-v, (80,60,40,20), False) if v is not None and not np.isnan(v) else None)
                                score_components.append(pos_52w_score)
                                active_metrics.append("Posizione 52W")
                    except: pass

                    try:
                        if use_fcf_conv:
                            fcf_a_v = fin.get("fcf_annual", [])
                            ni_a_v2 = fin.get("net_income_annual", [])
                            if fcf_a_v and ni_a_v2 and dates_a_v:
                                n_f = min(len(fcf_a_v), len(ni_a_v2), len(dates_a_v))
                                conv_vals = [f/n*100 if n and n != 0 else np.nan for f,n in zip(fcf_a_v[:n_f], ni_a_v2[:n_f])]
                                conv_s = pd_v.Series(conv_vals, index=pd_v.to_datetime(dates_a_v[:n_f])).sort_index()
                                conv_daily = conv_s.reindex(
                                    pd_v.date_range(conv_s.index.min(), price_sv.index.max(), freq='D')
                                ).interpolate(method='time')
                                conv_daily_r = conv_daily.reindex(price_sv.index, method='ffill')
                                conv_score = conv_daily_r.apply(
                                    lambda v: score_val(v, (120,100,80,50), False) if v is not None and not np.isnan(v) else None)
                                score_components.append(conv_score)
                                active_metrics.append("FCF Conversion")
                    except: pass

                    try:
                        if use_roic_wacc:
                            roic_v = metrics.get("roic")
                            sector_v2 = info.get("sector", "default")
                            from config.settings import DCF
                            wacc_v = DCF["wacc_by_sector"].get(sector_v2, DCF["wacc_by_sector"]["default"]) * 100
                            if roic_v is not None:
                                spread = roic_v - wacc_v
                                spread_series = pd_v.Series(spread, index=price_sv.index)
                                roic_wacc_score = spread_series.apply(
                                    lambda v: score_val(v, (15,8,0,-5), False) if v is not None and not np.isnan(v) else None)
                                score_components.append(roic_wacc_score)
                                active_metrics.append("ROIC vs WACC")
                    except: pass

                    try:
                        if use_evgp:
                            gp_a_v2 = fin.get("gross_profit_annual", [])
                            if gp_a_v2 and dates_a_v:
                                n_g = min(len(gp_a_v2), len(dates_a_v))
                                gp_s = pd_v.Series(gp_a_v2[:n_g], index=pd_v.to_datetime(dates_a_v[:n_g])).sort_index()
                                gp_daily = gp_s.reindex(
                                    pd_v.date_range(gp_s.index.min(), price_sv.index.max(), freq='D')
                                ).interpolate(method='time')
                                gp_daily_r = gp_daily.reindex(price_sv.index, method='ffill')
                                debt_v2 = info.get("total_debt") or 0
                                cash_v2 = info.get("total_cash") or 0
                                ev_hist2 = price_sv * (info.get("shares_outstanding") or 1) + debt_v2 - cash_v2
                                evgp_hist = (ev_hist2 / gp_daily_r).replace([np.inf,-np.inf], np.nan)
                                evgp_hist = evgp_hist[evgp_hist > 0]
                                evgp_score = evgp_hist.reindex(price_sv.index).apply(
                                    lambda v: score_val(v, (5,10,20,35), True) if v and not np.isnan(v) else None)
                                score_components.append(evgp_score)
                                active_metrics.append("EV/Gross Profit")
                    except: pass

                    try:
                        if use_gm_trend:
                            gp_a_v3 = fin.get("gross_profit_annual", [])
                            rv_a_v3  = fin.get("revenue_annual", [])
                            if gp_a_v3 and rv_a_v3 and dates_a_v and len(gp_a_v3) >= 2:
                                n_g = min(len(gp_a_v3), len(rv_a_v3), len(dates_a_v))
                                gm_vals = [g/r*100 if r and r != 0 else np.nan for g,r in zip(gp_a_v3[:n_g], rv_a_v3[:n_g])]
                                gm_s = pd_v.Series(gm_vals, index=pd_v.to_datetime(dates_a_v[:n_g])).sort_index()
                                gm_daily2 = gm_s.reindex(
                                    pd_v.date_range(gm_s.index.min(), price_sv.index.max(), freq='D')
                                ).interpolate(method='time')
                                gm_daily_r = gm_daily2.reindex(price_sv.index, method='ffill')
                                gm_trend_score = gm_daily_r.apply(
                                    lambda v: score_val(v, thresh.get("gm", {"v":(70,55,40,25),"inv":False})["v"], False) if v is not None and not np.isnan(v) else None)
                                score_components.append(gm_trend_score)
                                active_metrics.append("GM Trend")
                    except: pass

                if not score_components:
                    st.warning("Seleziona almeno una metrica con dati disponibili.")
                    st.info(f"Metriche selezionate ma senza dati: controlla che {ticker} abbia dati finanziari trimestrali sufficienti.")
                else:
                    # Media dei score disponibili
                    try:
                        # ── PESI PROFESSIONALI PER METRICA ────────────────
                        # Basati su affidabilità e potere predittivo accademico
                        METRIC_WEIGHTS = {
                            "P/E Trailing":      1.0,
                            "P/E Forward":       1.2,  # più predittivo del trailing
                            "PEG Ratio":         0.9,
                            "EV/EBITDA":         1.3,  # preferito dai professionisti M&A
                            "EV/EBIT":           1.2,
                            "P/Sales":           0.8,  # meno informativo dei multipli su utili
                            "P/Book":            0.7,  # meno rilevante nell'economia digitale
                            "P/FCF":             1.5,  # il più onesto — difficilmente manipolabile
                            "P/Op.Cash Flow":    1.3,
                            "Earnings Yield":    1.1,
                            "FCF Yield":         1.5,  # versione onesta dell'earnings yield
                            "EV/Gross Profit":   1.0,
                            "ROIC vs WACC":      1.4,  # misura creazione di valore reale
                            "FCF Conversion":    1.2,  # qualità degli utili
                            "Dist. da MA50":     0.5,  # tecnico — basso peso
                            "Dist. da MA200":    0.6,  # tecnico — basso peso
                            "RSI (14)":          0.5,  # tecnico — basso peso
                            "Posizione 52W":     0.5,  # tecnico — basso peso
                            "FCF Margin":        1.1,
                            "Gross Margin":      0.9,
                            "GM Trend (3Y)":     1.0,
                            "Momentum 3M":       0.6,  # tecnico — basso peso
                        }

                        combined_df = pd_v.DataFrame({
                            m: s for m, s in zip(active_metrics, score_components)
                        })

                        # Calcola media ponderata
                        weights = pd_v.Series({
                            m: METRIC_WEIGHTS.get(m, 1.0) for m in active_metrics
                        })

                        weighted_sum = pd_v.Series(0.0, index=combined_df.index)
                        total_weight = pd_v.Series(0.0, index=combined_df.index)

                        for m in active_metrics:
                            w = weights[m]
                            col = combined_df[m]
                            mask = col.notna()
                            weighted_sum[mask] += col[mask] * w
                            total_weight[mask] += w

                        combined_score = (weighted_sum / total_weight.replace(0, np.nan))
                    except Exception as e:
                        st.error(f"Errore nel calcolo score combinato: {e}")
                        combined_score = pd_v.Series(np.nan, index=price_sv.index)

                    # ── COSTRUISCI GRAFICO ─────────────────────
                    fig_val = go.Figure()

                    dates_arr  = list(price_sv.index)
                    prices_arr = list(price_sv.values)
                    scores_arr = list(combined_score.values)

                    # Raggruppa segmenti per colore
                    def get_seg_color(sc):
                        if sc is None or np.isnan(sc): return "#475569"
                        return score_to_color(sc)

                    seg_d = [[dates_arr[0]]]
                    seg_p = [[prices_arr[0]]]
                    seg_s = [scores_arr[0] if not np.isnan(scores_arr[0]) else 50]
                    cur_c = get_seg_color(seg_s[0])

                    for k in range(1, len(dates_arr)):
                        sv = scores_arr[k] if not np.isnan(scores_arr[k]) else scores_arr[k-1]
                        c  = get_seg_color(sv)
                        if c == cur_c:
                            seg_d[-1].append(dates_arr[k])
                            seg_p[-1].append(prices_arr[k])
                            seg_s[-1] = sv
                        else:
                            seg_d[-1].append(dates_arr[k])
                            seg_p[-1].append(prices_arr[k])
                            seg_d.append([dates_arr[k]])
                            seg_p.append([prices_arr[k]])
                            seg_s.append(sv)
                            cur_c = c

                    added_c = {}
                    for sd, sp, ss in zip(seg_d, seg_p, seg_s):
                        c   = get_seg_color(ss)
                        lbl = score_to_label(ss)
                        show_leg = c not in added_c
                        added_c[c] = lbl
                        sc_val = round(ss,1) if ss and not np.isnan(ss) else "N/D"
                        fig_val.add_trace(go.Scatter(
                            x=[str(d.date()) for d in sd],
                            y=sp,
                            mode="lines",
                            line=dict(color=c, width=2.5),
                            name=lbl if show_leg else None,
                            showlegend=show_leg,
                            hovertemplate=f"%{{x}}<br>Prezzo: {CUR}%{{y:.2f}}<br>Score Valuation: {sc_val}/100<br>Segnale: {lbl}<extra></extra>"
                        ))

                    # MA200
                    if show_ma200_ov:
                        fig_val.add_trace(go.Scatter(
                            x=[str(d.date()) for d in price_sv.index],
                            y=ma200_s.values,
                            mode="lines",
                            name="MA200",
                            line=dict(color="#FFFFFF", width=1, dash="dot"),
                            opacity=0.35
                        ))

                    metriche_str = " + ".join(active_metrics) if active_metrics else "Nessuna"
                    # ── SEGNALI AUTOMATICI ────────────────────
                    # Triangoli verdi dove score > 75 (forte opportunità)
                    # Triangoli rossi dove score < 25 (zona pericolosa)
                    try:
                        signal_dates_bull = []
                        signal_prices_bull = []
                        signal_dates_bear = []
                        signal_prices_bear = []

                        scores_clean = combined_score.dropna()
                        prices_clean = price_sv.reindex(scores_clean.index)

                        # Trova transizioni: entra in zona verde (score passa da <75 a >75)
                        prev_score = None
                        for date, sc in scores_clean.items():
                            if prev_score is not None:
                                if prev_score < 75 and sc >= 75:
                                    signal_dates_bull.append(str(date.date()))
                                    signal_prices_bull.append(float(prices_clean.loc[date]) if date in prices_clean.index else None)
                                elif prev_score > 25 and sc <= 25:
                                    signal_dates_bear.append(str(date.date()))
                                    signal_prices_bear.append(float(prices_clean.loc[date]) if date in prices_clean.index else None)
                            prev_score = sc

                        if signal_dates_bull:
                            fig_val.add_trace(go.Scatter(
                                x=signal_dates_bull,
                                y=[p * 0.97 for p in signal_prices_bull if p],
                                mode="markers",
                                name="Segnale BUY (score>75)",
                                marker=dict(
                                    symbol="triangle-up",
                                    size=12,
                                    color="#7C9BFF",
                                    line=dict(color="#fff", width=1)
                                )
                            ))

                        if signal_dates_bear:
                            fig_val.add_trace(go.Scatter(
                                x=signal_dates_bear,
                                y=[p * 1.03 for p in signal_prices_bear if p],
                                mode="markers",
                                name="Segnale SELL (score<25)",
                                marker=dict(
                                    symbol="triangle-down",
                                    size=12,
                                    color="#8C96A8",
                                    line=dict(color="#fff", width=1)
                                )
                            ))
                    except:
                        pass
                    fig_val.update_layout(
                        **PLOT_LAYOUT,
                        height=520,
                        title=f"{ticker} — Score Valuation: {metriche_str}",
                    )
                    fig_val.update_layout(legend=dict(
                        orientation="h", yanchor="bottom", y=1.02,
                        xanchor="left", x=0, font=dict(size=10)
                    ))
                    fig_val.update_yaxes(title=("Prezzo (" + CUR.strip() + ")"))
                    st.plotly_chart(fig_val, use_container_width=True)

                    # ── LEGENDA COLORATA ───────────────────────
                    legend_items = [
                        ("#7C9BFF","≥80","Molto economico — forte segnale d'acquisto"),
                        ("#7C9BFF","65-80","Economico — valutazione attraente"),
                        ("#A9BCFF","55-65","Lievemente economico"),
                        ("#E3A857","45-55","Nella media — valutazione equa"),
                        ("#FF9F43","35-45","Lievemente caro"),
                        ("#8C96A8","20-35","Caro — attenzione"),
                        ("#5A6478","<20","Molto caro — valutazione estrema"),
                    ]
                    leg_html = '<div style="display:flex; gap:6px; flex-wrap:wrap; margin-top:12px;">'
                    for clr, rng, lbl in legend_items:
                        leg_html += f'''<div style="display:flex;align-items:center;gap:5px;background:{clr}18;border:1px solid {clr}44;border-radius:8px;padding:5px 10px;">
                            <div style="width:10px;height:10px;background:{clr};border-radius:2px;flex-shrink:0;"></div>
                            <div>
                                <span style="font-size:0.72rem;color:{clr};font-weight:700;">{rng}</span>
                                <span style="font-size:0.67rem;color:#475569;margin-left:4px;">{lbl}</span>
                            </div>
                        </div>'''
                    leg_html += '</div>'
                    st.markdown(leg_html, unsafe_allow_html=True)

                    # ── SCORE ATTUALE ──────────────────────────
                    last_score = combined_score.dropna().iloc[-1] if not combined_score.dropna().empty else None
                    if last_score is not None:
                        lc = score_to_color(last_score)
                        ll = score_to_label(last_score)
                        st.markdown(f"""
                        <div class="nexus-card" style="margin-top:12px; border-color:{lc}44;">
                            <div style="display:flex; align-items:center; gap:20px; flex-wrap:wrap;">
                                <div>
                                    <div style="font-size:0.7rem; color:#475569; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px;">Score Valuation Attuale</div>
                                    <div style="font-size:2rem; font-weight:700; color:{lc}; font-family:'JetBrains Mono',monospace;">{round(last_score,1)}<span style="font-size:1rem; color:#475569;">/100</span></div>
                                </div>
                                <div style="background:{lc}22; border:1px solid {lc}; color:{lc}; padding:8px 20px; border-radius:50px; font-weight:700; font-size:0.9rem;">
                                    {ll}
                                </div>
                                <div style="font-size:0.78rem; color:#475569;">
                                    Metriche attive: <span style="color:#E2E8F0;">{metriche_str}</span>
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

            # 1. Prezzo + Volumi + MA
            with st.expander("📈 Prezzo, Volumi & Medie Mobili", expanded=True):
                ma20  = price_series.rolling(20).mean()
                ma50  = price_series.rolling(50).mean()
                ma200 = price_series.rolling(200).mean()

                fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    row_heights=[0.75, 0.25], vertical_spacing=0.04)
                fig.add_trace(go.Scatter(x=dates, y=closes, name="Prezzo",
                    line=dict(color="#6384FF", width=1.5)), row=1, col=1)
                fig.add_trace(go.Scatter(x=dates, y=ma20.values, name="MA20",
                    line=dict(color="#E3A857", width=1, dash="dot")), row=1, col=1)
                fig.add_trace(go.Scatter(x=dates, y=ma50.values, name="MA50",
                    line=dict(color="#7C9BFF", width=1, dash="dash")), row=1, col=1)
                fig.add_trace(go.Scatter(x=dates, y=ma200.values, name="MA200",
                    line=dict(color="#8C96A8", width=1, dash="longdash")), row=1, col=1)
                fig.add_trace(go.Bar(x=dates, y=volumes, name="Volume",
                    marker_color="#162038"), row=2, col=1)
                fig.update_layout(**PLOT_LAYOUT, height=480,
                    title=f"{ticker} — Prezzo, Medie Mobili & Volumi")
                st.plotly_chart(fig, use_container_width=True)

            # 2. Price vs EPS overlay
            with st.expander("📊 Prezzo vs EPS & Revenue Trimestrale"):
                dates_q  = fin.get("dates_quarterly", [])
                ni_q     = fin.get("net_income_quarterly", [])
                rv_q     = fin.get("revenue_quarterly", [])
                shares   = info.get("shares_outstanding") or 1

                if dates_q and ni_q:
                    eps_q = [round(n/shares, 4) for n in ni_q]
                    n = min(len(dates_q), len(eps_q))

                    col1, col2 = st.columns(2)
                    with col1:
                        fig = make_subplots(specs=[[{"secondary_y": True}]])
                        fig.add_trace(go.Scatter(
                            x=dates, y=closes, name="Prezzo",
                            line=dict(color="#6384FF", width=1.5)
                        ), secondary_y=False)
                        fig.add_trace(go.Bar(
                            x=dates_q[:n], y=eps_q[:n],
                            name=("EPS Trimestrale (" + CUR.strip() + ")"),
                            marker_color=[("#7C9BFF" if v >= 0 else "#8C96A8") for v in eps_q[:n]],
                            opacity=0.8
                        ), secondary_y=True)
                        fig.update_layout(**PLOT_LAYOUT, height=380,
                            title="Prezzo vs EPS Trimestrale")
                        fig.update_yaxes(title=("Prezzo (" + CUR.strip() + ")"), secondary_y=False)
                        fig.update_yaxes(title=("EPS (" + CUR.strip() + ")"), secondary_y=True)
                        st.plotly_chart(fig, use_container_width=True)

                    with col2:
                        if rv_q:
                            m = min(len(dates_q), len(rv_q))
                            fig = make_subplots(specs=[[{"secondary_y": True}]])
                            fig.add_trace(go.Scatter(
                                x=dates, y=closes, name="Prezzo",
                                line=dict(color="#6384FF", width=1.5)
                            ), secondary_y=False)
                            fig.add_trace(go.Bar(
                                x=dates_q[:m], y=[v/1e9 for v in rv_q[:m]],
                                name=("Revenue Trim. (" + CURF.strip() + " mld)"),
                                marker_color="#9DB2FF", opacity=0.8
                            ), secondary_y=True)
                            fig.update_layout(**PLOT_LAYOUT, height=380,
                                title="Prezzo vs Revenue Trimestrale")
                            fig.update_yaxes(title=("Prezzo (" + CUR.strip() + ")"), secondary_y=False)
                            fig.update_yaxes(title=("Revenue (" + CURF.strip() + " mld)"), secondary_y=True)
                            st.plotly_chart(fig, use_container_width=True)

            # 3. Revenue & Earnings trimestrali
            with st.expander("💵 Revenue & Earnings Trimestrali"):
                rv_q  = fin.get("revenue_quarterly", [])
                ni_q  = fin.get("net_income_quarterly", [])
                dt_q  = fin.get("dates_quarterly", [])
                if rv_q and dt_q:
                    n = min(len(rv_q), len(dt_q))
                    fig = go.Figure()
                    fig.add_trace(go.Bar(x=dt_q[:n], y=[v/1e9 for v in rv_q[:n]],
                        name=("Revenue (" + CURF.strip() + " mld)"), marker_color="#6384FF"))
                    if ni_q:
                        m = min(n, len(ni_q))
                        fig.add_trace(go.Bar(x=dt_q[:m], y=[v/1e9 for v in ni_q[:m]],
                            name=("Net Income (" + CURF.strip() + " mld)"), marker_color="#7C9BFF"))
                    fig.update_layout(**PLOT_LAYOUT, height=350,
                        title=("Revenue & Net Income Trimestrale (" + CURF.strip() + " mld)"), barmode="group")
                    st.plotly_chart(fig, use_container_width=True)

            # 4. Waterfall FCF
            with st.expander("🌊 Waterfall — Da Revenue a FCF"):
                rv  = (info.get("revenue_ttm") or 0)/1e9
                gp  = rv * (metrics.get("gross_margin") or 0)/100
                op  = rv * (metrics.get("operating_margin") or 0)/100
                ni  = (info.get("net_income") or 0)/1e9
                fcf = (info.get("free_cashflow") or 0)/1e9
                cogs= rv - gp
                opex= gp - op
                other= op - ni
                capex= ni - fcf

                fig = go.Figure(go.Waterfall(
                    name="Bridge",
                    orientation="v",
                    measure=["absolute","relative","relative","relative","relative","total"],
                    x=["Revenue","- COGS","- OpEx","- Tasse/Altro","- CapEx","FCF"],
                    y=[rv, -cogs, -opex, -other, -capex, fcf],
                    connector={"line":{"color":"#475569"}},
                    increasing={"marker":{"color":"#7C9BFF"}},
                    decreasing={"marker":{"color":"#8C96A8"}},
                    totals={"marker":{"color":"#6384FF"}},
                    text=[f"{CURF}{round(v,2)}B" for v in [rv,-cogs,-opex,-other,-capex,fcf]],
                    textposition="outside",
                ))
                fig.update_layout(**PLOT_LAYOUT, height=380,
                    title=("Waterfall: Da Revenue a Free Cash Flow (" + CURF.strip() + " mld)"))
                st.plotly_chart(fig, use_container_width=True)

            # 4b. EV/EBITDA Storico
            with st.expander("📊 EV/EBITDA Storico vs Media"):
                dates_a  = fin.get("dates_annual", [])
                ebitda_a = fin.get("ebitda_annual", [])
                debt_a   = fin.get("total_debt_annual", [])
                cash_a   = fin.get("cash_annual", [])
                eq_a     = fin.get("total_equity_annual", [])

                if dates_a and ebitda_a and len(ebitda_a) >= 2:
                    ev_ebitda_hist = []
                    for i in range(min(len(dates_a), len(ebitda_a))):
                        ebitda_v = ebitda_a[i] if i < len(ebitda_a) else 0
                        debt_v   = debt_a[i]   if i < len(debt_a)   else 0
                        cash_v   = cash_a[i]   if i < len(cash_a)   else 0
                        eq_v     = eq_a[i]      if i < len(eq_a)     else 0
                        ev_v     = eq_v + debt_v - cash_v
                        if ebitda_v and ebitda_v > 0:
                            ev_ebitda_hist.append(round(ev_v / ebitda_v, 2))
                        else:
                            ev_ebitda_hist.append(None)

                    valid = [v for v in ev_ebitda_hist if v is not None]
                    avg_ev_ebitda = round(sum(valid)/len(valid), 2) if valid else None
                    current_ev_ebitda = info.get("ev_ebitda")

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=dates_a[:len(ev_ebitda_hist)],
                        y=ev_ebitda_hist,
                        name="EV/EBITDA Storico",
                        line=dict(color="#6384FF", width=2),
                        mode="lines+markers",
                        marker=dict(size=8)
                    ))
                    if avg_ev_ebitda:
                        fig.add_hline(y=avg_ev_ebitda, line_color="#E3A857",
                            line_dash="dash",
                            annotation_text=f"Media storica: {avg_ev_ebitda}x")
                    if current_ev_ebitda:
                        fig.add_hline(y=current_ev_ebitda, line_color="#7C9BFF",
                            line_dash="dot",
                            annotation_text=f"Attuale: {current_ev_ebitda}x")
                    fig.update_layout(**PLOT_LAYOUT, height=350,
                        title="EV/EBITDA Storico vs Media Storica")
                    fig.update_yaxes(title="EV/EBITDA (x)")
                    st.plotly_chart(fig, use_container_width=True)

                    if avg_ev_ebitda and current_ev_ebitda:
                        premium = round((current_ev_ebitda/avg_ev_ebitda - 1)*100, 1)
                        color_p = "#8C96A8" if premium > 20 else "#7C9BFF" if premium < -10 else "#E3A857"
                        st.markdown(f"""
                        <div class="nexus-card">
                            <span style="color:#94A3B8; font-size:0.82rem;">EV/EBITDA attuale vs media storica: </span>
                            <span style="color:{color_p}; font-weight:700; font-family:'JetBrains Mono',monospace;">
                                {'+'if premium>0 else ''}{premium}%
                            </span>
                            <span style="color:#475569; font-size:0.78rem; margin-left:8px;">
                                {"⚠️ Sopra la media storica — valutazione elevata" if premium > 20 else "✓ Sotto la media storica — potenzialmente economico" if premium < -10 else "~ In linea con la media storica"}
                            </span>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("Dati storici EV/EBITDA non sufficienti.")

            # 4c. DuPont Decomposition ROE
            with st.expander("🔬 DuPont Decomposition — ROE Analysis"):
                st.markdown('<div style="font-size:0.78rem; color:#94A3B8; margin-bottom:12px;">Il modello DuPont scompone il ROE in 3 driver che si moltiplicano tra loro: <b>Margine netto</b> (profittabilità) × <b>Rotazione degli asset</b> (efficienza) × <b>Leva finanziaria</b>. Per essere corretti, i tre driver devono venire dallo <b>stesso periodo</b>: qui si usa l\'ultimo esercizio annuale completo, con attivo e patrimonio netto medi (inizio + fine anno).</div>', unsafe_allow_html=True)

                ni_l  = fin.get("net_income_annual") or []
                rv_l  = fin.get("revenue_annual") or []
                ta_l  = fin.get("total_assets_annual") or []
                eq_l  = fin.get("total_equity_annual") or []
                dt_l  = fin.get("dates_annual") or []

                def _avg_first_two(lst):
                    vals = [v for v in lst[:2] if v]
                    return sum(vals) / len(vals) if vals else None

                ni_a  = ni_l[0] if ni_l else None
                rv_a  = rv_l[0] if rv_l else None
                ta_avg = _avg_first_two(ta_l)
                eq_avg = _avg_first_two(eq_l)

                if ni_a is None or not rv_a or not ta_avg or not eq_avg or eq_avg <= 0:
                    st.info("Dati di bilancio insufficienti per la scomposizione DuPont (servono utile, ricavi, attivo e patrimonio netto positivo).")
                else:
                    nm   = ni_a / rv_a
                    at   = rv_a / ta_avg
                    lev  = ta_avg / eq_avg
                    roe  = nm * at * lev
                    fy   = dt_l[0][:4] if dt_l else "ultimo esercizio"

                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.markdown(metric_html("Margine netto", fmt(nm * 100, suffix="%"), sub="Profittabilità"), unsafe_allow_html=True)
                    c2.markdown('<div class="metric-box" style="text-align:center;padding:14px;"><div class="metric-label">&nbsp;</div><div style="font-size:2rem;color:#475569;">×</div></div>', unsafe_allow_html=True)
                    c3.markdown(metric_html("Rotazione asset", fmt(at, suffix="x"), sub="Efficienza"), unsafe_allow_html=True)
                    c4.markdown('<div class="metric-box" style="text-align:center;padding:14px;"><div class="metric-label">&nbsp;</div><div style="font-size:2rem;color:#475569;">×</div></div>', unsafe_allow_html=True)
                    c5.markdown(metric_html("Leva finanziaria", fmt(lev, suffix="x"), sub="Attivo ÷ Patrimonio"), unsafe_allow_html=True)

                    roe_ttm = metrics.get("roe")
                    ttm_txt = f' · ROE ultimi 12 mesi (scheda Qualità): <span style="color:#E2E8F0;">{roe_ttm:.1f}%</span>' if roe_ttm else ""
                    st.markdown(f'<div style="text-align:center;margin:16px 0;"><div style="font-size:0.72rem;color:#475569;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">ROE esercizio {fy}</div><div style="font-size:2.5rem;font-weight:700;color:#6384FF;font-family:\'JetBrains Mono\',monospace;">{roe * 100:.1f}%</div><div style="font-size:0.78rem;color:#475569;margin-top:4px;">= {nm * 100:.1f}% × {at:.2f} × {lev:.2f}{ttm_txt}</div></div>', unsafe_allow_html=True)

                    # Grafico a cascata: come si costruisce il ROE
                    step1 = nm * 100
                    step2 = nm * at * 100
                    step3 = roe * 100
                    fig = go.Figure(go.Waterfall(
                        x=["Margine netto", "× Rotazione asset", "× Leva finanziaria", "ROE"],
                        measure=["absolute", "relative", "relative", "total"],
                        y=[step1, step2 - step1, step3 - step2, 0],
                        text=[f"{step1:.1f}%", f"×{at:.2f} → {step2:.1f}%", f"×{lev:.2f} → {step3:.1f}%", f"{step3:.1f}%"],
                        textposition="outside",
                        increasing=dict(marker=dict(color="#7C9BFF")),
                        decreasing=dict(marker=dict(color="#8C96A8")),
                        totals=dict(marker=dict(color="#6384FF")),
                        connector=dict(line=dict(color="#475569", dash="dot")),
                    ))
                    fig.update_layout(**PLOT_LAYOUT, height=360, showlegend=False,
                                      title=f"Come si costruisce il ROE — esercizio {fy}")
                    fig.update_yaxes(title="Punti percentuali di ROE")
                    st.plotly_chart(fig, use_container_width=True)

                    # Interpretazione (costruita in Python: nessuna riga vuota nell'HTML)
                    parts = []
                    # quanto ciascun driver è sopra un valore tipico (margine 10%, rotazione 0.7x, leva 2x)
                    contrib = {"profittabilità (margine netto)": np.log(max(nm, 1e-6) / 0.10),
                               "efficienza degli asset": np.log(max(at, 1e-6) / 0.7),
                               "leva finanziaria": np.log(max(lev, 1e-6) / 2.0)}
                    dominant = max(contrib, key=contrib.get)
                    if nm > 0.15:
                        parts.append("Margini elevati indicano un forte potere di prezzo.")
                    elif nm < 0.05:
                        parts.append("Margini bassi: ogni euro di ricavi lascia poco utile.")
                    if at > 1:
                        parts.append("Alta rotazione degli asset: l'azienda genera molti ricavi rispetto al capitale impiegato.")
                    elif at < 0.4:
                        parts.append("Rotazione bassa: business che richiede molti asset per generare ricavi.")
                    if lev > 3:
                        parts.append("Leva elevata: il debito amplifica il ROE, ma anche il rischio nelle fasi negative.")
                    elif lev < 1.5:
                        parts.append("Leva contenuta: il ROE non è gonfiato dal debito, segno di qualità.")
                    if roe_ttm and abs(roe_ttm - roe * 100) > 10:
                        parts.append(f"Il ROE degli ultimi 12 mesi ({roe_ttm:.1f}%) è molto diverso da quello dell'esercizio {fy}: i conti sono cambiati molto nell'ultimo anno.")
                    interp = " ".join(parts)
                    st.markdown(f'<div class="nexus-card"><div style="font-size:0.82rem;color:#94A3B8;line-height:1.6;"><b style="color:#E2E8F0;">Interpretazione:</b> il ROE dell\'esercizio {fy} ({roe * 100:.1f}%) è guidato soprattutto dalla <b style="color:#6384FF;">{dominant}</b>. {interp}</div></div>', unsafe_allow_html=True)

            # 5. Earnings Surprise
            with st.expander("🎯 Earnings Surprise History"):
                analyst = data.get("analyst", {})
                surprises = analyst.get("earnings_surprise", [])
                if surprises:
                    df_s = pd.DataFrame(surprises)
                    if "surprisePercent" in df_s.columns:
                        colors_s = ["#7C9BFF" if v >= 0 else "#8C96A8" for v in df_s["surprisePercent"]]
                        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=["Surprise % vs Stima", "EPS Atteso vs Reale"])
                        fig.add_trace(go.Bar(
                            x=list(range(len(df_s))),
                            y=df_s["surprisePercent"].tolist(),
                            marker_color=colors_s,
                            text=[f"{v:.1f}%" for v in df_s["surprisePercent"]],
                            textposition="outside", name="Surprise %"
                        ), row=1, col=1)
                        if "epsEstimate" in df_s.columns and "epsActual" in df_s.columns:
                            fig.add_trace(go.Scatter(x=list(range(len(df_s))),
                                y=df_s["epsEstimate"].tolist(), name="Stima",
                                line=dict(color="#E3A857", dash="dash")), row=1, col=2)
                            fig.add_trace(go.Scatter(x=list(range(len(df_s))),
                                y=df_s["epsActual"].tolist(), name="Reale",
                                line=dict(color="#6384FF")), row=1, col=2)
                        fig.update_layout(**PLOT_LAYOUT, height=320,
                            title="Earnings Surprise — Ultimi 8 Trimestri")
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Dati earnings surprise non disponibili.")

            # 6. Insider transactions
            with st.expander("🏛️ Insider Transactions"):
                insider = data.get("insider", {})
                transactions = insider.get("transactions", [])
                if transactions:
                    df_ins = pd.DataFrame(transactions)
                    st.dataframe(df_ins, use_container_width=True, height=300)
                else:
                    st.info("Dati insider transactions non disponibili.")

            # 7. P/E Multiplo Storico nel Tempo
            with st.expander("📐 Multipli Storici — Come è Cambiata la Valutazione"):
                import pandas as pd_pe

                # ── SELEZIONE MULTIPLO ─────────────────────────
                multiplo_sel = st.selectbox(
                    "Seleziona multiplo da visualizzare",
                    ["P/E Trailing", "EV/EBITDA", "P/Sales", "P/FCF", "FCF Yield %", "Earnings Yield %"],
                    key="multiplo_storico_sel"
                )

                price_s_pe = pd_pe.Series(closes, index=pd_pe.to_datetime(dates))
                ni_ttm_d  = fin.get("ni_ttm_dates", [])
                ni_ttm_v  = fin.get("ni_ttm_values", [])
                rv_ttm_d  = fin.get("rv_ttm_dates", [])
                rv_ttm_v  = fin.get("rv_ttm_values", [])
                ni_a_pe   = fin.get("net_income_annual", [])
                rv_a_pe   = fin.get("revenue_annual", [])
                fcf_a_pe  = fin.get("fcf_annual", [])
                ebitda_a  = fin.get("ebitda_annual", [])
                dt_a_pe   = fin.get("dates_annual", [])
                sh_pe     = info.get("shares_outstanding") or 1
                debt_pe   = info.get("total_debt") or 0
                cash_pe   = info.get("total_cash") or 0

                def build_eps_series(ni_ttm_d, ni_ttm_v, ni_a, dt_a, sh, price_idx):
                    """Costruisce serie EPS giornaliera combinando TTM e annuali"""
                    series_list = []
                    if ni_ttm_d and ni_ttm_v:
                        ttm_s = pd_pe.Series(
                            [n/sh for n in ni_ttm_v],
                            index=pd_pe.to_datetime(ni_ttm_d)
                        ).sort_index()
                        ttm_daily = ttm_s.reindex(
                            pd_pe.date_range(ttm_s.index.min(), price_idx.max(), freq='D'),
                            method='ffill'
                        )
                        series_list.append(ttm_daily)
                    if ni_a and dt_a:
                        n_a = min(len(ni_a), len(dt_a))
                        ann_s = pd_pe.Series(
                            [n/sh for n in ni_a[:n_a]],
                            index=pd_pe.to_datetime(dt_a[:n_a])
                        ).sort_index()
                        full_idx = pd_pe.date_range(ann_s.index.min(), price_idx.max(), freq='D')
                        ann_daily = ann_s.reindex(full_idx).ffill().bfill()
                        series_list.append(ann_daily)
                    if not series_list:
                        return pd_pe.Series(np.nan, index=price_idx)
                    if len(series_list) >= 2:
                        ttm_start = series_list[0].first_valid_index()
                        ann_clipped = series_list[1].copy()
                        if ttm_start is not None:
                            ann_clipped[ann_clipped.index >= ttm_start] = np.nan
                        combined = ann_clipped.combine_first(series_list[0])
                    else:
                        combined = series_list[0]
                    return combined.reindex(price_idx, method='ffill')

                try:
                    mult_hist = None
                    mult_label = multiplo_sel
                    cap_max = 100
                    cap_min = 0
                    is_yield = False

                    if multiplo_sel == "P/E Trailing":
                        eps_s = build_eps_series(ni_ttm_d, ni_ttm_v, ni_a_pe, dt_a_pe, sh_pe, price_s_pe.index)
                        mult_hist = (price_s_pe / eps_s.abs()).replace([np.inf,-np.inf], np.nan)
                        cap_max = 100
                        current_val = info.get("pe_trailing")

                    elif multiplo_sel == "EV/EBITDA":
                        ebitda_ttm_d = fin.get("ebitda_ttm_dates", [])
                        ebitda_ttm_v = fin.get("ebitda_ttm_values", [])
                        if ebitda_ttm_d and ebitda_ttm_v:
                            ebitda_s = pd_pe.Series(ebitda_ttm_v, index=pd_pe.to_datetime(ebitda_ttm_d)).sort_index()
                            ebitda_daily = ebitda_s.reindex(
                                pd_pe.date_range(ebitda_s.index.min(), price_s_pe.index.max(), freq='D'),
                                method='ffill'
                            )
                            ebitda_aligned = ebitda_daily.reindex(price_s_pe.index, method='ffill')
                        elif ebitda_a and dt_a_pe:
                            n_e = min(len(ebitda_a), len(dt_a_pe))
                            ebitda_s = pd_pe.Series(ebitda_a[:n_e], index=pd_pe.to_datetime(dt_a_pe[:n_e])).sort_index()
                            full_idx = pd_pe.date_range(ebitda_s.index.min(), price_s_pe.index.max(), freq='D')
                            ebitda_aligned = ebitda_s.reindex(full_idx).ffill().bfill().reindex(price_s_pe.index, method='ffill')
                        else:
                            ebitda_aligned = None
                        if ebitda_aligned is not None:
                            ev_hist = price_s_pe * sh_pe + debt_pe - cash_pe
                            mult_hist = (ev_hist / ebitda_aligned.abs()).replace([np.inf,-np.inf], np.nan)
                        cap_max = 60
                        current_val = info.get("ev_ebitda")

                    elif multiplo_sel == "P/Sales":
                        rev_s = build_eps_series(rv_ttm_d, rv_ttm_v, rv_a_pe, dt_a_pe, sh_pe, price_s_pe.index)
                        mult_hist = (price_s_pe / rev_s.abs()).replace([np.inf,-np.inf], np.nan)
                        cap_max = 30
                        current_val = info.get("price_to_sales")

                    elif multiplo_sel == "P/FCF":
                        if fcf_a_pe and dt_a_pe:
                            n_f = min(len(fcf_a_pe), len(dt_a_pe))
                            fcfps_s = pd_pe.Series(
                                [f/sh_pe for f in fcf_a_pe[:n_f]],
                                index=pd_pe.to_datetime(dt_a_pe[:n_f])
                            ).sort_index()
                            full_idx = pd_pe.date_range(fcfps_s.index.min(), price_s_pe.index.max(), freq='D')
                            fcfps_daily = fcfps_s.reindex(full_idx).ffill().bfill()
                            fcfps_aligned = fcfps_daily.reindex(price_s_pe.index, method='ffill')
                            mult_hist = (price_s_pe / fcfps_aligned.abs()).replace([np.inf,-np.inf], np.nan)
                        cap_max = 80
                        current_val = metrics.get("p_fcf")

                    elif multiplo_sel == "FCF Yield %":
                        if fcf_a_pe and dt_a_pe:
                            n_f = min(len(fcf_a_pe), len(dt_a_pe))
                            fcfps_s = pd_pe.Series(
                                [f/sh_pe for f in fcf_a_pe[:n_f]],
                                index=pd_pe.to_datetime(dt_a_pe[:n_f])
                            ).sort_index()
                            full_idx = pd_pe.date_range(fcfps_s.index.min(), price_s_pe.index.max(), freq='D')
                            fcfps_daily = fcfps_s.reindex(full_idx).ffill().bfill()
                            fcfps_aligned = fcfps_daily.reindex(price_s_pe.index, method='ffill')
                            mult_hist = (fcfps_aligned / price_s_pe * 100).replace([np.inf,-np.inf], np.nan)
                        cap_max = 20
                        cap_min = -5
                        is_yield = True
                        current_val = metrics.get("fcf_yield")

                    elif multiplo_sel == "Earnings Yield %":
                        eps_s = build_eps_series(ni_ttm_d, ni_ttm_v, ni_a_pe, dt_a_pe, sh_pe, price_s_pe.index)
                        mult_hist = (eps_s / price_s_pe * 100).replace([np.inf,-np.inf], np.nan)
                        cap_max = 15
                        cap_min = -5
                        is_yield = True
                        current_val = metrics.get("earnings_yield")

                    if mult_hist is not None:
                        mult_hist = mult_hist[(mult_hist > cap_min) & (mult_hist < cap_max)]
                        avg_m  = mult_hist.mean()
                        med_m  = mult_hist.median()
                        suffix = "%" if is_yield else "x"

                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=[str(d.date()) for d in mult_hist.index],
                            y=mult_hist.values,
                            name=mult_label,
                            line=dict(color="#6384FF", width=1.5),
                            fill="tozeroy",
                            fillcolor="rgba(99,132,255,0.05)"
                        ))
                        fig.add_hline(y=avg_m, line_color="#E3A857", line_dash="dash",
                            annotation_text=f"Media: {round(avg_m,1)}{suffix}")
                        fig.add_hline(y=med_m, line_color="#7C9BFF", line_dash="dot",
                            annotation_text=f"Mediana: {round(med_m,1)}{suffix}")
                        if current_val:
                            fig.add_hline(y=current_val, line_color="#E2E8F0", line_width=2,
                                annotation_text=f"Attuale: {round(current_val,1)}{suffix}")

                        fig.update_layout(**PLOT_LAYOUT, height=400,
                            title=f"{ticker} — {mult_label} Storico")
                        fig.update_yaxes(title=f"{mult_label} ({suffix})")
                        st.plotly_chart(fig, use_container_width=True)

                        if current_val:
                            if is_yield:
                                pct = (mult_hist > current_val).mean() * 100
                                label_eco = "alto — buon rendimento in cassa"
                                label_med = "nella media storica"
                                label_car = "basso rispetto alla storia"
                            else:
                                pct = (mult_hist < current_val).mean() * 100
                                label_eco = "economico rispetto alla storia"
                                label_med = "nella media storica"
                                label_car = "caro rispetto alla storia"

                            pct_color = "#7C9BFF" if pct < 30 else "#E3A857" if pct < 70 else "#8C96A8"
                            st.markdown(f"""
                            <div class="nexus-card">
                                <span style="color:#94A3B8; font-size:0.82rem;">{mult_label} attuale ({round(current_val,1)}{suffix}) è al </span>
                                <span style="color:{pct_color}; font-weight:700; font-size:1.1rem;">{round(pct,0)}° percentile</span>
                                <span style="color:#94A3B8; font-size:0.82rem;"> della sua storia — </span>
                                <span style="color:{pct_color}; font-weight:600;">{"economico rispetto alla storia" if pct < 30 else "nella media storica" if pct < 70 else "caro rispetto alla storia"}</span>
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.info(f"Dati insufficienti per {mult_label}.")

                except Exception as e:
                    st.info(f"Dati insufficienti per il multiplo storico: {e}")

            # 8. Margini Storici Annuali
            with st.expander("📊 Margini Storici — Efficienza nel Tempo"):
                dates_a_m = fin.get("dates_annual", [])
                rv_a_m    = fin.get("revenue_annual", [])
                gp_a_m    = fin.get("gross_profit_annual", [])
                oi_a_m    = fin.get("operating_income_annual", [])
                ni_a_m    = fin.get("net_income_annual", [])
                fcf_a_m   = fin.get("fcf_annual", [])

                if dates_a_m and rv_a_m:
                    n_m = min(len(dates_a_m), len(rv_a_m))
                    fig = go.Figure()

                    if gp_a_m:
                        m = min(n_m, len(gp_a_m))
                        gm_vals = [round(g/r*100,1) if r and r!=0 else None for g,r in zip(gp_a_m[:m], rv_a_m[:m])]
                        fig.add_trace(go.Scatter(x=dates_a_m[:m], y=gm_vals, name="Gross Margin %",
                            line=dict(color="#6384FF", width=2), mode="lines+markers", marker=dict(size=8)))
                    if oi_a_m:
                        m = min(n_m, len(oi_a_m))
                        om_vals = [round(o/r*100,1) if r and r!=0 else None for o,r in zip(oi_a_m[:m], rv_a_m[:m])]
                        fig.add_trace(go.Scatter(x=dates_a_m[:m], y=om_vals, name="Operating Margin %",
                            line=dict(color="#7C9BFF", width=2), mode="lines+markers", marker=dict(size=8)))
                    if ni_a_m:
                        m = min(n_m, len(ni_a_m))
                        nm_vals = [round(n/r*100,1) if r and r!=0 else None for n,r in zip(ni_a_m[:m], rv_a_m[:m])]
                        fig.add_trace(go.Scatter(x=dates_a_m[:m], y=nm_vals, name="Net Margin %",
                            line=dict(color="#E3A857", width=2), mode="lines+markers", marker=dict(size=8)))
                    if fcf_a_m:
                        m = min(n_m, len(fcf_a_m))
                        fm_vals = [round(f/r*100,1) if r and r!=0 else None for f,r in zip(fcf_a_m[:m], rv_a_m[:m])]
                        fig.add_trace(go.Scatter(x=dates_a_m[:m], y=fm_vals, name="FCF Margin %",
                            line=dict(color="#9DB2FF", width=2, dash="dash"), mode="lines+markers", marker=dict(size=8)))

                    fig.add_hline(y=0, line_color="#475569", line_width=1)
                    fig.update_layout(**PLOT_LAYOUT, height=400,
                        title=f"{ticker} — Margini Storici Annuali (%)")
                    fig.update_yaxes(title="Margine (%)")
                    st.plotly_chart(fig, use_container_width=True)

                    # Trend analysis
                    if gp_a_m and len(gp_a_m) >= 2 and rv_a_m:
                        gm_now  = gp_a_m[0]/rv_a_m[0]*100 if rv_a_m[0] else 0
                        gm_prev = gp_a_m[-1]/rv_a_m[-1]*100 if rv_a_m[-1] else 0
                        trend_c = "#7C9BFF" if gm_now > gm_prev else "#8C96A8"
                        trend_t = "in espansione ↑" if gm_now > gm_prev else "in contrazione ↓"
                        st.markdown(f"""
                        <div class="nexus-card">
                            <span style="color:#94A3B8; font-size:0.82rem;">Gross Margin: da {round(gm_prev,1)}% a {round(gm_now,1)}% — </span>
                            <span style="color:{trend_c}; font-weight:700;">{trend_t}</span>
                            <span style="color:#475569; font-size:0.78rem; margin-left:8px;">
                                {"Pricing power in crescita — ottimo segnale." if gm_now > gm_prev else "Pressione competitiva o inflazione dei costi — monitorare."}
                            </span>
                        </div>
                        """, unsafe_allow_html=True)

            # 9. Revenue Growth YoY
            with st.expander("📈 Revenue Growth YoY — Accelerazione o Decelerazione?"):
                rv_q_g  = fin.get("revenue_quarterly", [])
                dt_q_g  = fin.get("dates_quarterly", [])

                if rv_q_g and dt_q_g and len(rv_q_g) >= 5:
                    import pandas as pd_g
                    rv_series_g = pd_g.Series(rv_q_g, index=pd_g.to_datetime(dt_q_g)).sort_index()
                    yoy_growth  = rv_series_g.pct_change(4) * 100  # YoY = confronto con stesso trimestre anno prima

                    col1, col2 = st.columns(2)
                    with col1:
                        colors_yoy = ["#7C9BFF" if v >= 0 else "#8C96A8" for v in yoy_growth.dropna().values]
                        fig = go.Figure(go.Bar(
                            x=[str(d.date()) for d in yoy_growth.dropna().index],
                            y=yoy_growth.dropna().values,
                            marker_color=colors_yoy,
                            text=[f"{round(v,1)}%" for v in yoy_growth.dropna().values],
                            textposition="outside"
                        ))
                        fig.add_hline(y=0, line_color="#475569", line_width=1)
                        fig.update_layout(**PLOT_LAYOUT, height=350,
                            title="Revenue Growth YoY (%) — Trimestrale")
                        fig.update_yaxes(title="Crescita YoY (%)")
                        st.plotly_chart(fig, use_container_width=True)

                    with col2:
                        # Revenue assoluta con trend
                        fig = go.Figure()
                        fig.add_trace(go.Bar(
                            x=[str(d.date()) for d in rv_series_g.index],
                            y=[v/1e9 for v in rv_series_g.values],
                            name=("Revenue (" + CURF.strip() + " mld)"),
                            marker_color="#6384FF", opacity=0.8
                        ))
                        # Trend line
                        import numpy as np_g
                        if len(rv_series_g) >= 4:
                            x_num = np_g.arange(len(rv_series_g))
                            z = np_g.polyfit(x_num, [v/1e9 for v in rv_series_g.values], 1)
                            p = np_g.poly1d(z)
                            fig.add_trace(go.Scatter(
                                x=[str(d.date()) for d in rv_series_g.index],
                                y=p(x_num),
                                name="Trend",
                                line=dict(color="#E3A857", width=2, dash="dash")
                            ))
                        fig.update_layout(**PLOT_LAYOUT, height=350,
                            title=("Revenue Trimestrale (" + CURF.strip() + " mld) con Trend"))
                        fig.update_yaxes(title=("Revenue (" + CURF.strip() + " mld)"))
                        st.plotly_chart(fig, use_container_width=True)

                    # Segnale decelerazione
                    yoy_clean = yoy_growth.dropna()
                    if len(yoy_clean) >= 3:
                        last3 = yoy_clean.iloc[-3:].values
                        if last3[-1] < last3[-2] < last3[-3]:
                            st.markdown("""<div class="red-flag"><div style="font-weight:600;color:#8C96A8;">⚠ Decelerazione della crescita per 3 trimestri consecutivi</div>
                            <div style="font-size:0.78rem;color:#94A3B8;margin-top:4px;">La crescita dei ricavi sta rallentando — monitorare i prossimi trimestri.</div></div>""", unsafe_allow_html=True)
                        elif last3[-1] > last3[-2] > last3[-3]:
                            st.markdown("""<div class="green-flag"><div style="font-weight:600;color:#7C9BFF;">✓ Accelerazione della crescita per 3 trimestri consecutivi</div>
                            <div style="font-size:0.78rem;color:#94A3B8;margin-top:4px;">La crescita dei ricavi sta accelerando — segnale positivo.</div></div>""", unsafe_allow_html=True)

            # 10. FCF Yield Storico
            with st.expander("💰 FCF Yield Storico — Quanto Rendeva la Cassa"):
                import pandas as pd_fy
                price_s_fy = pd_fy.Series(closes, index=pd_fy.to_datetime(dates))
                fcf_a_fy   = fin.get("fcf_annual", [])
                dt_a_fy    = fin.get("dates_annual", [])
                sh_fy      = info.get("shares_outstanding") or 1
                sh_fy_val  = sh_fy

                if fcf_a_fy and dt_a_fy:
                    try:
                        n_fy = min(len(fcf_a_fy), len(dt_a_fy))
                        fcfps_s = pd_fy.Series(
                            [f/sh_fy_val for f in fcf_a_fy[:n_fy]],
                            index=pd_fy.to_datetime(dt_a_fy[:n_fy])
                        ).sort_index()
                        full_idx_fy = pd_fy.date_range(fcfps_s.index.min(), price_s_fy.index.max(), freq='D')
                        fcfps_daily = fcfps_s.reindex(full_idx_fy).interpolate(method='time')
                        fcfps_aligned = fcfps_daily.reindex(price_s_fy.index, method='ffill')
                        fcf_yield_hist = (fcfps_aligned / price_s_fy * 100).replace([np.inf,-np.inf], np.nan)
                        fcf_yield_hist = fcf_yield_hist[(fcf_yield_hist > -50) & (fcf_yield_hist < 50)]

                        avg_fy = fcf_yield_hist.mean()
                        current_fy = metrics.get("fcf_yield")

                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=[str(d.date()) for d in fcf_yield_hist.index],
                            y=fcf_yield_hist.values,
                            name="FCF Yield %",
                            line=dict(color="#7C9BFF", width=1.5),
                            fill="tozeroy",
                            fillcolor="rgba(124,155,255,0.08)"
                        ))
                        fig.add_hline(y=avg_fy, line_color="#E3A857", line_dash="dash",
                            annotation_text=f"Media storica: {round(avg_fy,2)}%")
                        if current_fy:
                            fig.add_hline(y=current_fy, line_color="#E2E8F0", line_width=2,
                                annotation_text=f"Attuale: {round(current_fy,2)}%")
                        fig.update_layout(**PLOT_LAYOUT, height=360,
                            title=f"{ticker} — FCF Yield Storico (%)")
                        fig.update_yaxes(title="FCF Yield (%)")
                        st.plotly_chart(fig, use_container_width=True)

                        if current_fy and avg_fy:
                            pct_fy = (fcf_yield_hist < current_fy).mean() * 100
                            pct_color_fy = "#7C9BFF" if pct_fy > 70 else "#E3A857" if pct_fy > 30 else "#8C96A8"
                            st.markdown(f"""
                            <div class="nexus-card">
                                <span style="color:#94A3B8; font-size:0.82rem;">FCF Yield attuale ({round(current_fy,2)}%) è al </span>
                                <span style="color:{pct_color_fy}; font-weight:700; font-size:1.1rem;">{round(pct_fy,0)}° percentile</span>
                                <span style="color:#94A3B8; font-size:0.82rem;"> della sua storia — </span>
                                <span style="color:{pct_color_fy}; font-weight:600;">{"alto rispetto alla storia — buon rendimento in cassa" if pct_fy > 70 else "nella media storica" if pct_fy > 30 else "basso rispetto alla storia — titolo caro in termini di cassa"}</span>
                            </div>
                            """, unsafe_allow_html=True)
                    except Exception as e:
                        st.info(f"Dati insufficienti per FCF Yield storico: {e}")

            # 11. ROIC vs WACC Storico
            with st.expander("🏆 ROIC vs WACC — Creazione di Valore nel Tempo"):
                roic_a_vals = []
                ni_a_rw  = fin.get("net_income_annual", [])
                ic_a_rw  = fin.get("invested_capital_annual", [])
                dt_a_rw  = fin.get("dates_annual", [])

                if ni_a_rw and ic_a_rw and dt_a_rw:
                    n_rw = min(len(ni_a_rw), len(ic_a_rw), len(dt_a_rw))
                    for i in range(n_rw):
                        if ic_a_rw[i] and ic_a_rw[i] != 0:
                            roic_a_vals.append(round(ni_a_rw[i]/ic_a_rw[i]*100, 2))
                        else:
                            roic_a_vals.append(None)

                    from config.settings import DCF as DCF_cfg
                    sector_rw = info.get("sector", "default")
                    wacc_rw   = DCF_cfg["wacc_by_sector"].get(sector_rw, DCF_cfg["wacc_by_sector"]["default"]) * 100

                    fig = go.Figure()
                    valid_roic = [v for v in roic_a_vals if v is not None]
                    if valid_roic:
                        fig.add_trace(go.Bar(
                            x=dt_a_rw[:n_rw],
                            y=roic_a_vals,
                            name="ROIC %",
                            marker_color=["#7C9BFF" if v and v > wacc_rw else "#8C96A8" for v in roic_a_vals],
                            text=[f"{v}%" if v else "N/A" for v in roic_a_vals],
                            textposition="outside"
                        ))
                        fig.add_hline(y=wacc_rw, line_color="#E3A857", line_width=2,
                            line_dash="dash",
                            annotation_text=f"WACC stimato: {round(wacc_rw,1)}%")
                        fig.update_layout(**PLOT_LAYOUT, height=380,
                            title=f"{ticker} — ROIC vs WACC ({sector_rw})")
                        fig.update_yaxes(title="ROIC (%)")
                        st.plotly_chart(fig, use_container_width=True)

                        years_above = sum(1 for v in roic_a_vals if v and v > wacc_rw)
                        years_total = sum(1 for v in roic_a_vals if v is not None)
                        pct_above = round(years_above/years_total*100) if years_total > 0 else 0
                        c_above = "#7C9BFF" if pct_above >= 75 else "#E3A857" if pct_above >= 50 else "#8C96A8"
                        st.markdown(f"""
                        <div class="nexus-card">
                            <span style="color:#94A3B8; font-size:0.82rem;">ROIC sopra il WACC in </span>
                            <span style="color:{c_above}; font-weight:700; font-size:1.1rem;">{years_above}/{years_total} anni</span>
                            <span style="color:#94A3B8; font-size:0.82rem;"> ({pct_above}%) — </span>
                            <span style="color:{c_above}; font-weight:600;">{"Crea valore consistentemente — azienda di qualità eccellente" if pct_above >= 75 else "Crea valore nella maggior parte degli anni" if pct_above >= 50 else "Spesso distrugge valore — ROIC sotto il WACC"}</span>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("Dati Invested Capital non disponibili per questo ticker.")

    # ════════════════════════════════════════════════
    # TAB 7: PEER COMPARISON
    # ════════════════════════════════════════════════
    with tabs[11]:
        _guida("peer", "Guida: peer, watchlist e tear sheet")
        st.markdown("#### 👥 Comparazione con i Peer")
        st.markdown('<div style="color:#94A3B8; font-size:0.82rem; margin-bottom:16px;">I concorrenti vengono proposti in automatico (stessa industria); puoi aggiungerne o toglierne per un confronto diretto su tutte le metriche chiave.</div>', unsafe_allow_html=True)

        _pk = f"peer_input_{ticker}"
        if _pk not in st.session_state:
            try:
                _auto, _src = auto_peers(ticker)
            except Exception:
                _auto, _src = [], ""
            st.session_state[_pk] = ", ".join(_auto)
            st.session_state[_pk + "_src"] = _src
        peer_input = st.text_input("Ticker competitor (separati da virgola)", placeholder="es. AMD, INTC, QCOM, AVGO", key=_pk, label_visibility="visible")
        _pc1, _pc2 = st.columns([4, 1])
        with _pc1:
            if st.session_state.get(_pk + "_src"):
                st.caption(f"Proposti automaticamente: {st.session_state[_pk + '_src']}. Puoi modificarli liberamente.")
        with _pc2:
            if st.button("📊 Confronta", key=_pk + "_go", use_container_width=True):
                st.session_state[_pk + "_run"] = True
        if not st.session_state.get(_pk + "_run"):
            peer_input = ""          # il download dei peer parte solo su richiesta: la pagina resta veloce

        if peer_input:
            peer_tickers = [t.strip().upper() for t in peer_input.split(",") if t.strip()]
            all_tickers_peer = [ticker] + peer_tickers

            with st.spinner("Download dati peer..."):
                peer_data = {}
                for pt in all_tickers_peer:
                    try:
                        peer_data[pt] = fetch_all(pt, force_refresh=False)
                    except:
                        pass

            peer_rows = []
            for pt, pd_data in peer_data.items():
                if not pd_data:
                    continue
                pi = pd_data.get("info", {})
                pm = pd_data.get("metrics", {})
                pp = pd_data.get("prices", {})
                peer_rows.append({
                    "Ticker":           pt,
                    "Nome":             pi.get("name", pt)[:25],
                    "Market Cap (mld, valuta locale)":  round((pi.get("market_cap") or 0)/1e9, 1),
                    "P/E":              fmt(pi.get("pe_trailing")),
                    "Fwd P/E":          fmt(pi.get("pe_forward")),
                    "EV/EBITDA":        fmt(pi.get("ev_ebitda")),
                    "P/FCF":            fmt(pm.get("p_fcf")),
                    "Gross Margin %":   fmt(pm.get("gross_margin")),
                    "Net Margin %":     fmt(pm.get("net_margin")),
                    "ROIC %":           fmt(pm.get("roic")),
                    "ROE %":            fmt(pm.get("roe")),
                    "Rev Growth %":     fmt((pi.get("revenue_growth") or 0)*100),
                    "FCF Margin %":     fmt(pm.get("fcf_margin")),
                    "D/E":              fmt(pm.get("debt_to_equity")),
                    "Sharpe 1Y":        fmt(pp.get("sharpe_1y")),
                    "Return 12M %":     fmt(pp.get("return_12m")),
                    "Beta":             fmt(pi.get("beta")),
                })

            if peer_rows:
                peer_df = pd.DataFrame(peer_rows)

                # Evidenzia il ticker principale
                def highlight_main(row):
                    if row["Ticker"] == ticker:
                        return ["background-color: rgba(99,132,255,0.1); font-weight:bold"] * len(row)
                    return [""] * len(row)

                st.dataframe(
                    peer_df.style.apply(highlight_main, axis=1),
                    use_container_width=True,
                    height=400
                )

                # Radar chart comparativo
                with st.expander("📡 Radar Chart Comparativo"):
                    radar_metrics_labels = ["Gross Margin","Net Margin","ROIC","FCF Margin","Rev Growth"]
                    fig = go.Figure()
                    for pr in peer_rows[:6]:
                        vals = [
                            float(pr["Gross Margin %"]) if pr["Gross Margin %"] != "N/A" else 0,
                            float(pr["Net Margin %"])   if pr["Net Margin %"]   != "N/A" else 0,
                            float(pr["ROIC %"])         if pr["ROIC %"]         != "N/A" else 0,
                            float(pr["FCF Margin %"])   if pr["FCF Margin %"]   != "N/A" else 0,
                            float(pr["Rev Growth %"])   if pr["Rev Growth %"]   != "N/A" else 0,
                        ]
                        vals.append(vals[0])
                        is_main = pr["Ticker"] == ticker
                        fig.add_trace(go.Scatterpolar(
                            r=vals,
                            theta=radar_metrics_labels + [radar_metrics_labels[0]],
                            name=pr["Ticker"],
                            fill="toself",
                            opacity=0.8 if is_main else 0.3,
                            line=dict(width=2 if is_main else 1),
                        ))
                    fig.update_layout(**PLOT_LAYOUT, height=450,
                        polar=dict(bgcolor="rgba(0,0,0,0)",
                            radialaxis=dict(gridcolor="#162038"),
                            angularaxis=dict(gridcolor="#162038")),
                        title="Radar Chart — Confronto Peer")
                    st.plotly_chart(fig, use_container_width=True)

    # ════════════════════════════════════════════════
    # TAB 8: FLAG & ALERTS
    # ════════════════════════════════════════════════
    with tabs[13]:
        st.markdown("#### ⚠️ Red Flag & Green Flag — Sistema di Alert Automatico")
        flags = compute_red_green_flags(data)

        # Summary
        total_r = flags["total_red"]
        total_g = flags["total_green"]
        overall = "🟢 Positivo" if total_g > total_r else "🔴 Negativo" if total_r > total_g else "🟡 Neutrale"
        st.markdown(f"""
        <div class="nexus-card" style="display:flex; gap:32px; align-items:center; flex-wrap:wrap;">
            <div style="text-align:center;">
                <div style="font-size:2rem; font-weight:700; color:#8C96A8;">{total_r}</div>
                <div style="font-size:0.72rem; color:#475569; text-transform:uppercase;">Red Flag</div>
            </div>
            <div style="text-align:center;">
                <div style="font-size:2rem; font-weight:700; color:#7C9BFF;">{total_g}</div>
                <div style="font-size:0.72rem; color:#475569; text-transform:uppercase;">Green Flag</div>
            </div>
            <div style="font-size:1.1rem; font-weight:600; color:#E2E8F0;">{overall}</div>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"##### 🔴 Red Flag ({total_r})")
            if flags["red_flags"]:
                for f in flags["red_flags"]:
                    sev_color = {"alta":"#8C96A8","media":"#E3A857"}.get(f["severity"],"#8C96A8")
                    st.markdown(f"""
                    <div class="flag-red">
                        <div style="font-weight:600; color:{sev_color}; margin-bottom:4px; font-size:0.88rem;">⚠ {f['flag']}</div>
                        <div style="font-size:0.78rem; color:#94A3B8; line-height:1.5;">{f['detail']}</div>
                        <div style="font-size:0.65rem; color:#475569; margin-top:6px; text-transform:uppercase; letter-spacing:0.5px;">Severità: {f['severity']}</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.success("Nessun red flag rilevato. ✓")

        with col2:
            st.markdown(f"##### 🟢 Green Flag ({total_g})")
            if flags["green_flags"]:
                for f in flags["green_flags"]:
                    st.markdown(f"""
                    <div class="flag-green">
                        <div style="font-weight:600; color:#7C9BFF; margin-bottom:4px; font-size:0.88rem;">✓ {f['flag']}</div>
                        <div style="font-size:0.78rem; color:#94A3B8; line-height:1.5;">{f['detail']}</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("Nessun green flag rilevato.")

    # ════════════════════════════════════════════════
    # TAB 9: SCORE TREND
    # ════════════════════════════════════════════════
    with tabs[14]:
        st.markdown("#### 📊 Score Trend — Evoluzione della Qualità nel Tempo")
        st.markdown("""
        <div style="font-size:0.82rem; color:#94A3B8; margin-bottom:16px; line-height:1.6;">
        Mostra come sono cambiate le metriche chiave nel tempo usando i dati trimestrali e annuali disponibili.
        Un trend in miglioramento è un segnale positivo anche se lo score attuale è basso.
        </div>
        """, unsafe_allow_html=True)

        # ── TREND METRICHE CHIAVE ─────────────────────
        dates_a_t = fin.get("dates_annual", [])
        rv_a_t    = fin.get("revenue_annual", [])
        ni_a_t    = fin.get("net_income_annual", [])
        gp_a_t    = fin.get("gross_profit_annual", [])
        oi_a_t    = fin.get("operating_income_annual", [])
        fcf_a_t   = fin.get("fcf_annual", [])
        ic_a_t    = fin.get("invested_capital_annual", [])
        ta_a_t    = fin.get("total_assets_annual", [])
        td_a_t    = fin.get("total_debt_annual", [])
        eq_a_t    = fin.get("total_equity_annual", [])

        if dates_a_t and rv_a_t and len(rv_a_t) >= 2:

            # Calcola metriche annuali storiche
            n_t = min(len(dates_a_t), len(rv_a_t))
            years_t = dates_a_t[:n_t]

            # ROIC storico
            roic_hist = []
            for i in range(min(n_t, len(ni_a_t), len(ic_a_t))):
                if ic_a_t[i] and ic_a_t[i] != 0:
                    roic_hist.append(round(ni_a_t[i]/ic_a_t[i]*100, 2))
                else:
                    roic_hist.append(None)

            # Gross Margin storico
            gm_hist = []
            for i in range(min(n_t, len(gp_a_t))):
                if rv_a_t[i] and rv_a_t[i] != 0:
                    gm_hist.append(round(gp_a_t[i]/rv_a_t[i]*100, 2))
                else:
                    gm_hist.append(None)

            # Net Margin storico
            nm_hist = []
            for i in range(min(n_t, len(ni_a_t))):
                if rv_a_t[i] and rv_a_t[i] != 0:
                    nm_hist.append(round(ni_a_t[i]/rv_a_t[i]*100, 2))
                else:
                    nm_hist.append(None)

            # FCF Margin storico
            fcfm_hist = []
            for i in range(min(n_t, len(fcf_a_t))):
                if rv_a_t[i] and rv_a_t[i] != 0:
                    fcfm_hist.append(round(fcf_a_t[i]/rv_a_t[i]*100, 2))
                else:
                    fcfm_hist.append(None)

            # Debt/Equity storico
            de_hist = []
            for i in range(min(n_t, len(td_a_t), len(eq_a_t))):
                if eq_a_t[i] and eq_a_t[i] != 0:
                    de_hist.append(round(td_a_t[i]/eq_a_t[i], 2))
                else:
                    de_hist.append(None)

            # Revenue Growth YoY
            rv_growth_hist = []
            for i in range(len(rv_a_t)-1):
                if rv_a_t[i+1] and rv_a_t[i+1] != 0:
                    rv_growth_hist.append(round((rv_a_t[i]-rv_a_t[i+1])/abs(rv_a_t[i+1])*100, 2))
                else:
                    rv_growth_hist.append(None)

            # ── TREND INDICATORS ──────────────────────
            def trend_arrow(values):
                clean = [v for v in values if v is not None]
                if len(clean) < 2:
                    return "→", "#94A3B8"
                if clean[0] > clean[-1] * 1.05:
                    return "↑ Miglioramento", "#7C9BFF"
                elif clean[0] < clean[-1] * 0.95:
                    return "↓ Peggioramento", "#8C96A8"
                return "→ Stabile", "#E3A857"

            # KPI trend
            st.markdown("##### 📈 Direzione delle Metriche Chiave")
            c1,c2,c3,c4,c5 = st.columns(5)
            for col, label, hist in zip(
                [c1,c2,c3,c4,c5],
                ["ROIC %","Gross Margin %","Net Margin %","FCF Margin %","Debt/Equity"],
                [roic_hist, gm_hist, nm_hist, fcfm_hist, de_hist]
            ):
                clean = [v for v in hist if v is not None]
                if clean:
                    arrow, color = trend_arrow(hist)
                    # Per D/E il trend è invertito (meno = meglio)
                    if label == "Debt/Equity":
                        arrow = "↑ Miglioramento" if "↓" in arrow else "↓ Peggioramento" if "↑" in arrow else "→ Stabile"
                        color = "#7C9BFF" if "Miglioramento" in arrow else "#8C96A8" if "Peggioramento" in arrow else "#E3A857"
                    col.markdown(f"""<div class="stat-card">
                        <div class="stat-label">{label}</div>
                        <div style="font-size:0.95rem;font-weight:700;color:{color};">{arrow}</div>
                        <div class="metric-sub">da {round(clean[-1],1)} a {round(clean[0],1)}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── GRAFICI TREND ──────────────────────────
            col1, col2 = st.columns(2)

            with col1:
                # Margini nel tempo
                fig_t1 = go.Figure()
                if gm_hist:
                    n_gm = min(len(years_t), len(gm_hist))
                    fig_t1.add_trace(go.Scatter(
                        x=years_t[:n_gm], y=gm_hist[:n_gm],
                        name="Gross Margin %",
                        line=dict(color="#6384FF", width=2),
                        mode="lines+markers", marker=dict(size=8)
                    ))
                if nm_hist:
                    n_nm = min(len(years_t), len(nm_hist))
                    fig_t1.add_trace(go.Scatter(
                        x=years_t[:n_nm], y=nm_hist[:n_nm],
                        name="Net Margin %",
                        line=dict(color="#7C9BFF", width=2),
                        mode="lines+markers", marker=dict(size=8)
                    ))
                if fcfm_hist:
                    n_fm = min(len(years_t), len(fcfm_hist))
                    fig_t1.add_trace(go.Scatter(
                        x=years_t[:n_fm], y=fcfm_hist[:n_fm],
                        name="FCF Margin %",
                        line=dict(color="#9DB2FF", width=2, dash="dash"),
                        mode="lines+markers", marker=dict(size=8)
                    ))
                fig_t1.update_layout(**PLOT_LAYOUT, height=320,
                    title="Trend Margini (%)")
                st.plotly_chart(fig_t1, use_container_width=True)

            with col2:
                # ROIC e Revenue Growth
                fig_t2 = make_subplots(specs=[[{"secondary_y": True}]])
                if roic_hist:
                    n_r = min(len(years_t), len(roic_hist))
                    fig_t2.add_trace(go.Scatter(
                        x=years_t[:n_r], y=roic_hist[:n_r],
                        name="ROIC %",
                        line=dict(color="#E3A857", width=2),
                        mode="lines+markers", marker=dict(size=8)
                    ), secondary_y=False)
                if rv_growth_hist:
                    n_g = min(len(years_t)-1, len(rv_growth_hist))
                    fig_t2.add_trace(go.Bar(
                        x=years_t[:n_g], y=rv_growth_hist[:n_g],
                        name="Revenue Growth %",
                        marker_color=["#7C9BFF" if v and v>=0 else "#8C96A8" for v in rv_growth_hist[:n_g]],
                        opacity=0.6
                    ), secondary_y=True)
                fig_t2.update_layout(**PLOT_LAYOUT, height=320,
                    title="ROIC % & Revenue Growth %")
                fig_t2.update_yaxes(title="ROIC (%)", secondary_y=False)
                fig_t2.update_yaxes(title="Revenue Growth (%)", secondary_y=True)
                st.plotly_chart(fig_t2, use_container_width=True)

            # ── SCORE ANNUALE APPROSSIMATO ─────────────
            st.markdown("##### 🎯 Score NEXUS Approssimato nel Tempo")
            st.markdown("""
            <div style="font-size:0.78rem; color:#475569; margin-bottom:12px;">
            Score calcolato anno per anno usando le metriche disponibili nei dati annuali.
            Non è identico allo score attuale (che usa più metriche) ma mostra il trend di qualità.
            </div>
            """, unsafe_allow_html=True)

            from modules.factor_screener import SECTOR_THRESHOLDS, _score_metric_absolute, INVERTED_METRICS
            sector_t = info.get("sector", "default")
            thresh_t = SECTOR_THRESHOLDS.get(sector_t, SECTOR_THRESHOLDS["default"])

            score_hist = []
            for i in range(n_t):
                try:
                    sc_i = []
                    # ROIC
                    if i < len(roic_hist) and roic_hist[i] is not None:
                        s = _score_metric_absolute(roic_hist[i], thresh_t.get("roic",(15,10,5,1)), False)
                        if s: sc_i.append(s * 0.25)
                    # Gross Margin
                    if i < len(gm_hist) and gm_hist[i] is not None:
                        s = _score_metric_absolute(gm_hist[i], thresh_t.get("gross_margin",(70,55,40,25)), False)
                        if s: sc_i.append(s * 0.20)
                    # Net Margin
                    if i < len(nm_hist) and nm_hist[i] is not None:
                        s = _score_metric_absolute(nm_hist[i], thresh_t.get("net_margin",(25,15,8,3)), False)
                        if s: sc_i.append(s * 0.20)
                    # FCF Margin
                    if i < len(fcfm_hist) and fcfm_hist[i] is not None:
                        s = _score_metric_absolute(fcfm_hist[i], thresh_t.get("fcf_margin",(25,15,8,2)), False)
                        if s: sc_i.append(s * 0.20)
                    # D/E
                    if i < len(de_hist) and de_hist[i] is not None:
                        s = _score_metric_absolute(de_hist[i], thresh_t.get("debt_to_equity",(0.1,0.4,0.8,1.5)), True)
                        if s: sc_i.append(s * 0.15)

                    total_w = 0.25 + 0.20 + 0.20 + 0.20 + 0.15
                    score_i = round(sum(sc_i) / total_w, 1) if sc_i else None
                    score_hist.append(score_i)
                except:
                    score_hist.append(None)

            valid_scores = [(y, s) for y, s in zip(years_t[:n_t], score_hist) if s is not None]
            if valid_scores:
                ys, ss = zip(*valid_scores)
                colors_score = [score_color(s) for s in ss]

                fig_t3 = go.Figure()
                fig_t3.add_trace(go.Bar(
                    x=list(ys), y=list(ss),
                    marker_color=colors_score,
                    text=[f"{s}" for s in ss],
                    textposition="outside",
                    name="Score NEXUS ~"
                ))
                # Linea trend
                if len(ss) >= 2:
                    import numpy as np_t
                    x_num = np_t.arange(len(ss))
                    z_t = np_t.polyfit(x_num, ss, 1)
                    p_t = np_t.poly1d(z_t)
                    trend_color_t = "#7C9BFF" if z_t[0] > 0 else "#8C96A8"
                    fig_t3.add_trace(go.Scatter(
                        x=list(ys), y=[round(p_t(i),1) for i in x_num],
                        name=f"Trend ({'↑ Miglioramento' if z_t[0]>0 else '↓ Peggioramento'})",
                        line=dict(color=trend_color_t, width=2, dash="dash"),
                        mode="lines"
                    ))

                fig_t3.update_layout(**PLOT_LAYOUT, height=350,
                    title=f"{ticker} — Score NEXUS Approssimato nel Tempo")
                fig_t3.update_yaxes(title="Score (0-100)", range=[0,110])
                st.plotly_chart(fig_t3, use_container_width=True)

                # Commento trend
                if len(ss) >= 2:
                    trend_val = ss[0] - ss[-1]
                    trend_c2 = "#7C9BFF" if trend_val > 5 else "#8C96A8" if trend_val < -5 else "#E3A857"
                    trend_txt = "in netto miglioramento" if trend_val > 5 else "in netto peggioramento" if trend_val < -5 else "sostanzialmente stabile"
                    st.markdown(f"""
                    <div class="nexus-card">
                        <span style="color:#94A3B8; font-size:0.85rem;">Qualità aziendale </span>
                        <span style="color:{trend_c2}; font-weight:700; font-size:1rem;">{trend_txt}</span>
                        <span style="color:#94A3B8; font-size:0.85rem;"> negli ultimi {len(ss)} anni — </span>
                        <span style="color:{trend_c2}; font-weight:600;">da {ss[-1]} a {ss[0]} punti</span>
                        <span style="color:#475569; font-size:0.78rem; margin-left:8px;">
                            {"Un business che migliora sistematicamente è spesso un ottimo segno." if trend_val > 5 else "Un trend in peggioramento richiede attenzione — analizza le cause." if trend_val < -5 else "Il profilo di qualità è rimasto costante nel tempo."}
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("Dati storici annuali insufficienti per calcolare il trend.")

    # ════════════════════════════════════════════════
    # TAB 10: GLOSSARIO
    # ════════════════════════════════════════════════

elif page == "📉 NEXUS Flow":
    from modules.nexus_flow import render_nexus_flow
    render_nexus_flow()

elif page == "💼 Portfolio Lab":
    _pf_mode = st.radio("Modalità", ["📒 Il mio portafoglio reale", "🧪 Laboratorio (pesi teorici)"], horizontal=True, key="pf_mode", label_visibility="collapsed")
    if _pf_mode.startswith("📒"):
        from modules.portfolio_reale import render_portafoglio_reale
        render_portafoglio_reale()
    else:
        render_portfolio_lab()
