"""
NEXUS · L'azienda in breve (in italiano, 100% gratis)
=====================================================
Una scheda chiara sull'azienda, in cima alla scheda Overview:

  · Chi è e cosa fa      → Wikipedia in italiano (gratis) + la descrizione di Yahoo tradotta in italiano
  · Dove opera           → sede, fondazione, dipendenti (Wikidata/Yahoo) e aree geografiche citate nella descrizione
  · Monopolio o no       → quota di capitalizzazione tra le principali società della sua industria (Yahoo) + concentrazione
  · Vantaggio competitivo→ rendimento sul capitale, margini e loro stabilità rispetto ai concorrenti
  · Crescita futura      → stime degli analisti (azienda vs industria vs S&P 500) + crescita storica vs concorrenti
  · Pro e contro         → frasi scritte a partire dai numeri
  · Minacce e opportunità→ quelle tipiche del settore (base di conoscenza in italiano) + quelle che emergono dai bilanci

Fonti tutte gratuite e senza chiavi: Wikipedia/Wikidata, l'endpoint pubblico di Google Traduttore (ripiego: MyMemory),
Yahoo Finance via yfinance. Testi salvati su disco per 30 giorni: si scaricano una volta sola per titolo.
Se una fonte non risponde la scheda si costruisce con quello che c'è (al limite resta il testo inglese).
"""
import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from html import escape
from urllib.parse import quote

import numpy as np
import streamlit as st

try:
    import requests
except Exception:          # pragma: no cover
    requests = None

C = dict(card="#0A0F1A", card2="#0B101C", border="#131B2C", text="#E2E8F0", muted="#94A3B8",
         dim="#64748B", accent="#6384FF", green="#7C9BFF", red="#8C96A8", amber="#E3A857", violet="#9DB2FF")
MONO = "'JetBrains Mono', ui-monospace, monospace"
UA = {"User-Agent": "NEXUS-equity-research/5.0 (uso personale; python-requests)"}
TTL_TXT = 30 * 86400
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "profilo")


# ═══════════════════════════════════════════ utilità
def _ok(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def _it(x, d=1):
    if not _ok(x):
        return "—"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _pct(x, d=1, sign=True):
    if not _ok(x):
        return "—"
    return ("+" if sign and x > 0 else "") + _it(x, d) + "%"


def _money(v, cur="USD"):
    if not _ok(v):
        return "—"
    sym = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "CHF": "CHF "}.get(cur, cur + " ")
    a = abs(v)
    if a >= 1e12:
        s = f"{_it(v / 1e12, 2)} mila mld"
    elif a >= 1e9:
        s = f"{_it(v / 1e9, 1)} mld"
    elif a >= 1e6:
        s = f"{_it(v / 1e6, 0)} mln"
    else:
        s = _it(v, 0)
    return f"{sym}{s}"


def _rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def _med(vals):
    v = [x for x in vals if _ok(x)]
    return float(np.median(v)) if v else None


def _get(url, params=None, timeout=8):
    if requests is None:
        raise RuntimeError("requests non installato")
    r = requests.get(url, params=params, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r


def _cache_get(key):
    p = os.path.join(CACHE_DIR, re.sub(r"[^A-Za-z0-9_.-]", "_", key) + ".json")
    try:
        if os.path.exists(p) and time.time() - os.path.getmtime(p) < TTL_TXT:
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
    except Exception:
        pass
    return None


def _cache_put(key, obj):
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        p = os.path.join(CACHE_DIR, re.sub(r"[^A-Za-z0-9_.-]", "_", key) + ".json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False)
    except Exception:
        pass


# ═══════════════════════════════════════════ traduzione (gratis)
def _chunks(text, size):
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?;])\s+", text):
        while len(s) > size:                       # frase lunghissima: spezzata a forza
            parts.append(s[:size]); s = s[size:]
        if len(cur) + len(s) + 1 > size and cur:
            parts.append(cur); cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        parts.append(cur)
    return parts


def _tr_google(text):
    out = []
    for ch in _chunks(text, 1800):
        j = _get("https://translate.googleapis.com/translate_a/single",
                 params={"client": "gtx", "sl": "en", "tl": "it", "dt": "t", "q": ch}).json()
        out.append("".join(seg[0] for seg in j[0] if seg and seg[0]))
    return " ".join(out).strip()


def _tr_mymemory(text):
    out = []
    for ch in _chunks(text, 450):
        j = _get("https://api.mymemory.translated.net/get", params={"q": ch, "langpair": "en|it"}).json()
        t = (j.get("responseData") or {}).get("translatedText") or ""
        if not t or "MYMEMORY WARNING" in t.upper() or j.get("responseStatus") not in (200, "200"):
            raise RuntimeError("MyMemory non disponibile")
        out.append(t)
    return " ".join(out).strip()


def translate_it(text):
    """Traduce in italiano (Google gratis → MyMemory). Restituisce (testo, tradotto?)."""
    if not text or text in ("N/A", "—"):
        return text, False
    key = "tr_" + hashlib.md5(text.encode("utf-8")).hexdigest()[:16]
    hit = _cache_get(key)
    if hit:
        return hit["t"], True
    for fn in (_tr_google, _tr_mymemory):
        try:
            t = fn(text)
            if t and len(t) > 0.4 * len(text):
                _cache_put(key, {"t": t})
                return t, True
        except Exception:
            continue
    return text, False


@st.cache_data(ttl=TTL_TXT, show_spinner=False)
def traduci_it(text):
    """Per la sezione 'About' di app.py: solo il testo tradotto (o l'originale se non si riesce)."""
    return translate_it(text)[0]


# ═══════════════════════════════════════════ Wikipedia / Wikidata (gratis)
_SUFFIX = re.compile(r"[,.]?\s+(inc|incorporated|corp|corporation|co|company|plc|n\.?v|s\.?p\.?a|s\.?a|ag|se|ltd|limited|holdings?|group|"
                     r"class [abc]|ordinary shares|sa/nv|asa|ab|oyj|spa)\.?$", re.I)


def _clean_name(n):
    n = (n or "").strip()
    for _ in range(3):
        n2 = _SUFFIX.sub("", n).strip(" ,.")
        if n2 == n:
            break
        n = n2
    return n


def _wd_entities(ids, props, lang="it|en"):
    j = _get("https://www.wikidata.org/w/api.php",
             params={"action": "wbgetentities", "ids": "|".join(ids), "props": props, "languages": lang, "format": "json"}).json()
    return j.get("entities", {})


def _claim_ids(ent, p):
    out = []
    for c in ent.get("claims", {}).get(p, []):
        v = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value")
        if isinstance(v, dict) and v.get("id"):
            out.append(v["id"])
    return out


def _claim_val(ent, p):
    for c in ent.get("claims", {}).get(p, []):
        v = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value")
        if v is not None:
            return v
    return None


def _wikidata(name, website=None):
    """Trova l'azienda su Wikidata: restituisce dict con qid, itwiki, enwiki, sede, fondazione, fondatori, paese."""
    cands = []
    for q in dict.fromkeys([name, _clean_name(name)]):
        if not q:
            continue
        j = _get("https://www.wikidata.org/w/api.php",
                 params={"action": "wbsearchentities", "search": q, "language": "en", "type": "item", "limit": 6, "format": "json"}).json()
        cands += [s["id"] for s in j.get("search", []) if s["id"] not in cands]
        if cands:
            break
    if not cands:
        return None
    ents = _wd_entities(cands[:8], "claims|sitelinks|descriptions")
    dom = re.sub(r"^https?://(www\.)?", "", (website or "")).split("/")[0].lower()
    best, best_s = None, 0
    for i, qid in enumerate(cands[:8]):
        e = ents.get(qid) or {}
        cl = e.get("claims", {})
        s = 0
        s += 4 if "P414" in cl else 0            # quotata in borsa
        s += 3 if "P946" in cl else 0            # ISIN
        s += 2 if "P159" in cl else 0            # sede
        s += 1 if "P1128" in cl else 0           # dipendenti
        s += 1 if "P452" in cl else 0            # industria
        w = str(_claim_val(e, "P856") or "").lower()
        if dom and dom in w:
            s += 6                               # stesso sito web: è lei
        s -= i * 0.5
        if s > best_s:
            best, best_s = qid, s
    if not best or best_s < 3:
        return None
    e = ents[best]
    sl = e.get("sitelinks", {})
    out = dict(qid=best, itwiki=(sl.get("itwiki") or {}).get("title"), enwiki=(sl.get("enwiki") or {}).get("title"))
    inc = _claim_val(e, "P571")
    if isinstance(inc, dict) and inc.get("time"):
        m = re.match(r"[+-]?(\d{1,4})", inc["time"])
        out["founded"] = int(m.group(1)) if m else None
    hq, fnd, ctry = _claim_ids(e, "P159")[:1], _claim_ids(e, "P112")[:4], _claim_ids(e, "P17")[:1]
    ids = hq + fnd + ctry
    if ids:
        lab = _wd_entities(ids, "labels")
        L = lambda q: ((lab.get(q) or {}).get("labels", {}).get("it") or (lab.get(q) or {}).get("labels", {}).get("en") or {}).get("value")
        out["hq"] = L(hq[0]) if hq else None
        out["founders"] = [x for x in (L(q) for q in fnd) if x]
        out["country_it"] = L(ctry[0]) if ctry else None
    return out


def _wiki_summary(lang, title):
    j = _get(f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'), safe='')}").json()
    if j.get("type") == "disambiguation":
        return None
    return j.get("extract") or None


def _wiki_block(ticker, name, website):
    key = f"wiki_{ticker}"
    hit = _cache_get(key)
    if hit is not None:
        return hit
    out = {}
    try:
        wd = _wikidata(name, website) or {}
        out.update(wd)
        txt = None
        if wd.get("itwiki"):
            txt = _wiki_summary("it", wd["itwiki"])
            out["wiki_url"] = f"https://it.wikipedia.org/wiki/{quote(wd['itwiki'].replace(' ', '_'))}"
        if not txt and wd.get("enwiki"):
            en = _wiki_summary("en", wd["enwiki"])
            if en:
                txt, _ = translate_it(en)
                out["wiki_url"] = f"https://en.wikipedia.org/wiki/{quote(wd['enwiki'].replace(' ', '_'))}"
        out["wiki_it"] = txt
        _cache_put(key, out)
    except Exception as e:
        out["err"] = str(e)[:120]
    return out


# ═══════════════════════════════════════════ geografia
REGIONS = [  # (regex sull'inglese, nome italiano, area)
    (r"\bUnited States\b|\bU\.S\.(?!\s*dollar)|\bUSA\b", "Stati Uniti", "Americhe"),
    (r"\bCanada\b", "Canada", "Americhe"), (r"\bMexico\b", "Messico", "Americhe"),
    (r"\bLatin America\b|\bSouth America\b", "America Latina", "Americhe"), (r"\bBrazil\b", "Brasile", "Americhe"),
    (r"\bAmericas\b|\bNorth America\b", "Nord America", "Americhe"),
    (r"\bEurope\b|\bEuropean\b|\bEMEA\b", "Europa", "Europa"), (r"\bUnited Kingdom\b|\bU\.K\.|\bBritain\b", "Regno Unito", "Europa"),
    (r"\bGermany\b", "Germania", "Europa"), (r"\bFrance\b", "Francia", "Europa"), (r"\bItaly\b", "Italia", "Europa"),
    (r"\bSpain\b", "Spagna", "Europa"), (r"\bNetherlands\b", "Paesi Bassi", "Europa"), (r"\bSwitzerland\b", "Svizzera", "Europa"),
    (r"\bNordic\b|\bScandinavia\b", "Paesi nordici", "Europa"),
    (r"\bGreater China\b|\bChina\b|\bChinese\b", "Cina", "Asia-Pacifico"), (r"\bHong Kong\b", "Hong Kong", "Asia-Pacifico"),
    (r"\bTaiwan\b", "Taiwan", "Asia-Pacifico"), (r"\bJapan\b", "Giappone", "Asia-Pacifico"),
    (r"\bKorea\b", "Corea del Sud", "Asia-Pacifico"), (r"\bIndia\b", "India", "Asia-Pacifico"),
    (r"\bAustralia\b", "Australia", "Asia-Pacifico"), (r"\bSingapore\b", "Singapore", "Asia-Pacifico"),
    (r"\bAsia[- ]Pacific\b|\bAPAC\b|\bAsia\b", "Asia-Pacifico", "Asia-Pacifico"),
    (r"\bMiddle East\b", "Medio Oriente", "Medio Oriente e Africa"), (r"\bAfrica\b", "Africa", "Medio Oriente e Africa"),
]
COUNTRY_IT = {"United States": "Stati Uniti", "Italy": "Italia", "Germany": "Germania", "France": "Francia", "United Kingdom": "Regno Unito",
              "Netherlands": "Paesi Bassi", "Switzerland": "Svizzera", "Spain": "Spagna", "Japan": "Giappone", "China": "Cina",
              "Taiwan": "Taiwan", "South Korea": "Corea del Sud", "Canada": "Canada", "Ireland": "Irlanda", "Denmark": "Danimarca",
              "Sweden": "Svezia", "Norway": "Norvegia", "Finland": "Finlandia", "Belgium": "Belgio", "Brazil": "Brasile",
              "India": "India", "Australia": "Australia", "Israel": "Israele", "Hong Kong": "Hong Kong", "Singapore": "Singapore",
              "Mexico": "Messico", "Luxembourg": "Lussemburgo", "Austria": "Austria", "Portugal": "Portogallo", "Uruguay": "Uruguay",
              "Argentina": "Argentina", "Bermuda": "Bermuda", "Cayman Islands": "Isole Cayman", "Jersey": "Jersey"}
EXCH_IT = {"NMS": "Nasdaq", "NGM": "Nasdaq", "NCM": "Nasdaq", "NAS": "Nasdaq", "NYQ": "New York Stock Exchange", "NYS": "New York Stock Exchange",
           "ASE": "NYSE American", "PCX": "NYSE Arca", "MIL": "Borsa Italiana (Milano)", "BIT": "Borsa Italiana (Milano)",
           "PAR": "Euronext Parigi", "AMS": "Euronext Amsterdam", "GER": "Xetra (Francoforte)", "FRA": "Francoforte", "LSE": "Borsa di Londra",
           "EBS": "SIX (Zurigo)", "MCE": "Borsa di Madrid", "TYO": "Borsa di Tokyo", "HKG": "Borsa di Hong Kong", "TOR": "Borsa di Toronto",
           "CPH": "Nasdaq Copenaghen", "STO": "Nasdaq Stoccolma", "BRU": "Euronext Bruxelles", "OSL": "Borsa di Oslo", "HEL": "Nasdaq Helsinki"}


def geography(desc_en, country):
    txt = desc_en or ""
    found, areas = [], set()
    for rx, it, area in REGIONS:
        if re.search(rx, txt):
            if it not in found:
                found.append(it)
            areas.add(area)
    world = bool(re.search(r"\binternationally\b|\bworldwide\b|\bglobally\b|\bglobal\b|\baround the world\b|\binternational\b", txt, re.I))
    m = re.search(r"(\d{2,3})\+?\s+(countries|nations|markets)", txt)
    n_c = int(m.group(1)) if m else None
    home = COUNTRY_IT.get(country, country)
    others = [f for f in found if f != home]
    if n_c and n_c >= 20 or len(areas) >= 3 or (world and len(areas) >= 2):
        scope, sc_col = "Globale", C["green"]
    elif world or len(areas) >= 2 or len(others) >= 2:
        scope, sc_col = "Internazionale", C["accent"]
    elif others:
        scope, sc_col = "Prevalentemente nazionale, con presenza estera", C["amber"]
    else:
        scope, sc_col = "Prevalentemente nazionale", C["amber"]
    return dict(regions=found, areas=sorted(areas), worldwide=world, n_countries=n_c, scope=scope, scope_col=sc_col, home=home)


# ═══════════════════════════════════════════ base di conoscenza di settore (in italiano)
SECTOR_KB = {
    "Technology": dict(
        nome="Tecnologia",
        chiave="Innovazione continua, effetti di rete, costi di cambio fornitore per i clienti e scala.",
        minacce=["Cicli tecnologici rapidi: un prodotto dominante può diventare obsoleto in pochi anni",
                 "Regolamentazione su antitrust, privacy e dati in USA e UE",
                 "Tensioni USA-Cina: dazi, limiti all'export di chip e catene di fornitura concentrate in Asia",
                 "Valutazioni spesso alte: delusioni sulla crescita colpiscono forte il prezzo"],
        opportunita=["Intelligenza artificiale e cloud che spingono la domanda di software, chip e data center",
                     "Passaggio dei clienti ad abbonamenti ricorrenti, più prevedibili",
                     "Digitalizzazione di aziende e pubblica amministrazione ancora a metà strada"]),
    "Healthcare": dict(
        nome="Sanità",
        chiave="Brevetti, pipeline di nuovi prodotti, approvazioni regolatorie e accesso ai sistemi sanitari.",
        minacce=["Scadenza dei brevetti e arrivo di generici/biosimilari che tagliano prezzi e ricavi",
                 "Pressione politica sui prezzi dei farmaci (es. negoziazione dei prezzi in USA)",
                 "Esito incerto delle sperimentazioni cliniche e richiami di prodotto",
                 "Cause legali su effetti collaterali e responsabilità di prodotto"],
        opportunita=["Invecchiamento della popolazione: domanda strutturale in crescita",
                     "Nuove classi di farmaci (es. obesità, oncologia, terapie geniche)",
                     "Mercati emergenti con spesa sanitaria in aumento"]),
    "Financial Services": dict(
        nome="Servizi finanziari",
        chiave="Solidità del capitale, costo della raccolta, gestione del rischio di credito e fiducia dei clienti.",
        minacce=["Tassi d'interesse: un calo comprime i margini sui prestiti, un rialzo brusco aumenta le insolvenze",
                 "Recessioni: crescono i crediti deteriorati e gli accantonamenti",
                 "Regole sul capitale più severe (Basilea) che limitano dividendi e riacquisti",
                 "Concorrenza di fintech e big tech su pagamenti e prestiti"],
        opportunita=["Gestione del risparmio e consulenza: commissioni ricorrenti meno legate ai tassi",
                     "Digitalizzazione che taglia i costi delle filiali",
                     "Consolidamento del settore: fusioni che creano scala"]),
    "Consumer Cyclical": dict(
        nome="Beni di consumo ciclici",
        chiave="Marchio, rete distributiva, gestione delle scorte e capacità di seguire i gusti dei clienti.",
        minacce=["Recessioni e inflazione: sono le prime spese che le famiglie tagliano",
                 "Concorrenza sul prezzo, anche di piattaforme online e produttori asiatici",
                 "Dazi e costi di trasporto e materie prime",
                 "Cambiamenti di moda e abitudini difficili da prevedere"],
        opportunita=["Crescita della classe media nei paesi emergenti",
                     "Commercio online e vendita diretta che alzano i margini",
                     "Prodotti di fascia alta con forte potere di prezzo"]),
    "Consumer Defensive": dict(
        nome="Beni di consumo difensivi",
        chiave="Marchi forti, distribuzione capillare, efficienza dei costi e potere contrattuale con la grande distribuzione.",
        minacce=["Marche del distributore (private label) che rubano quote a prezzi più bassi",
                 "Costi di materie prime, energia e imballaggi che comprimono i margini",
                 "Cambiamento delle abitudini alimentari (salute, farmaci per l'obesità, meno zucchero/alcol)",
                 "Crescita lenta nei mercati maturi"],
        opportunita=["Domanda stabile anche in recessione: utili più prevedibili",
                     "Espansione nei mercati emergenti",
                     "Prodotti premium e salutistici con margini migliori"]),
    "Communication Services": dict(
        nome="Servizi di comunicazione",
        chiave="Numero di utenti, effetti di rete, contenuti esclusivi e capacità di monetizzare con pubblicità o abbonamenti.",
        minacce=["Regolamentazione su privacy, contenuti e concorrenza (DMA in UE, cause antitrust in USA)",
                 "Pubblicità molto legata al ciclo economico",
                 "Concorrenza feroce per l'attenzione degli utenti (nuove app, streaming)",
                 "Telecomunicazioni: investimenti enormi in reti e prezzi in calo"],
        opportunita=["IA applicata a pubblicità e contenuti che alza i ricavi per utente",
                     "Abbonamenti e servizi a pagamento in crescita",
                     "Mercati emergenti con molti nuovi utenti online"]),
    "Industrials": dict(
        nome="Industria",
        chiave="Portafoglio ordini, efficienza produttiva, servizi post-vendita e contratti di lungo periodo.",
        minacce=["Ciclo economico: gli ordini calano rapidamente in recessione",
                 "Costi di materie prime, energia e manodopera",
                 "Problemi nelle catene di fornitura e ritardi nelle consegne",
                 "Dipendenza da commesse pubbliche e bilanci statali"],
        opportunita=["Spesa per difesa in aumento in Europa e USA",
                     "Investimenti in infrastrutture, elettrificazione e automazione",
                     "Rientro della produzione in Occidente (reshoring)"]),
    "Energy": dict(
        nome="Energia",
        chiave="Costi di estrazione bassi, riserve, disciplina negli investimenti e solidità del bilancio.",
        minacce=["Prezzo del petrolio e del gas molto volatile e deciso in parte dall'OPEC+",
                 "Transizione energetica: domanda di combustibili fossili destinata a calare nel lungo periodo",
                 "Tasse straordinarie e regole ambientali più severe",
                 "Rischi geopolitici nei paesi produttori"],
        opportunita=["Dividendi e riacquisti elevati quando i prezzi sono alti",
                     "Gas naturale liquefatto (GNL) come energia di transizione",
                     "Investimenti in rinnovabili, cattura della CO₂ e biocarburanti"]),
    "Basic Materials": dict(
        nome="Materie prime",
        chiave="Costo di produzione tra i più bassi del settore, qualità dei giacimenti e disciplina negli investimenti.",
        minacce=["Prezzi delle materie prime decisi dal mercato: l'azienda li subisce",
                 "Domanda molto legata alla Cina e all'edilizia",
                 "Costi energetici e regole ambientali",
                 "Rischi politici nei paesi delle miniere"],
        opportunita=["Metalli per la transizione energetica (rame, litio, nichel)",
                     "Investimenti in infrastrutture",
                     "Chimica specializzata con margini più stabili"]),
    "Real Estate": dict(
        nome="Immobiliare",
        chiave="Qualità e posizione degli immobili, tasso di occupazione, durata dei contratti e costo del debito.",
        minacce=["Tassi d'interesse alti: aumentano il costo del debito e abbassano il valore degli immobili",
                 "Uffici: lavoro da remoto che riduce la domanda",
                 "Negozi: concorrenza del commercio online",
                 "Rifinanziamento del debito in scadenza a tassi più alti"],
        opportunita=["Data center, logistica e torri di telecomunicazione in forte domanda",
                     "Affitti spesso indicizzati all'inflazione",
                     "Un calo dei tassi rivaluta gli immobili"]),
    "Utilities": dict(
        nome="Servizi di pubblica utilità",
        chiave="Tariffe regolate, base di capitale che cresce, costo del debito e rapporti con le autorità.",
        minacce=["Decisioni dei regolatori sulle tariffe",
                 "Tassi d'interesse alti: il settore ha molto debito e i dividendi diventano meno attraenti",
                 "Eventi climatici estremi (incendi, tempeste) con danni e cause legali",
                 "Investimenti enormi per la rete"],
        opportunita=["Domanda di elettricità in crescita per data center e IA",
                     "Elettrificazione (auto elettriche, pompe di calore)",
                     "Rinnovabili e reti con ritorni garantiti dalle tariffe"]),
}
INDUSTRY_KB = {
    "Semiconductors": (["Ciclo dei chip molto marcato: eccessi di scorte e crolli di prezzo ogni pochi anni",
                        "Limiti all'export verso la Cina e dipendenza da TSMC/Taiwan per la produzione",
                        "Grandi clienti (cloud) che progettano i propri chip"],
                       ["Domanda di chip per IA e data center", "Auto elettriche e industria sempre più elettronica"]),
    "Semiconductor Equipment & Materials": (["Spesa dei produttori di chip molto ciclica", "Restrizioni sulle vendite in Cina"],
                                            ["Nuove fabbriche in USA, Europa e Giappone sostenute da sussidi", "Chip sempre più complessi = più macchinari"]),
    "Software - Infrastructure": (["Concorrenza dei grandi cloud che integrano funzioni gratis", "Rischi informatici e di reputazione"],
                                  ["IA e sicurezza informatica come priorità di spesa delle aziende", "Ricavi ricorrenti da abbonamenti"]),
    "Software - Application": (["IA che abbassa le barriere: nuovi concorrenti più economici", "Clienti che tagliano le licenze per utente"],
                               ["Funzioni di IA vendute a pagamento", "Clienti fedeli per gli alti costi di cambio"]),
    "Consumer Electronics": (["Mercato degli smartphone maturo, sostituzioni sempre più rare", "Produzione concentrata in Cina e dazi"],
                             ["Servizi e abbonamenti su una grande base di dispositivi", "Nuove categorie (dispositivi con IA, indossabili)"]),
    "Internet Content & Information": (["Cause antitrust e regole UE (DMA) sul modello pubblicitario", "IA generativa che cambia il modo di cercare informazioni"],
                                       ["IA che migliora la pubblicità e crea nuovi prodotti", "Cloud e abbonamenti come seconda fonte di ricavi"]),
    "Internet Retail": (["Concorrenza di piattaforme cinesi a basso prezzo", "Costi logistici e del lavoro"],
                        ["Pubblicità sulle piattaforme e servizi ai venditori, molto redditizi", "Cloud e abbonamenti"]),
    "Auto Manufacturers": (["Guerra dei prezzi sulle auto elettriche, soprattutto dai costruttori cinesi", "Investimenti enormi e margini bassi; dazi"],
                           ["Guida autonoma e software a pagamento", "Elettrificazione e batterie più economiche"]),
    "Banks - Diversified": (["Calo dei tassi che riduce il margine d'interesse", "Crediti deteriorati in recessione"],
                            ["Commissioni da gestione del risparmio e investment banking", "Scala e tecnologia che abbassano i costi"]),
    "Banks - Regional": (["Fuga dei depositi verso conti più remunerati (come nel 2023)", "Esposizione agli immobili commerciali"],
                         ["Consolidamento: acquisizioni di banche più piccole", "Prestiti alle piccole imprese locali"]),
    "Drug Manufacturers - General": (["Scadenza dei brevetti dei farmaci principali", "Tagli dei prezzi decisi dai governi"],
                                     ["Farmaci per obesità e diabete con domanda enorme", "Acquisizioni di biotech per rinnovare la pipeline"]),
    "Biotechnology": (["Fallimento delle sperimentazioni cliniche", "Bruciano cassa: rischio di aumenti di capitale"],
                      ["Approvazione di un farmaco può moltiplicare i ricavi", "Possibile acquisizione da parte di big pharma"]),
    "Medical Devices": (["Richiami di prodotto e regole più severe", "Pressione sui prezzi dagli ospedali"],
                        ["Robotica chirurgica e dispositivi meno invasivi", "Invecchiamento della popolazione"]),
    "Oil & Gas Integrated": (["Prezzo del greggio", "Transizione energetica e tasse sugli extraprofitti"],
                             ["GNL e trading di energia", "Dividendi elevati e riacquisti"]),
    "Oil & Gas E&P": (["Prezzo del greggio e del gas: i profitti dipendono quasi solo da quello", "Esaurimento dei giacimenti"],
                      ["Costi bassi di estrazione (es. shale USA)", "Consolidamento del settore"]),
    "Credit Services": (["Regole sulle commissioni di pagamento e cause antitrust", "Nuovi sistemi di pagamento istantaneo pubblici e wallet digitali"],
                        ["Pagamenti in contanti che continuano a sparire", "Pagamenti internazionali e servizi a valore aggiunto"]),
    "Aerospace & Defense": (["Ritardi e problemi di qualità nella produzione", "Dipendenza dai bilanci della difesa"],
                            ["Riarmo in Europa e NATO", "Ripresa del traffico aereo e manutenzione dei motori"]),
    "Beverages - Non-Alcoholic": (["Meno zucchero, tasse sulle bevande zuccherate", "Farmaci per l'obesità che riducono i consumi"],
                                  ["Marchi globali con forte potere di prezzo", "Bevande energetiche e salutistiche"]),
    "Discount Stores": (["Margini sottili e costo del lavoro", "Concorrenza online"],
                        ["Clienti che cercano prezzi bassi in tempi di inflazione", "Pubblicità e abbonamenti (es. tessere soci)"]),
    "Luxury Goods": (["Rallentamento dei consumi in Cina", "Clienti 'aspirazionali' che spariscono in recessione"],
                     ["Clientela molto ricca poco sensibile alla crisi", "Potere di prezzo: aumenti di listino ogni anno"]),
    "Telecom Services": (["Prezzi in calo per la concorrenza", "Investimenti enormi in fibra e 5G con molto debito"],
                         ["Vendita di torri e reti per ridurre il debito", "Consolidamento tra operatori"]),
    "Restaurants": (["Costo del lavoro e degli ingredienti", "Clienti a basso reddito che tagliano i pasti fuori"],
                    ["Ordini digitali e consegne", "Aperture all'estero tramite franchising (poco capitale)"]),
    "Insurance - Property & Casualty": (["Catastrofi naturali sempre più frequenti", "Inflazione dei risarcimenti"],
                                        ["Aumenti dei premi", "Rendimenti più alti sugli investimenti con tassi alti"]),
    "Insurance - Life": (["Calo dei tassi che riduce i rendimenti", "Longevità sopra le attese"],
                         ["Invecchiamento e bisogno di previdenza integrativa", "Gestione del risparmio"]),
    "Utilities - Regulated Electric": (["Tariffe decise dai regolatori", "Eventi climatici estremi"],
                                       ["Domanda elettrica dei data center", "Investimenti in rete con ritorno garantito"]),
    "Entertainment": (["Costi dei contenuti in aumento e concorrenza dello streaming", "Utenti che disdicono gli abbonamenti"],
                      ["Aumenti di prezzo degli abbonamenti e pubblicità", "Diritti sportivi e franchise di successo"]),
}


# ═══════════════════════════════════════════ dati Yahoo extra (gratis)
def _yf_extra(ticker):
    """info completo, top_companies dell'industria, stime di crescita. Tutto tollerante agli errori."""
    import yfinance as yf
    out = dict(info={}, top=None, growth=None, rev_est=None)
    t = yf.Ticker(ticker)
    try:
        out["info"] = t.info or {}
    except Exception:
        pass
    ik = out["info"].get("industryKey")
    if ik:
        try:
            df = yf.Industry(ik).top_companies
            if df is not None and len(df):
                df = df.reset_index() if "symbol" not in df.columns else df
                w = [(str(r["symbol"]), str(r.get("name") or r["symbol"]), float(r.get("market weight") or 0)) for _, r in df.iterrows()]
                out["top"] = [x for x in w if x[2] > 0]
        except Exception:
            pass
    try:
        g = t.growth_estimates
        if g is not None and len(g):
            out["growth"] = {str(p): {c: (float(v) if v is not None and np.isfinite(v) else None) for c, v in row.items()}
                             for p, row in g.astype(float).iterrows()}
    except Exception:
        pass
    try:
        r = t.revenue_estimate
        if r is not None and len(r) and "growth" in r.columns:
            out["rev_est"] = {str(p): (float(v) if v is not None and np.isfinite(v) else None) for p, v in r["growth"].astype(float).items()}
    except Exception:
        pass
    return out


def _peers_data(ticker):
    from modules.peers import auto_peers
    from dataengine.fetcher import fetch_all
    res = auto_peers(ticker, 6)
    tickers = (res[0] if isinstance(res, tuple) else res) or []
    src = res[1] if isinstance(res, tuple) and len(res) > 1 else ""

    def one(pt):
        try:
            d = fetch_all(pt, force_refresh=False) or {}
            i, m = d.get("info") or {}, d.get("metrics") or {}
            if not i:
                return None
            return dict(ticker=pt, name=i.get("name") or pt, mcap=i.get("market_cap"), gm=m.get("gross_margin"), om=m.get("operating_margin"),
                        roic=m.get("roic"), cagr3=m.get("revenue_cagr_3y"), rg=(i.get("revenue_growth") or 0) * 100 if _ok(i.get("revenue_growth")) else None,
                        fpe=i.get("pe_forward"), nde=m.get("net_debt_ebitda"))
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = [r for r in ex.map(one, tickers[:6]) if r]
    return rows, src


# ═══════════════════════════════════════════ analisi
def _series_roic(fin):
    oi, ic = fin.get("operating_income_annual") or [], fin.get("invested_capital_annual") or []
    tax, pre = fin.get("tax_provision_annual") or [], fin.get("pretax_income_annual") or []
    out = []
    for k in range(min(len(oi), len(ic))):
        o, c = oi[k], ic[k]
        if _ok(o) and _ok(c) and c > 0:
            tr = tax[k] / pre[k] if k < len(tax) and k < len(pre) and _ok(tax[k]) and _ok(pre[k]) and pre[k] > 0 else 0.21
            out.append(o * (1 - min(max(tr, 0), 0.35)) / c * 100)
    return out


def _series_ratio(fin, num, den="revenue_annual"):
    a, b = fin.get(num) or [], fin.get(den) or []
    return [x / y * 100 for x, y in zip(a, b) if _ok(x) and _ok(y) and y]


def market_structure(ticker, top, me_mcap, peers):
    """Quota di capitalizzazione e concentrazione. top = [(symbol, name, weight)]."""
    me = ticker.upper()
    rows, src = None, ""
    if top and any(s.upper() == me for s, _, _ in top):
        tot = sum(w for _, _, w in top)
        rows = sorted([(s, n, w / tot) for s, n, w in top], key=lambda x: -x[2])
        src = "peso di capitalizzazione tra le principali società quotate dell'industria (Yahoo)"
    elif _ok(me_mcap) and peers and sum(1 for p in peers if _ok(p.get("mcap"))) >= 2:
        allr = [(me, "", me_mcap)] + [(p["ticker"], p["name"], p["mcap"]) for p in peers if _ok(p.get("mcap"))]
        tot = sum(x[2] for x in allr)
        rows = sorted([(s, n, w / tot) for s, n, w in allr], key=lambda x: -x[2])
        src = "capitalizzazione rispetto ai principali concorrenti"
    if not rows:
        return None
    share = next(w for s, _, w in rows if s.upper() == me)
    rank = next(i for i, (s, _, _) in enumerate(rows) if s.upper() == me) + 1
    hhi = sum((w * 100) ** 2 for _, _, w in rows)
    cr3 = sum(w for _, _, w in rows[:3])
    second = rows[1][2] if len(rows) > 1 else 0
    if share >= 0.5:
        label, col = "Leader dominante", C["green"]
        why = f"da sola vale il {_it(share * 100, 0)}% della capitalizzazione delle principali società del suo mercato"
    elif rank == 1 and share >= 0.3 and share >= 1.8 * second:
        label, col = "Leader dominante", C["green"]
        why = f"è la prima del suo mercato con il {_it(share * 100, 0)}%, quasi il doppio o più della seconda ({_it(second * 100, 0)}%)"
    elif cr3 >= 0.6 or hhi >= 2500:
        if rank <= 3:
            label, col = "Oligopolio — tra i leader", C["accent"]
            why = f"poche società si dividono il mercato (le prime 3 fanno il {_it(cr3 * 100, 0)}%) e lei è la n° {rank}"
        else:
            label, col = "Oligopolio — sfidante", C["amber"]
            why = f"il mercato è in mano a pochi grandi (prime 3 al {_it(cr3 * 100, 0)}%) e lei è solo la n° {rank} con il {_it(share * 100, 1)}%"
    else:
        label, col = "Mercato frammentato", C["amber"]
        why = f"tanti concorrenti e nessuno domina (prime 3 al {_it(cr3 * 100, 0)}%); lei è la n° {rank} con il {_it(share * 100, 1)}%"
    return dict(rows=rows, share=share, rank=rank, n=len(rows), hhi=hhi, cr3=cr3, label=label, col=col, why=why, src=src)


def monopoly_verdict(ms, m, mo):
    """Risposta secca a 'è un monopolio?': servono sia il peso nel mercato sia il potere di prezzo nei margini."""
    if not ms:
        return None
    gm, roic = m.get("gross_margin"), mo.get("roic_avg") if _ok(mo.get("roic_avg")) else m.get("roic")
    power = _ok(gm) and _ok(roic) and gm >= 55 and roic >= 15
    some_power = _ok(gm) and _ok(roic) and gm >= 40 and roic >= 12
    if ms["share"] >= 0.5 and power:
        ms.update(label="Quasi-monopolio", col=C["violet"], answer="Sì, di fatto",
                  ans_txt="pesa più di metà del suo mercato e ha margini da monopolista: i clienti non hanno alternative valide e lei fissa i prezzi.")
    elif ms["share"] >= 0.3 and ms["rank"] == 1 and some_power:
        ms.update(answer="Quasi", ans_txt="non è un monopolio in senso stretto, ma domina il mercato e i margini alti mostrano un forte potere di prezzo.")
    elif ms["share"] >= 0.3 and ms["rank"] == 1:
        ms.update(answer="No", ans_txt="è la più grande per valore di borsa, ma i margini nella norma dicono che la concorrenza c'è ed è vera.")
    elif ms["label"].startswith("Oligopolio"):
        ms.update(answer="No", ans_txt="il mercato è un oligopolio: pochi grandi si dividono i clienti e si fanno concorrenza tra loro.")
    else:
        ms.update(answer="No", ans_txt="opera in un mercato con molti concorrenti, nessuno dei quali decide da solo i prezzi.")
    return ms


def moat(fin, m, peers, ms):
    roic_s = _series_roic(fin)[:5]
    om_s = _series_ratio(fin, "operating_income_annual")[:5]
    gm = m.get("gross_margin")
    roic_avg = float(np.mean(roic_s)) if roic_s else m.get("roic")
    om_std = float(np.std(om_s)) if len(om_s) >= 3 else None
    p_om, p_roic, p_gm = _med([p["om"] for p in peers]), _med([p["roic"] for p in peers]), _med([p["gm"] for p in peers])
    pts, reasons = 0, []
    if _ok(roic_avg):
        if roic_avg >= 20:
            pts += 3; reasons.append(f"rende il {_it(roic_avg, 0)}% sul capitale investito (media ultimi anni): livello da vantaggio competitivo forte")
        elif roic_avg >= 12:
            pts += 2; reasons.append(f"rende il {_it(roic_avg, 0)}% sul capitale investito, sopra il costo del capitale (~8-9%)")
        elif roic_avg >= 8:
            pts += 1
        else:
            reasons.append(f"rende solo il {_it(roic_avg, 0)}% sul capitale investito, sotto il costo del capitale")
    if _ok(gm):
        if gm >= 60:
            pts += 2; reasons.append(f"margine lordo del {_it(gm, 0)}%: i clienti pagano molto più di quanto costi produrre (potere di prezzo)")
        elif gm >= 40:
            pts += 1
    if _ok(p_om) and _ok(m.get("operating_margin")):
        d = m["operating_margin"] - p_om
        if d >= 5:
            pts += 1; reasons.append(f"margine operativo {_it(m['operating_margin'], 0)}% contro {_it(p_om, 0)}% dei concorrenti")
        elif d <= -5:
            pts -= 1
    if _ok(om_std):
        if om_std <= 3 and om_s and np.mean(om_s) > 5:
            pts += 1; reasons.append("margini molto stabili negli anni: il vantaggio regge anche nei momenti difficili")
        elif om_std >= 10:
            pts -= 1; reasons.append("margini molto altalenanti negli anni")
    if ms and ms["label"] in ("Quasi-monopolio", "Leader dominante"):
        pts += 1; reasons.append(f"posizione di mercato: {ms['label'].lower()}")
    if pts >= 6:
        lab, col = "Ampio", C["green"]
    elif pts >= 3:
        lab, col = "Ristretto", C["accent"]
    else:
        lab, col = "Debole o assente", C["amber"]
    return dict(label=lab, col=col, pts=pts, reasons=reasons, roic_avg=roic_avg, om_std=om_std, p_om=p_om, p_roic=p_roic, p_gm=p_gm)


def growth_outlook(info, m, extra, peers):
    g, rev_est = extra.get("growth") or {}, extra.get("rev_est") or {}
    rowg = lambda p, c: (g.get(p) or {}).get(c)
    e_me, e_ind, e_idx = rowg("+1y", "stockTrend"), rowg("+1y", "industryTrend"), rowg("+1y", "indexTrend")
    lt_me = rowg("LTG", "stockTrend") if rowg("LTG", "stockTrend") is not None else rowg("+5y", "stockTrend")
    lt_idx = rowg("LTG", "indexTrend") if rowg("LTG", "indexTrend") is not None else rowg("+5y", "indexTrend")
    r_me = rev_est.get("+1y") if rev_est.get("+1y") is not None else rev_est.get("0y")
    cagr_me, cagr_p = m.get("revenue_cagr_3y"), _med([p["cagr3"] for p in peers])
    rg_me, rg_p = (info.get("revenue_growth") or 0) * 100 if _ok(info.get("revenue_growth")) else None, _med([p["rg"] for p in peers])
    score, n, why = 0.0, 0, []

    def cmp(a, b, label, w=1.0, tol=2.0):
        nonlocal score, n
        if not (_ok(a) and _ok(b)):
            return
        n += w
        d = a - b
        if d > tol:
            score += w; why.append(f"{label}: {_pct(a)} contro {_pct(b)}")
        elif d < -tol:
            score -= w; why.append(f"{label}: {_pct(a)} contro {_pct(b)}")
    pc = lambda x: x * 100 if _ok(x) else None
    cmp(pc(e_me), pc(e_ind), "utili attesi il prossimo anno vs industria", 1.5, 3)
    cmp(pc(e_me), pc(e_idx), "utili attesi il prossimo anno vs S&P 500", 0.5, 3)
    cmp(pc(lt_me), pc(lt_idx), "crescita utili attesa a 5 anni vs S&P 500", 1.0, 2)
    cmp(cagr_me, cagr_p, "ricavi ultimi 3 anni (annui) vs mediana concorrenti", 1.0, 2)
    cmp(rg_me, rg_p, "ricavi ultimo anno vs mediana concorrenti", 1.0, 3)
    if n == 0:
        lab, col = "Non valutabile", C["dim"]
    else:
        s = score / n
        lab, col = ("Maggiori dei concorrenti", C["green"]) if s >= 0.25 else (("Minori dei concorrenti", C["red"]) if s <= -0.25 else ("In linea con i concorrenti", C["accent"]))
    return dict(label=lab, col=col, why=why, e_me=pc(e_me), e_ind=pc(e_ind), e_idx=pc(e_idx), lt_me=pc(lt_me), lt_idx=pc(lt_idx),
                r_me=pc(r_me), cagr_me=cagr_me, cagr_p=cagr_p, rg_me=rg_me, rg_p=rg_p)


def pros_cons(info, m, fin, peers, ms, mo, go_):
    P, K, T = [], [], []                         # pro, contro, minacce dai numeri
    cur = info.get("financial_currency") or info.get("currency") or "USD"
    om, p_om = m.get("operating_margin"), mo.get("p_om")
    roic = mo.get("roic_avg") if _ok(mo.get("roic_avg")) else m.get("roic")
    if _ok(roic):
        if roic >= 15:
            P.append(f"Molto efficiente nell'usare il capitale: guadagna il {_it(roic, 0)}% all'anno su ciò che investe (sopra il 15% è eccellente).")
        elif roic < 6:
            K.append(f"Rende poco sul capitale investito ({_it(roic, 1)}%): sotto il costo del denaro, crescere così distrugge valore.")
    if _ok(om) and _ok(p_om):
        if om - p_om >= 5:
            P.append(f"Più redditizia dei concorrenti: su 100 di ricavi tiene {_it(om, 0)} di utile operativo, contro {_it(p_om, 0)} della mediana dei rivali.")
        elif om - p_om <= -5:
            K.append(f"Meno redditizia dei concorrenti: margine operativo {_it(om, 1)}% contro {_it(p_om, 1)}% della mediana dei rivali.")
    elif _ok(om) and om < 0:
        K.append(f"In perdita a livello operativo (margine {_it(om, 1)}%).")
    om_s = _series_ratio(fin, "operating_income_annual")
    if len(om_s) >= 4 and _ok(om_s[0]) and _ok(om_s[3]):
        d = om_s[0] - om_s[3]
        if d <= -4:
            K.append(f"Margini in calo: margine operativo sceso dal {_it(om_s[3], 0)}% al {_it(om_s[0], 0)}% in 3 anni.")
            T.append("Margini in erosione: segno possibile di più concorrenza o costi fuori controllo")
        elif d >= 4:
            P.append(f"Margini in miglioramento: margine operativo salito dal {_it(om_s[3], 0)}% al {_it(om_s[0], 0)}% in 3 anni.")
    c3 = m.get("revenue_cagr_3y")
    if _ok(c3):
        if c3 >= 10:
            P.append(f"Ricavi in forte crescita: {_pct(c3)} all'anno negli ultimi 3 anni.")
        elif c3 < 0:
            K.append(f"Ricavi in calo: {_pct(c3)} all'anno negli ultimi 3 anni.")
            T.append("Ricavi che si riducono: il mercato o la quota dell'azienda si stanno restringendo")
    nd, nde = m.get("net_debt"), m.get("net_debt_ebitda")
    if _ok(nd) and nd < 0:
        P.append(f"Bilancio solido: ha più cassa che debiti (cassa netta di circa {_money(-nd * 1e9, cur)}).")
    elif _ok(nde):
        if nde <= 1:
            P.append(f"Debito basso: il debito netto vale {_it(nde, 1)} anni di margine operativo lordo (EBITDA).")
        elif nde >= 3.5:
            K.append(f"Molto indebitata: il debito netto vale {_it(nde, 1)} anni di EBITDA (oltre 3 diventa pesante).")
            T.append("Debito elevato: rischio se i tassi restano alti o gli utili calano")
    ic = m.get("interest_coverage")
    if _ok(ic) and ic < 3:
        K.append(f"Interessi sul debito pesanti: l'utile operativo copre gli interessi solo {_it(ic, 1)} volte.")
    fm = m.get("fcf_margin")
    if _ok(fm):
        if fm >= 15:
            P.append(f"Macchina da cassa: trasforma il {_it(fm, 0)}% dei ricavi in cassa libera, dopo gli investimenti.")
        elif fm < 0:
            K.append("Brucia cassa: dopo gli investimenti il flusso di cassa libero è negativo.")
            T.append("Cassa negativa: potrebbe dover chiedere soldi al mercato (aumenti di capitale o nuovo debito)")
    sh = fin.get("shares_annual") or []
    if len(sh) >= 4 and _ok(sh[0]) and _ok(sh[3]) and sh[3] > 0:
        dil = ((sh[0] / sh[3]) ** (1 / 3) - 1) * 100
        if dil >= 3:
            K.append(f"Diluisce i soci: le azioni in circolazione crescono del {_it(dil, 1)}% l'anno (stock option o aumenti di capitale).")
            T.append("Diluizione continua degli azionisti")
        elif dil <= -2:
            P.append(f"Ricompra le proprie azioni: il numero di azioni cala del {_it(-dil, 1)}% l'anno, e ognuna vale una fetta più grande.")
    pf, az = m.get("piotroski_f"), m.get("altman_z")
    if _ok(pf) and pf >= 7:
        P.append(f"Bilanci in miglioramento su quasi tutti i fronti (Piotroski {int(pf)}/9).")
    elif _ok(pf) and pf <= 3:
        K.append(f"Bilanci in peggioramento su molti fronti (Piotroski {int(pf)}/9).")
    if _ok(az) and az < 1.8 and info.get("sector") not in ("Financial Services", "Real Estate", "Utilities"):
        K.append(f"Indice di Altman basso ({_it(az, 1)}): rischio finanziario da tenere d'occhio.")
        T.append("Rischio di stress finanziario segnalato dall'indice di Altman")
    if ms:
        if ms["label"] in ("Quasi-monopolio", "Leader dominante"):
            P.append(f"Posizione dominante nel suo mercato ({ms['label'].lower()}).")
            T.append("Posizione dominante = rischio di indagini antitrust e multe")
        elif ms["label"].endswith("sfidante") or ms["label"] == "Mercato frammentato":
            if ms["share"] < 0.05:
                K.append(f"Piccola rispetto ai leader: pesa solo il {_it(ms['share'] * 100, 1)}% tra le principali società del suo mercato.")
    if go_["label"].startswith("Maggiori"):
        P.append("Prospettive di crescita superiori ai concorrenti secondo stime e storico.")
    elif go_["label"].startswith("Minori"):
        K.append("Prospettive di crescita inferiori ai concorrenti secondo stime e storico.")
        T.append("I concorrenti crescono di più: rischio di perdere quota")
    fpe, p_fpe = info.get("pe_forward"), _med([p["fpe"] for p in peers if _ok(p.get("fpe")) and p["fpe"] > 0])
    if _ok(fpe) and fpe > 0:
        if _ok(p_fpe) and fpe >= 1.5 * p_fpe and fpe >= 25:
            K.append(f"Cara rispetto ai concorrenti: {_it(fpe, 0)} volte gli utili attesi contro {_it(p_fpe, 0)} della mediana. Ogni delusione pesa.")
        elif fpe >= 45:
            K.append(f"Valutazione molto alta: {_it(fpe, 0)} volte gli utili attesi. Il prezzo sconta già molta crescita.")
        elif _ok(p_fpe) and fpe <= 0.7 * p_fpe:
            P.append(f"Costa meno dei concorrenti: {_it(fpe, 0)} volte gli utili attesi contro {_it(p_fpe, 0)} della mediana.")
    sy = m.get("shareholder_yield")
    if _ok(sy) and sy >= 4:
        P.append(f"Restituisce molto agli azionisti: tra dividendi e riacquisti circa il {_it(sy, 1)}% del suo valore all'anno.")
    pr = info.get("payout_ratio")
    if _ok(pr) and pr > 1.0:
        K.append(f"Paga dividendi superiori agli utili (payout {_it(pr * 100, 0)}%): poco sostenibile a lungo.")
    beta = info.get("beta")
    if _ok(beta) and beta >= 1.5:
        K.append(f"Titolo molto volatile: si muove circa {_it(beta, 1)} volte il mercato.")
    up, na = m.get("analyst_upside"), info.get("number_of_analysts")
    if _ok(up) and _ok(na) and na >= 5:
        if up >= 15:
            P.append(f"Gli analisti ({int(na)}) vedono in media un {_pct(up, 0)} di potenziale sul prezzo attuale.")
        elif up <= -5:
            K.append(f"Gli analisti ({int(na)}) vedono in media il prezzo {_pct(up, 0)} sotto quello attuale.")
    return P[:8], K[:8], T


def build(ticker, data):
    info, m, fin = data.get("info") or {}, data.get("metrics") or {}, data.get("financials") or {}
    extra = {}
    try:
        extra = _yf_extra(ticker)
    except Exception:
        extra = {}
    fi = extra.get("info") or {}
    try:
        peers, peer_src = _peers_data(ticker)
    except Exception:
        peers, peer_src = [], ""
    name = info.get("name") or fi.get("longName") or ticker
    desc_en = info.get("description") if info.get("description") not in (None, "N/A") else fi.get("longBusinessSummary")
    desc_it, tr_ok = translate_it(desc_en) if desc_en else (None, False)
    wiki = _wiki_block(ticker, fi.get("longName") or name, info.get("website") or fi.get("website"))
    country = info.get("country") or fi.get("country")
    geo = geography(desc_en, country)
    ms = market_structure(ticker, extra.get("top"), info.get("market_cap") or fi.get("marketCap"), peers)
    mo = moat(fin, m, peers, ms)
    ms = monopoly_verdict(ms, m, mo)
    go_ = growth_outlook(info, m, extra, peers)
    P, K, T = pros_cons(info, m, fin, peers, ms, mo, go_)
    sec, ind = info.get("sector") or fi.get("sector"), info.get("industry") or fi.get("industry")
    kb = SECTOR_KB.get(sec, {})
    ikb = INDUSTRY_KB.get(ind)
    threats = (list(ikb[0]) if ikb else []) + list(kb.get("minacce", []))
    opps = (list(ikb[1]) if ikb else []) + list(kb.get("opportunita", []))
    return dict(ticker=ticker, name=name, sector=sec, industry=ind, sector_it=kb.get("nome", sec), key_factors=kb.get("chiave"),
                desc_en=desc_en, desc_it=desc_it, tr_ok=tr_ok, wiki=wiki, geo=geo, ms=ms, moat=mo, growth=go_, pros=P, cons=K,
                threats_data=T, threats=threats[:5], opps=opps[:5], peers=peers, peer_src=peer_src,
                hq=", ".join(x for x in [fi.get("city"), fi.get("state") if country == "United States" else None] if x) or None,
                country=COUNTRY_IT.get(country, country), employees=info.get("employees") or fi.get("fullTimeEmployees"),
                exchange=EXCH_IT.get(info.get("exchange") or fi.get("exchange"), info.get("exchange") or fi.get("exchange")),
                mcap=info.get("market_cap") or fi.get("marketCap"), currency=info.get("currency") or fi.get("currency") or "USD")


@st.cache_data(ttl=86400, show_spinner=False)
def _build_cached(ticker, _data, stamp):
    return build(ticker, _data)


# ═══════════════════════════════════════════ disegno
CARD = (f"background:linear-gradient(180deg,{C['card']} 0%,#070B14 100%);border:1px solid {C['border']};border-radius:14px;"
        f"padding:16px 18px;height:100%")
H = f"font-size:0.66rem;color:{C['dim']};text-transform:uppercase;letter-spacing:1.6px;margin-bottom:8px"


def _chip(txt, col, big=False):
    fs, pad = ("0.82rem", "5px 14px") if big else ("0.74rem", "3px 11px")
    return (f"<span style='display:inline-block;border:1px solid {_rgba(col, 0.55)};color:{col};background:{_rgba(col, 0.09)};"
            f"border-radius:50px;padding:{pad};font-size:{fs};margin:0 6px 6px 0;white-space:nowrap'>{txt}</span>")


def _card(title, body, accent=None):
    bl = f"border-left:3px solid {accent};" if accent else ""
    return f"<div style='{CARD};{bl}'><div style='{H}'>{title}</div>{body}</div>"


def _li(items, col, mark):
    if not items:
        return f"<div style='color:{C['dim']};font-size:0.8rem'>Niente di rilevante dai numeri.</div>"
    return "".join(f"<div style='display:flex;gap:9px;margin:0 0 8px 0;font-size:0.84rem;line-height:1.5;color:{C['text']}'>"
                   f"<span style='color:{col};font-weight:700;flex:none'>{mark}</span><span>{escape(x)}</span></div>" for x in items)


def _kv(rows):
    return "".join(f"<div style='display:flex;justify-content:space-between;gap:12px;padding:5px 0;border-bottom:1px solid {C['border']};font-size:0.8rem'>"
                   f"<span style='color:{C['dim']}'>{k}</span><span style='color:{C['text']};text-align:right'>{escape(str(v))}</span></div>"
                   for k, v in rows if v not in (None, "", "—", "N/A"))


def _share_bars(ms, ticker):
    rows = ms["rows"]
    me = ticker.upper()
    top = rows[:6]
    if not any(s.upper() == me for s, _, _ in top):
        top = rows[:5] + [r for r in rows if r[0].upper() == me]
    mx = max(w for _, _, w in top) or 1
    out = ""
    for s, n, w in top:
        is_me = s.upper() == me
        col = ms["col"] if is_me else "#243049"
        lab = escape((n or s)[:22])
        out += (f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0;font-size:0.74rem'>"
                f"<span style='width:112px;flex:none;color:{C['text'] if is_me else C['muted']};font-weight:{700 if is_me else 400};overflow:hidden;white-space:nowrap;text-overflow:ellipsis'>{lab}</span>"
                f"<span style='flex:1;background:#070B14;border-radius:4px;height:9px;position:relative'>"
                f"<span style='position:absolute;left:0;top:0;bottom:0;width:{w / mx * 100:.1f}%;background:{col};border-radius:4px'></span></span>"
                f"<span style='width:44px;text-align:right;font-family:{MONO};color:{C['text'] if is_me else C['dim']}'>{_it(w * 100, 1)}%</span></div>")
    return out


def _gbar(label, vals):
    """vals = [(nome, valore %, colore)]"""
    v = [x for _, x, _ in vals if _ok(x)]
    if not v:
        return ""
    mx = max(abs(x) for x in v) or 1
    out = f"<div style='font-size:0.74rem;color:{C['muted']};margin:10px 0 4px 0'>{label}</div>"
    for nm, x, col in vals:
        if not _ok(x):
            continue
        w = abs(x) / mx * 50
        left = 50 if x >= 0 else 50 - w
        out += (f"<div style='display:flex;align-items:center;gap:8px;margin:3px 0;font-size:0.72rem'>"
                f"<span style='width:92px;flex:none;color:{C['dim']}'>{nm}</span>"
                f"<span style='flex:1;height:8px;position:relative;background:#070B14;border-radius:4px'>"
                f"<span style='position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#243049'></span>"
                f"<span style='position:absolute;left:{left:.1f}%;width:{w:.1f}%;top:0;bottom:0;background:{col};border-radius:4px'></span></span>"
                f"<span style='width:54px;text-align:right;font-family:{MONO};color:{C['text']}'>{_pct(x)}</span></div>")
    return out


def render_profile_block(ticker, data):
    st.markdown("#### 🏢 L'azienda in breve")
    info = data.get("info") or {}
    if (info.get("quote_type") or "EQUITY").upper() not in ("EQUITY", ""):
        st.caption("Scheda disponibile solo per le azioni.")
        return
    with st.spinner("Preparo la scheda dell'azienda in italiano…"):
        P = _build_cached(ticker, data, time.strftime("%Y-%m-%d"))
    if (P["desc_en"] and not P["tr_ok"]) or (P["wiki"] or {}).get("err"):
        _build_cached.clear()             # fonte giù: niente memoria per oggi, si riprova al prossimo caricamento
    w, geo, ms, mo, go_ = P["wiki"] or {}, P["geo"], P["ms"], P["moat"], P["growth"]

    # ── intestazione con i tre verdetti
    chips = ""
    if ms:
        chips += _chip(f"🏛️ {ms['label']}", ms["col"], True)
    chips += _chip(f"🛡️ Vantaggio competitivo: {mo['label']}", mo["col"], True)
    chips += _chip(f"📈 Crescita futura: {go_['label']}", go_["col"], True)
    chips += _chip(f"🌍 {geo['scope']}", geo["scope_col"], True)
    st.markdown(f"<div style='margin:2px 0 10px 0'>{chips}</div>", unsafe_allow_html=True)

    # ── chi è · dove opera · posizione nel mercato
    c1, c2, c3 = st.columns([1.55, 1, 1.15])
    with c1:
        intro = w.get("wiki_it")
        body = ""
        if intro:
            body += f"<div style='font-size:0.88rem;line-height:1.65;color:{C['text']};margin-bottom:10px'>{escape(intro)}</div>"
        d = P["desc_it"] or P["desc_en"]
        if d:
            short = d if len(d) <= 700 else d[:700].rsplit(" ", 1)[0] + "…"
            body += (f"<div style='font-size:0.66rem;color:{C['dim']};letter-spacing:1.4px;text-transform:uppercase;margin:4px 0 4px 0'>Cosa fa</div>"
                     f"<div style='font-size:0.82rem;line-height:1.6;color:{C['muted']}'>{escape(short)}</div>")
        if P["key_factors"]:
            body += (f"<div style='margin-top:10px;font-size:0.78rem;color:{C['muted']}'><span style='color:{C['accent']}'>Cosa conta per vincere nel settore "
                     f"{escape(P['sector_it'] or '')}:</span> {escape(P['key_factors'])}</div>")
        st.markdown(_card("Chi è e cosa fa", body or f"<span style='color:{C['dim']}'>Descrizione non disponibile.</span>"), unsafe_allow_html=True)
        if P["desc_en"] and P["desc_it"] and len(P["desc_it"]) > 700:
            with st.expander("Descrizione completa"):
                st.markdown(f"<div style='font-size:0.84rem;line-height:1.65;color:{C['muted']}'>{escape(P['desc_it'])}</div>", unsafe_allow_html=True)
    with c2:
        founded = w.get("founded")
        fnd = ", ".join(w.get("founders") or [])
        rows = [("Sede", w.get("hq") or P["hq"]), ("Paese", P["country"]), ("Fondata", f"{founded}" + (f" da {fnd}" if fnd else "") if founded else None),
                ("Dipendenti", _it(P["employees"], 0) if _ok(P["employees"]) else None), ("Quotata su", P["exchange"]),
                ("Capitalizzazione", _money(P["mcap"], P["currency"]) if _ok(P["mcap"]) else None)]
        body = _kv(rows)
        if geo["regions"]:
            body += (f"<div style='font-size:0.66rem;color:{C['dim']};letter-spacing:1.4px;text-transform:uppercase;margin:12px 0 6px 0'>Aree in cui opera (dalla descrizione)</div>"
                     + "".join(_chip(r, C["muted"]) for r in geo["regions"][:10]))
        if geo["n_countries"]:
            body += f"<div style='font-size:0.78rem;color:{C['muted']}'>Presente in oltre {geo['n_countries']} paesi.</div>"
        elif geo["worldwide"] and not geo["regions"]:
            body += f"<div style='font-size:0.78rem;color:{C['muted']};margin-top:8px'>Opera a livello internazionale.</div>"
        st.markdown(_card("Dove opera", body), unsafe_allow_html=True)
    with c3:
        if ms:
            acol = {"Sì, di fatto": C["violet"], "Quasi": C["green"]}.get(ms.get("answer"), C["muted"])
            body = (f"<div style='display:flex;align-items:baseline;gap:10px;margin-bottom:4px'><span style='font-size:0.74rem;color:{C['dim']}'>È un monopolio?</span>"
                    f"<span style='font-size:1.15rem;font-weight:700;color:{acol}'>{ms.get('answer', '—')}</span></div>"
                    f"<div style='font-size:0.8rem;color:{C['text']};line-height:1.5;margin-bottom:8px'>{escape(ms.get('ans_txt', '')[:1].upper() + ms.get('ans_txt', '')[1:])}</div>"
                    f"<div style='font-size:0.8rem;color:{C['muted']};line-height:1.5;margin-bottom:10px'><b style='color:{ms['col']}'>{ms['label']}</b>: {escape(ms['why'])}.</div>"
                    + _share_bars(ms, ticker)
                    + f"<div style='font-size:0.68rem;color:{C['dim']};margin-top:8px;line-height:1.45'>Quota = {escape(ms['src'])}, non quota di vendite. "
                      f"Concentrazione (HHI) {_it(ms['hhi'], 0)}: sotto 1.500 concorrenza aperta, sopra 2.500 mercato concentrato.</div>")
        else:
            body = f"<div style='color:{C['dim']};font-size:0.8rem'>Dati sulla concorrenza non disponibili per questo titolo.</div>"
        st.markdown(_card("Monopolio o concorrenza?", body), unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    # ── pro e contro
    a, b = st.columns(2)
    with a:
        st.markdown(_card(f"Pro · {len(P['pros'])}", _li(P["pros"], C["green"], "+"), C["green"]), unsafe_allow_html=True)
    with b:
        st.markdown(_card(f"Contro · {len(P['cons'])}", _li(P["cons"], C["red"], "−"), C["red"]), unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    # ── crescita futura · vantaggi · minacce e opportunità
    g1, g2, g3 = st.columns([1.15, 1, 1.15])
    with g1:
        body = (f"<div style='font-size:1.05rem;font-weight:700;color:{go_['col']}'>{go_['label']}</div>"
                + _gbar("Utili attesi il prossimo anno (stime analisti)", [("Azienda", go_["e_me"], go_["col"]), ("Industria", go_["e_ind"], "#475569"), ("S&P 500", go_["e_idx"], "#243049")])
                + _gbar("Crescita utili attesa a 5 anni (annua)", [("Azienda", go_["lt_me"], go_["col"]), ("S&P 500", go_["lt_idx"], "#243049")])
                + _gbar("Ricavi, crescita annua ultimi 3 anni", [("Azienda", go_["cagr_me"], go_["col"]), ("Concorrenti", go_["cagr_p"], "#475569")])
                + (f"<div style='font-size:0.74rem;color:{C['muted']};margin-top:8px'>Ricavi attesi il prossimo anno: <b style='color:{C['text']}'>{_pct(go_['r_me'])}</b></div>" if _ok(go_["r_me"]) else ""))
        if go_["label"] == "Non valutabile":
            body += f"<div style='font-size:0.78rem;color:{C['dim']};margin-top:6px'>Stime e dati dei concorrenti non disponibili.</div>"
        st.markdown(_card("Possibilità di crescita futura vs concorrenti", body), unsafe_allow_html=True)
    with g2:
        body = (f"<div style='font-size:1.05rem;font-weight:700;color:{mo['col']};margin-bottom:8px'>{mo['label']}</div>"
                + _li([r[0].upper() + r[1:] for r in mo["reasons"]], mo["col"], "◆"))
        st.markdown(_card("Vantaggi competitivi", body), unsafe_allow_html=True)
    with g3:
        thr = list(dict.fromkeys(P["threats_data"] + P["threats"]))[:6]
        body = (_li(thr, C["amber"], "!")
                + f"<div style='font-size:0.66rem;color:{C['dim']};letter-spacing:1.4px;text-transform:uppercase;margin:12px 0 8px 0'>Opportunità</div>"
                + _li(P["opps"][:4], C["accent"], "↗"))
        st.markdown(_card("Minacce", body), unsafe_allow_html=True)

    # ── fonti
    src = []
    if w.get("wiki_url"):
        src.append(f"<a href='{w['wiki_url']}' target='_blank' style='color:{C['muted']}'>Wikipedia</a>")
    src.append("Yahoo Finance (descrizione" + (" tradotta automaticamente" if P["tr_ok"] else ", traduzione non riuscita: testo originale") + ", stime, industria)")
    if P["peers"]:
        src.append("concorrenti: " + ", ".join(p["ticker"] for p in P["peers"]))
    src.append("pro, contro e verdetti calcolati da NEXUS sui bilanci; minacce e opportunità tipiche del settore da base di conoscenza NEXUS")
    st.markdown(f"<div style='font-size:0.68rem;color:{C['dim']};margin-top:10px;line-height:1.5'>Fonti: {' · '.join(src)}. Aggiornato una volta al giorno.</div>",
                unsafe_allow_html=True)
