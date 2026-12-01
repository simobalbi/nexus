"""
NEXUS Flow — PROVA SU TITOLI MAI VISTI: medie aziende USA (S&P 400) ed Europa
============================================================================
Le regole del DNA e del segnale FINE PANICO sono state trovate sui titoli dell'S&P 500. Qui si applicano COSÌ COME SONO
(nessuna soglia ricalcolata) a due gruppi di titoli che non hanno mai visto:
  · S&P 400  — ~400 medie aziende americane (lista da Wikipedia), mercato di riferimento: S&P 500
  · EUROPA   — ~330 grandi titoli europei (Italia, Germania, Francia, Olanda, Spagna, Svizzera, Regno Unito, Nordici,
               Belgio, Austria, Portogallo), mercato di riferimento: STOXX 600 (o Euro Stoxx 50 se manca); paura: VIX
Se il FINE PANICO batte il puntino classico anche qui, in entrambi i periodi, il risultato è solido.
Limiti: i titoli sono quelli negli indici di OGGI (come per l'S&P 500); i volumi europei di Yahoo sono quelli della sola
borsa principale (barrette e oscillatore più "sporchi").
La prima volta scarica i prezzi (~10-20 minuti, serve internet); poi li riusa da svolta_cache.
Uso:  python3 nxflow_allarga2.py            → tutti e due i gruppi
      python3 nxflow_allarga2.py europa     → solo Europa
      python3 nxflow_allarga2.py sp400      → solo S&P 400
"""

import os
import pickle
import sys

from nxflow_lab import _batch
from nxflow_panico2 import evaluate

CACHE = "svolta_cache"
START = "2005-01-01"

EUROPA = {
    ".MI": "A2A AMP AZM BAMI BMED BMPS BPE BZU CPR DIA ENEL ENI ERG FBK G HER IG INW ISP IVG LDO MB MONC NEXI PIRC PRY PST RACE REC SPM SRG STLAM STMMI TEN TIT TRN UCG UNI IP BC SFER BRE TOD DAN SOL ACE".split(),
    ".DE": "ADS AIR ALV BAS BAYN BEI BMW BNR CBK CON 1COV DTG DBK DB1 DHL DTE EOAN FRE FME HNR1 HEI HEN3 IFX MBG MRK MTX MUV2 P911 PAH3 QIA RHM RWE SAP SRT3 SIE ENR SHL SY1 VNA VOW3 ZAL LEG PUM BOSS NEM EVK FRA LHA KGX AIXA TKA HOT G1A FPE3 WAF".split(),
    ".PA": "AC AI AIR CS BNP EN CAP CA ACA BN DSY EDEN ENGI EL ERF RMS KER OR LR MC ML ORA RI PUB RNO SAF SGO SAN SU GLE STMPA TEP HO TTE URW VIE DG VIV WLN AM BIM BOL COV FGR GTT IPN NK RCO SOP SPIE TFI UBI".split(),
    ".AS": "ADYEN AGN AD AKZA MT ASM ASML ASRNL BESI EXO HEIA IMCD INGA KPN NN PHIA PRX RAND REN SHELL UMG WKL ABN AALB ARCAD BAMNB FUR VPK".split(),
    ".MC": "ACS ACX AENA ANA BBVA BKT CABK CLNX ELE ENG FER GRF IAG IBE IDR ITX MAP MEL MRL NTGY RED REP ROVI SAB SAN SCYR SLR TEF LOG COL FDR CIE VIS EBRO".split(),
    ".SW": "ABBN ADEN ALC BALN CFR GEBN GIVN HOLN KNIN LOGN LONN NESN NOVN PGHN ROG SCMN SGSN SIKA SLHN SOON SREN STMN UBSG ZURN SCHP VACN TEMN BARN EMSN SPSN BUCN GALE DKSH".split(),
    ".L": ("AZN SHEL HSBA ULVR BP RIO GSK REL DGE BATS LSEG AAL GLEN NG BARC LLOY CPG RR BA PRU VOD TSCO EXPN IHG AHT III ABF ANTO AV "
           "BNZL BRBY CRDA ENT FRES HLMA IMB INF ITRK JD KGF LGEN MNDI NWG NXT PSON RKT RMV RTO SGE SGRO SMIN SN SPX SSE STAN SVT UU WPP "
           "WTB ADM AUTO BKG BT-A DCC HIK HWDN ICG PSN SDR SMT WEIR").split(),
    ".ST": "ABB ALFA ASSA-B ATCO-A AZN BOL ELUX-B ERIC-B ESSITY-B EVO GETI-B HEXA-B HM-B INVE-B KINV-B NIBE-B SAND SCA-B SEB-A SHB-A SKA-B SKF-B SSAB-A SWED-A TEL2-B TELIA VOLV-B EPI-A INDU-C LIFCO-B SAAB-B ADDT-B AAK HUSQ-B TREL-B".split(),
    ".CO": "NOVO-B MAERSK-B DSV ORSTED VWS CARL-B COLO-B DANSKE GMAB GN ISS PNDORA ROCK-B TRYG DEMANT FLS JYSK NKT".split(),
    ".HE": "NOKIA NESTE KNEBV FORTUM SAMPO UPM STERV WRT1V ELISA ORNBV KESKOB METSO VALMT HUH1V".split(),
    ".BR": "ABI KBC UCB SOLB AGS ACKB ARGX GBLB SOF UMI ELI DIE WDP AED".split(),
    ".VI": "OMV EBS VER VOE ANDR RBI WIE".split(),
    ".LS": "EDP GALP JMT EDPR NOS SON BCP".split(),
    ".OL": "EQNR DNB MOWI NHY ORK TEL YAR AKRBP SALM KOG SUBC TOM GJF STB".split(),
}


def sp400():
    """Componenti attuali dell'S&P 400 da Wikipedia."""
    import requests
    from bs4 import BeautifulSoup
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
                        headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", {"id": "constituents"}) or soup.find("table", {"class": "wikitable"})
    syms = []
    for tr in table.find_all("tr")[1:]:
        td = tr.find_all("td")
        if td:
            syms.append(td[0].get_text(strip=True).replace(".", "-"))
    return syms


def get(name, tickers, markets):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"allarga_{name}.pkl")
    if os.path.exists(path):
        print(f"{name}: uso i dati già scaricati ({path})")
        with open(path, "rb") as fh:
            return pickle.load(fh)
    print(f"{name}: scarico {len(tickers)} titoli + indici di mercato (solo la prima volta)…")
    px = _batch(tickers + markets, start=START, interval="1d")
    with open(path, "wb") as fh:
        pickle.dump(px, fh)
    return px


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "tutti"
    if what in ("tutti", "sp400"):
        try:
            tk = sp400()
            print(f"S&P 400: {len(tk)} titoli dalla lista di Wikipedia")
            px = get("sp400", tk, ["^GSPC", "^VIX"])
            ok = [t for t in tk if t in px]
            print(f"S&P 400: scaricati {len(ok)} titoli su {len(tk)}")
            evaluate({t: px[t] for t in ok + ["^GSPC", "^VIX"] if t in px}, "^GSPC", "S&P 400 (medie aziende USA) · mercato S&P 500")
        except Exception as e:
            print(f"S&P 400 non disponibile: {e}")
    if what in ("tutti", "europa"):
        tk = [s + suf for suf, lst in EUROPA.items() for s in lst]
        px = get("europa", tk, ["^STOXX", "^STOXX50E", "^VIX"])
        mkt = "^STOXX" if "^STOXX" in px and len(px["^STOXX"]) > 3000 else "^STOXX50E"
        ok = [t for t in tk if t in px and len(px[t]) > 1500]
        print(f"Europa: scaricati {len(ok)} titoli su {len(tk)} · mercato di riferimento {mkt}")
        evaluate({t: px[t] for t in ok + [mkt, "^VIX"] if t in px}, mkt, f"EUROPA (grandi titoli) · mercato {mkt}")


if __name__ == "__main__":
    main()
