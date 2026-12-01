"""Pulizia della cartella NEXUS. Non cancella niente di tuo: sposta in _archivio/ e scrive l'elenco degli spostamenti.
    python3 pulisci_nexus.py            mostra cosa farebbe (nessuna modifica)
    python3 pulisci_nexus.py --esegui   esegue
    python3 pulisci_nexus.py --annulla  rimette tutto com'era (usa l'ultimo elenco)
Cancella solo __pycache__ e .DS_Store, che il Mac e Python ricreano da soli."""
import glob, hashlib, json, os, re, shutil, sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
ARC = "_archivio"
LOG_GLOB = os.path.join(ARC, "pulizia_*.json")
KEEP_ROOT = {"app.py", "requirements.txt", "installa_avviso.py", "installa_registro.py", "nexus_flow_avviso.py",
             "nexus_flow_pubblica.py", "pulisci_nexus.py", ".gitignore", "README.md"}

GITIGNORE = """# ambiente e file di sistema
venv/
__pycache__/
*.pyc
.DS_Store

# PRIVATI: non devono mai finire su GitHub
config/settings.py
data/
.streamlit/secrets.toml
*.env
.env

# cache e dati scaricati (si ricreano da soli)
cache/
dataengine/cache/
ricerca/**/cache/
ricerca/**/*_cache/
ricerca/**/*.pkl

# archivio locale e pacchetti di installazione
_archivio/
*.zip
*.log
"""


def used_names():
    """Nomi importati da app.py e dai moduli: un file a cui qualcuno fa riferimento non si sposta."""
    txt = ""
    for p in ["app.py"] + glob.glob("modules/*.py") + glob.glob("dataengine/*.py") + glob.glob("*.py"):
        if os.path.basename(p) != "pulisci_nexus.py":
            try:
                txt += open(p, encoding="utf-8", errors="ignore").read()
            except Exception:
                pass
    return txt


def tree_hash(path):
    h = hashlib.sha256()
    for dp, _, fs in sorted(os.walk(path)):
        for f in sorted(fs):
            if f.endswith(".pyc") or f == ".DS_Store":
                continue
            p = os.path.join(dp, f)
            h.update(os.path.relpath(p, path).encode()); h.update(open(p, "rb").read())
    return h.hexdigest()


def plan():
    src_txt = used_names()
    moves = []
    add = lambda s, d, why: moves.append((s, os.path.join(ARC, d, os.path.basename(s)), why))
    for z in sorted(glob.glob("*.zip")):
        add(z, "pacchetti_installati", "pacchetto già installato")
    for f in sorted(glob.glob("app.py.*")):
        add(f, "backup", "vecchia copia di app.py")
    for d in ("aggiornamento_report", "aggiornamento_report-2"):
        if os.path.isdir(d):
            add(d, "pacchetti_installati", "aggiornamento già installato")
    for f in ("installa_flow.py", "installa_portafoglio.py", "patch_pf.py"):
        if os.path.exists(f):
            add(f, "script_una_tantum", "installatore già usato")
    for f in ("portfolio_report.py", "report_pro.py"):
        m = f[:-3]
        if os.path.exists(f) and os.path.exists(os.path.join("modules", f)):
            direct = re.search(rf"^\s*(from|import)\s+{m}\b", src_txt, re.M)
            if not direct:
                add(f, "doppioni", "copia di modules/" + f + " non usata")
    for d in ("nxf_verifica", "nxflow2", "nxflow3"):
        if os.path.isdir(d):
            twin = os.path.join("ricerca", d)
            same = os.path.isdir(twin) and all(
                os.path.exists(os.path.join(twin, f)) and open(os.path.join(d, f), "rb").read() == open(os.path.join(twin, f), "rb").read()
                for f in os.listdir(d) if not f.startswith("."))
            add(d, "doppioni", "uguale a ricerca/" + d if same else "vecchia copia, la versione buona è in ricerca/")
    if os.path.isdir("ricerca/nxflow2_old"):
        moves.append(("ricerca/nxflow2_old", os.path.join(ARC, "ricerca_vecchia", "nxflow2_old"), "prima versione della ricerca"))
    if os.path.isdir("ricerca/nxf_verifica") and os.path.isdir("ricerca/nxflow2"):
        moves.append(("ricerca/nxf_verifica", os.path.join(ARC, "ricerca_vecchia", "nxf_verifica"), "script copiati anche in ricerca/nxflow2"))
    return moves


def junk():
    out = []
    for dp, dns, fs in os.walk("."):
        if dp.startswith("./venv") or dp.startswith("./" + ARC):
            dns[:] = []; continue
        out += [os.path.join(dp, d) for d in dns if d == "__pycache__"]
        out += [os.path.join(dp, f) for f in fs if f == ".DS_Store"]
    return out


def undo():
    logs = sorted(glob.glob(LOG_GLOB))
    if not logs:
        print("Nessuna pulizia da annullare."); return
    L = json.load(open(logs[-1]))
    for s, d in reversed(L["moves"]):
        if os.path.exists(d) and not os.path.exists(s):
            os.makedirs(os.path.dirname(s) or ".", exist_ok=True)
            shutil.move(d, s); print("ripristinato", s)
    if L.get("gitignore_prima") is not None:
        open(".gitignore", "w").write(L["gitignore_prima"])
    os.rename(logs[-1], logs[-1] + ".annullata")
    print("Fatto: tutto com'era.")


def main():
    if "--annulla" in sys.argv:
        return undo()
    go = "--esegui" in sys.argv
    moves = plan()
    print(("ESEGUO" if go else "ANTEPRIMA (nessuna modifica)") + f" · {len(moves)} spostamenti in {ARC}/\n")
    for s, d, why in moves:
        print(f"  {s:42s} → {os.path.dirname(d):38s} {why}")
    loose = [f for f in os.listdir(".") if os.path.isfile(f) and f not in KEEP_ROOT and not f.startswith(".")
             and f not in {m[0] for m in moves}]
    if loose:
        print("\nFile rimasti nella cartella principale che non riconosco (non li tocco):", ", ".join(sorted(loose)))
    print(f"\n  .gitignore aggiornato: esclude settings.py, data/, cache, venv, archivio e zip")
    print(f"  {len(junk())} file di sistema (__pycache__, .DS_Store) da cancellare")
    if not go:
        print("\nSe va bene:  python3 pulisci_nexus.py --esegui"); return
    done = []
    for s, d, _ in moves:
        if not os.path.exists(s):
            continue
        if os.path.exists(d):
            d = d + "_" + datetime.now().strftime("%H%M%S")
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.move(s, d); done.append((s, d))
    for j in junk():
        shutil.rmtree(j, ignore_errors=True) if os.path.isdir(j) else os.remove(j)
    before = open(".gitignore").read() if os.path.exists(".gitignore") else None
    extra = ""
    if before:
        mine = set(GITIGNORE.splitlines())
        extra = "\n".join(l for l in before.splitlines() if l.strip() and not l.startswith("#") and l not in mine)
    open(".gitignore", "w").write(GITIGNORE + ("\n# righe che c'erano già\n" + extra + "\n" if extra else ""))
    os.makedirs(ARC, exist_ok=True)
    json.dump({"quando": datetime.now().isoformat(), "moves": done, "gitignore_prima": before},
              open(os.path.join(ARC, f"pulizia_{datetime.now():%Y%m%d_%H%M%S}.json"), "w"), indent=1)
    print(f"\nFatto: {len(done)} spostati. Prova l'app con  streamlit run app.py ; se qualcosa non va:  python3 pulisci_nexus.py --annulla")


if __name__ == "__main__":
    main()
