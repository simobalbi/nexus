"""Pubblica (o aggiorna) NEXUS su github.com/<utente>/NEXUS.
Prima: crea su GitHub il repository VUOTO 'NEXUS' (pubblico) e aggiungi quel repository ai permessi del token
che usi già per il registro (Contents: Read and write). Il token resta nel Portachiavi del Mac.
    python3 pubblica_github.py"""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
OWNER, REPO = "simobalbi", "NEXUS"
PRIVATI = ["config/settings.py", "data/", "venv/", "_archivio/", "ricerca/"]

def git(*a, check=True):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, check=check)

ign = open(os.path.join(ROOT, ".gitignore")).read() if os.path.exists(os.path.join(ROOT, ".gitignore")) else ""
mancano = [p for p in PRIVATI if p not in ign]
if mancano:
    open(os.path.join(ROOT, ".gitignore"), "a").write("\n" + "\n".join(mancano) + "\n")
if not os.path.exists(os.path.join(ROOT, ".git")):
    subprocess.run(["git", "init", "-q", "-b", "main", ROOT], check=True)
    git("config", "user.name", OWNER); git("config", "user.email", f"{OWNER}@users.noreply.github.com")
git("add", "-A")
tracciati = git("ls-files").stdout.split()
pericolo = [f for f in tracciati if f in ("config/settings.py",) or f.startswith(("data/", "venv/"))]
if pericolo:
    print("STOP: file privati nell'elenco da pubblicare:", pericolo); sys.exit(1)
print(f"{len(tracciati)} file da pubblicare (impostazioni, dati e ricerca esclusi).")
git("commit", "-q", "-m", "NEXUS: aggiornamento", check=False)
tok = subprocess.run(["security", "find-generic-password", "-s", "nexus-flow-registro", "-w"], capture_output=True, text=True).stdout.strip()
if not tok:
    print("Token non trovato nel Portachiavi."); sys.exit(1)
r = subprocess.run(["git", "-C", ROOT, "push", f"https://x-access-token:{tok}@github.com/{OWNER}/{REPO}.git", "HEAD:main", "--force-with-lease"],
                   capture_output=True, text=True)
print("Pubblicato: https://github.com/%s/%s" % (OWNER, REPO) if r.returncode == 0 else "Push non riuscito: " + (r.stderr or r.stdout).replace(tok, "***")[-300:])
