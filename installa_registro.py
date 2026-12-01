"""Collega NEXUS Flow al registro pubblico su GitHub (una volta sola).
Prima crea su github.com un repository PUBBLICO e VUOTO (es. nexus-flow-registro) e un token "fine-grained"
con accesso solo a quel repository e permesso Contents: Read and write.
    python3 installa_registro.py
Il token viene salvato nel Portachiavi del Mac, non in un file. Per toglierlo: python3 installa_registro.py --togli"""
import getpass, json, os, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import nexus_flow_pubblica as P

if "--togli" in sys.argv:
    subprocess.run(["security", "delete-generic-password", "-s", P.KEYCHAIN], capture_output=True)
    if os.path.exists(P.CONF):
        os.remove(P.CONF)
    print("Token rimosso dal Portachiavi e configurazione cancellata. La cartella locale del registro resta dov'è.")
    sys.exit()

if shutil.which("git") is None:
    print("Serve git: lancia  xcode-select --install  e riprova."); sys.exit(1)

owner = input("Nome utente GitHub [simobalbi]: ").strip() or "simobalbi"
repo = input("Nome del repository [nexus-flow-registro]: ").strip() or "nexus-flow-registro"
tok = getpass.getpass("Token GitHub (non si vede mentre lo incolli): ").strip()
if not tok:
    print("Nessun token, mi fermo."); sys.exit(1)
subprocess.run(["security", "add-generic-password", "-U", "-s", P.KEYCHAIN, "-a", owner, "-w", tok], check=True)

folder = os.path.expanduser(f"~/{repo}")
os.makedirs(folder, exist_ok=True)
tpl = os.path.join(ROOT, "registro_template")
for f in ("README.md", "verifica.py"):
    txt = open(os.path.join(tpl, f)).read().replace("OWNER/REPO", f"{owner}/{repo}")
    if not os.path.exists(os.path.join(folder, f)):
        open(os.path.join(folder, f), "w").write(txt)
open(os.path.join(folder, ".gitattributes"), "w").write("*.csv -text\n")   # le impronte dipendono dai byte esatti
if not os.path.exists(os.path.join(folder, ".git")):
    subprocess.run(["git", "init", "-q", "-b", "main", folder], check=True)
P._git(folder, "config", "user.name", owner)
P._git(folder, "config", "user.email", f"{owner}@users.noreply.github.com")   # indirizzo anonimo di GitHub
os.makedirs(os.path.dirname(P.CONF), exist_ok=True)
json.dump({"owner": owner, "repo": repo, "cartella": f"~/{repo}"}, open(P.CONF, "w"), indent=1)
P._git(folder, "add", "-A")
P._git(folder, "commit", "-q", "-m", "Registro NEXUS Flow: struttura e verifica", check=False)
n = P.publish()
if n == 0:
    P.push(folder, P.conf())
ok, msg = P.verify(folder)
print("\n".join(msg))
print(f"\nFatto. Da stasera l'avviso delle 22:45 pubblica da solo. Pagina: https://github.com/{owner}/{repo}")
