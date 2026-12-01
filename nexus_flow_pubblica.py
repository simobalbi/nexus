"""NEXUS Flow · registro pubblico verificabile.
Ogni sera i segnali del giorno vengono scritti in un file, se ne calcola l'impronta SHA-256 e la si lega a quella
del giorno prima (catena): cambiare anche una cifra di un giorno passato rompe tutte le impronte successive.
Il tutto viene pubblicato su un repository GitHub pubblico: l'ora del push la certifica GitHub, non tu.
Il token di GitHub sta solo nel Portachiavi del Mac (servizio 'nexus-flow-registro'), mai in un file.

Uso:  python3 nexus_flow_pubblica.py           pubblica i giorni del registro non ancora pubblicati
      python3 nexus_flow_pubblica.py --verifica  ricontrolla tutta la catena in locale
"""
import csv, hashlib, io, json, os, subprocess, sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
REG = os.path.join(ROOT, "data", "nexus_flow_registro.csv")
CONF = os.path.join(ROOT, "data", "registro_pubblico.json")      # solo owner/repo/cartella, nessun segreto
KEYCHAIN = "nexus-flow-registro"
COLS = ["data", "ticker", "segnale", "prezzo", "paura", "punteggio", "oscillazioni", "score"]
GENESI = "0" * 64


def conf():
    try:
        return json.load(open(CONF))
    except Exception:
        return None


def token():
    try:
        r = subprocess.run(["security", "find-generic-password", "-s", KEYCHAIN, "-w"], capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return r.stdout.strip() or None


def _fmt(col, v):
    if v is None or v == "" or (isinstance(v, float) and v != v):
        return ""
    if col == "prezzo":
        return f"{float(v):.4f}"
    if col == "oscillazioni":
        return f"{float(v):.2f}"
    if col in ("paura", "punteggio"):
        return str(int(float(v)))
    if col == "score":
        return f"{float(v):.0f}"
    return str(v)


def day_file(rows):
    """Formato canonico: colonne fisse, righe ordinate, a capo Unix. Lo stesso contenuto dà sempre la stessa impronta."""
    rows = sorted(rows, key=lambda r: (r["ticker"], r["segnale"]))
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(COLS)
    for r in rows:
        w.writerow([_fmt(c, r.get(c)) for c in COLS])
    return out.getvalue().encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def chain_next(prev, day, file_sha):
    return sha(f"{prev}|{day}|{file_sha}".encode())


def read_chain(repo):
    p = os.path.join(repo, "catena.csv")
    if not os.path.exists(p):
        return []
    return list(csv.DictReader(open(p, newline="")))


def verify(repo):
    """Ricalcola ogni impronta dai file e la catena dall'inizio. Ritorna (ok, messaggi)."""
    prev, bad = GENESI, []
    ch = read_chain(repo)
    for r in ch:
        p = os.path.join(repo, "segnali", r["data"][:4], f"{r['data']}.csv")
        if not os.path.exists(p):
            bad.append(f"{r['data']}: file mancante"); continue
        fs = sha(open(p, "rb").read())
        if fs != r["sha256_file"]:
            bad.append(f"{r['data']}: il file è stato modificato")
        c = chain_next(prev, r["data"], r["sha256_file"])
        if c != r["sha256_catena"]:
            bad.append(f"{r['data']}: catena rotta")
        prev = r["sha256_catena"]
    return not bad, (bad or [f"Catena integra: {len(ch)} giorni verificati."])


def _git(repo, *a, check=True):
    return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True, check=check)


def publish(quiet=False):
    """Aggiunge alla catena i giorni del registro non ancora pubblicati, poi commit e push. Non riscrive mai un giorno già pubblicato."""
    c = conf()
    if not c:
        if not quiet:
            print("Registro pubblico non configurato: lancia  python3 installa_registro.py")
        return 0
    repo = os.path.expanduser(c["cartella"])
    if not os.path.exists(REG):
        return 0
    rows = list(csv.DictReader(open(REG, newline="")))
    by_day = {}
    for r in rows:
        by_day.setdefault(r["data"], []).append(r)
    ch = read_chain(repo)
    done = {r["data"] for r in ch}
    last = ch[-1]["data"] if ch else ""
    prev = ch[-1]["sha256_catena"] if ch else GENESI
    # solo giorni successivi all'ultimo pubblicato: la catena va solo avanti
    todo = sorted(d for d in by_day if d not in done and d > last)
    if not todo:
        if os.path.exists(os.path.join(repo, ".git")):
            push(repo, c)                       # recupera eventuali push falliti nei giorni precedenti
        if not quiet:
            print("Registro pubblico: niente di nuovo.")
        return 0
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    new_lines = []
    for d in todo:
        b = day_file(by_day[d])
        os.makedirs(os.path.join(repo, "segnali", d[:4]), exist_ok=True)
        open(os.path.join(repo, "segnali", d[:4], f"{d}.csv"), "wb").write(b)
        fs = sha(b)
        prev = chain_next(prev, d, fs)
        new_lines.append(dict(data=d, n_segnali=len(by_day[d]), sha256_file=fs, sha256_catena=prev, pubblicato_utc=now))
    p = os.path.join(repo, "catena.csv")
    head = not os.path.exists(p)
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["data", "n_segnali", "sha256_file", "sha256_catena", "pubblicato_utc"], lineterminator="\n")
        if head:
            w.writeheader()
        w.writerows(new_lines)
    ok, msg = verify(repo)
    if not ok:
        print("Catena NON valida, non pubblico:", "; ".join(msg)); return 0
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", f"Segnali {todo[0]}" + (f" → {todo[-1]}" if len(todo) > 1 else "") + f" · catena {prev[:12]}")
    push(repo, c)
    print(f"Registro pubblico: +{len(todo)} giorni, ultima impronta {prev[:16]}…")
    return len(todo)


def push(repo, c):
    tok = token()
    if not tok:
        print("Token non trovato nel Portachiavi: commit fatto in locale, push al prossimo giro."); return False
    url = f"https://x-access-token:{tok}@github.com/{c['owner']}/{c['repo']}.git"
    r = subprocess.run(["git", "-C", repo, "push", url, "HEAD:main"], capture_output=True, text=True)
    if r.returncode != 0:
        print("Push non riuscito:", (r.stderr or r.stdout).replace(tok, "***")[-300:]); return False
    return True


if __name__ == "__main__":
    if "--verifica" in sys.argv:
        c = conf()
        if not c:
            print("Non configurato."); sys.exit(1)
        ok, msg = verify(os.path.expanduser(c["cartella"]))
        print("\n".join(msg)); sys.exit(0 if ok else 1)
    publish()
