"""Verifica indipendente del registro NEXUS Flow. Nessuna dipendenza: basta Python 3.
    python3 verifica.py
Ricalcola l'impronta SHA-256 di ogni file giornaliero e la catena dall'inizio: se anche un solo valore di un giorno
passato fosse stato cambiato, l'impronta di quel giorno e di tutti quelli successivi non tornerebbe più."""
import csv, hashlib, os

here = os.path.dirname(os.path.abspath(__file__))
prev, bad, n = "0" * 64, [], 0
for r in csv.DictReader(open(os.path.join(here, "catena.csv"), newline="")):
    n += 1
    p = os.path.join(here, "segnali", r["data"][:4], r["data"] + ".csv")
    fs = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    if fs != r["sha256_file"]:
        bad.append(f"{r['data']}: il file non corrisponde all'impronta pubblicata")
    if hashlib.sha256(f"{prev}|{r['data']}|{r['sha256_file']}".encode()).hexdigest() != r["sha256_catena"]:
        bad.append(f"{r['data']}: catena rotta")
    prev = r["sha256_catena"]
print("\n".join(bad) if bad else f"OK · {n} giorni, catena integra · ultima impronta {prev}")
