"""
Scarica i DATI NUOVI per la fase 5 (una volta sola, ~400 MB scaricati, ~15-25 minuti):
  · acquisti degli insider (SEC, moduli 4, dal 2006): chi, quando è stato RESO PUBBLICO, quanto
  · struttura della paura: VIX a 3 mesi (^VIX3M), SKEW (^SKEW) da Yahoo
  · stress del credito: spread Baa-Treasury 10 anni (BAA10Y) e alto rendimento (BAMLH0A0HYM2) dalla FRED
Salva tutto in ricerca/nxflow2/cache/extra.pkl. Se si interrompe, rilancialo: riprende da dove era.
"""
import os, io, sys, time, zipfile, pickle, urllib.request
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache"); os.makedirs(os.path.join(CACHE, "sec"), exist_ok=True)
print("La SEC chiede un contatto nell'intestazione delle richieste (regola loro, non viene usato per altro).")
UA = input("Scrivi un nome e una email (es. Mario Rossi mario@email.it): ").strip() or "NEXUS Flow research"


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1:
                print(f"   ✘ {url.split('/')[-1]}: {e}")
                return None
            time.sleep(3 * (k + 1))


def col(df, *names):
    up = {c.upper(): c for c in df.columns}
    for n in names:
        if n in up:
            return up[n]
    return None


def sec_quarter(y, q):
    out = os.path.join(CACHE, "sec", f"{y}q{q}.pkl")
    if os.path.exists(out):
        return pd.read_pickle(out)
    raw = None
    for host in ("https://www.sec.gov", "https://dcm.sec.gov"):
        raw = get(f"{host}/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip")
        if raw:
            break
    if not raw:
        return None
    z = zipfile.ZipFile(io.BytesIO(raw))
    names = {n.upper().split("/")[-1]: n for n in z.namelist()}
    rd = lambda key: pd.read_csv(z.open(names[key]), sep="\t", dtype=str, low_memory=False, on_bad_lines="skip")
    sub, own, tr = rd("SUBMISSION.TSV"), rd("REPORTINGOWNER.TSV"), rd("NONDERIV_TRANS.TSV")
    tr = tr[tr[col(tr, "TRANS_CODE")] == "P"]
    a = col(tr, "TRANS_ACQUIRED_DISP_CD")
    if a:
        tr = tr[tr[a] == "A"]
    acc = col(tr, "ACCESSION_NUMBER")
    tr = tr[[acc, col(tr, "TRANS_DATE"), col(tr, "TRANS_SHARES"), col(tr, "TRANS_PRICEPERSHARE")]]
    tr.columns = ["acc", "trans_date", "shares", "price"]
    s = sub[[col(sub, "ACCESSION_NUMBER"), col(sub, "FILING_DATE"), col(sub, "ISSUERTRADINGSYMBOL")]]
    s.columns = ["acc", "filing_date", "sym"]
    o = own[[col(own, "ACCESSION_NUMBER"), col(own, "RPTOWNERCIK"), col(own, "RPTOWNER_RELATIONSHIP"), col(own, "RPTOWNER_TITLE")]]
    o.columns = ["acc", "owner", "rel", "title"]
    o = o.drop_duplicates("acc")
    df = tr.merge(s, on="acc").merge(o, on="acc", how="left")
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["value"] = df["shares"] * df["price"]
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce", format="mixed", dayfirst=True)
    df["sym"] = df["sym"].astype(str).str.upper().str.strip().str.replace(".", "-", regex=False)
    df = df[(df["value"] > 0) & df["filing_date"].notna()]
    df = df.groupby(["sym", "filing_date", "owner"], as_index=False).agg(value=("value", "sum"), rel=("rel", "first"), title=("title", "first"))
    df.to_pickle(out)
    return df


def main():
    now = pd.Timestamp.today()
    parts = []
    for y in range(2006, now.year + 1):
        for q in range(1, 5):
            if pd.Timestamp(y, 3 * q, 1) > now:
                break
            print(f"  SEC insider {y} T{q}…", end=" ", flush=True)
            try:
                d = sec_quarter(y, q)
            except Exception as e:
                print(f"errore ({e})", end=" "); d = None
            print("ok" if d is not None else "mancante")
            if d is not None:
                parts.append(d)
            time.sleep(0.3)
    ins = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    print(f"Acquisti insider raccolti: {len(ins):,}".replace(",", "."))
    mk = {}
    try:
        import yfinance as yf
        for t in ("^VIX3M", "^SKEW"):
            h = yf.Ticker(t).history(period="max", auto_adjust=False)
            if len(h):
                h.index = h.index.tz_localize(None)
                mk[t] = h["Close"]
                print(f"  {t}: dal {h.index[0].date()}")
    except Exception as e:
        print("  Yahoo:", e)
    for sid in ("BAA10Y", "BAMLH0A0HYM2"):
        raw = get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
        if raw:
            f = pd.read_csv(io.BytesIO(raw))
            f.columns = ["date", "v"]
            s = pd.Series(pd.to_numeric(f["v"], errors="coerce").values, index=pd.to_datetime(f["date"])).dropna()
            mk[sid] = s
            print(f"  FRED {sid}: dal {s.index[0].date()}")
    pickle.dump(dict(insider=ins, market=mk), open(os.path.join(CACHE, "extra.pkl"), "wb"))
    print("\nFatto. Ora lancia: python3 ricerca/nxflow2/nxflow_fase5.py")


if __name__ == "__main__":
    main()
