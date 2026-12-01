"""
NX PULSE — dati: candele a 1 minuto del Nasdaq 100 CFD (Dukascopy, gratis), BID e ASK → spread vero
====================================================================================================
Scarica dal datafeed pubblico di Dukascopy lo strumento USATECHIDXUSD (USA 100, lo stesso sottostante del NAS100
Pepperstone) dal 2019 a ieri, minuto per minuto, prezzi BID e ASK.
· va piano (Dukascopy blocca chi chiede troppo in fretta) e salva OGNI GIORNO appena scaricato in
  svolta_cache/duka/ → se si interrompe o qualche file non arriva, rilancialo: riprende da dove era rimasto.
· alla fine unisce tutto in svolta_cache/nas100_m1.pkl (quello che usa nxday_lab.py).
Uso:  python3 nxday_dati.py            (dal 2019)
      python3 nxday_dati.py 2016       (da un altro anno)
"""

import datetime as dt
import glob
import lzma
import os
import pickle
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

SYM = "USATECHIDXUSD"
URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y:04d}/{m:02d}/{d:02d}/{side}_candles_min_1.bi5"
CACHE = "svolta_cache"
DAYDIR = os.path.join(CACHE, "duka")
OUT = os.path.join(CACHE, "nas100_m1.pkl")
REC = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
THREADS = 3

_session = requests.Session()
_session.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)", "Accept": "*/*"})


def parse(raw, day):
    if not raw:
        return pd.DataFrame()
    try:
        data = lzma.decompress(raw)
    except lzma.LZMAError:
        return None
    n = len(data) // REC.itemsize
    if n == 0:
        return pd.DataFrame()
    a = np.frombuffer(data[: n * REC.itemsize], dtype=REC)
    idx = pd.to_datetime(day) + pd.to_timedelta(a["t"].astype(np.int64), unit="s")
    return pd.DataFrame({"o": a["o"].astype(float), "h": a["h"].astype(float), "l": a["l"].astype(float),
                         "c": a["c"].astype(float), "v": a["v"].astype(float)}, index=idx.tz_localize("UTC"))


def path_of(day, side):
    return os.path.join(DAYDIR, side, f"{day:%Y-%m-%d}.pkl")


def fetch(args):
    day, side = args
    p = path_of(day, side)
    if os.path.exists(p):
        return "già", None
    url = URL.format(sym=SYM, y=day.year, m=day.month - 1, d=day.day, side=side)   # mese da 0 a 11
    last = None
    for attempt in range(7):
        try:
            r = _session.get(url, timeout=40)
            last = r.status_code
            if r.status_code == 404:
                df = pd.DataFrame()
            elif r.status_code == 200:
                df = parse(r.content, day)
                if df is None:
                    last = "file rovinato"
                    time.sleep(2 ** attempt)
                    continue
            else:
                time.sleep(min(60, 2 ** attempt * 2))        # 429/503 = troppe richieste: aspetta e riprova
                continue
            with open(p, "wb") as fh:
                pickle.dump(df, fh)
            time.sleep(0.15)
            return "ok", None
        except requests.RequestException as e:
            last = type(e).__name__
            time.sleep(min(60, 2 ** attempt * 2))
    return "errore", str(last)


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 2019
    for side in ("BID", "ASK"):
        os.makedirs(os.path.join(DAYDIR, side), exist_ok=True)
    first = dt.date(start, 1, 1)
    last = dt.date.today() - dt.timedelta(days=1)
    days = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    days = [d for d in days if d.weekday() != 5]
    jobs = [(d, s) for d in days for s in ("BID", "ASK") if not os.path.exists(path_of(d, s))]
    print(f"{len(days)} giorni dal {first} al {last} · file da scaricare: {len(jobs)} (gli altri sono già salvati)")
    if jobs:
        print("Vado piano apposta per non farmi bloccare: può volerci 30-60 minuti la prima volta. Puoi interrompere "
              "(ctrl+C) e rilanciare quando vuoi: riparte da dove era.")
    errs = Counter()
    t0 = time.time()
    with ThreadPoolExecutor(THREADS) as ex:
        for k, (st, why) in enumerate(ex.map(fetch, jobs), 1):
            if st == "errore":
                errs[why] += 1
            if k % 50 == 0 or k == len(jobs):
                el = time.time() - t0
                eta = el / k * (len(jobs) - k) / 60
                print(f"  {k}/{len(jobs)} · errori {sum(errs.values())} · mancano ~{eta:.0f} min    ", end="\r")
    print()
    if errs:
        print(f"  {sum(errs.values())} file non scaricati (motivi: {dict(errs)}) → rilancia lo script per riprovare solo quelli")

    # unione
    parts = {}
    for side in ("BID", "ASK"):
        fs = sorted(glob.glob(os.path.join(DAYDIR, side, "*.pkl")))
        frames = []
        for f in fs:
            with open(f, "rb") as fh:
                x = pickle.load(fh)
            if len(x):
                frames.append(x)
        if not frames:
            raise SystemExit("Nessun dato salvato: Dukascopy non risponde. Mandami il messaggio di errore qui sopra.")
        s = pd.concat(frames).sort_index()
        parts[side] = s[~s.index.duplicated()]
    bid, ask = parts["BID"], parts["ASK"]
    med = np.nanmedian(bid["c"].values)
    scale = next((10 ** k for k in range(0, 7) if 3000 <= med / 10 ** k <= 60000), 1000)
    df = pd.DataFrame({
        "bo": bid["o"] / scale, "bh": bid["h"] / scale, "bl": bid["l"] / scale, "bc": bid["c"] / scale,
        "ao": ask["o"] / scale, "ah": ask["h"] / scale, "al": ask["l"] / scale, "ac": ask["c"] / scale,
        "v": bid["v"],
    }).dropna()
    df = df[(df["bh"] >= df["bl"]) & (df["ah"] >= df["al"])]
    with open(OUT, "wb") as fh:
        pickle.dump(df, fh)
    ny = df.index.tz_convert("America/New_York")
    sp = df["ac"] - df["bc"]
    ndays = pd.Index(ny.normalize()).nunique()
    print(f"Salvato {OUT}: {len(df):,} minuti · {ndays} giorni · dal {df.index[0]:%Y-%m-%d} al {df.index[-1]:%Y-%m-%d} · "
          f"prezzo ultimo {df['bc'].iloc[-1]:,.1f} · spread mediano sessione USA {sp[(ny.hour >= 10) & (ny.hour < 16)].median():.2f} punti")
    if ndays < 0.8 * len(days):
        print("  ATTENZIONE: mancano ancora molti giorni → rilancia  python3 nxday_dati.py  prima di usare nxday_lab.py")
    if df["v"].abs().sum() == 0:
        print("  nota: volume assente in questi dati → i filtri di volume verranno saltati")


if __name__ == "__main__":
    main()
