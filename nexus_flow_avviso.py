"""NEXUS Flow · avviso serale sul Mac.
Controlla il termometro della paura e lo scanner S&P 500 dopo la chiusura americana e manda una notifica quando:
  · la paura di mercato arriva a 3 o più (una volta per livello, finché non scende),
  · un titolo sano entra nel cuore della zona (50-80%) o più in basso per la prima volta.
Uso:  python3 nexus_flow_avviso.py          (controllo normale)
      python3 nexus_flow_avviso.py --prova  (manda solo una notifica di prova)
"""
import json, os, subprocess, sys, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
STATE = os.path.join(ROOT, "data", "nexus_flow_avviso_stato.json")


def notify(title, msg):
    msg = msg.replace('"', "'")
    try:
        subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "{title}" sound name "Glass"'], check=False)
    except FileNotFoundError:
        pass
    print(f"[{datetime.now():%d/%m %H:%M}] {title}: {msg}")


REG = os.path.join(ROOT, "data", "nexus_flow_registro.csv")


def log_signals(NF, px, states, M, pd):
    import numpy as np
    day = M.dropna(subset=["vix5"]).index[-1]
    mp = int(M.loc[day, "paura"])
    rows = []
    for t, S in states.items():
        if S.index[-1] != day:
            continue
        s = S.iloc[-1]
        if not bool(s["sano"]):
            continue
        F = NF.flow_signals(px[t], M)
        f = F.iloc[-1]
        sc = mp + int(s["stoc"] <= NF.TH["stoc"]) + int(s["dmin20"] <= NF.TH["dmin20"])
        sig = []
        if bool(s["cross"]):
            sig.append("trigger")
        if bool(f.get("forte", False)):
            sig.append("forte")
        if bool(f.get("incerto", False)):
            sig.append("incerto")
        if s["dd"] <= -1 and sc >= 3:
            sig.append("paura3")
        for g in sig:
            rows.append(dict(data=f"{day:%Y-%m-%d}", ticker=t, segnale=g, prezzo=round(float(s["c"]), 4), paura=mp, punteggio=sc, oscillazioni=round(float(s["dd"]), 2)))
    if not rows:
        return
    new = pd.DataFrame(rows)
    old = pd.read_csv(REG) if os.path.exists(REG) else pd.DataFrame(columns=list(new.columns) + ["score"])
    # paura3: una volta per titolo ogni 30 giorni
    if len(old):
        recent = old[(old["segnale"] == "paura3") & (pd.to_datetime(old["data"]) >= day - pd.Timedelta(days=30))]["ticker"].unique()
        new = new[~((new["segnale"] == "paura3") & new["ticker"].isin(recent))]
    key = lambda d: d["data"].astype(str) + d["ticker"] + d["segnale"]
    if len(old):
        new = new[~key(new).isin(set(key(old)))]
    if new.empty:
        return
    scs = NF.nexus_scores(sorted(new["ticker"].unique()))
    new["score"] = new["ticker"].map(scs)
    pd.concat([old, new], ignore_index=True).to_csv(REG, index=False)
    print(f"Registro: +{len(new)} segnali")


def main():
    if "--prova" in sys.argv:
        notify("NEXUS Flow", "Prova riuscita: gli avvisi serali funzionano.")
        return
    import logging
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    import pandas as pd
    import modules.nexus_flow as NF
    uni = NF._universe()
    px = NF._download(tuple(uni + ["^GSPC", "^VIX", "^VIX3M"]))
    if "^GSPC" not in px or "^VIX" not in px:
        print("Dati di mercato non disponibili, riprovo domani."); return
    states = {t: NF.stock_state(d) for t, d in px.items() if not t.startswith("^")}
    above = pd.concat({t: (S["c"] > S["c"].rolling(50).mean()).where(S["c"].rolling(50).mean().notna()) for t, S in states.items()}, axis=1)
    breadth = above.mean(axis=1).where(above.notna().sum(axis=1) >= 20)
    M = NF.market_state(px["^GSPC"], px["^VIX"]["Close"], px["^VIX3M"]["Close"] if "^VIX3M" in px else None, breadth)
    m = M.dropna(subset=["vix5"]).iloc[-1]
    mp = int(m["paura"])
    deep = {}
    for t, S in states.items():
        s = S.iloc[-1]
        if bool(s["sano"]) and s["dd"] <= -1 and not pd.isna(s["trig_c"]):
            b = NF.zone_band(s["c"], NF.zone_levels(s["trig_c"], s["trig_sm"]))
            if b >= 2:
                deep[t] = b
    try:
        st = json.load(open(STATE))
    except Exception:
        st = {"paura": 0, "zona": []}
    msgs = []
    if mp >= 3 and mp > st.get("paura", 0):
        msgs.append(f"Paura di mercato {mp}/5: momento storicamente favorevole per i titoli sani in ritracciamento.")
    new = sorted(set(deep) - set(st.get("zona", [])))
    if new:
        msgs.append(f"Nel cuore della zona: {', '.join(new[:8])}" + (f" e altri {len(new) - 8}" if len(new) > 8 else ""))
    # registro per la prova in avanti (score NEXUS di quel giorno: niente senno di poi)
    try:
        log_signals(NF, px, states, M, pd)
    except Exception as e:
        print("Registro non aggiornato:", e)
    try:                                         # registro pubblico verificabile su GitHub (se configurato)
        from nexus_flow_pubblica import publish
        publish(quiet=True)
    except Exception as e:
        print("Registro pubblico non aggiornato:", e)
    if datetime.now().weekday() == 4:          # venerdì sera: nota settimanale
        try:
            from modules.nexus_flow_nota import build_note
            pth = build_note()
            msgs.append(f"Nota settimanale pronta: data/note/{os.path.basename(pth)}")
        except Exception as e:
            print("Nota settimanale non creata:", e)
    for x in msgs:
        notify("NEXUS Flow", x)
    if not msgs:
        print(f"[{datetime.now():%d/%m %H:%M}] Nessuna novità (paura {mp}/5, {len(deep)} titoli nel cuore della zona).")
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump({"paura": mp if mp >= 3 else 0, "zona": sorted(deep), "ultimo": f"{m.name:%Y-%m-%d}"}, open(STATE, "w"))


if __name__ == "__main__":
    main()
