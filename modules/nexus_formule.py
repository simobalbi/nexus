"""NEXUS · testi delle carte formula. Ogni carta: formula davanti, dietro la spiegazione con lo stesso schema:
in una frase → i simboli uno per uno → come si legge → oggi, con i numeri veri → come usarla → limiti."""
from modules.nexus_formula import formula_card


def _n(x, d=2):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def card_zona(t, s, Z, tf="D"):
    """Sotto il grafico del titolo: calo misurato in oscillazioni e zona calibrata del minimo."""
    sm = float(s["sm"]) if s["sm"] == s["sm"] else float("nan")
    oggi = ""
    if Z:
        c0 = float(s["trig_c"])
        oggi = (f"**Oggi su {t}.** Il segnale è scattato a **{_n(c0)}**. Da lì: in 1 caso su 5 il minimo vero è rimasto sopra **{_n(Z[20])}**, "
                f"in metà dei casi sopra **{_n(Z[50])}**, in 4 casi su 5 sopra **{_n(Z[80])}** e in 9 su 10 sopra **{_n(Z[90])}**. "
                f"Il prezzo di adesso è **{_n(float(s['c']))}**, cioè **{_n(float(s['dd']))}** oscillazioni sotto il massimo dei 3 mesi.\n\n")
    else:
        oggi = (f"**Oggi su {t}.** Il titolo è {_n(float(s['dd']))} oscillazioni sotto il massimo dei 3 mesi: sopra −1 non c'è ritracciamento, "
                f"quindi la zona non si disegna.\n\n")
    testo = (
        "**In una frase.** Invece di dire \"è sceso del 20%\", misuriamo il calo in **oscillazioni**: quante volte il titolo è sceso rispetto a quanto si muove "
        "di solito in un mese. Un 20% su un titolo tranquillo è un terremoto, su un titolo nervoso è normale: le oscillazioni li rendono confrontabili.\n\n"
        "**I simboli.** $P_t$ è il prezzo di oggi, $P_{\\max}$ il massimo degli ultimi 3 mesi. $\\sigma_d$ è quanto si muove il titolo in un giorno tipico "
        "(deviazione standard dei rendimenti degli ultimi 2 anni) e $\\sqrt{k}$, con $k=21$ giorni di borsa, la trasforma in oscillazione di un mese: $\\sigma_m$. "
        "$d_t$ è quindi il calo dal massimo diviso l'oscillazione mensile. Il ritracciamento comincia quando $d_t$ scende sotto $-1$: il prezzo di quel giorno è $C_0$.\n\n"
        "**La zona.** $Z_q=C_0\\,e^{-z_q\\sigma_m}$ dice dove si è fermato il minimo vero, storicamente, dopo il segnale. "
        "I numeri $z_q$ vengono dallo studio su migliaia di ritracciamenti di titoli sani: $z_{50}=0.95$ vuol dire che metà delle volte il minimo è arrivato entro "
        "meno di un'oscillazione sotto $C_0$. È stata verificata su anni mai usati per costruirla.\n\n"
        "**Come si legge.** Le fasce blu sono le quattro soglie: più è scura la fascia in cui sta il prezzo, più il calo è già avanzato rispetto alla storia.\n\n"
        + oggi +
        "**Come usarla.** Non dice quando comprare: dice quanto può ancora fare male. Serve a decidere quanto mettere subito e quanto tenere per un eventuale "
        "calo ulteriore. Sotto la fascia del 90% il titolo sta facendo qualcosa di raro: va ricontrollato il motivo.\n\n"
        "**Limiti.** Vale solo per i titoli sani (media lunga in salita, 12 mesi positivi). Non vede le notizie: un crollo da trimestrale può sfondare tutte le fasce.")
    formula_card(r"d_t=\frac{\ln(P_t\,/\,P_{\max})}{\sigma_d\sqrt{k}}\qquad Z_q=C_0\,e^{-z_q\,\sigma_m}",
                 f"$z_{{20}}=0.26$,  $z_{{50}}=0.95$,  $z_{{80}}=2.79$,  $z_{{90}}=3.82$  ·  $\\sigma_m$ oggi {_n(sm * 100, 1)}%",
                 testo, f"Calo in oscillazioni e zona del minimo · {t}", height=150, size=18)


def card_paura(m, TH):
    on = [n for n, f in (("VIX in salita veloce", m.f1), ("VIX sopra la sua media", m.f2), ("S&P in calo in 5 giorni", m.f3),
                         ("VIX rovesciato", m.f4), ("pochi titoli sopra la media", m.f5)) if f]
    oggi = (f"**Oggi.** Punteggio **{int(m.paura)}/5**" + (f": accese {', '.join(on)}." if on else ": nessuna condizione accesa, mercato calmo."))
    testo = (
        "**In una frase.** È un contatore della paura: cinque domande sì/no sul mercato americano, ogni sì vale un punto.\n\n"
        "**I simboli.** $\\mathbf{1}[\\,\\cdot\\,]$ vale 1 se la condizione è vera e 0 se è falsa; la somma va da 0 a 5. Le cinque condizioni:\n\n"
        f"$f_1$ il VIX (l'indice della paura: quanto costano le assicurazioni sull'S&P 500) è salito di almeno il {TH['vix5']:.0%} in 5 giorni.\n\n"
        f"$f_2$ il VIX è almeno il {TH['vixma']:.0%} sopra la sua media di 20 giorni.\n\n"
        f"$f_3$ l'S&P 500 ha perso almeno il {abs(TH['spx5']):.1%} in 5 giorni.\n\n"
        "$f_4$ il VIX a un mese è più alto di quello a tre mesi: normalmente il futuro è più incerto del presente, quando si rovescia vuol dire che la paura è adesso.\n\n"
        f"$f_5$ meno del {TH['ampiezza']:.0%} dei titoli è sopra la sua media di 50 giorni: scendono quasi tutti insieme.\n\n"
        "Le soglie non sono scelte a occhio: sono quelle che nello studio separavano meglio i giorni di panico dagli altri.\n\n"
        "**Come si legge.** Le fasce verticali sono i giorni con punteggio 2 o più: più sono intense, più era alta la paura. La linea è l'S&P 500.\n\n"
        + oggi + "\n\n"
        "**Come usarla.** Con 3 o più il mercato è in vendita forzata: storicamente sono stati momenti in cui comprare titoli sani ha reso di più nei mesi dopo, "
        "ma è il premio del mercato intero, non del singolo titolo, e arriva insieme a più rischio.\n\n"
        "**Limiti.** Non prevede il fondo: la paura può restare alta per settimane e il mercato scendere ancora.")
    formula_card(r"\mathrm{Paura}_t=\sum_{i=1}^{5}\mathbf{1}\left[f_i(t)\right]",
                 f"$f_1$: VIX +{TH['vix5']:.0%} in 5 g  ·  $f_2$: VIX +{TH['vixma']:.0%} sulla media  ·  $f_3$: S&P {TH['spx5']:.1%}  ·  $f_4$: VIX > VIX3M  ·  $f_5$: ampiezza ≤ {TH['ampiezza']:.0%}",
                 testo, "Termometro della paura", height=140, size=19)


def card_termometro(T, feats_it):
    testo = (
        "**In una frase.** È una stima della probabilità che l'S&P 500, nei prossimi 6 mesi, scenda almeno del 10% sotto il prezzo di oggi.\n\n"
        "**I simboli.** $x_t$ sono gli ingredienti misurati oggi (" + ", ".join(feats_it) + "). Ogni ingrediente ha un peso $\\beta$: "
        "positivo se storicamente, quando era alto, i cali profondi sono arrivati più spesso. $\\beta_0$ è il livello di partenza. "
        "La formula (regressione logistica) trasforma la somma pesata in un numero tra 0 e 1, cioè una probabilità.\n\n"
        "**Senza imbrogli.** Per ogni anno dal 2000 il modello è stato allenato solo sugli anni prima, lasciando 6 mesi di distacco: la curva che vedi è "
        "quella che avresti avuto davvero in tempo reale, non ricostruita col senno di poi.\n\n"
        "**Come si legge.** La linea blu è la probabilità stimata giorno per giorno; le fasce arancio sono i periodi in cui il calo è arrivato davvero. "
        "L'AUC dice quanto il modello distingue i periodi rischiosi da quelli tranquilli: 0,5 è come tirare una moneta, 1 è perfetto. "
        "Il Brier dice di quanto la stima batte il dire sempre la media.\n\n"
        f"**Oggi.** Probabilità **{T['p_today']:.0%}**, contro una media storica del **{T['base']:.0%}**. AUC **{T['auc']:.2f}**.\n\n"
        "**Come usarla.** Non è un segnale per vendere: è un'indicazione su quanta liquidità o prudenza tenere. Se è molto sopra la media, un calo profondo è più "
        "probabile del solito, non certo.\n\n"
        "**Limiti.** Il rischio si prevede un po', la direzione no. Gli eventi improvvisi (pandemia, guerre) non li vede nessun ingrediente.")
    formula_card(r"p_t=\Pr\left(\min_{t<s\leq t+126}P_s\leq0.9\,P_t\right)=\frac{1}{1+e^{-(\beta_0+\beta\cdot x_t)}}",
                 f"verifica in avanti dal 2000  ·  AUC {T['auc']:.2f}  ·  media storica {T['base']:.0%}".replace(".", ","),
                 testo, "Termometro del rischio di calo profondo", height=150, size=18)


def _pc(x, d=1):
    return _n(x * 100, d) + "%"


def card_dcf(f, sim, a):
    """Sotto il ventaglio del DCF: come nasce il valore di un'azienda."""
    fv0 = sim["H"][0]["fv"]
    import numpy as np
    fv0 = fv0[np.isfinite(fv0)]
    med = float(np.median(fv0)) if len(fv0) else float("nan")
    sym = f.get("sym", "$").replace("$", "\\$")
    testo = (
        "**In una frase.** Un'azienda vale tutta la cassa che produrrà in futuro, riportata a oggi: un euro fra dieci anni vale meno di un euro adesso, "
        "perché nel frattempo potresti investirlo altrove.\n\n"
        "**I simboli.** $FCFF_t$ è il flusso di cassa libero dell'anno $t$: utile operativo dopo le tasse, meno quello che l'azienda deve reinvestire "
        "(impianti, magazzino) per crescere. $WACC$ è il rendimento che chiedono insieme azionisti e banche: è il tasso con cui \"sconti\" il futuro. "
        "$TV$ è il valore di tutto quello che viene dopo l'anno 10, calcolato come una rendita che cresce per sempre al tasso $g$. "
        "$D$ è il debito netto, $N$ il numero di azioni: dal valore dell'azienda togli i debiti e dividi per le azioni.\n\n"
        "**Perché 5.000 scenari.** Nessuno conosce crescita, margini e tassi futuri. Invece di sceglierne una combinazione, il modello ne estrae migliaia "
        "plausibili (attorno alle stime degli analisti e alla storia dell'azienda) e calcola il valore per ognuna. Il risultato non è un numero ma una distribuzione.\n\n"
        "**Come si legge.** Ogni linea sottile è uno scenario che parte dal prezzo di oggi e converge verso il proprio valore; le linee spesse sono i 7 scenari "
        "rappresentativi, da \"orso estremo\" a \"toro estremo\".\n\n"
        f"**Oggi.** Valore mediano **{sym}{_n(med)}** contro un prezzo di **{sym}{_n(f['price'])}**; WACC **{_pc(a['wacc'])}**, crescita perpetua **{_pc(a['gT'])}**.\n\n"
        "**Come usarla.** Guarda la percentuale di scenari sopra il prezzo e il reverse DCF: dice quale crescita sta già pagando il mercato. "
        "Se serve un futuro molto più roseo di quello medio, il margine di sicurezza è basso.\n\n"
        "**Limiti.** Il valore dipende molto da poche ipotesi (crescita dei primi anni, margine finale, WACC): per questo c'è il grafico \"cosa muove il fair value\". "
        "Per banche e assicurazioni il DCF classico non è adatto.")
    formula_card(r"V_0=\sum_{t=1}^{10}\frac{FCFF_t}{(1+WACC)^t}+\frac{TV}{(1+WACC)^{10}},\qquad TV=\frac{FCFF_{11}}{WACC-g},\qquad \frac{V_0-D}{N}",
                 f"5.000 scenari  ·  WACC {_pc(a['wacc'])}  ·  $g$ = {_pc(a['gT'])}", testo, "DCF Monte Carlo", height=150, size=16)


def card_cono(ticker, hz30, lo80, hi80, spot):
    testo = (
        "**In una frase.** Il cono mostra dove potrebbe trovarsi il prezzo tra 15, 30 e 60 giorni, con quale probabilità. Non dice dove andrà: dice quanto può muoversi.\n\n"
        "**I simboli.** $\\hat\\sigma$ è la volatilità prevista, cioè quanto ci si aspetta che il titolo oscilli. Il modello HAR (Corsi, 2009) la stima mescolando "
        "tre memorie: quanto si è mosso ieri ($RV^{(g)}$), nell'ultima settimana ($RV^{(s)}$) e nell'ultimo mese ($RV^{(m)}$). La X aggiunge il VIX "
        "(la paura del mercato) e l'effetto delle trimestrali. $q_\\tau$ sono i quantili veri dei rendimenti passati, non quelli di una campana perfetta: "
        "così le code grasse (i giorni estremi) sono rispettate.\n\n"
        "**La correzione.** Dopo aver costruito il cono, il modello controlla su anni passati quante volte il prezzo è davvero finito dentro, e lo allarga o stringe "
        "finché \"80%\" vuol dire davvero 80% (si chiama correzione conformal).\n\n"
        "**Come si legge.** Fascia scura = 50% di probabilità, media = 80%, chiara = 95%. La linea tratteggiata è la mediana. "
        "La linea ambra segna la trimestrale: lì il cono si allarga.\n\n"
        + (f"**Oggi su {ticker}.** A 30 giorni, con l'80% di probabilità, il prezzo sta tra **{_n(lo80)}** e **{_n(hi80)}** (oggi {_n(spot)}); "
           f"volatilità prevista **{_n(hz30, 1)}%** annua.\n\n" if hz30 else "") +
        "**Come usarla.** Per decidere quanto può costarti un ingresso sbagliato e dove una discesa sarebbe \"normale\" invece che allarmante.\n\n"
        "**Limiti.** Le notizie improvvise escono dal cono più spesso di quanto dica la probabilità; la copertura reale è nella tabella \"Prova sui dati storici\".")
    formula_card(r"\hat\sigma_{t+1}=\beta_0+\beta_g RV_t^{(g)}+\beta_s RV_t^{(s)}+\beta_m RV_t^{(m)}+\gamma\,VIX_t,\qquad P_{t+h}=P_t\,e^{\,q_\tau\hat\sigma\sqrt{h}}",
                 "HAR-X con range intraday, VIX e trimestrali  ·  quantili empirici  ·  correzione conformal", testo, f"Cono di probabilità · {ticker}", height=150, size=15)


def card_var(T, sym, amount):
    sym = sym.replace("$", "\\$")
    v95, c95 = T[("Storico", 0.95)]["1g"]
    v99 = T[("Storico", 0.99)]["1g"][0]
    testo = (
        "**In una frase.** Il VaR risponde a \"in una giornata brutta ma non rarissima, quanto posso perdere?\"; il CVaR a \"e quando va peggio di così, quanto perdo in media?\".\n\n"
        "**I simboli.** $r$ è il rendimento di un giorno, $\\alpha$ la probabilità di coda (5% o 1%). $VaR_\\alpha$ è la soglia superata solo nel peggior $\\alpha$ dei giorni. "
        "$CVaR_\\alpha$ è la media di quei giorni peggiori: guarda dentro la coda invece che solo al bordo, ed è per questo che i gestori lo preferiscono.\n\n"
        "**Tre metodi.** *Storico*: prende i giorni veri. *Normale*: suppone una campana perfetta (sottostima i crolli). *Cornish-Fisher*: corregge la campana con "
        "asimmetria e code grasse del titolo.\n\n"
        f"**Oggi.** VaR 95% a 1 giorno **{_pc(v95, 2)}**: 1 giorno su 20 perdi almeno questo. CVaR 95% **{_pc(c95, 2)}**: la perdita media in quei giorni. "
        f"VaR 99% **{_pc(v99, 2)}**: 1 giorno su 100. Su {sym}{_n(amount, 0)} investiti, il 95% vale circa {sym}{_n(abs(v95) * amount, 0)}.\n\n"
        "**Come usarla.** Per dimensionare la posizione: se la perdita del CVaR moltiplicata per quanto metti ti toglie il sonno, la posizione è troppo grande.\n\n"
        "**Limiti.** È costruito sul passato: un rischio mai visto (frode, crollo di settore nuovo) non c'è dentro.")
    formula_card(r"\Pr\left(r\leq VaR_\alpha\right)=\alpha,\qquad CVaR_\alpha=\mathbb{E}\left[\,r\mid r\leq VaR_\alpha\right]",
                 "storico, normale e Cornish-Fisher  ·  $\\alpha$ = 5% e 1%", testo, "Value at Risk e Expected Shortfall", height=130, size=18)


def card_parity(n, k, lim):
    testo = (
        "**In una frase.** Invece di mettere gli stessi soldi su ogni titolo, si mette su ogni titolo la stessa quantità di *rischio*: meno soldi sui titoli nervosi, "
        "di più su quelli tranquilli.\n\n"
        "**I simboli.** $w_i$ è il peso del titolo $i$. $\\Sigma$ è la matrice di covarianza: quanto ogni titolo oscilla e quanto oscilla insieme agli altri. "
        "$\\sigma_p$ è la volatilità del portafoglio. $(\\Sigma w)_i$ misura quanto il titolo $i$ si muove insieme al portafoglio intero: moltiplicato per il suo peso "
        "dà il suo contributo al rischio. La regola chiede che ogni contributo sia $\\sigma_p/N$, cioè uguale per tutti.\n\n"
        "**Il ritocco.** La covarianza stimata sul passato è rumorosa: viene \"ristretta\" del 30% verso la sola diagonale (ogni titolo con sé stesso), "
        "così una correlazione casuale non sposta troppo i pesi.\n\n"
        "**Liquidità.** Alla fine si sceglie quanta parte tenere in cassa perché la media dei mesi peggiori (CVaR mensile al 95%) non superi il tuo limite.\n\n"
        f"**Oggi.** {n} titoli, il {_pc(k, 0)} investito e il resto in liquidità, per restare dentro il limite del {_pc(lim, 0)} di perdita in un mese nero.\n\n"
        "**Come usarla.** Ti dice *quanto* comprare, non *cosa*: il cosa resta una tua scelta.\n\n"
        "**Limiti.** Se tutto crolla insieme (correlazioni che vanno a 1, come nel 2020) la diversificazione si riduce proprio quando serve: per questo c'è lo stress test.")
    formula_card(r"w_i\,\frac{(\Sigma w)_i}{\sigma_p}=\frac{\sigma_p}{N}\quad\forall i,\qquad \sigma_p=\sqrt{w^{\top}\Sigma\,w}",
                 f"covarianza ristretta del 30%  ·  liquidità per CVaR mensile ≤ {_pc(lim, 0)}", testo, "Parità di rischio", height=130, size=18)


def card_ssvi(t, S, n_exp, n_pts):
    testo = (
        "**In una frase.** Un'opzione è un'assicurazione sul prezzo del titolo. Dal suo prezzo si ricava quanto movimento si aspetta il mercato: "
        "è la **volatilità implicita**. La superficie la mostra per ogni livello di prezzo e ogni scadenza, tutta insieme.\n\n"
        "**Gli assi.** $T$ è la scadenza in giorni. $k=\\ln(K/F)$ dice quanto lo strike $K$ (il prezzo assicurato) è lontano dal prezzo atteso $F$: "
        "a sinistra ($k<0$) le assicurazioni contro il crollo (put), a destra le scommesse sul rialzo (call), al centro ($k=0$, linea bianca) il prezzo di oggi. "
        "$\\sigma_{imp}$ in altezza è la volatilità implicita.\n\n"
        "**La formula.** I prezzi veri sono pochi e sporchi. SSVI (Gatheral e Jacquier, 2014) li unisce in una superficie liscia usando la "
        "**varianza totale** $w=\\sigma_{imp}^2T$. $\\theta_T$ è la varianza al centro per ogni scadenza: quanto movimento si aspetta in tutto il periodo. "
        "$\\rho$ dà la pendenza: negativo vuol dire che le protezioni dal crollo costano più delle scommesse al rialzo. "
        "$\\varphi$ dà la curvatura, cioè quanto si alzano le ali.\n\n"
        "**Senza arbitraggio.** La superficie rispetta due regole: le scadenze lunghe non possono avere meno movimento totale di quelle brevi, "
        "e i prezzi non possono permettere guadagni senza rischio. Il modello le impone ($\\eta^2(1+|\\rho|)\\leq4$).\n\n"
        f"**Oggi su {t}.** {n_exp} scadenze e {n_pts} prezzi usati. $\\rho$ = {S['rho']:.2f}, "
        + ("la paura del crollo prevale" if S["rho"] < -0.15 else ("il mercato insegue il rialzo" if S["rho"] > 0.15 else "simmetrica")) +
        f". Errore medio della superficie rispetto ai prezzi veri: {_n(S['rmse'] * 100, 1)} punti di volatilità.\n\n"
        "**Come usarla.** Se la parte sinistra si impenna, proteggersi costa caro: il mercato ha paura su questo titolo. Se la superficie è alta sulle scadenze "
        "brevi e scende su quelle lunghe, la tensione è adesso (spesso una trimestrale vicina).\n\n"
        "**Limiti.** Dati Yahoo gratuiti con prezzi a volte vecchi: scarto quelli con forchetta denaro-lettera troppo larga. Solo titoli USA, solo oggi.")
    formula_card(r"w(k,T)=\sigma_{\mathrm{imp}}^2T=\frac{\theta_T}{2}\left(1+\rho\varphi k+\sqrt{(\varphi k+\rho)^2+1-\rho^2}\right)",
                 f"$\\varphi=\\eta\\,\\theta_T^{{-1/2}}$,  $\\rho={S['rho']:.2f}$,  $\\eta={S['eta']:.2f}$  ·  SSVI, senza arbitraggio  ·  {t}, {n_exp} scadenze",
                 testo, f"Superficie di volatilità · {t}", height=160, size=18)


def card_bl(t, exp, spot, probs, med):
    righe = " ".join(f"Sotto **{_n(x)}** ({lab}): **{_pc(p, 0)}**." for lab, x, p in probs)
    testo = (
        "**In una frase.** Dai prezzi delle opzioni su tutti gli strike si ricostruisce la probabilità che il mercato assegna a ogni prezzo finale: "
        "la curva blu dice \"quanto è probabile che il titolo finisca qui alla scadenza\".\n\n"
        "**I simboli.** $C(K,T)$ è il prezzo di una call con strike $K$ e scadenza $T$. Breeden e Litzenberger (1978) hanno mostrato che la sua "
        "**derivata seconda** rispetto allo strike, moltiplicata per $e^{rT}$ ($r$ tasso privo di rischio), è esattamente la densità di probabilità $q(K)$. "
        "I prezzi delle call li calcolo dalla superficie SSVI, così la curva esce liscia e senza buchi.\n\n"
        "**Q contro P.** La curva blu è la probabilità *neutrale al rischio* (Q): contiene anche il premio che gli investitori pagano per assicurarsi, "
        "quindi la coda sinistra è più grossa di quella \"vera\". La linea tratteggiata è la stessa scadenza con la volatilità realizzata degli ultimi 3 mesi (P). "
        "La differenza tra le due è la paura in più che il mercato sta pagando.\n\n"
        f"**Oggi su {t}, scadenza {exp}.** Prezzo {_n(spot)}, mediana prezzata {_n(med)}. {righe}\n\n"
        "**Come usarla.** Se sei in ritracciamento, le linee sono la zona del minimo di NEXUS Flow: vedi quanta probabilità il mercato dà di arrivarci. "
        "Se la dà molto più alta della storia, i venditori di protezione chiedono tanto: il mercato è nervoso.\n\n"
        "**Limiti.** È una probabilità \"di mercato\", non una previsione: storicamente sopravvaluta i crolli. Le scadenze molto vicine sono rumorose.")
    formula_card(r"q(K,T)=e^{rT}\,\frac{\partial^2C(K,T)}{\partial K^2},\qquad \Pr_{\mathbb{Q}}(S_T<x)=\int_0^{x}q(K,T)\,dK",
                 f"Breeden-Litzenberger sulla superficie SSVI  ·  scadenza {exp}", testo, f"Distribuzione prezzata dal mercato · {t}", height=140, size=18)


def card_vrp(t, iv30, rv21, rv63, rv252):
    vrp = iv30 - rv63
    stato = ("il mercato paga **molto** per proteggersi: paura sopra la norma" if vrp > 0.08 else
             "premio normale: il mercato paga un po' di assicurazione, come quasi sempre" if vrp > 0 else
             "le opzioni costano **meno** del movimento reale: il mercato è tranquillo o sta sottovalutando il rischio")
    testo = (
        "**In una frase.** Confronta quanto movimento il mercato si **aspetta** (volatilità implicita) con quanto il titolo si è **mosso davvero** "
        "(volatilità realizzata). La differenza è il prezzo della paura.\n\n"
        "**I simboli.** $\\sigma_{imp}^{30}$ è la volatilità implicita a 30 giorni, presa dalla superficie. $\\sigma_{real}$ è la deviazione standard dei "
        "rendimenti giornalieri recenti, portata su base annua (per $\\sqrt{252}$, i giorni di borsa in un anno). Il premio è la differenza tra le due.\n\n"
        "**Perché esiste.** Chi vende assicurazioni vuole essere pagato per il rischio: in media la volatilità implicita è sopra quella realizzata. "
        "È uno dei fatti più solidi della finanza, ed è anche il motivo per cui la curva \"di mercato\" esagera le code.\n\n"
        f"**Oggi su {t}.** Implicita 30 giorni **{_pc(iv30)}**. Realizzata: 1 mese **{_pc(rv21)}**, 3 mesi **{_pc(rv63)}**, 1 anno **{_pc(rv252)}**. "
        f"Premio sui 3 mesi **{'+' if vrp >= 0 else ''}{_n(vrp * 100, 1)} punti**: {stato}.\n\n"
        "**Come usarla.** Un premio molto alto dopo un calo vuol dire che il mercato teme altri crolli: storicamente sono momenti in cui la paura "
        "è sovraprezzata. Un premio negativo è un campanello: il rischio potrebbe essere sottovalutato.\n\n"
        "**Limiti.** Si confronta il futuro atteso con il passato: se sta per uscire una trimestrale, un premio alto è giustificato.")
    formula_card(r"\mathrm{VRP}=\sigma_{\mathrm{imp}}^{30}-\sigma_{\mathrm{real}},\qquad \sigma_{\mathrm{real}}=\sqrt{252}\cdot\mathrm{dev.std}(r_t)",
                 f"implicita 30 g {_pc(iv30)}  ·  realizzata 3 mesi {_pc(rv63)}", testo, f"Premio per la paura · {t}", height=130, size=18)


def card_passaggio(t, sym, spot, up, dn, hz, pu, pd_, dm):
    s = sym.replace("$", "\\$")
    testo = (
        "**In una frase.** Risponde alla domanda che ti fai davvero quando compri: \"arriverà prima al mio obiettivo o prima al livello in cui starei male?\".\n\n"
        "**Come funziona.** Prendo i rendimenti giornalieri veri del titolo degli ultimi 10 anni e li ricucio a caso **a blocchi** di circa 10 giorni "
        "(bootstrap stazionario di Politis e Romano). I blocchi conservano quello che una campana perfetta perde: i giorni estremi e il fatto che "
        "i giorni agitati arrivano in gruppo. Così ottengo 4.000 futuri possibili.\n\n"
        "**I simboli.** $P_t$ è il prezzo al giorno $t$, $r^*_s$ i rendimenti ricuciti. $\\tau_A$ è il **primo giorno** in cui il prezzo tocca l'obiettivo $A$, "
        "$\\tau_B$ il primo in cui tocca il livello di discesa $B$. La probabilità è la quota di futuri in cui $\\tau_A$ arriva prima di $\\tau_B$ ed entro l'orizzonte $T$.\n\n"
        "**Direzione.** Con \"neutra\" tolgo la crescita media del passato: conta solo quanto si muove il titolo, non dove è andato. "
        "Con \"storica\" la ripeto: per un titolo salito molto è un'ipotesi ottimistica.\n\n"
        f"**Oggi su {t}.** Da {s}{_n(spot)}: obiettivo {s}{_n(up)} prima della discesa a {s}{_n(dn)} nel **{_pc(pu, 0)}** dei casi, "
        f"discesa prima nel **{_pc(pd_, 0)}**, entro {hz} (direzione {dm}).\n\n"
        "**Come usarla.** Con direzione neutra, se obiettivo e discesa sono alla stessa distanza percentuale, il risultato sta vicino al 50%: "
        "è il modo onesto di vedere quanto pesa la tua scelta dei livelli. Sposta i livelli e guarda come cambia.\n\n"
        "**Limiti.** Il passato del titolo non contiene il suo futuro: un cambio di business o un crollo di settore non sono nei dati.")
    formula_card(r"p=\Pr\left(\tau_A<\tau_B\ \wedge\ \tau_A\leq T\right),\qquad \tau_A=\min\{t:P_t\geq A\},\qquad P_t=P_0\,e^{\sum_{s\leq t}r^*_s}",
                 "bootstrap stazionario a blocchi  ·  4.000 scenari  ·  10 anni di rendimenti veri", testo, f"Probabilità di toccare un livello · {t}", height=140, size=16)


def card_casualita(t, rows, H):
    sig = [(q, vr, z) for q, vr, z in rows if abs(z) > 1.96]
    if not sig:
        verd = "su nessun orizzonte il titolo si allontana in modo significativo da una passeggiata casuale: i movimenti passati non dicono niente su quelli futuri"
    else:
        up = [q for q, vr, z in sig if vr > 1]
        dn = [q for q, vr, z in sig if vr < 1]
        verd = ((f"sugli orizzonti di {', '.join(map(str, up))} giorni i movimenti **tendono a proseguire**" if up else "")
                + ("; " if up and dn else "") + (f"su {', '.join(map(str, dn))} giorni **tendono a tornare indietro**" if dn else ""))
    testo = (
        "**In una frase.** Controlla se il titolo si muove a caso o se ha una \"memoria\": se dopo un calo tende a rimbalzare (comprare sui cali ha senso) "
        "o a continuare a scendere (meglio aspettare).\n\n"
        "**I simboli.** $r_t$ è il rendimento di un giorno, $r_t^{(q)}$ la somma di $q$ giorni. In una passeggiata casuale la varianza cresce esattamente "
        "come il tempo: la varianza su $q$ giorni è $q$ volte quella di un giorno, quindi $VR(q)=1$. Se $VR>1$ i movimenti si sommano più del previsto "
        "(tendenza); se $VR<1$ si compensano (ritorno verso la media). Le barre sono l'intervallo al 95%, calcolato con il metodo robusto di Lo e MacKinlay "
        "(1988) che non si fa ingannare dai periodi più agitati. Un punto blu è significativo, uno grigio no.\n\n"
        "**Esponente di Hurst.** Un secondo modo di misurare la stessa cosa (metodo DFA): 0,5 è casuale, sopra 0,5 c'è persistenza, sotto 0,5 ritorno verso la media.\n\n"
        f"**Oggi su {t}.** Ultimi 10 anni: {verd}. Hurst **{_n(H, 2)}**.\n\n"
        "**Come usarla.** Ti dice se, su *questo* titolo, la logica \"compro quando scende\" ha una base statistica o se è solo una sensazione.\n\n"
        "**Limiti.** La memoria dei prezzi cambia nel tempo e quasi sempre è debole: anche quando è significativa, spesso è troppo piccola per guadagnarci "
        "dopo le commissioni.")
    formula_card(r"VR(q)=\frac{\mathrm{Var}\left(r_t^{(q)}\right)}{q\cdot\mathrm{Var}(r_t)},\qquad VR(q)=1\ \Leftrightarrow\ \mathrm{passeggiata\ casuale}",
                 f"Lo-MacKinlay robusto  ·  q = 2, 5, 10, 21, 63 giorni  ·  Hurst (DFA) {_n(H, 2)}", testo, f"Test di casualità · {t}", height=140, size=18)


def card_superficie_dcf(f, a, Z, ws, ms):
    import numpy as np
    price = f["price"]
    s = f.get("sym", "$").replace("$", "\\$")
    share = float(np.mean(Z > price))
    testo = (
        "**In una frase.** Mostra quanto vale l'azione se cambiano le due ipotesi che pesano di più: il rendimento richiesto (WACC) e il margine operativo "
        "che l'azienda raggiungerà a regime.\n\n"
        "**Gli assi.** In profondità il WACC: più è alto, più il futuro vale poco oggi, e il valore scende. In larghezza il margine obiettivo: quanti centesimi "
        "di utile operativo su ogni euro di ricavi. In altezza il valore per azione $V(WACC,m)$.\n\n"
        "**Il piano ambra** è il prezzo di oggi, e la **linea bianca** è dove la superficie lo attraversa: tutte le combinazioni di WACC e margine che "
        "giustificano esattamente il prezzo attuale. Sopra la linea il titolo è sottovalutato, sotto è sopravvalutato. Il punto bianco è lo scenario base.\n\n"
        f"**Oggi.** Prezzo {s}{_n(price)}. Nel riquadro mostrato (WACC {_pc(ws[0])}–{_pc(ws[-1])}, margine {_pc(ms[0])}–{_pc(ms[-1])}) "
        f"il valore supera il prezzo nel **{_pc(share, 0)}** delle combinazioni.\n\n"
        "**Come usarla.** Chiediti quale margine è realistico per questa azienda (guarda la storia e i concorrenti) e leggi dove cade rispetto alla linea bianca: "
        "è il modo più diretto di capire quanto ottimismo è già nel prezzo.\n\n"
        "**Limiti.** Le altre ipotesi (crescita, reinvestimento) restano ferme allo scenario base: la superficie è una fetta del modello, non tutto.")
    formula_card(r"V(WACC,m)=\frac{1}{N}\left(\sum_{t=1}^{10}\frac{FCFF_t(m)}{(1+WACC)^t}+\frac{TV(m)}{(1+WACC)^{10}}-D\right)",
                 f"13×13 combinazioni  ·  crescita e reinvestimento dello scenario base", testo, "Superficie del valore", height=140, size=16)


def card_markowitz(r_me, v_me, r_ms, v_ms, rf):
    testo = (
        "**In una frase.** Ogni punto è un modo diverso di dividere i soldi tra i tuoi stessi titoli. La linea in alto a sinistra (la **frontiera efficiente**) "
        "raccoglie i portafogli migliori: per quel rischio, nessun'altra combinazione promette di più.\n\n"
        "**I simboli.** $w$ sono i pesi (sommano a 1, niente vendite allo scoperto). $\\mu$ sono i rendimenti attesi dei titoli, $\\Sigma$ la matrice di covarianza: "
        "quanto oscilla ognuno e quanto oscillano insieme. $w^{\\top}\\Sigma w$ è la varianza del portafoglio. La frontiera minimizza la varianza per ogni "
        "rendimento obiettivo $\\mu^*$ (Markowitz, 1952). Lo **Sharpe** è il rendimento in più rispetto al tasso privo di rischio $r_f$, diviso per la volatilità: "
        "quanto vieni pagato per ogni unità di rischio.\n\n"
        "**La parte onesta.** I rendimenti attesi stimati dal passato sono molto incerti: con i dati veri, Markowitz tende a mettere tutto sul titolo che è salito "
        "di più. Per questo li **restringo a metà verso la media** di tutti i titoli, e la covarianza del 30% verso la diagonale. "
        "La varianza minima e la parità di rischio non usano i rendimenti attesi: sono le più robuste.\n\n"
        f"**Oggi.** Il tuo portafoglio: rendimento atteso {_pc(r_me)}, volatilità {_pc(v_me)}, Sharpe {_n((r_me - rf) / v_me, 2) if v_me else '—'}. "
        f"Il portafoglio con lo Sharpe massimo: {_pc(r_ms)} con volatilità {_pc(v_ms)}.\n\n"
        "**Come usarla.** Se il tuo punto (arancio) è molto sotto la frontiera, con gli stessi titoli potresti avere meno rischio per lo stesso rendimento. "
        "Guarda soprattutto la distanza in orizzontale, che è quella più affidabile.\n\n"
        "**Limiti.** Rendimenti e correlazioni cambiano: la frontiera di oggi non è quella di domani. Non è un consiglio di ribilanciamento.")
    formula_card(r"\min_{w}\ w^{\top}\Sigma\,w\quad\mathrm{con}\quad w^{\top}\mu=\mu^*,\ \ \sum_i w_i=1,\ \ w_i\geq0,\qquad \mathrm{Sharpe}=\frac{w^{\top}\mu-r_f}{\sqrt{w^{\top}\Sigma w}}",
                 f"rendimenti attesi ristretti al 50%  ·  covarianza ristretta al 30%  ·  $r_f$ = {_pc(rf)}", testo, "Frontiera efficiente", height=140, size=15)


def card_vix_term(v9, v30, v93, ratio, share_inv):
    stato = ("**rovesciata**: la paura è concentrata adesso, il mercato è sotto stress" if ratio > 1 else
             "**normale** (in salita): il mercato si aspetta più incertezza in futuro che oggi, situazione tranquilla")
    testo = (
        "**In una frase.** Il VIX misura quanta paura c'è sull'S&P 500 nei prossimi 30 giorni. Esistono anche il VIX a 9 giorni, a 3 mesi e a 6 mesi: "
        "messi in fila formano una curva, e la sua **forma** dice se la paura è di adesso o del futuro.\n\n"
        "**I simboli.** $VIX_{9}$, $VIX_{30}$, $VIX_{93}$ sono le volatilità attese (in % annuo) ricavate dalle opzioni sull'S&P 500 per le diverse scadenze. "
        "Il rapporto $VIX_{30}/VIX_{93}$ riassume la pendenza.\n\n"
        "**Come si legge.** Normalmente la curva sale: il futuro lontano è più incerto del presente (rapporto sotto 1). Quando si **rovescia** (rapporto sopra 1) "
        "gli investitori pagano di più per proteggersi subito che più avanti: succede nei momenti di vendita forzata. È una delle cinque condizioni del termometro.\n\n"
        f"**Oggi.** VIX 9 giorni {_n(v9, 1)}, 30 giorni {_n(v30, 1)}, 3 mesi {_n(v93, 1)}: rapporto **{_n(ratio, 2)}**, curva {stato}. "
        f"Negli ultimi 2 anni è stata rovesciata nel {_pc(share_inv, 0)} dei giorni.\n\n"
        "**Come usarla.** Un rovesciamento che rientra (il rapporto torna sotto 1) spesso segnala che il picco di panico è passato.\n\n"
        "**Limiti.** Riguarda il mercato USA intero, non il singolo titolo.")
    formula_card(r"\mathrm{pendenza}=\frac{VIX_{30}}{VIX_{93}},\qquad \frac{VIX_{30}}{VIX_{93}}>1\ \Rightarrow\ \mathrm{stress\ adesso}",
                 f"oggi {_n(ratio, 2)}", testo, "Struttura a termine del VIX", height=120, size=17)


def card_corr(now, med, p90, n):
    testo = (
        "**In una frase.** Misura quanto i titoli si muovono **tutti insieme**. Nei giorni normali ogni azione va per conto suo; nel panico si vende tutto "
        "e le correlazioni schizzano verso l'alto. È il motivo per cui la diversificazione sparisce proprio quando serve.\n\n"
        "**I simboli.** $\\sigma_p^2$ è la varianza di un paniere a pesi uguali di tutti i titoli, $\\sigma_i$ la volatilità del titolo $i$, $N$ il numero di titoli. "
        "Se i titoli fossero indipendenti la varianza del paniere sarebbe piccolissima; se fossero perfettamente legati sarebbe uguale alla media delle varianze. "
        "La formula ricava la correlazione media $\\bar\\rho$ da dove sta $\\sigma_p^2$ tra questi due estremi, senza calcolare le oltre 100.000 coppie una per una. "
        "Finestra di 21 giorni di borsa.\n\n"
        f"**Oggi.** Correlazione media **{_pc(now, 0)}** su {n} titoli; mediana degli ultimi 2 anni {_pc(med, 0)}, soglia del 10% dei giorni più correlati {_pc(p90, 0)}.\n\n"
        "**Come usarla.** Sopra la linea ambra il mercato si muove come un blocco unico: contano solo il mercato e la paura, non il singolo titolo. "
        "Quando scende, torna a contare la scelta dei titoli.\n\n"
        "**Limiti.** Su finestre brevi è un dato nervoso: guarda la tendenza, non il singolo giorno.")
    formula_card(r"\bar\rho=\frac{\sigma_p^2-\frac{1}{N^2}\sum_i\sigma_i^2}{\left(\frac{1}{N}\sum_i\sigma_i\right)^2-\frac{1}{N^2}\sum_i\sigma_i^2}",
                 f"pesi uguali  ·  {n} titoli  ·  finestra 21 giorni", testo, "Correlazione media del mercato", height=140, size=17)


def card_curva(when, s3m, s2, s10, inv):
    sl = (s10 - s3m) if (s10 == s10 and s3m == s3m) else float("nan")
    mesi = int((inv.iloc[-24:] < 0).sum()) if inv is not None and len(inv) else 0
    testo = (
        "**In una frase.** Ogni linea della superficie è la curva dei rendimenti di un mese: quanto rende prestare soldi allo Stato americano per 1 mese, 1 anno, "
        "10 o 30 anni. Messe una dietro l'altra dal 1990 diventano un paesaggio: si vedono i tassi a zero dopo il 2008 e nel 2020, e il rialzo del 2022.\n\n"
        "**I simboli.** $y(\\tau)$ è il rendimento per la scadenza $\\tau$. La **pendenza** $y(10a)-y(3m)$ confronta il lungo con il breve. Normalmente è positiva: "
        "chi presta per più tempo vuole essere pagato di più. Quando diventa negativa la curva è **invertita**: il mercato si aspetta che la banca centrale "
        "debba tagliare i tassi, di solito perché arriva un rallentamento.\n\n"
        "**Come si legge.** La linea bianca è la curva di oggi. Nella superficie, dove il fronte del breve (a sinistra) sta sopra il lungo, la curva era invertita: "
        "prima del 2001, del 2008 e nel 2022-2024.\n\n"
        f"**Oggi ({when:%m/%Y}).** 3 mesi {_n(s3m, 2)}%, 2 anni {_n(s2, 2)}%, 10 anni {_n(s10, 2)}%: pendenza **{'+' if sl >= 0 else ''}{_n(sl, 2)} punti**. "
        f"Mesi di curva invertita negli ultimi 2 anni: {mesi}.\n\n"
        "**Come usarla.** È uno degli ingredienti del termometro del rischio: un'inversione lunga ha preceduto le ultime recessioni USA, anche se con ritardi "
        "di mesi o anni e con falsi allarmi.\n\n"
        "**Limiti.** Non dà il momento: dopo l'inversione del 2022 la borsa è salita per anni.")
    formula_card(r"\mathrm{pendenza}=y(10a)-y(3m),\qquad y(10a)<y(3m)\ \Rightarrow\ \mathrm{curva\ invertita}",
                 "FRED, titoli di Stato USA a scadenza costante  ·  dati mensili dal 1990", testo, "Curva dei rendimenti USA", height=120, size=17)


def card_superficie_prob(t, sym, spot, mode30, d30):
    s = sym.replace("$", "\\$")
    testo = (
        "**In una frase.** È il cono di probabilità visto di lato: per ogni giorno futuro mostra **quali prezzi sono più probabili**. "
        "Più la montagna è alta in un punto, più è probabile che il prezzo si trovi lì quel giorno.\n\n"
        "**Gli assi.** Il prezzo, la data e, in altezza, la densità di probabilità $f_t(P)$, scalata in modo che il punto più alto valga 1. "
        "La linea bianca puntinata è il prezzo di oggi.\n\n"
        "**Come è costruita.** Dal cono prendo, giorno per giorno, i prezzi che delimitano il 50%, l'80% e il 95% di probabilità (già corretti sui dati storici). "
        "Da quei punti ricostruisco la curva cumulata $F_t(P)$ (la probabilità di stare sotto un certo prezzo) con un'interpolazione liscia che non crea "
        "salti né valori negativi, e la sua pendenza è la densità: $f_t(P)=\\frac{dF_t}{dP}$.\n\n"
        "**Come si legge.** All'inizio la montagna è stretta e alta: tra pochi giorni il prezzo sarà quasi certamente vicino a quello di oggi. "
        "Andando avanti si abbassa e si allarga: l'incertezza cresce con il tempo, più o meno come la radice quadrata dei giorni. "
        "Se la cresta si sposta a destra o a sinistra, il modello vede una leggera tendenza; se una coda è più lunga dell'altra, i movimenti in quella direzione sono più ampi.\n\n"
        f"**Oggi su {t}.** Prezzo {s}{_n(spot)}; tra circa {d30} giorni il prezzo più probabile è intorno a {s}{_n(mode30)}.\n\n"
        "**Come usarla.** Ruotala di lato per vedere la forma della distribuzione a una data precisa, o dall'alto per vedere il cono.\n\n"
        "**Limiti.** Eredita i limiti del cono: le notizie improvvise non sono previste.")
    formula_card(r"F_t(P)=\Pr\left(P_t\leq P\right),\qquad f_t(P)=\frac{\partial F_t(P)}{\partial P}",
                 "quantili calibrati del cono  ·  interpolazione monotona (PCHIP)", testo, f"Superficie di probabilità · {t}", height=120, size=18)
