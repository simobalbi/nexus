"""NEXUS · spiegazioni e formule delle metriche che non avevano una voce nel glossario.
Chiave = etichetta mostrata sulla carta. Ogni voce: (formula LaTeX o None, testo in markdown semplice)."""

_R = ("**{t}**\n\nQuanto è cambiato il prezzo nel periodo, dividendi esclusi.\n\n"
      "**Come leggerlo:** da solo dice poco; confrontalo con l'S&P 500 o il settore nello stesso periodo. "
      "Sui periodi brevi (1 settimana, 1 mese) è quasi solo rumore; dai 6-12 mesi in su entra in gioco il **momentum**: "
      "i titoli saliti di più negli ultimi 12 mesi (escluso l'ultimo) storicamente hanno continuato a fare un po' meglio della media.\n\n"
      "**Limite:** non dice niente sul rischio corso per ottenerlo.")

EXTRA = {
    "Market Cap": (r"\mathrm{Cap}=\mathrm{Prezzo}\times N_{\mathrm{azioni}}",
        "**Capitalizzazione di mercato**\n\nQuanto costerebbe comprare tutte le azioni dell'azienda al prezzo di oggi.\n\n"
        "**Esempio:** 1 miliardo di azioni a 50 $ = 50 miliardi di capitalizzazione.\n\n"
        "**Fasce:** sotto 2 miliardi piccola (small cap), 2-10 media, oltre 10 grande, oltre 200 \"mega cap\". Le piccole si muovono di più e sono meno seguite dagli analisti.\n\n"
        "**Limite:** non conta debiti e cassa: per quello serve l'Enterprise Value."),
    "Enterprise Value": (r"EV=\mathrm{Cap}+\mathrm{Debito}-\mathrm{Cassa}",
        "**Enterprise Value (valore d'impresa)**\n\nIl prezzo dell'azienda intera per chi la comprasse tutta: paghi le azioni, ti accolli i debiti, ma incassi la liquidità che c'è dentro.\n\n"
        "**Perché conta:** due aziende con la stessa capitalizzazione possono valere cose diversissime se una ha 10 miliardi di debiti e l'altra 10 di cassa.\n\n"
        "**Uso:** è il numeratore dei multipli \"puliti\" (EV/EBITDA, EV/Ricavi), che confrontano aziende con debiti diversi."),
    "Revenue TTM": (r"\mathrm{Ricavi}_{TTM}=\sum_{q=1}^{4}\mathrm{Ricavi}_q",
        "**Ricavi degli ultimi 12 mesi (TTM)**\n\nTutto ciò che l'azienda ha fatturato negli ultimi quattro trimestri.\n\n"
        "**Perché 12 mesi:** sommare gli ultimi quattro trimestri elimina la stagionalità ed è più aggiornato del bilancio annuale.\n\n"
        "**Come leggerlo:** conta di più la sua crescita nel tempo che il numero in sé."),
    "EBITDA": (r"EBITDA=EBIT+\mathrm{Ammortamenti}",
        "**EBITDA**\n\nL'utile operativo prima di interessi, tasse e ammortamenti: una misura grezza di quanta cassa genera il business prima degli investimenti.\n\n"
        "**Pregio:** permette di confrontare aziende con debiti e impianti diversi.\n\n"
        "**Limite importante:** ignora che macchinari e impianti vanno ricomprati. Per aziende che investono molto (semiconduttori, telecomunicazioni) l'EBITDA fa sembrare il business più ricco di quanto sia: guarda anche il free cash flow."),
    "Net Income": (r"\mathrm{Utile\ netto}=EBIT-\mathrm{Interessi}-\mathrm{Tasse}\pm\mathrm{Straordinari}",
        "**Utile netto**\n\nQuello che resta agli azionisti dopo tutti i costi, gli interessi e le tasse.\n\n"
        "**Attenzione:** include le poste una tantum (vendita di un ramo d'azienda, svalutazioni). Se è molto diverso dall'utile operativo, cerca il motivo: NEXUS lo segnala nei controlli di coerenza."),
    "Free Cash Flow": (r"FCF=\mathrm{Cassa\ operativa}-\mathrm{Capex}",
        "**Free cash flow (flusso di cassa libero)**\n\nLa cassa vera che l'azienda genera dopo aver pagato gli investimenti necessari per restare in piedi e crescere.\n\n"
        "**Perché è il numero più onesto:** l'utile si può \"aggiustare\" con la contabilità, la cassa no: o entra o non entra.\n\n"
        "**Come si usa:** è quello che può andare in dividendi, riacquisti di azioni, riduzione del debito o acquisizioni. È anche la base del DCF."),
    "Dividend Yield": (r"\mathrm{Rendimento}=\frac{\mathrm{Dividendi\ annui\ per\ azione}}{\mathrm{Prezzo}}",
        "**Rendimento da dividendo**\n\nQuanto ti paga l'azienda ogni anno in dividendi, in percentuale del prezzo.\n\n"
        "**Trappola:** un rendimento molto alto spesso vuol dire che il prezzo è crollato perché il mercato si aspetta un taglio del dividendo. Controlla il payout ratio e il free cash flow."),
    "Shares Outstanding": (None,
        "**Azioni in circolazione**\n\nIl numero totale di azioni dell'azienda.\n\n"
        "**Cosa guardare:** la tendenza. Se cresce, l'azienda emette azioni nuove (spesso per pagare i dipendenti) e la tua quota si diluisce; se cala, sta ricomprando azioni e la tua quota cresce."),
    "Float": (None,
        "**Flottante**\n\nLe azioni che si possono davvero scambiare in borsa, escluse quelle bloccate in mano a fondatori, dirigenti o grandi soci.\n\n"
        "**Perché conta:** un flottante piccolo rende il titolo più nervoso, perché bastano pochi ordini a muovere il prezzo."),
    "Dipendenti": (None,
        "**Dipendenti**\n\nIl numero di persone impiegate.\n\n"
        "**Uso utile:** ricavi diviso dipendenti misura la produttività. Le aziende di software ne hanno pochi per ogni milione di ricavi, la grande distribuzione moltissimi."),
    "EPS TTM": (r"EPS=\frac{\mathrm{Utile\ netto}}{N_{\mathrm{azioni}}}",
        "**Utile per azione degli ultimi 12 mesi**\n\nLa fetta di utile che spetta a ogni azione.\n\n"
        "**Attenzione:** è l'utile contabile, con dentro le poste straordinarie. Il P/E trailing si calcola su questo."),
    "EPS Forward": (r"EPS_{fwd}=\mathbb{E}\left[\mathrm{Utile\ per\ azione\ prossimi\ 12\ mesi}\right]",
        "**Utile per azione atteso**\n\nLa media delle stime degli analisti per i prossimi 12 mesi.\n\n"
        "**Attenzione:** di solito è un utile *rettificato* (senza ammortamenti delle acquisizioni e azioni ai dipendenti), quindi più alto di quello contabile. "
        "Confrontarlo con l'EPS TTM gonfia la crescita: NEXUS lo segnala."),
    "Revenue/Share": (r"\frac{\mathrm{Ricavi}}{N_{\mathrm{azioni}}}", "**Ricavi per azione**\n\nQuanti ricavi \"possiede\" ogni azione. Utile per vedere la crescita dei ricavi al netto della diluizione: se i ricavi crescono ma le azioni crescono di più, per te è come se non crescessero."),
    "FCF/Share": (r"\frac{FCF}{N_{\mathrm{azioni}}}", "**Free cash flow per azione**\n\nLa cassa libera che spetta a ogni azione. Diviso il prezzo dà il FCF yield. La sua crescita nel tempo è uno dei segnali più affidabili di creazione di valore."),
    "Book Value/Share": (r"BVPS=\frac{\mathrm{Patrimonio\ netto}}{N_{\mathrm{azioni}}}",
        "**Valore contabile per azione**\n\nQuanto vale ogni azione secondo il bilancio: attività meno debiti.\n\n"
        "**Uso:** conta molto per banche e assicurazioni; per le aziende tecnologiche dice poco, perché il loro valore (software, marchi, persone) non sta nel bilancio."),
    "Cash/Share": (r"\frac{\mathrm{Cassa}}{N_{\mathrm{azioni}}}", "**Cassa per azione**\n\nLa liquidità dell'azienda divisa per le azioni. Se è una parte grande del prezzo, una fetta di quello che paghi è semplicemente denaro in cassa."),
    "Dividend/Share": (None, "**Dividendo per azione**\n\nQuanto paga ogni azione in un anno. Guarda la storia: aziende che lo aumentano da decenni (\"aristocratici del dividendo\") hanno di solito business stabili."),
    "Payout Ratio": (r"\mathrm{Payout}=\frac{\mathrm{Dividendi}}{\mathrm{Utile\ netto}}",
        "**Payout ratio**\n\nLa parte dell'utile distribuita come dividendo.\n\n"
        "**Fasce:** sotto il 40% c'è margine per aumentarlo; 40-70% normale per aziende mature; sopra l'80-100% il dividendo è a rischio, a meno che il free cash flow sia molto superiore all'utile."),
    "ROCE": (r"ROCE=\frac{EBIT}{\mathrm{Totale\ attivo}-\mathrm{Passivo\ corrente}}",
        "**ROCE: rendimento sul capitale impiegato**\n\nQuanto utile operativo produce ogni euro di capitale messo stabilmente nell'azienda (debiti lunghi più patrimonio).\n\n"
        "**Differenza dal ROIC:** usa l'utile prima delle tasse e un capitale un po' diverso; misura la stessa cosa, cioè quanto è bravo il business a far fruttare i soldi.\n\n"
        "**Fasce:** sopra il 15% buono, sopra il 20% eccellente, sotto il costo del capitale (circa 8-10%) l'azienda distrugge valore crescendo."),
    "Quick Ratio": (r"\frac{\mathrm{Cassa}+\mathrm{Titoli}+\mathrm{Crediti}}{\mathrm{Passivo\ corrente}}",
        "**Quick ratio (test acido)**\n\nCome il current ratio ma senza il magazzino, che non sempre si vende in fretta.\n\n"
        "**Lettura:** sopra 1 l'azienda paga i debiti a breve anche senza vendere le scorte; sotto 0,5 dipende da nuove entrate o finanziamenti."),
    "Net Debt": (r"\mathrm{Debito\ netto}=\mathrm{Debito}-\mathrm{Cassa}",
        "**Debito netto**\n\nIl debito che resterebbe usando tutta la cassa per ripagarlo. Negativo vuol dire più cassa che debiti (\"cassa netta\").\n\n"
        "**Uso:** diviso l'EBITDA dice in quanti anni di margine operativo si ripagherebbe."),
    "Cash": (None, "**Cassa e liquidità**\n\nI soldi disponibili subito, più gli investimenti a breve facilmente vendibili. Una cassa grande protegge nelle crisi ma, se non serve, rende poco."),
    "Total Debt": (None, "**Debito totale**\n\nTutti i prestiti e le obbligazioni, a breve e a lungo termine. Da solo dice poco: confrontalo con l'EBITDA (net debt/EBITDA) e con la cassa."),
    "Receivables T/O": (r"\frac{\mathrm{Ricavi}}{\mathrm{Crediti\ commerciali}}",
        "**Rotazione dei crediti**\n\nQuante volte all'anno l'azienda incassa i crediti verso i clienti. 365 diviso questo numero sono i giorni medi di incasso.\n\n"
        "**Campanello:** se cala molto mentre i ricavi crescono, l'azienda potrebbe vendere \"a credito\" per gonfiare i ricavi."),
    "Inventory T/O": (r"\frac{\mathrm{Costo\ del\ venduto}}{\mathrm{Magazzino}}",
        "**Rotazione del magazzino**\n\nQuante volte all'anno il magazzino viene venduto e ricomprato.\n\n"
        "**Campanello:** se rallenta, la merce resta invenduta: possibili sconti e svalutazioni in arrivo. Normale che sia bassa per macchinari, alta per alimentari."),
    "Revenue Growth": (r"g=\frac{\mathrm{Ricavi}_{trim}}{\mathrm{Ricavi}_{trim,\ anno\ prima}}-1",
        "**Crescita dei ricavi**\n\nDi quanto sono cresciuti i ricavi dell'ultimo trimestre rispetto allo stesso trimestre dell'anno prima.\n\n"
        "**Lettura:** conta la tendenza degli ultimi trimestri (accelera o rallenta?) più del singolo numero."),
    "Earnings Growth": (r"g_{utili}=\frac{\mathrm{Utile}_{trim}}{\mathrm{Utile}_{trim,\ anno\ prima}}-1",
        "**Crescita degli utili**\n\nCome la crescita dei ricavi, ma sull'utile.\n\n"
        "**Attenzione:** con una base di partenza bassa o una posta straordinaria esplode facilmente (+200%, +500%): NEXUS lo segnala nei controlli di coerenza."),
    "EPS Growth Fwd": (r"\frac{EPS_{fwd}}{EPS_{TTM}}-1",
        "**Crescita attesa dell'utile per azione**\n\nUtile atteso dagli analisti nei prossimi 12 mesi diviso quello degli ultimi 12.\n\n"
        "**Attenzione:** confronta un utile rettificato (stime) con uno contabile (passato): sulle aziende con molte acquisizioni il numero esce gonfiato."),
    "FCF/Net Income": (r"\frac{FCF}{\mathrm{Utile\ netto}}",
        "**Conversione dell'utile in cassa**\n\nQuanta parte dell'utile contabile diventa cassa vera.\n\n"
        "**Fasce:** intorno a 1 sano; sopra 1 ottimo (l'utile è prudente); stabilmente sotto 0,7 è un campanello: utili \"di carta\" o investimenti pesanti. "
        "Una plusvalenza una tantum lo abbassa senza che ci sia un problema."),
    "Operating Leverage": (r"\mathrm{Leva\ operativa}=\frac{\%\Delta EBIT}{\%\Delta\mathrm{Ricavi}}",
        "**Leva operativa**\n\nQuanto l'utile operativo amplifica le variazioni dei ricavi: con molti costi fissi, ogni euro di ricavi in più va quasi tutto in utile, e ogni euro in meno lo taglia.\n\n"
        "**In NEXUS:** è una stima a fasce basata sul margine operativo (sopra 25% alta, 10-25% media). Alta leva = più guadagno nelle fasi buone, più dolore in quelle cattive."),
    "Return 1W": (r"\frac{P_t}{P_{t-5}}-1", _R.format(t="Rendimento a 1 settimana")),
    "Return 1M": (r"\frac{P_t}{P_{t-21}}-1", _R.format(t="Rendimento a 1 mese")),
    "Return 3M": (r"\frac{P_t}{P_{t-63}}-1", _R.format(t="Rendimento a 3 mesi")),
    "Return 6M": (r"\frac{P_t}{P_{t-126}}-1", _R.format(t="Rendimento a 6 mesi")),
    "Return 12M": (r"\frac{P_t}{P_{t-252}}-1", _R.format(t="Rendimento a 12 mesi")),
    "YTD Return": (r"\frac{P_t}{P_{31/12}}-1", _R.format(t="Rendimento da inizio anno")),
    "52W High": (r"\max_{t-252<s\leq t}P_s", "**Massimo delle ultime 52 settimane**\n\nIl prezzo più alto dell'ultimo anno. Molti investitori lo guardano come riferimento psicologico: i titoli vicini ai massimi tendono, in media, a continuare a fare leggermente meglio (effetto momentum)."),
    "52W Low": (r"\min_{t-252<s\leq t}P_s", "**Minimo delle ultime 52 settimane**\n\nIl prezzo più basso dell'ultimo anno. Un titolo vicino ai minimi non è automaticamente \"a sconto\": spesso c'è un motivo. Per capire se è un ritracciamento sano usa NEXUS Flow."),
    "Dist. da 52W High": (r"\frac{P_t}{\max_{52s}P}-1",
        "**Distanza dal massimo di 52 settimane**\n\nQuanto è sceso il prezzo dal massimo dell'ultimo anno.\n\n"
        "**Attenzione:** un −30% su un titolo nervoso può essere normale, su uno tranquillo è un crollo. NEXUS Flow misura il calo in \"oscillazioni\" proprio per renderli confrontabili."),
}


# ════════ schede di NEXUS Flow e del portafoglio (titolo della scheda → formula, spiegazione) ════════
CARTE = {
    "Stato": (None,
        "**Stato del titolo**\n\n**Sano** vuol dire due cose insieme: la media degli ultimi 200 giorni sta salendo e il titolo ha guadagnato negli ultimi 12 mesi. "
        "Tutte le statistiche di NEXUS Flow (zona del minimo, analoghi, prove storiche) sono state calcolate **solo** su titoli sani: su un titolo non sano non valgono.\n\n"
        "**In ambra** se è sano ma il prezzo oggi è sotto la media lunga: il trend tiene, ma è sotto pressione."),
    "Calo dal massimo dei 3 mesi": (r"\frac{P_t}{\max_{63g}P}-1,\qquad d_t=\frac{\ln(P_t/P_{\max})}{\sigma_m}",
        "**Calo dal massimo dei 3 mesi**\n\nQuanto è sceso il prezzo dal punto più alto degli ultimi 63 giorni di borsa, in percentuale e in **oscillazioni** "
        "(il calo diviso quanto si muove di solito il titolo in un mese).\n\n"
        "**Perché le oscillazioni:** un −15% su un titolo tranquillo è eccezionale, su un titolo nervoso è ordinario. Il ritracciamento comincia sotto −1 oscillazione.\n\n"
        "Sotto trovi anche il calo dal massimo di un anno, per il quadro più ampio."),
    "Punteggio paura (0-7)": (r"\mathrm{Punteggio}=\mathrm{Paura}_{mercato}\ (0\!-\!5)+\mathrm{Paura}_{titolo}\ (0\!-\!2)",
        "**Punteggio paura**\n\nSomma la paura del mercato (le 5 condizioni del termometro: VIX in salita, VIX sopra la media, S&P in calo, VIX rovesciato, pochi titoli sopra la media) "
        "e quella del titolo (2 condizioni: chiusura nella parte bassa del range delle ultime 2 settimane, e prezzo molto sotto il minimo del mese).\n\n"
        "**Lettura:** da 3 in su c'è vendita forzata. Storicamente, comprare titoli sani in quei momenti ha reso di più nei mesi dopo, ma è il premio del mercato intero e arriva con più rischio."),
    "Posizione nella zona": (r"Z_q=C_0\,e^{-z_q\sigma_m}",
        "**Posizione nella zona del minimo**\n\nIn quale fascia della zona calibrata si trova il prezzo: **sopra la zona** (il calo è ancora poco), **inizio zona** (20-50%), "
        "**cuore della zona** (50-80%), **zona profonda** (80-90%), **oltre la zona** (sotto il 90%: raro).\n\n"
        "Le fasce dicono dove si è fermato il minimo vero nei ritracciamenti passati dei titoli sani. Non dicono quando comprare: dicono quanto può ancora fare male."),
    "Da investire": (None,
        "**Da investire**\n\nLa parte del capitale da mettere sui titoli scelti perché, nella media del 5% dei mesi peggiori, la perdita non superi il limite che hai impostato. "
        "Il resto resta in liquidità.\n\n**Esempio:** limite 10%, il portafoglio a parità di rischio perde in media il 20% nei mesi neri → investi metà."),
    "Mese nero atteso (5% peggiori)": (r"CVaR_{1m}^{95\%}=\mathbb{E}[r_{1m}\mid r_{1m}\leq VaR_{95\%}]",
        "**Mese nero atteso**\n\nLa perdita media nel 5% dei mesi peggiori degli ultimi 2 anni, con questi pesi e questa liquidità (CVaR a un mese). "
        "Per costruzione è uguale o inferiore al limite che hai scelto."),
    "Volatilità annua": (r"\sigma_p=\sqrt{w^{\top}\Sigma w}\cdot\sqrt{252}",
        "**Volatilità annua**\n\nQuanto oscilla il valore del portafoglio in un anno tipico. Circa due anni su tre il risultato sta entro più o meno questa percentuale dalla media.\n\n"
        "Sotto trovi la stessa misura con pesi uguali: se è più alta, la parità di rischio sta riducendo davvero il rischio."),
    "Titoli 'effettivi'": (r"N_{eff}=\frac{1}{\sum_i RC_i^2}",
        "**Titoli effettivi**\n\nQuanti titoli \"indipendenti\" vale davvero il portafoglio, guardando a quanto rischio porta ciascuno. Dieci titoli che si muovono tutti insieme valgono "
        "come due o tre. Più il numero si avvicina al numero di titoli, più il rischio è distribuito bene."),
    "Valore oggi": (None, "**Valore oggi**\n\nQuanto vale oggi il portafoglio in euro, ai prezzi di chiusura e al cambio del giorno. Sotto, quanto hai versato in tutto."),
    "Guadagno totale": (None,
        "**Guadagno totale**\n\nValore di oggi più vendite e dividendi incassati, meno tutto quello che hai versato. Include l'effetto del cambio.\n\n"
        "**Attenzione:** è lordo. Le tasse stimate (26% sul guadagno latente positivo) sono indicate a parte."),
    "Il tuo rendimento annuo (XIRR)": (r"\sum_k\frac{CF_k}{(1+XIRR)^{(t_k-t_0)/365}}=0",
        "**XIRR: il tuo rendimento annuo**\n\nIl rendimento annuo che hai ottenuto tu, tenendo conto di **quando** e **quanto** hai investito: un euro messo un mese fa conta meno di uno messo tre anni fa. "
        "È il tasso che rende zero la somma di tutti i versamenti, prelievi e del valore di oggi.\n\n"
        "È il numero giusto per confrontarti con un conto deposito o con un ETF comprato con le stesse date."),
    "Rendimento delle scelte (TWR)": (r"TWR=\prod_t\left(1+r_t\right)-1",
        "**TWR: rendimento ponderato nel tempo**\n\nIl rendimento delle tue scelte di titoli, come se tutti i soldi fossero stati dentro dall'inizio: elimina l'effetto di quando hai versato. "
        "È la misura con cui si giudicano i gestori.\n\n**XIRR contro TWR:** se l'XIRR è più alto, hai versato nei momenti giusti; se è più basso, hai versato prima di un calo."),
    "Giorno nero (5% peggiori)": (r"CVaR_{1g}^{95\%}",
        "**Giorno nero**\n\nLa perdita media nel 5% dei giorni peggiori, con i pesi di oggi sugli ultimi 2 anni, in euro e in percentuale. "
        "Ti dice cosa aspettarti, in media, in una giornata davvero brutta che capita circa una volta al mese."),
    "Mese nero (5% peggiori)": (r"CVaR_{1m}^{95\%}",
        "**Mese nero**\n\nLa perdita media nel 5% dei mesi peggiori (finestre di 21 giorni di borsa), con i pesi di oggi. È la domanda giusta da farsi prima di aumentare una posizione: "
        "\"se capita un mese così, quanto perdo?\"."),
    "Massima discesa (pesi di oggi, 2 anni)": (r"MDD=\min_t\left(\frac{V_t}{\max_{s\leq t}V_s}-1\right)",
        "**Massima discesa**\n\nLa caduta più profonda, dal punto più alto al punto più basso successivo, che avrebbe avuto il portafoglio di oggi negli ultimi 2 anni. "
        "È il dolore massimo già visto: il prossimo può essere peggiore."),
    "Probabilità di un calo ≥ 10% entro 6 mesi": (r"p_t=\frac{1}{1+e^{-(\beta_0+\beta\cdot x_t)}}",
        "**Probabilità di un calo profondo**\n\nStima della probabilità che l'S&P 500 scenda almeno del 10% sotto il prezzo di oggi nei prossimi 6 mesi, da VIX, credito, curva dei tassi, "
        "momentum e volatilità. Accanto vedi la media storica e quante volte la media è la stima di oggi. Non è un segnale per vendere: è un'indicazione di prudenza."),
    "Capacità di distinguere (AUC)": (r"AUC=\Pr\left(\hat p_{calo}>\hat p_{nessun\ calo}\right)",
        "**AUC**\n\nPresi a caso un giorno prima di un calo e uno no, la probabilità che il modello dia un rischio più alto al primo. 0,5 è come tirare una moneta, 1 è perfetto, "
        "sopra 0,7 è un modello utile. Misurata in avanti, su anni mai usati per allenarlo."),
    "Precisione contro la media": (r"BSS=1-\frac{\sum(\hat p-y)^2}{\sum(\bar y-y)^2}",
        "**Punteggio di Brier**\n\nDi quanto la stima del modello sbaglia meno del dire sempre la media storica. Positivo = il modello aggiunge informazione; zero o negativo = tanto vale usare la media."),
    "Ingrediente più forte": (None, "**Ingrediente più forte**\n\nL'indicatore con il peso più grande nel modello del termometro (variabili standardizzate, quindi i pesi sono confrontabili). Positivo = quando è alto, i cali profondi sono arrivati più spesso."),
    "Rendimento mediano a 3 mesi": (None, "**Rendimento mediano a 3 mesi**\n\nNei casi passati più simili a oggi (analoghi), il rendimento a 3 mesi che sta a metà: metà dei casi ha fatto meglio, metà peggio. Più robusto della media, che si fa trascinare dai casi estremi."),
    "Discesa massima mediana": (None, "**Discesa massima mediana**\n\nNei casi simili, quanto è sceso ancora il prezzo nel punto peggiore dei 3 mesi successivi (valore mediano). Serve a capire quanta pazienza serve dopo l'ingresso."),
    "Fascia 50% a 3 mesi": (None, "**Fascia 50%**\n\nL'intervallo in cui è finito il rendimento a 3 mesi nella metà centrale dei casi simili (dal 25° al 75° percentile)."),
    "Fascia 80% a 3 mesi": (None, "**Fascia 80%**\n\nL'intervallo in cui è finito il rendimento a 3 mesi in 8 casi simili su 10 (dal 10° al 90° percentile). È tarato: sui dati di verifica la copertura reale è stata controllata."),
    "Probabilità di salire a 3 mesi": (None, "**Probabilità di salire**\n\nLa quota di casi simili in cui il titolo era più in alto dopo 3 mesi. Compare solo quando il modello ha dimostrato, sui dati di verifica, di distinguere meglio del caso: altrimenti è nascosta di proposito."),
}


GUIDA_LAB = [
    ("Studio d'evento",
     "**Cosa misura.** Prendo tutti i giorni in cui è scattato un segnale su un titolo sano e guardo cosa è successo dopo (5, 10, 21, 63 giorni). "
     "Lo confronto con giorni **qualsiasi dello stesso ritracciamento**, cioè con chi è entrato a caso nella stessa zona.\n\n"
     "**Perché il confronto conta.** Dopo un calo i titoli sani in media risalgono comunque: senza il confronto si scambierebbe questo per merito del segnale.\n\n"
     "**Intervalli.** Le barre sono intervalli al 95% calcolati ricampionando interi **mesi** (bootstrap a blocchi): i segnali dello stesso mese non sono indipendenti, "
     "perché arrivano tutti insieme nei momenti di paura."),
    ("Distribuzioni (violini)",
     "**Cosa mostrano.** Non solo la media ma tutta la forma dei rendimenti dopo il segnale: quanto spesso si guadagna, quanto grandi sono le perdite peggiori.\n\n"
     "**Come si legge.** La parte larga è dove cadono più casi; le code lunghe sono gli esiti rari. Due violini con la stessa media ma code diverse sono rischi diversi."),
    ("Orizzonti e stabilità anno per anno",
     "**Orizzonti.** Il vantaggio (o svantaggio) del segnale rispetto all'entrata casuale, a 5, 10, 21 e 63 giorni.\n\n"
     "**Anno per anno.** Lo stesso confronto, separato per anno. Un segnale vero funziona nella maggior parte degli anni; se il risultato medio viene da uno o due anni "
     "eccezionali (per esempio il 2020), non è affidabile."),
    ("Monte Carlo del metodo",
     "**Cosa simula.** Migliaia di anni possibili ricostruiti pescando mesi veri della storia (interi, per non spezzare i periodi di crisi), applicando le regole "
     "di ingresso e uscita e le tasse al 26%.\n\n**Come si legge.** Il ventaglio mostra quanto può variare il risultato per pura fortuna: se la fascia centrale "
     "include lo zero, il risultato medio non è distinguibile dal caso."),
    ("Calibrazione della zona",
     "**Cosa verifica.** Se la zona del minimo dice \"in 8 casi su 10 il minimo resta sopra questo livello\", controllo che sui dati veri succeda davvero circa 8 volte su 10.\n\n"
     "**Come si legge.** I punti vicini alla diagonale = zona onesta. Sopra la diagonale la zona è troppo prudente, sotto è troppo ottimista."),
    ("Fattori di Fama-French",
     "**Il problema.** Un segnale può sembrare buono solo perché compra sempre lo stesso tipo di titoli (piccoli, economici, saliti di recente) che in quel periodo "
     "andavano bene per conto loro.\n\n**La verifica.** Regressione dei rendimenti del portafoglio dei segnali sui fattori di mercato, dimensione, valore, redditività, "
     "investimento e momentum (dati della libreria di Kenneth French), con errori di Newey-West che tengono conto delle code e dei giorni consecutivi.\n\n"
     "**Come si legge.** L'**alfa** è quello che resta dopo aver tolto i fattori: è il vero merito del segnale. Se il suo intervallo comprende lo zero, il merito non è dimostrato."),
    ("Sharpe deflazionato",
     "**Il problema.** Provando migliaia di regole, prima o poi una sembra ottima per caso.\n\n**La correzione** (Bailey e López de Prado, 2014) calcola la "
     "probabilità che lo Sharpe osservato sia vero tenendo conto di **quante prove** sono state fatte (qui 4.000), della lunghezza dei dati e delle code grasse.\n\n"
     "**Come si legge.** Sopra il 95% il risultato regge; sotto, è compatibile con la fortuna di aver provato tante varianti."),
    ("Analoghi",
     "**Cosa fa.** Cerca nella storia i 250 casi più simili a oggi su 12 caratteristiche (calo, volatilità, paura, momentum…) e guarda cosa è successo dopo.\n\n"
     "**Onestà.** Le distanze sono state tarate su anni diversi da quelli di verifica (2013-2018 per tarare, dal 2019 per verificare). La probabilità di salire "
     "compare solo se, su quei dati mai visti, ha battuto il semplice \"dire sempre la media\" (punteggio di Brier)."),
]

STRATEGIE = (
    "**Cosa confronta.** Quattro modi di investire **gli stessi 1.000 € al mese** nell'S&P 500 (dividendi inclusi), su **tutti** i periodi di 5 anni dal 1994, "
    "uno ogni 6 mesi. La liquidità in attesa rende il tasso dei titoli di Stato a 3 mesi.\n\n"
    "- **Subito**: ogni mese investi tutto.\n"
    "- **70/30**: investi il 70%, il 30% aspetta un giorno di paura (punteggio ≥ 2); se in 3 mesi non arriva, lo investi comunque.\n"
    "- **Aspetto la paura**: tutto aspetta la paura, senza scadenza.\n"
    "- **Prudente col rischio**: tieni il 30% in liquidità quando il termometro dice rischio alto.\n\n"
    "**Come si legge.** \"Batte investo subito\" è la quota di periodi in cui la strategia ha finito con più soldi. La differenza media è in punti "
    "percentuali sui versamenti. Un numero sotto il 50% vuol dire che, nella maggior parte dei periodi, aspettare è costato.\n\n"
    "**Il motivo.** Il mercato sale in media: ogni mese in liquidità è un mese di crescita perso, e i momenti di paura non arrivano abbastanza spesso da compensare.\n\n"
    "**Limiti.** È l'indice intero, non i singoli titoli; non conta commissioni e tasse diverse tra le strategie.")

SORRISO = (
    "**In una frase.** È una fetta della superficie di volatilità: una sola scadenza, vista di lato.\n\n"
    "**I punti** sono i prezzi veri delle opzioni (trasformati in volatilità implicita), la **linea** è il modello SSVI. La linea verticale tratteggiata è il prezzo atteso a quella scadenza.\n\n"
    "**Come si legge.** Se il sorriso è più alto a sinistra, le protezioni contro il calo costano più delle scommesse sul rialzo: il mercato teme di più la discesa "
    "(è la normalità per le azioni). Più la curva è piegata, più il mercato si aspetta movimenti estremi rispetto a una campana normale.\n\n"
    "**Controllo qualità.** Punti lontani dalla linea sono prezzi vecchi o opzioni poco scambiate: per questo il modello li liscia invece di seguirli.")
