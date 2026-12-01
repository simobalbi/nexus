"""Testi delle carte-guida delle schede di Analisi titolo (ex glossario)."""
GUIDE = {'analisti': [('Eventi in arrivo',
               '- **Prossima trimestrale** e giorni mancanti.\n'
               '- **Movimento atteso dalle opzioni** = prezzo dello **straddle at-the-money** (call + put con strike più vicino al prezzo) sulla prima '
               'scadenza\n'
               'dopo la trimestrale, diviso il prezzo. È il movimento (in su **o** in giù) che il mercato sta pagando per proteggersi: se lo straddle costa\n'
               "l'8%, il titolo deve muoversi più dell'8% perché chi lo compra guadagni.\n"
               '- **Volatilità implicita ATM** e il movimento a 1σ fino a scadenza (IV × √(giorni/365)).\n'
               '- **Reazione media alle trimestrali** = variazione dalla chiusura prima della trimestrale a quella dopo, in valore assoluto, sulle ultime '
               'uscite.\n'
               'Se le opzioni prezzano molto più della media storica, il mercato si aspetta una trimestrale "calda"; molto meno, una sorpresa farebbe più '
               'male.\n'
               "- **Stacco del dividendo (ex-date)**: chi compra da quel giorno in poi non riceve il prossimo dividendo; il prezzo scende circa dell'importo."),
              ('Stime e revisioni',
               'La **direzione delle stime** è uno dei motori più affidabili del prezzo nel breve-medio periodo (earnings revision momentum): i titoli con '
               'stime in\n'
               'aumento tendono a fare meglio di quelli con stime in calo.\n'
               '- **EPS stimato** per trimestre in corso, prossimo trimestre, anno in corso e prossimo, con la **forchetta** (stima più bassa e più alta).\n'
               '- **Δ 30 / 90 giorni**: di quanto è cambiata la stima media. Il grafico mostra il percorso negli ultimi 90 giorni.\n'
               '- **Revisioni 30 giorni**: quanti analisti hanno alzato ▲ o abbassato ▼ la stima.\n'
               '- **Indice di revisione** = (alzate − abbassate) ÷ totale. Sopra +20% momentum degli utili positivo, sotto −20% negativo.'),
              ('Sorprese sugli utili',
               'Stima contro utile effettivo delle ultime trimestrali, con la **sorpresa %** e la **reazione del prezzo** (rombi gialli). Le aziende grandi\n'
               'battono le stime il 70-80% delle volte (le guidance sono prudenti apposta): conta **di quanto** e **come reagisce il prezzo**. Se batte '
               'sempre\n'
               'ma il prezzo scende, il mercato si aspettava già di più (il "whisper number").'),
              ('Target e raccomandazioni',
               'Target minimo, medio, mediano e massimo a 12 mesi contro il prezzo, numero di analisti e giudizio medio (1 = strong buy, 5 = strong sell).\n'
               'I target sono storicamente ottimisti e inseguono il prezzo: usali come termometro del sentiment, non come previsione. Gli **upgrade e\n'
               'downgrade** recenti mostrano chi ha cambiato idea e in che direzione.'),
              ('Posizionamento',
               '- **Short interest / flottante**: quota di azioni vendute allo scoperto (scommesse al ribasso). Sopra 10% è alto.\n'
               '- **Giorni per ricoprire** (short ratio) = azioni short ÷ volume medio giornaliero. Sopra 5 giorni, una buona notizia può innescare uno\n'
               '**short squeeze** (i ribassisti devono ricomprare tutti insieme).\n'
               '- **Variazione dello short sul mese**: in calo = i ribassisti si ritirano.\n'
               '- **Istituzionali e insider**: quota posseduta da fondi/ETF e da management e consiglio. La tabella dei primi istituzionali mostra anche chi '
               'ha\n'
               "aumentato o ridotto la posizione nell'ultimo trimestre.\n"
               '- **Insider negli ultimi 6 mesi**: acquisti, vendite e saldo. Le vendite sono spesso programmate (piani 10b5-1, tasse sulle stock option) e\n'
               'pesano poco; gli **acquisti con soldi propri**, soprattutto di più dirigenti insieme, sono il segnale che conta.')],
 'capitale': [("Un'azienda che genera cassa può: **reinvestirla** (capex, acquisizioni), **restituirla** (dividendi, riacquisti) o **ridurre il debito**.",
               "Come lo fa dice molto sulla qualità del management e sul rendimento futuro per l'azionista."),
              ('Quanto restituisce agli azionisti',
               '- **Dividend yield** = dividendi degli ultimi 12 mesi ÷ prezzo.\n'
               '- **Buyback yield netto** = (riacquisti − nuove azioni emesse) ÷ capitalizzazione, media degli ultimi 3 anni (i riacquisti sono irregolari).\n'
               '- **Shareholder yield** = dividend yield + buyback yield netto: il rendimento "in contanti" totale per l\'azionista. Meb Faber lo considera '
               'più\n'
               'completo del solo dividendo, perché molte aziende (soprattutto USA) restituiscono più con i riacquisti che con le cedole.\n'
               '- **Riduzione del debito / capitalizzazione**: anche ripagare debito trasferisce valore agli azionisti.\n'
               "- **FCF yield** = free cash flow ÷ capitalizzazione: quanto rende l'azienda in cassa al prezzo attuale."),
              ('Sostenibilità del dividendo',
               "- **Payout su free cash flow** (3 anni): sotto 70% sostenibile, 70-100% poco margine, sopra 100% l'azienda paga più di quanto genera.\n"
               "- **Payout su utile**: il classico, ma meno affidabile (l'utile non è cassa).\n"
               '- **Distribuzione totale / FCF**: dividendi + riacquisti. Sopra 100% vuol dire che si indebita o consuma cassa per pagarli.\n'
               '- **Anni di aumenti consecutivi** e **tagli**: la storia dice quanto il management tiene al dividendo.\n'
               '- **Crescita del dividendo a 5 e 10 anni** (tasso annuo composto).'),
              ('Investimenti, diluizione e leva',
               "- **Capex / ammortamenti**: sopra 1,2× l'azienda investe per crescere; intorno a 1× mantiene; sotto 0,8× sta sotto-investendo (aumenta il\n"
               'free cash flow oggi a scapito del futuro).\n'
               '- **Capex / ricavi**: intensità di capitale del business.\n'
               '- **Riacquisti contro compensi in azioni**: se i riacquisti sono simili alle SBC, servono solo a compensare la diluizione; il numero di '
               'azioni\n'
               'non scende e il "rendimento" dei buyback è illusorio.\n'
               '- **Debito netto / EBITDA**: anni di margine operativo lordo per ripagare il debito netto. Negativo = più cassa che debito; sopra 2,5× '
               'attenzione.'),
              ('I grafici',
               "- **Usi della cassa anno per anno** contro il cash flow operativo (linea bianca): se le barre superano la linea, l'azienda usa debito o "
               'cassa.\n'
               '- **Cascata degli ultimi 4 anni**: dal cash flow operativo, voce per voce, fino a quanto resta.\n'
               '- **Dividendo per azione** per anno completo con la crescita, e **debito netto / EBITDA** nel tempo.')],
 'dcf': [("L'idea in una frase",
          "Un'azienda vale **la somma di tutta la cassa che genererà in futuro, riportata a oggi**. Un euro tra dieci anni vale meno di un euro oggi,\n"
          'perché oggi lo potresti investire: per questo i flussi futuri vengono "scontati" con un tasso, il **WACC**.'),
         ('Il modello in NEXUS (FCFF a due fasi, stile Damodaran)',
          'NEXUS non proietta il free cash flow di oggi con una crescita fissa (il metodo vecchio, molto fragile): ricostruisce la cassa dai suoi **driver**.\n'
          '\n'
          '| Passo | Formula | Da dove viene il dato |\n'
          '|---|---|---|\n'
          "| Ricavi | Ricavi TTM × (1 + g) anno per anno | g anni 1-2 = consenso degli analisti; dal 3° anno l'extra-crescita decade con persistenza φ fino "
          "alla crescita perpetua entro l'anno 10 |\n"
          "| Margine operativo | dal margine attuale verso un **margine obiettivo** in 5 anni | obiettivo = 80% attuale + 20% mediana storica; se l'azienda è "
          'ciclica, 50/50; se è in perdita, margine tipico del settore |\n'
          '| Tasse | NOPAT = EBIT × (1 − aliquota) | aliquota effettiva che converge al 25% marginale in 10 anni |\n'
          "| Reinvestimento | ΔRicavi ÷ Sales-to-Capital | quanti ricavi in più produce ogni euro investito (storico dell'azienda) |\n"
          "| Free cash flow (FCFF) | NOPAT − reinvestimento | i compensi in azioni sono già un costo nell'EBIT: non si sommano |\n"
          "| Valore terminale | NOPAT₁₁ × (1 − g/ROIC) ÷ (WACC − g) | oltre l'anno 10 l'azienda cresce a g e reinveste quanto serve per quel ROIC |\n"
          '| Valore per azione | (EV − debito + cassa − minoranze) ÷ azioni | sconto a metà anno |\n'
          '\n'
          "**ROIC terminale.** Un'azienda con un vantaggio competitivo può guadagnare più del suo costo del capitale anche nel lungo periodo, ma il vantaggio\n"
          'si erode: NEXUS assume un ROIC terminale **a metà strada** tra il ROIC attuale (massimo 40%) e il WACC. Più alto il ROIC terminale, meno cassa '
          'serve\n'
          "reinvestire per crescere, più vale l'azienda."),
         ("Il WACC: quanto rende chi finanzia l'azienda",
          "- **Costo dell'equity** = risk-free + beta corretto × premio per il rischio azionario (4,5%).\n"
          '- **Beta corretto (Blume)** = 0,67 × beta storico + 0,33: i beta estremi tendono a tornare verso 1 nel tempo.\n'
          '- **Costo del debito** = interessi pagati ÷ debito (limitato tra risk-free +0,5% e +6%), al netto delle tasse.\n'
          '- **Pesi** = valore di mercato di azioni e debito. Il WACC è limitato tra 6% e 15%; negli anni 6-10 e nel terminale si sposta a metà strada verso '
          "il WACC di un'azienda matura\n"
          "(beta 1), perché crescendo e maturando il rischio dell'azienda si avvicina a quello del mercato."),
         ('Il tasso privo di rischio dipende dalla valuta del bilancio',
          "I flussi di cassa e il tasso di sconto devono essere **nella stessa valuta**. Un'azienda coreana che fattura in won va scontata con il rendimento\n"
          'dei titoli di Stato coreani, non con il Treasury americano: altrimenti si mescolano inflazioni diverse.\n'
          '- Bilanci in **dollari** (o dollari di Hong Kong, agganciati al dollaro): Treasury USA a 10 anni in tempo reale.\n'
          '- **Euro, sterlina, yen, franco svizzero, dollaro canadese e australiano, won, corone scandinave, peso messicano**: rendimento del titolo di Stato\n'
          'a 10 anni del paese (aggiornato a ottobre 2026; per l\'euro il Bund tedesco, il riferimento "senza rischio" dell\'area euro).\n'
          '- Altre valute: Treasury USA con un avviso, perché il risultato è meno affidabile.\n'
          "- La **crescita perpetua** (2,5%) non può superare il risk-free della valuta: in franchi svizzeri, per esempio, scende sotto l'1%."),
         ('Monte Carlo: 5.000 futuri possibili invece di uno',
          'Nessuno conosce la crescita o i margini futuri. NEXUS estrae **5.000 combinazioni** di 7 driver (crescita, persistenza, margine obiettivo,\n'
          'sales-to-capital, WACC, crescita perpetua, ROIC terminale) **correlati tra loro** (copula gaussiana): per esempio crescita alta tende ad andare\n'
          'con margini alti, WACC alto con crescita perpetua più bassa. Ogni combinazione dà un fair value: il risultato è una **distribuzione**.\n'
          '\n'
          '- **Fair value mediano**: metà degli scenari sta sopra, metà sotto.\n'
          '- **Scenari nominati** (Bear estremo … Bull estremo): i percentili 5, 15, 30, 50, 70, 85, 95.\n'
          '- **Probabilità di sottovalutazione**: quota degli scenari in cui il fair value supera il prezzo. È la base del blutto:\n'
          '≥70% sottovalutato · 55-70% leggermente · 45-55% in linea · 30-45% leggermente sopravvalutato · <30% sopravvalutato.'),
         ('Gli orizzonti (oggi, 1, 3, 5, 10 anni) e le linee che partono dal prezzo',
          "Il valore intrinseco cresce nel tempo (l'azienda accumula cassa), ma il **prezzo** non lo raggiunge subito: lo scarto tra prezzo e valore si "
          'chiude\n'
          'gradualmente. NEXUS assume che lo scarto **si dimezzi in 2,5 anni** (mean reversion della mispricing, coerente con gli studi su value e\n'
          'analisti). Per questo ogni linea parte dal prezzo di oggi e si avvicina al proprio fair value con il passare del tempo.'),
         ('Strumenti di controllo',
          '- **Reverse DCF**: quale crescita sta già "prezzando" il mercato al prezzo attuale. Se serve una crescita irrealistica, il titolo è caro.\n'
          '- **Tornado**: quanto si muove il fair value se ogni driver va al suo 10° o 90° percentile, uno alla volta. I driver in cima sono quelli su cui\n'
          'vale la pena ragionare.\n'
          '- **Tabella di sensitività**: fair value per combinazioni di WACC e crescita perpetua.'),
         ('Quando non fidarsi',
          '- **Banche e assicurazioni**: il debito è la loro materia prima, il FCFF non ha senso → il DCF Pro non si applica.\n'
          "- **Aziende in perdita**: il margine obiettivo è un'ipotesi di settore, l'incertezza è enorme (lo vedi dall'ampiezza del ventaglio).\n"
          '- **Cicliche** (semiconduttori, materie prime, auto): i margini di oggi possono essere un picco o un minimo; NEXUS li normalizza verso la media '
          'del\n'
          'ciclo, ma il momento del ciclo resta la variabile chiave.\n'
          '- **ADR e titoli con bilancio in valuta diversa dal prezzo**: i flussi sono convertiti al cambio corrente, che può cambiare.')],
 'grafici': [('Prezzo, Volumi e Medie Mobili',
              "**Cosa mostra:** l'andamento del prezzo con le medie mobili a 50 e 200 giorni e i volumi scambiati.\n"
              '\n'
              '**Come leggerlo:**\n'
              '- **Prezzo sopra la MA200**: trend di lungo periodo rialzista. Sotto: ribassista.\n'
              '- **MA50 che incrocia la MA200 dal basso** ("golden cross"): spesso citato come segnale rialzista; l\'opposto è il "death cross". Sono segnali '
              'molto noti e per questo poco predittivi da soli.\n'
              '- **Volumi alti in un movimento**: il movimento è sostenuto da molti partecipanti ed è più "credibile". Un rialzo con volumi in calo è più '
              'fragile.\n'
              '\n'
              '**Cosa cercare:** la distanza del prezzo dalla MA200. Oltre il +30-40% il titolo è molto "esteso" rispetto alla sua media e le correzioni '
              'tendono a essere più ampie.'),
             ('Multipli Storici (P/E, EV/EBITDA, P/Sales, P/FCF, FCF Yield, Earnings Yield)',
              '**Cosa mostra:** come è cambiato nel tempo il multiplo selezionato, con media, mediana e valore attuale.\n'
              '\n'
              '**Come leggerlo:**\n'
              '- **Linea bianca (attuale) sotto la mediana**: il titolo oggi costa meno del solito rispetto alla sua storia.\n'
              '- **Percentile**: "P/E al 20° percentile" significa che solo nel 20% dei giorni passati il titolo era più economico di oggi.\n'
              '- Per i **rendimenti** (FCF Yield, Earnings Yield) la lettura è opposta: più alto = più economico.\n'
              '\n'
              '**Cosa cercare:** confronta sempre il titolo **con se stesso**. Un P/E di 25 può essere caro per una banca e economico per un software.\n'
              '\n'
              '**Attenzione:** per le aziende cicliche (es. semiconduttori di memoria) il P/E esplode quando gli utili toccano il minimo del ciclo: un P/E '
              'altissimo può paradossalmente coincidere con il momento migliore per comprare, e uno bassissimo con il picco del ciclo.'),
             ('Margini Storici',
              '**Cosa mostra:** margine lordo, operativo, netto e FCF negli ultimi anni.\n'
              '\n'
              '**Come leggerlo:**\n'
              "- Le linee devono stare **in ordine**: lordo > operativo > netto. Se l'operativo supera il lordo è un errore nei dati della fonte.\n"
              "- **Margini in salita**: l'azienda guadagna più su ogni euro venduto — potere di prezzo o economie di scala.\n"
              '- **Distanza tra margine netto e FCF**: se il FCF è molto sotto il netto, gli utili non si trasformano in cassa (investimenti alti o crediti '
              'che crescono).\n'
              '\n'
              '**Cosa cercare:** la **stabilità** del margine lordo. È il segno più affidabile di un vantaggio competitivo.'),
             ('Crescita dei Ricavi YoY',
              "**Cosa mostra:** a sinistra la crescita di ogni trimestre rispetto allo stesso trimestre dell'anno prima; a destra i ricavi trimestrali con la "
              'linea di tendenza.\n'
              '\n'
              '**Come leggerlo:**\n'
              "- Il confronto con lo stesso trimestre dell'anno prima elimina la **stagionalità** (es. il Natale per il retail).\n"
              "- **Barre che crescono**: la crescita accelera. **Barre che si accorciano** pur restando verdi: l'azienda cresce ancora, ma sempre meno.\n"
              '\n'
              '**Cosa cercare:** la **decelerazione**. Il mercato punisce più una crescita che rallenta che una crescita bassa ma stabile.'),
             ('FCF Yield Storico',
              "**Cosa mostra:** quanta cassa libera generava l'azienda in rapporto al prezzo, nel tempo.\n"
              '\n'
              '**Come leggerlo:** più alto = più economico. Se la linea attuale è sopra la media storica, oggi paghi meno del solito per ogni euro di cassa '
              'generata.\n'
              '\n'
              '**Cosa cercare:** valori ai massimi storici in aziende con FCF stabile sono spesso occasioni. Nelle aziende cicliche il FCF oscilla molto, e un '
              'FCF Yield alto può riflettere un picco temporaneo.'),
             ('ROIC vs WACC',
              '**Cosa mostra:** per ogni anno, il rendimento sul capitale investito (barre) confrontato con il costo del capitale (linea tratteggiata).\n'
              '\n'
              '**Come leggerlo:**\n'
              "- **Barra blu sopra la linea**: quell'anno l'azienda ha creato valore — ogni euro investito ha reso più di quanto costa.\n"
              '- **Barra rossa sotto la linea**: ha distrutto valore, anche se magari era in utile.\n'
              '\n'
              "**Cosa cercare:** **quanti anni su quanti** il ROIC supera il WACC. Un'azienda che lo fa quasi sempre ha un vantaggio competitivo durevole."),
             ('DuPont — I 3 driver del ROE',
              '**Cosa mostra:** scompone il ROE in tre fattori che si moltiplicano tra loro: **ROE = Margine netto × Rotazione degli asset × Leva '
              'finanziaria**.\n'
              '\n'
              '**Come leggerlo:**\n'
              '- **Margine netto**: quanto utile resta su ogni euro di ricavi (profittabilità).\n'
              '- **Rotazione degli asset**: quanti euro di ricavi genera ogni euro di attivo (efficienza).\n'
              "- **Leva**: quanto l'azienda usa il debito (attivo ÷ patrimonio netto).\n"
              '\n'
              '**Cosa cercare:** **da dove viene** il ROE. Un ROE alto dovuto a margini o efficienza è di qualità; un ROE alto dovuto soprattutto alla leva è '
              'più rischioso, perché in una crisi il debito amplifica le perdite. Il prodotto dei tre fattori deve coincidere con il ROE contabile: se la '
              'differenza è grande, i dati provengono da periodi diversi.'),
             ('Cascata del Free Cash Flow (Waterfall)',
              "**Cosa mostra:** come si passa dalla cassa generata dall'attività operativa alla cassa libera, sottraendo gli investimenti.\n"
              '\n'
              "**Come leggerlo:** ogni barra aggiunge o toglie un pezzo. L'ultima barra è il FCF: i soldi davvero disponibili per dividendi, riacquisti di "
              'azioni o riduzione del debito.\n'
              '\n'
              '**Cosa cercare:** il peso degli **investimenti (capex)**. Capex molto alti possono significare crescita futura (positivo) o un business che '
              'richiede investimenti continui solo per restare in piedi (negativo).'),
             ('EV/EBITDA Storico',
              '**Cosa mostra:** il multiplo EV/EBITDA nel tempo. È il multiplo più usato nelle acquisizioni perché tiene conto anche del debito.\n'
              '\n'
              '**Come leggerlo:** come i multipli storici — sotto la media = più economico del solito.\n'
              '\n'
              '**Cosa cercare:** confronti tra aziende con livelli di debito molto diversi, dove il P/E sarebbe fuorviante.'),
             ('FCF vs Utile Netto',
              '**Cosa mostra:** utile contabile e cassa libera anno per anno.\n'
              '\n'
              '**Come leggerlo:** le due barre dovrebbero essere simili. Se il FCF è stabilmente più basso dell\'utile, gli utili "sulla carta" non diventano '
              'soldi veri.\n'
              '\n'
              "**Cosa cercare:** un FCF costantemente inferiore all'utile per più anni è uno dei segnali d'allarme contabili più affidabili (Sloan, 1996)."),
             ('Earnings Surprise',
              "**Cosa mostra:** per ogni trimestrale, l'utile reale confrontato con la stima degli analisti.\n"
              '\n'
              "**Come leggerlo:** barra positiva = l'azienda ha battuto le attese. Il prezzo reagisce alla **sorpresa**, non al risultato assoluto.\n"
              '\n'
              '**Cosa cercare:** aziende che battono le stime **con regolarità** — segno di guidance prudente e business prevedibile. Una serie di sorprese '
              'negative indica problemi o un management troppo ottimista.'),
             ('Score Trend',
              '**Cosa mostra:** lo score NEXUS approssimato anno per anno, con la linea di tendenza.\n'
              '\n'
              "**Come leggerlo:** non conta solo il valore di oggi, ma la **direzione**. Un'azienda con score 60 in salita costante può essere più "
              'interessante di una con 75 in discesa.\n'
              '\n'
              '**Cosa cercare:** pendenza della linea di tendenza e coerenza tra le metriche (ROIC, margini, debito che migliorano insieme).'),
             ('Range Predittivo (scheda Previsione)',
              '**Cosa mostra:** con quale probabilità il prezzo si troverà entro certi livelli tra 15, 30 e 60 giorni.\n'
              '\n'
              '**Come leggerlo:**\n'
              '- **Cono**: le fasce più scure sono i range più stretti e meno sicuri (50%), quelle più chiare i più larghi e sicuri (95%).\n'
              '- **Distribuzione a fasce**: la probabilità che il prezzo finisca in ciascun intervallo di variazione; ogni colonna somma a 100%.\n'
              "- **Copertura reale nel backtest**: quante volte, in passato, il prezzo è finito davvero nel range dichiarato. Vicina all'80% per il range 80% "
              '= ci si può fidare.\n'
              '\n'
              '**Cosa cercare:** non la direzione — il modello è volutamente neutrale — ma **quanto si può muovere il titolo**. Serve per capire se un '
              'obiettivo è realistico, dove mettere uno stop fuori dal normale "rumore" e quanto investire in base al rischio.')],
 'overview': [('Ricerca per nome',
               'Puoi scrivere il **nome** della società invece del ticker ("SK Hynix", "Ferrari", "ASML"): NEXUS cerca su Yahoo e propone i titoli trovati con '
               'la\n'
               'borsa di quotazione. Se scrivi un ticker che non esiste, ti suggerisce i più simili.\n'
               '\n'
               '**Suffissi di borsa utili:** `.MI` Milano · `.DE` Xetra · `.PA` Parigi · `.AS` Amsterdam · `.L` Londra · `.SW` Svizzera · `.KS` Corea (KOSPI) '
               '·\n'
               '`.KQ` Corea (KOSDAQ) · `.T` Tokyo · `.HK` Hong Kong · `.TW` Taiwan · `.TO` Toronto · `.AX` Australia · `.ST` Stoccolma · `.CO` Copenaghen.'),
              ('Valute',
               'Tutti i prezzi sono mostrati nella **valuta di quotazione** del titolo (₩ per Seoul, € per Milano, ¥ per Tokyo…). Attenzione a:\n'
               '- **pence (GBp)**: molti titoli di Londra sono quotati in centesimi di sterlina (100 GBp = 1 £);\n'
               "- **bilancio in valuta diversa dal prezzo** (ADR, titoli quotati all'estero): NEXUS converte i dati di bilancio al cambio corrente nel DCF e "
               'lo\n'
               'segnala; i multipli di Yahoo in questi casi possono essere incoerenti.'),
              ('Indicatore di qualità dei dati',
               "Accanto all'intestazione c'è un indicatore **Dati completi / parziali / scarsi** con la percentuale di completezza (quanti dei dati che "
               'servono a\n'
               'NEXUS sono presenti, pesati per importanza) e il numero di avvisi. I controlli di coerenza segnalano:\n'
               '- margine operativo superiore al margine lordo (impossibile: errore di Yahoo, il DCF lo ricalcola);\n'
               '- EBITDA margin sopra il margine lordo (possibile se gli ammortamenti stanno nel costo del venduto, come nei semiconduttori);\n'
               '- dividend yield in formato sbagliato (Yahoo a volte lo dà già in percentuale: NEXUS lo corregge);\n'
               "- prezzo corrente molto diverso dall'ultima chiusura dello storico (split o dato vecchio);\n"
               '- P/E incoerente con prezzo ÷ EPS, capitalizzazione incoerente con azioni × prezzo;\n'
               '- bilancio annuale più vecchio di 500 giorni, meno di 4 anni di bilanci, meno di un anno di prezzi;\n'
               '- variazioni anomale dei ricavi (acquisizioni, scorpori o errori di scala).'),
              ('Il Sistema di Scoring Assoluto di NEXUS',
               'NEXUS assegna a ogni titolo un **punteggio da 0 a 100** per ciascun pilastro (Quality, Value, Profitability, Momentum, Low Volatility) e un '
               '**punteggio finale** che li combina con pesi diversi.'),
              ('I 5 Pilastri e i loro pesi (default)',
               '| Pilastro | Peso | Logica |\n'
               '|----------|------|--------|\n'
               '| Quality | 30% | Il fattore più robusto e persistente nel tempo |\n'
               '| Value | 25% | Il prezzo pagato determina il rendimento futuro |\n'
               '| Profitability | 20% | Cattura la qualità del business in modo complementare |\n'
               '| Momentum | 15% | Funziona empiricamente ma è volatile — peso conservativo |\n'
               '| Low Volatility | 10% | Anomalia documentata ma contestata — peso basso |\n'
               '\n'
               '**I pesi cambiano per settore:** Technology sovrappesa Profitability e Momentum; Financials sovrappesa Value; Healthcare sovrappesa Quality.'),
              ('Come si calcola il punteggio assoluto',
               "Per ogni metrica, il valore dell'azienda viene confrontato con **soglie settoriali calibrate**:\n"
               '- Soglia eccellente → 100 punti\n'
               '- Soglia buona → 75 punti  \n'
               '- Soglia media → 50 punti\n'
               '- Soglia scarsa → 25 punti\n'
               '- Sotto la soglia scarsa → 0-25 punti (interpolato)\n'
               '\n'
               'Per le metriche "inverse" (P/E, debito ecc.) la logica è ribaltata: meno è meglio.'),
              ('Interpretazione del punteggio finale',
               '| Score | Segnale | Significato |\n'
               '|-------|---------|-------------|\n'
               '| ≥75 | FORTE BUY | Eccellente su tutti i fronti |\n'
               '| 60-75 | BUY | Buona qualità complessiva |\n'
               '| 45-60 | NEUTRALE | Nella media, nessun segnale chiaro |\n'
               '| 30-45 | DEBOLE | Sotto la media, attenzione |\n'
               '| <30 | EVITA | Debole su più fronti |\n'
               '\n'
               "**Importante:** il punteggio è assoluto (basato su soglie fisse per settore), non relativo ai peer. Un punteggio di 80 significa che l'azienda "
               'è eccellente rispetto agli standard del suo settore — non rispetto agli altri titoli nella tua lista.')],
 'peer': [('Peer automatici',
           'Quando apri un titolo, NEXUS propone già i concorrenti: le principali società della **stessa industria** secondo la classificazione di Yahoo\n'
           '(per esempio Micron → Nvidia, Broadcom, AMD, Qualcomm…). Se Yahoo non risponde usa una mappa delle industrie più comuni o il settore.\n'
           'Puoi sempre modificare la lista a mano.'),
          ('Watchlist',
           'I titoli che segui, salvati in `data/watchlist.json` (restano anche chiudendo NEXUS). Per ciascuno: prezzo, variazione del giorno, del mese e da\n'
           "inizio anno, distanza dal massimo a un anno, variazione dal giorno in cui l'hai aggiunto, target medio degli analisti e **fair value DCF NEXUS**\n"
           'con la probabilità di sottovalutazione.\n'
           '\n'
           '**Alert** (impostabili titolo per titolo):\n'
           '- prezzo **sotto** o **sopra** una soglia;\n'
           '- **calo dal prezzo di inserimento** oltre una certa percentuale (stop mentale);\n'
           '- **DCF sottovalutato**: probabilità di sottovalutazione ≥ 70%;\n'
           '- **trimestrale entro 7 giorni**.\n'
           '\n'
           'Gli alert scattati compaiono in cima alla pagina Watchlist ogni volta che la apri (NEXUS non gira in background: non manda notifiche a app '
           'chiusa).'),
          ('Tear sheet PDF',
           'Una pagina A4 da stampare o condividere: prezzo e grafico a un anno, multipli, score NEXUS per pilastro, fair value DCF con intervallo e\n'
           'probabilità, target degli analisti, fondamentali, rischio (volatilità, drawdown, VaR e CVaR), qualità degli utili, allocazione del capitale e\n'
           "descrizione dell'azienda. Si genera dal pulsante sotto l'intestazione del titolo.")],
 'previsione': [('Cosa risponde',
                 '"**Dove può trovarsi il prezzo** tra 15, 30, 60 giorni e tra un anno, e con quale probabilità?" Non dice se salirà o scenderà (nessun '
                 'modello lo sa\n'
                 'fare in modo affidabile sul breve), ma **quanto si può muovere** — ed è la cosa che serve per dimensionare una posizione, mettere uno stop '
                 'o\n'
                 'capire se un obiettivo è realistico.'),
                ('Il modello del range (15 / 30 / 60 giorni)',
                 '1. **Volatilità giornaliera da massimi, minimi e aperture** (Garman-Klass + gap notturno): molto più precisa della sola chiusura.\n'
                 "2. **Modello HAR** (Corsi 2009): la volatilità di domani dipende da quella di ieri, dell'ultima settimana, dell'ultimo mese e degli ultimi 3 "
                 'mesi.\n'
                 "In più entrano il **VIX** (paura del mercato) e un segnale per le **trimestrali** dentro l'orizzonte (il prezzo si muove di più).\n"
                 '3. **Volatilità implicita delle opzioni** (peso 50%): il mercato delle opzioni "vede" eventi che lo storico non conosce.\n'
                 '4. **Distribuzione empirica**: le code vengono dai rendimenti reali del titolo, non da una campana.\n'
                 '5. **Correzione conformal** (Gibbs & Candès 2021): se nel passato recente il range a 80% ha contenuto il prezzo solo il 74% delle volte,\n'
                 'il modello lo allarga automaticamente finché la copertura torna corretta.'),
                ('Come leggere le schede',
                 '- **Cono di probabilità**: le fasce più scure contengono il prezzo con probabilità più bassa (50%), le più chiare con probabilità più alta '
                 '(95%).\n'
                 '- **Probabilità per fascia**: la probabilità che a fine periodo la variazione cada in ciascun intervallo; ogni colonna somma a 100%.\n'
                 '- **Scaglioni di probabilità**: per ogni livello (50, 68, 80, 90, 95%) il range più stretto che contiene il prezzo con quella probabilità.\n'
                 '- **Prova sui dati storici**: centinaia di previsioni fatte nel passato usando solo i dati di allora (walk-forward). **Copertura** vicina '
                 'al\n'
                 'valore dichiarato = probabilità oneste. **Winkler score** più basso del metodo standard = range più stretti a parità di affidabilità.'),
                ('La proiezione NEXUS a 12 mesi e la View',
                 'La proiezione aggiunge una **direzione ragionata** (la View NEXUS), media pesata di:\n'
                 '- **Consenso degli analisti scontato del 50%** (i target sono storicamente troppo ottimisti — Bradshaw, Brown & Huang 2013), peso 10-35% in '
                 'base\n'
                 'al numero di analisti;\n'
                 '- **Valutazione rispetto al settore**: EPS atteso × P/E medio del settore, assumendo che un terzo del divario si chiuda in un anno;\n'
                 '- **Momentum 12-1 mesi**, con effetto limitato a ±5% perché il segnale è debole nei test;\n'
                 '- **Rendimento teorico CAPM** come ancora: risk-free + beta × premio di mercato.\n'
                 '\n'
                 'La **convinzione** è alta quando le componenti puntano tutte nella stessa direzione e sono vicine tra loro. Il cursore permette di '
                 'sostituire la View\n'
                 "con la tua: grafico, probabilità e tabelle si aggiornano. **La View è un'opinione motivata, non una previsione verificata dal backtest.**"),
                ('Analisi avanzate (facoltative)',
                 "Motore direzionale con GARCH, analogie storiche, machine learning walk-forward, edge cross-sezionale sull'universo di titoli, opzioni e "
                 'stagionalità.\n'
                 'Ogni segnale entra solo se ha dimostrato un vantaggio **statisticamente significativo fuori campione sullo stesso titolo**; altrimenti il '
                 'modello\n'
                 'resta neutrale. È normale che la maggior parte dei segnali risulti "non significativo": è il modello che si rifiuta di inventare.')],
 'qualita_utili': [('Perché serve',
                    "L'utile netto è un'**opinione contabile**: dipende da quando si registrano i ricavi, da quanto si ammortizza, da cosa si capitalizza.\n"
                    'La **cassa** è un fatto. Gli utili di bassa qualità (molto "carta", poca cassa) sono il segnale numero uno delle sorprese negative '
                    'future\n'
                    '(Sloan 1996: le aziende con accruals alti rendono meno nei 1-3 anni successivi).'),
                   ('Punteggio qualità (0-100)',
                    'Media dei semafori della scheda: blu = 1, ambra = 0,5, grigio ardesia = 0. Sopra 70 utili di buona qualità, 45-70 qualità mista, sotto 45 '
                    'da verificare.'),
                   ('Beneish M-score (8 indici)',
                    "Modello statistico (Beneish 1999) costruito sulle aziende sanzionate per aver manipolato i conti. Ogni indice confronta l'anno con quello "
                    'prima:\n'
                    '\n'
                    '| Indice | Cosa misura | Segnale di rischio |\n'
                    '|---|---|---|\n'
                    '| **DSRI** | crediti / ricavi | i crediti crescono più delle vendite: ricavi registrati ma non incassati |\n'
                    '| **GMI** | margine lordo dell\'anno prima / di quest\'anno | margine in calo = pressione a "sistemare" i numeri |\n'
                    '| **AQI** | quota di attivi né correnti né impianti | più costi capitalizzati invece che spesati |\n'
                    '| **SGI** | crescita dei ricavi | crescere non è manipolare, ma aumenta la pressione |\n'
                    "| **DEPI** | tasso di ammortamento | ammortamenti rallentati gonfiano l'utile |\n"
                    '| **SGAI** | spese generali / ricavi | spese che crescono più dei ricavi |\n'
                    "| **TATA** | (utile − cassa operativa) / attivo | utile non sostenuto da cassa — **l'indice più pesante** |\n"
                    '| **LVGI** | leva finanziaria | più debito, covenant più vicini |\n'
                    '\n'
                    'M = −4,84 + 0,920·DSRI + 0,528·GMI + 0,404·AQI + 0,892·SGI + 0,115·DEPI − 0,172·SGAI + 4,679·TATA − 0,327·LVGI\n'
                    '\n'
                    '**Lettura:** sotto −2,22 tranquillo · tra −2,22 e −1,78 zona grigia · sopra −1,78 profilo simile a chi ha manipolato. Il grafico mostra '
                    'cosa\n'
                    "spinge il punteggio (grigio ardesia = verso il rischio). Se un dato manca, l'indice viene messo neutro (1, oppure 0 per TATA) e "
                    'segnalato.\n'
                    '**Attenzione:** le aziende in fortissima crescita (SGI alto) e le cicliche in ripresa possono superare la soglia senza alcuna '
                    'manipolazione:\n'
                    "l'M-score è un **campanello**, non una sentenza."),
                   ('Gli altri controlli',
                    '- **Accruals di Sloan** = (utile netto − cash flow operativo) ÷ attivo medio. Sopra +10% l\'utile è poco "cassa"; negativo è un buon '
                    'segno.\n'
                    "- **Cassa operativa / utile (3 anni)**: sopra 1× l'utile si trasforma in cassa; sotto 0,8× esiste soprattutto sulla carta.\n"
                    '- **Free cash flow / utile**: quanto resta dopo gli investimenti. È basso nelle fasi di forte espansione (capex) — non per forza un male, '
                    'ma va capito.\n'
                    '- **Compensi in azioni (SBC) / ricavi**: le aziende tech li escludono dagli utili "adjusted", ma sono un costo vero: diluiscono gli '
                    'azionisti.\n'
                    'Il grafico mostra anche il **FCF al netto delle SBC**, il free cash flow "vero".\n'
                    '- **Variazione del numero di azioni**: positiva = diluizione (la tua fetta si riduce), negativa = riacquisti.\n'
                    '- **DSO** (giorni di incasso = crediti ÷ ricavi × 365), **DIO** (giorni di magazzino = scorte ÷ costo del venduto × 365), **DPO** (giorni '
                    'di\n'
                    'pagamento ai fornitori). Se DSO o DIO salgono molto in un anno, crediti o scorte crescono più delle vendite: domanda in calo o ricavi '
                    '"spinti".\n'
                    "- **Voci straordinarie / utile ante imposte**: utili o perdite una tantum; più pesano, meno l'utile è ripetibile.\n"
                    '- **Aliquota fiscale effettiva**: molto bassa = utile gonfiato da benefici fiscali che possono sparire.\n'
                    '\n'
                    '**Banche e assicurazioni**: margine lordo, circolante e accruals non hanno lo stesso significato; guarda soprattutto diluizione e voci '
                    'straordinarie.')],
 'rischio': [("Tutto è calcolato sui **prezzi giornalieri degli ultimi 5 anni**, in valuta del titolo, contro l'**indice della stessa valuta",
              "(S&P 500 per i dollari, Euro Stoxx 50 per l'euro, FTSE 100, Nikkei 225, KOSPI, Hang Seng, SMI, TSX, ASX 200…): confrontare un titolo coreano\n"
              "in won con l'S&P 500 in dollari mescolerebbe il rischio del titolo con quello del cambio."),
             ('VaR e CVaR: quanto posso perdere',
              '- **VaR 95% a 1 giorno** = la perdita che si supera solo in 1 giorno su 20. Non è la perdita massima: è la soglia dei giorni brutti.\n'
              '- **CVaR 95%** (Expected Shortfall) = la **perdita media** in quei giorni brutti, cioè quanto fa male quando va male. È la misura che usano\n'
              'banche e regolatori perché guarda dentro la coda.\n'
              '- **99%** = 1 giorno su 100. Gli orizzonti 1 mese (21 sedute) e 1 anno (252) usano i rendimenti sovrapposti.\n'
              '\n'
              '**Tre metodi, perché nessuno è perfetto:**\n'
              '| Metodo | Come funziona | Pregi / limiti |\n'
              '|---|---|---|\n'
              '| **Storico** | il percentile dei rendimenti realmente osservati | nessuna ipotesi; ma vede solo i crolli già accaduti |\n'
              '| **Normale** | media e deviazione standard su una campana | semplice; **sottostima le code** (i crolli veri sono più frequenti) |\n'
              '| **Cornish-Fisher** | la campana corretta per asimmetria (S) e code spesse (K) | z_cf = z + (z²−1)S/6 + (z³−3z)K/24 − (2z³−5z)S²/36 |\n'
              '\n'
              'Se il VaR storico al 99% è molto più severo di quello normale, il titolo ha **code spesse**: per i giorni davvero brutti fidati di storico e\n'
              'Cornish-Fisher. Gli importi sono calcolati sulla cifra che inserisci.'),
             ('Drawdown',
              '- **Drawdown** = distanza dal massimo precedente. Il grafico "sott\'acqua" mostra quanto tempo il titolo ha passato sotto i massimi.\n'
              '- **Max drawdown** = il calo peggiore dal picco al minimo. **Drawdown attuale** = dove sei ora.\n'
              '- **I 5 peggiori episodi**: picco, minimo, data di recupero, giorni di discesa e di risalita. Un titolo che perde il 40% e recupera in 3 mesi '
              'è\n'
              'molto diverso da uno che ci mette 3 anni.\n'
              '- **Ulcer index** = √(media dei drawdown²): combina profondità **e durata** dei cali. **Tempo sotto il massimo** = quota di giorni in '
              'drawdown.'),
             ("Rispetto all'indice",
              "- **Beta**: se l'indice fa +1%, il titolo in media fa +β%. **Beta nei rialzi / nei ribassi** separati: il caso peggiore è un titolo con beta "
              'basso\n'
              'nei rialzi e alto nei ribassi.\n'
              '- **Correlazione e R²**: quanto dei movimenti del titolo è spiegato dal mercato. **Rischio specifico** = la parte restante (1 − R² in '
              'varianza):\n'
              'è il rischio che si elimina diversificando, ed è quello che non viene "pagato" con un premio di rendimento.\n'
              "- **Up / down capture**: nei mesi in cui l'indice sale, quanto del rialzo cattura il titolo; nei mesi in cui scende, quanto del ribasso "
              'subisce.\n'
              'Ideale: up > 100%, down < 100%.\n'
              "- **Batting average**: quota di mesi in cui ha battuto l'indice.\n"
              "- **Nei 10 giorni peggiori del mercato**: rendimento medio del titolo nei 10 giorni in cui l'indice ha perso di più. Dice come si comporta nei "
              'crash.'),
             ('Forma della distribuzione',
              '- **Asimmetria (skewness)** negativa = i crolli sono più ampi dei rialzi. **Curtosi in eccesso** > 3 = code spesse.\n'
              '- **Eventi oltre 3σ**: in una campana capitano lo 0,27% delle volte; se qui sono 3-5 volte tanto, il titolo "salta" più del previsto.'),
             ('Volatilità e beta nel tempo, mappa mensile',
              'La volatilità a 3 mesi e il beta a 1 anno cambiano: un titolo diventa più rischioso nelle fasi di euforia o di crisi. La mappa dei rendimenti\n'
              'mensili mostra stagionalità e anni particolari a colpo d\'occhio (la colonna "Anno" è il rendimento dell\'anno solare).')],
 'valuation': [('Il Grafico Valuation Storica',
                'Questo grafico è uno degli strumenti più potenti di NEXUS. Mostra il **prezzo storico del titolo colorato in base al punteggio di valuation '
                'combinato** delle metriche che selezioni.'),
               ('Come funziona il punteggio di colore',
                'Per ogni metrica selezionata, NEXUS calcola un punteggio da 0 a 100 basato su soglie settoriali calibrate:\n'
                '- **100** = la metrica indica forte sottovalutazione\n'
                '- **50** = valutazione equa (nella media del settore)\n'
                '- **0** = la metrica indica forte sopravvalutazione\n'
                '\n'
                'Se selezioni più metriche, il colore è la **media ponderata** di tutti i punteggi. Se P/E dà 80 (blu) ed EV/EBITDA dà 20 (ardesia), il colore '
                'sarà ambra (media 50).'),
               ('La scala dei colori',
                '| Colore | Score | Significato |\n'
                '|--------|-------|-------------|\n'
                "| Blu intenso | ≥80 | Molto economico — forte segnale d'acquisto |\n"
                '| Blu | 65-80 | Economico — valutazione attraente |\n'
                '| Azzurro | 55-65 | Lievemente economico |\n'
                '| Ambra | 45-55 | Nella media — valutazione equa |\n'
                '| Arancio | 35-45 | Lievemente caro |\n'
                '| Ardesia | 20-35 | Caro — attenzione |\n'
                '| Ardesia scuro | <20 | Molto caro — valutazione estrema |'),
               ('I segnali automatici',
                '- **▲ Triangolo blu** = il punteggio ha appena superato 75 (entrata in zona blu)\n'
                '- **▼ Triangolo grigio ardesia** = il punteggio è sceso sotto 25 (entrata in zona pericolosa)'),
               ('Come usarlo per il backtesting visivo',
                'La logica è semplice ma potente: se in passato ogni volta che il grafico diventava **blu scuro** il titolo risaliva nei mesi successivi, e '
                "oggi il grafico è di nuovo blu scuro, hai una base storica per valutare l'opportunità.\n"
                '\n'
                '**Importante:** questo non è un segnale di trading meccanico. È uno strumento di analisi che va combinato con:\n'
                '1. Analisi del business (trend ricavi, margini, moat competitivo)\n'
                '2. Analisi macro (settore, ciclo economico)\n'
                '3. Catalyst specifici (nuovo prodotto, management change, ecc.)'),
               ('Nota sui dati storici',
                '- **Ultimi 1-2 anni:** dati trimestrali reali (molto precisi)\n'
                '- **2-5 anni fa:** interpolazione dai dati annuali (approssimazione visivamente corretta)\n'
                '- Il grafico inizia quando i primi dati finanziari sono disponibili per il ticker')]}
