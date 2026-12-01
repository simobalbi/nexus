"""
NEXUS — Glossario del singolo titolo (sezioni nuove e aggiornate)
Sostituisce la vecchia sezione "DCF & Fair Value" (che descriveva il modello precedente) e aggiunge le spiegazioni di:
DCF Pro, Previsione, Rischio, Qualità degli utili, Analisti & eventi, Allocazione del capitale, Peer automatici,
Watchlist, Tear sheet, titoli esteri e controllo qualità dei dati.
"""

import streamlit as st


def _intro():
    st.markdown("""
<div style="font-size:0.85rem;color:#94A3B8;margin:6px 0 18px;line-height:1.65">
Le sezioni qui sotto spiegano i modelli e le schede più avanzate della pagina del titolo: come funzionano, come si leggono,
quali ipotesi fanno e dove possono sbagliare. Ogni numero che vedi nelle schede ha qui la sua definizione.
</div>""", unsafe_allow_html=True)


def render_stock_glossary():
    _intro()

    # ══════════════════════════════════════════════════════════════
    with st.expander("🎯 DCF PRO — Valutazione intrinseca con Monte Carlo", expanded=False):
        st.markdown(r"""
### L'idea in una frase
Un'azienda vale **la somma di tutta la cassa che genererà in futuro, riportata a oggi**. Un euro tra dieci anni vale meno di un euro oggi,
perché oggi lo potresti investire: per questo i flussi futuri vengono "scontati" con un tasso, il **WACC**.

### Il modello in NEXUS (FCFF a due fasi, stile Damodaran)
NEXUS non proietta il free cash flow di oggi con una crescita fissa (il metodo vecchio, molto fragile): ricostruisce la cassa dai suoi **driver**.

| Passo | Formula | Da dove viene il dato |
|---|---|---|
| Ricavi | Ricavi TTM × (1 + g) anno per anno | g anni 1-2 = consenso degli analisti; dal 3° anno l'extra-crescita decade con persistenza φ fino alla crescita perpetua entro l'anno 10 |
| Margine operativo | dal margine attuale verso un **margine obiettivo** in 5 anni | obiettivo = 80% attuale + 20% mediana storica; se l'azienda è ciclica, 50/50; se è in perdita, margine tipico del settore |
| Tasse | NOPAT = EBIT × (1 − aliquota) | aliquota effettiva che converge al 25% marginale in 10 anni |
| Reinvestimento | ΔRicavi ÷ Sales-to-Capital | quanti ricavi in più produce ogni euro investito (storico dell'azienda) |
| Free cash flow (FCFF) | NOPAT − reinvestimento | i compensi in azioni sono già un costo nell'EBIT: non si sommano |
| Valore terminale | NOPAT₁₁ × (1 − g/ROIC) ÷ (WACC − g) | oltre l'anno 10 l'azienda cresce a g e reinveste quanto serve per quel ROIC |
| Valore per azione | (EV − debito + cassa − minoranze) ÷ azioni | sconto a metà anno |

**ROIC terminale.** Un'azienda con un vantaggio competitivo può guadagnare più del suo costo del capitale anche nel lungo periodo, ma il vantaggio
si erode: NEXUS assume un ROIC terminale **a metà strada** tra il ROIC attuale (massimo 40%) e il WACC. Più alto il ROIC terminale, meno cassa serve
reinvestire per crescere, più vale l'azienda.

### Il WACC: quanto rende chi finanzia l'azienda
- **Costo dell'equity** = risk-free + beta corretto × premio per il rischio azionario (4,5%).
- **Beta corretto (Blume)** = 0,67 × beta storico + 0,33: i beta estremi tendono a tornare verso 1 nel tempo.
- **Costo del debito** = interessi pagati ÷ debito (limitato tra risk-free +0,5% e +6%), al netto delle tasse.
- **Pesi** = valore di mercato di azioni e debito. Il WACC è limitato tra 6% e 15%; negli anni 6-10 e nel terminale si sposta a metà strada verso il WACC di un'azienda matura
  (beta 1), perché crescendo e maturando il rischio dell'azienda si avvicina a quello del mercato.

### Il tasso privo di rischio dipende dalla valuta del bilancio
I flussi di cassa e il tasso di sconto devono essere **nella stessa valuta**. Un'azienda coreana che fattura in won va scontata con il rendimento
dei titoli di Stato coreani, non con il Treasury americano: altrimenti si mescolano inflazioni diverse.
- Bilanci in **dollari** (o dollari di Hong Kong, agganciati al dollaro): Treasury USA a 10 anni in tempo reale.
- **Euro, sterlina, yen, franco svizzero, dollaro canadese e australiano, won, corone scandinave, peso messicano**: rendimento del titolo di Stato
  a 10 anni del paese (aggiornato a ottobre 2026; per l'euro il Bund tedesco, il riferimento "senza rischio" dell'area euro).
- Altre valute: Treasury USA con un avviso, perché il risultato è meno affidabile.
- La **crescita perpetua** (2,5%) non può superare il risk-free della valuta: in franchi svizzeri, per esempio, scende sotto l'1%.

### Monte Carlo: 5.000 futuri possibili invece di uno
Nessuno conosce la crescita o i margini futuri. NEXUS estrae **5.000 combinazioni** di 7 driver (crescita, persistenza, margine obiettivo,
sales-to-capital, WACC, crescita perpetua, ROIC terminale) **correlati tra loro** (copula gaussiana): per esempio crescita alta tende ad andare
con margini alti, WACC alto con crescita perpetua più bassa. Ogni combinazione dà un fair value: il risultato è una **distribuzione**.

- **Fair value mediano**: metà degli scenari sta sopra, metà sotto.
- **Scenari nominati** (Bear estremo … Bull estremo): i percentili 5, 15, 30, 50, 70, 85, 95.
- **Probabilità di sottovalutazione**: quota degli scenari in cui il fair value supera il prezzo. È la base del verdetto:
  ≥70% sottovalutato · 55-70% leggermente · 45-55% in linea · 30-45% leggermente sopravvalutato · <30% sopravvalutato.

### Gli orizzonti (oggi, 1, 3, 5, 10 anni) e le linee che partono dal prezzo
Il valore intrinseco cresce nel tempo (l'azienda accumula cassa), ma il **prezzo** non lo raggiunge subito: lo scarto tra prezzo e valore si chiude
gradualmente. NEXUS assume che lo scarto **si dimezzi in 2,5 anni** (mean reversion della mispricing, coerente con gli studi su value e
analisti). Per questo ogni linea parte dal prezzo di oggi e si avvicina al proprio fair value con il passare del tempo.

### Strumenti di controllo
- **Reverse DCF**: quale crescita sta già "prezzando" il mercato al prezzo attuale. Se serve una crescita irrealistica, il titolo è caro.
- **Tornado**: quanto si muove il fair value se ogni driver va al suo 10° o 90° percentile, uno alla volta. I driver in cima sono quelli su cui
  vale la pena ragionare.
- **Tabella di sensitività**: fair value per combinazioni di WACC e crescita perpetua.

### Quando non fidarsi
- **Banche e assicurazioni**: il debito è la loro materia prima, il FCFF non ha senso → il DCF Pro non si applica.
- **Aziende in perdita**: il margine obiettivo è un'ipotesi di settore, l'incertezza è enorme (lo vedi dall'ampiezza del ventaglio).
- **Cicliche** (semiconduttori, materie prime, auto): i margini di oggi possono essere un picco o un minimo; NEXUS li normalizza verso la media del
  ciclo, ma il momento del ciclo resta la variabile chiave.
- **ADR e titoli con bilancio in valuta diversa dal prezzo**: i flussi sono convertiti al cambio corrente, che può cambiare.
""")

    # ══════════════════════════════════════════════════════════════
    with st.expander("🔮 PREVISIONE — Range di prezzo e proiezione a 12 mesi", expanded=False):
        st.markdown(r"""
### Cosa risponde
"**Dove può trovarsi il prezzo** tra 15, 30, 60 giorni e tra un anno, e con quale probabilità?" Non dice se salirà o scenderà (nessun modello lo sa
fare in modo affidabile sul breve), ma **quanto si può muovere** — ed è la cosa che serve per dimensionare una posizione, mettere uno stop o
capire se un obiettivo è realistico.

### Il modello del range (15 / 30 / 60 giorni)
1. **Volatilità giornaliera da massimi, minimi e aperture** (Garman-Klass + gap notturno): molto più precisa della sola chiusura.
2. **Modello HAR** (Corsi 2009): la volatilità di domani dipende da quella di ieri, dell'ultima settimana, dell'ultimo mese e degli ultimi 3 mesi.
   In più entrano il **VIX** (paura del mercato) e un segnale per le **trimestrali** dentro l'orizzonte (il prezzo si muove di più).
3. **Volatilità implicita delle opzioni** (peso 50%): il mercato delle opzioni "vede" eventi che lo storico non conosce.
4. **Distribuzione empirica**: le code vengono dai rendimenti reali del titolo, non da una campana.
5. **Correzione conformal** (Gibbs & Candès 2021): se nel passato recente il range a 80% ha contenuto il prezzo solo il 74% delle volte,
   il modello lo allarga automaticamente finché la copertura torna corretta.

### Come leggere le schede
- **Cono di probabilità**: le fasce più scure contengono il prezzo con probabilità più bassa (50%), le più chiare con probabilità più alta (95%).
- **Probabilità per fascia**: la probabilità che a fine periodo la variazione cada in ciascun intervallo; ogni colonna somma a 100%.
- **Scaglioni di probabilità**: per ogni livello (50, 68, 80, 90, 95%) il range più stretto che contiene il prezzo con quella probabilità.
- **Prova sui dati storici**: centinaia di previsioni fatte nel passato usando solo i dati di allora (walk-forward). **Copertura** vicina al
  valore dichiarato = probabilità oneste. **Winkler score** più basso del metodo standard = range più stretti a parità di affidabilità.

### La proiezione NEXUS a 12 mesi e la View
La proiezione aggiunge una **direzione ragionata** (la View NEXUS), media pesata di:
- **Consenso degli analisti scontato del 50%** (i target sono storicamente troppo ottimisti — Bradshaw, Brown & Huang 2013), peso 10-35% in base
  al numero di analisti;
- **Valutazione rispetto al settore**: EPS atteso × P/E medio del settore, assumendo che un terzo del divario si chiuda in un anno;
- **Momentum 12-1 mesi**, con effetto limitato a ±5% perché il segnale è debole nei test;
- **Rendimento teorico CAPM** come ancora: risk-free + beta × premio di mercato.

La **convinzione** è alta quando le componenti puntano tutte nella stessa direzione e sono vicine tra loro. Il cursore permette di sostituire la View
con la tua: grafico, probabilità e tabelle si aggiornano. **La View è un'opinione motivata, non una previsione verificata dal backtest.**

### Analisi avanzate (facoltative)
Motore direzionale con GARCH, analogie storiche, machine learning walk-forward, edge cross-sezionale sull'universo di titoli, opzioni e stagionalità.
Ogni segnale entra solo se ha dimostrato un vantaggio **statisticamente significativo fuori campione sullo stesso titolo**; altrimenti il modello
resta neutrale. È normale che la maggior parte dei segnali risulti "non significativo": è il modello che si rifiuta di inventare.
""")

    # ══════════════════════════════════════════════════════════════
    with st.expander("🛡️ RISCHIO — VaR, CVaR, drawdown e comportamento col mercato", expanded=False):
        st.markdown(r"""
Tutto è calcolato sui **prezzi giornalieri degli ultimi 5 anni**, in valuta del titolo, contro l'**indice della stessa valuta**
(S&P 500 per i dollari, Euro Stoxx 50 per l'euro, FTSE 100, Nikkei 225, KOSPI, Hang Seng, SMI, TSX, ASX 200…): confrontare un titolo coreano
in won con l'S&P 500 in dollari mescolerebbe il rischio del titolo con quello del cambio.

### VaR e CVaR: quanto posso perdere
- **VaR 95% a 1 giorno** = la perdita che si supera solo in 1 giorno su 20. Non è la perdita massima: è la soglia dei giorni brutti.
- **CVaR 95%** (Expected Shortfall) = la **perdita media** in quei giorni brutti, cioè quanto fa male quando va male. È la misura che usano
  banche e regolatori perché guarda dentro la coda.
- **99%** = 1 giorno su 100. Gli orizzonti 1 mese (21 sedute) e 1 anno (252) usano i rendimenti sovrapposti.

**Tre metodi, perché nessuno è perfetto:**
| Metodo | Come funziona | Pregi / limiti |
|---|---|---|
| **Storico** | il percentile dei rendimenti realmente osservati | nessuna ipotesi; ma vede solo i crolli già accaduti |
| **Normale** | media e deviazione standard su una campana | semplice; **sottostima le code** (i crolli veri sono più frequenti) |
| **Cornish-Fisher** | la campana corretta per asimmetria (S) e code spesse (K) | z_cf = z + (z²−1)S/6 + (z³−3z)K/24 − (2z³−5z)S²/36 |

Se il VaR storico al 99% è molto più severo di quello normale, il titolo ha **code spesse**: per i giorni davvero brutti fidati di storico e
Cornish-Fisher. Gli importi sono calcolati sulla cifra che inserisci.

### Drawdown
- **Drawdown** = distanza dal massimo precedente. Il grafico "sott'acqua" mostra quanto tempo il titolo ha passato sotto i massimi.
- **Max drawdown** = il calo peggiore dal picco al minimo. **Drawdown attuale** = dove sei ora.
- **I 5 peggiori episodi**: picco, minimo, data di recupero, giorni di discesa e di risalita. Un titolo che perde il 40% e recupera in 3 mesi è
  molto diverso da uno che ci mette 3 anni.
- **Ulcer index** = √(media dei drawdown²): combina profondità **e durata** dei cali. **Tempo sotto il massimo** = quota di giorni in drawdown.

### Rispetto all'indice
- **Beta**: se l'indice fa +1%, il titolo in media fa +β%. **Beta nei rialzi / nei ribassi** separati: il caso peggiore è un titolo con beta basso
  nei rialzi e alto nei ribassi.
- **Correlazione e R²**: quanto dei movimenti del titolo è spiegato dal mercato. **Rischio specifico** = la parte restante (1 − R² in varianza):
  è il rischio che si elimina diversificando, ed è quello che non viene "pagato" con un premio di rendimento.
- **Up / down capture**: nei mesi in cui l'indice sale, quanto del rialzo cattura il titolo; nei mesi in cui scende, quanto del ribasso subisce.
  Ideale: up > 100%, down < 100%.
- **Batting average**: quota di mesi in cui ha battuto l'indice.
- **Nei 10 giorni peggiori del mercato**: rendimento medio del titolo nei 10 giorni in cui l'indice ha perso di più. Dice come si comporta nei crash.

### Forma della distribuzione
- **Asimmetria (skewness)** negativa = i crolli sono più ampi dei rialzi. **Curtosi in eccesso** > 3 = code spesse.
- **Eventi oltre 3σ**: in una campana capitano lo 0,27% delle volte; se qui sono 3-5 volte tanto, il titolo "salta" più del previsto.

### Volatilità e beta nel tempo, mappa mensile
La volatilità a 3 mesi e il beta a 1 anno cambiano: un titolo diventa più rischioso nelle fasi di euforia o di crisi. La mappa dei rendimenti
mensili mostra stagionalità e anni particolari a colpo d'occhio (la colonna "Anno" è il rendimento dell'anno solare).
""")

    # ══════════════════════════════════════════════════════════════
    with st.expander("🧾 QUALITÀ DEGLI UTILI — Beneish, accruals, cassa, diluizione", expanded=False):
        st.markdown(r"""
### Perché serve
L'utile netto è un'**opinione contabile**: dipende da quando si registrano i ricavi, da quanto si ammortizza, da cosa si capitalizza.
La **cassa** è un fatto. Gli utili di bassa qualità (molto "carta", poca cassa) sono il segnale numero uno delle sorprese negative future
(Sloan 1996: le aziende con accruals alti rendono meno nei 1-3 anni successivi).

### Punteggio qualità (0-100)
Media dei semafori della scheda: verde = 1, giallo = 0,5, rosso = 0. Sopra 70 utili di buona qualità, 45-70 qualità mista, sotto 45 da verificare.

### Beneish M-score (8 indici)
Modello statistico (Beneish 1999) costruito sulle aziende sanzionate per aver manipolato i conti. Ogni indice confronta l'anno con quello prima:

| Indice | Cosa misura | Segnale di rischio |
|---|---|---|
| **DSRI** | crediti / ricavi | i crediti crescono più delle vendite: ricavi registrati ma non incassati |
| **GMI** | margine lordo dell'anno prima / di quest'anno | margine in calo = pressione a "sistemare" i numeri |
| **AQI** | quota di attivi né correnti né impianti | più costi capitalizzati invece che spesati |
| **SGI** | crescita dei ricavi | crescere non è manipolare, ma aumenta la pressione |
| **DEPI** | tasso di ammortamento | ammortamenti rallentati gonfiano l'utile |
| **SGAI** | spese generali / ricavi | spese che crescono più dei ricavi |
| **TATA** | (utile − cassa operativa) / attivo | utile non sostenuto da cassa — **l'indice più pesante** |
| **LVGI** | leva finanziaria | più debito, covenant più vicini |

M = −4,84 + 0,920·DSRI + 0,528·GMI + 0,404·AQI + 0,892·SGI + 0,115·DEPI − 0,172·SGAI + 4,679·TATA − 0,327·LVGI

**Lettura:** sotto −2,22 tranquillo · tra −2,22 e −1,78 zona grigia · sopra −1,78 profilo simile a chi ha manipolato. Il grafico mostra cosa
spinge il punteggio (rosso = verso il rischio). Se un dato manca, l'indice viene messo neutro (1, oppure 0 per TATA) e segnalato.
**Attenzione:** le aziende in fortissima crescita (SGI alto) e le cicliche in ripresa possono superare la soglia senza alcuna manipolazione:
l'M-score è un **campanello**, non una sentenza.

### Gli altri controlli
- **Accruals di Sloan** = (utile netto − cash flow operativo) ÷ attivo medio. Sopra +10% l'utile è poco "cassa"; negativo è un buon segno.
- **Cassa operativa / utile (3 anni)**: sopra 1× l'utile si trasforma in cassa; sotto 0,8× esiste soprattutto sulla carta.
- **Free cash flow / utile**: quanto resta dopo gli investimenti. È basso nelle fasi di forte espansione (capex) — non per forza un male, ma va capito.
- **Compensi in azioni (SBC) / ricavi**: le aziende tech li escludono dagli utili "adjusted", ma sono un costo vero: diluiscono gli azionisti.
  Il grafico mostra anche il **FCF al netto delle SBC**, il free cash flow "vero".
- **Variazione del numero di azioni**: positiva = diluizione (la tua fetta si riduce), negativa = riacquisti.
- **DSO** (giorni di incasso = crediti ÷ ricavi × 365), **DIO** (giorni di magazzino = scorte ÷ costo del venduto × 365), **DPO** (giorni di
  pagamento ai fornitori). Se DSO o DIO salgono molto in un anno, crediti o scorte crescono più delle vendite: domanda in calo o ricavi "spinti".
- **Voci straordinarie / utile ante imposte**: utili o perdite una tantum; più pesano, meno l'utile è ripetibile.
- **Aliquota fiscale effettiva**: molto bassa = utile gonfiato da benefici fiscali che possono sparire.

**Banche e assicurazioni**: margine lordo, circolante e accruals non hanno lo stesso significato; guarda soprattutto diluizione e voci straordinarie.
""")

    # ══════════════════════════════════════════════════════════════
    with st.expander("🏦 ANALISTI & EVENTI — Revisioni, sorprese, opzioni, posizionamento", expanded=False):
        st.markdown(r"""
### Eventi in arrivo
- **Prossima trimestrale** e giorni mancanti.
- **Movimento atteso dalle opzioni** = prezzo dello **straddle at-the-money** (call + put con strike più vicino al prezzo) sulla prima scadenza
  dopo la trimestrale, diviso il prezzo. È il movimento (in su **o** in giù) che il mercato sta pagando per proteggersi: se lo straddle costa
  l'8%, il titolo deve muoversi più dell'8% perché chi lo compra guadagni.
- **Volatilità implicita ATM** e il movimento a 1σ fino a scadenza (IV × √(giorni/365)).
- **Reazione media alle trimestrali** = variazione dalla chiusura prima della trimestrale a quella dopo, in valore assoluto, sulle ultime uscite.
  Se le opzioni prezzano molto più della media storica, il mercato si aspetta una trimestrale "calda"; molto meno, una sorpresa farebbe più male.
- **Stacco del dividendo (ex-date)**: chi compra da quel giorno in poi non riceve il prossimo dividendo; il prezzo scende circa dell'importo.

### Stime e revisioni
La **direzione delle stime** è uno dei motori più affidabili del prezzo nel breve-medio periodo (earnings revision momentum): i titoli con stime in
aumento tendono a fare meglio di quelli con stime in calo.
- **EPS stimato** per trimestre in corso, prossimo trimestre, anno in corso e prossimo, con la **forchetta** (stima più bassa e più alta).
- **Δ 30 / 90 giorni**: di quanto è cambiata la stima media. Il grafico mostra il percorso negli ultimi 90 giorni.
- **Revisioni 30 giorni**: quanti analisti hanno alzato ▲ o abbassato ▼ la stima.
- **Indice di revisione** = (alzate − abbassate) ÷ totale. Sopra +20% momentum degli utili positivo, sotto −20% negativo.

### Sorprese sugli utili
Stima contro utile effettivo delle ultime trimestrali, con la **sorpresa %** e la **reazione del prezzo** (rombi gialli). Le aziende grandi
battono le stime il 70-80% delle volte (le guidance sono prudenti apposta): conta **di quanto** e **come reagisce il prezzo**. Se batte sempre
ma il prezzo scende, il mercato si aspettava già di più (il "whisper number").

### Target e raccomandazioni
Target minimo, medio, mediano e massimo a 12 mesi contro il prezzo, numero di analisti e giudizio medio (1 = strong buy, 5 = strong sell).
I target sono storicamente ottimisti e inseguono il prezzo: usali come termometro del sentiment, non come previsione. Gli **upgrade e
downgrade** recenti mostrano chi ha cambiato idea e in che direzione.

### Posizionamento
- **Short interest / flottante**: quota di azioni vendute allo scoperto (scommesse al ribasso). Sopra 10% è alto.
- **Giorni per ricoprire** (short ratio) = azioni short ÷ volume medio giornaliero. Sopra 5 giorni, una buona notizia può innescare uno
  **short squeeze** (i ribassisti devono ricomprare tutti insieme).
- **Variazione dello short sul mese**: in calo = i ribassisti si ritirano.
- **Istituzionali e insider**: quota posseduta da fondi/ETF e da management e consiglio. La tabella dei primi istituzionali mostra anche chi ha
  aumentato o ridotto la posizione nell'ultimo trimestre.
- **Insider negli ultimi 6 mesi**: acquisti, vendite e saldo. Le vendite sono spesso programmate (piani 10b5-1, tasse sulle stock option) e
  pesano poco; gli **acquisti con soldi propri**, soprattutto di più dirigenti insieme, sono il segnale che conta.
""")

    # ══════════════════════════════════════════════════════════════
    with st.expander("💰 ALLOCAZIONE DEL CAPITALE — Dove va la cassa", expanded=False):
        st.markdown(r"""
Un'azienda che genera cassa può: **reinvestirla** (capex, acquisizioni), **restituirla** (dividendi, riacquisti) o **ridurre il debito**.
Come lo fa dice molto sulla qualità del management e sul rendimento futuro per l'azionista.

### Quanto restituisce agli azionisti
- **Dividend yield** = dividendi degli ultimi 12 mesi ÷ prezzo.
- **Buyback yield netto** = (riacquisti − nuove azioni emesse) ÷ capitalizzazione, media degli ultimi 3 anni (i riacquisti sono irregolari).
- **Shareholder yield** = dividend yield + buyback yield netto: il rendimento "in contanti" totale per l'azionista. Meb Faber lo considera più
  completo del solo dividendo, perché molte aziende (soprattutto USA) restituiscono più con i riacquisti che con le cedole.
- **Riduzione del debito / capitalizzazione**: anche ripagare debito trasferisce valore agli azionisti.
- **FCF yield** = free cash flow ÷ capitalizzazione: quanto rende l'azienda in cassa al prezzo attuale.

### Sostenibilità del dividendo
- **Payout su free cash flow** (3 anni): sotto 70% sostenibile, 70-100% poco margine, sopra 100% l'azienda paga più di quanto genera.
- **Payout su utile**: il classico, ma meno affidabile (l'utile non è cassa).
- **Distribuzione totale / FCF**: dividendi + riacquisti. Sopra 100% vuol dire che si indebita o consuma cassa per pagarli.
- **Anni di aumenti consecutivi** e **tagli**: la storia dice quanto il management tiene al dividendo.
- **Crescita del dividendo a 5 e 10 anni** (tasso annuo composto).

### Investimenti, diluizione e leva
- **Capex / ammortamenti**: sopra 1,2× l'azienda investe per crescere; intorno a 1× mantiene; sotto 0,8× sta sotto-investendo (aumenta il
  free cash flow oggi a scapito del futuro).
- **Capex / ricavi**: intensità di capitale del business.
- **Riacquisti contro compensi in azioni**: se i riacquisti sono simili alle SBC, servono solo a compensare la diluizione; il numero di azioni
  non scende e il "rendimento" dei buyback è illusorio.
- **Debito netto / EBITDA**: anni di margine operativo lordo per ripagare il debito netto. Negativo = più cassa che debito; sopra 2,5× attenzione.

### I grafici
- **Usi della cassa anno per anno** contro il cash flow operativo (linea bianca): se le barre superano la linea, l'azienda usa debito o cassa.
- **Cascata degli ultimi 4 anni**: dal cash flow operativo, voce per voce, fino a quanto resta.
- **Dividendo per azione** per anno completo con la crescita, e **debito netto / EBITDA** nel tempo.
""")

    # ══════════════════════════════════════════════════════════════
    with st.expander("👥 PEER, ⭐ WATCHLIST e 📄 TEAR SHEET", expanded=False):
        st.markdown(r"""
### Peer automatici
Quando apri un titolo, NEXUS propone già i concorrenti: le principali società della **stessa industria** secondo la classificazione di Yahoo
(per esempio Micron → Nvidia, Broadcom, AMD, Qualcomm…). Se Yahoo non risponde usa una mappa delle industrie più comuni o il settore.
Puoi sempre modificare la lista a mano.

### Watchlist
I titoli che segui, salvati in `data/watchlist.json` (restano anche chiudendo NEXUS). Per ciascuno: prezzo, variazione del giorno, del mese e da
inizio anno, distanza dal massimo a un anno, variazione dal giorno in cui l'hai aggiunto, target medio degli analisti e **fair value DCF NEXUS**
con la probabilità di sottovalutazione.

**Alert** (impostabili titolo per titolo):
- prezzo **sotto** o **sopra** una soglia;
- **calo dal prezzo di inserimento** oltre una certa percentuale (stop mentale);
- **DCF sottovalutato**: probabilità di sottovalutazione ≥ 70%;
- **trimestrale entro 7 giorni**.

Gli alert scattati compaiono in cima alla pagina Watchlist ogni volta che la apri (NEXUS non gira in background: non manda notifiche a app chiusa).

### Tear sheet PDF
Una pagina A4 da stampare o condividere: prezzo e grafico a un anno, multipli, score NEXUS per pilastro, fair value DCF con intervallo e
probabilità, target degli analisti, fondamentali, rischio (volatilità, drawdown, VaR e CVaR), qualità degli utili, allocazione del capitale e
descrizione dell'azienda. Si genera dal pulsante sotto l'intestazione del titolo.
""")

    # ══════════════════════════════════════════════════════════════
    with st.expander("🌍 TITOLI ESTERI, VALUTE e QUALITÀ DEI DATI", expanded=False):
        st.markdown(r"""
### Ricerca per nome
Puoi scrivere il **nome** della società invece del ticker ("SK Hynix", "Ferrari", "ASML"): NEXUS cerca su Yahoo e propone i titoli trovati con la
borsa di quotazione. Se scrivi un ticker che non esiste, ti suggerisce i più simili.

**Suffissi di borsa utili:** `.MI` Milano · `.DE` Xetra · `.PA` Parigi · `.AS` Amsterdam · `.L` Londra · `.SW` Svizzera · `.KS` Corea (KOSPI) ·
`.KQ` Corea (KOSDAQ) · `.T` Tokyo · `.HK` Hong Kong · `.TW` Taiwan · `.TO` Toronto · `.AX` Australia · `.ST` Stoccolma · `.CO` Copenaghen.

### Valute
Tutti i prezzi sono mostrati nella **valuta di quotazione** del titolo (₩ per Seoul, € per Milano, ¥ per Tokyo…). Attenzione a:
- **pence (GBp)**: molti titoli di Londra sono quotati in centesimi di sterlina (100 GBp = 1 £);
- **bilancio in valuta diversa dal prezzo** (ADR, titoli quotati all'estero): NEXUS converte i dati di bilancio al cambio corrente nel DCF e lo
  segnala; i multipli di Yahoo in questi casi possono essere incoerenti.

### Indicatore di qualità dei dati
Accanto all'intestazione c'è un indicatore **Dati completi / parziali / scarsi** con la percentuale di completezza (quanti dei dati che servono a
NEXUS sono presenti, pesati per importanza) e il numero di avvisi. I controlli di coerenza segnalano:
- margine operativo superiore al margine lordo (impossibile: errore di Yahoo, il DCF lo ricalcola);
- EBITDA margin sopra il margine lordo (possibile se gli ammortamenti stanno nel costo del venduto, come nei semiconduttori);
- dividend yield in formato sbagliato (Yahoo a volte lo dà già in percentuale: NEXUS lo corregge);
- prezzo corrente molto diverso dall'ultima chiusura dello storico (split o dato vecchio);
- P/E incoerente con prezzo ÷ EPS, capitalizzazione incoerente con azioni × prezzo;
- bilancio annuale più vecchio di 500 giorni, meno di 4 anni di bilanci, meno di un anno di prezzi;
- variazioni anomale dei ricavi (acquisizioni, scorpori o errori di scala).
""")
