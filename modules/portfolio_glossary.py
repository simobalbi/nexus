"""
NEXUS — Glossario del Portfolio Lab
Spiega ogni elemento della pagina: cos'è, come si calcola, come si legge, valori di riferimento, limiti.
"""

from textwrap import dedent
import streamlit as st

try:
    from modules.dcf_pro import C
except Exception:
    from dcf_pro import C


def _d(s):
    return dedent(s).strip()


SECTIONS = [
    # ─────────────────────────────────────────────────────────────
    ("🧭 Come è fatto il Portfolio Lab e in che ordine leggerlo", [
        ("La logica della pagina", _d("""
            Il Portfolio Lab risponde a quattro domande, in quest'ordine:

            1. **Com'è costruito il mio portafoglio?** → pannello dei pesi, mappa a riquadri, settori, rischio per titolo.
            2. **Cosa posso aspettarmi in futuro?** → tre proiezioni (storica, completa, solo DCF) e il loro confronto.
            3. **Che qualità hanno i singoli titoli?** → tabella *Analisi NEXUS dei titoli* (score + DCF di ognuno).
            4. **Come si è comportato in passato e quanto rischio porta?** → analisi storica, tutte le metriche, VaR, drawdown, stress test, fattori.

            **Tutto è in euro**: ogni prezzo in dollari, sterline, won, yen ecc. viene convertito al cambio di ogni giorno. È quello che vedi davvero sul conto Fineco: se un titolo USA fa +20% ma il dollaro perde il 10% sull'euro, il tuo guadagno è circa +8%, non +20%.
            """)),
        ("Lettura veloce in 2 minuti", _d("""
            1. **Mappa a riquadri**: ci sono riquadri grandi e rossi? Sono posizioni pesanti su titoli che il DCF giudica cari.
            2. **Peso vs rischio**: c'è un titolo con la barra rossa molto più lunga di quella azzurra? Porta più rischio di quanto pesa.
            3. **Confronto dei metodi**: la concordanza è alta? Allora la stima è robusta. Se è bassa, guarda quale metodo si discosta e perché.
            4. **VaR 99% a 1 anno in euro**: è una perdita che sopporteresti senza vendere nel panico? Se no, il portafoglio è troppo rischioso *per te*.
            5. **Stress test**: quale scenario fa più male? È lì che sei esposto.
            """)),
        ("Una regola d'oro", _d("""
            Nessuna metrica da sola dice se un portafoglio è "buono". Un portafoglio va giudicato su tre assi insieme:
            **rendimento atteso**, **rischio** (quanto può scendere e quanto spesso) e **coerenza** (quanto le diverse stime concordano).
            Un rendimento atteso alto con concordanza bassa, VaR enorme e un solo titolo che porta metà del rischio non è un buon portafoglio: è una scommessa.
            """)),
    ]),

    # ─────────────────────────────────────────────────────────────
    ("⚖️ Costruzione del portafoglio: pesi, mappa, preset", [
        ("Pesi e normalizzazione", _d("""
            **Cos'è:** la quota di capitale assegnata a ogni titolo.

            **Come funziona:** inserisci i ticker, partono tutti con lo stesso peso. Con i cursori puoi dare qualunque valore: NEXUS **normalizza automaticamente a 100%**.
            Esempio: se metti NVDA a 30 e MSFT a 10, i pesi effettivi diventano 75% e 25% (30/40 e 10/40).

            **Perché conta:** il peso determina quanto ogni titolo incide su rendimento e rischio. Ma attenzione: *peso ≠ rischio* (vedi "Contributo al rischio").
            """)),
        ("I quattro pesi pronti", _d("""
            - **⚖️ Parti uguali** — ogni titolo pesa 1/N. Semplice, robusto, spesso difficile da battere nel lungo periodo perché non dipende da stime che possono essere sbagliate.
            - **🛡️ Risk parity** — ogni titolo porta **lo stesso rischio**. I titoli molto volatili (es. un semiconduttore) ricevono meno peso, quelli stabili (es. una utility) di più. Si calcola in modo iterativo: si aumenta il peso dei titoli che contribuiscono poco al rischio e si riduce quello degli altri finché i contributi sono uguali.
            - **📉 Minima volatilità** — la combinazione con la volatilità più bassa possibile, con un massimo del 30% per titolo. Ignora i rendimenti attesi: guarda solo il rischio e le correlazioni.
            - **🧠 Ottimale NEXUS** — massimizza *rendimento atteso − ½ × avversione al rischio × varianza*, con avversione al rischio 2,5 e massimo 30% per titolo. Il rendimento atteso è quello forward-looking di NEXUS (DCF + CAPM + analisti), **non** il rendimento passato: è la differenza principale rispetto al vecchio Markowitz, che tendeva a mettere tutto sui titoli saliti di più negli ultimi anni.

            **Limite:** l'ottimale è buono quanto le stime che usa. Usalo come punto di partenza, non come verità.
            """)),
        ("Mappa a riquadri (treemap)", _d("""
            **Area di ogni riquadro** = peso del titolo. **Raggruppamento** = settore.
            **Colore** = differenza tra prezzo e fair value DCF mediano:
            - **verde** → il prezzo è *sotto* il valore stimato (sconto, potenziale sottovalutazione);
            - **rosso** → il prezzo è *sopra* il valore stimato (premio, potenziale sopravvalutazione);
            - **grigio** → titolo senza DCF (ETF, banche/assicurazioni, dati insufficienti).

            Dentro ogni riquadro trovi peso, sconto/premio DCF e score NEXUS.
            **Come usarla:** cerca riquadri **grandi e rossi** (molto peso su titoli cari) e **piccoli e verdi** (poco peso su titoli a sconto).
            """)),
        ("I cinque numeri sopra la mappa", _d("""
            - **Rendimento atteso** — media pesata dei rendimenti attesi dei titoli (vedi sezione "Rendimento atteso"). È una stima annua in euro.
            - **Volatilità attesa** — √(w' Σ w), dove Σ è la matrice di covarianza degli ultimi 2 anni in euro (con *shrinkage*, vedi sotto). Dice di quanto oscilla tipicamente il portafoglio in un anno: con 16%, un anno "normale" (2 anni su 3) sta tra circa −16% e +16% attorno alla media.
            - **Sharpe atteso** — (rendimento atteso − risk-free) / volatilità attesa. Sopra 0,4-0,5 per un portafoglio azionario è buono.
            - **Valore DCF vs prezzo** — media pesata di (fair value DCF / prezzo − 1) sui titoli che hanno un DCF. +15% = il portafoglio, nel complesso, vale il 15% più del suo prezzo secondo i DCF.
            - **Titoli effettivi** — 1 / Σw². Quanti titoli "veri" hai a parità di peso. 10 titoli con pesi uguali = 10; 10 titoli con uno al 50% e gli altri divisi in parti uguali = circa 3,6. Accanto: il titolo che porta più rischio e la sua quota.
            """)),
        ("Contributo al rischio (peso vs rischio)", _d("""
            **Cos'è:** la quota della volatilità totale del portafoglio che deriva da ogni titolo.

            **Formula:** contributo_i = w_i × (Σ w)_i / σ²_p. La somma dei contributi è 100%.

            **Perché è fondamentale:** un titolo molto volatile e molto correlato con gli altri porta più rischio di quanto pesa. Esempio tipico: NVDA al 10% può portare il 25-30% del rischio di un portafoglio di big tech.

            **Come leggerlo:** barra rossa (rischio) molto più lunga di quella azzurra (peso) → quel titolo domina il rischio. Se vuoi un portafoglio equilibrato, i due valori dovrebbero essere simili (è esattamente ciò che fa il risk parity).
            """)),
        ("Covarianza con shrinkage", _d("""
            La covarianza stimata dai dati storici è rumorosa: con pochi anni e molti titoli contiene correlazioni "casuali" che l'ottimizzatore sfrutta come se fossero vere.
            NEXUS la "restringe" (shrinkage) al 30% verso una matrice più stabile in cui tutte le coppie hanno la correlazione media. È la tecnica di Ledoit-Wolf, standard nei gestori professionali: riduce gli errori di stima e rende i pesi ottimali molto più stabili.
            """)),
    ]),

    # ─────────────────────────────────────────────────────────────
    ("🎯 Rendimento atteso e analisi NEXUS dei titoli", [
        ("Come nasce il rendimento atteso di ogni titolo", _d("""
            Per ogni titolo NEXUS combina tre stime indipendenti:

            | Fonte | Peso | Cosa misura |
            |---|---|---|
            | **DCF** | 40% | rendimento annuo del prezzo atteso a 3 anni dal DCF Pro (con convergenza prezzo → valore) |
            | **CAPM** | 40% | rendimento "di equilibrio" richiesto per il rischio di mercato: risk-free + beta × 4,5% |
            | **Analisti** | 20% | **metà** del rialzo implicito nel target medio degli analisti (solo con almeno 3 analisti) |

            Se una fonte manca (es. un ETF non ha DCF), i pesi si ridistribuiscono sulle altre. Il risultato è limitato tra −25% e +40% annuo per evitare valori assurdi.

            **Perché metà del target degli analisti?** Gli studi mostrano che i target a 12 mesi sono sistematicamente ottimisti (in media sovrastimano di 10-15 punti) e inseguono il prezzo. Dimezzarli è una correzione prudente.

            **Perché combinare tre fonti?** Ognuna sbaglia in modo diverso: il DCF dipende dalle ipotesi di crescita, il CAPM ignora le valutazioni, gli analisti sono ottimisti. La media riduce l'errore.
            """)),
        ("CAPM, beta e premio al rischio", _d("""
            **CAPM:** rendimento atteso = risk-free + β × premio per il rischio azionario (ERP).
            - **Risk-free in euro**: rendimento dell'ultimo anno dell'ETF sul tasso €STR (XEON), cioè il tasso "senza rischio" della zona euro letto dal mercato.
            - **Beta**: sensibilità del titolo al benchmark scelto, calcolata sui rendimenti giornalieri in euro degli ultimi 3 anni. β = 1,3 → se il mercato fa +10%, il titolo tende a fare +13%.
            - **ERP 4,5%**: il rendimento extra che gli investitori chiedono per tenere azioni invece di titoli di stato (stima in linea con il premio implicito calcolato da Damodaran).
            """)),
        ("Tabella 'Analisi NEXUS dei titoli'", _d("""
            - **Score NEXUS** — lo stesso punteggio 0-100 della pagina del singolo titolo (qualità, valutazione, redditività, momentum, bassa volatilità). Verde ≥ 65, giallo 45-65, rosso < 45.
            - **Prezzo / Fair value DCF** — prezzo attuale e valore intrinseco mediano dei 5.000 scenari DCF del titolo.
            - **Sconto/premio** — fair value / prezzo − 1. +25% = il titolo vale il 25% più del prezzo.
            - **Prob. sottovalutato** — quota dei 5.000 scenari DCF in cui il valore supera il prezzo.
            - **Atteso DCF/anno, Atteso CAPM, Analisti (½)** — le tre componenti del rendimento atteso.
            - **Rend. atteso usato** — la media pesata finale che entra nelle proiezioni e nell'ottimizzazione.

            **Perché alcuni titoli non hanno DCF:** gli ETF sono panieri di titoli (non hanno un bilancio proprio); per banche e assicurazioni il DCF sui flussi di cassa operativi non ha senso perché il debito è la loro materia prima; per titoli con dati insufficienti su Yahoo il modello non viene calcolato invece di produrre numeri sbagliati.
            """)),
    ]),

    # ─────────────────────────────────────────────────────────────
    ("🔮 Le proiezioni: concetti comuni", [
        ("Scenari, percentili e mediana", _d("""
            Ogni proiezione genera **5.000 futuri possibili** del portafoglio. Non esiste "la" previsione: esiste una distribuzione di possibilità.

            - **Percentile p** = valore sotto cui cade il p% degli scenari. p95 = solo il 5% degli scenari fa meglio; p5 = solo il 5% fa peggio.
            - **Mediana (p50)** = lo scenario centrale: metà dei futuri fa meglio, metà peggio. Si usa la mediana e non la media perché i rendimenti composti sono asimmetrici: pochi scenari molto positivi alzano la media, ma l'investitore "tipico" vive la mediana.
            - **Range 80% (p10-p90)** = l'intervallo che contiene 8 scenari su 10.
            - **Probabilità di guadagno** = quota di scenari che a quella data valgono più del capitale di oggi.
            - **Scenario peggiore 5%** = il p5: in 1 caso su 20 andrà peggio di così.
            """)),
        ("I 7 scenari (Bull estremo → Bear estremo)", _d("""
            | Scenario | Percentile | Significato |
            |---|---|---|
            | Bull estremo | p95 | solo 1 futuro su 20 fa meglio |
            | Bull | p85 | |
            | Bull moderato | p70 | |
            | **Base** | **p50** | **lo scenario centrale** |
            | Bear moderato | p30 | |
            | Bear | p15 | |
            | Bear estremo | p5 | solo 1 futuro su 20 fa peggio |

            Nei grafici le **linee spesse** sono questi percentili calcolati mese per mese (per questo sono lisce); le **linee sottili** sono singoli scenari, colorati dal rosso (peggiori) al verde (migliori) in base al risultato alla scadenza scelta.
            """)),
        ("Orizzonti e date", _d("""
            Le scadenze (1, 3, 5, 10 anni) partono **dal giorno in cui apri la pagina**: oggi 1 anno significa esattamente tra 12 mesi. Il valore è espresso in euro sul **capitale** che inserisci (di default 10.000 €).
            Con "Oggi" la proiezione solo DCF mostra il valore intrinseco attuale del portafoglio; storica e completa, che non hanno un "valore di oggi", mostrano 1 anno.
            """)),
        ("Rendimento annuo vs totale", _d("""
            Totale = valore finale / capitale − 1. Annuo = (valore finale / capitale)^(1/anni) − 1 (rendimento composto).
            Esempio: +46% in 3 anni = +13,4% l'anno, non +15,3% (46/3), perché gli interessi si compongono.
            """)),
        ("Confronto dei metodi, sintesi NEXUS e concordanza", _d("""
            - **Schede colorate**: mediana, rendimento annuo, range e probabilità di guadagno di ogni metodo alla scadenza scelta.
            - **Grafico sovrapposto**: la linea è la mediana di ogni metodo, la fascia scura contiene il 50% centrale degli scenari, quella chiara l'80%.
            - **Sintesi NEXUS**: **mediana** delle mediane dei metodi. Con tre metodi è quello che sta in mezzo: se uno solo dei modelli è troppo ottimista o pessimista (per esempio il DCF su un titolo molto ciclico), non trascina la sintesi come farebbe una media. È la stima centrale più robusta perché non dipende da un solo modello.
            - **Concordanza**: differenza tra il rendimento annuo mediano più alto e più basso.
              - **Alta** (< 3 punti): metodi molto diversi arrivano alla stessa conclusione → segnale robusto.
              - **Media** (3-7 punti): stima ragionevole ma incerta.
              - **Bassa** (> 7 punti): le ipotesi contano moltissimo. Tipico: la storica è molto più alta delle altre perché gli ultimi anni sono stati eccezionali (es. boom dell'AI): il passato non si ripeterà necessariamente.
            """)),
    ]),

    # ─────────────────────────────────────────────────────────────
    ("📜🔮🎯 I tre metodi di proiezione", [
        ("📜 Proiezione storica (block bootstrap)", _d("""
            **Domanda:** *se il futuro somiglia al passato?*

            **Come funziona:** si prendono i rendimenti giornalieri **reali** in euro dei tuoi titoli (fino a 10 anni di storia comune) e si costruiscono futuri "ricucendo" **blocchi di giorni consecutivi** pescati a caso (lunghezza media 20 sedute). Si pesca la stessa data per tutti i titoli.

            **Perché a blocchi e non giorno per giorno:** i mercati hanno memoria della volatilità — i giorni agitati arrivano in gruppo (es. marzo 2020). Pescare blocchi conserva questi gruppi, i crolli veri e le correlazioni reali tra i titoli. È la tecnica di Politis-Romano (*stationary bootstrap*).

            **Pregi:** nessuna ipotesi su distribuzioni o modelli; code e crolli sono quelli veri.
            **Limiti:** ripete il passato. Se gli ultimi anni sono stati eccezionali (NVDA +200%), la proiezione li considera normali. Con meno di 3 anni di storia comune è poco affidabile (NEXUS lo segnala).
            """)),
        ("🔮 Proiezione completa", _d("""
            **Domanda:** *cosa è ragionevole aspettarsi da oggi?*

            **Ingredienti:**
            1. **Rendimenti attesi forward-looking** di ogni titolo (DCF + CAPM + analisti).
            2. **Covarianza reale** degli ultimi 2 anni in euro, con shrinkage.
            3. **Code spesse**: gli shock seguono una t di Student con 5 gradi di libertà invece della curva normale → i crolli del 20-30% sono molto più frequenti che in un modello "normale", come nella realtà.
            4. **Crolli simultanei**: lo shock estremo è comune a tutti i titoli nello stesso mese (quando il mercato crolla, crolla quasi tutto insieme).
            5. **Contesto macro**: la volatilità del primo anno è scalata in base al VIX attuale rispetto alla sua mediana decennale (regime *calmo*, *normale*, *teso*), e torna normale entro il secondo anno.
            6. **Ribilanciamento mensile** ai pesi scelti.

            **Pregi:** non ripete ciecamente il passato, incorpora valutazioni e contesto attuale.
            **Limiti:** dipende dalla qualità dei rendimenti attesi.
            """)),
        ("🎯 Proiezione solo DCF", _d("""
            **Domanda:** *se il mercato riconosce il valore delle aziende?*

            **Come funziona:** per ogni titolo con DCF si generano 5.000 scenari DCF (crescita, margini, reinvestimento, WACC, crescita terminale, ROIC). Ogni scenario dà un valore intrinseco nel tempo. Il prezzo **parte da quello di mercato di oggi** e converge verso il valore: lo scarto prezzo-valore **si dimezza ogni 2,5 anni** (ordine di grandezza osservato negli studi sulla *mean reversion* delle valutazioni).

            **Correlazione tra titoli:** gli scenari non sono indipendenti.
            - Crescita, margini e reinvestimento dei titoli sono correlati come i loro rendimenti storici (se il ciclo tech va bene, va bene per tutti i titoli tech).
            - WACC e crescita terminale sono correlati all'80% tra tutti i titoli, perché dipendono da tassi e premio al rischio, che sono comuni.

            Senza correlazione la diversificazione risulterebbe finta e il range troppo stretto.

            **Titoli senza DCF** (ETF, finanziarie): seguono un modello di mercato (rendimento CAPM e volatilità storica) con lo stesso shock correlato.

            **Con "Oggi"**: mostra il **valore DCF del portafoglio** in euro rispetto al prezzo di mercato.
            """)),
    ]),

    # ─────────────────────────────────────────────────────────────
    ("📈 Analisi storica: performance, contributi, correlazioni", [
        ("Periodo, ribilanciamento e conversione in euro", _d("""
            L'analisi storica usa il periodo scelto (1, 3 o 5 anni). Se un titolo è quotato da meno tempo, il periodo si accorcia alla data di quotazione (NEXUS lo segnala).
            Il portafoglio viene **ribilanciato ogni mese** ai pesi scelti: è più realistico del ribilanciamento giornaliero (che nessuno fa) e del "compra e dimentica" (che lascia i pesi derivare senza controllo).
            """)),
        ("Grafico della performance e drawdown", _d("""
            **Sopra:** quanto sarebbero diventati 10.000 € investiti all'inizio del periodo, confrontati con il benchmark.
            **Sotto:** il drawdown, cioè quanto il portafoglio era sotto il suo massimo precedente in ogni giorno. Il benchmark è tratteggiato: se il tuo drawdown è sistematicamente più profondo, stai prendendo più rischio del mercato.
            """)),
        ("Da dove arriva il rendimento (contributi)", _d("""
            Per ogni titolo, quanti **punti percentuali** del rendimento totale ha portato, divisi in:
            - **effetto titolo** (verde/rosso): il movimento del prezzo nella sua valuta;
            - **effetto cambio** (viola): il guadagno o la perdita dovuti alla valuta.

            I contributi giornalieri sono collegati con il **metodo di Cariño**, così la somma dei contributi è esattamente uguale al rendimento totale (con una semplice somma non tornerebbe, per via della composizione).
            """)),
        ("Correlazioni", _d("""
            Correlazione dei rendimenti giornalieri in euro (ultimi 2 anni), da −1 a +1.
            - **> 0,7** (rosso intenso): i due titoli si muovono quasi insieme → diversificazione scarsa.
            - **0,3-0,7**: tipico tra azioni.
            - **< 0,3** (blu/scuro): buona diversificazione.

            Attenzione: nelle crisi le correlazioni salgono verso 1 (tutto scende insieme). È uno dei motivi per cui la proiezione completa usa shock comuni nelle code.
            """)),
        ("Calendario mensile e metriche a 12 mesi", _d("""
            **Calendario:** rendimento di ogni mese in euro; l'ultima colonna è il rendimento dell'anno (da inizio anno per l'anno in corso).
            **Andamento a 12 mesi:** rendimento, volatilità e Sharpe calcolati su finestre mobili di 12 mesi. Servono a capire se il portafoglio è stabile nel tempo o se i risultati dipendono da un solo periodo fortunato.
            """)),
        ("Tabella dei singoli titoli", _d("""
            Per ogni titolo: valuta, peso, **CAGR nella sua valuta** e **in euro**, l'**effetto cambio annuo** (differenza tra i due), volatilità, max drawdown, beta verso l'S&P 500 e contributo al rendimento del portafoglio.
            """)),
    ]),

    # ─────────────────────────────────────────────────────────────
    ("📊 Tutte le metriche: rendimento, rischio, rapporti", [
        ("📈 Rendimento", _d("""
            - **Rendimento totale** — valore finale / iniziale − 1.
            - **CAGR** (Compound Annual Growth Rate) — rendimento annuo composto: (valore finale / iniziale)^(1/anni) − 1. È il numero corretto per confrontare investimenti su periodi diversi. *Non* è la media aritmetica dei rendimenti annui, che lo sovrastima (+50% e −50% hanno media 0%, ma il CAGR è −13,4%).
            - **Mese / giorno migliore e peggiore** — gli estremi registrati. Il giorno peggiore dice quanto può far male una singola seduta.
            - **Giorni / mesi positivi** — quota di periodi in guadagno. Un portafoglio azionario ha tipicamente 52-55% di giorni positivi e 60-65% di mesi positivi.
            """)),
        ("🛡️ Rischio", _d("""
            - **Volatilità annua** — deviazione standard dei rendimenti giornalieri × √252. Misura l'ampiezza tipica delle oscillazioni. Riferimenti: MSCI World ~15%, Nasdaq ~22%, singola big tech 30-50%.
            - **Downside deviation** — come la volatilità, ma considera **solo i giorni negativi**. Più rilevante per l'investitore: le oscillazioni al rialzo non sono un problema.
            - **Max drawdown** — la perdita peggiore dal massimo al minimo successivo. È la misura di rischio più "emotiva": dice quanto avresti visto scendere il conto nel momento peggiore.
            - **Drawdown attuale** — quanto sei sotto il massimo storico oggi (0% = sei sui massimi).
            - **VaR / CVaR 95% a 1 giorno** — vedi sezione Value at Risk.
            - **Ulcer index** — √(media dei drawdown al quadrato). Combina profondità **e durata** dei cali: due portafogli con lo stesso max drawdown possono avere ulcer molto diversi se uno recupera in un mese e l'altro in due anni.
            - **Tempo sotto il massimo** — quota di giorni passati in drawdown. Anche un ottimo portafoglio sta spesso sotto i massimi (60-80% del tempo è normale).
            - **Recupero medio / massimo** — numero di sedute dal picco al ritorno sul massimo, per i drawdown chiusi. Dice quanta pazienza serve.
            """)),
        ("⚖️ Rischio / rendimento", _d("""
            - **Sharpe** — (CAGR − risk-free) / volatilità. Rendimento extra per unità di rischio. < 0,5 modesto, 0,5-1 buono, > 1 ottimo (raro e spesso non persistente).
            - **Sortino** — (CAGR − risk-free) / downside deviation. Come lo Sharpe ma penalizza solo i ribassi. > 1 buono.
            - **Calmar** — CAGR / |max drawdown|. Quanto rendi per ogni punto di perdita massima. > 0,5 buono, > 1 ottimo.
            - **Omega** — somma dei guadagni sopra il risk-free giornaliero / somma delle perdite sotto. Usa tutta la distribuzione, non solo media e varianza. > 1 = i guadagni superano le perdite; > 1,2-1,3 è buono su base giornaliera.
            - **Pain ratio** — (CAGR − risk-free) / drawdown medio (*pain index*). Come il Calmar ma usa il drawdown medio di tutto il periodo invece del solo peggiore: più stabile.
            """)),
        ("🎯 Rispetto al benchmark", _d("""
            - **Alpha annuo** — CAGR − [risk-free + β × (CAGR benchmark − risk-free)]. Il rendimento che **non** si spiega con l'esposizione al mercato. Positivo = hai fatto meglio di quanto giustificato dal rischio di mercato preso.
            - **Beta** — sensibilità al benchmark. 1 = si muove come il mercato; 1,3 = amplifica del 30%; 0,7 = attenua.
            - **Correlazione / R²** — quanto il portafoglio si muove insieme al benchmark. R² = correlazione²: quota della variabilità spiegata dal benchmark. R² 0,9 = sei quasi un fondo indice.
            - **Tracking error storico** — volatilità annua della differenza giornaliera tra portafoglio e benchmark. Quanto ti sei discostato.
            - **Tracking error atteso** — lo stesso, ma stimato **con i pesi di oggi** sulla covarianza degli ultimi 2 anni: quanto ti aspetti di discostarti in futuro. 2-5% = gestione vicina al benchmark; > 8% = portafoglio molto diverso dal mercato.
            - **Information ratio** — (CAGR − CAGR benchmark) / tracking error. La "qualità" dell'extra-rendimento: > 0,5 buono, > 1 eccellente.
            - **Up / down capture** — rendimento medio del portafoglio nei mesi di rialzo (o ribasso) del benchmark, in % del benchmark. Ideale: up > 100%, down < 100% (prendi più rialzi e meno ribassi).
            - **Batting average** — quota di mesi in cui hai battuto il benchmark. > 50% = batti il mercato più spesso di quanto perdi.
            """)),
        ("📐 Forma della distribuzione", _d("""
            - **Asimmetria (skewness)** — misura se i movimenti estremi sono più frequenti al ribasso o al rialzo. Negativa (tipica delle azioni): i crolli sono più ampi dei rialzi. Positiva: qualche rialzo molto forte (tipico di titoli growth "lottery").
            - **Curtosi in eccesso** — quanto sono "spesse" le code rispetto alla curva normale (0). Azioni: tipicamente 3-10. Alta curtosi = eventi estremi frequenti: il VaR calcolato con la curva normale sottostima il rischio.
            - **Eventi estremi (oltre 3σ)** — quota di giorni con movimenti oltre 3 deviazioni standard. Con la curva normale sarebbero lo 0,27%; NEXUS mostra quante volte più frequenti sono nei tuoi dati (tipicamente 2-5 volte).
            - **Grafico della distribuzione** — istogramma dei rendimenti giornalieri reali (rosso oltre il VaR 95%) con sopra la curva normale tratteggiata: la differenza nelle code è il rischio che i modelli "normali" non vedono.
            """)),
        ("🧩 Concentrazione e diversificazione", _d("""
            - **HHI (Herfindahl-Hirschman)** — Σ pesi² × 10.000. < 1.500 diversificato, 1.500-2.500 moderatamente concentrato, > 2.500 concentrato. 10 titoli uguali = 1.000; un titolo al 50% porta da solo l'HHI ad almeno 2.500.
            - **Titoli effettivi** — 10.000 / HHI. Il numero di titoli equivalenti a pesi uguali.
            - **Peso massimo / primi 3** — concentrazione dei pesi.
            - **Rischio dei primi 3** — quota di volatilità portata dai 3 titoli più rischiosi. Se è > 70%, il resto del portafoglio conta poco.
            - **Diversification ratio** — Σ(w × volatilità dei titoli) / volatilità del portafoglio. Misura quanto la diversificazione abbatte il rischio: 1 = nessun beneficio (titoli perfettamente correlati); 1,3-1,6 tipico; > 1,6 ottima diversificazione.
            """)),
    ]),

    # ─────────────────────────────────────────────────────────────
    ("🛡️ Value at Risk, CVaR e drawdown", [
        ("VaR e CVaR in parole semplici", _d("""
            - **VaR 95% a 1 mese = −8%** significa: *in 19 mesi su 20 non perderai più dell'8%; nel mese rimanente sì*.
            - **CVaR 95% a 1 mese = −11%** significa: *in quel mese su 20, la perdita media sarà dell'11%*.

            Il VaR dice **dove inizia** la zona pericolosa, il CVaR (o *Expected Shortfall*) **quanto è profonda in media**. I regolatori bancari (Basilea) sono passati dal VaR al CVaR proprio perché il VaR ignora quanto si perde oltre la soglia.
            Il 99% guarda eventi più rari (1 su 100) e quindi più gravi.
            """)),
        ("La tabella a tre metodi", _d("""
            | Metodo | Come si calcola | Quando è più affidabile |
            |---|---|---|
            | **Storico** | percentile dei rendimenti reali (a 1 mese e 1 anno su finestre sovrapposte di 21 e 252 sedute) | quando lo storico è lungo e contiene crisi |
            | **Cornish-Fisher** | percentile della curva normale **corretto** per asimmetria e curtosi reali, scalate sull'orizzonte | quando lo storico è breve o non contiene crisi |
            | **Proiezione** | percentile della proiezione completa (5.000 scenari) a 1 mese e 1 anno | per guardare avanti con le stime attuali |

            Ogni cella mostra la perdita in % e **in euro sul tuo capitale**.

            **Come usarla:**
            - Se i tre metodi sono simili, la stima del rischio è solida.
            - Se lo storico è molto più grave degli altri, nel periodo c'è stata una crisi che i modelli considerano rara.
            - Guarda soprattutto **VaR/CVaR 99% a 1 anno in euro**: è la perdita che devi essere pronto a sopportare senza vendere nel panico. Se la cifra ti spaventa, riduci il rischio *prima*, non durante il calo.

            **Cornish-Fisher in dettaglio:** z_cf = z + (z²−1)·S/6 + (z³−3z)·K/24 − (2z³−5z)·S²/36, dove z è il quantile normale, S l'asimmetria e K la curtosi in eccesso. Il CVaR si ottiene come media dei quantili corretti nella coda.
            """)),
        ("Chi porta il rischio: volatilità e CVaR per titolo", _d("""
            Per ogni titolo tre barre: **peso**, **contributo alla volatilità**, **contributo al CVaR 95%**.
            Il contributo al CVaR si calcola sui giorni peggiori del portafoglio (il 5% peggiore): quanto della perdita media di quei giorni viene da ogni titolo.

            È spesso diverso dal contributo alla volatilità: un titolo può essere tranquillo nei giorni normali ma crollare proprio nei giorni peggiori. È **il contributo al CVaR che decide quanto perdi davvero nelle crisi**.
            """)),
        ("I 5 peggiori drawdown", _d("""
            Per ogni episodio: data del **picco**, data del **minimo**, data del **recupero** (ritorno sul picco; "in corso" se non ancora avvenuto), **profondità**, sedute di **discesa**, sedute di **risalita** e **durata totale**.

            Dice molto più del solo max drawdown: un −30% recuperato in 4 mesi è molto diverso da un −30% che richiede 3 anni. Le durate sono in sedute di borsa (circa 252 in un anno).
            """)),
    ]),

    # ─────────────────────────────────────────────────────────────
    ("💥 Stress test, valute e fattori", [
        ("Stress test storici", _d("""
            Il rendimento che il portafoglio **di oggi** avrebbe avuto durante 8 crisi reali, calcolato sui **prezzi veri in euro** di quei periodi (dal picco al minimo del mercato):
            crisi finanziaria 2008-09, crisi del debito euro 2011, svalutazione dello yuan 2015, rialzo dei tassi Fed Q4 2018, crollo Covid 2020, inflazione e tassi 2022, carry trade sullo yen agosto 2024, dazi USA aprile 2025.

            Se un titolo all'epoca non era quotato, il suo comportamento è stimato con il suo **beta verso l'S&P 500** × il calo dell'S&P 500 in euro, e la nota sotto il grafico dice quanta parte del portafoglio è calcolata con prezzi reali.
            """)),
        ("Stress test ipotetici", _d("""
            Cosa succederebbe al portafoglio se domani accadesse uno shock specifico:
            mercato USA −20%, crollo tipo 2008 (−40%), tecnologia −25%, semiconduttori −30%, small cap −25%, tassi USA +1%, petrolio −30%, dollaro −10% sull'euro.

            **Come si calcola:** per ogni titolo si stima la **sensibilità (beta)** al fattore dello shock, su 3 anni di rendimenti settimanali nella valuta del titolo. Impatto del titolo = beta × shock; impatto del portafoglio = Σ peso × impatto.
            - **Tassi +1%**: si traduce in un calo di circa il 7% dei Treasury a 7-10 anni (durata ≈ 7). I titoli che soffrono quando i bond scendono (growth, immobiliare, utility) mostrano impatti negativi; le banche spesso positivi.
            - **Dollaro −10%**: effetto diretto di conversione su tutto ciò che è quotato in dollari (o in valute agganciate come HKD): in euro vale il 10% in meno.

            **Heatmap sotto:** il contributo di ogni titolo a ogni scenario, in punti percentuali. Mostra *chi* ti fa male in *quale* scenario.

            **Limiti:** sono stime di primo ordine (lineari). Non catturano effetti a catena (es. un calo del petrolio che fa scendere anche il mercato) né il fatto che nelle crisi i beta tendono ad aumentare.
            """)),
        ("Esposizione valutaria", _d("""
            La quota del portafoglio in ogni valuta e, al centro, quanta parte è **fuori dall'euro**. Per un investitore italiano il cambio è un rischio a sé: su orizzonti di 1-3 anni EUR/USD può muoversi del 10-20%, quanto un anno di rendimento azionario. Il dollaro tende però a rafforzarsi nelle crisi, attenuando le perdite dei titoli USA per chi investe in euro.
            """)),
        ("Esposizione ai fattori", _d("""
            **Cos'è:** una regressione multipla dei rendimenti settimanali del portafoglio (3 anni, in valuta locale) su sei fattori costruiti con ETF:

            | Fattore | Costruzione | Beta positivo significa |
            |---|---|---|
            | Mercato | S&P 500 (SPY) | sensibilità al mercato USA (1 = come il mercato) |
            | Small cap vs large | Russell 2000 − S&P 500 | inclinazione verso le piccole società |
            | Value vs growth | Russell 1000 Value − Growth | inclinazione verso titoli "economici" |
            | Momentum | MTUM − SPY | segui i titoli in trend positivo |
            | Qualità | QUAL − SPY | inclinazione verso aziende redditizie e solide |
            | Tassi (bond) | Treasury 7-10 anni (IEF) | guadagni quando i tassi scendono |

            **Come si legge:**
            - le barre piene hanno |t| ≥ 2 (statisticamente significative), quelle trasparenti no: in quel caso l'esposizione non è distinguibile dal rumore;
            - **R²** = quota dei movimenti del portafoglio spiegata dai fattori; il resto (1 − R²) è **rischio specifico** dei tuoi titoli;
            - **alpha** = rendimento annuo non spiegato dai fattori.

            **Perché serve:** due portafogli con titoli diversi possono avere la stessa scommessa nascosta (es. tutto growth + momentum). Se il fattore growth va male, scendono insieme.
            """)),
    ]),

    # ─────────────────────────────────────────────────────────────
    ("⚠️ Limiti, fonti dei dati e buone pratiche", [
        ("Fonti dei dati", _d("""
            Prezzi, bilanci, stime e cambi da Yahoo Finance; tasso privo di rischio in euro dall'ETF XEON (€STR); VIX per il regime di mercato; ETF settoriali e di stile (SPY, IWM, IWD, IWF, MTUM, QUAL, XLK, SOXX, IEF) e future sul petrolio per fattori e stress test.
            I dati di Yahoo sono gratuiti e in genere buoni sui titoli USA ed europei, meno completi su quelli asiatici: quando mancano, NEXUS lo segnala invece di inventare numeri.
            """)),
        ("Cosa le proiezioni NON sono", _d("""
            Non sono previsioni del prezzo di domani: sono **mappe delle possibilità** coerenti con le ipotesi di ogni metodo. Il mercato può restare lontano dai valori intrinseci per anni, e le crisi vere possono essere peggiori di qualunque scenario simulato.
            """)),
        ("Buone pratiche", _d("""
            1. Decidi i pesi guardando **insieme** rendimento atteso, contributo al rischio e VaR in euro, non un numero solo.
            2. Preferisci portafogli in cui **nessun titolo porta più del 25-30% del rischio** e in cui il CVaR 99% a 1 anno in euro è una cifra che sopporteresti.
            3. Se la **concordanza è bassa**, riduci le posizioni dove i metodi divergono di più.
            4. Ricontrolla dopo le trimestrali: DCF e score cambiano con i nuovi bilanci.
            5. Ribilancia con regole (es. ogni 6 mesi o quando un peso si sposta di oltre 5 punti), non sull'emozione del momento.
            """)),
    ]),
]


def render_portfolio_glossary():
    st.markdown(f"<div style='font-size:1.05rem;font-weight:700;color:{C['text']};margin:30px 0 8px;padding-bottom:6px;"
                f"border-bottom:1px solid {C['border']}'>📚 Glossario del Portfolio Lab · guida completa</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.82rem;color:{C['muted']};margin-bottom:10px'>Ogni elemento della pagina spiegato: "
                f"cos'è, come si calcola, come si legge e quali valori sono buoni o preoccupanti.</div>", unsafe_allow_html=True)
    for title, items in SECTIONS:
        with st.expander(title, expanded=False):
            for i, (head, body) in enumerate(items):
                if i:
                    st.markdown("---")
                st.markdown(f"### {head}")
                st.markdown(body)
