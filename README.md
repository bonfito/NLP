# NLP Study Agent

Assistente di studio per il corso di **Natural Language Processing** (prof. F. Tamburini, Unibo, a.a. 2026/27).
Progetto d'esame n. 1: agente LLM con **LangGraph**. Risponde a domande sui materiali del corso (slide, tutorial,
articoli), indica da quale file e macroargomento ricava la risposta, fa ripassi e genera quiz a risposta multipla.

Il prof ha approvato l'idea chiedendo di usare **tutti** i materiali linkati sul sito, non solo le slide.

## Architettura

```
START → router ─┬─ offtopic → END
                └─ retrieve ─┬─ quiz → END
                     ▲       └─ answer → judge ─┬─ ok → END
                     │                          └─ non sostenuta (max MAX_REVISIONS) → rewrite ─┘
```

| Nodo | Cosa fa | File |
|---|---|---|
| router | classifica: `theory` / `quiz` / `review` / `offtopic`; produce una query di ricerca **in inglese** (materiali in inglese, domande in italiano) | `graph.py`, `prompts.py` |
| retrieve | ricerca per similarità nel vector store (Chroma) | `store.py` |
| answer | risposta in italiano con marcatori `[n]`; le **fonti sono costruite dal codice** dai metadati, non dal modello | `graph.py`, `nodes/helpers.py` |
| judge | verifica che la risposta sia sostenuta dai passaggi; se no, riformula la query e torna a `retrieve` (ciclo limitato) | `graph.py` |
| quiz | domande a scelta multipla in JSON validato, con spiegazione e fonte | `graph.py` |

Lo **State** (`state.py`) è il contratto tra i nodi: messaggi, passaggi recuperati, numero di cicli di revisione.
Le tesi personali del docente (`stance: professor_opinion` in `data/course_map.yaml`) sono marcate nel prompt e
presentate come sue tesi.

## Come si usa

Guida passo-passo all'installazione (Windows/PowerShell): [`docs/GUIDA_INSTALLAZIONE.pdf`](docs/GUIDA_INSTALLAZIONE.pdf).

```bash
pip install -r requirements.txt
pip install -e .
cp .env.example .env                  # scegliere LLM (Groq gratuito o Ollama locale) e modello di embedding
# mettere i materiali in data/raw/    (NON vanno su GitHub: sono coperti da .gitignore)
python -m nlp_agent.cli index         # ingestion + embeddings (usa OCR dove serve)
python -m nlp_agent.cli chat          # chat interattiva
python -m nlp_agent.cli ask "Che cos'è la self-attention?"
python -m nlp_agent.cli quiz "tokenization"   # quiz interattivo: corregge e salva l'esito
python -m nlp_agent.cli progress              # risultati per macroargomento e cosa ripassare
streamlit run app/streamlit_app.py            # interfaccia web (chat, quiz cliccabile, pannello progressi)
python eval/run_eval.py               # valutazione agente vs. stesso LLM senza retrieval
python -m pytest                      # test (senza modelli né rete: LLM ed embedder finti)
python scripts/inspect_ingest.py      # chunk per file e avvisi, senza embeddings
```

Per l'OCR serve `tesseract` installato nel sistema.

### Configurazione LLM consigliata (gratuita)

Chiave gratuita su console.groq.com (da non condividere), poi nel file `.env`:

```
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_API_KEY=la_tua_chiave
LLM_MODEL=openai/gpt-oss-120b
LLM_REASONING_EFFORT=low
```

In alternativa Ollama in locale (es. `qwen3.5:9b`): nessun limite ma 5-11 minuti a domanda su CPU.

### Progressi e interfaccia web

Ogni risposta ai quiz viene registrata in `data/progress.json` (ignorato da git) con il macroargomento della fonte.
Il nodo `progress` del grafo risponde a domande come «come sto andando?» o «cosa devo ripassare?» leggendo quel file,
senza LLM: i numeri sono calcolati, non generati. Un macroargomento sotto il 70% è segnalato «da ripassare».
L'interfaccia Streamlit usa lo stesso grafo, mantiene la cronologia della conversazione e mostra le fonti in un riquadro.

## Materiali e ingestion

`data/course_map.yaml` associa ogni file a parte (I/II/III/Extra), macroargomento e tipo (slide / articolo /
tutorial / libro). Il locator di citazione è *slide N* per le slide, *pp. N* per articoli, *sezione «…»* per gli HTML.

- **Libro SLP (Jurafsky & Martin): escluso** per scelta del team (`exclude:` nella mappa). Va dichiarato nella relazione.
- Voci con `verified: false` hanno la classificazione dedotta dal titolo: **controllatela sulla scaletta del sito**.
- Nomi file normalizzati: `GrammarsAndParsing (1).pdf` e `Milli#U00e8re2024.pdf` (artefatti dello zip) sono riconosciuti.
- `Cap2_RabinerJuang.pdf` e `LinguistGuide2Stats.pdf` sono **scansioni**: passano da OCR (Tesseract, con cache in
  `data/ocr_cache/`). Formule e tabelle OCR possono essere imprecise.

### Limiti noti
- **Slide quasi solo immagini** (es. `Agents.pdf`: 12 pagine su 13 con immagini, le slide di codice sono screenshot;
  anche `SpeechRecognition`, `SpeechSampling`, `NetEmbedding`). Il testo indicizzato è scarso: per queste servono i
  tutorial/articoli. Estensione possibile: descrivere le pagine con un LLM con visione in fase di ingestion.
- **Squilibrio dell'indice:** `FSTTutorial.pdf` (409 pagine) pesa circa il 29% dei chunk. Il retrieval è ibrido
  (denso + BM25, fusione RRF) con al massimo 2 passaggi per file (4 per le slide) e almeno 2 passaggi da slide.
- **Lingua:** documenti in inglese, domande in italiano → serve un embedder multilingua (default
  `intfloat/multilingual-e5-small`) e la query in inglese prodotta dal router.
- Il **judge** è lo stesso LLM che risponde: un judge debole lascia passare errori. Con modelli piccoli verificare a mano un campione.

## Valutazione

`eval/questions.yaml`: **40 domande** (37 di teoria, 3 fuori tema) con risposta attesa, file e macroargomento corretti,
distribuite su Part I, II, III ed Extra. `python eval/run_eval.py` confronta l'agente con lo stesso LLM senza retrieval e
misura correttezza (giudicata da un LLM con la risposta attesa davanti), accuratezza della fonte (file e macroargomento),
interventi del judge, rifiuto delle domande fuori tema, attribuzione delle tesi del docente.

Con Groq `openai/gpt-oss-120b` il piano gratuito (circa 200.000 token al giorno) non basta per un run completo: lo script
salva un checkpoint dopo ogni domanda e riparte da dove si era fermato.

```bash
python eval/run_eval.py --checkpoint eval/results/checkpoint.json
python scripts/merge_eval.py run1.json run2.json -o eval/results/final.json   # unisce più sessioni
```

| Metrica (37 domande di teoria) | Risultato |
|---|---|
| Correttezza agente | 97% (36/37) |
| Correttezza baseline senza retrieval | 73% |
| File atteso tra le fonti / macroargomento atteso | 100% / 100% |
| Tesi del docente attribuite al docente | 100% |
| Domande fuori tema rifiutate | 3/3 |

Cautele: il grader è lo stesso modello che risponde, le risposte attese le abbiamo scritte noi, il campione è piccolo e
le cinque domande rilanciate dopo le correzioni sono state scelte guardando gli errori del primo run. Dettagli nella relazione.
