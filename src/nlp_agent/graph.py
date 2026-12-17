"""Grafo LangGraph: router -> retrieve -> (answer | review | quiz) -> judge -> (fine | rewrite -> retrieve)."""
from __future__ import annotations

import re

from langgraph.graph import END, START, StateGraph

from . import prompts
from .config import Settings
from .llm import LLM, extract_json
from .nodes.helpers import cited_indices, format_passages, normalize_citations, sources_block
from .state import AgentState
from .progress import ProgressStore
from .store import VectorStore

OFFTOPIC_MSG = ("Posso aiutarti solo su argomenti del corso di NLP (embeddings, Transformer, prompting, "
                "parsing, ecc.). Prova a riformulare la domanda in relazione al corso.")
NO_PASSAGES_MSG = "Non ho trovato nei materiali del corso passaggi pertinenti a questa richiesta."
VALID_ROUTES = {"theory", "quiz", "review", "progress", "offtopic"}
MAX_SLIDES_PER_FILE = 4   # un deck di slide ha pochi chunk e spesso è LUI la risposta: più margine che per gli articoli
MAX_PER_FILE = 2          # al massimo 2 chunk per file tra i passaggi: evita che un solo documento lungo affolli i risultati
CANDIDATES_FACTOR = 4     # si recuperano k*4 candidati e poi si applica il limite per file

_MODEL_SOURCES = re.compile(
    r"\n[ \t]*(?:#{1,6}[ \t]*)?\**[ \t]*(?:Fonti|Fonte|Sources?|Riferimenti|Bibliografia)[ \t]*\**[ \t]*(?::.*|(?:\n.*)?)\Z",
    re.IGNORECASE | re.DOTALL,
)


def strip_model_sources(text: str) -> str:
    """Toglie l'elenco 'Fonti:' eventualmente scritto dal modello: le fonti le costruisce il codice dai metadati."""
    return _MODEL_SOURCES.sub("", text).rstrip()


MIN_SLIDES = 2   # le slide hanno poco testo e perdono contro articoli lunghi: ne garantisco almeno 2 se pertinenti


def opinion_note(text: str, passages: list[dict]) -> str:
    """Le tesi personali del docente vanno presentate come sue: se il modello non lo ha detto, la nota la aggiunge il codice."""
    used = cited_indices(text, len(passages)) or list(range(1, len(passages) + 1))
    opinion = [i for i in used if passages[i - 1].get("stance") == "professor_opinion"]
    if not opinion or "docente" in text.lower():
        return ""
    refs = ", ".join(f"[{i}]" for i in opinion)
    return f"\n\nNota: i passaggi {refs} riportano tesi personali del docente (prof. Tamburini), non dati neutri."


_PASSAGE_REF = re.compile(
    r"\(?\s*(?:(?:come\s+)?(?:indicat|descritt|riportat|spiegat|menzionat|dett)[oaie]?\s+)?"
    r"(?:secondo|stando\s+a(?:l|i)|nel|nei|dal|dai|del|dei|in|according\s+to|in)?\s*(?:il\s+|i\s+|the\s+)?"
    r"(?:passagg(?:io|i)|passages?)\s*\[?\d+\]?(?:\s*(?:,|e|and)\s*\[?\d+\]?)*\s*\)?",
    re.IGNORECASE)
_BRACKET_REF = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


def strip_passage_refs(text: str) -> str:
    """Toglie da domande, opzioni e spiegazioni dei quiz i rimandi ai passaggi («secondo il passaggio 5», «[3]»):
    chi fa il quiz non vede i passaggi, quindi la domanda deve reggersi da sola. Il prompt lo vieta già,
    ma il modello non sempre lo rispetta."""
    starts_with_ref = bool(_PASSAGE_REF.match(str(text).lstrip()))
    t = _PASSAGE_REF.sub(" ", str(text))
    t = _BRACKET_REF.sub("", t)
    t = re.sub(r"\s+([?.,;:!])", r"\1", t)
    t = re.sub(r",\s*([?.;:!])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    t = re.sub(r"^[,;:\s]+", "", t)
    return t[:1].upper() + t[1:] if (t and starts_with_ref) else t   # maiuscola solo se il rimando apriva la frase


def _strip_label(option: str) -> str:
    """Toglie un'eventuale etichetta 'A)' / 'B.' che il modello ha già scritto (evita 'A) A) ...')."""
    return re.sub(r"^\s*[A-Da-d][\)\.:]\s+", "", str(option))


def diversify(passages: list[dict], k: int, per_file: int = MAX_PER_FILE, min_slides: int = MIN_SLIDES,
              per_file_slide: int = MAX_SLIDES_PER_FILE) -> list[dict]:
    """Prende i migliori k passaggi con al massimo `per_file` chunk dallo stesso file (ordine di similarità conservato).
    Se tra i candidati ci sono slide ma meno di `min_slides` nella selezione, le migliori slide scartate prendono il
    posto dei passaggi non-slide con punteggio più basso."""
    out, rest, count = [], [], {}
    for p in passages:
        cap = per_file_slide if p.get("kind") == "slide" else per_file
        if count.get(p["file"], 0) < cap and len(out) < k:
            out.append(p)
            count[p["file"]] = count.get(p["file"], 0) + 1
        else:
            rest.append(p)
    slides_in = sum(p.get("kind") == "slide" for p in out)
    extra = [p for p in rest if p.get("kind") == "slide"]
    while slides_in < min_slides and extra:
        victim = next((i for i in range(len(out) - 1, -1, -1) if out[i].get("kind") != "slide"), None)
        if victim is None:
            break
        out.pop(victim)
        out.append(extra.pop(0))
        slides_in += 1
    return out


def _heuristic_route(q: str) -> str:
    ql = q.lower()
    if any(w in ql for w in ("progress", "come sto andando", "punti deboli", "cosa devo ripassare", "miei risultati")):
        return "progress"
    if "quiz" in ql or "scelta multipla" in ql or "risposta multipla" in ql:
        return "quiz"
    if any(w in ql for w in ("ripasso", "ripassa", "riassum", "review")):
        return "review"
    return "theory"


def build_graph(llm: LLM, store: VectorStore, settings: Settings, progress: ProgressStore | None = None):
    """Costruisce e compila il grafo. llm e store sono iniettati, così si possono testare con dei finti."""

    def router(state: AgentState) -> dict:
        q = state["question"]
        data = extract_json(llm.complete(prompts.ROUTER_SYSTEM, q, json_out=True))
        route = data.get("route") if isinstance(data, dict) else None
        if route not in VALID_ROUTES:
            route, data = _heuristic_route(q), {}
        data = data if isinstance(data, dict) else {}
        topic = data.get("topic") or q
        query_en = (data.get("query_en") or "").strip()
        query = topic if route in ("quiz", "review") else (query_en or q)
        return {"route": route, "topic": topic, "query": query,
                "revisions": 0, "corrections": 0, "passages": [], "verdict": {}}

    tracker = progress or ProgressStore(settings.progress_path)

    def progress_node(state: AgentState) -> dict:
        """Nessun retrieval né LLM: il riepilogo è calcolato dal file dei risultati, quindi non può inventare numeri."""
        text = tracker.summary_text()
        return {"answer": text, "sources": [], "messages": [{"role": "assistant", "content": text}]}

    def offtopic(state: AgentState) -> dict:
        return {"answer": OFFTOPIC_MSG, "messages": [{"role": "assistant", "content": OFFTOPIC_MSG}], "sources": []}

    def retrieve(state: AgentState) -> dict:
        k = settings.top_k * (2 if state["route"] in ("quiz", "review") else 1)
        return {"passages": diversify(store.query(state["query"], k=k * CANDIDATES_FACTOR), k)}

    def _finish(state: AgentState, text: str) -> dict:
        text = normalize_citations(strip_model_sources(text))
        block, entries = sources_block(text, state["passages"])
        full = f"{text}\n\nFonti:\n{block}"
        full += opinion_note(text, state["passages"])
        return {"answer": full, "sources": entries, "messages": [{"role": "assistant", "content": full}]}

    def answer(state: AgentState) -> dict:
        if not state["passages"]:
            return {"answer": NO_PASSAGES_MSG, "sources": [],
                    "messages": [{"role": "assistant", "content": NO_PASSAGES_MSG}]}
        system = prompts.REVIEW_SYSTEM if state["route"] == "review" else prompts.ANSWER_SYSTEM
        user = f"PASSAGGI:\n{format_passages(state['passages'])}\n\nRICHIESTA: {state['question']}"
        return _finish(state, llm.complete(system, user).strip())

    def judge(state: AgentState) -> dict:
        if not state["passages"]:
            return {"verdict": {"grounded": True, "issues": "", "new_query": ""}}
        body = state["answer"].split(chr(10) + chr(10) + "Fonti:")[0]
        # Il judge legge solo i passaggi citati nella risposta (se ce ne sono): su CPU il prompt lungo è il costo principale.
        used = cited_indices(body, len(state["passages"])) or None
        user = (f"DOMANDA: {state['question']}\n\nPASSAGGI:\n{format_passages(state['passages'], only=used)}\n\n"
                f"RISPOSTA:\n{body}")
        data = extract_json(llm.complete(prompts.JUDGE_SYSTEM, user, json_out=True))
        if not isinstance(data, dict) or "grounded" not in data:
            data = {"grounded": True, "issues": "", "new_query": ""}   # judge illeggibile: non blocco la risposta
        out = {"verdict": data}
        if not data["grounded"] and state["revisions"] >= settings.max_revisions:
            note = ("\n\n⚠️ Attenzione: la verifica automatica non ha confermato che tutta la risposta sia "
                    f"sostenuta dai materiali ({data.get('issues', '')}). Controlla le fonti.")
            out["answer"] = state["answer"] + note
        return out

    def after_judge(state: AgentState) -> str:
        v = state["verdict"]
        return "rewrite" if (not v.get("grounded", True) and state["revisions"] < settings.max_revisions) else "end"

    def rewrite(state: AgentState) -> dict:
        v = state["verdict"]
        new_q = (v.get("new_query") or "").strip() or llm.complete(prompts.REWRITE_SYSTEM, state["question"]).strip()
        return {"query": new_q, "revisions": state["revisions"] + 1, "corrections": state["corrections"] + 1}

    def quiz(state: AgentState) -> dict:
        if not state["passages"]:
            return {"answer": NO_PASSAGES_MSG, "sources": [],
                    "messages": [{"role": "assistant", "content": NO_PASSAGES_MSG}]}
        user = f"PASSAGGI:\n{format_passages(state['passages'])}\n\nRICHIESTA: {state['question']}"
        items = None
        for _ in range(2):                      # un secondo tentativo se il JSON non è valido
            data = extract_json(llm.complete(prompts.QUIZ_SYSTEM, user))
            items = [d for d in data if _valid_quiz_item(d)] if isinstance(data, list) else None
            if items:
                break
        if not items:
            msg = "Non sono riuscito a generare un quiz valido. Riprova indicando meglio l'argomento."
            return {"answer": msg, "sources": [], "messages": [{"role": "assistant", "content": msg}]}
        lines, entries, structured = [], [], []
        for n, it in enumerate(items, 1):
            src = state["passages"][min(max(int(it.get("source", 1)), 1), len(state["passages"])) - 1]
            from .nodes.helpers import source_entry
            e = source_entry(src)
            entries.append(e)
            clean = [strip_passage_refs(_strip_label(o)) for o in it["options"]]
            it["question"] = strip_passage_refs(it["question"])
            it["explanation"] = strip_passage_refs(it["explanation"])
            structured.append({"question": it["question"], "options": clean, "correct": it["correct"],
                               "explanation": it["explanation"], "macro": e["macro"], "file": e["file"], "source": e})
            opts = "\n".join(f"   {'ABCD'[i]}) {o}" for i, o in enumerate(clean))
            lines.append(f"{n}. {it['question']}\n{opts}\n   Risposta: {'ABCD'[it['correct']]} — {it['explanation']}\n"
                         f"   Fonte: {e['file']} — {e['macro']}, {e['kind']}, {e['locator']}")
        text = "\n\n".join(lines)
        return {"answer": text, "sources": entries, "quiz_items": structured,
                "messages": [{"role": "assistant", "content": text}]}

    def route_after_router(state: AgentState) -> str:
        return state["route"] if state["route"] in ("offtopic", "progress") else "retrieve"

    def route_after_retrieve(state: AgentState) -> str:
        return "quiz" if state["route"] == "quiz" else "answer"

    g = StateGraph(AgentState)
    for name, fn in [("router", router), ("offtopic", offtopic), ("progress", progress_node), ("retrieve", retrieve), ("answer", answer),
                     ("judge", judge), ("rewrite", rewrite), ("quiz", quiz)]:
        g.add_node(name, fn)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", route_after_router, {"offtopic": "offtopic", "progress": "progress", "retrieve": "retrieve"})
    g.add_conditional_edges("retrieve", route_after_retrieve, {"quiz": "quiz", "answer": "answer"})
    g.add_edge("answer", "judge")
    g.add_conditional_edges("judge", after_judge, {"rewrite": "rewrite", "end": END})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("offtopic", END)
    g.add_edge("progress", END)
    g.add_edge("quiz", END)
    return g.compile()


def _valid_quiz_item(d) -> bool:
    return (isinstance(d, dict) and isinstance(d.get("options"), list) and len(d["options"]) == 4
            and isinstance(d.get("correct"), int) and 0 <= d["correct"] <= 3
            and d.get("question") and d.get("explanation"))


def ask(app, question: str, history: list[dict] | None = None) -> dict:
    """Esegue il grafo su una domanda e ritorna lo stato finale."""
    return app.invoke({"question": question, "messages": (history or []) + [{"role": "user", "content": question}]})
