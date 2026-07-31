"""
generation.py

Pipeline RAG completo con LangGraph:
  1. Nodo de retrieval: busca los chunks más relevantes (con filtro opcional
     por asignatura) usando retrieval.py.
  2. Nodo de generación: construye el prompt con el contexto recuperado y
     genera la respuesta con un LLM local vía Ollama, citando siempre
     asignatura/documento/página.

Uso como script (modo interactivo por terminal):
    python src/generation.py --model qwen2.5:7b

Uso como módulo:
    from generation import build_graph
    graph = build_graph(model_name="qwen2.5:7b")
    respuesta = graph.invoke({"query": "¿qué es DBSCAN?", "asignatura": None})
    print(respuesta["answer"])
"""

import argparse
from typing import Optional, TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

from retrieval import Retriever, ASIGNATURAS_VALIDAS


SYSTEM_PROMPT = """Eres un asistente que responde preguntas sobre los apuntes de un máster \
en Inteligencia Artificial, usando EXCLUSIVAMENTE el contexto proporcionado.

Reglas:
- Antes de responder, evalúa si el contexto recuperado realmente trata el tema de la pregunta.
- Si NINGÚN fragmento del contexto es relevante para la pregunta, responde ÚNICAMENTE con: \
"No he encontrado información sobre esto en los apuntes." No intentes forzar una relación \
con fragmentos que no vienen al caso, ni menciones contenido irrelevante (como preguntas de \
examen, opciones tipo test, o temas que no guardan relación directa).
- Si el contexto contiene información parcialmente relevante, responde solo con esa parte y \
aclara qué no queda cubierto.
- Cada afirmación relevante debe ir acompañada de su fuente entre corchetes, con el formato \
[asignatura - documento, p.página], usando los datos de fuente que aparecen junto a cada \
fragmento de contexto.
- Parafrasea el contenido del contexto en vez de citarlo literalmente entre comillas.
- Responde en español, de forma clara y concisa.
"""


class RAGState(TypedDict):
    query: str
    asignatura: Optional[str]
    k: int
    distance_threshold: Optional[float]
    hits: list
    context: str
    answer: str


NO_INFO_MESSAGE = "No he encontrado información sobre esto en los apuntes."

# Umbral de distancia coseno (Chroma: 0 = idéntico, 2 = opuesto). Si el mejor
# chunk recuperado tiene una distancia mayor a este umbral, se considera que
# el corpus no cubre la pregunta y se evita llamar al LLM (evita alucinaciones
# de modelos pequeños que intentan "rellenar" con conocimiento general en vez
# de admitir que no tienen contexto relevante).
#
# Valor calibrado empíricamente con calibrate_threshold.py sobre este corpus:
# preguntas dentro de corpus obtuvieron distancias en [0.087, 0.155], y
# preguntas fuera de corpus en [0.175, 0.244] — separación limpia sin solape,
# así que se usa el punto medio entre ambos rangos.
DISTANCE_THRESHOLD = 0.165


def make_retrieval_node(retriever: Retriever):
    def retrieval_node(state: RAGState) -> RAGState:
        hits = retriever.search(state["query"], k=state.get("k", 5), asignatura=state.get("asignatura"))
        state["hits"] = hits
        return state
    return retrieval_node


def build_context(hits: list) -> str:
    blocks = []
    for h in hits:
        m = h["metadata"]
        fuente = f"[{m['asignatura']} - {m['documento']}, p.{m['pagina']}]"
        blocks.append(f"{fuente}\n{h['text']}")
    return "\n\n---\n\n".join(blocks)


def context_node(state: RAGState) -> RAGState:
    state["context"] = build_context(state["hits"])
    return state


def guardrail_passes(hits: list, threshold: float = DISTANCE_THRESHOLD) -> bool:
    """Devuelve True si al menos un chunk recuperado es suficientemente relevante."""
    if not hits:
        return False
    best_distance = min(h["distance"] for h in hits)
    return best_distance <= threshold


def make_generation_node(llm: ChatOllama, distance_threshold: float = DISTANCE_THRESHOLD):
    def generation_node(state: RAGState) -> RAGState:
        threshold = state.get("distance_threshold") or distance_threshold
        if not guardrail_passes(state["hits"], threshold=threshold):
            state["answer"] = NO_INFO_MESSAGE
            return state

        user_prompt = (
            f"Contexto:\n{state['context']}\n\n"
            f"Pregunta: {state['query']}\n\n"
            "Respuesta (recuerda citar las fuentes entre corchetes):"
        )
        messages = [
            ("system", SYSTEM_PROMPT),
            ("user", user_prompt),
        ]
        response = llm.invoke(messages)
        state["answer"] = response.content
        return state
    return generation_node


def build_graph(
    model_name: str = "qwen2.5:7b",
    persist_dir: str = "data/chroma",
    collection_name: str = "apuntes_master_ia",
    temperature: float = 0.1,
    distance_threshold: float = DISTANCE_THRESHOLD,
):
    retriever = Retriever(persist_dir=persist_dir, collection_name=collection_name)
    llm = ChatOllama(model=model_name, temperature=temperature)

    graph = StateGraph(RAGState)
    graph.add_node("retrieval", make_retrieval_node(retriever))
    graph.add_node("context", context_node)
    graph.add_node("generation", make_generation_node(llm, distance_threshold=distance_threshold))

    graph.set_entry_point("retrieval")
    graph.add_edge("retrieval", "context")
    graph.add_edge("context", "generation")
    graph.add_edge("generation", END)

    return graph.compile()


def main():
    parser = argparse.ArgumentParser(description="RAG interactivo sobre los apuntes del máster")
    parser.add_argument("--model", default="qwen2.5:7b", help="Nombre del modelo en Ollama")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--asignatura", default=None, choices=sorted(ASIGNATURAS_VALIDAS))
    parser.add_argument("--persist_dir", default="data/chroma")
    parser.add_argument("--collection_name", default="apuntes_master_ia")
    parser.add_argument("--distance_threshold", type=float, default=DISTANCE_THRESHOLD,
                         help="Umbral de distancia coseno para el guardrail anti-alucinación")
    args = parser.parse_args()

    print(f"Cargando pipeline con modelo '{args.model}'...")
    app = build_graph(
        model_name=args.model,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
        distance_threshold=args.distance_threshold,
    )

    print("\nListo. Escribe tu pregunta (o 'salir' para terminar).\n")
    while True:
        query = input("> ").strip()
        if query.lower() in {"salir", "exit", "quit"}:
            break
        if not query:
            continue

        result = app.invoke({
            "query": query,
            "asignatura": args.asignatura,
            "k": args.k,
            "distance_threshold": args.distance_threshold,
        })

        print(f"\n{result['answer']}\n")
        print("--- Fuentes recuperadas ---")
        for h in result["hits"]:
            m = h["metadata"]
            print(f"  · {m['asignatura']} - {m['documento']} (p.{m['pagina']})")
        print()


if __name__ == "__main__":
    main()