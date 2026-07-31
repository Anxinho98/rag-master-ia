"""
app.py

Interfaz web (Streamlit) para el sistema RAG sobre los apuntes del máster.

Uso (desde la raíz del repo):
    streamlit run src/app.py
"""

import streamlit as st

# Workaround para un conflicto conocido entre Streamlit y PyTorch: Streamlit
# inspecciona los módulos cargados y torch.classes.__path__ no es compatible
# con esa inspección, lo que puede provocar un segmentation fault al arrancar.
import torch
torch.classes.__path__ = []

from generation import build_graph
from retrieval import ASIGNATURAS_VALIDAS

st.set_page_config(page_title="RAG · Apuntes Máster IA", page_icon="🎓", layout="wide")


# --- Carga del pipeline (cacheada: solo se construye una vez por sesión) ---
@st.cache_resource(show_spinner="Cargando modelo y base vectorial...")
def load_pipeline(model_name: str, persist_dir: str, collection_name: str):
    return build_graph(model_name=model_name, persist_dir=persist_dir, collection_name=collection_name)


# --- Sidebar: configuración ---
with st.sidebar:
    st.header("Configuración")

    model_name = st.text_input(
        "Modelo de Ollama",
        value="llama3.2",
        help="Debe estar descargado en Ollama (comprueba con `ollama list`)",
    )

    asignatura = st.selectbox(
        "Filtrar por asignatura",
        options=["(sin filtro, buscar en todo el corpus)"] + sorted(ASIGNATURAS_VALIDAS),
        index=0,
    )
    asignatura_filtro = None if asignatura.startswith("(sin filtro") else asignatura

    distance_threshold = st.slider(
        "Umbral de relevancia (guardrail anti-alucinación)",
        min_value=0.05, max_value=0.5, value=0.165, step=0.01,
        help="Si el chunk más relevante recuperado supera esta distancia, el sistema "
             "responde 'no encontrado' en vez de llamar al LLM. Súbelo si el sistema "
             "rechaza preguntas válidas; bájalo si inventa respuestas. Calibrado con "
             "calibrate_threshold.py sobre este corpus (rango dentro: 0.09-0.16, "
             "fuera: 0.18-0.24).",
    )

    k = st.slider("Nº de fragmentos a recuperar (k)", min_value=1, max_value=10, value=5)

    st.divider()
    st.caption(
        "Este asistente responde ÚNICAMENTE con información de los apuntes indexados "
        "(investigación, no supervisado, PLN, razonamiento, redes, supervisado, visión). "
        "Si algo no está en el temario, debería decir que no lo sabe."
    )

    if st.button("🗑️ Borrar historial de conversación"):
        st.session_state.messages = []
        st.rerun()


st.title("🎓 Asistente RAG · Apuntes del Máster en IA")
st.caption(
    "Sistema de recuperación aumentada (RAG) sobre apuntes propios de máster: "
    "embeddings + ChromaDB + LangGraph + Ollama."
)

# --- Estado de la conversación ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Cargar pipeline (con manejo de error si Ollama no está corriendo) ---
try:
    app = load_pipeline(model_name, "data/chroma", "apuntes_master_ia")
except Exception as e:
    st.error(
        f"No se pudo cargar el pipeline. Comprueba que Ollama está corriendo y que el modelo "
        f"'{model_name}' está descargado (`ollama list`).\n\nError: {e}"
    )
    st.stop()

# --- Mostrar historial ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("hits"):
            with st.expander("📚 Fuentes recuperadas"):
                for h in msg["hits"]:
                    m = h["metadata"]
                    st.markdown(f"- **{m['asignatura']}** — {m['documento']} (p.{m['pagina']})")

# --- Input del usuario ---
query = st.chat_input("Escribe tu pregunta sobre el temario del máster...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Buscando en los apuntes y generando respuesta..."):
            result = app.invoke({
                "query": query,
                "asignatura": asignatura_filtro,
                "k": k,
                "distance_threshold": distance_threshold,
            })

        st.markdown(result["answer"])
        with st.expander("📚 Fuentes recuperadas"):
            for h in result["hits"]:
                m = h["metadata"]
                st.markdown(f"- **{m['asignatura']}** — {m['documento']} (p.{m['pagina']})")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "hits": result["hits"],
    })