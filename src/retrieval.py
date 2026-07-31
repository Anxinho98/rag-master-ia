"""
retrieval.py

Búsqueda semántica sobre la colección Chroma creada por vectorstore.py.
Soporta filtrado por asignatura (metadata) para comparar retrieval
"filtrado" vs "sin filtrar", que es la comparación central del proyecto.

Uso como script (prueba rápida por terminal):
    python retrieval.py --query "¿qué es DBSCAN?" --asignatura no_supervisado --k 5

Uso como módulo:
    from retrieval import Retriever
    r = Retriever()
    resultados = r.search("¿qué es DBSCAN?", asignatura="no_supervisado", k=5)
"""

import argparse

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

ASIGNATURAS_VALIDAS = {
    "investigacion", "no_supervisado", "pln", "razonamiento",
    "redes", "supervisado", "vision",
}


class Retriever:
    def __init__(
        self,
        persist_dir: str = "data/chroma",
        collection_name: str = "apuntes_master_ia",
        model_name: str = "intfloat/multilingual-e5-base",
    ):
        self.client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
        self.collection = self.client.get_collection(collection_name)
        self.model = SentenceTransformer(model_name)

    def search(self, query: str, k: int = 5, asignatura: str = None):
        """
        Búsqueda semántica. Si se pasa `asignatura`, filtra por metadata
        antes de calcular similitud (filtered retrieval); si no, busca en
        todo el corpus.
        """
        query_emb = self.model.encode([f"query: {query}"], normalize_embeddings=True).tolist()

        where = {"asignatura": asignatura} if asignatura else None

        results = self.collection.query(
            query_embeddings=query_emb,
            n_results=k,
            where=where,
        )

        hits = []
        for i in range(len(results["ids"][0])):
            hits.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })
        return hits


def main():
    parser = argparse.ArgumentParser(description="Búsqueda semántica sobre los apuntes indexados")
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--asignatura", default=None, choices=sorted(ASIGNATURAS_VALIDAS))
    parser.add_argument("--persist_dir", default="data/chroma")
    parser.add_argument("--collection_name", default="apuntes_master_ia")
    args = parser.parse_args()

    retriever = Retriever(persist_dir=args.persist_dir, collection_name=args.collection_name)
    hits = retriever.search(args.query, k=args.k, asignatura=args.asignatura)

    filtro_str = f" (filtrado por asignatura='{args.asignatura}')" if args.asignatura else " (sin filtrar)"
    print(f"\nResultados para: '{args.query}'{filtro_str}\n")
    for i, h in enumerate(hits, start=1):
        m = h["metadata"]
        print(f"[{i}] dist={h['distance']:.4f} | {m['asignatura']} | {m['documento']} (p.{m['pagina']})")
        print(f"    {h['text'][:200]}...\n")


if __name__ == "__main__":
    main()