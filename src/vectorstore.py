"""
vectorstore.py

Lee data/processed/chunks.jsonl (generado por ingestion.py), calcula embeddings
para cada chunk y los indexa en una base vectorial Chroma persistente en disco.

Modelo de embeddings: usa sentence-transformers en local (no requiere API key,
encaja bien con el resto del stack local con Ollama). Por defecto:
'intfloat/multilingual-e5-base', que funciona bien en español y es razonable
en tamaño (~278M params).

Uso:
    python vectorstore.py --chunks data/processed/chunks.jsonl --persist_dir data/chroma
"""

import argparse
import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


def load_chunks(chunks_path: Path):
    records = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def batched(iterable, batch_size):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def build_index(records, persist_dir: str, collection_name: str, model_name: str, batch_size: int = 64):
    print(f"Cargando modelo de embeddings: {model_name}")
    model = SentenceTransformer(model_name)

    client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))

    # si la colección ya existe (re-ejecución), la borramos para reindexar limpio
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)
        print(f"Colección '{collection_name}' existente eliminada, reindexando desde cero.")

    collection = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})

    total = len(records)
    indexed = 0

    for batch in batched(records, batch_size):
        # e5 recomienda prefijo "passage: " para textos que se indexan (frente a "query: " en búsqueda)
        texts = [f"passage: {r['text']}" for r in batch]
        embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()

        collection.add(
            ids=[r["id"] for r in batch],
            embeddings=embeddings,
            documents=[r["text"] for r in batch],
            metadatas=[r["metadata"] for r in batch],
        )

        indexed += len(batch)
        print(f"  Indexados {indexed}/{total} chunks", end="\r")

    print(f"\nHecho. {indexed} chunks indexados en la colección '{collection_name}' ({persist_dir})")
    return collection


def main():
    parser = argparse.ArgumentParser(description="Indexación de chunks en Chroma")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--persist_dir", default="data/chroma")
    parser.add_argument("--collection_name", default="apuntes_master_ia")
    parser.add_argument("--model_name", default="intfloat/multilingual-e5-base")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    records = load_chunks(Path(args.chunks))
    print(f"{len(records)} chunks cargados desde {args.chunks}")

    build_index(
        records,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
        model_name=args.model_name,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()