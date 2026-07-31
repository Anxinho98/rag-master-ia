"""
ingestion.py

Extrae texto de los PDFs en data/raw/<asignatura>/*.pdf, los trocea en chunks
con solapamiento, y guarda cada chunk junto con su metadata (asignatura,
documento, página) en data/processed/chunks.jsonl.

La metadata de asignatura se infiere automáticamente del nombre de la
subcarpeta dentro de data/raw/, así que solo tienes que mantener la
estructura de carpetas ya creada:

    data/raw/investigacion/*.pdf
    data/raw/no_supervisado/*.pdf
    data/raw/pln/*.pdf
    data/raw/razonamiento/*.pdf
    data/raw/redes/*.pdf
    data/raw/supervisado/*.pdf
    data/raw/vision/*.pdf

Uso:
    python ingestion.py --raw_dir data/raw --out data/processed/chunks.jsonl
"""

import argparse
import json
import re
import uuid
from pathlib import Path

import fitz  # PyMuPDF


def extract_pages(pdf_path: Path):
    """Devuelve una lista de (num_pagina, texto) para un PDF."""
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text")
        text = clean_text(text)
        if text.strip():
            pages.append((i, text))
    doc.close()
    return pages


def clean_text(text: str) -> str:
    """Limpieza básica: espacios repetidos, saltos de línea sueltos, guiones de corte de palabra."""
    text = re.sub(r"-\n(\w)", r"\1", text)          # palabra-\ncortada -> palabracortada
    text = re.sub(r"[ \t]+", " ", text)              # espacios/tabs repetidos
    text = re.sub(r"\n{3,}", "\n\n", text)            # más de 2 saltos seguidos -> 2
    return text.strip()


def split_into_sentences(text: str):
    """Split simple por frases (sin dependencias pesadas tipo nltk/spacy)."""
    # separa por punto/interrogación/exclamación seguido de espacio y mayúscula,
    # y por saltos de párrafo dobles
    parts = re.split(r"(?<=[.?!])\s+(?=[A-ZÁÉÍÓÚÑ])|\n\n+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, max_chars: int = 1200, overlap_chars: int = 200):
    """
    Chunking por frases con acumulación hasta max_chars y solapamiento.
    Evita cortar frases a la mitad, que es lo que suele romper la calidad
    de retrieval en RAG.
    """
    sentences = split_into_sentences(text)
    chunks = []
    current = ""

    for sent in sentences:
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            # arranca el siguiente chunk con solapamiento del final del anterior
            overlap = current[-overlap_chars:] if current else ""
            current = f"{overlap} {sent}".strip()

    if current:
        chunks.append(current)

    return chunks


def process_pdf(pdf_path: Path, asignatura: str):
    """Procesa un PDF y devuelve una lista de dicts (chunk + metadata)."""
    records = []
    for page_num, page_text in extract_pages(pdf_path):
        for chunk in chunk_text(page_text):
            records.append({
                "id": str(uuid.uuid4()),
                "text": chunk,
                "metadata": {
                    "asignatura": asignatura,
                    "documento": pdf_path.name,
                    "pagina": page_num,
                    "tipo": "apuntes",
                },
            })
    return records


def main():
    parser = argparse.ArgumentParser(description="Ingesta y chunking de apuntes en PDF")
    parser.add_argument("--raw_dir", default="data/raw", help="Carpeta con subcarpetas por asignatura")
    parser.add_argument("--out", default="data/processed/chunks.jsonl", help="Ruta de salida (JSONL)")
    parser.add_argument("--max_chars", type=int, default=1200, help="Tamaño máximo de chunk en caracteres")
    parser.add_argument("--overlap_chars", type=int, default=200, help="Solapamiento entre chunks en caracteres")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_chunks = 0
    total_docs = 0

    with open(out_path, "w", encoding="utf-8") as f_out:
        for asignatura_dir in sorted(raw_dir.iterdir()):
            if not asignatura_dir.is_dir():
                continue
            asignatura = asignatura_dir.name

            pdfs = sorted(asignatura_dir.glob("*.pdf"))
            print(f"[{asignatura}] {len(pdfs)} PDF(s) encontrados")

            for pdf_path in pdfs:
                try:
                    records = process_pdf(pdf_path, asignatura)
                except Exception as e:
                    print(f"  ! Error procesando {pdf_path.name}: {e}")
                    continue

                for r in records:
                    f_out.write(json.dumps(r, ensure_ascii=False) + "\n")

                total_chunks += len(records)
                total_docs += 1
                print(f"  - {pdf_path.name}: {len(records)} chunks")

    print(f"\nHecho. {total_docs} documentos -> {total_chunks} chunks guardados en {out_path}")


if __name__ == "__main__":
    main()