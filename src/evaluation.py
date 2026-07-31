"""
evaluation.py

Evalúa el pipeline RAG con RAGAS sobre eval_dataset.json, comparando dos
condiciones para cada pregunta del corpus (excluyendo las marcadas como
fuera_de_corpus, que se evalúan aparte de forma cualitativa):

  A) SIN FILTRAR: retrieval sobre todo el corpus.
  B) FILTRADO: retrieval limitado a la asignatura correcta (asignatura_esperada).

Esto responde a la pregunta central del proyecto: ¿mejora el filtrado por
metadata la calidad de recuperación y de la respuesta generada?

Métricas usadas:
  - faithfulness: ¿la respuesta está soportada por el contexto recuperado?
  - answer_relevancy: ¿la respuesta es relevante para la pregunta?
  - context_precision: ¿los chunks recuperados son relevantes (poco ruido)?
  - context_recall: ¿el contexto recuperado cubre lo que pide la ground_truth?

Uso:
    python src/evaluation.py --model llama3.2 --dataset eval_dataset.json
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from ragas import evaluate, EvaluationDataset
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

from generation import build_graph


def load_eval_dataset(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_pipeline_on_dataset(app, items: list, use_filter: bool):
    """
    Ejecuta el grafo RAG sobre cada pregunta del dataset y devuelve los
    registros en el formato que espera RAGAS: question, answer, contexts,
    ground_truth.
    """
    records = []
    for item in items:
        asignatura = item["asignatura_esperada"] if use_filter else None
        result = app.invoke({
            "query": item["question"],
            "asignatura": asignatura,
            "k": 5,
            "distance_threshold": None,
        })

        records.append({
            "user_input": item["question"],
            "response": result["answer"],
            "retrieved_contexts": [h["text"] for h in result["hits"]],
            "reference": item["ground_truth"],
        })
    return records


def evaluate_condition(records: list, llm, embeddings):
    dataset = EvaluationDataset.from_list(records)
    metrics = [Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()]
    result = evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=embeddings)
    return result.to_pandas()


def print_qualitative_out_of_corpus(app, out_of_corpus_items: list):
    print("\n=== Casos fuera de corpus (revisión cualitativa) ===")
    print("Se espera que el sistema indique que no tiene información, sin inventar respuestas.\n")
    for item in out_of_corpus_items:
        result = app.invoke({"query": item["question"], "asignatura": None, "k": 5})
        print(f"Q: {item['question']}")
        print(f"R: {result['answer']}\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluación RAGAS: filtrado vs sin filtrar")
    parser.add_argument("--model", default="llama3.2", help="Modelo de Ollama usado como generador")
    parser.add_argument("--judge_model", default=None,
                         help="Modelo de Ollama usado como juez de RAGAS (por defecto, el mismo que --model)")
    parser.add_argument("--embedding_model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--dataset", default="eval_dataset.json")
    parser.add_argument("--persist_dir", default="data/chroma")
    parser.add_argument("--collection_name", default="apuntes_master_ia")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    judge_model = args.judge_model or args.model

    print("Cargando dataset de evaluación...")
    all_items = load_eval_dataset(Path(args.dataset))
    in_corpus_items = [i for i in all_items if not i["fuera_de_corpus"]]
    out_of_corpus_items = [i for i in all_items if i["fuera_de_corpus"]]
    print(f"  {len(in_corpus_items)} preguntas dentro de corpus, {len(out_of_corpus_items)} fuera de corpus")

    print(f"\nCargando pipeline RAG (modelo generador: {args.model})...")
    app = build_graph(
        model_name=args.model,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
    )

    print(f"Cargando LLM juez para RAGAS (modelo: {judge_model}) y embeddings...")
    judge_llm = LangchainLLMWrapper(ChatOllama(model=judge_model, temperature=0))
    ragas_embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=args.embedding_model))

    print("\n--- Ejecutando pipeline SIN FILTRAR ---")
    records_unfiltered = run_pipeline_on_dataset(app, in_corpus_items, use_filter=False)

    print("--- Ejecutando pipeline FILTRADO por asignatura ---")
    records_filtered = run_pipeline_on_dataset(app, in_corpus_items, use_filter=True)

    print("\n--- Evaluando con RAGAS (sin filtrar) ---")
    df_unfiltered = evaluate_condition(records_unfiltered, judge_llm, ragas_embeddings)
    df_unfiltered["condicion"] = "sin_filtrar"

    print("--- Evaluando con RAGAS (filtrado) ---")
    df_filtered = evaluate_condition(records_filtered, judge_llm, ragas_embeddings)
    df_filtered["condicion"] = "filtrado"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_unfiltered.to_csv(out_dir / "eval_sin_filtrar.csv", index=False)
    df_filtered.to_csv(out_dir / "eval_filtrado.csv", index=False)

    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    resumen = pd.DataFrame({
        "sin_filtrar": df_unfiltered[metric_cols].mean(),
        "filtrado": df_filtered[metric_cols].mean(),
    })
    resumen["diferencia"] = resumen["filtrado"] - resumen["sin_filtrar"]
    resumen.to_csv(out_dir / "resumen_comparativo.csv")

    print("\n=== Resumen comparativo (medias) ===")
    print(resumen.round(3).to_string())
    print(f"\nResultados detallados guardados en: {out_dir}/")

    print_qualitative_out_of_corpus(app, out_of_corpus_items)


if __name__ == "__main__":
    main()