# RAG over lecture notes from an AI Master's degree

A retrieval-augmented generation (RAG) system that answers natural-language questions over the lecture notes of a Master's degree in Artificial Intelligence (research methods, unsupervised learning, NLP, automated reasoning and planning, neural networks and deep learning, supervised learning, and computer vision), grounding every answer in the actual course material and always citing its exact source (subject, document, and page).

Built with **Python, LangGraph, ChromaDB, sentence-transformers, and Ollama**, with a chat interface in **Streamlit**.

## Why this project

RAG systems are currently one of the most in-demand skills in LLM engineering. This project goes beyond a generic RAG demo: it uses my own master's degree notes as the corpus, which let me validate the system's quality with first-hand domain knowledge and design a concrete research question: **does filtering by metadata (subject) improve retrieval quality in a multi-topic corpus?**

## Architecture

The system has two clearly separated phases:

**Offline phase (indexing, runs once):**

```
PDFs by subject → ingestion.py → vectorstore.py → ChromaDB
  (7 folders,        (extraction      (multilingual      (persistent
  104 documents)      + chunking)      embeddings)         vector store)
```

**Online phase (runs once per question):**

```
Question → retrieval.py → Distance guardrail → generation.py → Cited
                              │                       │           answer
                              └── not relevant ──→ Fixed "not found"
                                                    response
```

The generation pipeline is built as a **LangGraph** graph with three nodes (`retrieval` → `context` → `generation`), which makes it easy to add further steps (e.g. reranking) without rewriting the rest of the system.

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| PDF extraction | PyMuPDF | Better structure preservation than more basic alternatives |
| Chunking | Plain Python (sentence-based + overlap) | Avoids cutting sentences in half, a common cause of poor retrieval |
| Embeddings | `intfloat/multilingual-e5-base` | Multilingual, strong performance in Spanish, manageable size on CPU |
| Vector store | ChromaDB | Persistent on disk, native metadata filtering |
| Orchestration | LangGraph | Explicit, extensible graph instead of a linear chain |
| Generator LLM | Ollama (`llama3.2`) | Local, no API cost, notes never leave the machine |
| Interface | Streamlit | Functional chat UI with live-adjustable controls |

## Repository structure

```
rag-master-ia/
├── src/
│   ├── ingestion.py            # PDF extraction + chunking + metadata
│   ├── vectorstore.py          # embedding computation + indexing into Chroma
│   ├── retrieval.py            # semantic search with optional subject filter
│   ├── generation.py           # LangGraph pipeline: retrieval + guardrail + generation
│   ├── calibrate_threshold.py  # guardrail threshold calibration on real data
│   ├── evaluation.py           # RAGAS evaluation (filtered vs. unfiltered)
│   └── app.py                  # Streamlit interface
├── data/
│   ├── raw/<subject>/*.pdf
│   ├── processed/chunks.jsonl
│   └── chroma/                 # persistent vector store (not versioned)
├── eval_dataset.json           # 20 test questions with reference answers
├── requirements.txt
└── README.md
```

## How to run it

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Place your PDFs** in `data/raw/<subject>/`, one folder per subject.

**3. Ingestion and chunking**
```bash
python src/ingestion.py --raw_dir data/raw --out data/processed/chunks.jsonl
```

**4. Index into the vector store**
```bash
python src/vectorstore.py --chunks data/processed/chunks.jsonl --persist_dir data/chroma
```

**5. Have Ollama running** with a model pulled (`ollama pull llama3.2`)

**6a. Terminal usage**
```bash
python src/generation.py --model llama3.2
```

**6b. Web interface**
```bash
streamlit run src/app.py --server.fileWatcherType none
```

## Technical decisions and rationale

**Sentence-based chunking with overlap, not fixed character counts.** Splitting chunks at a fixed character count can cut a sentence in half, losing context exactly where it matters most. Chunking here accumulates whole sentences up to a maximum length, and each new chunk starts with an overlap from the end of the previous one to avoid losing context at the boundaries.

**Automatic metadata from folder structure.** Instead of manually tagging every document, the subject is inferred directly from the name of the folder that contains it. This makes the system ready for filtered retrieval with no extra manual labeling.

**A distance-based guardrail instead of relying solely on the prompt.** The first version of the system asked the LLM, via the system prompt, to say "I don't know" whenever the retrieved context wasn't relevant. In practice, with a small model (`llama3.2`, 3B parameters) this failed: for out-of-corpus questions like "what is a cat?", the model ignored the instruction and generated an answer from general knowledge, without flagging that it wasn't grounded in the notes.

The fix was to add a guardrail before calling the LLM at all: if the cosine distance of the most relevant retrieved chunk exceeds a threshold, the system returns a fixed message directly, without generating anything. The threshold (**0.165**) was calibrated empirically with `calibrate_threshold.py`, comparing the minimum distance obtained for in-corpus questions versus clearly out-of-corpus ones:

| Group | Distance range |
|---|---|
| In-corpus questions | 0.087 – 0.155 |
| Out-of-corpus questions | 0.175 – 0.244 |

The clean, non-overlapping gap between the two ranges suggests the embedding space captures the corpus's semantic relevance well, giving the chosen threshold a real quantitative basis rather than an arbitrary number.

## Evaluation

A full quantitative evaluation with **RAGAS** was designed (`evaluation.py` + `eval_dataset.json`, 20 questions with reference answers), meant to systematically compare **subject-filtered** retrieval against **unfiltered** retrieval using the *faithfulness*, *answer_relevancy*, *context_precision*, and *context_recall* metrics.

**This evaluation was not run to completion** due to local compute constraints (the process, running `llama3.2` on CPU, takes 1-2 hours, and the machine would go to sleep before it finished). The evaluation pipeline is complete and documented in the repository, ready to run on a machine with more resources (a GPU, or one that doesn't enter sleep mode mid-run).

Instead, the system was validated **qualitatively**, with consistent results:

- **Unfiltered retrieval already distinguishes semantic context well.** For the question "what is a decision tree?" with no subject filter applied, 4 out of 5 retrieved chunks already belonged to the correct subject (`supervisado`), suggesting metadata filtering adds less value for moderately specific questions and becomes more relevant for genuinely ambiguous ones spanning subjects.
- **The guardrail correctly rejects out-of-corpus questions** ("what is a cat?", "what is a centipede?", "what does the master's program say about quantum computing?"), returning the fixed message without hallucinating, even when retrieval brings back partially related chunks.
- **In-corpus answers cite their sources correctly**, and for cross-cutting questions like "what is an embedding?", the system combines information from several subjects (neural networks, NLP, research methods) with the corresponding citation for each.

## Known limitations

- With a small generator LLM (`llama3.2`, 3B), citation-format adherence is less consistent than with larger models (e.g. `qwen2.5:7b`), though the script supports switching models with a single flag (`--model`).
- Quantitative evaluation with RAGAS is implemented but was not run to completion (see previous section).
- The guardrail threshold was calibrated on a small set of test questions and might need retuning if the corpus grows significantly.

## Possible extensions

- Run the full RAGAS evaluation on a GPU-equipped environment
- Add a reranking step with a cross-encoder before generation
- Compare several generator LLMs (`llama3.2` vs. `qwen2.5:7b`) on the same metrics
- A usage-metrics dashboard (most frequent questions, guardrail rejection rate, distances by subject) in Power BI