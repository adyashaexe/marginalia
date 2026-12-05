<div align="center">

# 📑 Marginalia

### Ask your research papers. Check every answer against the page.

A retrieval-augmented research assistant with hybrid search, reranking, cited answers and built-in retrieval evaluation.

![Python](https://img.shields.io/badge/Python-3.10+-6B3F87?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-6B3F87?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-dashboard-6B3F87?logo=react&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-vector_search-6B3F87)

<img src="docs/ask-dark.png" alt="Marginalia answering a question, with numbered citations and the source passages alongside" width="100%">

</div>

> Screenshots were taken with the offline fallback models and no LLM, so the answer shown is quoted straight from the paper.

---

## Contents

[Features](#-features) · [Architecture](#-architecture) · [Quick start](#-quick-start) · [LLM setup](#-llm-setup) · [Configuration](#%EF%B8%8F-configuration) · [API](#-api) · [Evaluation](#-evaluation) · [Project structure](#-project-structure) · [Limitations](#-limitations)

## ✨ Features

| | |
|---|---|
| **PDF ingestion** | Two-column reading order, section headings, page numbers, running header removal, duplicate detection |
| **Semantic chunking** | Splits where the topic shifts, within size targets and section boundaries |
| **Hybrid retrieval** | FAISS vector search and BM25, merged with reciprocal rank fusion |
| **Reranking** | Cross-encoder rescoring of the top candidates |
| **Cited answers** | Click a citation to see its passage, with supporting text highlighted |
| **Flexible LLMs** | Anthropic, OpenAI-compatible (including Gemini), Ollama, or no model at all |
| **Evaluation** | Recall@1/3/5/10 and MRR across four search modes, with per-question ranks |
| **Dashboard** | Plum Noir theme, light and dark toggle, responsive layout |

## 🧠 Architecture

```mermaid
flowchart TB
    subgraph Ingestion
        A[PDF] --> B[Parse pages and sections] --> C[Semantic chunking] --> D[Embeddings]
        D --> E[(SQLite + FAISS)]
        C --> F[(BM25 index)]
    end
    subgraph Answering
        Q[Question] --> V[Vector search]
        Q --> K[Keyword search]
        V --> R[Reciprocal rank fusion]
        K --> R
        R --> X[Reranker] --> L[LLM] --> Z[Answer with citations]
    end
    E --> V
    F --> K
```

| Stage | Details |
|---|---|
| **Chunking** | A boundary is placed where neighbouring sentence similarity falls below the section's 25th percentile. Targets are 60 to 220 words. |
| **Retrieval** | Up to 30 candidates each from vector and keyword search |
| **Fusion** | `score = Σ 1 / (60 + rank)`, so raw scores never need calibrating |
| **Reranking** | Cross-encoder over the fused candidates. The offline fallback blends word overlap with the fused score. |
| **Citations** | Numbers pointing to no source are removed. If a provider request fails, passages are quoted instead. |

**Default models:** `all-MiniLM-L6-v2` for embeddings and `ms-marco-MiniLM-L-6-v2` for reranking.

## 🚀 Quick start

You need **Python 3.10+**. Node is only needed if you change the dashboard.

**macOS / Linux**

```bash
cd marginalia/backend
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-neural.txt
.venv/bin/python -m uvicorn app.main:app --port 8000
```

**Windows (PowerShell)**

```powershell
cd marginalia\backend
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-neural.txt
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Open **http://localhost:8000** and click **Load four sample papers**.

The first start downloads the two models from Hugging Face. For a lighter install, use `requirements.txt`: search then falls back to word matching, and the dashboard tells you so.

> If `frontend/dist` is missing (for example in a fresh Git clone, since it is ignored), build it first: `cd frontend && npm install && npm run build`

## 🔑 LLM setup

With no key, answers are sentences quoted from retrieved passages. Set variables **before** starting the server.

| Provider | Required | Optional |
|---|---|---|
| Anthropic | `ANTHROPIC_API_KEY` | `ANTHROPIC_MODEL` |
| OpenAI or compatible | `OPENAI_API_KEY` | `OPENAI_MODEL`, `OPENAI_BASE_URL` |
| Ollama (local) | `OLLAMA_MODEL` | `OLLAMA_URL` |

### Free option: Google Gemini

Create a key in [Google AI Studio](https://aistudio.google.com/apikey), then:

```bash
export OPENAI_API_KEY="your-gemini-key"
export OPENAI_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai"
export OPENAI_MODEL="gemini-3.5-flash"
```

In PowerShell, write each as `$env:NAME="value"`.

> ⚠️ The free tier is rate-limited, and Google may use what you send to improve its products. Don't upload private or unpublished work, and never commit your key.

## ⚙️ Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | auto | `anthropic`, `openai`, `ollama` or `extractive` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Model name, or `hashing` for the fallback |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Model name, or `lexical` for the fallback |
| `MARGINALIA_DATA` | `data/store` | Where the database lives |
| `MAX_UPLOAD_MB` | `30` | Upload size limit |
| `ALLOWED_HOSTS` | `localhost,127.0.0.1,testserver` | Accepted host names |

## 🔌 API

Interactive docs are at **http://localhost:8000/docs**.

| Method | Endpoint | Does |
|---|---|---|
| `GET` | `/api/status` | Active models and library size |
| `GET` | `/api/documents` | List papers |
| `POST` | `/api/documents` | Upload a PDF |
| `DELETE` | `/api/documents/{id}` | Remove a paper |
| `POST` | `/api/samples` | Load the sample papers |
| `POST` | `/api/query` | Ask a question |
| `POST` | `/api/evaluate` | Run retrieval evaluation |

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How are rankings merged?", "k": 5, "mode": "hybrid_rerank"}'
```

Modes are `dense`, `bm25`, `hybrid` and `hybrid_rerank`. Add `"doc_ids": [1, 2]` to search specific papers. The response holds `answer`, `cited`, `sources`, `provider`, `model` and `warning`.

## 📊 Evaluation

<img src="docs/evaluation.png" alt="Evaluation page comparing Recall@K and MRR across four search methods" width="100%">

- **Recall@K:** the share of labelled evidence quotes found in the top K passages
- **MRR:** the average of 1 / rank of the first correct passage, counted up to rank 10

### Baseline (fallback models, 16 sample questions)

| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| Vector (hashed words) | 0.625 | 0.750 | 0.875 | 0.938 | 0.725 |
| BM25 | 0.625 | 0.750 | 0.875 | 0.938 | 0.705 |
| Hybrid | 0.563 | 0.750 | 0.938 | 0.938 | 0.687 |
| Hybrid + rerank | 0.625 | 0.750 | 0.938 | 0.938 | 0.718 |

**Read these with care.** The samples are short notes written for this demo, not real publications, and 16 questions are too few to rank the methods. These numbers do not measure the neural models.

### Evaluate your own papers

Upload them, then supply a JSON file on the evaluation page:

```json
[
  {
    "question": "How is X measured?",
    "document": "mypaper.pdf",
    "evidence": ["exact quote from the paper"]
  }
]
```

## 📁 Project structure

```text
marginalia/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI routes
│   │   ├── parsing.py       # PDF to sentences
│   │   ├── chunking.py      # Semantic chunking
│   │   ├── models.py        # Embedders and rerankers
│   │   ├── store.py         # SQLite, FAISS, BM25
│   │   ├── retrieval.py     # Search and fusion
│   │   ├── llm.py           # Answers and citations
│   │   ├── evaluation.py    # Recall@K and MRR
│   │   ├── text.py          # Tokenising and sentence splitting
│   │   └── config.py        # Settings
│   └── tests/
├── frontend/src/            # React dashboard
├── data/sample/             # Demo papers and questions
├── docs/                    # Screenshots
└── scripts/make_samples.py  # Regenerates the demo data (needs reportlab)
```

## 🛠 Development

```bash
# backend tests (from backend/, inside the virtual environment)
pip install -r requirements-dev.txt
pytest

# dashboard with hot reload (from frontend/, backend running on port 8000)
npm install
npm run dev
```

## 🖼 Light mode

<img src="docs/ask-light.png" alt="Marginalia in light mode" width="100%">

## 🚧 Limitations

- No OCR, so scanned PDFs are rejected
- Tables, figures and equations are not reliably extracted
- A citation shows where the model pointed, not proof that the passage supports the claim
- Single user with no login: do not expose it to the internet as it is
- The index is rebuilt in memory after each change, which suits small libraries
