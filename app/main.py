import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, llm
from .evaluation import evaluate
from .models import load_embedder, load_reranker
from .retrieval import MODES, Retriever
from .store import Store

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = Store(config.data_dir(), load_embedder())
    app.state.retriever = Retriever(app.state.store, load_reranker())
    yield
    app.state.store.db.close()


app = FastAPI(title="Marginalia", version="1.0.0", lifespan=lifespan)
# This app has no login, so only answer to local host names.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=config.env("ALLOWED_HOSTS", "localhost,127.0.0.1,testserver").split(","))


@app.middleware("http")
async def block_cross_site_writes(request: Request, call_next):
    if request.method in ("POST", "DELETE") and request.headers.get("sec-fetch-site") == "cross-site":
        return JSONResponse({"detail": "Cross-site requests are not allowed."}, status_code=403)
    return await call_next(request)


class Query(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    k: int = Field(6, ge=1, le=20)
    mode: str = "hybrid_rerank"
    doc_ids: list[int] | None = None


class Question(BaseModel):
    question: str = Field(min_length=2)
    document: str | None = None
    evidence: list[str] = Field(min_length=1)


class EvalRequest(BaseModel):
    questions: list[Question] | None = Field(None, max_length=500)


@app.get("/api/status")
def status():
    store, retriever = app.state.store, app.state.retriever
    kind, model = llm.provider()
    return {
        "documents": len(store.documents()),
        "chunks": len(store.chunks),
        "embedder": {"name": store.embedder.name, "neural": store.embedder.neural},
        "reranker": {"name": retriever.reranker.name, "neural": retriever.reranker.neural},
        "llm": {"provider": kind, "model": model},
    }


@app.get("/api/documents")
def documents():
    return app.state.store.documents()


@app.post("/api/documents", status_code=201)
def upload(file: UploadFile):
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"PDFs must be under {config.MAX_UPLOAD_MB} MB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "Only PDF files can be added.")
    try:
        return app.state.store.add_pdf(data, (file.filename or "paper.pdf").replace("\\", "/").split("/")[-1])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete(doc_id: int):
    if not app.state.store.delete(doc_id):
        raise HTTPException(404, "That paper is not in the library.")


@app.post("/api/samples")
def load_samples():
    return [app.state.store.add_pdf(p.read_bytes(), p.name) for p in sorted(config.SAMPLE_DIR.glob("*.pdf"))]


@app.post("/api/query")
def query(body: Query):
    if body.mode not in MODES:
        raise HTTPException(422, f"mode must be one of {', '.join(MODES)}")
    sources = app.state.retriever.search(body.question, body.k, body.mode, body.doc_ids)
    return {**llm.generate(body.question, sources), "sources": sources}


@app.post("/api/evaluate")
def run_evaluation(body: EvalRequest):
    if body.questions:
        questions = [q.model_dump() for q in body.questions]
    else:
        questions = json.loads((config.SAMPLE_DIR / "eval_questions.json").read_text())
    have = {d["filename"] for d in app.state.store.documents()}
    missing = sorted({q["document"] for q in questions if q.get("document") and q["document"] not in have})
    if missing:
        raise HTTPException(409, f"Add these papers to the library first: {', '.join(missing)}")
    return evaluate(app.state.retriever, questions)


if config.FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIST, html=True), name="frontend")
