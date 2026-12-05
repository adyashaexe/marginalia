import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import config, llm
from app.chunking import chunk_sentences
from app.evaluation import score_ranking
from app.models import HashingEmbedder
from app.parsing import Sentence, parse_pdf
from app.text import split_sentences


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MARGINALIA_DATA", str(tmp_path))
    monkeypatch.setenv("EMBEDDING_MODEL", "hashing")
    monkeypatch.setenv("RERANKER_MODEL", "lexical")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    from app.main import app

    with TestClient(app) as c:
        yield c


def test_sentence_split_keeps_abbreviations():
    assert len(split_sentences("See Fig. 2, e.g. the left panel. Then stop.")) == 2


def test_parser_finds_title_and_sections():
    doc = parse_pdf((config.SAMPLE_DIR / "rag.pdf").read_bytes(), "rag.pdf")
    assert doc.title == "Notes on Retrieval-Augmented Generation"
    assert "3 Hybrid Search" in {s.section for s in doc.sentences}


def test_chunks_respect_size_and_sections():
    sentences = [Sentence(f"Sentence {i} talks about topic {i // 10} in some detail here.", 1, "A" if i < 30 else "B")
                 for i in range(50)]
    chunks = chunk_sentences(sentences, HashingEmbedder(), min_words=20, max_words=60)
    assert all(len(c.text.split()) <= 70 for c in chunks)
    assert {c.section for c in chunks} == {"A", "B"}
    assert sum(c.text.count("Sentence ") for c in chunks) == 50


def test_metrics():
    results = [{"filename": "a", "text": "nothing"}, {"filename": "a", "text": "the first fact"},
               {"filename": "a", "text": "the second fact"}]
    recall, rr = score_ranking(results, {"document": "a", "evidence": ["first fact", "second fact"]})
    assert (recall[1], recall[3], rr) == (0.0, 1.0, 0.5)


def test_end_to_end(client):
    assert client.post("/api/evaluate", json={}).status_code == 409
    assert len(client.post("/api/samples").json()) == 4
    assert all(d["duplicate"] for d in client.post("/api/samples").json())

    body = client.post("/api/query", json={"question": "How does SMOTE create new points?"}).json()
    assert body["sources"][0]["filename"] == "class-imbalance.pdf"
    assert body["cited"] and "SMOTE" in body["answer"]

    only = client.get("/api/documents").json()[0]
    scoped = client.post("/api/query", json={"question": "recall metric", "doc_ids": [only["id"]]}).json()
    assert {s["doc_id"] for s in scoped["sources"]} == {only["id"]}

    report = client.post("/api/evaluate", json={}).json()
    assert set(report["modes"]) == {"dense", "bm25", "hybrid", "hybrid_rerank"}
    assert report["modes"]["hybrid"]["recall"]["10"] > 0.7

    assert client.delete(f"/api/documents/{only['id']}").status_code == 204
    assert len(client.get("/api/documents").json()) == 3


def test_upload_rejections(client):
    assert client.post("/api/documents", files={"file": ("a.pdf", b"hello")}).status_code == 415
    assert client.post("/api/documents", files={"file": ("a.pdf", b"%PDF-broken")}).status_code == 422
    assert client.post("/api/samples", headers={"sec-fetch-site": "cross-site"}).status_code == 403


SOURCES = [{"title": "T", "page_start": 1, "text": "Alpha beta gamma."}]


def test_llm_citations_are_validated(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")

    def handler(request):
        assert "<source n=\"1\"" in json.loads(request.content)["messages"][0]["content"]
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Yes [1, 7]. Also [9]."}]})

    out = llm.generate("q", SOURCES, httpx.Client(transport=httpx.MockTransport(handler)))
    assert out["answer"] == "Yes [1]. Also ." and out["cited"] == [1]


def test_llm_failure_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    transport = httpx.MockTransport(lambda r: httpx.Response(401))
    out = llm.generate("alpha beta", SOURCES, httpx.Client(transport=transport))
    assert out["provider"] == "extractive" and "401" in out["warning"]


def test_two_column_pages_and_running_headers():
    import pymupdf

    pdf = pymupdf.open()
    for n in range(1, 4):
        page = pdf.new_page(width=600, height=800)
        page.insert_text((50, 30), f"Journal of Tests, page {n}", fontsize=8)
        page.insert_textbox((320, 100, 560, 300), f"Right column of page {n} comes second.", fontsize=10)
        page.insert_textbox((40, 120, 280, 300), f"Left column of page {n} comes first.", fontsize=10)
    text = [s.text for s in parse_pdf(pdf.tobytes(), "two.pdf").sentences]
    assert not any("Journal of Tests" in t for t in text)
    assert text[:2] == ["Left column of page 1 comes first.", "Right column of page 1 comes second."]


def test_changing_embedder_reindexes(tmp_path):
    from app.store import Store

    class Smaller(HashingEmbedder):
        name, dim = "hashing-128", 128

    first = Store(tmp_path, HashingEmbedder())
    first.add_pdf((config.SAMPLE_DIR / "rag.pdf").read_bytes(), "rag.pdf")
    first.db.close()
    second = Store(tmp_path, Smaller())
    assert second.index.d == 128 and second.index.ntotal == len(second.chunks) > 0
    second.db.close()
