"""SQLite for documents and chunks, FAISS for vectors, BM25 for keywords."""
import hashlib
import math
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path

import faiss
import numpy as np

from .chunking import chunk_sentences
from .parsing import parse_pdf
from .text import tokenize

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, filename TEXT, title TEXT, pages INTEGER,
  sha TEXT UNIQUE, added REAL);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
  text TEXT, section TEXT, page_start INTEGER, page_end INTEGER, vector BLOB);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in docs]
        self.avg = sum(self.lengths) / max(len(docs), 1) or 1.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in doc.items():
                self.postings.setdefault(term, []).append((i, tf))
        self.n = len(docs)

    def search(self, query: str) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            hits = self.postings.get(term, [])
            idf = math.log(1 + (self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Store:
    def __init__(self, directory: Path, embedder):
        self.embedder = embedder
        self.lock = threading.RLock()
        self.db = sqlite3.connect(directory / "marginalia.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self._reembed_if_model_changed()
        self._rebuild()

    def _reembed_if_model_changed(self):
        row = self.db.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
        if row and row["value"] != self.embedder.name:
            rows = self.db.execute("SELECT id, text FROM chunks").fetchall()
            if rows:
                vectors = self.embedder.encode([r["text"] for r in rows])
                self.db.executemany(
                    "UPDATE chunks SET vector=? WHERE id=?",
                    [(v.tobytes(), r["id"]) for v, r in zip(vectors, rows)],
                )
        self.db.execute("INSERT OR REPLACE INTO meta VALUES('embedder', ?)", (self.embedder.name,))
        self.db.commit()

    def _rebuild(self):
        rows = self.db.execute(
            "SELECT c.*, d.title, d.filename FROM chunks c JOIN documents d ON d.id=c.doc_id ORDER BY c.id"
        ).fetchall()
        self.chunks = [{k: row[k] for k in row.keys() if k != "vector"} for row in rows]
        self.index = faiss.IndexFlatIP(self.embedder.dim)
        if rows:
            self.vectors = np.vstack([np.frombuffer(r["vector"], dtype="float32") for r in rows])
            self.index.add(self.vectors)
        self.bm25 = BM25([f"{c['section']} {c['text']}" for c in self.chunks])

    def add_pdf(self, data: bytes, filename: str) -> dict:
        sha = hashlib.sha256(data).hexdigest()
        with self.lock:
            existing = self.db.execute("SELECT id FROM documents WHERE sha=?", (sha,)).fetchone()
            if existing:
                return {**self.document(existing["id"]), "duplicate": True}
            doc = parse_pdf(data, filename)
            chunks = chunk_sentences(doc.sentences, self.embedder)
            vectors = self.embedder.encode([c.text for c in chunks])
            with self.db:
                doc_id = self.db.execute(
                    "INSERT INTO documents(filename,title,pages,sha,added) VALUES(?,?,?,?,?)",
                    (filename, doc.title, doc.pages, sha, time.time()),
                ).lastrowid
                self.db.executemany(
                    "INSERT INTO chunks(doc_id,text,section,page_start,page_end,vector) VALUES(?,?,?,?,?,?)",
                    [
                        (doc_id, c.text, c.section, c.page_start, c.page_end, v.tobytes())
                        for c, v in zip(chunks, vectors)
                    ],
                )
            self._rebuild()
            return {**self.document(doc_id), "duplicate": False}

    def documents(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT d.id, d.filename, d.title, d.pages, COUNT(c.id) AS chunks FROM documents d "
                "LEFT JOIN chunks c ON c.doc_id=d.id GROUP BY d.id ORDER BY d.added, d.id"
            ).fetchall()
            return [dict(r) for r in rows]

    def document(self, doc_id: int) -> dict | None:
        return next((d for d in self.documents() if d["id"] == doc_id), None)

    def delete(self, doc_id: int) -> bool:
        with self.lock:
            with self.db:
                deleted = self.db.execute("DELETE FROM documents WHERE id=?", (doc_id,)).rowcount
            self._rebuild()
            return bool(deleted)
