"""Embedding and reranking. Neural models when available, lexical fallbacks otherwise."""
import hashlib
import logging
import re

import numpy as np

from .config import env
from .text import tokenize

log = logging.getLogger("marginalia")


class HashingEmbedder:
    """Offline fallback: hashed words and character trigrams. Lexical, NOT semantic."""

    name = "hashing-768"
    neural = False
    dim = 768

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            counts: dict[str, float] = {}
            for word in tokenize(text):
                counts[word] = counts.get(word, 0) + 1.0
                padded = f"#{word}#"
                for i in range(len(padded) - 2):
                    gram = "3:" + padded[i : i + 3]
                    counts[gram] = counts.get(gram, 0) + 0.25
            for feature, count in counts.items():
                h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
                out[row, h % self.dim] += (1.0 if h >> 63 else -1.0) * np.log1p(count)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class NeuralEmbedder:
    neural = True

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = model_name
        self.dim = len(self.model.encode(["probe"])[0])

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype="float32")


class LexicalReranker:
    """Offline fallback: query term coverage and word-pair proximity."""

    name = "lexical-overlap"
    neural = False

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = tokenize(query)
        terms, pairs = set(q), set(zip(q, q[1:]))
        scores = []
        for passage in passages:
            sentences = [tokenize(s) for s in re.split(r"(?<=[.!?])\s+", passage)]
            words = [w for s in sentences for w in s]
            coverage = len(terms & set(words)) / max(len(terms), 1)
            best = max((len(terms & set(s)) / max(len(terms), 1) for s in sentences), default=0.0)
            adjacent = len(pairs & set(zip(words, words[1:]))) / max(len(pairs), 1)
            scores.append(0.4 * coverage + 0.4 * best + 0.2 * adjacent)
        return scores


class CrossEncoderReranker:
    neural = True

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)
        self.name = model_name

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, p) for p in passages])]


def load_embedder():
    choice = env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    if choice != "hashing":
        try:
            return NeuralEmbedder(choice)
        except Exception as exc:
            log.warning("Neural embedder unavailable (%s). Using the lexical fallback.", exc)
    return HashingEmbedder()


def load_reranker():
    choice = env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    if choice != "lexical":
        try:
            return CrossEncoderReranker(choice)
        except Exception as exc:
            log.warning("Cross-encoder unavailable (%s). Using the lexical fallback.", exc)
    return LexicalReranker()
