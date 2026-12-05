"""Semantic chunking: break where the topic shifts, within size limits and section boundaries."""
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from .parsing import Sentence


@dataclass
class Chunk:
    text: str
    page_start: int
    page_end: int
    section: str


def chunk_sentences(
    sentences: list[Sentence], embedder, min_words: int = 60, max_words: int = 220, percentile: float = 25
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, group in groupby(sentences, key=lambda s: s.section):
        items = list(group)
        vectors = embedder.encode([s.text for s in items])
        sims = np.sum(vectors[:-1] * vectors[1:], axis=1) if len(items) > 1 else np.array([])
        threshold = float(np.percentile(sims, percentile)) if len(sims) else 0.0

        current: list[Sentence] = []
        words = 0
        first_of_section = len(chunks)

        def close():
            nonlocal current, words
            if current:
                chunks.append(
                    Chunk(" ".join(s.text for s in current), current[0].page, current[-1].page, section)
                )
            current, words = [], 0

        for i, sentence in enumerate(items):
            n = len(sentence.text.split())
            if current:
                topic_shift = sims[i - 1] < threshold and words >= min_words
                if topic_shift or words + n > max_words:
                    close()
            current.append(sentence)
            words += n
        # Fold a tiny tail into the previous chunk of the same section.
        if current and words < min_words // 2 and len(chunks) > first_of_section:
            last = chunks[-1]
            last.text += " " + " ".join(s.text for s in current)
            last.page_end = current[-1].page
            current = []
        close()
    return chunks
