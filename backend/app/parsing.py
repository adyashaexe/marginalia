"""PDF to a list of sentences, each tagged with its page and section."""
import re
from collections import Counter
from dataclasses import dataclass

import pymupdf

from .text import split_sentences


@dataclass
class Sentence:
    text: str
    page: int
    section: str


@dataclass
class Document:
    title: str
    pages: int
    sentences: list[Sentence]


HEADING_WORDS = re.compile(
    r"^((\d+(\.\d+)*|[IVX]+)\.?\s+)?(abstract|introduction|related work|background|method(s|ology)?|approach|"
    r"experiments?|evaluation|results|discussion|limitations|conclusions?|references|bibliography|appendix)\b.{0,30}$",
    re.I,
)
NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z][^.]{2,60}$")


def _blocks(page) -> list[tuple[str, float, tuple]]:
    """Text blocks as (text, largest font size, bbox), in reading order, two-column aware."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        lines, size = [], 0.0
        for line in block["lines"]:
            lines.append("".join(s["text"] for s in line["spans"]).strip())
            size = max([size] + [s["size"] for s in line["spans"]])
        text = ""
        for line in filter(None, lines):
            if text.endswith("-") and line[:1].islower():
                text = text[:-1] + line
            else:
                text = f"{text} {line}".strip()
        if text:
            out.append((text, size, tuple(block["bbox"])))

    mid = page.rect.width / 2
    # Full-width blocks split the page into bands; within a band read left column, then right.
    out.sort(key=lambda b: b[2][1])
    ordered, band = [], []

    def flush():
        band.sort(key=lambda b: (b[2][0] >= mid * 0.95, b[2][1]))
        ordered.extend(band)
        band.clear()

    for block in out:
        x0, _, x1, _ = block[2]
        if x0 < mid * 0.8 and x1 > mid * 1.2:
            flush()
            ordered.append(block)
        else:
            band.append(block)
    flush()
    return ordered


def parse_pdf(data: bytes, filename: str) -> Document:
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError("This file could not be opened as a PDF.") from exc
    with pdf:
        if pdf.needs_pass:
            raise ValueError("This PDF is password protected. Remove the password and upload it again.")
        pages = [_blocks(page) for page in pdf]
        heights = [page.rect.height for page in pdf]
        meta_title = (pdf.metadata or {}).get("title", "").strip()

    # Running headers and footers repeat across pages once digits are masked.
    mask = lambda t: re.sub(r"\d+", "#", t.lower())
    # Only the top and bottom margins count, so body text is never mistaken for one.
    in_margin = lambda box, height: box[3] < height * 0.1 or box[1] > height * 0.9
    seen = Counter(
        m
        for blocks, height in zip(pages, heights)
        for m in {mask(b[0]) for b in blocks if len(b[0]) < 120 and in_margin(b[2], height)}
    )
    repeated = {m for m, n in seen.items() if n >= 3 and n >= len(pages) * 0.6}

    sizes = Counter()
    for blocks in pages:
        for text, size, _ in blocks:
            sizes[round(size)] += len(text)
    body = sizes.most_common(1)[0][0] if sizes else 10

    title = meta_title
    if not title or title.lower() in {"untitled", "(anonymous)"}:
        first = pages[0] if pages else []
        largest = max(first, key=lambda b: b[1]) if first else None
        # Text no bigger than the body is not a title; fall back to the file name.
        title = largest[0] if largest and round(largest[1]) > body else filename.rsplit(".", 1)[0]

    sentences: list[Sentence] = []
    section = "Front matter"
    carry = ""  # paragraph cut off by a page or column break
    carry_page = 1

    def emit(text: str, page: int):
        sentences.extend(Sentence(s, page, section) for s in split_sentences(text))

    for number, blocks in enumerate(pages, start=1):
        for text, size, box in blocks:
            if (mask(text) in repeated and in_margin(box, heights[number - 1])) or re.fullmatch(r"[\d\s]+", text) or (number == 1 and text == title):
                continue
            is_heading = len(text) <= 80 and (
                HEADING_WORDS.match(text) or NUMBERED_HEADING.match(text) or (size >= body + 1.5 and not text.endswith("."))
            )
            if is_heading:
                if carry:
                    emit(carry, carry_page)
                    carry = ""
                section = text
                continue
            if section.lower().endswith(("references", "bibliography")):
                continue  # reference lists pollute retrieval
            if carry:
                text, page = f"{carry} {text}", carry_page
                carry = ""
            else:
                page = number
            if text.rstrip().endswith((".", "!", "?", ":", '"')):
                emit(text, page)
            else:
                carry, carry_page = text, page
    if carry:
        emit(carry, carry_page)

    if not sentences:
        raise ValueError("No text found. This looks like a scanned PDF; run OCR on it first.")
    return Document(title=title[:200], pages=len(pages), sentences=sentences)
