import re

STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in into is it its "
    "may more most not of on or our should so some such than that the their them then there these they this "
    "those to was we were what when where which while who why will with would you your".split()
)


def _stem(word: str) -> str:
    """Very light suffix stripping, so 'retrieves' and 'retrieval' land close together."""
    for suffix in ("ational", "ization", "ations", "ation", "ingly", "ments", "ment", "ing", "ies", "al", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


_ABBREVIATIONS = re.compile(r"\b(e\.g|i\.e|et al|Fig|Figs|Eq|Sec|vs|approx|Dr|Prof)\.", re.I)


def split_sentences(text: str) -> list[str]:
    text = _ABBREVIATIONS.sub(lambda m: m.group(0).replace(".", "\x00"), text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])", text)
    return [p.replace("\x00", ".").strip() for p in parts if p.strip()]
