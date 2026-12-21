"""Keyword (BM25) ranking, used together with the meaning-based vector search.

Vector search is great for "what does the policy say about travel?" but can miss exact
things such as a name, an invoice number or a form field. BM25 finds those.
"""

import math
import re
from collections import Counter

_WORD = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = frozenset(
    """a an the and or but if then of to in on at by for with from as is are was were be been being it its this that
    these those i you he she we they me my your his her our their what which who whom how why when where does do did
    can could should would will shall may might about into over under than so such not no yes please tell give show
    me us""".split()
)
K1, B = 1.5, 0.75


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if len(w) > 1 or w.isdigit()]


def query_terms(query: str) -> list[str]:
    seen, terms = set(), []
    for word in tokenize(query):
        if word not in _STOPWORDS and word not in seen:
            seen.add(word)
            terms.append(word)
    return terms


def term_counts(text: str) -> tuple[Counter, int]:
    tokens = tokenize(text)
    return Counter(tokens), len(tokens)


def bm25_rank(query: str, entries: list[dict], limit: int, min_fraction: float = 0.35) -> list[tuple[dict, float]]:
    """Rank `entries` (each with `tf` Counter and `length`) for `query`.

    Hits scoring below `min_fraction` of the best score are dropped, so a single common
    word can't pull in unrelated passages.
    """
    terms = query_terms(query)
    if not terms or not entries:
        return []
    total = len(entries)
    average = (sum(e["length"] for e in entries) / total) or 1.0
    idf = {}
    for term in terms:
        containing = sum(1 for e in entries if term in e["tf"])
        idf[term] = math.log(1 + (total - containing + 0.5) / (containing + 0.5))

    scored = []
    for entry in entries:
        score = 0.0
        for term in terms:
            frequency = entry["tf"].get(term, 0)
            if frequency:
                norm = frequency + K1 * (1 - B + B * entry["length"] / average)
                score += idf[term] * frequency * (K1 + 1) / norm
        if score > 0:
            scored.append((entry, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    if not scored:
        return []
    cutoff = scored[0][1] * min_fraction
    return [pair for pair in scored if pair[1] >= cutoff][:limit]
