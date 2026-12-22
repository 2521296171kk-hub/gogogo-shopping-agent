"""Deterministic lexical retrieval and rank-only fusion, using the standard library."""

from collections import Counter, defaultdict
import math
import re
import unicodedata


TOKENIZER_VERSION = "cjk_2_3gram_ascii_v1"

_HAN = r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ffff]"
_TOKEN_RUNS = re.compile(_HAN + r"+|[a-z0-9]+(?:[+._/-][a-z0-9]+)*")
_HAN_START = re.compile(_HAN)


def tokenize(text: str) -> list[str]:
    """NFKC/casefold, Han 2/3-grams, and intact ASCII model/specification tokens.

    A one-character Han run is retained. A plus-connected specification also
    contributes its components: 16GB+1TB yields 16gb+1tb, 16gb, and 1tb.
    Hyphenated names remain intact, without product-specific dictionaries.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens = []
    for match in _TOKEN_RUNS.finditer(normalized):
        run = match.group()
        if _HAN_START.fullmatch(run[0]):
            if len(run) == 1:
                tokens.append(run)
            else:
                for size in (2, 3):
                    tokens.extend(run[start:start + size] for start in range(len(run) - size + 1))
        else:
            tokens.append(run)
            if "+" in run:
                tokens.extend(run.split("+"))
    return tokens


def _positive_budget(n_results: int):
    if isinstance(n_results, bool) or not isinstance(n_results, int) or n_results <= 0:
        raise ValueError("n_results must be a positive integer")


def _valid_id(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


class BM25Index:
    """One document per ID; corpus statistics never change with eligibility filters."""

    def __init__(self, ids: list[str], documents: list[str], k1: float = 1.5, b: float = 0.75):
        if (isinstance(k1, bool) or not isinstance(k1, (int, float))
                or not math.isfinite(k1) or k1 <= 0):
            raise ValueError("k1 must be finite and positive")
        if (isinstance(b, bool) or not isinstance(b, (int, float))
                or not math.isfinite(b) or not 0 <= b <= 1):
            raise ValueError("b must be finite and between 0 and 1")
        if len(ids) != len(documents):
            raise ValueError("ids and documents must have equal lengths")
        if any(not _valid_id(pid) for pid in ids) or len(set(ids)) != len(ids):
            raise ValueError("IDs must be nonempty strings without duplicates")
        if any(not isinstance(document, str) for document in documents):
            raise ValueError("documents must be strings")
        self.ids = tuple(ids)
        self.documents = tuple(documents)
        self.k1, self.b = float(k1), float(b)
        self.tokenizer_version = TOKENIZER_VERSION
        self.document_count = len(ids)
        self._lengths = []
        self._postings = defaultdict(list)
        for position, document in enumerate(self.documents):
            tokens = tokenize(document)
            self._lengths.append(len(tokens))
            for term, frequency in Counter(tokens).items():
                self._postings[term].append((position, frequency))
        self.average_document_length = (sum(self._lengths) / self.document_count
                                        if self.document_count else 0.0)
        self._idf = {term: math.log1p((self.document_count - len(postings) + 0.5)
                                    / (len(postings) + 0.5))
                     for term, postings in self._postings.items()}

    def search(self, query: str, n_results: int = 10,
               allowed_ids: set[str] | None = None) -> list[dict]:
        _positive_budget(n_results)
        if (allowed_ids is not None and
                (not isinstance(allowed_ids, (set, frozenset))
                 or any(not _valid_id(pid) for pid in allowed_ids))):
            raise ValueError("allowed_ids must be a set of nonempty string IDs or None")
        query_terms = dict.fromkeys(tokenize(query))
        if not query_terms or not self.average_document_length or allowed_ids == set():
            return []
        contributions = defaultdict(list)
        for term in query_terms:
            for position, frequency in self._postings.get(term, ()):
                pid = self.ids[position]
                if allowed_ids is not None and pid not in allowed_ids:
                    continue
                length_ratio = self._lengths[position] / self.average_document_length
                denominator = frequency + self.k1 * (1 - self.b + self.b * length_ratio)
                contributions[pid].append(self._idf[term] * frequency * (self.k1 + 1) / denominator)
        results = [{"id": pid, "bm25_score": math.fsum(scores)}
                   for pid, scores in contributions.items()]
        results = [row for row in results if row["bm25_score"] > 0]
        results.sort(key=lambda row: (-row["bm25_score"], row["id"]))
        return results[:n_results]


def rrf_fuse(rankings: list[list[dict]], n_results: int = 10, k: float = 60) -> list[dict]:
    """Equal-weight RRF over product IDs; raw distances/BM25 scores are never added."""
    _positive_budget(n_results)
    if (isinstance(k, bool) or not isinstance(k, (int, float))
            or not math.isfinite(k) or k < 0):
        raise ValueError("k must be finite and nonnegative")
    if not isinstance(rankings, (list, tuple)):
        raise ValueError("rankings must contain ordered retrieval routes")
    first_records, ranks_by_id = {}, defaultdict(dict)
    for route_number, route in enumerate(rankings):
        if not isinstance(route, (list, tuple)):
            raise ValueError("each route must be an ordered sequence")
        source, seen = f"route_{route_number}", set()
        for record in route:
            if not isinstance(record, dict) or not _valid_id(record.get("id")):
                raise ValueError("every retrieved record must have a nonempty string id")
            pid = record["id"]
            if pid in seen:
                continue
            seen.add(pid)
            first_records.setdefault(pid, dict(record))
            ranks_by_id[pid][source] = len(seen)
    results = []
    for pid, record in first_records.items():
        ranks = ranks_by_id[pid]
        results.append({**record,
                        "rrf_score": math.fsum(1 / (k + rank) for rank in ranks.values()),
                        "retrieval_sources": list(ranks), "rrf_ranks": dict(ranks)})
    results.sort(key=lambda row: (-row["rrf_score"], min(row["rrf_ranks"].values()), row["id"]))
    return results[:n_results]
