"""BM25（在候选集内计算，方案 4.7）。不依赖 rank_bm25，避免额外依赖。"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from packages.rank.tokenize import tokenize


class BM25:
    def __init__(self, corpus: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(doc) for doc in corpus]
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.tf = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for tokens in self.docs:
            df.update(set(tokens))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q_terms = list(dict.fromkeys(tokenize(query)))
        out: list[float] = []
        for i, counter in enumerate(self.tf):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * (self.doc_len[i] / (self.avg_len or 1.0)))
            for term in q_terms:
                freq = counter.get(term, 0)
                if not freq:
                    continue
                score += self.idf.get(term, 0.0) * (freq * (self.k1 + 1)) / (freq + norm)
            out.append(score)
        return out


def min_max_normalize(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [1.0 if hi > 0 else 0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]
