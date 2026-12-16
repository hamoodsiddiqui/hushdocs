"""Retrieval metrics: recall@k and MRR over a question set (v0.5).

A question has an expected file, page and an *answer phrase*. A hit is
relevant when it comes from that file and its text contains the phrase
(case and whitespace ignored). Using the phrase, not chunk IDs, keeps
the test fair across chunk sizes: a chunk counts only if it really holds
the answer.

- recall@k: share of questions with a relevant hit in the top k.
- MRR (mean reciprocal rank): average of 1/rank of the first relevant
  hit (0 if none). Rewards putting the answer first, not just in the top k.
"""

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from llama_index.core.schema import NodeWithScore


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    source: str
    page: int
    answer: str


@dataclass
class EvalResult:
    k: int
    ranks: dict[str, int | None] = field(default_factory=dict)  # question id -> first relevant rank
    seconds: list[float] = field(default_factory=list)  # per query

    def recall_at(self, n: int) -> float:
        if not self.ranks:
            return 0.0
        return sum(1 for r in self.ranks.values() if r is not None and r <= n) / len(self.ranks)

    @property
    def mrr(self) -> float:
        if not self.ranks:
            return 0.0
        return sum(1 / r for r in self.ranks.values() if r is not None) / len(self.ranks)

    @property
    def misses(self) -> list[str]:
        return [qid for qid, r in self.ranks.items() if r is None]

    def latency_ms(self, q: float) -> float:
        """Query latency at quantile q (0.5 = median), in milliseconds."""
        if not self.seconds:
            return 0.0
        if len(self.seconds) == 1:
            return self.seconds[0] * 1000
        cuts = statistics.quantiles(self.seconds, n=100, method="inclusive")
        return cuts[max(0, min(98, round(q * 100) - 1))] * 1000


def load_questions(path: str | Path) -> list[Question]:
    """One JSON object per line; blank lines and duplicate ids are rejected."""
    questions, seen = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        q = Question(**json.loads(line))
        if q.id in seen:
            raise ValueError(f"{path}:{number}: duplicate question id {q.id!r}")
        seen.add(q.id)
        questions.append(q)
    return questions


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def is_relevant(hit: NodeWithScore, q: Question) -> bool:
    return hit.node.metadata.get("source") == q.source and _norm(q.answer) in _norm(hit.node.get_content())


def first_relevant_rank(hits: list[NodeWithScore], q: Question) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit, q):
            return rank
    return None


def evaluate(
    questions: list[Question], search: Callable[[str, int], list[NodeWithScore]], k: int = 5
) -> EvalResult:
    """Run every question through `search(question, k)` and score it."""
    result = EvalResult(k=k)
    for q in questions:
        start = time.perf_counter()
        hits = search(q.question, k)
        result.seconds.append(time.perf_counter() - start)
        result.ranks[q.id] = first_relevant_rank(hits, q)
    return result
