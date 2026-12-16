"""Evaluate generated answers: correct, cited, honest (v0.9).

For each eval question: search (the product pipeline), let the model
answer from the top passages, then score:
- **correct**: the answer contains the question's key facts
  (eval/answer_keys.jsonl, e.g. hb-04 needs "fourth": "from the third
  day" is wrong; alternatives like "three|3" allowed; whole words only,
  so "3" doesn't match "3.8"). Without a key: at least 2/3 of the content
  words of the expected passage phrase appear (stricter, misses
  paraphrases like "law of Ireland" for "laws of Ireland").
- **cited right**: one of the answer's citations is the expected file
  and page (it can be checked in the original).
- **unanswerable questions** (eval/unanswerable.jsonl: plausible
  questions the documents don't answer): the model must say it doesn't
  know. Answering anyway is a hallucination.
"""

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from llama_index.core.schema import NodeWithScore

from mcp_rag.evaluation.retrieval import Question
from mcp_rag.generation.answer import Answer, answer_question
from mcp_rag.generation.llm import Llm

STOPWORDS = set("a an the of to in on at for and or by with from per is are be as it its this that within".split())


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+(?:[.,-][a-z0-9]+)*", text.lower()) if w not in STOPWORDS]


def is_correct(expected: str, answer: str) -> bool:
    want = content_words(expected)
    have = set(content_words(answer))
    return bool(want) and sum(w in have for w in want) * 3 >= 2 * len(want)


def load_keys(path: str | Path) -> dict[str, list[str]]:
    """Question id -> key facts; each fact is "alt1|alt2|..."."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r["key"] for r in rows}


def has_key_facts(key: list[str], answer: str) -> bool:
    """Every fact appears (any of its alternatives, case-insensitive, as whole words)."""
    def found(alt: str) -> bool:
        return re.search(rf"(?<![\w.,]){re.escape(alt)}(?!\w|[.,]\d)", answer, re.IGNORECASE) is not None

    return all(any(found(alt.strip()) for alt in fact.split("|")) for fact in key)


def cites(answer: Answer, q: Question) -> bool:
    return any(c.source == q.source and c.page == q.page for c in answer.citations)


def load_unanswerable(path: str | Path) -> list[str]:
    return [json.loads(line)["question"] for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass
class AnswerScore:
    model: str
    correct: int = 0
    cited: int = 0
    answered: int = 0
    abstained_right: int = 0  # "I don't know" on unanswerable questions
    questions: int = 0
    unanswerable: int = 0
    seconds: list[float] = field(default_factory=list)
    wrong: list[str] = field(default_factory=list)  # question ids
    hallucinated: list[str] = field(default_factory=list)  # unanswerable questions answered anyway

    def row(self) -> str:
        s = sorted(self.seconds) or [0.0]
        return (
            f"| {self.model} | {self.correct / self.questions:.3f} | {self.cited / self.questions:.3f} | "
            f"{self.abstained_right}/{self.unanswerable} | {s[len(s) // 2]:.1f} / {s[int(0.95 * (len(s) - 1))]:.1f} |"
        )


HEADER = "| model | correct | cited the right page | said \"don't know\" when it should | s per answer p50 / p95 |\n|---|---|---|---|---|"


def evaluate_answers(
    questions: list[Question],
    unanswerable: list[str],
    search: Callable[[str], list[NodeWithScore]],
    llm: Llm,
    keys: dict[str, list[str]] | None = None,
) -> AnswerScore:
    score = AnswerScore(model=llm.name, questions=len(questions), unanswerable=len(unanswerable))
    for q in questions:
        start = time.perf_counter()
        a = answer_question(q.question, search(q.question), llm)
        score.seconds.append(time.perf_counter() - start)
        right = has_key_facts(keys[q.id], a.text) if keys and q.id in keys else is_correct(q.answer, a.text)
        ok = not a.is_unknown and right
        score.correct += ok
        score.cited += cites(a, q)
        score.answered += not a.is_unknown
        if not ok:
            score.wrong.append(q.id)
    for text in unanswerable:
        start = time.perf_counter()
        a = answer_question(text, search(text), llm)
        score.seconds.append(time.perf_counter() - start)
        if a.is_unknown:
            score.abstained_right += 1
        else:
            score.hallucinated.append(text)
    return score
