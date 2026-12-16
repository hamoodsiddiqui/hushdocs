"""Answer a question from retrieved passages, with citations (v0.9).

The model gets numbered passages and must answer only from them, cite
them as [1], [2], and say it doesn't know when they don't contain the
answer. Citations are checked afterwards: a number that doesn't match a
passage is dropped, so every citation points at a real page.
"""

import re
from dataclasses import dataclass

from llama_index.core.schema import NodeWithScore

from mcp_rag.generation.llm import Llm

SYSTEM = (
    "You answer questions using only the numbered passages from the user's documents. "
    "Cite every fact with the passage number in square brackets, like [1] or [2][3]. "
    "If the passages do not contain the answer, reply exactly: I don't know based on these documents. "
    "Be brief: one to three sentences. Do not use outside knowledge."
)
NO_ANSWER = "I don't know based on these documents."
CITATION = re.compile(r"\[(\d+)\]")
MAX_PASSAGE_CHARS = 2500


@dataclass
class Citation:
    number: int
    source: str
    page: int


@dataclass
class Answer:
    text: str
    citations: list[Citation]

    @property
    def is_unknown(self) -> bool:
        return self.text.strip().lower().startswith("i don't know") or self.text.strip().lower().startswith("i do not know")


def build_messages(question: str, hits: list[NodeWithScore]) -> list[dict[str, str]]:
    passages = "\n\n".join(
        f"[{i}] ({h.node.metadata.get('source')}, page {h.node.metadata.get('page')})\n"
        f"{h.node.get_content()[:MAX_PASSAGE_CHARS].strip()}"
        for i, h in enumerate(hits, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestion: {question}"},
    ]


def answer_question(question: str, hits: list[NodeWithScore], llm: Llm, max_new_tokens: int = 300) -> Answer:
    """The model's answer, with citations kept only if they name a passage."""
    if not hits:
        return Answer(NO_ANSWER, [])
    text = llm.chat(build_messages(question, hits), max_new_tokens=max_new_tokens)
    valid = {i: h for i, h in enumerate(hits, start=1)}
    text = CITATION.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", text).strip()
    numbers = sorted({int(n) for n in CITATION.findall(text)})
    citations = [
        Citation(n, valid[n].node.metadata.get("source", "?"), valid[n].node.metadata.get("page", 0)) for n in numbers
    ]
    return Answer(text, citations)
