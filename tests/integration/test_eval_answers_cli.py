"""`eval-answers` on a tiny corpus with a fake embedding model and fake LLMs."""

import argparse
import json

from llama_index.core import MockEmbedding

from mcp_rag.search import run_eval_answers

FAKE = MockEmbedding(embed_dim=4)


class CannedLlm:
    name = "canned"

    def __init__(self, reply):
        self.reply = reply

    def chat(self, messages, max_new_tokens=300):
        return self.reply


def test_eval_answers_scores_each_model(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "office.md").write_text("The office opens at nine every weekday.")
    questions = tmp_path / "q.jsonl"
    questions.write_text(json.dumps(
        {"id": "o-1", "question": "When does the office open?", "source": "office.pdf", "page": 1, "answer": "at nine"}
    ) + "\n")
    unanswerable = tmp_path / "u.jsonl"
    unanswerable.write_text(json.dumps({"question": "Who won the 1998 World Cup?"}) + "\n")
    args = argparse.Namespace(corpus=corpus, questions=questions, unanswerable=unanswerable, llms="a,b", k=3, keys=None)

    code = run_eval_answers(args, FAKE, llms=[CannedLlm("It opens at nine [1]."), CannedLlm("I don't know based on these documents.")])

    out = capsys.readouterr().out
    assert code == 0
    assert "| canned | 1.000 | 1.000 | 0/1 |" in out  # right and cited, but answered the unanswerable one
    assert "| canned | 0.000 | 0.000 | 1/1 |" in out  # never answers
