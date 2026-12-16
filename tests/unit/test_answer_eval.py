"""Scoring generated answers: correct, cited, honest."""

from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.evaluation.answers import cites, content_words, evaluate_answers, is_correct
from mcp_rag.evaluation.retrieval import Question
from mcp_rag.generation.answer import NO_ANSWER, answer_question


def hit(text, source="a.pdf", page=1):
    return NodeWithScore(node=TextNode(text=text, metadata={"source": source, "page": page}), score=1.0)


class Fake:
    name = "fake"

    def __init__(self, reply):
        self.reply, self.seen = reply, None

    def chat(self, messages, max_new_tokens=512):
        self.seen = messages
        return self.reply(messages) if callable(self.reply) else self.reply


def test_correctness_needs_two_thirds_of_content_words():
    assert content_words("28 days of paid annual leave") == ["28", "days", "paid", "annual", "leave"]
    assert is_correct("28 days of paid annual leave", "Staff get 28 paid days of annual leave [1].")
    assert not is_correct("28 days of paid annual leave", "Staff get 25 days [1].")
    assert is_correct("19 EUR", "The Team plan costs 19 EUR per user [1].")
    assert not is_correct("19 EUR", "It costs 29 EUR.")


def test_evaluate_answers_scores_correct_cited_and_abstention():
    q = Question("q1", "How long?", "a.pdf", 1, "30 days")
    search = lambda text: [hit("Due in 30 days.", "a.pdf", 1)]
    reply = lambda m: "Within 30 days [1]." if "How long" in m[1]["content"] else NO_ANSWER

    s = evaluate_answers([q], ["Wi-Fi password?"], search, Fake(reply))

    assert (s.correct, s.cited, s.abstained_right, s.hallucinated) == (1, 1, 1, [])
    assert s.row().startswith("| fake | 1.000 | 1.000 | 1/1 |")


def test_cites_needs_source_and_page():
    a = answer_question("q", [hit("x", "a.pdf", 2)], Fake("x [1]"))
    assert cites(a, Question("i", "q", "a.pdf", 2, "x")) and not cites(a, Question("i", "q", "a.pdf", 3, "x"))


def test_key_facts_need_every_fact_as_whole_words():
    from mcp_rag.evaluation.answers import has_key_facts

    assert has_key_facts(["fourth|4th"], "From the fourth day of sickness [1].")
    assert not has_key_facts(["fourth|4th"], "From the third day [1].")
    assert has_key_facts(["10", "15"], "Core hours are 10:00 to 15:00 [2].")
    assert not has_key_facts(["3"], "Jane's GPA was 3.8 [1].")  # "3" is not "3.8"
    assert has_key_facts(["1,500|1500"], "The budget is 1,500 euros.")
    assert not has_key_facts(["no"], "It is not known.")  # "no" is not "not"


def test_eval_uses_keys_when_given(tmp_path):
    import json

    from mcp_rag.evaluation.answers import evaluate_answers, load_keys
    from mcp_rag.evaluation.retrieval import Question

    (tmp_path / "k.jsonl").write_text(json.dumps({"id": "q1", "key": ["Ireland"]}) + "\n")
    q = Question(id="q1", question="Which law?", source="a.pdf", page=1, answer="laws of Ireland")

    class Llm:
        name = "t"

        def chat(self, messages, max_new_tokens=300):
            return "The law of Ireland applies [1]."

    hits = [NodeWithScore(node=TextNode(text="x", metadata={"source": "a.pdf", "page": 1}), score=1.0)]
    with_keys = evaluate_answers([q], [], lambda _: hits, Llm(), load_keys(tmp_path / "k.jsonl"))
    without = evaluate_answers([q], [], lambda _: hits, Llm())

    assert with_keys.correct == 1 and without.correct == 0  # paraphrase only accepted by key facts
