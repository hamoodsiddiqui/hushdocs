"""One masking session: many texts, one mapping (v0.3).

A question and the chunks found for it must share placeholders, so that
<PERSON_1> means the same person everywhere the LLM sees it. A session
holds the user's rules and that growing mapping.

    session = MaskSession(load_rules())
    q = session.mask("Where does Jane Doe live?")      # "Where does <PERSON_1> live?"
    hits = [session.mask(t) for t in chunk_texts]       # same <PERSON_1>
    answer = session.restore(llm_answer)               # real names back, locally

The mapping is the secret: it stays in this object (and, for MCP, in a
private local file, see `mcp_rag.privacy.store`). Never send it out.
"""

from mcp_rag.privacy.masking import Mapping, mask, restore
from mcp_rag.privacy.rules import MaskRules


class MaskSession:
    def __init__(self, rules: MaskRules | None = None, mapping: Mapping | None = None):
        self.rules = rules or MaskRules()
        self._mapping: Mapping = dict(mapping or {})

    def mask(self, text: str) -> str:
        """Mask `text` with the session's rules, extending the shared mapping."""
        masked, self._mapping = mask(text, self._mapping, **self.rules.as_kwargs())
        return masked

    def mask_name(self, name: str) -> str:
        """A file name as an LLM may see it: "Jane_Doe_CV.pdf" -> "<PERSON_1> CV.pdf".

        Underscores are read as spaces so names joined by them are found
        (and get the same placeholder as in the text). A name with nothing
        to mask comes back exactly as it was ("northwind_handbook.pdf")."""
        stem, dot, ext = name.rpartition(".")
        if not dot:
            stem, ext = name, ""
        spaced = stem.replace("_", " ")
        masked = self.mask(spaced)  # the extension is left out: a detector may swallow it ("Jane Doe CV.pdf")
        return name if masked == spaced else masked + dot + ext

    def restore(self, text: str) -> str:
        """Put real values back (only ever shown locally)."""
        return restore(text, self._mapping)

    @property
    def mapping(self) -> Mapping:
        """A copy: callers can't change the session's mapping by accident."""
        return dict(self._mapping)


def mapping_table(mapping: Mapping) -> str:
    """Placeholder -> value lines for a local preview ("what was hidden")."""
    if not mapping:
        return "(nothing was masked)"
    width = max(len(p) for p in mapping)
    return "\n".join(f"{p.ljust(width)}  {value!r}" for p, value in mapping.items())
