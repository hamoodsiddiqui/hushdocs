"""MCP server: private document search for coding agents (v0.4).

    python -m mcp_rag serve            # stdio; add it to Claude Code / Cursor

Every text a tool returns is masked first, because tool results go to
the agent's cloud LLM. One server process = one masking session: the
same person is <PERSON_1> in every call, and the mapping is saved to a
private local file so `python -m mcp_rag restore` can put real names
back into the agent's answer on the user's machine.

Tools:
- search_documents(question, k, keep): masked passages with source/page.
- ask_documents(question, k, keep): a short answer from a LOCAL model
  (v0.9), masked, with [n] citations; the real text never leaves.
- list_documents(): indexed files with chunk and page counts.
  File names are masked like text ("Jane_Doe_CV.pdf" -> "<PERSON_1> CV.pdf");
  index_document's result is not: the agent sent that path itself.
- get_document_metadata(source): one file's chunk and page counts.
- index_document(path, overwrite): add a PDF; asks before replacing.

There is deliberately no `mask` parameter: a term the agent passes was
written by the cloud LLM, so the secret would already be out. Always-mask
rules live in the local rules file; `keep` (never-mask) is safe because
those values aren't secret.
"""

import logging
import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

from llama_index.core.base.embeddings.base import BaseEmbedding
from mcp.server.mcpserver import Context, Elicit, MCPServer, Resolve
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel

from mcp_rag.indexing import already_indexed, index_files, low_text_note, unchanged_files
from mcp_rag.privacy.rules import MaskRules
from mcp_rag.privacy.session import MaskSession
from mcp_rag.privacy.store import new_session_id, save_mapping
from mcp_rag.retrieval.pipeline import search_index
from mcp_rag.retrieval.sparse import make_sparse
from mcp_rag.retrieval.vector_store import IndexBusyError, index_sparse_kind, list_sources, open_store

ALLOWED_DIRS_ENV = "MCP_RAG_ALLOWED_DIRS"

# Tool calls are logged with counts and timings only: never the question
# (it may contain names) and never document text.
log = logging.getLogger(__name__)

INSTRUCTIONS = """Searches the user's private local documents (PDFs).
Results are masked: placeholders like <PERSON_1> or <EMAIL_ADDRESS_2> stand for
real values that stay on the user's machine. Use the placeholders as-is in your
answer and never guess what they hide. Cite results as "file.pdf p.N".
ask_documents returns a short answer written by a local model (also masked), with
citations; search_documents returns the passages. You may put
placeholders from earlier results in a question ("Where did <PERSON_1> study?"):
they are resolved locally. If the user says a masked value is fine to show (e.g.
a book's author), pass it in `keep`.
To see real values, the user runs `python -m mcp_rag restore` locally."""

MASK_NOTE = (
    "Text is masked. Placeholders stand for real values kept on the user's machine; "
    "use them as-is and don't guess them. The user can restore them locally."
)


class Passage(BaseModel):
    rank: int
    source: str
    page: int
    score: float
    text: str


class SearchResult(BaseModel):
    question_as_sent: str
    passages: list[Passage]
    note: str = MASK_NOTE


class CitationInfo(BaseModel):
    number: int  # the [n] in the answer
    source: str
    page: int


class AnswerResult(BaseModel):
    question_as_sent: str
    answer: str  # written by a local model, then masked
    citations: list[CitationInfo]
    model: str
    note: str = MASK_NOTE


class DocumentInfo(BaseModel):
    source: str
    chunks: int
    pages: list[int]


class DocumentList(BaseModel):
    documents: list[DocumentInfo]


class IndexResult(BaseModel):
    status: str  # indexed | replaced | unchanged | already_indexed | declined | no_text
    file: str
    message: str
    chunks_written: int = 0
    low_text_pages: list[int] = []  # pages with little real text, even after OCR
    ocr_pages: list[int] = []  # pages read with OCR (may hold reading errors)
    figures_described: int = 0  # charts/photos described by the local vision model


class ReplaceConfirmation(BaseModel):
    replace: bool


class ServerState:
    """What the tools share: index path, rules, model, and the session mapping."""

    def __init__(
        self,
        store_path: str | Path,
        rules: MaskRules | None = None,
        get_model: Callable[[], BaseEmbedding] | None = None,
        allowed_dirs: list[Path] | None = None,
        rerank: str | None = None,
        get_llm: Callable[[], Any] | None = None,
    ):
        self.store_path = Path(store_path)
        self.rerank = rerank  # reranker name (off by default: see docs/eval-results.md)
        self._reranker = None
        self._get_llm = get_llm  # default: make_llm() (MCP_RAG_LLM / MCP_RAG_LLM_URL)
        self._llm = None
        self.rules = rules or MaskRules()
        self._get_model = get_model
        self._model: BaseEmbedding | None = None
        self.allowed_dirs = allowed_dirs if allowed_dirs is not None else default_allowed_dirs()
        self.session_id = new_session_id()
        self.mapping: dict[str, str] = {}

    def model(self) -> BaseEmbedding:
        """Loaded on first use (a few seconds), then reused."""
        if self._model is None:
            if self._get_model is None:
                from mcp_rag.embeddings.embedder import get_embed_model

                self._get_model = get_embed_model
            self._model = self._get_model()
        return self._model

    def sparse(self):
        """The index's sparse encoder (hybrid search), built once; None if dense."""
        kind = index_sparse_kind(self.store_path)
        if kind is None:
            return None
        if getattr(self, "_sparse", None) is None or self._sparse.name != kind:
            self._sparse = make_sparse(kind, self.model())
        return self._sparse

    def reranker(self):
        """The cross-encoder, loaded on first search if one was chosen."""
        if self.rerank and self._reranker is None:
            from mcp_rag.retrieval.rerank import Reranker

            self._reranker = Reranker(self.rerank)
        return self._reranker

    def llm(self):
        """The local answer model, loaded on the first ask_documents call."""
        if self._llm is None:
            if self._get_llm is None:
                from mcp_rag.generation.llm import make_llm

                self._get_llm = make_llm
            self._llm = self._get_llm()
        return self._llm

    def masking(self, keep: list[str]) -> MaskSession:
        """A masking session continuing this server's mapping, plus `keep`."""
        return MaskSession(self.rules.with_extras(keep=keep), mapping=self.mapping)

    def remember(self, session: MaskSession) -> None:
        """Keep the grown mapping and save it privately for `restore`."""
        self.mapping = session.mapping
        if self.mapping:
            save_mapping(self.session_id, self.mapping)


def default_allowed_dirs() -> list[Path]:
    """Folders index_document may read: $MCP_RAG_ALLOWED_DIRS (os.pathsep-
    separated), else the folder the server was started in."""
    raw = os.environ.get(ALLOWED_DIRS_ENV)
    dirs = raw.split(os.pathsep) if raw else [os.getcwd()]
    return [Path(d).expanduser().resolve() for d in dirs if d]


def check_path(path: str, allowed_dirs: list[Path]) -> Path:
    """The resolved PDF path, or ValueError if it's outside the allowed
    folders or not a PDF. Stops an agent (or a prompt injection in some
    document) from indexing arbitrary files on the machine."""
    resolved = Path(path).expanduser().resolve()
    if not any(resolved.is_relative_to(d) for d in allowed_dirs):
        raise ValueError(
            f"{path} is outside the allowed folders ({', '.join(map(str, allowed_dirs))}). "
            f"Set {ALLOWED_DIRS_ENV} to allow more."
        )
    if resolved.suffix.lower() != ".pdf":
        raise ValueError(f"{path} is not a .pdf file.")
    if not resolved.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    return resolved


@contextmanager
def opened(state: ServerState, hybrid: bool = True):
    """The index for one tool call; "in use by another process" becomes a
    clear tool error instead of a generic one."""
    try:
        with open_store(state.store_path, sparse=state.sparse() if hybrid else None) as store:
            yield store
    except IndexBusyError as err:
        raise ToolError(str(err)) from None


def build_server(state: ServerState) -> MCPServer:
    """The MCP server with its four tools.

    Errors meant for the agent are raised as ToolError. Any other
    exception reaches the agent only as a generic "Error executing tool"
    (the SDK keeps its text on the server), which also stops a crash
    message from carrying unmasked document text to the LLM.
    """
    server = MCPServer("mcp-rag", instructions=INSTRUCTIONS)
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=read_only)
    def search_documents(question: str, k: int = 5, keep: list[str] | None = None) -> SearchResult:
        """Search the user's indexed documents; returns the k best passages
        (masked) with file name and page. `keep`: values the user said are
        fine to show unmasked (e.g. an author's name)."""
        if not 1 <= k <= 20:
            raise ToolError("k must be between 1 and 20")
        if not state.store_path.exists():
            raise ToolError("No documents are indexed yet. Use index_document first.")
        start = time.perf_counter()
        session = state.masking(keep or [])
        real_question = session.restore(question)  # "<PERSON_1>" from earlier results → the real name, locally
        with opened(state) as store:
            hits = search_index(store, state.model(), real_question, k, reranker=state.reranker())
        passages = [
            Passage(
                rank=i,
                source=session.mask_name(h.node.metadata.get("source", "?")),
                page=h.node.metadata.get("page", 0),
                score=round(float(h.score), 4),
                text=session.mask(h.node.get_content()),
            )
            for i, h in enumerate(hits, start=1)
        ]
        result = SearchResult(question_as_sent=session.mask(real_question), passages=passages)
        state.remember(session)
        log.info("search_documents: k=%d, %d passages, %.0f ms", k, len(passages), (time.perf_counter() - start) * 1000)
        return result

    @server.tool(annotations=read_only)
    def ask_documents(question: str, k: int = 5, keep: list[str] | None = None) -> AnswerResult:
        """Answer a question from the user's documents with a LOCAL language
        model: it reads the real passages on this machine, and only its short
        answer (masked) and [n] citations (file, page) come back. Slower than
        search_documents (seconds, first call loads the model); use
        search_documents when you need the passages themselves."""
        if not 1 <= k <= 10:
            raise ToolError("k must be between 1 and 10")
        if not state.store_path.exists():
            raise ToolError("No documents are indexed yet. Use index_document first.")
        from mcp_rag.generation.answer import answer_question

        start = time.perf_counter()
        session = state.masking(keep or [])
        real_question = session.restore(question)
        with opened(state) as store:
            hits = search_index(store, state.model(), real_question, k, reranker=state.reranker())
        try:
            llm = state.llm()
        except (OSError, ValueError) as err:  # model missing / remote URL refused: say how to fix it
            raise ToolError(f"The local answer model is not available: {err}") from None
        answer = answer_question(real_question, hits, llm)
        result = AnswerResult(
            question_as_sent=session.mask(real_question),
            answer=session.mask(answer.text),
            citations=[
                CitationInfo(number=c.number, source=session.mask_name(c.source), page=c.page) for c in answer.citations
            ],
            model=llm.name,
        )
        state.remember(session)
        log.info("ask_documents: k=%d, %d citations, %.0f ms", k, len(result.citations), (time.perf_counter() - start) * 1000)
        return result

    @server.tool(annotations=read_only)
    def list_documents() -> DocumentList:
        """All indexed files with their number of chunks and pages."""
        return DocumentList(documents=[shown for _, shown in indexed_documents()])

    def indexed_documents() -> list[tuple[str, DocumentInfo]]:
        """(real file name, info as the agent sees it: personal data in the name masked)."""
        if not state.store_path.exists():
            return []
        with opened(state, hybrid=False) as store:
            sources = list_sources(store)
        session = state.masking([])
        docs = [(d["source"], DocumentInfo(**{**d, "source": session.mask_name(d["source"])})) for d in sources]
        state.remember(session)
        return docs

    @server.tool(annotations=read_only)
    def get_document_metadata(source: str) -> DocumentInfo:
        """Chunk count and pages of one indexed file (name as in list_documents)."""
        for real, shown in indexed_documents():
            if source in (shown.source, real):
                return shown
        raise ToolError(f"{source} is not indexed. See list_documents.")

    def confirm_replace(path: str, overwrite: bool, ctx: Context) -> Any:
        """Ask the user (MCP elicitation) before replacing an indexed file,
        when the client supports it. A yes/no is safe to ask this way; secret
        terms never are (an agent client may answer forms itself)."""
        name = Path(path).name
        try:
            if overwrite or not already_indexed(state.store_path, [path]):
                return "go"
            # Identical content needs no question: index_files will skip it.
            if Path(path).is_file() and unchanged_files(state.store_path, [path]):
                return "go"
        except IndexBusyError:
            return "go"  # index_document reports the busy index clearly
        caps = ctx.client_capabilities
        if caps is None or caps.elicitation is None:
            return "not_asked"
        return Elicit(f"{name} is already indexed. Replace it with the new version?", ReplaceConfirmation)

    @server.tool(annotations=ToolAnnotations(destructive_hint=True, open_world_hint=False))
    def index_document(
        path: str,
        overwrite: bool = False,
        decision: Annotated[Any, Resolve(confirm_replace)] = None,
    ) -> IndexResult:
        """Index a PDF so it can be searched. If a file with the same name is
        already indexed, the user is asked (or pass overwrite=true after they agree)."""
        try:
            pdf = check_path(path, state.allowed_dirs)
        except (ValueError, FileNotFoundError) as err:
            raise ToolError(str(err)) from err
        if isinstance(decision, BaseModel):
            decision = "go" if getattr(decision, "replace", False) else "declined"
        if decision == "declined":
            return IndexResult(status="declined", file=pdf.name, message="The user chose not to replace it.")
        if decision == "not_asked":
            return IndexResult(
                status="already_indexed",
                file=pdf.name,
                message=f"{pdf.name} is already indexed. Ask the user, then call again with overwrite=true.",
            )
        try:
            report = index_files([pdf], state.store_path, state.model, overwrite=True)
        except IndexBusyError as err:
            raise ToolError(str(err)) from None
        if report.failed:
            raise ToolError(report.failed[pdf.name])
        if report.unchanged:
            return IndexResult(status="unchanged", file=pdf.name, message=f"{pdf.name} is already indexed with the same content.")
        low = report.low_text.get(pdf.name, [])
        if not report.indexed:
            return IndexResult(
                status="no_text", file=pdf.name, message="No extractable text (scanned PDF?).", low_text_pages=low
            )
        status = "replaced" if report.replaced else "indexed"
        read = report.ocr.get(pdf.name, [])
        message = f"{status} {pdf.name}"
        message += f"; read {len(read)} scanned page(s) with OCR" if read else ""
        message += f"; {low_text_note(low)}" if low else ""
        return IndexResult(
            status=status,
            file=pdf.name,
            message=message,
            chunks_written=report.written,
            low_text_pages=low,
            ocr_pages=read,
            figures_described=report.figures.get(pdf.name, 0),
        )

    return server
