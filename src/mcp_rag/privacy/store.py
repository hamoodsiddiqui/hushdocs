"""Keep MCP session mappings in private local files (v0.4).

The MCP server masks results for a cloud LLM, but the user later wants
the real names back in the agent's answer. The server can't restore
inside the chat (that would send the names to the LLM), so it saves the
session's mapping locally, and `python -m mcp_rag restore` puts the names
back on the user's own machine.

- One JSON file per server session in ~/.local/state/mcp-rag/sessions/
  (or $MCP_RAG_STATE_DIR/sessions/).
- Folder 0700 and files 0600: only your user can read them.
- Written atomically (temp file + rename): a crash never leaves half a file.
- Expired after 24 hours (TTL) and deleted on the next save or load.
- `forget` deletes one session or all of them.
"""

import json
import os
import secrets
import time
from pathlib import Path

from mcp_rag.privacy.masking import Mapping

ENV_VAR = "MCP_RAG_STATE_DIR"
TTL_SECONDS = 24 * 60 * 60


def sessions_dir() -> Path:
    base = os.environ.get(ENV_VAR) or Path("~/.local/state/mcp-rag").expanduser()
    return Path(base) / "sessions"


def new_session_id() -> str:
    """Sortable by time, unguessable: "20261216-153012-9f2c4a1b"."""
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(4)


def save_mapping(session_id: str, mapping: Mapping, now: float | None = None) -> Path:
    """Write the session's mapping (owner-only), replacing the old file."""
    now = time.time() if now is None else now
    folder = sessions_dir()
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    purge_expired(now)

    path = folder / f"{session_id}.json"
    created = _read(path).get("created", now) if path.exists() else now
    data = {"session": session_id, "created": created, "updated": now, "mapping": mapping}
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)
    return path


def load_mapping(session_id: str | None = None, now: float | None = None) -> tuple[str, Mapping]:
    """(session id, mapping) of `session_id`, or of the newest live session.

    Raises LookupError when there is none (never guesses an old one).
    """
    now = time.time() if now is None else now
    purge_expired(now)
    folder = sessions_dir()
    if session_id is None:
        files = sorted(folder.glob("*.json")) if folder.exists() else []
        if not files:
            raise LookupError("No saved MCP session (none yet, or all expired after 24 hours).")
        path = max(files, key=lambda p: _read(p).get("updated", 0))
    else:
        path = folder / f"{Path(session_id).name}.json"  # .name: no path tricks
        if not path.exists():
            raise LookupError(f"No saved session {session_id!r} (expired or forgotten?).")
    data = _read(path)
    return data["session"], data["mapping"]


def purge_expired(now: float | None = None, ttl: float = TTL_SECONDS) -> int:
    """Delete sessions not updated within `ttl` seconds; return how many."""
    now = time.time() if now is None else now
    folder = sessions_dir()
    removed = 0
    for path in folder.glob("*.json") if folder.exists() else []:
        data = _read(path)
        if not data or now - data.get("updated", 0) > ttl:  # broken files go too
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def forget(session_id: str | None = None) -> int:
    """Delete one session's file, or all of them; return how many."""
    folder = sessions_dir()
    if not folder.exists():
        return 0
    files = [folder / f"{Path(session_id).name}.json"] if session_id else list(folder.glob("*.json"))
    removed = 0
    for path in files:
        if path.exists():
            path.unlink()
            removed += 1
    return removed


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}  # unreadable or half-written: treated as expired
