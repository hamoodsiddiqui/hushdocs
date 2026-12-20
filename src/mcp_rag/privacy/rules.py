"""The user's own masking rules, from a local TOML file (v0.3).

Always-mask rules are secrets themselves ("Acme Corp" is the thing to
hide), so they live only in this file on the user's machine, never in a
prompt or an MCP tool call (see docs/privacy.md, "Where your rules live").

    # ~/.config/mcp-rag/mask.toml   (or the file named by MCP_RAG_MASK_CONFIG)
    mask_terms = ["Acme Corp", "Project Falcon"]
    keep_terms = ["Chris Voss"]          # never masked (false positives)
    use_default_fields = true            # Address:, Date of birth:, Last name:, Phone:, ...
    detector = "auto"                    # presidio+gliner if installed, else presidio; "none" = only these rules
    mask_kinds = ["PERSON", "EMAIL_ADDRESS"]   # optional: only these detector kinds are masked
    people = ["Jane Doe"]                # optional: only these people's names are masked

    [patterns]                           # NAME = regex  ->  <NAME_1>
    EMPLOYEE_ID = 'EMP-\\d{6}'

    [fields]                             # label = kind, added to the defaults
    "Passport no" = "PASSPORT"
"""

import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

from mcp_rag.privacy.gliner_detector import LABELS as GLINER_LABELS
from mcp_rag.privacy.masking import DEFAULT_FIELDS, DETECTORS, field_spans, name_parts, pattern_spans
from mcp_rag.privacy.pii import DEFAULT_ENTITIES

ENV_VAR = "MCP_RAG_MASK_CONFIG"
DEFAULT_PATH = Path("~/.config/mcp-rag/mask.toml")

_KEYS = {"mask_terms", "keep_terms", "use_default_fields", "patterns", "fields", "detector", "mask_kinds", "people"}

# Every kind a detector can report (Presidio's and GLiNER's names).
KNOWN_KINDS = frozenset(DEFAULT_ENTITIES) | frozenset(GLINER_LABELS.values())
# A kind in mask_kinds also covers the detectors' narrower names for the
# same thing: Presidio says STREET_ADDRESS where GLiNER says ADDRESS.
KIND_GROUPS = {
    "ADDRESS": {"STREET_ADDRESS"},
    "ID": {"US_SSN", "US_PASSPORT", "US_ITIN", "UK_NHS"},
    "ACCOUNT_NUMBER": {"US_BANK_NUMBER"},
}


@dataclass(frozen=True)
class MaskRules:
    """Everything `mask()` needs besides the text. Empty = built-in only."""

    terms: tuple[str, ...] = ()
    never: tuple[str, ...] = ()
    patterns: dict[str, str] = field(default_factory=dict)
    fields: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_FIELDS))
    detector: str = "auto"
    kinds: frozenset[str] | None = None  # detector kinds to mask; None = all
    people: tuple[str, ...] = ()  # whose names to mask; empty = everyone's

    def with_extras(self, mask: list[str] = (), keep: list[str] = ()) -> "MaskRules":
        """A copy with per-question extras (CLI --mask / --keep, MCP keep)."""
        return replace(self, terms=self.terms + tuple(mask), never=self.never + tuple(keep))

    def as_kwargs(self) -> dict:
        """Keyword arguments for `mask(text, mapping, **rules.as_kwargs())`."""
        return {
            "terms": list(self.terms),
            "never": list(self.never),
            "patterns": dict(self.patterns),
            "fields": dict(self.fields),
            "detector": self.detector,
            "kinds": None if self.kinds is None else sorted(self.kinds),
            "people": list(self.people),
        }

    def narrowing_warning(self) -> str | None:
        """A warning when these rules turn off some PII detection, else None.

        Masking less is allowed (it's the user's data), but it should never
        be silent: the CLI prints this and the MCP server logs it.
        """
        warnings = []
        if self.detector == "none":
            warnings.append(
                'Masking: no PII detector (detector = "none"); only your own terms, patterns and fields are masked.'
            )
        elif self.kinds is not None:
            warnings.append(
                f"Masking: only these detected kinds are masked: {', '.join(sorted(self.kinds))}. "
                "Other personal data is sent as is."
            )
        if self.people:  # a count, not the names: this text ends up in logs
            warnings.append(
                f"Masking: only the names of the {len(self.people)} chosen people (`people`) are masked. "
                "Other people's names are sent as is."
            )
        return "\n".join(warnings) or None


def config_path(path: str | Path | None = None) -> Path:
    """The rules file: `path` if given, else $MCP_RAG_MASK_CONFIG, else the default."""
    chosen = path or os.environ.get(ENV_VAR) or DEFAULT_PATH
    return Path(chosen).expanduser()


def load_rules(path: str | Path | None = None) -> MaskRules:
    """Read and check the rules file.

    - No file at the *default* location: built-in rules only (most users
      have none). A file you named explicitly (argument or env var) must
      exist: a typo in the path must not silently mask less.
    - Unknown keys, wrong types, bad pattern names, broken regexes and bad
      field kinds raise ValueError naming the file, for the same reason.
    """
    explicit = path is not None or bool(os.environ.get(ENV_VAR))
    file = config_path(path)
    if not file.is_file():
        if explicit:
            raise FileNotFoundError(f"Mask config not found: {file}")
        return MaskRules()

    try:
        data = tomllib.loads(file.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise ValueError(f"{file}: not valid TOML: {err}") from err

    unknown = set(data) - _KEYS
    if unknown:
        raise ValueError(f"{file}: unknown setting(s) {sorted(unknown)}; allowed: {sorted(_KEYS)}")

    terms = _string_list(data, "mask_terms", file)
    never = _string_list(data, "keep_terms", file)
    patterns = _string_table(data, "patterns", file)
    extra_fields = _string_table(data, "fields", file)
    use_defaults = data.get("use_default_fields", True)
    if not isinstance(use_defaults, bool):
        raise ValueError(f"{file}: use_default_fields must be true or false")

    detector = data.get("detector", "auto")
    if detector not in DETECTORS:
        raise ValueError(f"{file}: detector must be one of {', '.join(DETECTORS)}")

    kinds = _kinds(data, file)
    people = _string_list(data, "people", file)
    if bad := [p for p in people if not name_parts([p])]:
        raise ValueError(f"{file}: people needs names written with capitals, e.g. \"Jane Doe\"; got {bad}")

    fields = {**(DEFAULT_FIELDS if use_defaults else {}), **extra_fields}
    try:
        pattern_spans("", patterns)  # validates names and regexes
        field_spans("", fields)  # validates kinds
    except ValueError as err:
        raise ValueError(f"{file}: {err}") from err
    return MaskRules(tuple(terms), tuple(never), patterns, fields, detector, kinds, tuple(people))


def _kinds(data: dict, file: Path) -> frozenset[str] | None:
    """mask_kinds, checked and widened by KIND_GROUPS; None when not set.

    An unknown kind is an error, not ignored: a typo in this list would
    otherwise silently stop masking the kind that was meant.
    """
    if "mask_kinds" not in data:
        return None
    wanted = _string_list(data, "mask_kinds", file)
    unknown = sorted(set(wanted) - KNOWN_KINDS)
    if unknown:
        raise ValueError(f"{file}: unknown mask_kinds {unknown}; known kinds: {', '.join(sorted(KNOWN_KINDS))}")
    return frozenset(wanted).union(*(KIND_GROUPS.get(k, set()) for k in wanted))


def _string_list(data: dict, key: str, file: Path) -> list[str]:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f'{file}: {key} must be a list of strings, e.g. {key} = ["Acme Corp"]')
    return value


def _string_table(data: dict, key: str, file: Path) -> dict[str, str]:
    value = data.get(key, {})
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        raise ValueError(f"{file}: [{key}] must map names to strings")
    return value
