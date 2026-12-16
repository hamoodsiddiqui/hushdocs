"""Review what will be masked before anything is sent (v0.3).

In a terminal the user sees every hidden value with a number and can:
- type numbers (e.g. "2 3") to send those values as they are (unmask),
- type "+Acme Corp" to mask one more term,
- press Enter to accept.

Without a terminal (scripts, agents) nothing is asked and everything
stays masked: the safe default is to mask what nobody decided on.
"""

import sys
from collections.abc import Callable

from mcp_rag.privacy.masking import Mapping


def review(
    mapping: Mapping, ask: Callable[[str], str] | None = None, interactive: bool | None = None
) -> tuple[list[str], list[str]]:
    """Ask once; return (values to keep unmasked, extra terms to mask).

    Unknown numbers are ignored with a note, so a typo can't unmask the
    wrong value.
    """
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive or not mapping:
        return [], []

    ask = ask or input  # looked up now, so tests (and readline) can swap it
    items = list(mapping.items())
    print("Masked values (numbers to send as-is, +TERM to mask more, Enter to accept):")
    for i, (placeholder, value) in enumerate(items, start=1):
        print(f"  {i}. {placeholder}  {value!r}")
    answer = ask("> ").strip()

    keep, add = [], []
    for part in _parts(answer):
        if part.startswith("+"):
            if part[1:].strip():
                add.append(part[1:].strip())
        elif part.isdigit() and 1 <= int(part) <= len(items):
            keep.append(items[int(part) - 1][1])
        else:
            print(f"  ignored {part!r} (not a listed number)")
    return keep, add


def _parts(answer: str) -> list[str]:
    """Split "2 3 +Acme Corp" into ["2", "3", "+Acme Corp"]: a + term runs to the next +."""
    if "+" not in answer:
        return answer.replace(",", " ").split()
    head, *terms = answer.split("+")
    return head.replace(",", " ").split() + ["+" + t.strip() for t in terms]
