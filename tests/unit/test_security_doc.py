"""docs/security.md names the test behind each control: those must exist."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_every_test_named_in_the_security_review_exists():
    doc = (ROOT / "docs" / "security.md").read_text(encoding="utf-8")
    tests = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
    files = {p.name for p in (ROOT / "tests").rglob("test_*.py")}

    names = set(re.findall(r"`(test_\w+?)(\*?)`", doc))
    assert names, "the review should cite tests"
    for name, wildcard in names:
        if name.endswith(".py") or (name + ".py") in files:
            continue
        pattern = rf"def {name}\w*\(" if wildcard else rf"def {name}\("
        assert re.search(pattern, tests), f"docs/security.md cites {name}{wildcard}, which no test defines"
    for file in re.findall(r"`(test_\w+\.py)`", doc):
        assert file in files, f"docs/security.md cites {file}, which doesn't exist"
