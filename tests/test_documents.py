"""The documents point only at files that exist."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The archived READMEs keep the two original projects' paths, which are gone on purpose.
ARCHIVED = {"original-project-readmes.md"}
DOCUMENTS = [
    ROOT / "README.md",
    *sorted((ROOT / "paper").rglob("*.md")),
    *(path for path in sorted((ROOT / "doc").glob("*.md")) if path.name not in ARCHIVED),
]
LINK = re.compile(r"\]\(([^)\s]+)\)")
HEADING = re.compile(r"^#+ (.+)$", re.MULTILINE)


def anchor(heading: str) -> str:
    """GitHub's anchor of a heading."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda path: path.name)
def test_every_relative_link_resolves(document):
    broken = []
    for target in LINK.findall(document.read_text(encoding="utf-8")):
        if "://" in target:
            continue
        name, _, fragment = target.partition("#")
        linked = (document.parent / name).resolve() if name else document
        if not linked.exists():
            broken.append(target)
        elif fragment:
            headings = HEADING.findall(linked.read_text(encoding="utf-8"))
            if fragment not in map(anchor, headings):
                broken.append(target)
    assert not broken
