"""Checks on the committed HTML edition of the user guide.

The HTML is a build product (``python docs/build_html.py``), but it is
committed so readers never need pandoc.  These tests validate the *file*:
self-contained, internally consistent, complete, and in step with the
Markdown.  They run without pandoc; rebuilding is only exercised when
pandoc is on PATH.
"""

from __future__ import annotations

import collections
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
GUIDE_MD = ROOT / "docs" / "USER_GUIDE.md"
GUIDE_HTML = ROOT / "docs" / "USER_GUIDE.html"
BUILD_SCRIPT = ROOT / "docs" / "build_html.py"


def _html() -> str:
    assert GUIDE_HTML.exists(), "docs/USER_GUIDE.html is missing"
    return GUIDE_HTML.read_text(encoding="utf-8")


def _normalize_heading(text: str) -> str:
    """Drop Markdown emphasis/code markers so both sides compare equal."""
    return re.sub(r"[`*]", "", text).strip()


def _block_text(raw: str) -> str:
    """Visible text of a highlighted code block (tags removed, entities kept)."""
    text = re.sub(r"<[^>]+>", "", raw)
    return text.replace("&quot;", '"').replace("&amp;", "&")


def _signature_line(block: str) -> str:
    """The first meaningful line of a code block, whitespace-normalised."""
    for line in block.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return ""


def test_html_edition_exists_and_is_self_contained():
    html = _html()
    assert html.startswith("<!DOCTYPE html>")
    assert '<html lang="en"' in html
    assert "<title>" in html
    # no external assets: the page must open from the file system offline
    assert not re.search(r'(?:src|href)="https?://', html)
    assert "<link" not in html
    # inline stylesheet and script are present
    assert html.count("<style>") >= 2
    assert "<script>" in html and "IntersectionObserver" in html
    # the interactive affordances the build script adds
    assert 'id="sidebar"' in html and 'id="TOC"' in html
    assert "copy-btn" in html


def test_html_has_the_sidebar_toc_for_every_section():
    html = _html()
    toc = html[html.index('<nav id="TOC"') : html.index("</nav>", html.index('<nav id="TOC"'))]
    entries = re.findall(r'<a href="#([^"]+)">([^<]+)</a>', toc)
    assert len(entries) >= 100, f"only {len(entries)} TOC entries"

    headings = re.findall(r"<h[23][^>]*>(.*?)</h[23]>", html, flags=re.DOTALL)
    labels = {re.sub(r"<[^>]+>", "", h).strip() for h in headings}
    for _, label in entries:
        assert label in labels, f"TOC entry not backed by a heading: {label!r}"


def test_every_anchor_has_a_target_and_ids_are_unique():
    html = _html()
    ids = re.findall(r'\bid="([^"]+)"', html)
    duplicates = [k for k, v in collections.Counter(ids).items() if v > 1]
    assert not duplicates, f"duplicate ids: {duplicates[:5]}"

    id_set = set(ids)
    hrefs = set(re.findall(r'href="#([^"]+)"', html))
    missing = sorted(h for h in hrefs if h not in id_set)
    assert not missing, f"links without a target: {missing[:5]}"


def test_html_sections_are_balanced_and_cover_the_markdown():
    html = _html()
    assert html.count("<section") == html.count("</section>")

    md = GUIDE_MD.read_text(encoding="utf-8")
    md_headings = [_normalize_heading(t) for t in re.findall(
        r"^#{2,3} (.+)$", md, flags=re.MULTILINE
    )]
    html_labels = {
        _normalize_heading(re.sub(r"<[^>]+>", "", h))
        for h in re.findall(r"<h[23][^>]*>(.*?)</h[23]>", html, flags=re.DOTALL)
    }
    for heading in md_headings:
        assert heading in html_labels, f"missing from HTML: {heading!r}"


def test_html_contains_every_code_block_from_the_markdown():
    html = _html()
    md = GUIDE_MD.read_text(encoding="utf-8")
    md_blocks = re.findall(r"```python\n(.*?)```", md, flags=re.DOTALL)
    assert len(md_blocks) >= 50

    # pandoc wraps every line in spans, so compare the concatenated text
    rendered = "\n".join(
        _block_text(block) for block in re.findall(
            r'<div class="sourceCode"[^>]*>.*?<pre[^>]*>(.*?)</pre>',
            html,
            flags=re.DOTALL,
        )
    )

    for block in md_blocks:
        signature = _signature_line(block)
        assert signature in rendered, f"code block missing: {signature!r}"


def test_cross_references_are_linked():
    html = _html()
    assert '<a class="xref" href="#' in html
    assert html.count('class="xref"') >= 30


def test_pdf_edition_is_present_and_readable_when_committed():
    pdf = ROOT / "docs" / "USER_GUIDE.pdf"
    if not pdf.exists():
        pytest.skip("docs/USER_GUIDE.pdf is not committed")
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF-")
    assert len(data) > 100_000


@pytest.mark.skipif(
    shutil.which("pandoc") is None, reason="pandoc is not installed"
)
def test_the_committed_html_is_in_step_with_the_markdown():
    before = GUIDE_HTML.read_bytes()
    subprocess.run(
        ["python", str(BUILD_SCRIPT)],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    assert GUIDE_HTML.read_bytes() == before, (
        "docs/USER_GUIDE.html is stale: run python docs/build_html.py"
    )
