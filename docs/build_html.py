#!/usr/bin/env python3
"""Build the single-file HTML edition of ``docs/USER_GUIDE.md``.

The HTML is one self-contained file (inline CSS + JS, no network requests):

    python docs/build_html.py            # writes docs/USER_GUIDE.html
    python docs/build_html.py --pdf      # also writes docs/USER_GUIDE.pdf

The PDF is optional and needs WeasyPrint (``pip install weasyprint``); the
HTML alone needs nothing.

What the build adds on top of the Markdown:

* a fixed sidebar table of contents (h2/h3 level) with active-section
  highlighting while you scroll, and a drawer toggle on narrow screens;
* pandoc syntax highlighting for the Python/bash examples;
* a copy button on every code block;
* the guide's ``\u00a78.6`` cross-references turned into in-page links;
* print styles so the page can go to PDF.

Requires pandoc >= 3.0 on PATH (developers only -- the committed
``USER_GUIDE.html`` is the build product, so readers never need pandoc).
"""

from __future__ import annotations

import html
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SOURCE = ROOT / "USER_GUIDE.md"
TARGET = ROOT / "USER_GUIDE.html"

TITLE = "Transient Thermal Analysis Toolkit (tat) -- User Guide and API Reference"


CSS = r"""
:root {
  --bg: #ffffff;
  --bg-soft: #f7f8fa;
  --bg-code: #f8f8f8;
  --fg: #1f2328;
  --fg-soft: #57606a;
  --line: #d8dee4;
  --accent: #0b5cad;
  --accent-soft: #e7f1fb;
  --sidebar-w: 300px;
  --radius: 6px;
}
html[data-theme="dark"] {
  --bg: #0f1115;
  --bg-soft: #161a20;
  --bg-code: #14181d;
  --fg: #e6e8eb;
  --fg-soft: #9aa4b2;
  --line: #2a313c;
  --accent: #6cb6ff;
  --accent-soft: #16283c;
}

* { box-sizing: border-box; }

html { scroll-behavior: smooth; scroll-padding-top: 1rem; }

body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
               "Helvetica Neue", Arial, sans-serif;
  font-size: 16px;
  line-height: 1.65;
  -webkit-font-smoothing: antialiased;
}

/* ---------- layout ---------- */

#layout { display: flex; align-items: flex-start; }

#sidebar {
  position: sticky;
  top: 0;
  flex: 0 0 var(--sidebar-w);
  width: var(--sidebar-w);
  height: 100vh;
  overflow-y: auto;
  padding: 1.25rem 1rem 3rem;
  background: var(--bg-soft);
  border-right: 1px solid var(--line);
  font-size: 14px;
}

#sidebar .brand {
  font-size: 15px;
  font-weight: 700;
  letter-spacing: -0.01em;
  margin: 0 0 0.15rem;
}
#sidebar .brand-small {
  color: var(--fg-soft);
  font-size: 12px;
  margin-bottom: 1rem;
}

#sidebar nav#TOC { font-size: 13.5px; }
#sidebar nav#TOC ul { list-style: none; margin: 0; padding-left: 0.85rem; }
#sidebar nav#TOC > ul { padding-left: 0; }
#sidebar nav#TOC li { margin: 0.1rem 0; }
#sidebar nav#TOC a {
  display: block;
  padding: 0.22rem 0.5rem;
  border-radius: 5px;
  color: var(--fg-soft);
  text-decoration: none;
  overflow-wrap: anywhere;
}
#sidebar nav#TOC a:hover { color: var(--accent); background: var(--accent-soft); }
#sidebar nav#TOC a.active {
  color: var(--accent);
  background: var(--accent-soft);
  font-weight: 600;
}

main {
  flex: 1 1 auto;
  min-width: 0;
  max-width: 900px;
  margin: 0 auto;
  padding: 2rem 3rem 6rem;
}

/* ---------- top bar (mobile) ---------- */

#topbar {
  display: none;
  position: sticky;
  top: 0;
  z-index: 30;
  align-items: center;
  gap: 0.75rem;
  padding: 0.6rem 0.9rem;
  background: var(--bg-soft);
  border-bottom: 1px solid var(--line);
}
#topbar button, #theme-toggle {
  font: inherit;
  font-size: 13px;
  color: var(--fg);
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 0.3rem 0.6rem;
  cursor: pointer;
}
#topbar span { font-weight: 700; font-size: 14px; }

/* ---------- hero ---------- */

.hero {
  margin: 0 0 0.5rem;
  padding: 1.1rem 1.3rem 1.15rem;
  border: 1px solid var(--line);
  border-left: 4px solid var(--accent);
  border-radius: var(--radius);
  background: var(--bg-soft);
}
.hero-kicker {
  margin: 0 0 0.15rem;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--accent);
}
.hero h1 { margin: 0 0 0.35rem; font-size: 1.75rem; }
.hero-meta { margin: 0; font-size: 13.5px; color: var(--fg-soft); }

/* ---------- typography ---------- */

h1, h2, h3, h4 { line-height: 1.25; letter-spacing: -0.015em; }
h2 {
  margin: 2.6rem 0 1rem;
  padding-bottom: 0.35rem;
  border-bottom: 1px solid var(--line);
  font-size: 1.55rem;
}
h3 { margin: 1.9rem 0 0.7rem; font-size: 1.2rem; }
h4 { margin: 1.4rem 0 0.5rem; font-size: 1.02rem; }
p { margin: 0.85rem 0; }

a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
a.xref { font-weight: 600; white-space: nowrap; }

hr { border: 0; border-top: 1px solid var(--line); margin: 2.5rem 0; }

code, pre, kbd {
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas,
               "Liberation Mono", monospace;
  font-size: 0.875em;
}
p code, li code, td code, th code, h2 code, h3 code, h4 code {
  background: var(--bg-code);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 0.08em 0.34em;
  overflow-wrap: anywhere;
}

/* ---------- code blocks ---------- */

div.sourceCode {
  position: relative;
  margin: 1rem 0 1.2rem;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: var(--bg-code);
  overflow: hidden;
}
div.sourceCode pre {
  margin: 0;
  padding: 0.85rem 1rem;
  overflow-x: auto;
  background: transparent !important;
  line-height: 1.5;
}
div.sourceCode pre code { white-space: pre; background: none; border: 0; }

pre {
  margin: 1rem 0;
  padding: 0.85rem 1rem;
  background: var(--bg-code);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  overflow-x: auto;
  line-height: 1.5;
}
pre code { white-space: pre; }

/* pandoc adds per-line anchors; hide them but keep text selectable */
div.sourceCode span[id] > a[aria-hidden="true"] { display: none; }

.copy-btn {
  position: absolute;
  top: 0.5rem;
  right: 0.5rem;
  font: inherit;
  font-size: 11.5px;
  padding: 0.15rem 0.45rem;
  color: var(--fg-soft);
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 5px;
  cursor: pointer;
  opacity: 0;
  transition: opacity 0.12s ease;
}
div.sourceCode:hover .copy-btn, .copy-btn:focus-visible { opacity: 1; }
.copy-btn.done { color: #1a7f37; border-color: #1a7f37; }

/* ---------- tables ---------- */

table {
  border-collapse: collapse;
  margin: 1.1rem 0 1.4rem;
  width: 100%;
  font-size: 0.94rem;
  display: block;
  overflow-x: auto;
}
thead th {
  text-align: left;
  background: var(--bg-soft);
  border-bottom: 2px solid var(--line);
  font-weight: 650;
  white-space: nowrap;
}
th, td {
  padding: 0.45rem 0.7rem;
  border-bottom: 1px solid var(--line);
  vertical-align: top;
}
tbody tr:last-child td { border-bottom: 0; }
table code { white-space: nowrap; }

/* ---------- misc ---------- */

ul, ol { padding-left: 1.45rem; }
li { margin: 0.28rem 0; }

blockquote {
  margin: 1rem 0;
  padding: 0.2rem 1rem;
  border-left: 3px solid var(--accent);
  background: var(--bg-soft);
  color: var(--fg-soft);
}

::selection { background: var(--accent-soft); }

#back-to-top {
  position: fixed;
  right: 1.4rem;
  bottom: 1.4rem;
  display: none;
  font: inherit;
  font-size: 13px;
  padding: 0.4rem 0.7rem;
  color: var(--fg);
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  cursor: pointer;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
}
#back-to-top.visible { display: block; }

/* ---------- responsive ---------- */

@media (max-width: 1024px) {
  #layout { display: block; }
  #topbar { display: flex; }
  #sidebar {
    position: fixed;
    z-index: 40;
    top: 0;
    left: 0;
    transform: translateX(-100%);
    transition: transform 0.18s ease;
    box-shadow: 0 0 24px rgba(0, 0, 0, 0.18);
  }
  #sidebar.open { transform: translateX(0); }
  main { padding: 1.4rem 1.2rem 4rem; max-width: none; }
  h2 { font-size: 1.35rem; }
}

/* ---------- print ---------- */

@media print {
  #sidebar, #topbar, #back-to-top, .copy-btn { display: none !important; }
  #layout { display: block; }
  main { max-width: none; padding: 0; }
  body { font-size: 11pt; }
  div.sourceCode { border: 1px solid #ccc; }
  div.sourceCode pre { white-space: pre-wrap; overflow: visible; }
  a { color: #000; text-decoration: underline; }
  h2, h3 { break-after: avoid; }
  table, pre, div.sourceCode { break-inside: avoid; }
  /* long identifiers and paths must wrap instead of running off the page */
  table { display: table; table-layout: fixed; width: 100%; overflow: visible; }
  th, td { overflow-wrap: anywhere; }
  table code, p code, li code { white-space: normal; overflow-wrap: anywhere; }
  @page { margin: 18mm; }
}
"""


JS = r"""
(function () {
  var root = document.documentElement;
  var sidebar = document.getElementById("sidebar");
  var toggle = document.getElementById("menu-toggle");
  var theme = document.getElementById("theme-toggle");
  var backTop = document.getElementById("back-to-top");

  // ---- theme (remembers the choice; defaults to light) ----
  var stored = null;
  try { stored = window.localStorage.getItem("tat-guide-theme"); } catch (e) {}
  if (stored) { root.setAttribute("data-theme", stored); }
  function syncThemeLabel() {
    var dark = root.getAttribute("data-theme") === "dark";
    theme.textContent = dark ? "Light" : "Dark";
  }
  syncThemeLabel();
  theme.addEventListener("click", function () {
    var dark = root.getAttribute("data-theme") === "dark";
    root.setAttribute("data-theme", dark ? "light" : "dark");
    try {
      window.localStorage.setItem(
        "tat-guide-theme", dark ? "light" : "dark"
      );
    } catch (e) {}
    syncThemeLabel();
  });

  // ---- mobile drawer ----
  function closeSidebar() { sidebar.classList.remove("open"); }
  toggle.addEventListener("click", function () {
    sidebar.classList.toggle("open");
  });
  sidebar.addEventListener("click", function (event) {
    if (event.target.tagName === "A") { closeSidebar(); }
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") { closeSidebar(); }
  });

  // ---- copy buttons on code blocks ----
  document.querySelectorAll("div.sourceCode").forEach(function (block) {
    var button = document.createElement("button");
    button.className = "copy-btn";
    button.type = "button";
    button.textContent = "copy";
    button.setAttribute("aria-label", "Copy code to clipboard");
    button.addEventListener("click", function () {
      var code = block.querySelector("pre").innerText;
      function done() {
        button.textContent = "copied";
        button.classList.add("done");
        window.setTimeout(function () {
          button.textContent = "copy";
          button.classList.remove("done");
        }, 1400);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(code).then(done, function () {});
      } else {
        var area = document.createElement("textarea");
        area.value = code;
        document.body.appendChild(area);
        area.select();
        try { document.execCommand("copy"); done(); } catch (e) {}
        document.body.removeChild(area);
      }
    });
    block.appendChild(button);
  });

  // ---- active section in the sidebar ----
  var links = Array.prototype.slice.call(
    sidebar.querySelectorAll('a[href^="#"]')
  );
  var byId = {};
  links.forEach(function (link) {
    byId[decodeURIComponent(link.getAttribute("href").slice(1))] = link;
  });
  var targets = Object.keys(byId)
    .map(function (id) { return document.getElementById(id); })
    .filter(function (node) { return node !== null; });

  function activate(id) {
    links.forEach(function (link) { link.classList.remove("active"); });
    var link = byId[id];
    if (link) {
      link.classList.add("active");
      var box = sidebar.getBoundingClientRect();
      var item = link.getBoundingClientRect();
      if (item.top < box.top + 40 || item.bottom > box.bottom - 40) {
        link.scrollIntoView({ block: "center" });
      }
    }
  }

  if ("IntersectionObserver" in window && targets.length) {
    var visible = new Map();
    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            visible.set(entry.target.id, entry.boundingClientRect.top);
          } else {
            visible.delete(entry.target.id);
          }
        });
        if (!visible.size) { return; }
        var first = Array.from(visible.entries())
          .sort(function (a, b) { return a[1] - b[1]; })[0];
        activate(first[0]);
      },
      { rootMargin: "-10% 0px -70% 0px", threshold: [0, 1] }
    );
    targets.forEach(function (node) { observer.observe(node); });
  }

  // ---- back to top ----
  window.addEventListener("scroll", function () {
    backTop.classList.toggle("visible", window.scrollY > 900);
  });
  backTop.addEventListener("click", function () {
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
})();
"""


TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$pagetitle$</title>
<meta name="description" content="User guide and API reference for the tat transient thermal analysis toolkit.">
<style>
$highlighting-css$
</style>
<style>
__CSS__
</style>
</head>
<body>
<a id="top-of-the-guide"></a>
<div id="topbar">
  <button id="menu-toggle" type="button" aria-label="Toggle contents">Contents</button>
  <span>tat 0.3.0 — User Guide</span>
</div>
<div id="layout">
  <aside id="sidebar">
    <div class="brand">tat — Transient Thermal Analysis</div>
    <div class="brand-small">User guide &amp; API reference · v0.3.0</div>
    <nav id="TOC" role="navigation" aria-label="Table of contents">
      <ul>
$toc$
      </ul>
    </nav>
    <div class="brand-small" style="margin-top:1rem">
      <button id="theme-toggle" type="button">Dark</button>
    </div>
  </aside>
  <main>
__BODY__
  </main>
</div>
<button id="back-to-top" type="button">↑ Top</button>
<script>
__JS__
</script>
</body>
</html>
"""


# pandoc's short token classes -> CSS selectors
_TOKEN_CLASSES = {
    "Alert": ".al",
    "Annotation": ".an",
    "Attribute": ".at",
    "BaseN": ".bn",
    "BuiltIn": ".bu",
    "Char": ".ch",
    "Comment": ".co",
    "CommentVar": ".cv",
    "Constant": ".cn",
    "ControlFlow": ".cf",
    "DataType": ".dt",
    "DecVal": ".dv",
    "Documentation": ".do",
    "Error": ".er",
    "Extension": ".ex",
    "Float": ".fl",
    "Function": ".fu",
    "Import": ".im",
    "Information": ".in",
    "Keyword": ".kw",
    "Normal": ".no",
    "Operator": ".op",
    "Other": ".ot",
    "Preprocessor": ".pp",
    "SpecialChar": ".sc",
    "SpecialString": ".ss",
    "String": ".st",
    "Variable": ".va",
    "VerbatimString": ".vs",
    "Warning": ".wa",
}


SECTION_RE = re.compile(
    r'<section id="([^"]+)" class="level([234])">\s*<h([234])[^>]*>(.*?)</h\3>',
    flags=re.DOTALL,
)


def _pandoc_available() -> bool:
    try:
        subprocess.run(["pandoc", "--version"], capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


def run_pandoc() -> str:
    """Convert the Markdown to a sectioned HTML fragment."""
    result = subprocess.run(
        [
            "pandoc",
            str(SOURCE),
            "-f",
            "markdown+smart",
            "-t",
            "html5",
            "--section-divs",
            "--wrap=none",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)
    return result.stdout


HERO = """<header class="hero">
  <p class="hero-kicker">Transient Thermal Analysis Toolkit</p>
  <h1>User Guide and API Reference</h1>
  <p class="hero-meta">Version 0.3.0 · Python ≥ 3.10 · MIT licence · 58 runnable examples</p>
</header>
"""


def replace_leading_title(fragment: str) -> str:
    """Swap pandoc's level-1 title section for a styled hero header.

    The level-1 section wraps the whole document, so only its opening tag
    is replaced -- the closing ``</section>`` and the ``<p>Version ...``
    line are dropped so the hero and the rest of the body stay balanced.
    """
    fragment = re.sub(
        r'<section id="[^"]*" class="level1">\s*<h1[^>]*>.*?</h1>\s*'
        r"(<p>Version .*?</p>\s*)?",
        HERO,
        fragment,
        count=1,
        flags=re.DOTALL,
    )
    # drop the one closing tag that belonged to the removed level-1 section
    closing = fragment.rfind("</section>")
    if closing != -1:
        fragment = fragment[:closing] + fragment[closing + len("</section>") :]
    return fragment


def _heading_text(raw: str) -> str:
    return re.sub(r"<[^>]+>", "", raw).strip()


def build_toc(fragment: str) -> str:
    """A nested list from the h2/h3 sections of the fragment."""
    entries = []  # (level, section_id, label, has_children)
    raw_sections = list(SECTION_RE.finditer(fragment))

    for index, match in enumerate(raw_sections):
        if index == 0 and match.group(2) == "1":
            continue  # the dropped title block
        section_id, level, heading = match.group(1), match.group(2), match.group(4)
        text = _heading_text(heading)
        if not text:
            continue
        has_child = (
            index + 1 < len(raw_sections)
            and raw_sections[index + 1].group(2) == str(int(level) + 1)
        )
        entries.append((int(level), section_id, text, has_child))

    out: list[str] = []
    depth = 0
    for level, section_id, text, has_child in entries:
        label = html.escape(text)
        if level == 2:
            while depth > 0:
                out.append("</ul>")
                out.append("</li>")
                depth -= 1
            if has_child:
                out.append(f'<li><a href="#{section_id}">{label}</a><ul>')
                depth = 1
            else:
                out.append(f'<li><a href="#{section_id}">{label}</a></li>')
        elif level == 3:
            out.append(f'<li><a href="#{section_id}">{label}</a></li>')
        else:  # level 4 is not shown in the sidebar
            continue

    while depth > 0:
        out.append("</ul>")
        out.append("</li>")
        depth -= 1
    return "\n        ".join(out)


def link_cross_references(fragment: str) -> str:
    """Turn the prose's ``\u00a78.6`` references into in-page links."""
    numbers = {}
    for match in SECTION_RE.finditer(fragment):
        section_id, level, heading = match.group(1), match.group(2), match.group(4)
        if level == "1":
            continue
        text = _heading_text(heading)
        number = re.match(r"(\d+(?:\.\d+)?)", text)
        if number:
            numbers.setdefault(number.group(1), section_id)

    def to_anchor(match: re.Match) -> str:
        target = numbers.get(match.group(1))
        if target is None:
            return match.group(0)
        return f'<a class="xref" href="#{target}">\u00a7{match.group(1)}</a>'

    # protect code blocks, inline code and existing links from the rewrite
    parts = re.split(
        r"(<pre.*?</pre>|<code.*?</code>|<a\b.*?</a>)", fragment, flags=re.DOTALL
    )
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\u00a7(\d+(?:\.\d+)?)", to_anchor, parts[i])
    return "".join(parts)


def highlight_css(style: str = "tango") -> str:
    """The syntax-highlighting stylesheet for the chosen pandoc style."""
    result = subprocess.run(
        ["pandoc", "--print-highlight-style", style],
        capture_output=True,
        text=True,
        check=True,
    )
    tokens = json.loads(result.stdout)
    lines = [
        "pre > code.sourceCode { white-space: pre; position: relative; }",
        "pre > code.sourceCode > span { display: inline-block; line-height: 1.25; }",
        "pre > code.sourceCode > span:empty { height: 1.2em; }",
    ]
    if tokens.get("background-color"):
        lines.append(
            f"div.sourceCode {{ background-color: {tokens['background-color']}; }}"
        )
    if tokens.get("text-color"):
        lines.append(f"pre > code.sourceCode {{ color: {tokens['text-color']}; }}")
    if tokens.get("line-number-color"):
        lines.append(
            f"pre > code.sourceCode > span {{ color: {tokens['line-number-color']}; }}"
        )

    for name, spec in tokens.get("text-styles", {}).items():
        selector = _TOKEN_CLASSES.get(name)
        if not selector:
            continue
        props = []
        if spec.get("text-color"):
            props.append(f"color: {spec['text-color']}")
        if spec.get("background-color"):
            props.append(f"background-color: {spec['background-color']}")
        if spec.get("bold"):
            props.append("font-weight: bold")
        if spec.get("italic"):
            props.append("font-style: italic")
        if spec.get("underline"):
            props.append("text-decoration: underline")
        if props:
            lines.append(f"{selector} {{ {'; '.join(props)}; }}")
    return "\n".join(lines)


def build_pdf() -> int:
    """Render the HTML edition to a print PDF; needs WeasyPrint."""
    try:
        from weasyprint import HTML
    except ImportError:
        print(
            "PDF export needs WeasyPrint (pip install weasyprint); skipped.",
            file=sys.stderr,
        )
        return 1
    target = TARGET.with_suffix(".pdf")
    HTML(str(TARGET)).write_pdf(str(target))
    size_kb = target.stat().st_size / 1024
    print(f"wrote {target.name}  ({size_kb:.0f} KiB)")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not SOURCE.exists():
        print(f"missing source: {SOURCE}", file=sys.stderr)
        return 1
    if not _pandoc_available():
        print(
            "pandoc was not found on PATH. Install pandoc >= 3.0 to rebuild "
            "the HTML edition (the committed USER_GUIDE.html is the product, "
            "so readers do not need it).",
            file=sys.stderr,
        )
        return 1

    fragment = replace_leading_title(run_pandoc())
    toc_html = build_toc(fragment)
    fragment = link_cross_references(fragment)

    page = (
        TEMPLATE.replace("__CSS__", CSS)
        .replace("__JS__", JS)
        .replace("__BODY__", fragment)
        .replace("$toc$", toc_html)
        .replace("$pagetitle$", html.escape(TITLE))
        .replace("$highlighting-css$", highlight_css())
    )

    TARGET.write_text(page, encoding="utf-8")
    size_kb = TARGET.stat().st_size / 1024
    print(f"wrote {TARGET.name}  ({size_kb:.0f} KiB)")

    if "--pdf" in argv:
        build_pdf()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
