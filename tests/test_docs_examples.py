"""Execute every Python example in ``docs/USER_GUIDE.md``.

The guide is a progressive walkthrough: later snippets reuse objects built by
earlier ones (the 40-cell slab, the 2-D plate, the nonlinear problem).  The
test therefore runs the fenced ``python`` blocks in document order inside one
shared namespace, exactly the way a reader would work through the page.

A block that is *meant* to raise is written in the guide as a real snippet
inside ``try/except`` (the theta stability guard, the callable-in-steady
error), so nothing has to be skipped.  If a block is not runnable in this
order the test fails loudly rather than hiding it.
"""

from __future__ import annotations

import pathlib
import re

GUIDE = pathlib.Path(__file__).resolve().parents[1] / "docs" / "USER_GUIDE.md"

_BLOCK = re.compile(r"```python\r?\n(.*?)```", re.DOTALL)


def _python_blocks():
    return _BLOCK.findall(GUIDE.read_text(encoding="utf-8"))


def test_guide_has_runnable_examples():
    assert len(_python_blocks()) >= 20


def test_every_guide_example_executes_in_document_order():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blocks = _python_blocks()
    namespace = {"__name__": "__main__", "__doc__": None}

    for index, source in enumerate(blocks):
        exec(compile(source, f"{GUIDE.name}:block-{index}", "exec"), namespace)

    assert namespace.get("result") is not None
    assert namespace.get("T_steady") is not None
    plt.close("all")
