# Contributing to the Transient Thermal Analysis Toolkit (`tat`)

Bug reports and small, well-tested fixes are welcome. The toolkit is a
research code base: correctness evidence (a failing test or a runnable
reproduction) matters more than the size of a change.

## Development setup

Runtime dependencies are only NumPy and SciPy. The supported way to
work in the repository is [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AHE5007/transient-thermal-toolkit.git
cd transient-thermal-toolkit
uv sync --extra visualization --extra amg
uv run pytest -q        # full suite (671+ tests, a few minutes)
uv run ruff check src tests examples
```

Without `uv`, the equivalent is `pip install -e ".[visualization]" pytest ruff`
(plus `pyamg` for the optional AMG tests, which skip cleanly without it).

## Before opening a pull request

1. **Reproduce first.** For a bug fix, add a regression test that fails
   on the current code and passes with the fix — most fixes in this
   repository's history arrived with exactly that test.
2. **Run the relevant tests**, then the full suite if the change touches
   assembly, solvers, or the drivers (`src/tat/drivers.py`,
   `nonlinear.py`, `adaptive.py`). The suite intentionally includes slow
   convergence tests; please do not add heavy tests without checking
   that the total runtime stays reasonable.
3. **Lint** with `ruff check src tests examples` (this is what CI runs).
4. **Verification claims need evidence.** If a change affects numerical
   results, regenerate the affected `examples/` output and update
   `VERIFICATION.md`. Numbers quoted in documentation should come from
   runs of the current code, not from memory.
5. Keep the core dependency footprint at NumPy/SciPy. Optional
   capabilities go behind extras (`visualization`, `amg`) and must
   degrade to a clear error or a skipped test when absent.

## Documentation

- `docs/USER_GUIDE.md` is the user guide and API reference; the HTML
  edition is generated with `python docs/build_html.py` (needs Pandoc).
  Guide code blocks are executed by the test suite, so they must run.
- `VERIFICATION.md` records the verification evidence (manufactured
  solutions, benchmarks, experimental validations) section by section.
- Historical reviews live in `REVIEW.md` (code review at v0.3.0, kept
  for the record) and `docs/JOURNAL_REVIEW.md` (journal-fit assessment,
  the current publication-planning document).

## Releases and DOIs

Version numbers live in `pyproject.toml`, `src/tat/__init__.py`,
`CITATION.cff`, the README citation block, and the user-guide header;
they must move together. Releases are published from GitHub tags
(`vX.Y.Z`) and archived on Zenodo via the repository webhook — see
"Archiving releases on Zenodo" in `README.md`. Please leave the
tag/publish/Zenodo-doi steps to the maintainer unless asked.

## Reporting bugs

Use the bug-report issue template. A reproducible script, the toolkit
version (`tat.__version__`), and NumPy/SciPy versions are the most
useful things you can include; a mesh/property/boundary-condition
specification that triggers the issue beats a prose description.
