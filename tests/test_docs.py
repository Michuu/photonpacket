"""Run every ``.. code-block:: python`` snippet of the documentation.

Snippets of one page share a namespace and run top to bottom, so the docs cannot silently rot.
Blocks that need data files are marked with a first line ``# needs data``.
"""
import glob
import os
import re
import textwrap

import matplotlib
import pytest

matplotlib.use('Agg')

DOCS = os.path.join(os.path.dirname(__file__), '..', 'doc', 'source')


def blocks(path):
    text = open(path).read()
    out = []
    for m in re.finditer(r"\.\. code-block:: python\n\n((?:(?:[ ]+.*)?\n)+)", text):
        out.append(textwrap.dedent(m.group(1)))
    return out


@pytest.mark.parametrize('page', sorted(glob.glob(os.path.join(DOCS, '*.rst'))), ids=os.path.basename)
def test_doc_snippets_run(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)            # snippets may write files
    ns = {}
    for code in blocks(page):
        if code.lstrip().startswith('# needs data'):
            continue
        exec(compile(code, page, 'exec'), ns)


def test_doc_sources_fit_the_theme():
    """Furo renders `.. contents::` as a red error box; listings must not start at a line number
    (a shifted docstring turns the whole listing into one string)."""
    for page in glob.glob(os.path.join(DOCS, '*.rst')):
        text = open(page).read()
        assert '.. contents::' not in text, page
        assert not re.search(r'literalinclude::.*\n(?:   :.*\n)*?   :lines:', text), page
