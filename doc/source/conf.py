"""Sphinx configuration for the photonpacket documentation.

Build with the project's own environment, so that every import works::

    uv run --extra docs make -C doc html      # or: pip install -e .[docs] && make -C doc html
"""
import datetime
import os
import sys

sys.path.insert(0, os.path.abspath('../..'))
import photonpacket  # noqa: E402

project = 'photonpacket'
author = 'Quantum Memories Laboratory'
copyright = '2017-%d, %s' % (datetime.date.today().year, author)
release = photonpacket.__version__
version = '.'.join(release.split('.')[:2])

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
]
autosummary_generate = True
autodoc_member_order = 'bysource'
napoleon_numpy_docstring = True
napoleon_google_docstring = False

exclude_patterns = []
templates_path = []
html_static_path = ['_static']

try:
    import furo  # noqa: F401
    html_theme = 'furo'
except ImportError:                  # fall back to a built-in theme
    html_theme = 'alabaster'
html_title = 'photonpacket %s' % release
