"""Sphinx configuration of the duty-cycle documentation (Markdown pages through MyST, API from the docstrings)."""
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "duty-cycle"
author = "Rico Ka Lok Lo"
copyright = "2024-2026, Rico Ka Lok Lo"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]
myst_heading_anchors = 3

# The API pages import the package; the heavy optional dependencies are mocked so that the
# documentation also builds without them
autodoc_mock_imports = ["bilby", "dynesty", "obspy", "numba"]
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}
autosummary_generate = False
napoleon_numpy_docstring = True
napoleon_google_docstring = False

html_theme = "furo"
html_title = "duty-cycle"
exclude_patterns = ["_build"]
