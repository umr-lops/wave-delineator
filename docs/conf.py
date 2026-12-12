"""Sphinx configuration of wave-delineator."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

project = "wave-delineator"
author = "UMR LOPS"
copyright = "2026, UMR LOPS (Ifremer, CNRS, IRD, UBO)"
try:
    release = _pkg_version("wave-delineator")
except PackageNotFoundError:  # pragma: no cover
    release = "999"
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "matplotlib.sphinxext.plot_directive",
]
autodoc_member_order = "bysource"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}
plot_include_source = True
plot_html_show_source_link = False
plot_html_show_formats = False
plot_formats = [("png", 90)]
plot_rcparams = {"savefig.bbox": "tight"}

html_theme = "furo"
html_title = "wave-delineator"
html_static_path = ["_static"]
exclude_patterns = ["_build"]

# numpydoc-style type words that are not Python objects
nitpick_ignore = [("py:class", "array_like"), ("py:class", "optional")]
