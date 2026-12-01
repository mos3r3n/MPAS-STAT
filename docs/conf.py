"""Sphinx configuration for the MPAS-STAT documentation."""
import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath("../src"))


def _ensure_gallery():
    """Draw the gallery figures (docs/gallery/, not in the repository) from
    synthetic data when any is missing; about three minutes. Set
    MPAS_STAT_DOCS_NO_GALLERY=1 to build without them."""
    if os.environ.get("MPAS_STAT_DOCS_NO_GALLERY") == "1":
        return
    tests = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tests"))
    sys.path.insert(0, tests)
    import gallery
    if all(os.path.exists(os.path.join(gallery.DOCS_GALLERY, f"{n}.png")) for n in gallery.GALLERY):
        return
    import shutil
    import tempfile
    work = tempfile.mkdtemp(prefix="mpas_stat_gallery_")
    try:
        print("Drawing the gallery figures from synthetic data (docs/gallery/) ...")
        figures = gallery.build_gallery(work)
        gallery.update_docs({n: p for n, p in figures.items() if os.path.exists(p)})
    finally:
        shutil.rmtree(work, ignore_errors=True)


_ensure_gallery()


def _clear_generated_api():
    """Remove the autosummary pages of earlier builds. autosummary never
    deletes them, so after switching to a branch without some module its
    stale page fails to import ("No module named ..."). They are rebuilt
    from the current code on every run, in a few seconds."""
    import shutil
    shutil.rmtree(os.path.join(os.path.dirname(os.path.abspath(__file__)), "api", "generated"),
                  ignore_errors=True)


_clear_generated_api()

project = "MPAS-STAT"
author = "MPAS-STAT contributors"
copyright = f"{date.today().year}, {author}"
try:
    from importlib.metadata import version as _version
    release = _version("mpas-stat")
except Exception:
    release = "dev"
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "USER_GUIDE.md", "Thumbs.db", ".DS_Store"]

# MyST (Markdown) -------------------------------------------------------------
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "fieldlist", "tasklist"]
myst_heading_anchors = 3

# autodoc / autosummary ---------------------------------------------------------
autosummary_generate = True
autosummary_imported_members = False
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_mock_imports = ["cartopy", "numba"]
napoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# HTML ------------------------------------------------------------------------
html_theme = "furo"
html_title = "MPAS-STAT"
html_static_path = []
html_theme_options = {
    "source_repository": "https://github.com/mos3r3n/MPAS-STAT/",
    "source_branch": "main",
    "source_directory": "docs/",
}
