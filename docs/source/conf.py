# MIT License
#
# Copyright (c) 2026 Nikhil Sunder and John Bernardin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Sphinx configuration file for the cultivars project."""
# Configuration file for the Sphinx documentation builder.
#
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from __future__ import annotations

import importlib
import inspect
import json
import os
import sys
import tomllib
import urllib.request
from importlib.metadata import version as _distribution_version
from pathlib import Path
from types import FunctionType, MethodType, ModuleType
from typing import TYPE_CHECKING, TypeAliasType

import sphinx
from docutils import nodes
from sphinx.application import Sphinx
from sphinx.ext.intersphinx import InventoryAdapter
from sphinx.pycode import ModuleAnalyzer
from sphinx.util import logging as sphinx_logging
from sphinx.util.nodes import make_refnode

if TYPE_CHECKING:
    from sphinx.addnodes import pending_xref
    from sphinx.environment import BuildEnvironment

# -- Path setup --------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

# -- Project information -----------------------------------------------------
with open(_ROOT / "pyproject.toml", "rb") as _f:
    _META = tomllib.load(_f)["project"]

import cultivars  # noqa: E402
from cultivars.__about__ import __version__  # noqa: E402

# cultivars binds three engine modules under its own name (``cultivars.exceptions``,
# ``cultivars.summary``, ``cultivars.typing``) without making them submodules, so
# the attribute exists and ``import cultivars.exceptions`` fails. autosummary and
# autodoc import by dotted path; without an entry here they fall back to the last
# component, look for a top-level ``exceptions``, ``summary`` or ``typing``, and
# the three pages come out with no members.
for _bound in ("exceptions", "summary", "typing"):
    sys.modules.setdefault(f"cultivars.{_bound}", getattr(cultivars, _bound))
del _bound

project: str = "cultivars"
copyright: str = "2026, Nikhil Sunder and John Bernardin"
author: str = "Nikhil Sunder and John Bernardin"
release: str = __version__
version: str = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
extensions: list[str] = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.extlinks",
    "sphinx.ext.doctest",
    "sphinx.ext.inheritance_diagram",
    "sphinx.ext.coverage",
    "sphinx_autodoc_typehints",
    "sphinx_design",
    "sphinx_sitemap",
    "sphinxext.opengraph",
    "myst_parser",
    "sphinx_codeautolink",
    "sphinx_copybutton",
    "sphinx_remove_toctrees",
    "sphinx_last_updated_by_git",
    "sphinxcontrib.bibtex",
    "matplotlib.sphinxext.plot_directive",
    "sphinx_gallery.gen_gallery",
    "sphinx_tippy",
]

templates_path: list[str] = ["_templates"]
exclude_patterns: list[str] = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    # sphinx-gallery writes notebooks and backreference stubs next to the
    # rendered pages; they are outputs, not sources.
    "auto_examples/**/*.ipynb",
    "auto_examples/**/*.py",
    "gen_modules/backreferences/*.examples",
]

source_suffix: dict[str, str] = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# Warnings never fail a build here; the workflow adds ``-W`` only when run
# with strict=true. Private-base cross-refs (``_VectorInferenceMixin``) are
# intentionally undocumented, so nitpicky stays off.
nitpicky: bool = False
suppress_warnings: list[str] = [
    # Inherited dataclass fields whose annotation names a private type that is
    # imported in the base module but not in the subclass module; the rendered
    # type falls back to the literal string, which is what we want anyway.
    "sphinx_autodoc_typehints.forward_reference",
    # Relative Markdown links inside the included root CONTRIBUTING/SECURITY.
    "myst.xref_missing",
    # Unpicklable config values disable the environment cache but not the
    # build; every value below is picklable, this is insurance.
    "config.cache",
    # A doctest block that shows a traceback cannot be matched to its HTML;
    # the block renders, it only carries no links.
    "codeautolink.match_block",
    # sphinx-gallery links the names in an example itself, so codeautolink
    # does not find them where it expects to.
    "codeautolink.match_name",
]

# sphinx -b doctest runs only explicit .. testcode:: / .. doctest:: blocks.
# Bare >>> blocks in docstrings share one namespace per document under
# this builder and fail by the hundreds; those are pytest --doctest-modules'
# job, where each docstring gets its own globals.
doctest_test_doctest_blocks: str = ""

# -- MyST --------------------------------------------------------------------
myst_enable_extensions: list[str] = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "linkify",  # requires linkify-it-py in the docs dependency group
    "replacements",
    "smartquotes",
    "substitution",
    "tasklist",
]
myst_heading_anchors: int = 4

# -- autodoc / autosummary ---------------------------------------------------
autosummary_generate: bool = True
# Subpackage ``__init__`` files re-export modules only, so honouring their
# ``__all__`` documents each model under its module path
# (cultivars.multivariate.reduced_form.vector_autoregression.VAR).
autosummary_ignore_module_all: bool = False
autosummary_imported_members: bool = False

# Member selection lives in the autosummary templates (``_templates/autosummary``)
# rather than here: Sphinx >= 9 does not reliably honour ``:no-members:`` on a
# directive when ``members`` is a global default, and the module pages must
# not re-document what the class pages already own.
autodoc_default_options: dict[str, str] = {
    "member-order": "groupwise",
    "exclude-members": "__init__, __new__, __weakref__",
}
autodoc_typehints: str = "description"
autodoc_typehints_format: str = "short"
autodoc_typehints_description_target: str = "documented_params"
autodoc_class_signature: str = "mixed"
autodoc_member_order: str = "groupwise"
autodoc_preserve_defaults: bool = True

# sphinx_autodoc_typehints
typehints_fully_qualified: bool = False
always_document_param_types: bool = False
typehints_document_rtype: bool = True
typehints_use_signature: bool = False
typehints_use_signature_return: bool = False
simplify_optional_unions: bool = True

# -- napoleon (Google style, matches ruff pydocstyle convention) --------------
napoleon_google_docstring: bool = True
napoleon_numpy_docstring: bool = False
napoleon_include_init_with_doc: bool = False
napoleon_include_private_with_doc: bool = False
napoleon_use_admonition_for_examples: bool = True
napoleon_use_admonition_for_notes: bool = True
napoleon_use_admonition_for_references: bool = False
napoleon_use_ivar: bool = True  # dataclass fields: avoid duplicate attribute entries
napoleon_use_param: bool = True
napoleon_use_rtype: bool = False
napoleon_preprocess_types: bool = True
napoleon_attr_annotations: bool = True
napoleon_custom_sections: list[tuple[str, str]] = [
    ("Shapes", "params_style"),
    ("Identification", "notes_style"),
    ("Priors", "params_style"),
]

# -- intersphinx -------------------------------------------------------------
# The engine reference is built and published from the cultivars-engine
# repository, in the layout this site uses: ``stable/`` is the latest engine
# release, ``<release>/`` an earlier one, and ``switcher.json`` at the root says
# which is which. This site links to the reference of the engine release that
# is installed while it builds, which is the release pyproject.toml pins, so
# the header link and the cross-references into the engine describe the code
# this version of cultivars runs on. While that release is the latest one its
# reference is ``stable/``; once a newer engine supersedes it, it is the
# numbered directory. DOCS_ENGINE_URL overrides the address, for a preview or
# for a build against an engine whose reference is not published yet.
_ENGINE_SITE_URL: str = "https://nikhilxsunder.github.io/cultivars-engine/"


def _engine_docs_url(site: str, release: str, *, timeout: float = 10.0) -> str:
    """Return the address of the engine reference for one engine release.

    The engine site's ``switcher.json`` lists a numbered release under its own
    number and names its ``stable`` entry after the release ``stable/`` holds,
    as ``"<release> (stable)"``. A release found under its number resolves to
    its directory, the release ``stable`` is named after resolves to
    ``stable/``, and anything else falls back to ``stable/`` with a warning:
    a release with no published reference, or a site that cannot be read.
    Only directory names decided here go into the address; nothing from the
    downloaded file is copied into a page.

    Args:
        site: Root of the engine documentation site, with a trailing slash.
        release: The engine release to link, without a ``v`` prefix.
        timeout: Seconds to wait for ``switcher.json``.

    Returns:
        The address of that release's reference, with a trailing slash.
    """
    logger = sphinx_logging.getLogger(__name__)
    stable = site + "stable/"
    try:
        with urllib.request.urlopen(site + "switcher.json", timeout=timeout) as response:
            rows = json.load(response)
    except (OSError, ValueError) as error:
        logger.warning(
            "could not read %sswitcher.json (%s); linking the engine reference to %s",
            site,
            error,
            stable,
            type="cultivars",
            subtype="engine_docs",
        )
        return stable
    entries = [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    if any(row.get("version") == release for row in entries):
        return f"{site}{release}/"
    if any(
        row.get("version") == "stable" and row.get("name") == f"{release} (stable)"
        for row in entries
    ):
        return stable
    logger.warning(
        "cultivars-engine %s has no published reference on %s; linking to %s",
        release,
        site,
        stable,
        type="cultivars",
        subtype="engine_docs",
    )
    return stable


_ENGINE_DOCS_URL: str = os.environ.get("DOCS_ENGINE_URL") or _engine_docs_url(
    _ENGINE_SITE_URL, _distribution_version("cultivars-engine")
)
if not _ENGINE_DOCS_URL.endswith("/"):
    _ENGINE_DOCS_URL += "/"

intersphinx_mapping: dict[str, tuple[str, str | None]] = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
    "polars": ("https://docs.pola.rs/api/python/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "fedfred": ("https://nikhilxsunder.github.io/fedfred/", None),
    "ns-sdn": ("https://nikhilxsunder.github.io/ns-sdn/stable/", None),
    "cultivars-engine": (_ENGINE_DOCS_URL, None),
}
intersphinx_timeout: int = 10

# -- extlinks ----------------------------------------------------------------
extlinks: dict[str, tuple[str, str]] = {
    "github": ("https://github.com/nikhilxsunder/cultivars/%s", "GitHub: %s"),
    "issue": ("https://github.com/nikhilxsunder/cultivars/issues/%s", "issue %s"),
    "doi": ("https://doi.org/%s", "doi:%s"),
    "numpy-doc": ("https://numpy.org/doc/stable/reference/%s", "NumPy Docs: %s"),
    "scipy-doc": ("https://docs.scipy.org/doc/scipy/reference/%s", "SciPy Docs: %s"),
}

# -- switcher ---------------------------------------------------------------

_DOCS_VERSION: str = os.environ.get("DOCS_VERSION", "dev")  # dev | stable | <release>
_DOCS_GIT_REF: str = os.environ.get("DOCS_GIT_REF", "dev")  # branch or tag, for Edit on GitHub
# Origin and path prefix the site is served from, with the live site as the
# default. The deploy workflow passes its DOCS_BASE_URL; ``make preview``
# passes http://localhost:<port>/ and mirrors the live layout (switcher.json
# at the root, one directory per version), so the same switcher works in
# both. Canonical-URL metadata (html_baseurl, opengraph, sitemap) stays on
# the live stable URL regardless.
_DOCS_SITE_URL: str = os.environ.get("DOCS_SITE_URL", "https://nikhilxsunder.github.io/cultivars/")
if not _DOCS_SITE_URL.endswith("/"):
    _DOCS_SITE_URL += "/"

# Every build declares stable as canonical: dev and archives consolidate to it.
html_baseurl: str = "https://nikhilxsunder.github.io/cultivars/stable/"

# Only stable publishes a sitemap; nothing else is meant to be indexed.
if _DOCS_VERSION != "stable":
    extensions.remove("sphinx_sitemap")

# -- HTML output -------------------------------------------------------------
html_last_updated_fmt: str = "%Y-%m-%d"

html_theme: str = "pydata_sphinx_theme"
html_title: str = "cultivars"
html_logo: str = "_static/cultivars-logo.png"
html_favicon: str = "_static/cultivars-favicon.ico"
html_static_path: list[str] = ["_static"]
# robots.txt and the IndexNow key live at the site root and are written by
# the deploy workflow's ``root`` job from docs/root/ and a secret; per-version
# copies under stable/ are ignored by crawlers and would duplicate the key.
html_extra_path: list[str] = []
html_css_files: list[str] = ["custom.css", "consent.css"]
html_js_files: list[tuple[str, dict[str, str]]] = [("consent.js", {"defer": "defer"})]
html_show_sourcelink: bool = False

html_theme_options: dict[str, object] = {
    "analytics": {"google_analytics_id": "G-QPCZ8H078M"},
    "logo": {
        "image_light": "_static/cultivars-logo.png",
        "image_dark": "_static/cultivars-logo-dark.png",
    },
    "navbar_start": ["navbar-logo", "version-switcher"],
    "switcher": {
        "json_url": _DOCS_SITE_URL + "switcher.json",
        "version_match": _DOCS_VERSION,
    },
    "check_switcher": False,
    "show_version_warning_banner": False,
    "navbar_center": ["navbar-dropdowns"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "navbar_align": "left",
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/nikhilxsunder/cultivars",
            "icon": "fab fa-github",
        },
        {"name": "PyPI", "url": "https://pypi.org/project/cultivars/", "icon": "fab fa-python"},
        {
            "name": "Conda-Forge",
            "url": "https://anaconda.org/conda-forge/cultivars",
            "icon": "fas fa-database",
        },
        {
            "name": "Codecov",
            "url": "https://app.codecov.io/gh/nikhilxsunder/cultivars",
            "icon": "fas fa-umbrella",
        },
        # Re-enable with real URLs once the badges exist; an empty url renders
        # a self-link and warns in current pydata-sphinx-theme.
        # {"name": "OpenSSF", "url": "", "icon": "fas fa-trophy"},
        # {"name": "Zenodo", "url": "", "icon": "fas fa-book"},
    ],
    "use_edit_page_button": True,
    "show_toc_level": 2,
    "show_prev_next": True,
    "footer_start": ["cultivars-footer"],
    "footer_center": [],
    "footer_end": [],
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "pygments_light_style": "friendly",
    "pygments_dark_style": "monokai",
}

# Repository files that are linked from the header menu but not built into the
# site, at the branch or tag this build documents.
_GITHUB_BLOB: str = f"https://github.com/nikhilxsunder/cultivars/blob/{_DOCS_GIT_REF}"

html_context: dict[str, object] = {
    "github_user": "nikhilxsunder",
    "github_repo": "cultivars",
    "doc_path": "docs/source",
    "github_version": _DOCS_GIT_REF,
    "engine_docs_url": _ENGINE_DOCS_URL,
    # Header menus, read by _templates/navbar-dropdowns.html. ``doc`` is the
    # page a section title links to; ``children`` are (target, label) pairs
    # shown in its dropdown, and an empty list renders a plain link. ``doc``
    # and each target are a docname relative to this directory, or an absolute
    # URL for a page that lives outside the site. This list is maintained by hand: it
    # does not follow the toctree, so a new section, guide, example or
    # subpackage has to be added here as well.
    "navbar_dropdowns": [
        {
            "title": "Getting started",
            "doc": "getting_started/index",
            "children": [
                ("getting_started/installation", "Installation"),
                ("getting_started/quickstart", "Quickstart"),
                ("getting_started/concepts", "Core concepts"),
            ],
        },
        {
            "title": "User guide",
            "doc": "user_guide/index",
            "children": [
                ("user_guide/choosing_a_model", "Choosing a model"),
                ("user_guide/diagnostics", "Diagnostics and testing"),
                ("user_guide/univariate_linear", "Univariate linear models"),
                ("user_guide/volatility", "Volatility models"),
                ("user_guide/var", "Vector autoregressions"),
                ("user_guide/structural_identification", "Structural identification"),
                ("user_guide/bayesian_vars", "Bayesian VARs"),
                ("user_guide/state_space", "State-space models"),
                ("user_guide/spectral", "Spectral analysis"),
                ("user_guide/forecasting", "Forecasting and evaluation"),
            ],
        },
        {
            "title": "Examples",
            "doc": "auto_examples/index",
            "children": [
                ("auto_examples/plot_01_monetary_policy_var", "Monetary policy VAR"),
                ("auto_examples/plot_02_blanchard_quah", "Long-run restrictions"),
                (
                    "auto_examples/plot_03_oil_market_sign_restrictions",
                    "Oil market sign restrictions",
                ),
                (
                    "auto_examples/plot_04_heteroskedasticity_and_proxy",
                    "Heteroskedasticity and proxies",
                ),
                ("auto_examples/plot_05_nelson_siegel_yield_curve", "Nelson-Siegel yield curve"),
                ("auto_examples/plot_06_business_cycle_regimes", "Business-cycle regimes"),
                ("auto_examples/plot_07_great_ratios_vecm", "Cointegration and a VECM"),
                ("auto_examples/plot_08_large_bvar_forecasting", "Bayesian VAR forecasting"),
                (
                    "auto_examples/plot_09_volatility_models_var_backtest",
                    "Equity volatility models",
                ),
                (
                    "auto_examples/plot_10_inflation_forecast_evaluation",
                    "Inflation forecast evaluation",
                ),
            ],
        },
        {
            "title": "API reference",
            "doc": "api/index",
            "children": [
                ("api/generated/cultivars.univariate", "cultivars.univariate"),
                ("api/generated/cultivars.multivariate", "cultivars.multivariate"),
                ("api/generated/cultivars.state_space", "cultivars.state_space"),
                ("api/generated/cultivars.diagnostics", "cultivars.diagnostics"),
                ("api/generated/cultivars.forecast", "cultivars.forecast"),
                ("api/generated/cultivars.spectral", "cultivars.spectral"),
                ("api/generated/cultivars.bayes", "cultivars.bayes"),
                ("api/generated/cultivars.experimental", "cultivars.experimental"),
            ],
        },
        {"title": "Engine reference", "doc": _ENGINE_DOCS_URL, "children": []},
        {
            "title": "Project",
            "doc": "project/index",
            "children": [
                ("project/release_notes", "Release notes"),
                (f"{_GITHUB_BLOB}/ROADMAP.md", "Roadmap"),
                (f"{_GITHUB_BLOB}/CONTRIBUTING.md", "Contributing"),
                (f"{_GITHUB_BLOB}/SECURITY.md", "Security policy"),
                (f"{_GITHUB_BLOB}/CODE_OF_CONDUCT.md", "Code of conduct"),
                ("https://github.com/nikhilxsunder/cultivars/issues", "Issue tracker"),
            ],
        },
    ],
}

html_meta: dict[str, str] = {
    "description": _META["description"],
    "keywords": ", ".join(_META["keywords"]),
}

# -- sitemap -----------------------------------------------------------------
sitemap_filename: str = "sitemap.xml"
sitemap_url_scheme: str = "{link}"

# -- opengraph ---------------------------------------------------------------
ogp_site_url: str = html_baseurl
ogp_image: str = html_baseurl + "_static/cultivars-logo.png"
ogp_description_length: int = 300
ogp_type: str = "website"
ogp_enable_meta_description: bool = True
ogp_custom_meta_tags: list[str] = [
    '<meta property="og:locale" content="en_US" />',
    '<meta property="og:site_name" content="cultivars Documentation" />',
    '<meta property="og:image:alt" content="cultivars Logo" />',
]

# -- bibtex --
bibtex_bibfiles: list[str] = ["references.bib"]
bibtex_default_style: str = "unsrt"
bibtex_reference_style: str = "author_year"

# -- plot_directive --
plot_include_source: bool = True
plot_html_show_source_link: bool = False
plot_html_show_formats: bool = False
plot_formats: list[tuple[str, int]] = [("png", 150)]
plot_pre_code: str = "import numpy as np\nimport matplotlib.pyplot as plt\nimport cultivars"

# -- sphinx-gallery ----------------------------------------------------------
# Every value is picklable (sort keys by name, not by class) so Sphinx can
# cache the environment between builds.
sphinx_gallery_conf: dict[str, object] = {
    "examples_dirs": [str(_ROOT / "examples")],  # needs examples/GALLERY_HEADER.rst
    "gallery_dirs": ["auto_examples"],  # relative to docs/source
    "filename_pattern": r"/plot_\d{2}_\w+\.py$",  # plot_NN_name.py only; rejects "name 2.py"
    # Matched against the bare file name, so a leading "/" never matches.
    "ignore_pattern": r"(^|/)_",
    "within_subsection_order": "ExampleTitleSortKey",
    "doc_module": ("cultivars",),
    "reference_url": {"cultivars": None},  # None = link into this build
    "backreferences_dir": "gen_modules/backreferences",
    "image_scrapers": ("matplotlib",),
    "reset_modules": ("matplotlib",),
    "capture_repr": ("_repr_html_", "__repr__"),
    "matplotlib_animations": False,
    "remove_config_comments": True,
    "download_all_examples": False,
    "show_memory": False,
    "show_signature": False,
    "min_reported_time": 10,
    # A failing example is rendered with its traceback and reported as a
    # Sphinx warning; it fails the build only under -W (workflow strict=true).
    "abort_on_example_error": False,
    "only_warn_on_example_error": True,
    "plot_gallery": os.environ.get("DOCS_PLOT_GALLERY", "1") == "1",
    "default_thumb_file": str(_ROOT / "docs" / "source" / "_static" / "cultivars-logo.png"),
}

# Keep the generated reference out of the sidebar below a fixed depth.
#
# pydata-sphinx-theme writes the whole toctree of a section into every page of
# it, so a section of N pages costs N links on each of N pages. With a page per
# member that was 4,067 links and 775 KB of sidebar on every engine page and
# 4.5 GB for one version of the site, against the 10 GB that GitHub Pages
# accepts for all versions together. The pages are still built and still
# linked from the tables on their parent page; they are only left out of the
# navigation tree. The API reference keeps modules, classes and functions in
# the sidebar; the engine reference keeps modules.
#
# sphinx-remove-toctrees matches these as filesystem globs over the stub
# files, suffix included. A class is the first dotted segment that starts with
# a capital, and in the engine anything three segments below
# ``cultivars_engine`` sits under a module. ``.github/workflows/docs.yml``
# passes the same list on the command line, so that a release tag cut before
# this change is rebuilt with it; keep the two in step.
remove_from_toctrees: list[str] = [
    "gen_modules/backreferences/*",
    "api/generated/*.[A-Z]*.*.rst",
    "engine/generated/cultivars_engine.*.*.*.rst",
    "engine/generated/*.[A-Z]*.rst",
]

# -- sphinx-tippy ------------------------------------------------------------
tippy_props: dict[str, object] = {
    "placement": "auto-start",
    "maxWidth": 500,
    "theme": "material",
    "interactive": True,
    "delay": [200, 0],
}
tippy_anchor_parent_selector: str = "article.bd-article"  # pydata body only; skips navbar/sidebars
tippy_skip_anchor_classes: list[str] = ["headerlink", "sd-stretched-link"]
tippy_enable_mathjax: bool = True  # tips for equation references
tippy_enable_wikitips: bool = False  # build-time network fetch; low value here
tippy_enable_doitips: bool = False
tippy_add_class: str = "has-tippy"

# -- doctest -----------------------------------------------------------------
doctest_global_setup: str = "import numpy as np\nimport cultivars"


# -- linkcode ----------------------------------------------------------------
def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
    """Link each documented object to its source lines on GitHub."""
    if domain != "py" or not info["module"]:
        return None
    obj: object = importlib.import_module(info["module"])
    for part in info["fullname"].split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    if isinstance(obj, property):
        obj = obj.fget
    if isinstance(obj, (FunctionType, MethodType)):
        target: ModuleType | type[object] | FunctionType | MethodType = inspect.unwrap(obj)
    elif isinstance(obj, (ModuleType, type)):
        target = obj
    else:
        return None
    try:
        source_file = inspect.getsourcefile(target)
        lines, first = inspect.getsourcelines(target)
    except (OSError, TypeError):
        return None
    if source_file is None:
        return None
    try:
        relative = Path(source_file).resolve().relative_to(_ROOT)
    except ValueError:
        return None
    last = first + len(lines) - 1
    return (
        f"https://github.com/nikhilxsunder/cultivars/blob/{_DOCS_GIT_REF}"
        f"/{relative.as_posix()}#L{first}-L{last}"
    )


# -- autodoc hooks -----------------------------------------------------------
def _document_type_alias(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: dict[str, object],
    lines: list[str],
) -> None:
    """Document PEP 695 ``type`` aliases re-exported through ``cultivars.typing``.

    A ``TypeAliasType`` carries no ``__doc__`` of its own, so autodoc falls back
    to the generic ``typing.TypeAliasType`` docstring. Replace it with the
    docstring-comment that follows the alias in its defining module, and lead
    with the aliased value so the permitted literals are visible.
    """
    if what != "data" or not isinstance(obj, TypeAliasType):
        return
    value = repr(obj.__value__).replace("typing.", "")
    doc: list[str] = []
    module = obj.__module__
    if module is not None:
        try:
            attr_docs = ModuleAnalyzer.for_module(module).find_attr_docs()
            doc = list(attr_docs.get(("", obj.__name__), []))
        except Exception:  # pragma: no cover - analyzer failure is non-fatal
            doc = []
    lines[:] = [f"Alias of ``{value}``.", "", *doc]


_ENGINE_PACKAGE: str = "cultivars_engine"

_LOGGER = sphinx_logging.getLogger(__name__)


def _document_reexports_as_classes() -> None:
    """Document engine classes under their public names as classes, not aliases.

    The public modules re-export their records, results and tests from the
    engine (``from cultivars_engine._internals._tests import _JohansenRankTest as
    JohansenRankTest``), so the object autodoc imports for
    ``cultivars.diagnostics.cointegration.JohansenRankTest`` carries the
    private ``__name__``. autodoc reads any name mismatch as an alias and
    renders ``alias of _JohansenRankTest`` with no signature, docstring or
    members. That is right for ``Short = LongName`` inside one module and
    wrong here, where the public name is the one a reader is meant to see.

    autodoc exposes no event for that decision, so the two properties that
    carry it are wrapped. ``doc_as_attr`` answers ``False`` for a top-level
    class defined under ``cultivars_engine`` and documented outside it.
    ``canonical_full_name`` answers ``None`` for the same objects: the engine
    reference documents the private name in its own right, and a
    ``:canonical:`` alias from each public home would collide when a class
    has two of them. The classes themselves are not touched, so attribute
    docstrings and source links keep resolving through the defining module.

    ``_ClassDefProperties`` is private to Sphinx and identical in 9.1.1 and
    9.2.0, the two versions the lockfile resolves. If a later release moves
    it, a warning is logged and the pages fall back to ``alias of``; the
    strict build turns that warning into a failure.
    """
    try:
        from sphinx.ext.autodoc._property_types import _ClassDefProperties

        inherited_alias = _ClassDefProperties.doc_as_attr.fget
        inherited_canonical = _ClassDefProperties.canonical_full_name.fget
    except (ImportError, AttributeError):
        inherited_alias = inherited_canonical = None
    if inherited_alias is None or inherited_canonical is None:
        _LOGGER.warning(
            "autodoc internals moved in Sphinx %s: engine classes re-exported by the "
            "public modules will render as 'alias of ...'. Update "
            "_document_reexports_as_classes in conf.py.",
            sphinx.__version__,
        )
        return

    def is_reexport(props: _ClassDefProperties) -> bool:
        defined_in = props._obj___module__ or ""
        return (
            len(props.parts) == 1
            and props._obj___name__ is not None
            and defined_in.startswith(f"{_ENGINE_PACKAGE}.")
            and props.module_name != _ENGINE_PACKAGE
            and not props.module_name.startswith(f"{_ENGINE_PACKAGE}.")
        )

    def doc_as_attr(props: _ClassDefProperties) -> bool:
        return False if is_reexport(props) else inherited_alias(props)

    def canonical_full_name(props: _ClassDefProperties) -> str | None:
        return None if is_reexport(props) else inherited_canonical(props)

    _ClassDefProperties.doc_as_attr = property(doc_as_attr)
    _ClassDefProperties.canonical_full_name = property(canonical_full_name)


def _skip_foreign_modules(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    skip: bool,
    options: object,
) -> bool | None:
    """Keep third-party modules re-exported by the public surface out of the reference.

    A public module that binds another distribution's module under a name in
    ``__all__`` would be recursed into by autosummary, which writes a stub
    for every object of that module under a path autodoc cannot import: one
    failed page per object. ``cultivars.data`` did this with ``fedfred``
    until data access moved to the ``cultivars-data`` distribution, and the
    guard stays for any module that does the same. Those packages are
    documented at their own sites.
    """
    if isinstance(obj, ModuleType) and obj.__name__.partition(".")[0] != project:
        return True
    return None


# The engine modules cultivars binds under its own name, and the two records
# whose defining module documents them under a private alias.
_BOUND_ENGINE_MODULES: tuple[str, ...] = ("exceptions", "summary", "typing")
_BOUND_ENGINE_ALIASES: dict[str, str] = {
    "cultivars_engine._core._containers._SummaryTable": "cultivars.summary.SummaryTable",
    "cultivars_engine._core._containers._InformationCriteria": (
        "cultivars.summary.InformationCriteria"
    ),
}


def _resolve_bound_engine_names(
    app: Sphinx,
    env: BuildEnvironment,
    node: pending_xref,
    contnode: nodes.Element,
) -> nodes.Element | None:
    """Point a reference to a re-exported engine name at its page in this reference.

    ``cultivars.summary``, ``cultivars.exceptions`` and ``cultivars.typing``
    are engine modules, so annotations and inherited docstrings name their
    members by the engine path (``cultivars_engine.summary.SummaryTable``).
    Left to intersphinx those links leave for the engine site, and the two
    that go through the private alias in ``_core._containers`` do not resolve
    at all. The same objects are documented here, so the reference is
    answered locally. Connected ahead of intersphinx.
    """
    if node.get("refdomain") != "py":
        return None
    target = node.get("reftarget", "")
    local = _BOUND_ENGINE_ALIASES.get(target)
    if local is None:
        for name in _BOUND_ENGINE_MODULES:
            prefix = f"cultivars_engine.{name}"
            if target == prefix or target.startswith(f"{prefix}."):
                local = f"cultivars.{target.removeprefix('cultivars_engine.')}"
                break
    if local is None:
        return None
    entry = env.get_domain("py").objects.get(local)
    if entry is None:
        return None
    shown, private = contnode.astext(), target.rpartition(".")[2]
    if shown == private and private.startswith("_"):
        # The docstring wrote the alias; show the name the class is public under.
        contnode = contnode.deepcopy()
        contnode.children = [nodes.Text(local.rpartition(".")[2])]
    return make_refnode(app.builder, node["refdoc"], entry.docname, entry.node_id, contnode, local)


# Roles that intersphinx leaves unanswered because of how the target is listed,
# not because it is missing. Keys of ``_REFERENCE_KINDS`` are role names, values
# the inventory object types a role of that name may land on.
_REFERENCE_KINDS: dict[str, tuple[str, ...]] = {
    "class": ("py:class", "py:exception"),
    "exc": ("py:exception", "py:class"),
    "func": ("py:function",),
    "meth": ("py:method", "py:classmethod", "py:staticmethod", "py:property"),
    "attr": ("py:attribute", "py:property", "py:method"),
    "data": ("py:data", "py:attribute"),
    "mod": ("py:module",),
}
_ENGINE_FACADES: tuple[str, ...] = ("cultivars_engine._core.", "cultivars_engine._internals.")
# Libraries whose inventory has no entry for the name a reader would write.
_EXTERNAL_PAGES: dict[str, str] = {
    "polars": "https://docs.pola.rs/api/python/stable/reference/index.html",
    "polars.DataFrame": "https://docs.pola.rs/api/python/stable/reference/dataframe/index.html",
    "polars.dataframe.frame.DataFrame": (
        "https://docs.pola.rs/api/python/stable/reference/dataframe/index.html"
    ),
    "fedfred": "https://nikhilxsunder.github.io/fedfred/",
}
_engine_suffixes: dict[str, list[tuple[str, str, str]]] = {}


def _engine_candidates(env: BuildEnvironment, suffix: str) -> list[tuple[str, str, str]]:
    """Engine inventory entries whose dotted name ends with ``suffix``.

    Args:
        env: The build environment holding the loaded inventories.
        suffix: A dotted tail such as ``_WaldTest`` or ``_Prior._label``.

    Returns:
        ``(object type, full name, address)`` for every match, in inventory order.
    """
    if not _engine_suffixes:
        named = InventoryAdapter(env).named_inventory.get("cultivars-engine", {})
        for kind, entries in named.items():
            if not kind.startswith("py:"):
                continue
            for name, item in entries.items():
                parts = name.split(".")
                for start in range(1, len(parts)):
                    key = ".".join(parts[start:])
                    _engine_suffixes.setdefault(key, []).append((kind, name, item.uri))
    return _engine_suffixes.get(suffix, [])


def _resolve_listed_elsewhere(
    app: Sphinx,
    env: BuildEnvironment,
    node: pending_xref,
    contnode: nodes.Element,
) -> nodes.Element | None:
    """Answer a reference that intersphinx could not, from the same inventories.

    Three cases, each a target that exists but is not listed where the lookup
    goes. An engine docstring inherited onto a page here names its neighbours
    bare (``_StabilityAssessment``) or by a facade path
    (``cultivars_engine._core.PredictiveResult``); the engine reference lists
    them under the defining module, so the name is matched by its dotted tail
    and used when exactly one entry of a fitting kind ends with it. NumPy
    lists its scalar types (``numpy.float64``) as attributes, which a class
    lookup from an annotation skips. And ``polars`` and ``fedfred`` have no
    inventory entry for the module or for ``polars.DataFrame``, so those go to
    the page a reader would open. Connected after intersphinx.
    """
    if node.get("refdomain") != "py":
        return None
    target = node.get("reftarget", "")
    address: str | None = _EXTERNAL_PAGES.get(target)
    if address is None and target.startswith("numpy."):
        scalars = InventoryAdapter(env).named_inventory.get("numpy", {}).get("py:attribute", {})
        if target in scalars:
            address = scalars[target].uri
    if address is None:
        kinds = _REFERENCE_KINDS.get(node.get("reftype", ""), ())
        tail: str | None = None
        for facade in _ENGINE_FACADES:
            if target.startswith(facade):
                tail = target.removeprefix(facade)
        if tail is None and target.startswith("_") and not target.startswith("__"):
            tail = target
        if tail is None:
            return None
        found = [entry for entry in _engine_candidates(env, tail) if entry[0] in kinds]
        if len(found) != 1:
            return None
        address = found[0][2]
    reference = nodes.reference("", "", internal=False, refuri=address)
    reference.append(contnode)
    return reference


def setup(app: Sphinx) -> None:
    """Setup hook for Sphinx."""
    _document_reexports_as_classes()
    app.connect("missing-reference", _resolve_bound_engine_names, priority=400)
    app.connect("missing-reference", _resolve_listed_elsewhere, priority=600)
    app.connect("autodoc-process-docstring", _document_type_alias)
    app.connect("autodoc-skip-member", _skip_foreign_modules)
