# Copyright 2025 Eli Lilly and Company
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sphinx configuration for aimz documentation."""

import datetime as dt
import inspect
import shutil
import sys
from importlib import metadata
from pathlib import Path

from docutils.nodes import abbreviation
from sphinx.application import Sphinx

import aimz

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "aimz"
copyright = f"2025-{dt.datetime.now(tz=dt.UTC).year}, Eli Lilly and Company"
author = "Eunseop Kim"
version = metadata.version("aimz")
language = "en"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",
    "sphinx.ext.napoleon",
    "myst_parser",
    "jupyter_sphinx",
    "sphinx_llm.txt",
    "sphinx_copybutton",
    "sphinx_design",
]
templates_path = ["_templates"]
exclude_patterns = ["**.pkl", "**.ipynb_checkpoints"]
rst_epilog = """
.. _ArviZ: https://python.arviz.org/
.. _cloudpickle: https://github.com/cloudpipe/cloudpickle
.. _Dask: https://www.dask.org/
.. _MLflow: https://mlflow.org/
.. _NumPyro: https://num.pyro.ai/
.. _Zarr: https://zarr.readthedocs.io/
"""
# Autosummary regenerates the API stubs on every build but never removes one for a
# member that no longer exists, so start from an empty directory.
shutil.rmtree(Path(__file__).parent / "api" / "generated", ignore_errors=True)
autodoc_typehints = "description"
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
    "numpyro": ("https://num.pyro.ai/en/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
    "arviz": ("https://python.arviz.org/en/stable/", None),
    "mlflow": ("https://mlflow.org/docs/latest/api_reference/", None),
}


def linkcode_resolve(domain: str, info: dict) -> str | None:
    """Determine the URL corresponding to Python object."""
    if domain != "py":
        return None

    modname = info["module"]
    fullname = info["fullname"]

    submod = sys.modules.get(modname)
    if submod is None:
        return None

    obj = submod
    for part in fullname.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            return None

    try:
        fn = inspect.getsourcefile(inspect.unwrap(obj))
    except TypeError:
        fn = None
    if not fn:
        return None

    try:
        source, lineno = inspect.getsourcelines(obj)
    except OSError:
        lineno = None

    linespec = f"#L{lineno}-L{lineno + len(source) - 1}" if lineno else ""

    fn = str(Path(fn).relative_to(Path(aimz.__file__).parent))

    return f"https://github.com/markean/aimz/blob/main/aimz/{fn}{linespec}"


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_title = "aimz"
html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["style.css"]
html_context = {
    "github_user": "markean",
    "github_repo": "aimz",
    "github_version": "main",
    "doc_path": "docs/source",
}
html_theme_options = {
    "github_url": "https://github.com/markean/aimz",
    "navbar_align": "left",
    "use_edit_page_button": True,
    "footer_end": None,
    "header_links_before_dropdown": 4,
}
html_show_sourcelink = False
html_show_sphinx = False

# -- Options for llms.txt ------------------------------------------------------
# https://github.com/NVIDIA/sphinx-llm#llmstxt-support

llms_txt_description = (
    "aimz wraps a user-written NumPyro model—the kernel—in a single ImpactModel class "
    "and adds fitting, scalable predictive sampling with structured outputs, "
    "declarative interventions, effect estimation, and MLflow logging."
)
llms_txt_full_build = True
llms_txt_build_parallel = False
llms_txt_preserve_unknown_nodes = False
# Nodes the Markdown builder has no rendering for; their text is omitted either way
llms_txt_suppress_unknown_node_warnings = [
    "caption",
    "JupyterWidgetStateNode",
    "JupyterWidgetViewNode",
    "PassthroughTextElement",
    "meta",
]


def setup(app: Sphinx) -> None:
    """Keep the keyword-only ``*`` of signatures in the Markdown output."""
    app.add_node(
        abbreviation,
        override=True,
        **{"llms-markdown": (lambda *_: None, lambda *_: None)},
    )
