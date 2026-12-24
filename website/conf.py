import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

project = "ov-radiomics"
author = "radiomics contributors"
extensions = [
    "myst_nb",
    "sphinxcontrib.mermaid",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
]
autosummary_generate = True
autosummary_imported_members = False
autosummary_ignore_module_all = False
autodoc_typehints = "description"
html_theme = "pydata_sphinx_theme"
html_title = "Radiomics · 教程与文档"
html_logo = "_static/brand/mark.png"
html_favicon = "_static/brand/favicon.ico"
documentation_version = os.environ.get("RADIOMICS_DOC_VERSION", "latest")
project_links = json.loads(
    Path(__file__).with_name("project-links.json").read_text(encoding="utf-8")
)
html_baseurl = project_links["documentation"] + documentation_version + "/"
language = "zh_CN"
html_search_language = "zh"
html_search_options = {"dict": str(Path(__file__).with_name("search-terms-zh.txt"))}
nb_execution_mode = "force"
nb_execution_timeout = 300
nb_execution_raise_on_error = True
# Public-data licenses/downloads and private inputs require explicit user steps.
nb_execution_excludepatterns = [
    "tutorials/07_public_ct.ipynb",
    "tutorials/13_public_brain_mri.ipynb",
    "tutorials/08_public_tabular.ipynb",
    "tutorials/09_local_image_features.ipynb",
    "tutorials/10_local_modeling.ipynb",
]
exclude_patterns = ["_build"]
html_theme_options = {
    "logo": {"text": "Radiomics"},
    "github_url": project_links["repository"],
    "navigation_depth": 3,
    "show_toc_level": 2,
    "header_links_before_dropdown": 5,
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "footer_end": ["build-revision"],
}
html_context = {
    "default_mode": "light",
    "build_revision": os.environ.get("RADIOMICS_BUILD_REVISION", "unversioned"),
}
templates_path = ["_templates"]
myst_heading_anchors = 3
html_static_path = ["_static"]
html_css_files = ["custom.css"]


def copy_research_atlas(app, exception):
    if exception is None and app.builder.name == "html":
        examples = Path(app.srcdir).parent / "examples" / "real"
        destination = Path(app.outdir)
        shutil.copy2(examples / "research-atlas.zh-CN.html", destination)
        shutil.copytree(
            examples / "atlas-figures", destination / "atlas-figures", dirs_exist_ok=True
        )


def setup(app):
    app.connect("build-finished", copy_research_atlas)
