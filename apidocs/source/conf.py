"""Sphinx configuration for the editable source distribution."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
project = 'MCRecKit'
author = 'Yong Zheng, David Xuejun Wang and Qin Ruan'
copyright = "2024 Yong Zheng"
html_permalinks_icon = "#"
release = version = '2.0.0'
language = 'en'
extensions = ['sphinx.ext.autodoc', 'sphinx.ext.napoleon']
autodoc_member_order = 'bysource'
autodoc_typehints = 'description'
autodoc_inherit_docstrings = False
html_theme = 'sphinx_rtd_theme'
templates_path = ['_templates']
html_title = f'{project} {release}'
html_copy_source = False
html_show_sourcelink = False
html_show_sphinx = False
html_use_index = False
html_domain_indices = False
html_theme_options = {'navigation_depth': 2, 'collapse_navigation': True}
