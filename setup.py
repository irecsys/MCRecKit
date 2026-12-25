"""Declare package metadata and installation requirements for MCRecKit."""

from pathlib import Path
import ast
from setuptools import find_packages, setup

root = Path(__file__).resolve().parent
tree = ast.parse((root / "mcreckit/__init__.py").read_text(encoding="utf-8"))
release = next(ast.literal_eval(n.value) for n in tree.body
               if isinstance(n, ast.Assign) and
               any(isinstance(t, ast.Name) and t.id == "__version__" for t in n.targets))
requirements = [s.strip() for s in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
                if s.strip() and not s.lstrip().startswith("#")]
setup(name="MCRecKit", version=release, python_requires=">=3.9,<3.10",
      description='MCRecKit: An Open-Source Library for Multi-Criteria Recommendations',
      url='https://github.com/irecsys/MCRecKit',
      author='Yong Zheng, David Xuejun Wang, Qin Ruan',
      author_email='DeepCARSKit@Gmail.com',
      classifiers=['License :: OSI Approved :: MIT License',
                   'Programming Language :: Python :: 3.9'],
      packages=find_packages(include=["mcreckit", "mcreckit.*"]),
      install_requires=requirements, extras_require={"test": ["pytest==7.4.4"]},
      license="MIT", long_description=(root / "README.md").read_text(encoding="utf-8"),
      long_description_content_type="text/markdown")
