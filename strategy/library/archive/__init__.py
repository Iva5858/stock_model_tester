"""Archived strategies: failed their pre-registered out-of-sample test badly
(2018+ holdout Sharpe < 0.30 in every tested configuration). Still registered,
so earlier suites reproduce exactly; ``alpha list`` hides them unless ``--all``."""
import importlib
import pkgutil
from pathlib import Path

for _mod in pkgutil.iter_modules([str(Path(__file__).parent)]):
    if not _mod.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_mod.name}")
