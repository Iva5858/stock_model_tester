"""Layer DAG from CLAUDE.md, checked on every file with the AST (imports inside
functions included). A layer may import only the project packages listed."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
PROJECT = {"data", "features", "models", "evaluation", "experiments", "strategy", "trading", "run"}

ALLOWED = {
    "data": {"data"},
    "models": {"models"},
    "evaluation": {"evaluation"},
    "features": {"features", "data"},
    "experiments": {"experiments", "data", "features", "models", "evaluation"},
    "strategy": {"strategy", "experiments", "evaluation"},
    "trading/core": {"trading.core"},
    "trading/live": {"trading.core", "trading.live"},
    "trading/backtest": {"trading.core", "trading.backtest", "strategy", "evaluation"},
}


def _project_imports(path: Path, package: str):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:                                  # relative: inside its own package
                yield package
            elif node.module:
                yield node.module


@pytest.mark.parametrize("layer", list(ALLOWED))
def test_layer_imports_respect_dag(layer):
    allowed = ALLOWED[layer]
    package = layer.replace("/", ".")
    bad = []
    for f in (ROOT / layer).rglob("*.py"):
        for mod in _project_imports(f, package):
            top = mod.split(".")[0]
            if top not in PROJECT:
                continue
            if not any(mod == a or mod.startswith(a + ".") for a in allowed):
                bad.append(f"{f.relative_to(ROOT)} imports {mod}")
    assert not bad, "layer violations:\n" + "\n".join(bad)
