"""Every ``from .module import name`` of the package, also those inside functions, names something that exists."""
import ast
import importlib
from pathlib import Path

import pydyn

ROOT = Path(pydyn.__file__).parent


def _relative_imports():
    for path in sorted(ROOT.rglob("*.py")):
        package = ".".join(("pydyn",) + path.relative_to(ROOT).parts[:-1])
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = package.rsplit(".", node.level - 1)[0] if node.level > 1 else package
                for alias in node.names:
                    yield path.relative_to(ROOT), node.lineno, base + ("." + node.module if node.module else ""), alias.name


def test_internal_imports_resolve():
    missing = []
    for path, line, module, name in _relative_imports():
        try:
            mod = importlib.import_module(module)
        except ImportError as exc:
            if getattr(exc, "name", "") and not str(exc.name).startswith("pydyn"):
                continue                                        # an optional package that is not installed
            missing.append(f"{path}:{line}: {module}: {exc}")
            continue
        if name == "*" or hasattr(mod, name):
            continue
        try:
            importlib.import_module(f"{module}.{name}")
        except ImportError:
            missing.append(f"{path}:{line}: {module}.{name}")
    assert not missing, "\n".join(missing)
