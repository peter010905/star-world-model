import ast
import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "star").glob("*.py"))
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("target, expected", [
    pytest.param(".", pytest.ExitCode.OK, id="repository"),
    pytest.param("star/test_v8.py", pytest.ExitCode.NO_TESTS_COLLECTED, id="explicit-cli"),
])
def test_pytest_excludes_evaluation_cli(target, expected):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", target, "--collect-only", "-q"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    output = result.stdout + result.stderr
    assert result.returncode == expected, output
    assert "star/test_v8" not in output
    if target == ".":
        assert "tests/test_imports_cli.py::test_all_local_from_imports_resolve" in result.stdout


def module_names(tree):
    names = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            names.update(a.asname or a.name.split(".")[0] for a in stmt.names)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            names.update(n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    return names


def test_all_local_from_imports_resolve():
    trees = {p.stem: ast.parse(p.read_text(), filename=str(p)) for p in SOURCES}
    exports = {name: module_names(tree) for name, tree in trees.items()}
    errors = []
    for name, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.module == "star":
                available = set(trees) | exports["__init__"]
            elif node.module and node.module.startswith("star."):
                available = exports.get(node.module.removeprefix("star."), set())
            else:
                continue
            for alias in node.names:
                if alias.name not in available:
                    errors.append(f"{name}.py:{node.lineno} missing {node.module}.{alias.name}")
    assert not errors, "\n".join(errors)


def test_compile_all_star_modules(tmp_path):
    for path in SOURCES:
        py_compile.compile(str(path), cfile=str(tmp_path / (path.name + "c")), doraise=True)


def test_cli_argument_snapshots():
    expected = json.loads((FIXTURES / "argparse_snapshot.json").read_text())
    assert set(expected) == {"diamond_rfx", "diamond", "stara"}
    for module, options in expected.items():
        tree = ast.parse((ROOT / "star" / f"{module}.py").read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"]
        actual = [ast.unparse(call) for call in sorted(calls, key=lambda n: (n.lineno, n.col_offset))]
        assert actual == options, module


def run_python(tmp_path, *args):
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="",
               STAR_ROOT=str(tmp_path / "root"), STAR_PAPER_WORK=str(tmp_path / "work"))
    return subprocess.run([sys.executable, "-B", *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)


def test_cpu_imports_without_optional_modules(tmp_path):
    result = run_python(tmp_path, "-c", """
import sys
sys.modules.update(dict(h5py=None, star_m=None, models=None, lpips=None))
import star.common, star.stara, star.rf_math, star.starm_canvas
""")
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("module, commands", [
    ("diamond_rfx", "{train,eval,ctrl,clips}"),
    ("stara", "{train,gates}"),
])
def test_help_without_training(tmp_path, module, commands):
    result = run_python(tmp_path, "-m", f"star.{module}", "--help")
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert "--name" in result.stdout and commands in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("module", ["test_v8", "audit_v8"])
@pytest.mark.parametrize("count", range(4))
def test_missing_evaluation_arguments_have_no_side_effects(tmp_path, module, count):
    args = ["coinrun", "run", "data"][:count]
    # With site-packages disabled even an accidental early NumPy/torch import will fail.
    result = run_python(tmp_path, "-S", "-m", f"star.{module}", *args)
    assert result.returncode == 2, result.stderr
    assert result.stderr.strip() == f"Usage: python -m star.{module} <game> <run_root> <data_root> <out_dir>"
    assert not result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("module", ["test_v8", "audit_v8"])
def test_paper_paths_use_one_configurable_root(module):
    tree = ast.parse((ROOT / "star" / f"{module}.py").read_text())
    paths = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
             and isinstance(node.value, str) and "/p/paper2/work" in node.value]
    assert paths == ["/p/paper2/work"]
    assert any(isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "PAPER_WORK"
               and ast.unparse(node.value) == "os.environ.get('STAR_PAPER_WORK', '/p/paper2/work')"
               for node in tree.body)
