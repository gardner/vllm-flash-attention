import ast
import functools
import os
from pathlib import Path

from packaging.version import Version


def _load_setup_symbol(name: str):
    setup_py = Path(__file__).resolve().parents[1] / "setup.py"
    tree = ast.parse(setup_py.read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in {name, "cuda_archs"}
    ]
    namespace = {"Version": Version, "functools": functools, "os": os}
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(setup_py), "exec"), namespace)
    return namespace[name]


def test_sm121a_native_build_uses_only_sm121a(monkeypatch):
    add_cuda_gencodes = _load_setup_symbol("add_cuda_gencodes")

    monkeypatch.setenv("FLASH_ATTN_NATIVE_CUDA_ARCHS_ONLY", "TRUE")
    flags = add_cuda_gencodes([], {"121a"}, Version("13.0"))

    assert flags == ["-gencode", "arch=compute_121a,code=sm_121a"]


def test_sm121a_token_can_be_selected_from_env(monkeypatch):
    cuda_archs = _load_setup_symbol("cuda_archs")

    monkeypatch.setenv("FLASH_ATTN_CUDA_ARCHS", "121a")
    cuda_archs.cache_clear()

    assert cuda_archs() == ["121a"]
