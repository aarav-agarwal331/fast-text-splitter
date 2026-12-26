"""_core.pyi is written by hand, so check it against the signatures pybind11
puts at the start of every docstring: same names, same arguments, same defaults."""

import ast
import re
from pathlib import Path

import fast_text_splitter
from fast_text_splitter import _core

STUB = Path(fast_text_splitter.__file__).with_name("_core.pyi")


def public(obj):
    return {n for n in dir(obj) if not n.startswith("_") and n not in dir(object)}


def functions(body):
    return {n.name: n for n in body if isinstance(n, ast.FunctionDef)}


def from_stub(node):
    args = [a.arg for a in node.args.args]
    defaults = [ast.literal_eval(d) for d in node.args.defaults]
    return args, dict(zip(args[len(args) - len(defaults):], defaults))


def from_docstring(function):
    signature = re.search(r"^\w+\(.*\) -> .*$", function.__doc__, re.M).group()
    # Types like fast_text_splitter._core.RecursiveSplitter are valid expressions.
    return from_stub(ast.parse(f"def {signature}: ...").body[0])


def test_stub_matches_the_module():
    tree = ast.parse(STUB.read_text(encoding="utf-8"))
    splitter, = (n for n in tree.body if isinstance(n, ast.ClassDef))
    methods = functions(splitter.body)
    assert splitter.name == "RecursiveSplitter"
    assert functions(tree.body).keys() | {splitter.name} == public(_core)
    assert methods.keys() - {"__init__"} == public(_core.RecursiveSplitter)

    for name, node in functions(tree.body).items():
        assert from_stub(node) == from_docstring(getattr(_core, name)), name
    for name, node in methods.items():
        if not node.decorator_list:  # not a property
            assert from_stub(node) == from_docstring(getattr(_core.RecursiveSplitter, name)), name


def test_return_types():
    s = fast_text_splitter.RecursiveSplitter(chunk_size=4, chunk_overlap=0)
    assert s.split_text("ab ab") == ["ab", "ab"]
    assert s.split_spans("ab ab") == [("ab", 0, 2), ("ab", 3, 5)]
    assert s.split_texts(["ab ab"]) == [["ab", "ab"]]
    assert s.split_texts_with_start_index(["ab ab"]) == [(["ab", "ab"], [0, 3])]
