"""The Haystack drop-in gives exactly the same Documents."""

import logging

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

pytest.importorskip("haystack")

from haystack import Document, Pipeline
from haystack.components.preprocessors import RecursiveDocumentSplitter as Theirs

from fast_text_splitter import haystack as ours_module
from fast_text_splitter.haystack import RecursiveDocumentSplitter as Ours

BITS = st.sampled_from(["a", "bc", "word", " ", "  ", "\n", "\n\n", "\t", "\f", ".", ". ", "é", "漢", "\xa0", "\u3000", ","])
texts = st.lists(BITS, max_size=120).map("".join)
SEPARATORS = ["\n\n", "\n", " "]  # "sentence" needs NLTK data


def run(cls, contents, **kw):
    docs = [Document(content=c, meta={"i": i}) for i, c in enumerate(contents)]
    return [(d.id, d.content, d.meta) for d in cls(**kw).run(docs)["documents"]]


def test_fast_paths_are_on():
    # If this fails, a new Haystack changed a method we speed up. Output is
    # still right (Haystack's code runs instead); check the change, then add
    # its fingerprint.
    assert ours_module._FAST_WORDS
    if hasattr(Theirs, "_apply_word_overlap"):
        assert ours_module._FAST_OVERLAP


@settings(max_examples=1500, deadline=None)
@given(texts, st.integers(1, 20), st.floats(0, 0.95), st.sampled_from(["word", "char"]),
       st.sampled_from([SEPARATORS, [" "], [".", " "]]))
def test_fuzz(text, length, overlap_frac, unit, separators):
    logging.disable(logging.WARNING)
    kw = dict(split_length=length, split_overlap=min(int(length * overlap_frac), length - 1),
              split_unit=unit, separators=separators)
    try:
        assert run(Ours, [text, "x"], **kw) == run(Theirs, [text, "x"], **kw)
    finally:
        logging.disable(logging.NOTSET)


@pytest.mark.parametrize("overlap", [0, 8])
def test_tokens(overlap):
    tiktoken = pytest.importorskip("tiktoken")
    try:
        tiktoken.get_encoding("cl100k_base")
    except Exception:
        pytest.skip("cl100k_base encoding not available")
    kw = dict(split_length=40, split_overlap=overlap, split_unit="token", tokenizer_encoding="cl100k_base",
              separators=SEPARATORS)
    text = "Überprüfung naïve café, 検索 拡張 生成 🙂! Each chunk is embedded.\n\n" * 30
    assert run(Ours, [text, text[:99]], **kw) == run(Theirs, [text, text[:99]], **kw)


def test_same_warnings(caplog):
    kw = dict(split_length=5, split_overlap=4, separators=SEPARATORS)
    counts = []
    for cls in (Theirs, Ours):
        caplog.clear()
        run(cls, ["a b\n\nc d e f g h\n\ni\n\nj k l m n o p"], **kw)
        counts.append([r.getMessage() for r in caplog.records])
    assert counts[0] == counts[1] and counts[0]


def test_in_a_pipeline():
    p = Pipeline()
    p.add_component("split", Ours(split_length=3, separators=SEPARATORS))
    # Haystack only loads classes from modules you allow.
    q = Pipeline.loads(p.dumps(), allowed_modules=["fast_text_splitter.haystack"])
    docs = {"split": {"documents": [Document(content="a b c d e")]}}
    assert [d.content for d in q.run(docs)["split"]["documents"]] == ["a b c ", "d e"]
