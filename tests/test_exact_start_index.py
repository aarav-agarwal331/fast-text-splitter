"""add_start_index="exact": start_index is where the chunk was cut from."""
import re

import pytest
from hypothesis import given, strategies as st
from langchain_text_splitters import RecursiveCharacterTextSplitter as LC

from fast_text_splitter.langchain import RecursiveCharacterTextSplitter as Fast


def words(text):
    return len(re.findall(r"\w+", text))


TEXT = "\n\n".join(" ".join(f"word{i}x{j}" for j in range(20)) for i in range(12))


def test_langchain_loses_positions_that_exact_finds():
    kw = dict(chunk_size=10, chunk_overlap=5, length_function=words)
    theirs = LC(add_start_index=True, **kw).create_documents([TEXT])
    ours = Fast(add_start_index="exact", **kw).create_documents([TEXT], [{"source": "a"}])
    assert [d.page_content for d in ours] == [d.page_content for d in theirs]
    assert any(d.metadata["start_index"] == -1 for d in theirs)
    for d in ours:
        s = d.metadata["start_index"]
        assert TEXT[s:s + len(d.page_content)] == d.page_content
        assert d.metadata["source"] == "a"


@given(
    texts=st.lists(st.text(alphabet="ab \n.é文", max_size=120), max_size=3),
    size=st.integers(1, 20), frac=st.floats(0, 1), strip=st.booleans(),
    length=st.sampled_from([len, words]),
)
def test_exact_is_always_a_slice_and_same_chunks(texts, size, frac, strip, length):
    kw = dict(chunk_size=size, chunk_overlap=int(size * frac), strip_whitespace=strip, length_function=length)
    ours = Fast(add_start_index="exact", **kw).create_documents(texts, [{"i": i} for i in range(len(texts))])
    assert [d.page_content for d in ours] == [d.page_content for d in LC(**kw).create_documents(texts)]
    last = {}
    for d in ours:
        i, s = d.metadata["i"], d.metadata["start_index"]
        assert texts[i][s:s + len(d.page_content)] == d.page_content
        assert s >= last.get(i, 0)
        last[i] = s


def test_from_language():
    code = "def f():\n    return 1\n\n" * 20
    docs = Fast.from_language("python", chunk_size=60, chunk_overlap=20,
                              add_start_index="exact").create_documents([code])
    starts = [d.metadata["start_index"] for d in docs]
    assert starts == sorted(set(starts))
    assert all(code[s:s + len(d.page_content)] == d.page_content for s, d in zip(starts, docs))


def test_unsupported_cases_say_so():
    with pytest.raises(ValueError, match="exact"):
        Fast(add_start_index="Exact")
    with pytest.raises(ValueError, match="separator regex"):
        Fast(add_start_index="exact", separators=[r"(?i:x)"], is_separator_regex=True)

    class Sub(Fast):
        def split_text(self, text):
            return [text]

    with pytest.raises(TypeError, match="Sub"):
        Sub(add_start_index="exact").create_documents(["a"])
