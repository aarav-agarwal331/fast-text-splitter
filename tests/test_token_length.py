"""Token-counting length functions (from_tiktoken_encoder, from_huggingface_tokenizer).

They stay on LangChain's algorithm, but each distinct piece is counted once per
split_text call. These tests use a fake tokenizer dressed up as LangChain's
tiktoken helper, so they don't need tiktoken or a network download; the last
test runs the real thing when tiktoken and its encoding are available.
"""

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from langchain_text_splitters import RecursiveCharacterTextSplitter as LC

from fast_text_splitter.langchain import RecursiveCharacterTextSplitter as FS
from fast_text_splitter.langchain import _is_token_length_function, _MemoLength

_TOKEN = re.compile(r"\w{1,4}|[^\w\s]|\s+")


def fake_tokenizer(calls=None):
    """Deterministic, BPE-like enough: words cost one token per 4 characters."""

    def _tiktoken_encoder(text: str) -> int:
        if calls is not None:
            calls.append(text)
        if "<|endoftext|>" in text:
            raise ValueError("disallowed special token")
        return len(_TOKEN.findall(text))

    _tiktoken_encoder.__module__ = "langchain_text_splitters.base"
    _tiktoken_encoder.__qualname__ = "TextSplitter._tiktoken_length_function.<locals>._tiktoken_encoder"
    return _tiktoken_encoder


TEXT = ("Retrieval augmented generation splits long documents. Each chunk is embedded.\n"
        "Überprüfung naïve café, 検索 拡張 生成!\n\n") * 40


def test_token_length_function_is_memoised():
    s = FS(chunk_size=40, chunk_overlap=8, length_function=fake_tokenizer())
    assert s._fast is None
    assert isinstance(s._length_function, _MemoLength)


def test_other_length_functions_are_left_alone():
    def words(t):
        return len(t.split())

    s = FS(chunk_size=10, chunk_overlap=0, length_function=words)
    assert s._memo is None and s._length_function is words
    assert not _is_token_length_function(lambda t: 1)


def test_same_chunks_fewer_calls():
    lc_calls, fs_calls = [], []
    kw = dict(chunk_size=40, chunk_overlap=8)
    a = LC(length_function=fake_tokenizer(lc_calls), **kw).split_text(TEXT)
    b = FS(length_function=fake_tokenizer(fs_calls), **kw).split_text(TEXT)
    assert a == b
    assert len(set(fs_calls)) == len(fs_calls)  # every distinct piece counted once
    assert set(fs_calls) == set(lc_calls)
    assert sum(map(len, fs_calls)) * 2 < sum(map(len, lc_calls))


def test_cache_does_not_outlive_the_call():
    s = FS(chunk_size=40, chunk_overlap=8, length_function=fake_tokenizer())
    s.split_text(TEXT)
    assert s._memo.cache == {}
    with pytest.raises(ValueError, match="disallowed special token"):
        s.split_text(TEXT + "<|endoftext|>")
    assert s._memo.cache == {}


def test_error_is_raised_like_langchain():
    kw = dict(chunk_size=40, chunk_overlap=8)
    bad = TEXT[:500] + "<|endoftext|>" + TEXT[:500]
    for cls in (LC, FS):
        with pytest.raises(ValueError, match="disallowed special token"):
            cls(length_function=fake_tokenizer(), **kw).split_text(bad)


def test_split_texts_and_documents():
    kw = dict(chunk_size=30, chunk_overlap=5, add_start_index=True)
    texts = [TEXT[:900], TEXT[300:2000], ""]
    lc = LC(length_function=fake_tokenizer(), **kw)
    fs = FS(length_function=fake_tokenizer(), **kw)
    assert fs.split_texts(texts) == [lc.split_text(t) for t in texts]
    a = lc.create_documents(texts, metadatas=[{"i": i} for i in range(3)])
    b = fs.create_documents(texts, metadatas=[{"i": i} for i in range(3)])
    assert [(d.page_content, d.metadata) for d in a] == [(d.page_content, d.metadata) for d in b]
    assert fs._memo.cache == {}


ALPHABET = "ab. \n,!é検"


@settings(max_examples=1500, deadline=None)
@given(
    text=st.text(alphabet=ALPHABET, max_size=600),
    chunk_size=st.integers(1, 60),
    overlap_frac=st.floats(0, 0.9),
    keep=st.sampled_from([True, False, "start", "end"]),
    strip=st.booleans(),
    separators=st.sampled_from([None, ["\n\n", "\n", ". ", " ", ""], [",", "!", ""], ["é", " "]]),
)
def test_fuzz_matches_langchain(text, chunk_size, overlap_frac, keep, strip, separators):
    kw = dict(chunk_size=chunk_size, chunk_overlap=int(chunk_size * overlap_frac),
              keep_separator=keep, strip_whitespace=strip)
    if separators is not None:
        kw["separators"] = separators
    assert (FS(length_function=fake_tokenizer(), **kw).split_text(text)
            == LC(length_function=fake_tokenizer(), **kw).split_text(text))


def test_real_tiktoken():
    tiktoken = pytest.importorskip("tiktoken")
    try:
        tiktoken.get_encoding("cl100k_base")
    except Exception:  # no cached encoding and no network
        pytest.skip("cl100k_base encoding not available")
    kw = dict(encoding_name="cl100k_base", chunk_size=64, chunk_overlap=8)
    fs = FS.from_tiktoken_encoder(**kw)
    assert fs._memo is not None
    assert fs.split_text(TEXT) == LC.from_tiktoken_encoder(**kw).split_text(TEXT)
