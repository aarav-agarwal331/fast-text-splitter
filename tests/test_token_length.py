"""Token-counting length functions (from_tiktoken_encoder, from_huggingface_tokenizer).

They run in the C++ core, which calls back into the tokenizer and counts each
distinct piece once. With a separator the core can't handle they stay on
LangChain's code, with the counts memoised. These tests use a fake tokenizer dressed up as LangChain's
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
    assert s._fast is not None
    assert isinstance(s._length_function, _MemoLength)
    # A regex the core can't handle: LangChain's code, memoised.
    s = FS(chunk_size=40, chunk_overlap=8, length_function=fake_tokenizer(),
           separators=[r"\b", ""], is_separator_regex=True)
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


def test_long_pieces_are_not_remembered():
    # Words are kept across calls (that's where the time goes on many small
    # documents); longer pieces would only hold on to the text.
    calls = []
    s = FS(chunk_size=40, chunk_overlap=8, length_function=fake_tokenizer(calls))
    s.split_text(TEXT)
    first = list(calls)
    calls.clear()
    s.split_text(TEXT)
    assert set(calls) == {c for c in first if len(c) > 32}


@pytest.mark.parametrize("bad", [-1, "3", None, 1.5])
def test_bad_length_raises(bad):
    from fast_text_splitter import RecursiveSplitter

    with pytest.raises((TypeError, OverflowError, ValueError)):
        RecursiveSplitter(chunk_size=5, chunk_overlap=0, length_function=lambda t: bad).split_text("a b")


def test_memo_is_cleared_on_langchains_path():
    s = FS(chunk_size=40, chunk_overlap=8, length_function=fake_tokenizer(),
           separators=[r"[.]\s*\b", ""], is_separator_regex=True)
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


@settings(max_examples=800, deadline=None)
@given(
    text=st.text(alphabet="ab \n#=-*.", max_size=500),
    language=st.sampled_from(["markdown", "python", "latex", "rst"]),
    chunk_size=st.integers(1, 40),
    overlap_frac=st.floats(0, 0.9),
    keep=st.sampled_from([True, False, "start", "end"]),
)
def test_fuzz_languages_match_langchain(text, language, chunk_size, overlap_frac, keep):
    kw = dict(chunk_size=chunk_size, chunk_overlap=int(chunk_size * overlap_frac),
              separators=LC.get_separators_for_language(language), is_separator_regex=True, keep_separator=keep)
    fs = FS(length_function=fake_tokenizer(), **kw)
    assert fs._fast is not None
    assert fs.split_text(text) == LC(length_function=fake_tokenizer(), **kw).split_text(text)


def _docs(documents):
    return [(d.page_content, d.metadata) for d in documents]


@pytest.mark.parametrize("length_function", ["tokens", "words"])
@pytest.mark.parametrize("start_index", [False, True])
def test_python_path_create_documents(length_function, start_index):
    # The Python path (token counting, other length functions) uses the cheap
    # metadata copy too; Documents, start_index and copies match LangChain.
    def make():
        if length_function == "tokens":
            return fake_tokenizer()
        return lambda t: len(t.split())

    kw = dict(chunk_size=25, chunk_overlap=6, add_start_index=start_index)
    texts = [TEXT[:900], "", TEXT[100:1700], "short"]
    metas = [{"source": "a.txt", "page": 1, "score": 0.5, "ok": True},
             {"i": 1}, {"tags": ["x", "y"], "nested": {"k": 1}}, {"n": None}]
    lc = LC(length_function=make(), **kw)
    fs = FS(length_function=make(), **kw)
    assert (fs._fast is None) == (length_function == "words")
    a = lc.create_documents(texts, metas)
    b = fs.create_documents(texts, metas)
    assert _docs(a) == _docs(b)
    # Every Document has its own metadata; nested values are deep copies.
    assert len({id(d.metadata) for d in b}) == len(b)
    tagged = [d for d in b if "tags" in d.metadata]
    assert len(tagged) > 1 and tagged[0].metadata["tags"] is not tagged[1].metadata["tags"]
    assert tagged[0].metadata["tags"] is not metas[2]["tags"]
    assert metas[0] == {"source": "a.txt", "page": 1, "score": 0.5, "ok": True}
    # split_documents goes through create_documents.
    assert _docs(lc.split_documents(a[:3])) == _docs(fs.split_documents(b[:3]))


def test_python_path_create_documents_errors_in_langchain_order():
    kw = dict(chunk_size=30, chunk_overlap=5)
    bad = TEXT[:300] + "<|endoftext|>"
    # Too few metadatas: IndexError at the first chunk of the text that has none,
    # even when a later text would make the tokenizer fail.
    for cls in (LC, FS):
        with pytest.raises(IndexError):
            cls(length_function=fake_tokenizer(), **kw).create_documents(
                [TEXT[:200], TEXT[:200], bad], [{"i": 0}])
    # An empty text has no chunks, so a missing metadata for it is never read.
    for cls in (LC, FS):
        docs = cls(length_function=fake_tokenizer(), **kw).create_documents([TEXT[:200], ""], [{"i": 0}])
        assert docs and all(d.metadata == {"i": 0} for d in docs)
    # The tokenizer error of an earlier text wins over a later IndexError.
    for cls in (LC, FS):
        with pytest.raises(ValueError, match="disallowed special token"):
            cls(length_function=fake_tokenizer(), **kw).create_documents([bad, TEXT[:200]], [{"i": 0}])


@settings(max_examples=600, deadline=None)
@given(
    texts=st.lists(st.text(alphabet=ALPHABET, max_size=300), max_size=4),
    chunk_size=st.integers(1, 40),
    overlap_frac=st.floats(0, 0.9),
    keep=st.sampled_from([True, False, "start", "end"]),
    strip=st.booleans(),
    start_index=st.booleans(),
)
def test_fuzz_create_documents_matches_langchain(texts, chunk_size, overlap_frac, keep, strip, start_index):
    kw = dict(chunk_size=chunk_size, chunk_overlap=int(chunk_size * overlap_frac),
              keep_separator=keep, strip_whitespace=strip, add_start_index=start_index)
    metas = [{"i": i, "s": "x"} for i in range(len(texts))]
    assert (_docs(FS(length_function=fake_tokenizer(), **kw).create_documents(texts, metas))
            == _docs(LC(length_function=fake_tokenizer(), **kw).create_documents(texts, metas)))


def test_token_counter_takes_a_model_name():
    tiktoken = pytest.importorskip("tiktoken")
    from fast_text_splitter import token_counter

    try:
        encoding = tiktoken.get_encoding("o200k_base")
    except Exception as e:  # no network
        pytest.skip(f"no encoding: {e}")
    text = "Überprüfung: split this by tokens, 検索!"
    assert token_counter("gpt-4o")(text) == len(encoding.encode_ordinary(text))
    with pytest.raises(ValueError, match="'gpt-nope' is neither a tiktoken encoding nor a model"):
        token_counter("gpt-nope")
