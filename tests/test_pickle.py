"""Splitters can be pickled and copied, as LangChain's can (multiprocessing, Apache Beam, ...)."""
import copy
import multiprocessing
import pickle
import re

import pytest
from langchain_text_splitters import RecursiveCharacterTextSplitter as LC

from fast_text_splitter import RecursiveSplitter
from fast_text_splitter.langchain import RecursiveCharacterTextSplitter as Fast

TEXT = "One two three. Four five!\n\n" * 30 + "x = 1\n\nclass A:\n    pass\n" + "é文字 " * 40
WAYS = [lambda s: pickle.loads(pickle.dumps(s)), copy.deepcopy, copy.copy]


def words(text):
    return len(re.findall(r"\w+", text))


def split(splitter):
    return splitter.split_text(TEXT)


@pytest.mark.parametrize("way", WAYS, ids=["pickle", "deepcopy", "copy"])
@pytest.mark.parametrize("kw", [
    {},
    dict(chunk_size=40, chunk_overlap=10),
    dict(chunk_size=40, chunk_overlap=0, separators=["\n\n", ". ", ""], keep_separator="end", strip_whitespace=False),
    dict(chunk_size=30, chunk_overlap=5, keep_separator=False),
    dict(chunk_size=9, chunk_overlap=3, length_function=words),
])
def test_core_and_langchain(way, kw):
    for s in (RecursiveSplitter(**kw), Fast(**kw), Fast(add_start_index=True, **kw), Fast(add_start_index="exact", **kw)):
        c = way(s)
        assert type(c) is type(s) and split(c) == split(s) == LC(**kw).split_text(TEXT)
        if isinstance(s, Fast):
            assert c.create_documents([TEXT]) == s.create_documents([TEXT])


@pytest.mark.parametrize("way", WAYS, ids=["pickle", "deepcopy", "copy"])
@pytest.mark.parametrize("language", ["python", "markdown", "latex", "visualbasic6"])
def test_from_language(way, language):
    s = Fast.from_language(language, chunk_size=50, chunk_overlap=10)
    assert split(way(s)) == split(s)


def test_changing_the_callers_list_does_not_change_a_copy():
    separators = ["\n\n", " ", ""]
    s = RecursiveSplitter(chunk_size=20, chunk_overlap=0, separators=separators)
    separators.clear()
    assert split(pickle.loads(pickle.dumps(s))) == split(s)


def test_a_bad_length_function_still_fails():
    with pytest.raises(TypeError):
        RecursiveSplitter(length_function=3)


def test_other_processes():
    s = Fast(chunk_size=40, chunk_overlap=10)
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        assert pool.apply(split, (s,)) == split(s)


@pytest.mark.parametrize("way", WAYS, ids=["pickle", "deepcopy", "copy"])
def test_token_counter(way):
    tokenizers = pytest.importorskip("tokenizers")
    from fast_text_splitter import token_counter

    vocab = {"[UNK]": 0, "One": 1, "two": 2}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    s = RecursiveSplitter(chunk_size=8, chunk_overlap=2, length_function=token_counter(tok))
    assert split(way(s)) == split(s)


@pytest.mark.parametrize("setting", ["truncation", "padding", "both"])
def test_token_counter_ignores_truncation_and_padding(setting):
    tokenizers = pytest.importorskip("tokenizers")
    from fast_text_splitter import token_counter

    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    want = [token_counter(tok)(t) for t in ("One", TEXT)]
    if hasattr(tok, "enable_truncation"):
        if setting != "padding":
            tok.enable_truncation(4)
        if setting != "truncation":
            tok.enable_padding(length=4)
    else:  # tokenizers 1.0
        if setting != "padding":
            tok.truncation = tokenizers.Truncation(max_length=4)
        if setting != "truncation":
            tok.padding = tokenizers.Padding(length=4)
    before = tok.truncation, tok.padding
    count = token_counter(tok)
    assert [count(t) for t in ("One", TEXT)] == want
    assert (tok.truncation, tok.padding) == before  # the caller's tokenizer is unchanged
