"""The core on its own: nothing here needs LangChain, so it also runs on wheels
whose platform LangChain's dependencies don't support yet (free-threaded
Python, Windows on ARM). Parity with LangChain is in test_parity.py."""

import sys
import sysconfig
import threading

import pytest

from fast_text_splitter import RecursiveSplitter, token_counter

TEXT = ("Retrieval augmented generation splits long documents. Each chunk is embedded.\n"
        "Überprüfung naïve café, 検索 拡張 生成 🙂!\n\n") * 50


def test_basic():
    s = RecursiveSplitter(chunk_size=10, chunk_overlap=0)
    assert s.split_text("hello there world") == ["hello", "there", "world"]
    assert s.split_text("") == []


def test_chunk_sizes_and_batches():
    s = RecursiveSplitter(chunk_size=100, chunk_overlap=20)
    chunks = s.split_text(TEXT)
    assert chunks and all(0 < len(c) <= 100 for c in chunks)
    assert s.split_texts([TEXT, "", TEXT[:500]], threads=4) == [chunks, [], s.split_text(TEXT[:500])]
    for text, start in zip(*s.split_texts_with_start_index([TEXT])[0]):
        assert TEXT[start:start + len(text)] == text


def test_split_spans_with_repeated_text():
    text = "ab ab ab ab ab ab"
    spans = RecursiveSplitter(chunk_size=4, chunk_overlap=0).split_spans(text)
    assert [(start, end) for _, start, end in spans] == [(i, i + 2) for i in range(0, 17, 3)]


def test_split_spans_of_rejoined_pieces():
    # Repeated separators are dropped here, so chunks are rebuilt, not sliced.
    def spans(text, **kw):
        s = RecursiveSplitter(chunk_overlap=0, separators=["\n"], keep_separator=False, **kw)
        return s.split_spans(text)

    text = "  a\n\n\nb中  \n\n\n\nc"
    assert spans(text, chunk_size=8) == [("a\nb中", 2, 8), ("c", 14, 15)]
    assert spans(text, chunk_size=8, strip_whitespace=False) == [("  a\nb中  ", 0, 10), ("c", 14, 15)]
    assert spans("ab\n\n \n\ncd", chunk_size=4) == [("ab", 0, 2), ("cd", 7, 9)]


def words(text):
    return len(text.split())


def test_length_function():
    s = RecursiveSplitter(chunk_size=12, chunk_overlap=3, length_function=words)
    chunks = s.split_text(TEXT)
    assert chunks and all(0 < words(c) <= 12 for c in chunks)
    assert s.split_texts([TEXT, "a"]) == [chunks, ["a"]]
    # len() as a length function gives the same chunks as not having one.
    a = RecursiveSplitter(chunk_size=60, chunk_overlap=15, length_function=len)
    assert a.split_text(TEXT) == RecursiveSplitter(chunk_size=60, chunk_overlap=15).split_text(TEXT)


def test_length_function_errors():
    def boom(text):
        raise KeyError("boom")

    with pytest.raises(KeyError, match="boom"):
        RecursiveSplitter(length_function=boom).split_text("a b")
    with pytest.raises(TypeError):
        RecursiveSplitter(length_function=3)


def test_token_counter():
    class Tiktoken:
        def encode_ordinary(self, text):
            return text.split()

    class HuggingFace:
        def encode(self, text, add_special_tokens=True):
            return text.split() + ["</s>"] * add_special_tokens

    assert token_counter(Tiktoken())("a b c") == 3
    assert token_counter(HuggingFace())("a b c") == 3
    with pytest.raises(TypeError):
        token_counter(object())


def test_threads_share_a_splitter():
    plain = RecursiveSplitter(chunk_size=80, chunk_overlap=10)
    counted = RecursiveSplitter(chunk_size=12, chunk_overlap=3, length_function=words)
    want = plain.split_text(TEXT), counted.split_text(TEXT)
    shared, bad = [TEXT] * 8, []

    def work():
        for _ in range(30):
            if (plain.split_text(TEXT), counted.split_text(TEXT)) != want:
                bad.append(1)
            if any(r != want[0] for r in plain.split_texts(shared, threads=2)):
                bad.append(2)

    def mutate():
        # split_texts must keep its strings alive even if the list changes.
        for i in range(3000):
            shared[i % 8] = "".join([TEXT])

    threads = [threading.Thread(target=work) for _ in range(4)] + [threading.Thread(target=mutate)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not bad


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="needs free-threaded Python")
def test_import_keeps_the_gil_off():
    assert not sys._is_gil_enabled()
