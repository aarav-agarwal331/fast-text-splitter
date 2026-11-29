"""The core promise: fast-text-splitter gives exactly the same chunks as LangChain.

Hypothesis generates thousands of random texts and settings, and every one has
to match LangChain's output exactly. When it finds a mismatch it shrinks it
down to the smallest failing example, which is how most of the bugs got found.
"""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from langchain_text_splitters import RecursiveCharacterTextSplitter as LC

import os

from fast_text_splitter import RecursiveSplitter

# Fewer examples when CI runs the suite once per wheel.
N = 300 if os.environ.get("HYPOTHESIS_PROFILE") == "ci" else 3000

# Small alphabet on purpose: lots of separators and whitespace means lots of
# edge cases (empty pieces, runs of newlines, strip() behavior, unicode).
ALPHABET = st.sampled_from(list("ab cd\n\n\t.é漢🙂") + ["　", "\xa0", "\r\n"])
texts = st.lists(ALPHABET, max_size=400).map("".join)
keeps = st.sampled_from([True, False, "start", "end"])


@st.composite
def configs(draw):
    size = draw(st.integers(1, 60))
    overlap = draw(st.integers(0, size))
    return size, overlap


def lc_split(text, size, overlap, keep, strip=True, seps=None):
    return LC(chunk_size=size, chunk_overlap=overlap, keep_separator=keep,
              strip_whitespace=strip, separators=seps).split_text(text)


def fs_split(text, size, overlap, keep, strip=True, seps=None):
    return RecursiveSplitter(chunk_size=size, chunk_overlap=overlap, keep_separator=keep,
                             strip_whitespace=strip, separators=seps).split_text(text)


@settings(max_examples=N, deadline=None)
@given(texts, configs(), keeps, st.booleans())
def test_matches_langchain_default_separators(text, cfg, keep, strip):
    size, overlap = cfg
    assert fs_split(text, size, overlap, keep, strip) == lc_split(text, size, overlap, keep, strip)


@settings(max_examples=N // 2, deadline=None)
@given(texts, configs(), keeps,
       st.lists(st.sampled_from([". ", "\n\n", "\n", " ", "c", "漢", "ab"]), min_size=1, max_size=4, unique=True),
       st.booleans())
def test_matches_langchain_custom_separators(text, cfg, keep, seps, end_with_empty):
    size, overlap = cfg
    if end_with_empty:
        seps = seps + [""]
    assert fs_split(text, size, overlap, keep, seps=seps) == lc_split(text, size, overlap, keep, seps=seps)


def test_real_document():
    text = ("Retrieval augmented generation splits documents into chunks.\n\n" * 50
            + "A very long line without breaks " * 200)
    for size, overlap in [(100, 20), (500, 50), (1000, 0), (4000, 200)]:
        assert fs_split(text, size, overlap, True) == lc_split(text, size, overlap, True)


def test_split_texts_matches_one_by_one():
    docs = [f"doc {i}\n\n" + "word " * (i * 37 % 500) for i in range(200)]
    s = RecursiveSplitter(chunk_size=120, chunk_overlap=10)
    assert s.split_texts(docs, threads=4) == [s.split_text(d) for d in docs]
    assert s.split_texts([]) == []


def test_bad_arguments():
    with pytest.raises(ValueError):
        RecursiveSplitter(chunk_size=10, chunk_overlap=11)
    with pytest.raises(ValueError):
        RecursiveSplitter(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        RecursiveSplitter(keep_separator="middle")
