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


# Code points whose low byte equals a separator's code unit ("\n" = 0x0A,
# " " = 0x20, "a" = 0x61): the 2- and 4-byte search scans bytes with memchr,
# so these are false hits it must skip, aligned or not. Long runs of them
# (Gurmukhi is U+0A00-U+0A7F) push it into its plain-loop fallback.
LOW_BYTE_TWINS = ["ਊ", "ਠ", "《", "†", "੡", "\U0001f60a", "\U0001f620", "਀"]
twin_texts = st.lists(st.sampled_from(list("ab \n\n") + LOW_BYTE_TWINS), max_size=400).map("".join)


@settings(max_examples=N, deadline=None)
@given(twin_texts, configs(), keeps,
       st.lists(st.sampled_from(["\n\n", "\n", " ", "a", "ab", "ਊ", "\nਊ"]), min_size=1, max_size=4,
                unique=True))
def test_wide_strings_with_low_byte_twins(text, cfg, keep, seps):
    size, overlap = cfg
    seps = seps + [""]
    assert fs_split(text, size, overlap, keep, seps=seps) == lc_split(text, size, overlap, keep, seps=seps)


@pytest.mark.parametrize("filler", ["ਊ", "ਪ", "\U0001f60a"])
def test_many_false_hits_then_separator(filler):
    # Hundreds of false byte hits before the real "\n", in both widths.
    text = (filler * 700 + "\n" + "x" * 50) * 3
    for size in (40, 300, 2000):
        assert fs_split(text, size, 0, True) == lc_split(text, size, 0, True)
    # The "\n" right where the byte search gives up and the plain loop takes over.
    for k in range(80):
        text = filler * k + "\n" + "x" * 5 + "\n" + filler * 3
        for size in (3, k + 2):
            assert fs_split(text, size, 0, True) == lc_split(text, size, 0, True)


@settings(max_examples=N, deadline=None)
@given(texts, st.integers(-2, 2), st.integers(0, 5), keeps, st.booleans())
def test_text_shorter_than_chunk_size(text, delta, overlap, keep, strip):
    # Around len(text) == chunk_size, where the short-text shortcut starts and
    # stops applying (only for kept separators, only when len < chunk_size).
    size = max(1, len(text) + delta)
    overlap = min(overlap, size)
    assert fs_split(text, size, overlap, keep, strip) == lc_split(text, size, overlap, keep, strip)


@pytest.mark.parametrize("text", ["", " ", "\n\n", " \t\xa0 ", "a", " a ", "\n\na\n\n\n\nb\n\n"])
@pytest.mark.parametrize("keep", [True, False, "start", "end"])
@pytest.mark.parametrize("strip", [True, False])
def test_short_text_edge_cases(text, keep, strip):
    for size in (len(text), len(text) + 1, 100):
        if size == 0:
            continue
        assert fs_split(text, size, 0, keep, strip) == lc_split(text, size, 0, keep, strip)


@settings(max_examples=N, deadline=None)
@given(texts, configs(), keeps, st.booleans(), st.booleans())
def test_spans(text, cfg, keep, strip, measured):
    size, overlap = cfg
    s = RecursiveSplitter(chunk_size=size, chunk_overlap=overlap, keep_separator=keep, strip_whitespace=strip,
                          length_function=(lambda t: (len(t) + 1) // 2) if measured else None)
    spans = s.split_spans(text)
    assert [c for c, _, _ in spans] == s.split_text(text)
    last = 0
    for chunk, start, end in spans:
        assert 0 <= start <= end <= len(text)
        assert start >= last  # chunks start in order
        last = start
        if keep or strip is False and chunk == text[start:end]:
            assert text[start:end] == chunk
        else:  # re-joined pieces: same words, maybe fewer separators in between
            assert text[start:end].split() == chunk.split()
