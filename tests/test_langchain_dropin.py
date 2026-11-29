from langchain_text_splitters import RecursiveCharacterTextSplitter as LC

from fast_text_splitter.langchain import RecursiveCharacterTextSplitter as FS

TEXT = "First paragraph here.\n\nSecond one, a bit longer than the first.\n\n" * 30


def test_split_documents_with_metadata_and_start_index():
    kw = dict(chunk_size=80, chunk_overlap=15, add_start_index=True)
    a = LC(**kw).create_documents([TEXT], metadatas=[{"src": "x"}])
    b = FS(**kw).create_documents([TEXT], metadatas=[{"src": "x"}])
    assert [(d.page_content, d.metadata) for d in a] == [(d.page_content, d.metadata) for d in b]


def test_uses_cpp_path_by_default():
    assert FS(chunk_size=50, chunk_overlap=0)._fast is not None


def test_falls_back_for_regex_and_custom_length():
    s = FS(chunk_size=50, chunk_overlap=0, separators=[r"\n+"], is_separator_regex=True)
    assert s._fast is None
    assert s.split_text(TEXT) == LC(chunk_size=50, chunk_overlap=0, separators=[r"\n+"],
                                    is_separator_regex=True).split_text(TEXT)
    words = FS(chunk_size=10, chunk_overlap=0, length_function=lambda t: len(t.split()))
    assert words._fast is None


# --- from_language -----------------------------------------------------------

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from langchain_text_splitters import Language

from fast_text_splitter.langchain import _is_plain



def _langs():
    out = []
    for lang in Language:
        try:
            LC.get_separators_for_language(lang)
        except ValueError:
            continue
        out.append(lang)
    return out


LANGS = _langs()
FAST_LANGS = [l for l in LANGS if all(map(_is_plain, LC.get_separators_for_language(l)))]
SLOW_LANGS = [l for l in LANGS if l not in FAST_LANGS]


def test_most_languages_get_the_fast_path():
    assert Language.PYTHON in FAST_LANGS and Language.JS in FAST_LANGS
    assert Language.MARKDOWN in SLOW_LANGS and Language.LATEX in SLOW_LANGS
    for lang in FAST_LANGS:
        assert FS.from_language(lang, chunk_size=50, chunk_overlap=0)._fast is not None
    for lang in SLOW_LANGS:
        assert FS.from_language(lang, chunk_size=50, chunk_overlap=0)._fast is None


def test_is_plain():
    assert _is_plain("\ndef ") and _is_plain("\n\n") and _is_plain("")
    assert not _is_plain("\n#{1,6} ") and not _is_plain("DIVISION.") and not _is_plain("\n| ")


# Code-ish text built from the separators themselves, so every level of the
# recursion gets exercised.
@st.composite
def code_case(draw):
    lang = draw(st.sampled_from(FAST_LANGS))
    seps = [s for s in LC.get_separators_for_language(lang) if s]
    pieces = st.one_of(st.sampled_from(seps), st.sampled_from(list("ab x_(){};:=\n\t")),
                       st.just("    "), st.just("漢"))
    text = "".join(draw(st.lists(pieces, max_size=200)))
    size = draw(st.integers(1, 80))
    overlap = draw(st.integers(0, size))
    keep = draw(st.sampled_from([True, False, "start", "end"]))
    strip = draw(st.booleans())
    return lang, text, size, overlap, keep, strip


@settings(max_examples=1500, deadline=None)
@given(code_case())
def test_from_language_matches_langchain(case):
    lang, text, size, overlap, keep, strip = case
    kw = dict(chunk_size=size, chunk_overlap=overlap, keep_separator=keep, strip_whitespace=strip)
    fast = FS.from_language(lang, **kw)
    assert fast._fast is not None
    assert fast.split_text(text) == LC.from_language(lang, **kw).split_text(text)
