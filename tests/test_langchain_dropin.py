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

from fast_text_splitter.langchain import _compile_separator, _is_plain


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
FAST_LANGS = [l for l in LANGS
              if all(_compile_separator(p) is not None for p in LC.get_separators_for_language(l))]
SLOW_LANGS = [l for l in LANGS if l not in FAST_LANGS]


def test_most_languages_get_the_fast_path():
    for lang in (Language.PYTHON, Language.JS, Language.R, Language.LATEX,
                 Language.COBOL, Language.HASKELL):
        assert lang in FAST_LANGS, lang
    # Variable-length regexes (repeats, \s+, lookarounds) stay on LangChain.
    assert set(SLOW_LANGS) == {Language.MARKDOWN, Language.RST, Language.VISUALBASIC6}
    for lang in FAST_LANGS:
        assert FS.from_language(lang, chunk_size=50, chunk_overlap=0)._fast is not None
    for lang in SLOW_LANGS:
        assert FS.from_language(lang, chunk_size=50, chunk_overlap=0)._fast is None


def test_is_plain():
    assert _is_plain("\ndef ") and _is_plain("\n\n") and _is_plain("")
    assert not _is_plain("\n#{1,6} ") and not _is_plain("DIVISION.") and not _is_plain("\n| ")
    assert not _is_plain("\nlibrary\\(")  # matches "\nlibrary(", but is not its own text


def test_compile_separator():
    assert _compile_separator("\nlibrary\\(") == ("\nlibrary(", None)
    assert _compile_separator("\n\\\\section{") == ("\n\\section{", None)
    assert _compile_separator("$$")[1] == "$"
    assert _compile_separator("\n| ")[1] == [(False, [(10, 10), (32, 32)])]
    assert _compile_separator("RUN.")[1][-1] == (True, [(10, 10)])
    assert _compile_separator("(?s)RUN.")[1][-1] == (True, [])
    assert _compile_separator("[^a-c]")[1] == [(True, [(97, 99)])]
    for slow in ["\n#{1,6} ", "\n-+\n", "a|bc", "(?i)abc", "(?m)$", "\\s", "(?=x)", "^", "x$"]:
        assert _compile_separator(slow) is None, slow


@pytest.mark.parametrize("keep", [True, False, "start", "end"])
def test_regex_join_string_matches_langchain(keep):
    # keep_separator=False re-joins pieces with the raw pattern, backslashes and
    # all ("\\nlibrary\\(" / "$$"). Odd, but it is what LangChain returns.
    seps = ["\nlibrary\\(", "$$", "\n| ", "x.", " ", ""]
    text = "a\nlibrary(b)\nlibrary(c) d xq e\n"
    for size in range(1, 30):
        kw = dict(chunk_size=size, chunk_overlap=0, separators=seps,
                  is_separator_regex=True, keep_separator=keep)
        assert FS(**kw)._fast is not None
        assert FS(**kw).split_text(text) == LC(**kw).split_text(text), size


# Code-ish text built from the separators themselves (and from text each regex
# separator matches), so every level of the recursion gets exercised.
@st.composite
def code_case(draw):
    lang = draw(st.sampled_from(FAST_LANGS))
    raw = [s for s in LC.get_separators_for_language(lang) if s]
    matches = [st.from_regex(s, fullmatch=True) for s in raw]
    pieces = st.one_of(st.sampled_from(raw), st.one_of(*matches),
                       st.sampled_from(list("ab x_(){};:=\n\t.$|\\")),
                       st.just("    "), st.just("漢"), st.just("😀"))
    text = "".join(draw(st.lists(pieces, max_size=200)))
    size = draw(st.integers(1, 80))
    overlap = draw(st.integers(0, size))
    keep = draw(st.sampled_from([True, False, "start", "end"]))
    strip = draw(st.booleans())
    return lang, text, size, overlap, keep, strip


@settings(max_examples=3000, deadline=None)
@given(code_case())
def test_from_language_matches_langchain(case):
    lang, text, size, overlap, keep, strip = case
    kw = dict(chunk_size=size, chunk_overlap=overlap, keep_separator=keep, strip_whitespace=strip)
    fast = FS.from_language(lang, **kw)
    assert fast._fast is not None
    assert fast.split_text(text) == LC.from_language(lang, **kw).split_text(text)
