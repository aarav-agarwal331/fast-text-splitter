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
    # Capturing groups are not in the C++ matcher: stays on LangChain.
    s = FS(chunk_size=50, chunk_overlap=0, separators=[r"(the)"], is_separator_regex=True)
    assert s._fast is None
    assert s.split_text(TEXT) == LC(chunk_size=50, chunk_overlap=0, separators=[r"(the)"],
                                    is_separator_regex=True).split_text(TEXT)
    words = FS(chunk_size=10, chunk_overlap=0, length_function=lambda t: len(t.split()))
    assert words._fast is None


# --- from_language -----------------------------------------------------------

import re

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


def test_every_language_gets_the_fast_path():
    assert SLOW_LANGS == []
    # Older langchain-text-splitters (the newest one for Python 3.9/3.10) lacks some languages.
    for name in ("PYTHON", "JS", "R", "LATEX", "COBOL", "HASKELL", "MARKDOWN", "RST", "VISUALBASIC6"):
        lang = getattr(Language, name, None)
        assert lang is None or lang in FAST_LANGS, lang
    for lang in FAST_LANGS:
        assert FS.from_language(lang, chunk_size=50, chunk_overlap=0)._fast is not None


def test_is_plain():
    assert _is_plain("\ndef ") and _is_plain("\n\n") and _is_plain("")
    assert not _is_plain("\n#{1,6} ") and not _is_plain("DIVISION.") and not _is_plain("\n| ")
    assert not _is_plain("\nlibrary\\(")  # matches "\nlibrary(", but is not its own text


def _c(lo, hi=None, mn=1, mx=1, greedy=True, negate=False, space=False):
    """Shorthand for a one-character-class node."""
    return ("c", negate, [(lo, lo if hi is None else hi)] if lo is not None else [], space, mn, mx, greedy)


def test_compile_separator():
    assert _compile_separator("\nlibrary\\(") == ("\nlibrary(", None)
    assert _compile_separator("\n\\\\section{") == ("\n\\section{", None)
    assert _compile_separator("$$")[1] == "$"
    assert _compile_separator("\n| ")[1] == [("c", False, [(10, 10), (32, 32)], False, 1, 1, True)]
    assert _compile_separator("RUN.")[1][-1] == _c(10, negate=True)
    assert _compile_separator("(?s:RUN.)")[1][-1] == _c(None, negate=True)
    assert _compile_separator("[^a-c]")[1] == [_c(97, 99, negate=True)]
    # Repeats of one character, \s, lazy repeats, alternation, lookaheads.
    assert _compile_separator("\n#{1,6} ")[1] == [_c(10), _c(35, mx=6, mn=1), _c(32)]
    assert _compile_separator("\n=+\n")[1] == [_c(10), _c(61, mx=-1), _c(10)]
    assert _compile_separator("a\\s+?b")[1] == [_c(97), _c(None, space=True, mx=-1, greedy=False), _c(98)]
    assert _compile_separator("x(?!ab)")[1] == [_c(120), ("not", [_c(97), _c(98)])]
    assert _compile_separator("x(?=y)")[1] == [_c(120), ("ahead", [_c(121)])]
    alt = _compile_separator("\n(?:ab|cd)")[1]
    assert alt[0] == _c(10) and alt[1][0] == "alt"
    assert _compile_separator("(?:ab)+")[1] == [("rep", [_c(97), _c(98)], 1, -1, True)]
    assert _compile_separator("(?:\\r?\n){2,3}?")[1] == [("rep", [_c(13, mn=0), _c(10)], 2, 3, False)]
    # Repeated groups that could match the same text in more than one way.
    for slow in ["(?:a|ab)+", "(?:a+b?)+", "(?:\n\\s*)+", "(?:a*)+", "(?:\\s*\n){2,}", "(?:ab)*", "(?:(?:ab)*a)+", "(?:\\r\n|\n|\\r)+", "(ab)+"]:
        assert _compile_separator(slow) is None, slow
    for slow in ["(ab)", "a*", "(?<=a|bc)d", "(?i)abc", "(?ia:abc)", "(?a:\\D)", "(?m)^a", "(?=x)|a", "a|", "a\\B", "\\w*", "^|a"]:
        assert _compile_separator(slow) is None, slow


# Regex features one at a time, against LangChain (i.e. against re itself).
REGEX_CASES = [
    (["\n#{1,6} ", "\n", " ", ""], "a\n# b\n####### c\n## d\n###### e #\n#f"),
    (["\n=+\n", "\n-+\n", "\n", ""], "T\n===\nx\n=\n=\ny\n---\n\n-\nz"),
    (["\n\n.. *\n\n", "\n", ""], "a\n\n.. \n\nb\n\nxy  \n\nc\n\n.\n\n\n\nd"),
    # lazy \s+? then a word, \s is Unicode whitespace (U+3000, U+00A0, \x1c)
    (["\\n(?!End\\s)(?:Public|Private)\\s+?Sub\\s+", "\\n", " ", ""],
     "x\nPublic Sub a\nEnd Sub\nPrivate\u3000\xa0Sub\x1cb\nPublicSub c\nPrivate  Sub"),
    # lookahead may not see past the piece LangChain hands to re
    (["\n(?!ab)", "b", ""], "x\nab\nac\na"),
    (["c(?=d)", "\n", ""], "acd\nac\nc"),
    (["Y", "\n(?!Y)", ""], "qqqq\nYab\nqq\n\nY"),
    # alternation order decides the match length (re takes the first that works)
    (["x(?:a|ab)", "y(?:ab|a)", "\n", ""], "1xab2\n3yab4\n5xa"),
    (["[ab]{2,3}?c", "\n", ""], "aabc\nabbbc\nac"),
]


@pytest.mark.parametrize("seps,text", REGEX_CASES)
@pytest.mark.parametrize("keep", [True, False, "start", "end"])
def test_regex_features_match_langchain(seps, text, keep):
    for size in range(1, 25):
        for overlap in (0, size // 3):
            kw = dict(chunk_size=size, chunk_overlap=overlap, separators=seps,
                      is_separator_regex=True, keep_separator=keep)
            fast = FS(**kw)
            assert fast._fast is not None, seps
            assert fast.split_text(text) == LC(**kw).split_text(text), (size, overlap)


# Lookbehinds and patterns that only match "" (a cut between two characters).
# "(?<=\\. )" is in LangChain's own docs.
@pytest.mark.parametrize("keep", [True, False, "start", "end"])
@pytest.mark.parametrize("pat", [
    "(?<=\\. )", "(?<=[.!?])\\s+", "(?<=[.!?]) +(?=[A-Z])", "(?<!\\.) ", "(?=[A-Z])", "(?<=\n)(?=[A-Z])",
    "(?<=\n\n)", "(?<=\u3002)", "(?<=😀)", "(?<!a)(?=b)", "(?<=aa)", "(?<=a)a", "(?<=)x", "(?<=(?:ab|cd))",
])
def test_lookbehinds_match_langchain(pat, keep):
    texts = ["", ". ", "One. Two.  Three! Four? five. 6\n\nSeven. \nEight. ", "aaaa b aab. ab cdab x",
             "\u6f22\u3002\u6f22\u5b57\u3002\u3002 A. B", "a😀b😀😀 C. D", "Aa. bB\n\n\nCc"]
    for seps in ([pat], [pat, ""], ["\n\n", pat, " ", ""], [" ", pat]):
        for size in (1, 2, 3, 5, 9, 20):
            kw = dict(chunk_size=size, chunk_overlap=size // 3, separators=seps,
                      is_separator_regex=True, keep_separator=keep)
            assert FS(**kw)._fast is not None
            for text in texts:
                assert FS(**kw).split_text(text) == LC(**kw).split_text(text), (seps, size, text)


# Repeated groups.
@pytest.mark.parametrize("keep", [True, False, "start", "end"])
@pytest.mark.parametrize("pat", [
    "(?:\\r?\\n){2,}", "(?:\\r?\\n)+", "(?:\\r\\n|\\n){2}", "\\n(?:[ \\t]*\\n)+", "(?:- ){3,}", "(?:ab)+?b", "(?:ab){1,2}",
    "(?:ab)+a", "x(?:ab)*", "x(?:ab)*?b", "(?:ab){2,3}?(?=a)", "(?:\\w\\.)+", "(?:\\d+\\.)+ ", "(?:(?:ab)+c)+", "(?:ab(?!c))+",
    "(?:(?<=a)b|a){2,}", "(?m:(?:^#.*\\n)+)", "(?<=(?:ab){2})c", "a(?:bc){0}", "(?:\\b\\w+ )+",
])
def test_repeated_groups_match_langchain(pat, keep):
    texts = ["", "ab", "\n\n", "a\r\n\r\nb\n\nc\r\n\n\nd\re\r\rf\n", "a\n \t\n\n  \nb\n c", "x- - - y- - z- - - - w",
             "abababb ab abab xababb xb abababcabc ababa", "1.2.3. U.S.A. a.b 10.20. c", "# a\n# b\nc\n# d\n",
             "\u6f22\r\n\r\n\u5b57\U0001f600\n\nabab"]
    for seps in ([pat], [pat, ""], ["\n\n", pat, " ", ""], [" ", pat]):
        for size in (1, 2, 3, 5, 9, 20):
            kw = dict(chunk_size=size, chunk_overlap=size // 3, separators=seps,
                      is_separator_regex=True, keep_separator=keep)
            assert FS(**kw)._fast is not None
            for text in texts:
                assert FS(**kw).split_text(text) == LC(**kw).split_text(text), (seps, size, text)


def test_long_repeats_do_not_recurse():
    # One match of a million repeats: a matcher that calls itself for each
    # repeat runs out of stack here.
    text = "a" + "\r\n" * 1_000_000 + "b"
    for pat in ("(?:\\r?\\n){2,}", "(?:\\r?\\n)+?b"):
        kw = dict(chunk_size=10, chunk_overlap=0, separators=[pat], is_separator_regex=True, keep_separator=False)
        assert FS(**kw)._fast is not None
        assert FS(**kw).split_text(text) == LC(**kw).split_text(text)


# Character categories and anchors, on letters and digits from several scripts.
@pytest.mark.parametrize("keep", [True, False, "start", "end"])
@pytest.mark.parametrize("pat", [
    "\\d+\\. ", "\\w+", "\\W+", "\\D", "\\S+", "[\\w.]+", "[^\\w\\s]", "[^\\W\\d]", "[\\s\\d]",
    "\\b", "\\bb", "(?<=\\w)\\s", "(?<=\\d)(?=\\D)",
    "^", "^a", "\\Aa", "a$", "b\\Z", "a$\\n", "(?m:^)", "(?m:$)", "(?m:^#+ )", "(?m:^(?=\\d))", "(?m:^)a", "(?m:^)\\n", "(?<![^\\n]).", "(?m:\\.$)", "(?ms:^b.)", "\\n^",
])
def test_categories_and_anchors_match_langchain(pat, keep):
    texts = ["", "a", "\n", "a\n", "ab ba\n\nb.\n# a\n## 12. b\n3. c", "a1 \u0661\u0662. \u6f22\u5b57 \xe9_\xb2 b\u3000c\x1cd\xaa",
             "x\U0001d7d8\U0001f600 \U00020000a\nb\ud800"]
    for seps in ([pat], [pat, ""], ["\n\n", pat, " ", ""], ["\n", pat]):
        for size in (1, 2, 3, 5, 9, 20):
            kw = dict(chunk_size=size, chunk_overlap=size // 3, separators=seps,
                      is_separator_regex=True, keep_separator=keep)
            assert FS(**kw)._fast is not None
            for text in texts:
                assert FS(**kw).split_text(text) == LC(**kw).split_text(text), (seps, size, text)


@pytest.mark.parametrize("cat", ["\\d", "\\D", "\\w", "\\W", "\\s", "\\S"])
def test_categories_match_re_on_every_character(cat):
    # Every code point, in each of CPython's three string widths.
    kw = dict(chunk_size=1, chunk_overlap=0, separators=[cat + "+"], is_separator_regex=True,
              keep_separator=False, strip_whitespace=False)
    assert FS(**kw)._fast is not None
    for end in (0x100, 0x10000, 0x110000):
        text = "".join(map(chr, range(end)))
        assert FS(**kw).split_text(text) == LC(**kw).split_text(text)


@pytest.mark.parametrize("keep", [True, False, "start", "end"])
def test_lookbehind_sees_only_the_piece(keep):
    # LangChain runs re on the piece, so the "\n" or " " before it isn't there.
    text = "aaaa\nbcab ab\nbbbb bab b"
    for seps in (["\n", "(?<=\n)b", ""], ["\n", " ", "(?<= )b"], ["\n", "(?<!\n)b"], [" ", "(?<!\\s)(?=b)"]):
        for size in range(1, 12):
            kw = dict(chunk_size=size, chunk_overlap=0, separators=seps,
                      is_separator_regex=True, keep_separator=keep)
            assert FS(**kw)._fast is not None
            assert FS(**kw).split_text(text) == LC(**kw).split_text(text), (seps, size)


# Ignoring case.
@pytest.mark.parametrize("keep", [True, False, "start", "end"])
@pytest.mark.parametrize("pat", [
    "(?i:\\nchapter )", "\\n(?i:chapter|section) \\d+", "(?im:^(?:chapter|part)\\b)", "(?i:<br\\s*/?>)", "(?i:k)", "(?i:[^k])",
    "(?i:[a-f]{2})", "(?i:s(?-i:s))", "(?i:\u03c3)", "(?i:stra\xdfe)", "(?<=(?i:end))\\s", "(?i:x(?!y))", "(?i:(?:ab)+)", "(?i:\\w!)",
])
def test_ignoring_case_matches_langchain(pat, keep):
    texts = ["", "intro\nChapter 1\nx\nCHAPTER 2\nsection 3 SECTION\nSeCtIoN 44 y", "a<br>b<BR/>c<Br />d< br>",
             "kK\u212ak sS\u017fSs \u03c3\u03c2\u03a3 STRASSE Stra\xdfe STRA\u1e9eE", "End x END\ty end\nXy xz XZ abABaB Ab ABc w! W! !"]
    for seps in ([pat], ["\n", pat, " ", ""]):
        for size in (1, 2, 5, 9, 20):
            kw = dict(chunk_size=size, chunk_overlap=size // 3, separators=seps,
                      is_separator_regex=True, keep_separator=keep)
            assert FS(**kw)._fast is not None
            for text in texts:
                assert FS(**kw).split_text(text) == LC(**kw).split_text(text), (seps, size, text)


@pytest.mark.parametrize("cls", [
    "k", "s", "i", "\u0130", "\u0131", "\u0345", "\u03b8", "\ufb05", "\u1e9e", "\xb5", "\u24d0", "\U00010428", "1", "\\n", "[^s]", "[a-z]", "[A-Z_]",
    "[^a-z]", "[Z-a]", "[\u0370-\u03ff]", "[\\wx]", "\\W", "[^\\Wk]", "\\D", "[\\sk]", ".",
])
def test_ignoring_case_matches_the_same_characters_as_re(cls):
    # Every code point, because a few match surprising ones (K and the Kelvin sign).
    from fast_text_splitter.langchain import _class_ranges
    (node,) = _compile_separator(f"(?i:{cls})")[1]
    text = "".join(map(chr, range(0x110000)))
    want = [(m.start(), m.end() - 1) for m in re.finditer(f"(?i:{cls})+", text)]
    assert _class_ranges(node) == want


# Random small regexes built from the supported pieces, on text made of the
# same characters. Checks the matcher against re itself (via LangChain).
_ATOMS = ["a", "b", "\\n", " ", ".", "[ab]", "[^a]", "\\s", "\\w", "\\W", "\\d", "[^\\w ]", "\\S"]
_ANCHORS = ["^", "$", "\\b", "\\A", "\\Z"]


@st.composite
def regex_case(draw):
    def piece(depth):
        kind = draw(st.sampled_from(["atom", "rep", "alt", "look", "anchor", "group"] if depth < 2 else ["atom", "rep"]))
        if kind == "anchor":
            return draw(st.sampled_from(_ANCHORS))
        if kind == "group":
            return "(?:" + seq(depth + 1) + ")" + draw(st.sampled_from(["+", "?", "*", "{1,3}", "{2}", "+?", "*?", "{2,}"]))
        atom = draw(st.sampled_from(_ATOMS))
        if kind == "atom":
            return atom
        if kind == "rep":
            q = draw(st.sampled_from(["+", "?", "*", "{1,3}", "{2}", "+?", "*?", "{0,2}?"]))
            return atom + q
        if kind == "alt":
            alts = [seq(depth + 1) for _ in range(draw(st.integers(2, 3)))]
            return "(?:" + "|".join(alts) + ")"
        if draw(st.booleans()):  # re wants a fixed width in a lookbehind
            fixed = "".join(draw(st.lists(st.sampled_from(_ATOMS), min_size=1, max_size=3)))
            return draw(st.sampled_from(["(?<!", "(?<="])) + fixed + ")"
        return draw(st.sampled_from(["(?!", "(?="])) + seq(depth + 1) + ")"

    def seq(depth):
        return "".join(piece(depth) for _ in range(draw(st.integers(1, 3))))

    if draw(st.booleans()):
        pat = "a" + seq(0)  # starts with a character, so it can't match ""
    else:  # starts with (and may be nothing but) a lookaround
        pat = draw(st.sampled_from(["(?<=a)", "(?<=a )", "(?<=[ab])", "(?<!b)", "(?=b)", "(?<=\\n)", "^", "\\b", "$"]))
        pat += draw(st.sampled_from(["", "(?!a)", "(?<!ab)"])) if draw(st.booleans()) else seq(0)
    pat = draw(st.sampled_from(["%s", "%s", "(?m:%s)", "(?m:%s)", "(?ms:%s)", "(?i:%s)", "(?im:%s)"])) % pat
    # Where pat sits matters: later separators run on pieces of the text, and
    # re must not see (e.g. in a lookahead) past the end of the piece.
    seps = ["\n", " "]
    seps.insert(draw(st.integers(0, 2)), pat)
    seps.append("")
    text = "".join(draw(st.lists(st.sampled_from(list("abAB1. \n\t") + ["\u3000", "\xe9", "\u0661"]), max_size=60)))
    size = draw(st.integers(1, 20))
    overlap = draw(st.integers(0, size))
    keep = draw(st.sampled_from([True, False, "start", "end"]))
    return seps, text, size, overlap, keep


@settings(max_examples=3000, deadline=None)
@given(regex_case())
def test_random_regexes_match_langchain(case):
    seps, text, size, overlap, keep = case
    kw = dict(chunk_size=size, chunk_overlap=overlap, separators=seps,
              is_separator_regex=True, keep_separator=keep)
    fast = FS(**kw)
    if fast._fast is None:  # e.g. a pattern that only sometimes matches ""; must still be right
        assert any(_compile_separator(sep) is None for sep in seps)
    assert fast.split_text(text) == LC(**kw).split_text(text)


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


@pytest.mark.parametrize("lang", list(Language))
def test_from_language_short_texts(lang):
    # Short code snippets take the short-text shortcut; they must still match.
    try:
        lc = LC.from_language(lang, chunk_size=200, chunk_overlap=20)
    except ValueError:
        pytest.skip("language not supported by LangChain")
    fs = FS.from_language(lang, chunk_size=200, chunk_overlap=20)
    snippets = ["", "  \n", "x = 1\n", "\nclass A:\n    pass\n\n\ndef f():\n    return 1\n",
                "# Title\n\nSome text.\n\n## Sub\n\nMore.\n", "\\section{A}\ntext $x$\n",
                "Public Sub Foo()\nEnd Sub\n" * 3]
    for s in snippets:
        for t in (s, s[:199], (s * 20)[:199], (s * 20)[:200], (s * 20)[:201]):
            assert fs.split_text(t) == lc.split_text(t), (lang, t)


# --- create_documents / split_documents fast path -----------------------------

from langchain_core.documents import Document

from fast_text_splitter.langchain import _metadata_copier


def _docs(ds):
    return [(d.page_content, d.metadata) for d in ds]


@pytest.mark.parametrize("start_index", [False, True])
@pytest.mark.parametrize("keep", [True, False, "start", "end"])
def test_create_documents_matches_langchain(start_index, keep):
    texts = [TEXT, "", "short", TEXT[::-1], "aaaa " * 200, "x" * 500]
    metas = [{"src": i, "ok": True, "score": 0.5, "none": None} for i in range(len(texts))]
    kw = dict(chunk_size=60, chunk_overlap=20, add_start_index=start_index, keep_separator=keep)
    assert _docs(FS(**kw).create_documents(texts, metas)) == _docs(LC(**kw).create_documents(texts, metas))
    assert _docs(FS(**kw).create_documents(texts)) == _docs(LC(**kw).create_documents(texts))


def test_split_documents_from_language_matches_langchain():
    code = "def f():\n    return 1\n\n\nclass A:\n    def g(self):\n        pass\n" * 40
    docs = [Document(page_content=code, metadata={"path": "a.py"}),
            Document(page_content=code[:300], metadata={"path": "b.py"})]
    kw = dict(chunk_size=120, chunk_overlap=30, add_start_index=True)
    fs = FS.from_language(Language.PYTHON, **kw)
    assert fs._fast is not None
    assert _docs(fs.split_documents(docs)) == _docs(LC.from_language(Language.PYTHON, **kw).split_documents(docs))


def test_create_documents_metadata_is_copied_per_chunk():
    flat = {"src": "x"}
    nested = {"src": "x", "tags": ["a"], "inner": {"k": 1}}
    docs = FS(chunk_size=40, chunk_overlap=0).create_documents([TEXT, TEXT], [flat, nested])
    first, last = docs[0], docs[-1]
    first.metadata["src"] = "changed"
    last.metadata["tags"].append("b")
    last.metadata["inner"]["k"] = 2
    assert flat == {"src": "x"}
    assert nested == {"src": "x", "tags": ["a"], "inner": {"k": 1}}
    others = [d for d in docs if d is not first and d is not last]
    assert all(d.metadata["src"] == "x" for d in others)
    assert all(d.metadata.get("tags", ["a"]) == ["a"] for d in others)


def test_metadata_copier_only_shortcuts_plain_flat_dicts():
    class D(dict):
        pass

    class S(str):
        pass

    assert _metadata_copier({"a": 1, "b": "x", 3: None, "f": 1.5, "t": False}) is dict
    for meta in ({"a": [1]}, {"a": {"b": 1}}, {"a": (1,)}, D(a=1), {"a": S("x")}, {S("k"): 1}):
        assert _metadata_copier(meta) is not dict


def test_create_documents_too_few_metadatas_raises_like_langchain():
    kw = dict(chunk_size=60, chunk_overlap=0)
    with pytest.raises(IndexError):
        LC(**kw).create_documents([TEXT, TEXT], [{"a": 1}])
    with pytest.raises(IndexError):
        FS(**kw).create_documents([TEXT, TEXT], [{"a": 1}])


def test_create_documents_respects_split_text_override():
    class Upper(FS):
        def split_text(self, text):
            return [c.upper() for c in super().split_text(text)]

    docs = Upper(chunk_size=60, chunk_overlap=0).create_documents([TEXT])
    assert docs and all(d.page_content == d.page_content.upper() for d in docs)


@settings(max_examples=300, deadline=None)
@given(
    texts=st.lists(st.text(alphabet=st.sampled_from(list("ab \n.é検")), max_size=300), max_size=5),
    chunk_size=st.integers(5, 80),
    overlap_frac=st.floats(0, 0.9),
    keep=st.sampled_from([True, False, "start", "end"]),
)
def test_create_documents_fuzz(texts, chunk_size, overlap_frac, keep):
    kw = dict(chunk_size=chunk_size, chunk_overlap=int(chunk_size * overlap_frac),
              add_start_index=True, keep_separator=keep)
    metas = [{"i": i} for i in range(len(texts))]
    assert _docs(FS(**kw).create_documents(texts, metas)) == _docs(LC(**kw).create_documents(texts, metas))


def _py_start_indexes(text, chunks, overlap):
    out, index, prev = [], 0, 0
    for chunk in chunks:
        index = text.find(chunk, max(0, index + prev - overlap))
        out.append(index)
        prev = len(chunk)
    return out


@settings(max_examples=400, deadline=None)
@given(
    texts=st.lists(st.text(alphabet=st.sampled_from(list("aab  \n.é検😀")), max_size=400), max_size=6),
    chunk_size=st.integers(3, 60),
    overlap_frac=st.floats(0, 0.95),
    keep=st.sampled_from([True, False, "start", "end"]),
    strip=st.booleans(),
)
def test_cpp_start_index_matches_text_find(texts, chunk_size, overlap_frac, keep, strip):
    # Repetitive alphabet on purpose: chunks often also occur before the place
    # they were cut from, where find() must return the earlier match.
    fs = FS(chunk_size=chunk_size, chunk_overlap=int(chunk_size * overlap_frac),
            keep_separator=keep, strip_whitespace=strip)
    got = fs._fast.split_texts_with_start_index(texts, 2)
    assert [c for c, _ in got] == fs._fast.split_texts(texts, 2)
    for text, (chunks, starts) in zip(texts, got):
        assert starts == _py_start_indexes(text, chunks, fs._chunk_overlap)


def test_cpp_start_index_not_found_is_minus_one():
    # keep_separator=False with a regex separator re-joins with the raw
    # pattern, so the chunk is not in the text and find() gives -1.
    kw = dict(chunk_size=12, chunk_overlap=0, separators=[r"\.", " "],
              is_separator_regex=True, keep_separator=False, add_start_index=True)
    text = "aaaa.bbbb.cccc.dddd.eeee"
    fs = FS(**kw)
    assert fs._fast is not None
    docs = _docs(fs.create_documents([text]))
    assert docs == _docs(LC(**kw).create_documents([text]))
    assert [m["start_index"] for _, m in docs] == [-1, -1, 20]


def test_start_index_finds_earlier_repeat_like_langchain():
    # Found by fuzzing: with repetitive text the chunk also occurs before the
    # place it was cut from, and LangChain's text.find returns that earlier
    # match (38 vs 36 here). Returning the cut position would be wrong.
    text = "a a a a a a a a a aba a a a aaa a aba a a a a a a a a a a a a a a a a a a a "
    kw = dict(chunk_size=20, chunk_overlap=16, add_start_index=True, keep_separator=False,
              strip_whitespace=False, separators=["\n", " ", ""])
    assert _docs(FS(**kw).create_documents([text])) == _docs(LC(**kw).create_documents([text]))
