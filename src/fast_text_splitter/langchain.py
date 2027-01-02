"""Drop-in for LangChain. Change one import line:

    # from langchain_text_splitters import RecursiveCharacterTextSplitter
    from fast_text_splitter.langchain import RecursiveCharacterTextSplitter

Everything that works on LangChain's TextSplitter (split_documents,
create_documents, add_start_index, ...) keeps working, because we subclass it
and only replace split_text, the hot loop.
"""

from __future__ import annotations

import copy
import functools
import re
import sys
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter as _LC

from langchain_core.documents import Document

from ._core import RecursiveSplitter

try:  # Python 3.11+
    import re._compiler as _sre_compile
    import re._parser as _sre_parse
except ImportError:  # pragma: no cover - Python 3.9/3.10
    import sre_compile as _sre_compile  # type: ignore[no-redef]
    import sre_parse as _sre_parse  # type: ignore[no-redef]

_P = _sre_parse
_AT_END = _P.AT_END

# A compiled separator: (text to search for, how it matches). ``how`` is None
# for plain text, "$" for LaTeX's end-of-text anchor, or a node list for the
# C++ matcher:
#   ("c", negate, [(lo, hi), ...], space, min, max, greedy)   one character class,
#                                                              repeated min..max (-1: no limit)
#   ("rep", nodes, min, max, greedy)                           a repeated group
#   ("alt", [nodes, ...])                                      ordered alternation
#   ("not", nodes) / ("ahead", nodes)                          lookaheads
#   ("notbehind", nodes, width) / ("behind", nodes, width)     lookbehinds
_Compiled = "tuple[str, None | str | list[tuple]]"

_MAXREPEAT = _P.MAXREPEAT

_CATEGORIES = {
    _P.CATEGORY_DIGIT: r"\d", _P.CATEGORY_NOT_DIGIT: r"\D",
    _P.CATEGORY_WORD: r"\w", _P.CATEGORY_NOT_WORD: r"\W",
    _P.CATEGORY_SPACE: r"\s", _P.CATEGORY_NOT_SPACE: r"\S",
}


@functools.lru_cache(maxsize=None)
def _category_ranges(category: str) -> tuple[tuple[int, int], ...]:
    r"""The code points that ``\w``, ``\D``, ... match, as sorted ranges.

    Which characters are letters or digits depends on the Unicode version of
    the running Python, so we ask ``re`` itself instead of shipping a table.
    Takes a few hundredths of a second, once per category.
    """
    text = "".join(map(chr, range(sys.maxunicode + 1)))
    return tuple((m.start(), m.end() - 1) for m in re.finditer(f"{category}+", text))


@functools.lru_cache(maxsize=None)
def _cased() -> str:
    """Every character that has another case."""
    out = []
    for start in range(0, sys.maxunicode + 1, 256):
        block = "".join(map(chr, range(start, start + 256)))
        if block.lower() != block or block.upper() != block:  # few blocks have any
            out += [c for c in block if c.lower() != c or c.upper() != c]
    return "".join(out)


@functools.lru_cache(maxsize=1024)
def _any_case(op: Any, av: Any) -> tuple[tuple[int, int], ...]:
    """The characters with a case that one token matches when case is ignored.

    The rules have exceptions (``k`` also matches the Kelvin sign), so we ask
    ``re``. Characters without a case match as usual.
    """
    av = list(av) if isinstance(av, tuple) else av
    token = _P.SubPattern(_P.State(), [(op, av)])
    found = _sre_compile.compile(token, re.IGNORECASE | re.UNICODE).findall(_cased())
    return tuple(_merged((ord(c), ord(c)) for c in found))


def _char_class(op: Any, av: Any, flags: int) -> tuple[bool, list[tuple[int, int]], bool] | None:
    """One character position as (negate, ranges, also_matches_\\s), or None."""
    cc = _exact_class(op, av, flags)
    if cc is None or not flags & re.IGNORECASE or op is _P.ANY:
        return cc
    negate, ranges, space = cc
    # Look up what the class matches before it is negated.
    if op is _P.NOT_LITERAL:
        op = _P.LITERAL
    elif op is _P.IN:
        av = tuple(av[1:] if negate else av)
    return negate, _merged([*ranges, *_any_case(op, av)]), space


def _exact_class(op: Any, av: Any, flags: int) -> tuple[bool, list[tuple[int, int]], bool] | None:
    if op is _P.LITERAL:
        return False, [(av, av)], False
    if op is _P.NOT_LITERAL:
        return True, [(av, av)], False
    if op is _P.ANY:  # "." matches anything but "\n", unless DOTALL
        return (True, [], False) if flags & re.DOTALL else (True, [(10, 10)], False)
    if op is _P.IN:
        negate, ranges, space = False, [], False
        for i, (iop, iav) in enumerate(av):
            if iop is _P.NEGATE and i == 0:
                negate = True
            elif iop is _P.LITERAL:
                ranges.append((iav, iav))
            elif iop is _P.RANGE:
                ranges.append(tuple(iav))
            elif iop is _P.CATEGORY and iav is _P.CATEGORY_SPACE:
                space = True  # \s: same set as str.isspace() (Py_UNICODE_ISSPACE)
            elif iop is _P.CATEGORY and iav in _CATEGORIES:
                ranges.extend(_category_ranges(_CATEGORIES[iav]))
            else:
                return None
        return negate, ranges, space
    return None


def _anchor(av: Any, flags: int) -> list[tuple] | None:
    r"""``^``, ``$``, ``\A``, ``\Z`` and ``\b`` as lookarounds, or None."""
    any_char = ("c", True, [], False, 1, 1, True)
    not_newline = ("c", True, [(10, 10)], False, 1, 1, True)
    if av is _P.AT_BEGINNING and flags & re.MULTILINE:
        return [("notbehind", [not_newline], 1)]
    if av is _P.AT_BEGINNING or av is _P.AT_BEGINNING_STRING:
        return [("notbehind", [any_char], 1)]
    if av is _P.AT_END and flags & re.MULTILINE:
        return [("not", [not_newline])]
    if av is _P.AT_END:  # the end, or just before a final "\n"
        return [("ahead", [("c", False, [(10, 10)], False, 0, 1, True), ("not", [any_char])])]
    if av is _P.AT_END_STRING:
        return [("not", [any_char])]
    if av is _P.AT_BOUNDARY:
        word = [("c", False, list(_category_ranges(r"\w")), False, 1, 1, True)]
        return [("alt", [[("behind", word, 1), ("not", word)], [("notbehind", word, 1), ("ahead", word)]])]
    return None  # \B: what it does on "" depends on the Python version


def _nodes(tokens: Any, flags: int) -> list[tuple] | None:
    """Translate parsed regex tokens into the C++ matcher's nodes, or None."""
    out: list[tuple] = []
    for op, av in tokens:
        cc = _char_class(op, av, flags)
        if cc is not None:
            out.append(("c", cc[0], cc[1], cc[2], 1, 1, True))
        elif op is _P.MAX_REPEAT or op is _P.MIN_REPEAT:
            lo, hi, sub = av
            sub, hi, greedy = list(sub), -1 if hi == _MAXREPEAT else hi, op is _P.MAX_REPEAT
            cc = _char_class(*sub[0], flags) if len(sub) == 1 else None
            if cc is not None:
                out.append(("c", cc[0], cc[1], cc[2], lo, hi, greedy))
                continue
            inner = _nodes(sub, flags)
            if inner is None or _min_len(inner) == 0 or not _one_way(inner):
                return None
            out.append(("rep", inner, lo, hi, greedy))
        elif op is _P.SUBPATTERN:
            group, add_flags, del_flags, sub = av
            # A capturing group would add items to LangChain's re.split output.
            if group is not None or (add_flags | del_flags) & re.ASCII:
                # (?a:...) too: in CPython (?a:\D) and (?a:\D+) disagree on
                # which characters are digits.
                return None
            inner = _nodes(sub, (flags | add_flags) & ~del_flags)
            if inner is None:
                return None
            out.extend(inner)
        elif op is _P.BRANCH:
            alts = [_nodes(a, flags) for a in av[1]]
            if any(a is None for a in alts):
                return None
            out.append(("alt", alts))
        elif op is _P.ASSERT_NOT or op is _P.ASSERT:
            direction, sub = av
            inner = _nodes(sub, flags)
            if inner is None:
                return None
            if direction == 1:
                out.append(("not" if op is _P.ASSERT_NOT else "ahead", inner))
            else:
                width, longest = sub.getwidth()
                if width != longest:  # re refuses these; let LangChain raise its error
                    return None
                out.append(("notbehind" if op is _P.ASSERT_NOT else "behind", inner, width))
        elif op is _P.AT:
            anchor = _anchor(av, flags)
            if anchor is None:
                return None
            out.extend(anchor)
        else:  # backreferences, atomic groups, ...
            return None
    return out


def _min_len(nodes: list[tuple]) -> int:
    n = 0
    for nd in nodes:
        if nd[0] == "c":
            n += nd[4]
        elif nd[0] == "rep":
            n += nd[2] * _min_len(nd[1])
        elif nd[0] == "alt":
            n += min(_min_len(a) for a in nd[1])
    return n


def _always_empty(nodes: list[tuple]) -> bool:
    for nd in nodes:
        if nd[0] == "c" and nd[5] != 0:
            return False
        if nd[0] == "rep" and nd[3] != 0:  # the group itself never matches ""
            return False
        if nd[0] == "alt" and not all(map(_always_empty, nd[1])):
            return False
    return True


_Ranges = "list[tuple[int, int]]"


def _merged(ranges: Any) -> _Ranges:
    out: list[tuple[int, int]] = []
    for lo, hi in sorted(ranges):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _class_ranges(nd: tuple) -> _Ranges:
    """The code points one ("c", ...) node matches."""
    _, negate, ranges, space, *_ = nd
    found = _merged([*ranges, *(_category_ranges(r"\s") if space else ())])
    if not negate:
        return found
    out, at = [], 0
    for lo, hi in found:
        if at < lo:
            out.append((at, lo - 1))
        at = hi + 1
    if at <= sys.maxunicode:
        out.append((at, sys.maxunicode))
    return out


def _first_chars(nodes: list[tuple]) -> _Ranges:
    """The characters a match of ``nodes`` can start with (or a few more)."""
    out: list[tuple[int, int]] = []
    for nd in nodes:
        if nd[0] == "c":
            out += _class_ranges(nd)
        elif nd[0] == "rep":
            out += _first_chars(nd[1])
        elif nd[0] == "alt":
            for alt in nd[1]:
                out += _first_chars(alt)
        if _min_len([nd]) > 0:
            break
    return _merged(out)


def _overlap(a: _Ranges, b: _Ranges) -> bool:
    both = sorted(a + b)  # neither overlaps itself
    return any(x[1] >= y[0] for x, y in zip(both, both[1:]))


def _one_way(nodes: list[tuple]) -> bool:
    r"""True if ``nodes`` can match in at most one way at any position.

    Then a repeated group has only one list of places where each repeat ends,
    and the matcher can walk it in a loop. ``\r?\n`` is fine, because what
    follows ``\r?`` can't start with ``\r``. ``\n\s*`` isn't: ``\s*`` could stop early.
    """
    for i, nd in enumerate(nodes):
        if nd[0] in ("c", "rep"):
            if nd[0] == "rep" and not _one_way(nd[1]):
                return False
            lo, hi = (nd[4], nd[5]) if nd[0] == "c" else (nd[2], nd[3])
            rest = nodes[i + 1:]
            if lo != hi and (_min_len(rest) == 0 or _overlap(_first_chars([nd]), _first_chars(rest))):
                return False
        elif nd[0] == "alt" and not _always_empty([nd]):  # \b is one that is
            firsts = [_first_chars(alt) for alt in nd[1]]
            if not all(_min_len(alt) > 0 and _one_way(alt) for alt in nd[1]):
                return False
            if any(_overlap(a, b) for j, a in enumerate(firsts) for b in firsts[:j]):
                return False
    return True


def _compile_separator(pattern: str) -> _Compiled | None:
    r"""Turn one regex separator into something the C++ core can match exactly.

    ``from_language`` turns on ``is_separator_regex``, but most of its separators
    (``\ndef ``, ``\nclass ``, ...) contain no regex syntax at all; those become
    plain text. The rest use a small part of the regex language: escapes (R's
    ``\nlibrary\(``), character classes and ``.``, repeats of one character
    (Markdown's ``\n#{1,6} ``, RST's ``\n=+\n``), ``\s``, non-capturing
    alternation, lookaheads and lookbehinds (VB6's ``\n(?!End\s)(?:Public|...)\s+?Sub\s+``),
    and the ``$`` anchor (LaTeX). ``\w``, ``\d``, ``\b``, ``^`` and the scoped flags
    ``(?m:...)``, ``(?s:...)`` and ``(?i:...)`` work too, and so do most repeated groups, such as
    ``(?:\r?\n){2,}`` (see ``_one_way``). The C++ side matches those with a
    backtracking matcher that tries options in the same order as ``re``, so it
    finds the same matches. We ask Python's own regex parser, so anything else
    (capturing groups, ``\B``, ``(?a:...)``, repeated groups that can match
    the same text in two ways, patterns that match "" in some places and text in others) returns None and that
    splitter stays on LangChain's code.
    """
    try:
        parsed = _P.parse(pattern)
    except Exception:  # invalid regex: let LangChain raise its own error
        return None
    flags = parsed.state.flags
    # LangChain searches for "(" + pattern + ")" when it keeps the separator,
    # and there re raises an error for flags like "(?m)" (they have to come
    # first). Scoped flags such as "(?m:^# )" are fine.
    if flags & ~re.UNICODE:
        return None
    tokens = list(parsed)
    if not tokens:
        return ("", None) if pattern == "" else None
    if all(op is _P.AT and av is _AT_END for op, av in tokens):
        return pattern, "$"
    if all(op is _P.LITERAL for op, _ in tokens):
        return "".join(chr(av) for _, av in tokens), None
    nodes = _nodes(tokens, flags)
    if nodes is None or (_min_len(nodes) == 0 and not _always_empty(nodes)):
        return None
    return pattern, nodes  # type: ignore[return-value]


def _regex_literal(pattern: str) -> str | None:
    """The text ``pattern`` matches, if it only matches one fixed string."""
    c = _compile_separator(pattern)
    return c[0] if c is not None and c[1] is None else None


def _is_plain(pattern: str) -> bool:
    """True if ``pattern`` used as a regex matches exactly its own text."""
    return _regex_literal(pattern) == pattern


# Metadata made only of these is copied with dict() instead of deepcopy: the
# result is the same (a new dict holding the same immutable values) and it is
# ~7x cheaper, which matters because LangChain copies it once per chunk.
_ATOMS = frozenset((str, int, float, bool, type(None)))


# Token-counting length functions made by LangChain's own helpers
# (from_tiktoken_encoder, from_huggingface_tokenizer). They are pure: the same
# string always has the same token count.
_TOKEN_LENGTH_FUNCTIONS = frozenset((
    "TextSplitter._tiktoken_length_function.<locals>._tiktoken_encoder",
    "TextSplitter.from_tiktoken_encoder.<locals>._tiktoken_encoder",
    "TextSplitter.from_huggingface_tokenizer.<locals>._huggingface_tokenizer_length",
))


def _is_token_length_function(fn: Any) -> bool:
    return (getattr(fn, "__module__", None) == "langchain_text_splitters.base"
            and getattr(fn, "__qualname__", None) in _TOKEN_LENGTH_FUNCTIONS)


class _MemoLength:
    """Remembers token counts for the duration of one split_text call.

    LangChain's recursive split measures most of the text about three times:
    each piece once when it decides whether to split it further, again in
    _merge_splits, and words or sentences again inside every larger piece that
    had to be split. With a tokenizer that is nearly all of the run time.
    Counting each distinct string once gives the same numbers, in the same
    order of first use (so an error, e.g. a disallowed special token, is raised
    at the same point).
    """

    __slots__ = ("fn", "cache")

    def __init__(self, fn: Any) -> None:
        self.fn = fn
        self.cache: dict[str, int] = {}

    def __call__(self, text: str) -> int:
        cache = self.cache
        try:
            return cache[text]
        except KeyError:
            n = cache[text] = self.fn(text)
            return n


def _metadata_copier(metadata: Any) -> Any:
    if type(metadata) is dict and all(
        type(k) in _ATOMS and type(v) in _ATOMS for k, v in metadata.items()
    ):
        return dict
    return copy.deepcopy


class RecursiveCharacterTextSplitter(_LC):
    """LangChain's class with the splitting done in C++.

    One addition: ``add_start_index="exact"``. LangChain finds ``start_index``
    by searching for each chunk after the split, starting ``chunk_overlap``
    characters before the end of the previous one. When sizes are in tokens,
    that overlap is a number of tokens, so the search often starts too late and
    ``start_index`` is -1. ``True`` keeps LangChain's numbers; ``"exact"``
    gives the position each chunk was cut from. It also runs any other
    ``length_function`` in C++, so that function must always return the same
    length for the same string.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._exact = self._add_start_index == "exact"
        if isinstance(self._add_start_index, str) and not self._exact:
            raise ValueError(f'add_start_index must be True, False or "exact", got {self._add_start_index!r}')
        # The C++ path covers literal separators, with len() or one of
        # LangChain's own token counters. Regex separators are fine too when
        # _compile_separator can translate them (every from_language preset).
        # Anything else (other regexes, other length functions) falls back to
        # LangChain.
        self._fast = None
        self._memo = None
        count = None
        if self._length_function is not len:
            if not self._exact and not _is_token_length_function(self._length_function):
                return
            # Only used if a separator below keeps us on LangChain's code.
            count = self._length_function
            self._memo = self._length_function = _MemoLength(count)
        separators = list(self._separators)
        joins = patterns = None
        if self._is_separator_regex:
            compiled = [_compile_separator(p) for p in separators]
            if any(c is None for c in compiled):
                if self._exact:
                    bad = separators[compiled.index(None)]
                    raise ValueError(f'add_start_index="exact" does not support the separator regex {bad!r}')
                return
            # LangChain re-joins pieces with the raw pattern (keep_separator=False),
            # e.g. "\\nlibrary\\(" with its backslash, so pass that separately.
            joins = separators
            separators = [c[0] for c in compiled]  # type: ignore[index]
            patterns = [c[1] for c in compiled]  # type: ignore[index]
        self._fast = RecursiveSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            separators=separators,
            keep_separator=self._keep_separator,
            strip_whitespace=self._strip_whitespace,
            joins=joins,
            patterns=patterns,
            length_function=count,
        )

    def split_text(self, text: str) -> list[str]:
        if self._fast is None:
            memo = self._memo
            if memo is None:
                return super().split_text(text)
            try:
                return super().split_text(text)
            finally:
                # Don't keep the text alive. If another thread is splitting with
                # the same splitter, it just counts a few pieces again.
                memo.cache.clear()
        return self._fast.split_text(text)

    def create_documents(
        self, texts: list[str], metadatas: list[dict[Any, Any]] | None = None
    ) -> list[Document]:
        """Same as LangChain's create_documents (and so split_documents), but
        all texts are split in one parallel call and simple metadata is copied
        without deepcopy. Same Documents, same start_index."""
        if type(self).split_text is not RecursiveCharacterTextSplitter.split_text:
            if self._exact:
                raise TypeError('add_start_index="exact" needs the original split_text, but '
                                f"{type(self).__name__} overrides it")
            return super().create_documents(texts, metadatas)
        metadatas_ = metadatas or [{}] * len(texts)
        documents = []
        if self._fast is None:
            # Python path (token counting, other length functions, regexes the
            # C++ matcher doesn't cover): LangChain's loop, line for line, with
            # the cheaper metadata copy. Texts are split one at a time, so an
            # error surfaces exactly where LangChain's would.
            for i, text in enumerate(texts):
                index = 0
                previous_chunk_len = 0
                copier = None
                for chunk in self.split_text(text):
                    meta = metadatas_[i]
                    if copier is None:
                        copier = _metadata_copier(meta)
                    metadata = copier(meta)
                    if self._add_start_index:
                        offset = index + previous_chunk_len - self._chunk_overlap
                        index = text.find(chunk, max(0, offset))
                        metadata["start_index"] = index
                        previous_chunk_len = len(chunk)
                    documents.append(Document(page_content=chunk, metadata=metadata))
            return documents
        if not self._add_start_index:
            for i, (chunks, _) in enumerate(self._split_each(texts)):
                if not chunks:
                    continue
                meta = metadatas_[i]  # indexed like LangChain: too few metadatas raise IndexError
                copier = _metadata_copier(meta)
                for chunk in chunks:
                    documents.append(Document(page_content=chunk, metadata=copier(meta)))
            return documents
        # start_index is computed in C++ with LangChain's exact rule:
        # text.find(chunk, max(0, index + previous_chunk_len - chunk_overlap)).
        for i, (chunks, starts) in enumerate(self._split_each(texts)):
            if not chunks:
                continue
            meta = metadatas_[i]
            copier = _metadata_copier(meta)
            for chunk, start in zip(chunks, starts):
                metadata = copier(meta)
                metadata["start_index"] = start
                documents.append(Document(page_content=chunk, metadata=metadata))
        return documents

    def _split_each(self, texts: list[str]) -> Any:
        """(chunks, start_indexes) per text; start_indexes is None if not wanted."""
        fast, starts = self._fast, self._add_start_index
        if self._memo is not None:
            # A tokenizer can raise. One text at a time, so that happens where
            # LangChain's would; there's nothing to run in parallel anyway.
            for text in texts:
                if self._exact:
                    yield self._split_exact(text)
                elif starts:
                    yield fast.split_texts_with_start_index([text], 1)[0]
                else:
                    yield fast.split_text(text), None
        elif self._exact:
            for text in texts:
                yield self._split_exact(text)
        elif starts:
            yield from fast.split_texts_with_start_index(list(texts), 0)
        else:
            for chunks in fast.split_texts(list(texts), 0):
                yield chunks, None

    def _split_exact(self, text: str) -> tuple[list[str], list[int]]:
        spans = self._fast.split_spans(text)
        return [s[0] for s in spans], [s[1] for s in spans]

    def split_texts(self, texts: list[str], threads: int = 0) -> list[list[str]]:
        """Split many texts in parallel on all CPU cores."""
        if self._fast is None:
            return [RecursiveCharacterTextSplitter.split_text(self, t) for t in texts]
        return self._fast.split_texts(texts, threads)


__all__ = ["RecursiveCharacterTextSplitter"]
