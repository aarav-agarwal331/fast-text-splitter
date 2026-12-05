"""Drop-in for LangChain. Change one import line:

    # from langchain_text_splitters import RecursiveCharacterTextSplitter
    from fast_text_splitter.langchain import RecursiveCharacterTextSplitter

Everything that works on LangChain's TextSplitter (split_documents,
create_documents, add_start_index, ...) keeps working, because we subclass it
and only replace split_text, the hot loop.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter as _LC

from ._core import RecursiveSplitter

try:  # Python 3.11+
    import re._parser as _sre_parse
except ImportError:  # pragma: no cover - Python 3.9/3.10
    import sre_parse as _sre_parse  # type: ignore[no-redef]

_P = _sre_parse
_AT_END = _P.AT_END

# A compiled separator: (text to search for, how it matches). ``how`` is None
# for plain text, "$" for LaTeX's end-of-text anchor, or a list of
# (negate, [(lo, hi), ...]) character classes, one per position.
_Compiled = "tuple[str, None | str | list[tuple[bool, list[tuple[int, int]]]]]"


def _char_class(op: Any, av: Any, flags: int) -> tuple[bool, list[tuple[int, int]]] | None:
    """One position of a fixed-length pattern, or None if it is not a single character."""
    if op is _P.LITERAL:
        return False, [(av, av)]
    if op is _P.NOT_LITERAL:
        return True, [(av, av)]
    if op is _P.ANY:  # "." matches anything but "\n", unless DOTALL
        return (True, []) if flags & re.DOTALL else (True, [(10, 10)])
    if op is _P.IN:
        negate, ranges = False, []
        for i, (iop, iav) in enumerate(av):
            if iop is _P.NEGATE and i == 0:
                negate = True
            elif iop is _P.LITERAL:
                ranges.append((iav, iav))
            elif iop is _P.RANGE:
                ranges.append(tuple(iav))
            else:  # \s, \w, ... depend on Unicode tables; leave them to re
                return None
        return negate, ranges
    return None


def _compile_separator(pattern: str) -> _Compiled | None:
    r"""Turn one regex separator into something the C++ core can match exactly.

    ``from_language`` turns on ``is_separator_regex``, but most of its separators
    (``\ndef ``, ``\nclass ``, ...) contain no regex syntax at all. Others only
    use escapes (R's ``\nlibrary\(``, LaTeX's ``\n\\section{``), single-character
    wildcards or classes (COBOL's ``\nSTOP RUN.``, Haskell's ``\n| ``, which
    Python reads as ``[\n ]``), or the ``$`` anchor (LaTeX). All of these have
    one fixed match length, so leftmost-first search finds the same matches as
    ``re``. We ask Python's own regex parser, so anything else (repeats,
    alternation of strings, lookarounds, ``\s``, case-insensitive flags)
    returns None and that splitter stays on LangChain's code.
    """
    try:
        parsed = _P.parse(pattern)
    except Exception:  # invalid regex: let LangChain raise its own error
        return None
    flags = parsed.state.flags
    if flags & (re.IGNORECASE | re.MULTILINE):
        return None
    tokens = list(parsed)
    if not tokens:
        return ("", None) if pattern == "" else None
    if all(op is _P.AT and av is _AT_END for op, av in tokens):
        return pattern, "$"
    if all(op is _P.LITERAL for op, _ in tokens):
        return "".join(chr(av) for _, av in tokens), None
    classes = [_char_class(op, av, flags) for op, av in tokens]
    if any(c is None for c in classes):
        return None
    return pattern, classes  # type: ignore[return-value]


def _regex_literal(pattern: str) -> str | None:
    """The text ``pattern`` matches, if it only matches one fixed string."""
    c = _compile_separator(pattern)
    return c[0] if c is not None and c[1] is None else None


def _is_plain(pattern: str) -> bool:
    """True if ``pattern`` used as a regex matches exactly its own text."""
    return _regex_literal(pattern) == pattern


class RecursiveCharacterTextSplitter(_LC):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The C++ path covers literal separators and len(). Regex separators are
        # fine too when each one only matches a fixed string (most of
        # from_language). Anything else (real regexes, token counting) falls
        # back to LangChain.
        self._fast = None
        if self._length_function is not len:
            return
        separators = list(self._separators)
        joins = patterns = None
        if self._is_separator_regex:
            compiled = [_compile_separator(p) for p in separators]
            if any(c is None for c in compiled):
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
        )

    def split_text(self, text: str) -> list[str]:
        if self._fast is None:
            return super().split_text(text)
        return self._fast.split_text(text)

    def split_texts(self, texts: list[str], threads: int = 0) -> list[list[str]]:
        """Split many texts in parallel on all CPU cores."""
        if self._fast is None:
            return [super(RecursiveCharacterTextSplitter, self).split_text(t) for t in texts]
        return self._fast.split_texts(texts, threads)


__all__ = ["RecursiveCharacterTextSplitter"]
