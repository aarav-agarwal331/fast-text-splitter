"""Drop-in for Haystack. Change one import line:

    # from haystack.components.preprocessors import RecursiveDocumentSplitter
    from fast_text_splitter.haystack import RecursiveDocumentSplitter

Same Documents as Haystack's component (ids, meta and overlap info included).
It subclasses Haystack's and keeps its splitting code. What's replaced is
measuring a piece, which Haystack does up to three times per piece and which
is where most of the time goes (words are counted in C++, and tokens once per
piece), and the word overlap.
"""

from __future__ import annotations

import hashlib
import inspect
from typing import Any

from haystack import Document, component
from haystack.components.preprocessors import RecursiveDocumentSplitter as _RecursiveDocumentSplitter
from haystack.components.preprocessors import recursive_splitter as _upstream

from ._core import count_words, word_overlap_spans

_MAX_CACHED = 1 << 16
_SHORT = 32


def _same_word_count() -> bool:
    """Does this Haystack version count words the way count_words does?"""
    class Words:
        split_units = "word"
        split_length = 1

    samples = ["", " ", "a", " a  b ", "a\nb c", "\f", "a \f b", "\n\n a", "x\t \t y", "\u3000 é 漢 \xa0"]
    try:
        count = _RecursiveDocumentSplitter._chunk_length
        return all(count(Words(), s) == count_words(s) for s in samples)
    except Exception:
        return False


def _fingerprint(function: Any) -> str:
    try:
        return hashlib.sha256(inspect.getsource(function).encode()).hexdigest()[:16]
    except (OSError, TypeError):
        return ""


# word_overlap_spans is a port of this Haystack method, so it's only used for
# versions of the method it was checked against. With any other version
# Haystack's own code runs.
_KNOWN_WORD_OVERLAP = {"e4184e68dff71356"}

_FAST_WORDS = _same_word_count()
_FAST_OVERLAP = _fingerprint(getattr(_RecursiveDocumentSplitter, "_apply_word_overlap", None)) in _KNOWN_WORD_OVERLAP


@component
class RecursiveDocumentSplitter(_RecursiveDocumentSplitter):
    __doc__ = _RecursiveDocumentSplitter.__doc__

    # (@component rebuilds the class, so zero-argument super() does not work here.)
    # Token counts: short pieces for the component's lifetime, long ones for one run.
    _short: dict[str, int] | None = None
    _long: dict[str, int] | None = None

    def _chunk_length(self, text: str) -> int:
        if self.split_units == "word" and _FAST_WORDS:
            return count_words(text)
        if self.split_units != "token":
            return _RecursiveDocumentSplitter._chunk_length(self, text)
        if self._short is None or self._long is None:
            self._short, self._long = {}, {}
        cache = self._short if len(text) <= _SHORT else self._long
        n = cache.get(text)
        if n is None:
            if len(cache) >= _MAX_CACHED:
                cache.clear()
            n = cache[text] = _RecursiveDocumentSplitter._chunk_length(self, text)
        return n

    def _apply_word_overlap(self, chunks: list[str]) -> list[tuple[int, int]]:
        if not _FAST_OVERLAP:
            return _RecursiveDocumentSplitter._apply_word_overlap(self, chunks)
        spans, warnings = word_overlap_spans(chunks, self.split_length, self.split_overlap)
        for _ in range(warnings):
            _upstream.logger.warning(
                "Overlap is the same as the previous chunk. "
                "Consider increasing the `split_length` parameter or decreasing the `split_overlap` parameter."
            )
        return spans

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, Any]:
        """Split documents into smaller ones. Same as Haystack's `run`."""
        try:
            return _RecursiveDocumentSplitter.run(self, documents)
        finally:
            if self._long:
                self._long = {}


__all__ = ["RecursiveDocumentSplitter"]
