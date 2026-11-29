"""Drop-in for LangChain. Change one import line:

    # from langchain_text_splitters import RecursiveCharacterTextSplitter
    from fast_text_splitter.langchain import RecursiveCharacterTextSplitter

Everything that works on LangChain's TextSplitter (split_documents,
create_documents, add_start_index, ...) keeps working, because we subclass it
and only replace split_text, the hot loop.
"""

from __future__ import annotations

from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter as _LC

from ._core import RecursiveSplitter

# Characters that make a regex pattern mean something other than its literal text.
_REGEX_META = frozenset(".^$*+?{}[]\\|()")


def _is_plain(pattern: str) -> bool:
    """True if ``pattern`` used as a regex matches exactly its own text.

    ``from_language`` turns on ``is_separator_regex``, but most of its separators
    (``"\\ndef "``, ``"\\nclass "``, ...) contain no regex syntax at all. For those,
    regex and literal splitting give the same chunks, including the join string
    LangChain uses when ``keep_separator=False``, so the C++ path is safe.
    """
    return not any(ch in _REGEX_META for ch in pattern)


class RecursiveCharacterTextSplitter(_LC):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The C++ path covers literal separators and len(). Regex separators are
        # fine too when none of them uses regex syntax (most of from_language).
        # Anything else (real regexes, token counting) falls back to LangChain.
        self._fast = None
        literal = not self._is_separator_regex or all(map(_is_plain, self._separators))
        if literal and self._length_function is len:
            self._fast = RecursiveSplitter(
                chunk_size=self._chunk_size,
                chunk_overlap=self._chunk_overlap,
                separators=self._separators,
                keep_separator=self._keep_separator,
                strip_whitespace=self._strip_whitespace,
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
