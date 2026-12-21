"""Drop-ins for LlamaIndex. Change one import line:

    # from llama_index.core.node_parser import SentenceSplitter, TokenTextSplitter
    from fast_text_splitter.llama_index import SentenceSplitter, TokenTextSplitter

Same nodes as LlamaIndex. Both classes subclass LlamaIndex's and keep its
splitting code; only the two slow parts are swapped out:

* Token counting. LlamaIndex tokenizes the same strings up to four times.
  Here every string is counted once per call, and words are remembered across
  calls. A tokenizer must return the same number of tokens every time for the
  same string, which every real one does.
* Finding sentence ends (NLTK's Punkt), see _punkt.py.
"""

from __future__ import annotations

from typing import Any

from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.node_parser import SentenceSplitter as _SentenceSplitter
from llama_index.core.node_parser import TokenTextSplitter as _TokenTextSplitter
from llama_index.core.utils import globals_helper

from ._punkt import fast_sentence_splitter

_SHORT = 32
_MAX_CACHED = 1 << 16


class _Counts(dict):
    """string -> range(number of tokens), counted on first use.

    ``counts.__getitem__`` stands in for the tokenizer: LlamaIndex only ever
    takes ``len()`` of the tokens, so a range will do instead of a list. Words
    stay for later calls, longer pieces are dropped after each call.
    """

    def __init__(self, tokenizer: Any) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.long: list[str] = []

    def __missing__(self, text: str) -> range:
        tokens = range(len(self.tokenizer(text)))
        if len(self) >= _MAX_CACHED:
            self.clear()
        self[text] = tokens
        if len(text) > _SHORT:
            self.long.append(text)
        return tokens

    def __reduce__(self) -> Any:  # pickling (parallel ingestion): leave the counts behind
        return _Counts, (self.tokenizer,)

    def end_call(self) -> None:
        # Fine with several threads: at worst a piece is counted again.
        long, self.long = self.long, []
        for text in long:
            self.pop(text, None)


class _Plain:
    """A stand-in ``self`` for LlamaIndex's splitting code.

    LlamaIndex's splitters are pydantic models, where reading a private
    attribute such as ``self._tokenizer`` costs far more than the cached count
    it is used for. This runs the very same methods on an ordinary object.
    """

    _METHODS = ("_split_text", "_split", "_merge", "_token_size", "_get_splits_by_fns", "_postprocess_chunks")

    def __init__(self, owner: Any, counts: _Counts) -> None:
        self._owner = owner
        self._tokenizer = counts.__getitem__
        for name in self._METHODS:
            function = getattr(type(owner).__mro__[2], name, None)  # LlamaIndex's class
            if function is not None:
                setattr(self, name, function.__get__(self))

    def __getattr__(self, name: str) -> Any:
        # Anything else comes from the real splitter; keep it for next time.
        value = getattr(self._owner, name)
        setattr(self, name, value)
        return value


class _CountOnce:
    """Mixin: count each piece's tokens once."""

    def _split_text(self, text: str, chunk_size: int) -> list[str]:
        if type(self) not in (SentenceSplitter, TokenTextSplitter):
            return super()._split_text(text, chunk_size)  # a subclass may override any of this
        counts = self._counts
        if counts is None or counts.tokenizer is not self._tokenizer:
            counts = self._counts = _Counts(self._tokenizer)
        try:
            return _Plain(self, counts)._split_text(text, chunk_size)
        finally:
            counts.end_call()


class TokenTextSplitter(_CountOnce, _TokenTextSplitter):
    __doc__ = _TokenTextSplitter.__doc__
    _counts: Any = PrivateAttr(default=None)


class SentenceSplitter(_CountOnce, _SentenceSplitter):
    __doc__ = _SentenceSplitter.__doc__
    _counts: Any = PrivateAttr(default=None)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        default = self._chunking_tokenizer_fn
        if getattr(default, "__qualname__", "") != "split_by_sentence_tokenizer.<locals>.<lambda>":
            return  # the user's own sentence tokenizer
        split = None

        def sentences(text: str) -> list[str]:
            nonlocal split
            if split is None:  # NLTK's data loads on first use, like LlamaIndex's
                split = fast_sentence_splitter(globals_helper.punkt_tokenizer) or default
            return split(text)

        self._chunking_tokenizer_fn = sentences
        self._split_fns = [sentences if fn is default else fn for fn in self._split_fns]


__all__ = ["SentenceSplitter", "TokenTextSplitter"]
