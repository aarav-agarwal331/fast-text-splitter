"""fast-text-splitter: LangChain-compatible recursive text splitting, in C++.

    >>> from fast_text_splitter import RecursiveSplitter
    >>> RecursiveSplitter(chunk_size=10, chunk_overlap=0).split_text("hello there world")
    ['hello', 'there', 'world']

Chunk sizes in tokens instead of characters:

    RecursiveSplitter(chunk_size=512, chunk_overlap=64, length_function=token_counter("o200k_base"))
"""

from __future__ import annotations

import copy
from functools import partial
from typing import Any, Callable

from ._core import RecursiveSplitter

__all__ = ["RecursiveSplitter", "token_counter"]
__version__ = "0.3.1"


# Module-level functions, so a splitter that counts tokens can be pickled.
def _count_ordinary(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode_ordinary(text))


def _count_encoded(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _count_compiled(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False, truncation=None, padding=None))


def token_counter(tokenizer: Any = "o200k_base") -> Callable[[str], int]:
    """A ``length_function`` that counts tokens.

    ``tokenizer`` is the name of a tiktoken encoding or of an OpenAI model
    ("gpt-4o"), a tiktoken Encoding, a Hugging Face ``tokenizers.Tokenizer``,
    or a ``transformers`` tokenizer. Special tokens in the text are counted as
    ordinary text by tiktoken, and none are added.
    Truncation and padding set on a ``tokenizers.Tokenizer`` are ignored.
    """
    if isinstance(tokenizer, str):
        import tiktoken

        name = tokenizer
        if name in tiktoken.list_encoding_names():
            tokenizer = tiktoken.get_encoding(name)
        else:
            try:
                tokenizer = tiktoken.encoding_for_model(name)
            except KeyError:
                raise ValueError(
                    f"{name!r} is neither a tiktoken encoding nor a model it knows. "
                    "For a Hugging Face model, pass its tokenizer."
                ) from None
    if hasattr(tokenizer, "encode_ordinary"):  # tiktoken
        return partial(_count_ordinary, tokenizer)
    if not hasattr(tokenizer, "encode") and hasattr(tokenizer, "compile"):  # tokenizers 1.0
        tokenizer = tokenizer.compile()
    # The tokenizer.json of some embedding models cuts and pads every text to a
    # fixed length, so every count would be that length. Turn both off.
    if type(tokenizer).__name__ == "CompiledTokenizer":  # tokenizers 1.0
        return partial(_count_compiled, tokenizer)
    if getattr(tokenizer, "truncation", None) or getattr(tokenizer, "padding", None):
        tokenizer = copy.deepcopy(tokenizer)  # the caller's keeps its settings
        tokenizer.no_truncation()
        tokenizer.no_padding()
    if hasattr(tokenizer, "encode"):  # tokenizers, transformers
        return partial(_count_encoded, tokenizer)
    raise TypeError(f"don't know how to count tokens with {type(tokenizer).__name__}")
