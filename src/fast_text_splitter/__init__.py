"""fast-text-splitter: LangChain-compatible recursive text splitting, in C++.

    >>> from fast_text_splitter import RecursiveSplitter
    >>> RecursiveSplitter(chunk_size=10, chunk_overlap=0).split_text("hello there world")
    ['hello', 'there', 'world']

Chunk sizes in tokens instead of characters:

    RecursiveSplitter(chunk_size=512, chunk_overlap=64, length_function=token_counter("o200k_base"))
"""

from __future__ import annotations

from typing import Any, Callable

from ._core import RecursiveSplitter

__all__ = ["RecursiveSplitter", "token_counter"]
__version__ = "0.3.0"


def token_counter(tokenizer: Any = "o200k_base") -> Callable[[str], int]:
    """A ``length_function`` that counts tokens.

    ``tokenizer`` is a tiktoken encoding name or Encoding, a Hugging Face
    ``tokenizers.Tokenizer``, or a ``transformers`` tokenizer. Special tokens
    in the text are counted as ordinary text by tiktoken, and none are added.
    """
    if isinstance(tokenizer, str):
        import tiktoken

        tokenizer = tiktoken.get_encoding(tokenizer)
    if hasattr(tokenizer, "encode_ordinary"):  # tiktoken
        encode_ordinary = tokenizer.encode_ordinary
        return lambda text: len(encode_ordinary(text))
    if hasattr(tokenizer, "encode"):  # tokenizers, transformers
        encode = tokenizer.encode
        return lambda text: len(encode(text, add_special_tokens=False))
    raise TypeError(f"don't know how to count tokens with {type(tokenizer).__name__}")
