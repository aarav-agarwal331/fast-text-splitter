"""Types of the C++ core. tests/test_types.py checks them against the real signatures."""

from collections.abc import Callable, Sequence
from typing import Any, Literal

class RecursiveSplitter:
    def __init__(
        self,
        chunk_size: int = 4000,
        chunk_overlap: int = 200,
        separators: Sequence[str] | None = None,
        keep_separator: bool | Literal["start", "end"] = True,
        strip_whitespace: bool = True,
        joins: Sequence[str] | None = None,
        patterns: list[Any] | None = None,
        length_function: Callable[[str], int] | None = None,
    ) -> None: ...
    @property
    def chunk_size(self) -> int: ...
    @property
    def chunk_overlap(self) -> int: ...
    def split_text(self, text: str) -> list[str]:
        """Split one text. Same output as LangChain's split_text."""
    def split_spans(self, text: str) -> list[tuple[str, int, int]]:
        """Like split_text, but returns (chunk, start, end) with the exact place each chunk was cut from."""
    def split_texts(self, texts: list[str], threads: int = 0) -> list[list[str]]:
        """Split many texts in parallel. threads=0 uses every core."""
    def split_texts_with_start_index(
        self, texts: list[str], threads: int = 0
    ) -> list[tuple[list[str], list[int]]]:
        """Like split_texts, with the same offsets as LangChain's add_start_index."""

def count_words(text: str) -> int: ...
def punkt_breaks(text: str, closing: str, decide: Callable[..., Any]) -> list[Any]: ...
def word_overlap_spans(chunks: list[str], split_length: int, split_overlap: int) -> tuple[Any, ...]: ...
