"""fast-text-splitter: LangChain-compatible recursive text splitting, in C++.

    >>> from fast_text_splitter import RecursiveSplitter
    >>> RecursiveSplitter(chunk_size=10, chunk_overlap=0).split_text("hello there world")
    ['hello', 'there', 'world']
"""

from ._core import RecursiveSplitter

__all__ = ["RecursiveSplitter"]
__version__ = "0.1.0"
