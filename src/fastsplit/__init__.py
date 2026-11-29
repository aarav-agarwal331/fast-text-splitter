"""fastsplit: LangChain-compatible recursive text splitting, in C++.

    >>> from fastsplit import RecursiveSplitter
    >>> RecursiveSplitter(chunk_size=10, chunk_overlap=0).split_text("hello there world")
    ['hello', 'there', 'world']
"""

from ._core import RecursiveSplitter

__all__ = ["RecursiveSplitter"]
__version__ = "0.1.0"
