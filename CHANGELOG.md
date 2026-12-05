# Changelog

## 0.2.0 (unreleased)

- `RecursiveCharacterTextSplitter.from_language(...)` now uses the C++ path for the 20 languages whose separators contain no regex syntax (Python, JS, TS, Java, Go, Rust, C/C++, ...). Output is unchanged; checked against LangChain with Hypothesis.
- `from_language(...)` now also uses the C++ path for R, LaTeX, Haskell and COBOL (24/27 languages). Separators that are fixed-length regexes (escapes like `\(`, `.`, `[...]`, the `$` anchor) are matched exactly in C++; Python's regex parser decides which qualify. `keep_separator=False` reproduces LangChain's join with the raw pattern. Markdown, RST and VB6 still fall back. LaTeX: 16–22x on one thread (was a fallback).
- `RecursiveSplitter(..., joins=..., patterns=...)`: low-level options used by the drop-in class for the above.
- `bench/bench.py --language python` benchmarks code splitting on the standard library's source.

## 0.1.0

- First release. `RecursiveSplitter` (C++ core) and `fast_text_splitter.langchain.RecursiveCharacterTextSplitter` (drop-in).
- Zero-copy reads of Python strings, parallel `split_texts`.
