# Changelog

## 0.2.0 (unreleased)

- `RecursiveCharacterTextSplitter.from_language(...)` now uses the C++ path for the 20 languages whose separators contain no regex syntax (Python, JS, TS, Java, Go, Rust, C/C++, ...). Output is unchanged; checked against LangChain with Hypothesis.
- `from_language(...)` now also uses the C++ path for R, LaTeX, Haskell and COBOL (24/27 languages). Separators that are fixed-length regexes (escapes like `\(`, `.`, `[...]`, the `$` anchor) are matched exactly in C++; Python's regex parser decides which qualify. `keep_separator=False` reproduces LangChain's join with the raw pattern. Markdown, RST and VB6 still fall back. LaTeX: 16–22x on one thread (was a fallback).
- `from_language(...)` now uses the C++ path for all 27 languages, including Markdown, RST and VB6. Regex separators are translated by Python's regex parser into a small program (character classes, `\s`, greedy/lazy repeats of one character, non-capturing alternation, lookaheads) that a backtracking matcher in C++ runs with `re`'s priorities. Matches are searched only inside the piece being split, as `re` sees it. Checked with Hypothesis on randomly generated regexes. Markdown/RST 4–8x on one thread, VB6 1.2–2.5x.
- `RecursiveSplitter(..., joins=..., patterns=...)`: low-level options used by the drop-in class for the above.
- `bench/bench.py --language python` benchmarks code splitting on the standard library's source; `--language markdown|rst|vb6|latex` uses synthetic documents.

## 0.1.0

- First release. `RecursiveSplitter` (C++ core) and `fast_text_splitter.langchain.RecursiveCharacterTextSplitter` (drop-in).
- Zero-copy reads of Python strings, parallel `split_texts`.
