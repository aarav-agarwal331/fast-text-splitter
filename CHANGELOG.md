# Changelog

## 0.1.0

First release.

- `RecursiveSplitter`: the C++ core, with no dependencies. Zero-copy reads of Python strings, and `split_texts` splits a batch in parallel across cores.
- `fast_text_splitter.langchain.RecursiveCharacterTextSplitter`: drop-in replacement for LangChain's class, with identical output (checked against LangChain with Hypothesis).
- `from_language(...)` uses the C++ path for all 27 of LangChain's languages. Plain-text separators are matched directly; regex separators (escapes, character classes, `\s`, greedy/lazy repeats of one character, non-capturing alternation, lookaheads, `$`) are translated by Python's regex parser into a small program that a backtracking matcher in C++ runs with `re`'s priorities. Anything outside that subset, and custom `length_function`s, fall back to LangChain.
- `bench/bench.py`, including `--language python|markdown|rst|vb6|latex` for code splitting.
- Wheels for Linux (x86_64, aarch64), macOS (Intel, Apple Silicon) and Windows, CPython 3.9 to 3.15.
