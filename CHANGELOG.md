# Changelog

## 0.2.0 (unreleased)

- `RecursiveCharacterTextSplitter.from_language(...)` now uses the C++ path for the 20 languages whose separators contain no regex syntax (Python, JS, TS, Java, Go, Rust, C/C++, ...). Output is unchanged; checked against LangChain with Hypothesis.
- `bench/bench.py --language python` benchmarks code splitting on the standard library's source.

## 0.1.0

- First release. `RecursiveSplitter` (C++ core) and `fast_text_splitter.langchain.RecursiveCharacterTextSplitter` (drop-in).
- Zero-copy reads of Python strings, parallel `split_texts`.
