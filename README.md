# fast-text-splitter

[![PyPI](https://img.shields.io/pypi/v/fast-text-splitter)](https://pypi.org/project/fast-text-splitter/)
[![Python versions](https://img.shields.io/badge/python-3.9%20to%203.15-blue)](https://pypi.org/project/fast-text-splitter/)
[![tests](https://github.com/aarav-agarwal331/fast-text-splitter/actions/workflows/ci.yml/badge.svg)](https://github.com/aarav-agarwal331/fast-text-splitter/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

LangChain's `RecursiveCharacterTextSplitter`, rewritten in C++. Same chunks, 4 to 12x faster on one core, and up to ~50x when you split a batch of documents across cores.

```bash
pip install fast-text-splitter
```

Prebuilt wheels for Linux, macOS and Windows, CPython 3.9 to 3.15, so there's nothing to compile.

```python
# before
from langchain_text_splitters import RecursiveCharacterTextSplitter
# after
from fast_text_splitter.langchain import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = splitter.split_documents(docs)   # everything else works the same
```

That's the whole migration. `split_documents`, `create_documents`, `add_start_index` and metadata all behave exactly like LangChain, because the class subclasses LangChain's and only swaps out the inner loop.

No LangChain? Use the core directly. It has no dependencies:

```python
from fast_text_splitter import RecursiveSplitter

s = RecursiveSplitter(chunk_size=1000, chunk_overlap=200)
chunks = s.split_text(text)
batches = s.split_texts(list_of_texts)          # parallel, uses every core
```

## Benchmarks

200 MB of generated paragraphs (mixed English, accented Latin and CJK), best of 3 runs. Every run also checks that the output is identical to LangChain's.

**Apple M5 Max, 18 cores, Python 3.15**

| chunk_size / overlap | langchain-text-splitters | fast-text-splitter, 1 thread | fast-text-splitter `split_texts`, 18 threads |
|---|---:|---:|---:|
| 200 / 20 | 6.80 s | 0.55 s (12.3x) | 0.14 s (49.9x) |
| 1000 / 200 | 1.19 s | 0.14 s (8.8x) | 0.04 s (28.8x) |
| 4000 / 200 | 0.22 s | 0.06 s (3.9x) | 0.02 s (9.6x) |

**4-core Intel Xeon @ 2.1 GHz (cloud VM), Python 3.13, 20 MB**

| chunk_size / overlap | langchain-text-splitters | fast-text-splitter, 1 thread | fast-text-splitter `split_texts`, 4 threads |
|---|---:|---:|---:|
| 200 / 20 | 1.71 s | 0.13 s (12.9x) | 0.06 s (29.5x) |
| 1000 / 200 | 0.33 s | 0.03 s (9.8x) | 0.02 s (17.1x) |

The win is biggest at small chunk sizes, which is where LangChain does the most work. Run it yourself with `python bench/bench.py --mb 200 --chunk-size 200 --overlap 20`.

## Is it really identical?

That's the point of the project, so it's tested hard. `tests/test_parity.py` uses [Hypothesis](https://hypothesis.readthedocs.io) to throw thousands of random texts at both splitters (runs of newlines, tabs, `\r\n`, non-breaking spaces, CJK, emoji) with random chunk sizes, overlaps, separator lists and `keep_separator` modes, and requires the output to match exactly.

## What's supported

| option | fast-text-splitter |
|---|---|
| `chunk_size`, `chunk_overlap` | yes |
| `separators` (plain strings) | yes |
| `keep_separator` (`True`, `False`, `"start"`, `"end"`) | yes |
| `strip_whitespace` | yes |
| `from_language(...)`, all 27 of LangChain's languages | yes (see below) |
| `is_separator_regex=True` with escapes, `.`, `[...]`, `\s`, repeats of one character (`+`, `*?`, `{1,6}`), `(?:a\|b)`, lookaheads, `$` | yes |
| `is_separator_regex=True` with anything else (`\w`, `\b`, `^`, lookbehinds, capturing or repeated groups, flags) | falls back to LangChain automatically |
| `from_tiktoken_encoder(...)` / `from_huggingface_tokenizer(...)` | LangChain's algorithm, but each piece is tokenized once instead of ~3 times: about 2.5x faster |
| any other custom `length_function` | falls back to LangChain automatically |

The fallback means the drop-in class is never wrong, just not faster in those cases.

### Splitting code

`from_language` works on the drop-in class too, for all 27 languages. LangChain marks every language's separators as regexes, but most of them (`"\nclass "`, `"\ndef "`, `"\nfunction "`, ...) contain no regex syntax and are matched as plain text. The rest use a small part of the regex language: escapes (R's `"\nlibrary\("`), character classes and `.` (COBOL, Haskell), repeats of one character (Markdown's `"\n#{1,6} "`, RST's `"\n=+\n"`), `\s`, non-capturing alternation and lookaheads (VB6's `"\n(?!End\s)(?:Public|Private|...)\s+?Sub\s+"`) and the `$` anchor (LaTeX). Python's own regex parser translates those into a tiny program, and a backtracking matcher in C++ runs it with the same priorities as `re` (greedy vs. lazy, alternation order), so it finds exactly the same matches. Any separator outside that subset makes the splitter fall back to LangChain. With `keep_separator=False` LangChain re-joins pieces with the raw pattern text (e.g. a literal `$$` between pieces); the C++ path reproduces that too.

```python
from langchain_text_splitters import Language
from fast_text_splitter.langchain import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter.from_language(Language.PYTHON, chunk_size=1000, chunk_overlap=200)
```

On the Python standard library's own source (50 MB, Apple M5 Max) it's 4.4x faster on one thread at 1000/200 and 5.1x at 200/20, and about 19x with `split_texts`. Code files are small, so per-call overhead matters more than on long prose. `python bench/bench.py --language python` reproduces it, and `tests/test_langchain_dropin.py` checks parity with Hypothesis for every fast-path language. Synthetic documents (`--language markdown|rst|vb6|latex --mb 5`, one thread, 1000/200 and 200/20): Markdown 8.1x and 11.0x, RST 7.4x and 10.8x, LaTeX 18.0x and 16.4x, VB6 2.8x and 5.8x (10 to 23x with `split_texts`; VB6 is lowest because LangChain's own `re.split` is already fast on its lookahead patterns). All four used to fall back to LangChain.

## How it works

Short version: it reads Python's internal string buffer directly instead of copying it, and it tracks chunks as index ranges instead of building substrings. The long version, with the bugs along the way, is in [docs/DESIGN.md](docs/DESIGN.md).

## Development

```bash
pip install -e ".[test]"
pytest
python bench/bench.py
```

Wheels for Linux, macOS (Intel and Apple Silicon) and Windows, Python 3.9 to 3.15, are built by GitHub Actions on every release.

## License

MIT
