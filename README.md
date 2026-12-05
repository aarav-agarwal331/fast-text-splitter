# fast-text-splitter

LangChain's `RecursiveCharacterTextSplitter`, rewritten in C++. Same chunks, 4 to 12x faster on one core, and up to ~50x when you split a batch of documents across cores.

```bash
pip install fast-text-splitter
```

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
| `from_language(...)`, 24 of LangChain's 27 languages | yes (see below) |
| `is_separator_regex=True` with fixed-length patterns (escapes, `.`, `[...]`, `$`) | yes |
| `is_separator_regex=True` with variable-length regexes (`+`, `{1,6}`, `\s+`, lookarounds) | falls back to LangChain automatically |
| custom `length_function` (e.g. token counting) | falls back to LangChain automatically |

The fallback means the drop-in class is never wrong, just not faster in those two cases.

### Splitting code

`from_language` works on the drop-in class too. LangChain marks every language's separators as regexes, but most of them (`"\nclass "`, `"\ndef "`, `"\nfunction "`, ...) contain no regex syntax, and most of the rest only use escapes (R's `"\nlibrary\("`, LaTeX's `"\n\\\\section{"`), single-character wildcards or classes (COBOL's `"\nSTOP RUN."`, Haskell's `"\n| "`) or the `$` anchor (LaTeX). All of those have one fixed match length, so the C++ core matches them exactly; Python's own regex parser decides which separators qualify. 24 languages use the C++ path: Python, JS, TS, Java, Go, Rust, C, C++, C#, Kotlin, Scala, Swift, Ruby, PHP, Lua, Elixir, Solidity, Proto, PowerShell, HTML, R, LaTeX, Haskell and COBOL. Markdown, RST and VB6 use variable-length regexes (`#{1,6}`, `=+`, `\s+`, lookaheads) and fall back to LangChain. With `keep_separator=False` LangChain re-joins pieces with the raw pattern text (e.g. a literal `$$` between pieces); the C++ path reproduces that too.

```python
from langchain_text_splitters import Language
from fast_text_splitter.langchain import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter.from_language(Language.PYTHON, chunk_size=1000, chunk_overlap=200)
```

On the Python standard library's own source (50 MB, Apple M5 Max) it's 3.0x faster on one thread at 1000/200 and 4.3x at 200/20, and 17 to 20x with `split_texts`. Code files are small, so per-call overhead matters more than on long prose. `python bench/bench.py --language python` reproduces it, and `tests/test_langchain_dropin.py` checks parity with Hypothesis for every fast-path language. On a 5.8 MB synthetic LaTeX document (before: fallback, 1x) it's 22x faster at 1000/200 and 16x at 200/20 on one thread.

## How it works

Short version: it reads Python's internal string buffer directly instead of copying it, and it tracks chunks as index ranges instead of building substrings. The long version, with the bugs along the way, is in [docs/DESIGN.md](docs/DESIGN.md).

## Development

```bash
pip install -e ".[test]"
pytest
python bench/bench.py
```

Wheels for Linux, macOS (Intel and Apple Silicon) and Windows, Python 3.9 to 3.13, are built by GitHub Actions on every release.

## License

MIT
