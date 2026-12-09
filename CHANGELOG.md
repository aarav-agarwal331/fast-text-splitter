# Changelog

## Unreleased

- Faster `split_documents` / `create_documents`. All texts are now split in one parallel `split_texts` call, and metadata made only of strings, numbers, booleans and `None` is copied with `dict()` instead of `copy.deepcopy` (same result, ~7x cheaper; anything else is still deep-copied). On the 20 MB prose corpus at 1000/200 (26.5k chunks), `split_documents` takes 28 ms instead of 45 ms (LangChain: 148 ms, so 5.3x instead of 3.3x). With `add_start_index=True`: 109 ms instead of 124 ms (LangChain 222 ms); most of what's left is LangChain's `text.find` per chunk, which we keep for identical offsets. Subclasses that override `split_text` keep the old per-text path. Same Documents as LangChain (new parity tests plus a 20k-case fuzz of `create_documents`, `from_language` included).
- Less overhead for texts just over `chunk_size`. The runs of short pieces are merged in place instead of being copied to a second list, the first match of the chosen separator is reused instead of being searched for again, and the newline index reserves its memory up front. With 1000/200: a 1,100-character text takes ~430 ns instead of ~515 ns, 3,000 characters ~835 ns instead of ~965 ns (about 15% faster). Output unchanged.
- Short texts skip the separator search. With `keep_separator` on (the default), a text shorter than `chunk_size` always comes back as one chunk, the stripped text, so the core now returns that directly. A 500-character text takes about 175 ns instead of 715 ns; on a corpus of small Python files `from_language` goes from 3.1x to 3.7x faster than LangChain, and default separators from 6.4x to 7.4x. With `keep_separator=False` the old path is kept, because re-joining can change the text there. New parity tests around `len(text) == chunk_size`.
- Faster regex and newline separators: a first-character table per pattern, a per-document index of newline positions shared by every `"\n"`-led separator, and a `memchr`-based search for strings stored as UCS-2/UCS-4. VB6 goes from 1.2x to 2.8x faster than LangChain on one thread (2.5x to 5.8x at 200/20). Python source goes from 3.0x to 4.4x, Markdown from 4.2x to 8.1x and RST from 4.0x to 7.4x. Output unchanged (same Hypothesis parity tests, plus new ones for wide strings).

## 0.1.0

First release.

- `RecursiveSplitter`: the C++ core, with no dependencies. Zero-copy reads of Python strings, and `split_texts` splits a batch in parallel across cores.
- `fast_text_splitter.langchain.RecursiveCharacterTextSplitter`: drop-in replacement for LangChain's class, with identical output (checked against LangChain with Hypothesis).
- `from_language(...)` uses the C++ path for all 27 of LangChain's languages. Plain-text separators are matched directly; regex separators (escapes, character classes, `\s`, greedy/lazy repeats of one character, non-capturing alternation, lookaheads, `$`) are translated by Python's regex parser into a small program that a backtracking matcher in C++ runs with `re`'s priorities. Anything outside that subset, and custom `length_function`s, fall back to LangChain.
- `bench/bench.py`, including `--language python|markdown|rst|vb6|latex` for code splitting.
- Wheels for Linux (x86_64, aarch64), macOS (Intel, Apple Silicon) and Windows, CPython 3.9 to 3.15.
