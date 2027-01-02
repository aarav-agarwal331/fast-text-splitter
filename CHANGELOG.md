# Changelog

## Unreleased

- **Separators that ignore case run in C++**, such as `\n(?i:chapter|section) \d+` and `(?i:<br\s*/?>)`. They used to fall back to LangChain. On 10 MB of generated text on one thread (CPU time), the three patterns tested are 6 to 14x faster than LangChain at 1000/200 and 10 to 16x at 200/20. Same chunks as LangChain.

- **Repeated groups run in C++**, such as `(?:\r?\n){2,}` for blank lines with Windows or Unix line endings, and `\n(?:[ \t]*\n)+`. They used to fall back to LangChain. On 10 MB of generated text on one thread (CPU time), these two are 4 to 15x faster than LangChain. Groups that could match the same text in more than one way, such as `(?:\n\s*)+`, still fall back. Same chunks as LangChain.

- **More regex separators run in C++**: `\w`, `\d`, `\W`, `\D`, `\S`, `\b`, `^`, `$`, `\A`, `\Z`, and the scoped flags `(?m:...)` and `(?s:...)`. So splitting before a Markdown heading with `(?m:^#{1,6} )`, or at numbered items with `\n\d+\. `, no longer falls back to LangChain. On 10 MB of generated text on one thread, heading and numbered-item patterns are 3 to 10x faster than LangChain at 1000/200 and 12 to 16x at 200/20. Same chunks as LangChain.

- **Fixed: flags at the start of a separator**, such as `(?s)a.b`. On Python 3.11 and newer LangChain raises an error for these when it keeps the separator, and the drop-in accepted them. It now does what LangChain does. Scoped flags such as `(?s:a.b)` work in both.

- **Lookbehind separators run in C++**, such as `(?<=\. )` and `(?<=[.!?])\s+` for splitting after a sentence. They used to fall back to LangChain. On 11.6 MB of generated English on one thread, they are 4 to 5x faster than LangChain at 1000/200 and 5 to 14x at 200/20. Patterns that only match between characters, such as `(?=[A-Z])`, work too. Same chunks as LangChain.

## 0.3.2 (2026-12-30)

- **`token_counter` takes model names**, such as `token_counter("gpt-4o")`. Before, only encoding names such as `"o200k_base"` worked, and a model name raised `ValueError`.

- **Types for `RecursiveSplitter`.** The package said it was typed, but the C++ class had no type information, so type checkers saw `Any` and editors couldn't complete its arguments. A misspelled argument such as `chunk_sise=` passed `mypy --strict`. It is now reported. The drop-in classes already had types.

- **Faster with `keep_separator=False` when the text has blank lines.** Chunks whose pieces are joined again were rebuilt one character at a time. With `separators=["\n", " ", ""]` at 1000/200, 10 MB of Python source takes 27 ms instead of 64 ms (LangChain: 47 ms, so it was slower than LangChain before). The default separators hardly change. Same chunks and positions.

- **Fixed: `token_counter` miscounted with tokenizers that truncate or pad.** The `tokenizer.json` of some embedding models does both. With `Tokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")` every string counted as 128 tokens, so `chunk_size=256` gave chunks of a few characters. Both settings are now ignored when counting, and your tokenizer isn't changed. tiktoken, `transformers` tokenizers and `from_huggingface_tokenizer` were not affected.

## 0.3.1 (2026-12-22)

- **`add_start_index="exact"`** in the LangChain drop-in sets `start_index` to the position each chunk was cut from. With `add_start_index=True`, LangChain searches for the chunk afterwards and treats a token overlap as characters, so with token sizes `start_index` is often -1 ([langchain#29884](https://github.com/langchain-ai/langchain/issues/29884)). On 625 Markdown and text files at 512/64 `cl100k_base` tokens, 1,396 of 4,485 were wrong. `True` still gives LangChain's numbers.
- **Splitters can be pickled and copied**, like LangChain's. 0.3.0 raised `TypeError: cannot pickle`, which broke `copy.deepcopy` and passing a splitter to another process (`multiprocessing`). Splitters that count tokens with `token_counter(...)` work too. (LangChain's own `from_tiktoken_encoder` splitters can be deep-copied but not pickled, and that is the same here.)
- **`token_counter` works with `tokenizers` 1.0**, where a `Tokenizer` has to be compiled before it can encode. 0.3.0 raised `TypeError` there.

## 0.3.0 (2026-12-21)

- **LlamaIndex drop-ins**, `fast_text_splitter.llama_index`: `TokenTextSplitter` (5 to 6x faster) and `SentenceSplitter` (1.4 to 1.7x), same chunks and nodes. LlamaIndex's code still does the splitting; each piece is tokenized once, and common sentence ends are found in C++.
- **Haystack drop-in**, `fast_text_splitter.haystack`: `RecursiveDocumentSplitter`, 2.3x faster by words and 3.5x with word overlap, same Documents.
- **Token counting in the C++ core.** `RecursiveSplitter(length_function=...)` works without LangChain, and `token_counter(...)` makes a length function from a tiktoken encoding or a Hugging Face tokenizer. LangChain's `from_tiktoken_encoder` / `from_huggingface_tokenizer` now use it too: 2.7x faster than LangChain on real text. Counts of short strings (up to 32 characters) are kept between calls, up to 65,536 of them.
- **`split_spans(text)`** returns `(chunk, start, end)` with the exact place each chunk was cut from, for characters and tokens.
- **Wheels for free-threaded Python** (3.14t, 3.15t) and **Windows on ARM**. Importing the package no longer turns the GIL back on.
- Fixed: `split_texts` could read freed memory if another thread changed the list while it was running. It now holds its own references to the strings.

## 0.2.0 (2026-12-20)

- `create_documents` / `split_documents` on the Python path (token counting with `from_tiktoken_encoder` / `from_huggingface_tokenizer`, any other `length_function`, regex separators the C++ matcher doesn't cover) now copy flat metadata with `dict()` instead of `copy.deepcopy`, as the C++ path already did. Same loop as LangChain's otherwise, so Documents, `start_index` and the order of errors (a too-short `metadatas`, a disallowed special token) are unchanged. With `cl100k_base` on 5 MB of prose: 2.54x → 2.61x faster than LangChain at 256/32 and 2.33x → 2.40x with `add_start_index`; small, because tokenizing is nearly all of the time. New tests (including a Hypothesis fuzz) and a 10k-case local fuzz with real tiktoken, 0 mismatches.
- `from_tiktoken_encoder` and `from_huggingface_tokenizer` are about 2.5x faster. Token counting still follows LangChain's algorithm in Python, but LangChain tokenizes most of the text about three times; the drop-in class now counts each distinct piece once per `split_text` call. Only those two helpers' length functions are memoised, because a tokenizer always gives the same count for the same string; other custom `length_function`s are left alone. With `cl100k_base` on 5 MB of prose: 0.34 s → 0.13 s at 256/32 tokens, 0.29 s → 0.12 s at 1000/200. Same chunks and the same errors as LangChain (new tests with a fake tokenizer, plus a 30k-case local fuzz with real tiktoken). `bench/bench.py --tiktoken cl100k_base` reproduces it.

- `add_start_index=True` offsets are now computed in C++, inside the parallel split, with LangChain's exact rule (`text.find(chunk, max(0, index + previous_chunk_len - chunk_overlap))`, -1 when not found). The search only scans from that offset to where the chunk was cut, which is usually a few hundred characters. On the 20 MB prose corpus at 1000/200, `split_documents` with start indexes takes 29 ms instead of 107 ms (LangChain: 223 ms, so 7.9x instead of 2.1x). Same Documents as LangChain: new tests (including a fuzz-found case where the chunk also occurs earlier and `find` returns that earlier position), a 20k-case `create_documents` fuzz with `from_language` and a 30k-case fuzz on repetitive texts, both with 0 mismatches.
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
