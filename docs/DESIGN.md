# How fast-text-splitter works

A walkthrough of the design. Each section covers one decision, why it was made, and how it was tested.

## 1. What the algorithm does

LangChain's recursive splitter takes a list of separators, by default `["\n\n", "\n", " ", ""]`, and works like this:

1. Find the first separator that actually appears in the text.
2. Split the text on it.
3. Walk the pieces. Small pieces (shorter than `chunk_size`) are saved up and later **merged** into chunks. A piece that is too big is split again **recursively** with the remaining, finer separators.
4. Merging packs pieces into a chunk until the next one would overflow `chunk_size`. It then emits the chunk and drops pieces from the front until what's left fits within `chunk_overlap`. Those leftover pieces start the next chunk, and that's where the overlap comes from.

So paragraphs are kept together when possible, then lines, then words, then characters as a last resort.

Files: `cpp/splitter.cpp`, functions `split_recursive` (steps 1 to 3) and `merge` (step 4). They are line-for-line ports of `_split_text` and `_merge_splits` in `langchain_text_splitters`, so read the two side by side.

## 2. Why "identical output" is the hard part

Being fast is easy if you're allowed to be slightly different. A drop-in replacement isn't allowed that, because people's search indexes and tests depend on exact chunk boundaries. Three things had to match exactly:

- **Length = Python's `len()`**, which counts *code points*, not bytes. In UTF-8, `é` is 2 bytes and `🙂` is 4, so counting bytes would shift every boundary on non-English text.
- **`strip()`** has to treat exactly the same characters as whitespace as Python's `str.isspace()`. That includes things like U+3000 (the ideographic space) and U+00A0 (the non-breaking space). See `is_py_space`.
- **Every edge case in the merge loop**, including the odd ones (next section).

## 3. Testing: Hypothesis against the real thing

`tests/test_parity.py` doesn't check hand-written expected outputs. It runs *both* splitters on random input and asserts they agree. The random text uses a deliberately small alphabet full of separators and odd whitespace, so collisions and edge cases come up constantly. When a test fails, Hypothesis shrinks the input to the smallest failing case.

**Bug it found:** with `text=" "` and `chunk_size=1`, LangChain returns `[" "]`, a whitespace-only chunk. When the splitter runs out of separators, LangChain appends the oversized piece *without* calling `strip()`. The C++ version was stripping it. A hand-written test would never have tried that input. The fix is in `split_recursive`, with a comment.

## 4. Version 1 was only 2x faster. Here's why, and the fix

The first version converted each Python string to `std::u32string` (UTF-32), split it into lots of small `u32string` pieces, then converted the chunks back. It was correct, but only **2x** faster than LangChain. Profiling showed why:

- the UTF-32 encode and decode alone took about 0.08 s of the 0.18 s total
- every piece was a separate heap allocation

LangChain is faster than you'd expect because `re.split` and `str.join` are already C code inside CPython. To win by a lot, the overhead had to go.

**Fix A: zero-copy input (PEP 393).** CPython already stores every `str` as a flat array of fixed-width code points. The width is 1 byte if every character is ≤ U+00FF, 2 bytes if every character is ≤ U+FFFF, and 4 bytes otherwise. `PyUnicode_KIND` and `PyUnicode_DATA` give you that array directly. The core is a template, `Run<C>`, compiled three times for `char`, `char16_t` and `char32_t`, and it reads Python's buffer with no copy. Since each element is one code point, indices match `len()` automatically.

**Fix B: spans instead of substrings.** Every piece the splitter creates is a contiguous range of the original text, even with `keep_separator` (the separator is attached to one side of the piece). So pieces are just `Span{begin, end}`: two integers and no allocation. A merged chunk is usually one bigger span. Only at the very end does each chunk become a Python `str`, via `PyUnicode_FromKindAndData` straight from the buffer slice.

The one exception is `keep_separator=False` with repeated separators. There the joined chunk isn't a substring of the input, so it's built as a real string. `emit_joined` checks which case applies.

Result: **4 to 12x on one core** (up to ~50x on 18 cores), with identical output.

**Fix C: the merge window.** LangChain drops pieces from the front of the chunk with `current_doc = current_doc[1:]`, which copies the list each time. Here the current chunk is just two indices into the piece array, `start` and `end`, and dropping a piece is `++start`.

## 5. Multi-core: releasing the GIL

Python's Global Interpreter Lock lets only one thread run Python code at a time. The C++ core never touches Python objects, so the bindings release the GIL (`py::gil_scoped_release`) while it runs. That means:

- `split_text` lets other Python threads keep working during a long split.
- `split_texts` runs a pool of C++ threads over a list of documents. Each thread grabs the next document from a shared atomic counter, which balances better than fixed slices because documents vary a lot in length.
- `split_documents` and `create_documents` go through the same pool: LangChain's version calls `split_text` once per document, ours splits the whole list in one `split_texts` call and then builds the `Document`s with LangChain's exact loop. With `add_start_index`, each worker also computes the offsets right after splitting a text (`split_texts_with_start_index`), using `text.find`'s rule: the first occurrence at or after `max(0, index + previous_chunk_len - chunk_overlap)`. When the chunk is a slice cut at position `b` at or after that offset, the answer can't be later than `b`, so only starts in `[offset, b]` are compared. It can be earlier than `b` on repetitive text, which is why we search instead of returning `b`. After that change, splitting is the smallest part of `split_documents`; per-chunk `Document` construction and `text.find` dominate.

Why this is safe: Python strings are immutable, and the call holds its own reference to every string (see section 9). So the raw buffers can't change or be freed while the threads read them. All Python objects are created after the GIL is re-acquired.

## 6. Packaging: so `pip install` just works

Most users can't compile C++. GitHub Actions uses `cibuildwheel` to build pre-compiled wheels for Linux (x86_64 and ARM), macOS (Intel and Apple Silicon) and Windows (x64 and ARM), for Python 3.9 to 3.15, and runs the full test suite against each wheel (only `test_core.py` on free-threaded Python and Windows on ARM, where not all of LangChain's dependencies have wheels). The build uses `scikit-build-core` with CMake, and pybind11 for the bindings.

**Portability bug avoided:** an early draft used `std::basic_string_view<uint8_t>`. That compiles with GCC but not with recent versions of Apple's libc++, which removed `char_traits` for non-character types. Switching to `char` / `char16_t` / `char32_t` fixed it. Note that `char` can be signed, so the code converts through `unsigned char` (see `cp()`).

## 7. Regex separators: a tiny matcher instead of a regex engine

`from_language` hands LangChain's separators over as regexes. Linking a full regex engine (RE2, PCRE) would add a dependency and still not match Python's `re` exactly in corner cases, and "identical output" is the whole point. Instead, `_compile_separator` in `langchain.py` runs Python's *own* regex parser (`re._parser`) and translates the result into a short list of nodes: a character class (with `\s`, negation, and a repeat count `min..max`, greedy or lazy), an ordered alternation, a lookahead, or a lookbehind. `\w`, `\d` and their negations become a sorted list of code point ranges, read from `re` itself the first time one is used, because which characters are letters depends on the Unicode version of the running Python. The C++ side looks up Latin-1 in a table and uses binary search for the rest. Anchors are written as lookarounds: `(?m:^)` is `(?<![^\n])`, and `\b` is `(?:(?<=\w)(?!\w)|(?<!\w)(?=\w))`. A pattern that starts with `(?m:^)` is only tried at the start of the piece and after each newline in the index. A repeated group such as `(?:\r?\n){2,}` is accepted if the group never matches `""` and can match in only one way at any position, which `_one_way` checks by comparing character sets: after `\r?` comes `\n`, and the two don't overlap. Then the places where a repeat can end form a single list, so the matcher finds them in a loop and tries the rest of the pattern from the last one back (or from the first one on, if lazy). A general version would call itself once per repeat and run out of stack on a long run of newlines. Inside `(?i:...)`, each class also gets the other cases of its characters. The rules have exceptions (`k` also matches the Kelvin sign U+212A), so `_any_case` compiles that one token with `re` and asks which of the cased characters it matches. A test compares 26 classes with `re` on every code point. Anything else (capturing groups, other repeated groups such as `(?:\n\s*)+`, `\B`, `(?a:...)`, flags for the whole pattern, or a pattern that matches `""` in some places and text in others) returns None and the splitter falls back to LangChain.

The C++ side (`match` in `splitter.cpp`) is a backtracking matcher: at each choice point it tries options in the order `re` does (most repeats first for greedy, fewest first for lazy, alternatives left to right) and takes the first one for which the rest of the pattern matches. That gives the same leftmost match *and the same length* as `re`. Two details matter:

- **The search never looks past the piece.** LangChain calls `re.split` on the substring it is splitting, so a lookahead or a `$` at the end of a piece can't see the text after it. Our spans point into the whole document, so every search is bounded by the span's end. A mutation test (letting lookaheads see the whole text) made 3 tests fail.
- **Matches vary in length**, so `split_on` takes each match's length from the matcher instead of assuming a fixed separator size.

For speed, the literal text every match starts with (`"\nElseIf"` for `"\nElseIf\s+"`) is found with `find()` first, and the matcher only runs there. Three more things made VB6 go from 1.2x to 2.8x (and 2.5x to 5.8x at 200/20), and sped up every other language too:

- **First-character set.** For each pattern we collect the character classes that can match the first character after the literal prefix (lookaheads consume nothing, so they're skipped, which only widens the set) and keep a 256-entry table. Most VB6 newlines are followed by indentation or a comment, so they fail one table lookup instead of going into the matcher.
- **A newline index.** VB6 has 14 separators, nearly all starting with `"\n"`, and `split_recursive` searches a piece for each of them in turn. So each piece was scanned up to 14 times. Now the first search builds a list of every `"\n"` position in the document, and every search for a `"\n"`-led separator (literal or pattern) walks that list instead. This also helped Python, Markdown and RST.
- **memchr for 2- and 4-byte strings.** `std::u16string_view::find` checks one code unit at a time. A profile showed that loop as the hottest code on any text with a code point above U+00FF, because CPython then stores the whole string as UCS-2. `find_unit` runs `memchr` on the low byte and checks each hit for alignment and the full value. Text where that byte is common (Gurmukhi is U+0A00–U+0A7F, so its low bytes are often 0x0A, the byte for `"\n"`) would give a false hit at almost every character, so after 32 misses it falls back to the plain loop. `test_wide_strings_with_low_byte_twins` and `test_many_false_hits_then_separator` cover those cases, including a `"\n"` at exactly the point where it switches to the plain loop. A mutation test that starts the plain loop one unit too late fails them.

**Short texts.** For many small files (a code repository, chat messages) the fixed cost per call matters more than throughput. When the separator is kept, the pieces of any split concatenate back to the text, and if `len(text) < chunk_size` every piece is shorter than `chunk_size`, so `_merge_splits` puts them all into one chunk: the text itself, stripped. `Run::go` now returns that without searching for a separator. Two details matter, and the tests pin both: the bound is strict (at `len(text) == chunk_size` a piece with no separator in it is not "good" and LangChain recurses into it), and the shortcut is off for `keep_separator=False`, where empty pieces are dropped and the rest re-joined with the separator, so `"a\n\n\n\nb"` comes back as `"a\n\nb"`. Making the bound `<=`, or dropping the `keep` check, each makes tests fail.

**Texts just over `chunk_size`.** These still go through the full split, and there the fixed costs showed: `split_recursive` copied every short piece into a second "good splits" list (as LangChain does), and `split_on` searched again for the separator match that choosing the separator had just found. The short pieces are always a run of consecutive splits, so `merge` now takes that run in place, and the first match is passed along. About 15% faster at 1.1k–4.4k characters. Mutation checks: an off-by-one in the reused match length, or in the run boundary, each fails the suite.

**Lookbehinds and empty matches.** `(?<=\. )` (split after a sentence) is a common separator, and it matches `""`: a cut between two characters. `re.split` accepts empty matches, and after one the next search starts a character later. That is the only extra rule needed when *every* match is empty. A pattern that is sometimes empty (`(?<=a)a?`) can also match text right after an empty match, so those stay on LangChain. A lookbehind has a fixed width, so the matcher steps back that far and matches forward. It can't step back past the start of the piece, for the same reason that lookaheads stop at its end. If the lookbehind is plain text, the search jumps between its occurrences. That takes 11.6 MB of generated English with `(?<=\. )` from 229 ms (LangChain) to 17 ms at 200/20, and from 17 ms to 4 ms at 1000/200 (Apple M5 Max, one thread).

Testing: besides the per-language Hypothesis test, `test_random_regexes_match_langchain` builds random small regexes from all supported pieces and compares against LangChain. Breaking lazy repeats, alternation order, or the span bound each makes the suite fail.

**Token counting.** LangChain tokenizes the same strings about three times: each piece once when deciding whether to split it further, again in `_merge_splits`, and every word or sentence again inside each larger piece that had to be split (5.3 MB tokenized for a 1.8 MB corpus at 256/32). In the C++ core, `Run<C, Measured>` takes piece lengths from a callback instead of from the span: `split_recursive` measures a piece once and `merge` reuses the number. The binding (`PySplitter::length_of`) looks the piece up in a dict first. Strings up to 32 characters, mostly words, stay in that dict across calls because they keep coming back; longer ones are remembered for one call. The order in which strings are first counted is LangChain's, so a tokenizer that raises does so at the same point.

Two shortcuts of the character path are off here, because token counts don't add up (`"ab"` can be one token while `"a"` and `"b"` are two): the short-text shortcut, and using a span's size. The drop-in only does this for LangChain's own two helpers, recognised by module and `__qualname__`. Any other `length_function` stays on LangChain's code, because nothing says it is pure. On real text the result is close to the time of tokenizing everything once.

## 8. LlamaIndex and Haystack: speed up the measuring, not the algorithm

These drop-ins don't port the splitting code. It changes between releases, and a port would silently drift. They subclass and replace only the slow parts, so the installed version's own algorithm always runs.

- **LlamaIndex, tokens.** `len(self._tokenizer(x))` is called up to four times per piece. `_Counts` is a dict whose `__missing__` runs the tokenizer, and its `__getitem__` stands in for the tokenizer. After that, reading `self._tokenizer` cost more than the lookup: LlamaIndex's splitters are pydantic models, where private attributes go through `__getattr__`. `_Plain` runs LlamaIndex's own methods on an ordinary object instead, which doubled the speed.
- **LlamaIndex, sentences.** It uses NLTK's `PunktSentenceTokenizer()` *without* trained data. In that setup, "." after a plain word is always a sentence end, so `punkt_breaks` in C++ finds candidates the way NLTK's regex does and answers the certain ones. Everything else (initials, numbers, "e.g.", non-ASCII words) goes to NLTK's own code, with the answers cached. `_punkt.py` checks that NLTK's regex and parameters are the ones this was written for, and otherwise leaves everything to NLTK. A detail the fuzz test pins: NLTK uses the `regex` module, whose `\s` leaves out U+001C to U+001F, unlike `re`.
- **Haystack.** Counting words in C++ is checked against the installed version on import. `word_overlap_spans` *is* a port, so it only runs when the source of Haystack's method has a known fingerprint.

## 9. Free-threaded Python

The module declares that it doesn't need the GIL. Splitters don't change after construction, except for the token count dict, which has its own lock. Writing the thread test turned up a bug that also existed with the GIL: `split_texts` released the GIL while holding raw pointers into strings that only the caller's list kept alive. Another thread could replace a list item and free the string. It now keeps its own references.

## 10. What's next (good issues to open yourself)

- Token counting beyond the cache: count tokens in C++ for tiktoken's encodings. Threads don't help (measured 2026-12-19, tiktoken 0.14, CPython 3.15 with the GIL, 18 cores): with the memo, the text is tokenized only ~1.03 times, so what's left is tiktoken's own speed, and counting the pieces on a thread pool was no faster with 2–4 workers and slower with 8–18, for `ThreadPoolExecutor` over LangChain's helper and for tiktoken's own `encode_ordinary_batch` alike. A version that counted each level of pieces ahead of time on a pool made `split_texts` 1.4–2.6x slower, so it was dropped.
- VB6 at 1000/200 is still the slowest language (2.8x). The profile is now dominated by `memchr` and by building the output strings. Building the newline index with one vectorised pass, instead of one `memchr` call per line, is not worth it (measured 2026-12-25, Apple Silicon, one thread): on 4.5 MB of VB6 with 119k lines, comparing 64 characters at a time took 0.90 ms instead of 1.09 ms, out of a 5.6 ms split. Python source gave the same picture (1.26 ms instead of 1.50 ms, out of 5.0 ms).
- A SIMD search for the multi-character separators.

- A drop-in for LangChain's `CharacterTextSplitter` is not worth it (measured 2026-12-29, one thread, 20 MB of Python source at 1000/200): with the default `"\n\n"` separator LangChain takes 32 ms and this core about 20 ms. LangChain is only slow there for separators that occur very often.

## The 2-minute video

- **0:00 to 0:15.** A RAG ingestion script on a big corpus with LangChain's splitter. Show `htop` with one core busy.
- **0:15 to 0:45.** Explain PEP 393 and spans with a diagram of the string buffer and the index ranges. Say why v1 was only 2x faster.
- **0:45 to 1:05.** A side-by-side race: one import line changed, `split_texts` lighting up all cores, then an `assert lc_chunks == fs_chunks` passing.
- **1:05 to 1:20.** The Hypothesis bug: `" "` with `chunk_size=1`. Then the CI matrix building wheels for every OS.
