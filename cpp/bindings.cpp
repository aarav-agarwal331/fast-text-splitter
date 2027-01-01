// Python bindings.
//
// Input: we read the str's internal buffer directly (PyUnicode_KIND / DATA),
// no copy. Output: each chunk becomes a new str built straight from a slice
// of that buffer with PyUnicode_FromKindAndData.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <optional>
#include <thread>

#include "splitter.hpp"

namespace py = pybind11;
using namespace fastsplit;

namespace {

KeepSeparator parse_keep(const py::object& keep) {
    // LangChain accepts True / False / "start" / "end". True means "start".
    if (py::isinstance<py::bool_>(keep))
        return keep.cast<bool>() ? KeepSeparator::Start : KeepSeparator::None;
    if (py::isinstance<py::str>(keep)) {
        auto s = keep.cast<std::string>();
        if (s == "start") return KeepSeparator::Start;
        if (s == "end") return KeepSeparator::End;
    }
    throw py::value_error("keep_separator must be True, False, 'start' or 'end'");
}

// min, max (-1: unbounded) and greedy, from t[at], t[at + 1] and t[at + 2].
void bounds(Node& nd, const py::tuple& t, std::size_t at) {
    nd.min = t[at].cast<std::size_t>();
    auto mx = t[at + 1].cast<long long>();
    nd.max = mx < 0 ? static_cast<std::size_t>(-1) : static_cast<std::size_t>(mx);
    nd.greedy = t[at + 2].cast<bool>();
    if (nd.max < nd.min) throw py::value_error("bad repeat bounds");
}

// A regex separator program, as built by _compile_separator in langchain.py.
// Each node is one of
//   ("c", negate, [(lo, hi), ...], space, min, max, greedy)   max = -1: unbounded
//   ("rep", nodes, min, max, greedy)                           a repeated group
//   ("alt", [nodes, nodes, ...])
//   ("not", nodes) / ("ahead", nodes)                          lookaheads
//   ("notbehind", nodes, width) / ("behind", nodes, width)     lookbehinds
std::vector<Node> parse_nodes(const py::handle& seq) {
    std::vector<Node> out;
    for (const py::handle& h : seq.cast<py::list>()) {
        auto t = h.cast<py::tuple>();
        auto tag = t[0].cast<std::string>();
        Node nd;
        if (tag == "c") {
            nd.type = Node::Class;
            nd.cc.negate = t[1].cast<bool>();
            for (const py::handle& r : t[2].cast<py::list>()) {
                auto rr = r.cast<py::tuple>();
                nd.cc.ranges.emplace_back(static_cast<char32_t>(rr[0].cast<std::uint32_t>()),
                                          static_cast<char32_t>(rr[1].cast<std::uint32_t>()));
            }
            nd.cc.space = t[3].cast<bool>();
            nd.cc.finish();
            bounds(nd, t, 4);
        } else if (tag == "rep") {
            nd.type = Node::Repeat;
            nd.alts.push_back(parse_nodes(t[1]));
            bounds(nd, t, 2);
        } else if (tag == "alt") {
            nd.type = Node::Alt;
            for (const py::handle& alt : t[1].cast<py::list>()) nd.alts.push_back(parse_nodes(alt));
            if (nd.alts.empty()) throw py::value_error("empty alternation");
        } else if (tag == "not" || tag == "ahead") {
            nd.type = tag == "not" ? Node::NotAhead : Node::Ahead;
            nd.alts.push_back(parse_nodes(t[1]));
        } else if (tag == "notbehind" || tag == "behind") {
            nd.type = tag == "notbehind" ? Node::NotBehind : Node::Behind;
            nd.alts.push_back(parse_nodes(t[1]));
            nd.width = t[2].cast<std::size_t>();
        } else {
            throw py::value_error("unknown pattern node");
        }
        out.push_back(std::move(nd));
    }
    return out;
}

// patterns[i] is None (literal), the string "$" (end-of-text anchor), or a
// node list (see parse_nodes).
std::vector<SeparatorSpec> parse_patterns(const py::list& patterns) {
    std::vector<SeparatorSpec> out;
    for (const py::handle& p : patterns) {
        SeparatorSpec spec;
        if (p.is_none()) {
            spec.kind = SepKind::Literal;
        } else if (py::isinstance<py::str>(p)) {
            if (p.cast<std::string>() != "$") throw py::value_error("unknown pattern string");
            spec.kind = SepKind::AtEnd;
        } else {
            spec.kind = SepKind::Pattern;
            spec.pattern = parse_nodes(p);
        }
        out.push_back(std::move(spec));
    }
    return out;
}

// The raw view of a Python str. Valid as long as the str object is alive.
struct RawStr {
    int kind;
    const void* data;
    std::size_t length;
};

RawStr raw(PyObject* s) {
    if (!PyUnicode_Check(s)) throw py::type_error("expected str");
#if PY_VERSION_HEX < 0x030C0000
    // Before 3.12 a str could still be in the old wchar_t form; make it canonical.
    if (PyUnicode_READY(s) != 0) throw py::error_already_set();
#endif
    return RawStr{static_cast<int>(PyUnicode_KIND(s)), PyUnicode_DATA(s),
                  static_cast<std::size_t>(PyUnicode_GET_LENGTH(s))};
}

py::list to_python(const RawStr& src, const std::vector<Chunk>& chunks) {
    py::list out(chunks.size());
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const Chunk& c = chunks[i];
        PyObject* o;
        if (c.owned) {
            o = PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, c.text.data(),
                                          static_cast<Py_ssize_t>(c.text.size()));
        } else {
            const char* base = static_cast<const char*>(src.data) + c.span.b * src.kind;
            o = PyUnicode_FromKindAndData(src.kind, base, static_cast<Py_ssize_t>(c.span.size()));
        }
        if (!o) throw py::error_already_set();
        PyList_SET_ITEM(out.ptr(), static_cast<Py_ssize_t>(i), o);  // steals the reference
    }
    return out;
}


// Python's text.find(chunk, from) for a chunk we produced from `src`, in code
// points. -1 when not found. Used for add_start_index, so the offsets match
// LangChain's exactly, including the cases where the chunk also occurs earlier
// than where it was cut from (find returns the first match at or after `from`).
template <class H, class N>
long long find_in(const H* hay, std::size_t hay_len, const N* needle, std::size_t n,
                  std::size_t from, std::size_t limit) {
    // Search starting positions [from, limit]; limit is clamped by the caller.
    if (n == 0) return from <= hay_len ? static_cast<long long>(from) : -1;
    if (n > hay_len || from > hay_len - n) return -1;
    limit = std::min(limit, hay_len - n);
    const N first = needle[0];
    for (std::size_t i = from; i <= limit; ++i) {
        if (hay[i] != first) continue;
        std::size_t k = 1;
        while (k < n && hay[i + k] == needle[k]) ++k;
        if (k == n) return static_cast<long long>(i);
    }
    return -1;
}

template <class H>
long long find_chunk_t(const H* hay, std::size_t hay_len, const Chunk& c, std::size_t from) {
    if (c.owned)
        return find_in(hay, hay_len, c.text.data(), c.text.size(), from, hay_len);
    // The chunk is hay[b, e). If it was cut at or after `from`, the first match
    // can't be later than b, so only starts in [from, b] need checking.
    std::size_t limit = c.span.b >= from ? c.span.b : hay_len;
    return find_in(hay, hay_len, hay + c.span.b, c.span.size(), from, limit);
}

long long find_chunk(const RawStr& src, const Chunk& c, std::size_t from) {
    switch (src.kind) {
        case PyUnicode_1BYTE_KIND:
            return find_chunk_t(static_cast<const Py_UCS1*>(src.data), src.length, c, from);
        case PyUnicode_2BYTE_KIND:
            return find_chunk_t(static_cast<const Py_UCS2*>(src.data), src.length, c, from);
        default:
            return find_chunk_t(static_cast<const Py_UCS4*>(src.data), src.length, c, from);
    }
}

// LangChain's create_documents loop for start_index:
//   offset = index + previous_chunk_len - chunk_overlap
//   index = text.find(chunk, max(0, offset))
std::vector<long long> start_indexes(const RawStr& src, const std::vector<Chunk>& chunks,
                                     std::size_t overlap) {
    std::vector<long long> out;
    out.reserve(chunks.size());
    long long index = 0, previous_len = 0;
    for (const Chunk& c : chunks) {
        long long offset = index + previous_len - static_cast<long long>(overlap);
        std::size_t from = offset > 0 ? static_cast<std::size_t>(offset) : 0;
        index = find_chunk(src, c, from);
        out.push_back(index);
        previous_len = static_cast<long long>(c.owned ? c.text.size() : c.span.size());
    }
    return out;
}

// Token counts of short strings (mostly words) come up again and again, in one
// text and across texts, so they are kept for the splitter's lifetime, up to
// this many. Longer pieces rarely repeat and are remembered for one call only.
constexpr std::size_t SHORT_PIECE = 32;
constexpr Py_ssize_t MAX_CACHED = 1 << 16;

// The Python-facing splitter: the core plus an optional length function.
struct PySplitter {
    RecursiveSplitter core;
    py::object length_function;  // None: count characters
    py::dict counts;             // short string -> length
    py::tuple args;              // constructor arguments, for pickling and copying

    bool measured() const { return !length_function.is_none(); }

    std::size_t length_of(PyObject* s, const py::dict& call_counts) const {
        const py::dict& cache =
            static_cast<std::size_t>(PyUnicode_GET_LENGTH(s)) <= SHORT_PIECE ? counts : call_counts;
        PyObject* hit;
#if PY_VERSION_HEX >= 0x030D0000
        if (PyDict_GetItemRef(cache.ptr(), s, &hit) < 0) throw py::error_already_set();
#else
        hit = PyDict_GetItemWithError(cache.ptr(), s);
        if (!hit && PyErr_Occurred()) throw py::error_already_set();
        Py_XINCREF(hit);
#endif
        py::object n = py::reinterpret_steal<py::object>(hit);
        if (!n) {
            n = length_function(py::handle(s));
            if (cache.ptr() == counts.ptr() && PyDict_Size(cache.ptr()) >= MAX_CACHED) PyDict_Clear(cache.ptr());
            if (PyDict_SetItem(cache.ptr(), s, n.ptr()) != 0) throw py::error_already_set();
        }
        std::size_t v = PyLong_AsSize_t(n.ptr());
        if (v == static_cast<std::size_t>(-1) && PyErr_Occurred()) throw py::error_already_set();
        return v;
    }

    // Needs the GIL when there is a length function.
    std::vector<Chunk> split(const RawStr& r) const {
        if (!measured()) return core.split(r.kind, r.data, r.length);
        py::dict call_counts;
        auto count = [&](PyObject* s) {
            if (!s) throw py::error_already_set();
            return length_of(py::reinterpret_steal<py::object>(s).ptr(), call_counts);
        };
        LengthFn fn;
        fn.piece = [&](const Span& p) {
            return count(PyUnicode_FromKindAndData(
                r.kind, static_cast<const char*>(r.data) + p.b * r.kind, static_cast<Py_ssize_t>(p.e - p.b)));
        };
        fn.text = [&](const std::u32string& t) {
            return count(PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, t.data(), static_cast<Py_ssize_t>(t.size())));
        };
        return core.split(r.kind, r.data, r.length, &fn);
    }
};

py::list split_many(const PySplitter& self, const py::list& texts, unsigned threads,
                    bool with_index) {
    // Collect raw views while holding the GIL. `held` keeps the str objects
    // alive for the whole call, even if another thread changes the list.
    py::tuple held(texts);
    std::vector<RawStr> raws;
    raws.reserve(held.size());
    for (auto t : held) raws.push_back(raw(t.ptr()));

    std::vector<std::vector<Chunk>> results(raws.size());
    std::vector<std::vector<long long>> starts(with_index ? raws.size() : 0);
    const std::size_t overlap = self.core.options().chunk_overlap;
    if (self.measured()) {
        // The length function is Python code (a tokenizer), so one at a time.
        for (std::size_t i = 0; i < raws.size(); ++i) {
            results[i] = self.split(raws[i]);
            if (with_index) starts[i] = start_indexes(raws[i], results[i], overlap);
        }
    } else {
        py::gil_scoped_release release;
        if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
        threads = static_cast<unsigned>(std::min<std::size_t>(threads, std::max<std::size_t>(1, raws.size())));
        // Shared counter: each worker grabs the next document. Documents
        // differ a lot in size, so this balances better than fixed slices.
        std::atomic<std::size_t> next{0};
        auto worker = [&] {
            for (std::size_t i; (i = next.fetch_add(1)) < raws.size();) {
                results[i] = self.split(raws[i]);
                if (with_index) starts[i] = start_indexes(raws[i], results[i], overlap);
            }
        };
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < threads; ++t) pool.emplace_back(worker);
        worker();
        for (auto& th : pool) th.join();
    }
    py::list out(raws.size());
    for (std::size_t i = 0; i < raws.size(); ++i) {
        if (with_index)
            out[i] = py::make_tuple(to_python(raws[i], results[i]), py::cast(starts[i]));
        else
            out[i] = to_python(raws[i], results[i]);
    }
    return out;
}

// Punkt's search for sentence ends (nltk.tokenize.punkt,
// _match_potential_end_contexts), for a tokenizer without trained parameters,
// which is what LlamaIndex uses. Returns [(end, next_start), ...] for each
// sentence break: the sentence stops at `end`, the next one starts at
// `next_start`. A candidate is ".", "?" or "!" followed by a character from
// `closing` or by whitespace and more text. Punkt then runs a word tokenizer
// and two annotation passes over the word before it and the token after it.
//
// Without trained abbreviations and collocations the answer is always "yes" for
//   - "?" and "!", which are always a token of their own,
//   - "." after closing punctuation ("(like this)."), for the same reason,
//   - "." after a plain word: two or more ASCII letters, digits or "_", with at
//     least one letter. It isn't an initial, a number or an ellipsis, so
//     nothing takes back the break the first pass sets.
// Everything else (initials, numbers, "...", "e.g.", non-ASCII words) asks
// `decide(context)`, which is NLTK's own code.
template <class C>
py::list punkt_breaks_t(const C* d, std::size_t n, const std::u32string& closing, const py::object& decide,
                        const RawStr& src) {
    auto ch = [&](std::size_t i) { return static_cast<char32_t>(d[i]); };
    auto ascii_space = [](char32_t c) { return c == ' ' || (c >= 0x09 && c <= 0x0D); };
    py::list out;
    struct Candidate {
        std::size_t word_b, at, after_e, next;  // word, the mark, end of the context, start of the next token
        bool has_next;
    };
    auto finish = [&](const Candidate& c) {
        const char32_t mark = ch(c.at);
        const char32_t last = c.at > c.word_b ? ch(c.at - 1) : U' ';
        bool yes = closing.find(mark == '.' ? last : mark) != std::u32string::npos;
        if (!yes && mark == '.' && c.at >= c.word_b + 2) {
            bool letter = false, plain = true;
            for (std::size_t i = c.word_b; plain && i < c.at; ++i) {
                const char32_t x = ch(i);
                const bool alpha = (x >= 'a' && x <= 'z') || (x >= 'A' && x <= 'Z');
                letter |= alpha;
                plain = alpha || x == '_' || (x >= '0' && x <= '9');
            }
            yes = plain && letter;
        }
        if (!yes) {
            py::object ctx = py::reinterpret_steal<py::object>(PyUnicode_FromKindAndData(
                src.kind, d + c.word_b, static_cast<Py_ssize_t>(c.after_e - c.word_b)));
            if (!ctx) throw py::error_already_set();
            yes = decide(ctx).template cast<bool>();
        }
        if (yes) out.append(py::make_tuple(c.at + 1, c.has_next ? c.next : c.at + 1));
    };
    bool have = false;
    Candidate prev{};
    std::size_t prev_b = 0, prev_e = 0;  // Punkt's previous_slice
    for (std::size_t i = 0; i + 1 < n; ++i) {
        char32_t c = ch(i);
        if (c != '.' && c != '?' && c != '!') continue;
        Candidate cur{};
        cur.at = i;
        char32_t a = ch(i + 1);
        if (closing.find(a) != std::u32string::npos) {
            cur.after_e = i + 2;
        } else if (is_py_space(a)) {
            std::size_t j = i + 1;
            while (j < n && is_py_space(ch(j))) ++j;
            if (j == n) break;  // only whitespace is left, so no later candidate either
            cur.next = j;
            cur.has_next = true;
            while (j < n && !is_py_space(ch(j))) ++j;
            cur.after_e = j;
        } else {
            continue;
        }
        // The word before the mark starts after the last ASCII whitespace
        // since the previous word. Punkt can't tell "at index 0" from "none".
        std::size_t k = i;
        while (k > prev_e && !ascii_space(ch(k - 1))) --k;
        cur.word_b = k > prev_e + 1 ? k : prev_b;
        if (have && prev_e <= cur.word_b) finish(prev);
        have = true;
        prev = cur;
        prev_b = cur.word_b;
        prev_e = i;
    }
    if (have) finish(prev);
    return out;
}

// len([w for w in text.split(" ") if w.strip()]), without building the words.
template <class C>
std::size_t count_words_t(const C* d, std::size_t n) {
    std::size_t words = 0;
    bool in_word = false;
    for (std::size_t i = 0; i < n; ++i) {
        if (d[i] == ' ') in_word = false;
        else if (!in_word && !is_py_space(static_cast<char32_t>(d[i]))) { in_word = true; ++words; }
    }
    return words;
}

// Adds [b, e) of every run of non-space characters that isn't all whitespace,
// shifted by `offset`: what Haystack gets from re.finditer(r"[^ ]+") + strip().
template <class C>
void find_words_t(const C* d, std::size_t n, std::size_t offset, std::vector<Span>& out) {
    for (std::size_t i = 0; i < n;) {
        if (d[i] == ' ') { ++i; continue; }
        const std::size_t b = i;
        bool blank = true;
        for (; i < n && d[i] != ' '; ++i) blank = blank && is_py_space(static_cast<char32_t>(d[i]));
        if (!blank) out.push_back(Span{offset + b, offset + i});
    }
}

// Haystack's RecursiveDocumentSplitter._apply_word_overlap, line for line.
// Returns (spans, how often it would warn that the overlap is the whole
// previous chunk).
py::tuple word_overlap_spans(const py::list& chunks, std::size_t split_length, std::size_t split_overlap) {
    if (split_overlap >= split_length) throw py::value_error("split_overlap must be smaller than split_length");
    std::vector<Span> words;
    std::vector<std::size_t> word_ends, starts;  // per chunk that has words
    std::size_t offset = 0;
    for (auto c : chunks) {
        RawStr r = raw(c.ptr());
        const std::size_t before = words.size();
        switch (r.kind) {
            case PyUnicode_1BYTE_KIND: find_words_t(static_cast<const Py_UCS1*>(r.data), r.length, offset, words); break;
            case PyUnicode_2BYTE_KIND: find_words_t(static_cast<const Py_UCS2*>(r.data), r.length, offset, words); break;
            default: find_words_t(static_cast<const Py_UCS4*>(r.data), r.length, offset, words);
        }
        if (words.size() > before) {
            word_ends.push_back(words.size());
            starts.push_back(offset);
        }
        offset += r.length;
    }
    py::list spans;
    std::size_t warnings = 0;
    if (words.empty()) {
        spans.append(py::make_tuple(0, offset));
        return py::make_tuple(spans, warnings);
    }
    auto chunk_end = [&](std::size_t i) { return i + 1 < starts.size() ? starts[i + 1] : offset; };
    spans.append(py::make_tuple(0, chunk_end(0)));
    std::size_t first = 0, end = word_ends[0];
    for (std::size_t i = 1; i < word_ends.size(); ++i) {
        if (end - first <= split_overlap) ++warnings;
        while (true) {
            first = std::max(first, end > split_overlap ? end - split_overlap : 0);
            end = std::min(first + split_length, word_ends[i]);
            spans.append(py::make_tuple(words[first].b, end == word_ends[i] ? chunk_end(i) : words[end - 1].e));
            if (i + 1 < word_ends.size() || end == word_ends[i]) break;
        }
    }
    return py::make_tuple(spans, warnings);
}

}  // namespace

// mod_gil_not_used: nothing here relies on the GIL. Splitters are read-only
// after construction, except for the count cache, a dict with its own lock.
PYBIND11_MODULE(_core, m, py::mod_gil_not_used()) {
    m.doc() = "C++ core of fast-text-splitter";

    m.def("punkt_breaks",
          [](const py::str& text, const std::u32string& closing, const py::object& decide) {
              RawStr r = raw(text.ptr());
              switch (r.kind) {
                  case PyUnicode_1BYTE_KIND:
                      return punkt_breaks_t(static_cast<const Py_UCS1*>(r.data), r.length, closing, decide, r);
                  case PyUnicode_2BYTE_KIND:
                      return punkt_breaks_t(static_cast<const Py_UCS2*>(r.data), r.length, closing, decide, r);
                  default:
                      return punkt_breaks_t(static_cast<const Py_UCS4*>(r.data), r.length, closing, decide, r);
              }
          },
          py::arg("text"), py::arg("closing"), py::arg("decide"), "Internal: sentence breaks for LlamaIndex.");

    m.def("count_words",
          [](const py::str& text) {
              RawStr r = raw(text.ptr());
              switch (r.kind) {
                  case PyUnicode_1BYTE_KIND: return count_words_t(static_cast<const Py_UCS1*>(r.data), r.length);
                  case PyUnicode_2BYTE_KIND: return count_words_t(static_cast<const Py_UCS2*>(r.data), r.length);
                  default: return count_words_t(static_cast<const Py_UCS4*>(r.data), r.length);
              }
          },
          py::arg("text"), "Internal: number of non-blank pieces between spaces, for Haystack.");

    m.def("word_overlap_spans", &word_overlap_spans, py::arg("chunks"), py::arg("split_length"),
          py::arg("split_overlap"), "Internal: word overlap for Haystack.");

    // Everything the constructor takes, so that pickling and copying can
    // rebuild the splitter from its own arguments.
    auto make = [](std::size_t chunk_size, std::size_t chunk_overlap,
                   std::optional<std::vector<std::u32string>> separators,
                   py::object keep_separator, bool strip_whitespace,
                   std::optional<std::vector<std::u32string>> joins,
                   std::optional<py::list> patterns, py::object length_function) {
        Options o;
        o.chunk_size = chunk_size;
        o.chunk_overlap = chunk_overlap;
        if (separators) o.separators = *separators;
        o.keep = parse_keep(keep_separator);
        o.strip_whitespace = strip_whitespace;
        if (joins) o.joins = *joins;
        if (patterns) o.specs = parse_patterns(*patterns);
        if (!length_function.is_none() && !PyCallable_Check(length_function.ptr()))
            throw py::type_error("length_function must be callable");
        // The lists are copied: the caller may change theirs later.
        py::object pats = patterns ? patterns->attr("copy")() : py::object(py::none());
        py::tuple args = py::make_tuple(chunk_size, chunk_overlap, separators, keep_separator,
                                        strip_whitespace, joins, pats, length_function);
        return PySplitter{RecursiveSplitter(std::move(o)), std::move(length_function), py::dict(),
                          std::move(args)};
    };

    py::class_<PySplitter>(m, "RecursiveSplitter")
        .def(py::init(make),
             py::arg("chunk_size") = 4000, py::arg("chunk_overlap") = 200,
             py::arg("separators") = py::none(), py::arg("keep_separator") = true,
             py::arg("strip_whitespace") = true, py::arg("joins") = py::none(),
             py::arg("patterns") = py::none(), py::arg("length_function") = py::none())

        .def(py::pickle(
            [](const PySplitter& self) { return self.args; },
            [make](const py::tuple& t) {
                if (t.size() != 8) throw py::value_error("invalid RecursiveSplitter state");
                return make(t[0].cast<std::size_t>(), t[1].cast<std::size_t>(),
                            t[2].cast<std::optional<std::vector<std::u32string>>>(), t[3],
                            t[4].cast<bool>(),
                            t[5].cast<std::optional<std::vector<std::u32string>>>(),
                            t[6].cast<std::optional<py::list>>(), t[7]);
            }))

        .def("split_text",
             [](const PySplitter& self, const py::str& text) {
                 RawStr r = raw(text.ptr());
                 std::vector<Chunk> chunks;
                 if (self.measured()) {
                     chunks = self.split(r);
                 } else {
                     // Strings are immutable and `text` holds a reference, so
                     // the buffer stays valid while other Python threads run.
                     py::gil_scoped_release release;
                     chunks = self.split(r);
                 }
                 return to_python(r, chunks);
             },
             py::arg("text"), "Split one text. Same output as LangChain's split_text.")

        .def("split_spans",
             [](const PySplitter& self, const py::str& text) {
                 RawStr r = raw(text.ptr());
                 std::vector<Chunk> chunks;
                 if (self.measured()) {
                     chunks = self.split(r);
                 } else {
                     py::gil_scoped_release release;
                     chunks = self.split(r);
                 }
                 py::list strings = to_python(r, chunks), out(chunks.size());
                 for (std::size_t i = 0; i < chunks.size(); ++i)
                     out[i] = py::make_tuple(strings[i], chunks[i].span.b, chunks[i].span.e);
                 return out;
             },
             py::arg("text"),
             "Like split_text, but returns (chunk, start, end) with the exact place each chunk was cut "
             "from: text[start:end] == chunk. Right for repeated text and for token counts too, where "
             "searching for the chunk can find the wrong place. With keep_separator=False, a chunk "
             "re-joined across repeated separators isn't a slice of the text; start and end are then "
             "the part it was made from.")

        .def("split_texts",
             [](const PySplitter& self, const py::list& texts, unsigned threads) {
                 return split_many(self, texts, threads, false);
             },
             py::arg("texts"), py::arg("threads") = 0,
             "Split many texts in parallel. threads=0 uses every core.")

        .def("split_texts_with_start_index",
             [](const PySplitter& self, const py::list& texts, unsigned threads) {
                 return split_many(self, texts, threads, true);
             },
             py::arg("texts"), py::arg("threads") = 0,
             "Like split_texts, but returns (chunks, start_indexes) per text, with the "
             "same offsets as LangChain's add_start_index (text.find from index + "
             "previous chunk length - chunk_overlap; -1 when not found).")

        .def_property_readonly("chunk_size", [](const PySplitter& s) { return s.core.options().chunk_size; })
        .def_property_readonly("chunk_overlap", [](const PySplitter& s) { return s.core.options().chunk_overlap; });
}
