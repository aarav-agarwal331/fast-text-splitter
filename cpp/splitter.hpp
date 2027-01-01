// fast-text-splitter core: a C++ port of LangChain's RecursiveCharacterTextSplitter.
//
// Two ideas make it fast:
//
// 1. Zero-copy input. CPython stores every str as a flat array of 1, 2 or 4
//    byte code points (PEP 393). We read that array directly instead of
//    converting to UTF-8 or UTF-32 first. Indexing by code point also means
//    our lengths match Python's len() exactly, which LangChain relies on.
//
// 2. Spans instead of substrings. Every piece the splitter produces is a
//    contiguous range of the original text, so we pass around (begin, end)
//    index pairs and only build strings once, for the final chunks.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fastsplit {

enum class KeepSeparator { None, Start, End };

// Same characters as Python's str.isspace() and as re's \s on str patterns
// (both use Py_UNICODE_ISSPACE), so strip() and \s match exactly.
inline bool is_py_space(char32_t c) {
    switch (c) {
        case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D:
        case 0x1C: case 0x1D: case 0x1E: case 0x1F: case 0x20:
        case 0x85: case 0xA0: case 0x1680:
        case 0x2028: case 0x2029: case 0x202F: case 0x205F: case 0x3000:
            return true;
        default:
            return c >= 0x2000 && c <= 0x200A;
    }
}

// One character of a regex separator: a set of code point ranges, optionally
// plus \s, possibly negated. "." is {negate, [\n]}, "[ab]" is {[a,a],[b,b]}.
struct CharClass {
    bool negate = false;
    bool space = false;  // also matches \s
    std::vector<std::pair<char32_t, char32_t>> ranges;  // sorted, not overlapping (see finish)
    bool low[256] = {};  // the answer for each code point below 256

    // \w alone is more than 700 ranges, so look up Latin-1 in a table and use
    // binary search for the rest. Call once the other members are set.
    void finish() {
        std::sort(ranges.begin(), ranges.end());
        std::size_t n = 0;
        for (const auto& r : ranges) {
            if (n && r.first <= ranges[n - 1].second) ranges[n - 1].second = std::max(ranges[n - 1].second, r.second);
            else ranges[n++] = r;
        }
        ranges.resize(n);
        for (char32_t c = 0; c < 256; ++c) low[c] = search(c);
    }
    bool match(char32_t c) const { return c < 256 ? low[c] : search(c); }

private:
    bool search(char32_t c) const {
        if (space && is_py_space(c)) return !negate;
        auto it = std::upper_bound(ranges.begin(), ranges.end(), c,
                                   [](char32_t x, const auto& r) { return x < r.first; });
        const bool in = it != ranges.begin() && c <= std::prev(it)->second;
        return in != negate;
    }
};

// A regex separator, as a tiny program for a backtracking matcher with the
// same priorities as Python's re (greedy / lazy repeats of one character,
// repeated groups that can match in only one way, ordered alternation,
// lookaheads, lookbehinds). Python's own parser builds it (see
// _compile_separator in langchain.py); anything it can't express stays on
// LangChain's code.
struct Node {
    enum Type { Class, Repeat, Alt, NotAhead, Ahead, NotBehind, Behind } type = Class;
    CharClass cc;                                // Class
    std::size_t min = 1, max = 1;                // Class, Repeat: bounds; max may be npos
    bool greedy = true;                          // Class, Repeat
    std::vector<std::vector<Node>> alts;         // Alt: alternatives; Repeat, lookarounds: alts[0]
    std::size_t width = 0;                       // lookbehinds: how far back alts[0] starts
};

// How a separator matches. Most are plain text. Regex separators from
// LangChain's from_language are a Node program (Haskell's "\n| " is "[\n ]",
// Markdown's "\n#{1,6} ", VB6's lookaheads), and LaTeX's "$" / "$$" is the
// end-of-text anchor.
enum class SepKind { Literal, Pattern, AtEnd };

struct SeparatorSpec {
    SepKind kind = SepKind::Literal;
    std::vector<Node> pattern;  // SepKind::Pattern only
};

struct Options {
    std::size_t chunk_size = 4000;
    std::size_t chunk_overlap = 200;
    std::vector<std::u32string> separators = {U"\n\n", U"\n", U" ", U""};
    KeepSeparator keep = KeepSeparator::Start;  // LangChain's keep_separator=True
    bool strip_whitespace = true;
    // What to put between re-joined pieces when keep == None, one per
    // separator. Empty means "the separator itself". LangChain joins with the
    // raw regex pattern, so for is_separator_regex=True a separator like
    // "\\nlibrary\\(" matches "\nlibrary(" but joins with "\nlibrary\\(".
    std::vector<std::u32string> joins;
    // Per separator, how it matches. Empty means all literal. For non-literal
    // entries the matching `separators` string is ignored except as a label.
    std::vector<SeparatorSpec> specs;
};

// A half-open range [b, e) of code point indices into the input text.
struct Span {
    std::size_t b, e;
    std::size_t size() const { return e - b; }
};

// How long a piece is, when that isn't its number of characters (token
// counting). `piece` measures input[b, e); `text` measures a join separator.
// The bindings call back into Python, so the caller must hold the GIL.
struct LengthFn {
    std::function<std::size_t(const Span&)> piece;
    std::function<std::size_t(const std::u32string&)> text;
};

// An output chunk. Almost always a span of the input. Only when pieces have
// to be re-joined with a separator that was not originally between them
// (keep_separator=False after repeated separators) do we build a new string;
// `span` is then the part of the input the chunk was made from.
struct Chunk {
    Span span{0, 0};
    bool owned = false;
    std::u32string text;
};

// A separator pre-encoded for each of CPython's three string widths. A
// separator containing a code point that does not fit a width can never occur
// in a string of that width, so it is simply marked as not fitting.
struct Separator {
    std::u32string s32;
    std::u16string s16;
    std::string s8;  // Latin-1 bytes
    bool fits8 = true, fits16 = true;
    std::u32string join;        // inserted between pieces when keep == None
    bool join_is_match = true;  // join == matched text, so re-joined pieces are a span of the input
    SepKind kind = SepKind::Literal;
    std::vector<Node> pattern;
    std::size_t min_len = 0;     // Pattern: shortest possible match. 0 means every match is empty:
                                 // a cut between two characters, such as "(?<=\. )"
    // Pattern: literal text every match starts with ("\nElseIf" for
    // "\nElseIf\s+"), per string width, so the search can jump between its
    // occurrences with find(). Empty if the pattern starts with a class.
    std::u32string prefix32;
    std::u16string prefix16;
    std::string prefix8;
    bool prefix_fits8 = true, prefix_fits16 = true;
    // Pattern: the literal text a leading lookbehind asks for (". " for
    // "(?<=\. )"), so the search can jump between its occurrences.
    std::u32string behind32;
    std::u16string behind16;
    std::string behind8;
    bool behind_fits8 = true, behind_fits16 = true;
    // Pattern: starts with "(?m:^)", so only the start of a line can match and
    // the search can walk the newline list.
    bool line_start = false;
    // Pattern: which characters can come right after the prefix (a superset,
    // from the classes that can be first there). Most candidate positions in
    // VB6 code ("\n" followed by indentation) fail this one table lookup
    // instead of a walk through the matcher. Off if the rest can match "".
    bool use_first = false;
    bool first8[256] = {};
    std::vector<CharClass> first_cc;  // for code points > 0xFF (copies, so moves are safe)
    bool may_start(char32_t c) const {
        if (c < 256) return first8[c];
        for (const CharClass& cc : first_cc)
            if (cc.match(c)) return true;
        return false;
    }
    // Length of one match of a Literal. Patterns vary per match.
    std::size_t size() const { return s32.size(); }
    // The "" separator: split into single characters, always the last resort.
    bool is_empty() const { return kind == SepKind::Literal && s32.empty(); }
};

class RecursiveSplitter {
public:
    explicit RecursiveSplitter(Options opts);

    // kind is 1, 2 or 4 (bytes per code point), as in PyUnicode_KIND.
    // `measure` is null for plain character counts.
    std::vector<Chunk> split(int kind, const void* data, std::size_t length,
                             const LengthFn* measure = nullptr) const;

    const Options& options() const { return opts_; }

private:
    Options opts_;
    std::vector<Separator> seps_;

    template <class C, bool Measured> friend class Run;
};

}  // namespace fastsplit
