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

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fastsplit {

enum class KeepSeparator { None, Start, End };

// One position of a fixed-length regex separator: a set of code point ranges,
// possibly negated. "." is {negate, [\n]}, "[ab]" is {[a,a],[b,b]}.
struct CharClass {
    bool negate = false;
    std::vector<std::pair<char32_t, char32_t>> ranges;
    bool match(char32_t c) const {
        for (const auto& r : ranges)
            if (c >= r.first && c <= r.second) return !negate;
        return negate;
    }
};

// How a separator matches. Most are plain text. A few regex separators from
// LangChain's from_language are not plain text but are still easy to match
// exactly: fixed-length patterns (Haskell's "\n| " is "[\n ]", COBOL's
// "DIVISION." ends in "."), and LaTeX's "$" / "$$" end-of-text anchor.
enum class SepKind { Literal, Pattern, AtEnd };

struct SeparatorSpec {
    SepKind kind = SepKind::Literal;
    std::vector<CharClass> pattern;  // SepKind::Pattern only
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

// An output chunk. Almost always a span of the input. Only when pieces have
// to be re-joined with a separator that was not originally between them
// (keep_separator=False after repeated separators) do we build a new string.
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
    std::vector<CharClass> pattern;
    // Length of one match. 0 for the "" separator and for AtEnd.
    std::size_t size() const { return kind == SepKind::Pattern ? pattern.size() : kind == SepKind::AtEnd ? 0 : s32.size(); }
    // The "" separator: split into single characters, always the last resort.
    bool is_empty() const { return kind == SepKind::Literal && s32.empty(); }
};

class RecursiveSplitter {
public:
    explicit RecursiveSplitter(Options opts);

    // kind is 1, 2 or 4 (bytes per code point), as in PyUnicode_KIND.
    std::vector<Chunk> split(int kind, const void* data, std::size_t length) const;

    const Options& options() const { return opts_; }

private:
    Options opts_;
    std::vector<Separator> seps_;

    template <class C> friend class Run;
};

}  // namespace fastsplit
