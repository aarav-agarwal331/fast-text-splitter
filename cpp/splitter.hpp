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
#include <vector>

namespace fastsplit {

enum class KeepSeparator { None, Start, End };

struct Options {
    std::size_t chunk_size = 4000;
    std::size_t chunk_overlap = 200;
    std::vector<std::u32string> separators = {U"\n\n", U"\n", U" ", U""};
    KeepSeparator keep = KeepSeparator::Start;  // LangChain's keep_separator=True
    bool strip_whitespace = true;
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
    std::size_t size() const { return s32.size(); }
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
