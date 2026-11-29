#include "splitter.hpp"

#include <stdexcept>

namespace fastsplit {

namespace {

// Same characters as Python's str.isspace(), so strip() matches exactly.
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

constexpr std::size_t npos = static_cast<std::size_t>(-1);

// Code point value of one element. `char` may be signed, so go via unsigned char.
template <class C>
inline char32_t cp(C c) {
    if constexpr (sizeof(C) == 1) return static_cast<unsigned char>(c);
    else return static_cast<char32_t>(c);
}

}  // namespace

// One split of one document, for one character width C.
template <class C>
class Run {
public:
    Run(const RecursiveSplitter& s, const C* data, std::size_t n) : s_(s), o_(s.opts_), d_(data), n_(n) {}

    std::vector<Chunk> go() {
        split_recursive(Span{0, n_}, 0);
        return std::move(out_);
    }

private:
    const RecursiveSplitter& s_;
    const Options& o_;
    const C* d_;
    std::size_t n_;
    std::vector<Chunk> out_;

    using View = std::basic_string_view<C>;

    bool fits(const Separator& sep) const {
        if constexpr (sizeof(C) == 1) return sep.fits8;
        else if constexpr (sizeof(C) == 2) return sep.fits16;
        else return true;
    }

    View sep_view(const Separator& sep) const {
        if constexpr (sizeof(C) == 1) return View(sep.s8);
        else if constexpr (sizeof(C) == 2) return View(sep.s16);
        else return View(sep.s32);
    }

    // Absolute index of the next occurrence of sep in [from, span.e), or npos.
    std::size_t find(const Span& span, const Separator& sep, std::size_t from) const {
        View hay(d_ + from, span.e - from);
        std::size_t r = hay.find(sep_view(sep));
        return r == View::npos ? npos : from + r;
    }

    // LangChain's _split_text_with_regex, but returning spans. Every mode
    // produces contiguous pieces of the original text:
    //   None : [p0] [p1] [p2]           (separators dropped)
    //   Start: [p0] [sep p1] [sep p2]
    //   End  : [p0 sep] [p1 sep] [p2]
    std::vector<Span> split_on(const Span& span, const Separator& sep) const {
        std::vector<Span> out;
        auto push = [&](std::size_t b, std::size_t e) {
            if (e > b) out.push_back(Span{b, e});  // LangChain drops empty pieces
        };
        const std::size_t L = sep.size();
        if (L == 0) {
            out.reserve(span.size());
            for (std::size_t i = span.b; i < span.e; ++i) out.push_back(Span{i, i + 1});
            return out;
        }
        std::size_t pos = span.b;
        std::size_t hit = find(span, sep, pos);
        if (o_.keep == KeepSeparator::Start) {
            push(span.b, hit == npos ? span.e : hit);
            while (hit != npos) {
                std::size_t nxt = find(span, sep, hit + L);
                push(hit, nxt == npos ? span.e : nxt);
                hit = nxt;
            }
            return out;
        }
        while (hit != npos) {
            if (o_.keep == KeepSeparator::End) push(pos, hit + L);
            else push(pos, hit);
            pos = hit + L;
            hit = find(span, sep, pos);
        }
        push(pos, span.e);
        return out;
    }

    // RecursiveCharacterTextSplitter._split_text
    void split_recursive(const Span& text, std::size_t first) {
        const auto& seps = s_.seps_;
        std::size_t chosen = seps.size() - 1, next = seps.size();
        for (std::size_t i = first; i < seps.size(); ++i) {
            if (seps[i].size() == 0) { chosen = i; break; }
            if (fits(seps[i]) && find(text, seps[i], text.b) != npos) { chosen = i; next = i + 1; break; }
        }
        const Separator& sep = seps[chosen];
        const std::size_t join_len = o_.keep == KeepSeparator::None ? sep.size() : 0;

        std::vector<Span> splits = split_on(text, sep);
        std::vector<Span> good;
        for (const Span& s : splits) {
            if (s.size() < o_.chunk_size) { good.push_back(s); continue; }
            if (!good.empty()) { merge(good, sep, join_len); good.clear(); }
            // Out of separators: LangChain appends the piece as-is, without
            // strip(). (Hypothesis found this one: text=" ", chunk_size=1.)
            if (next >= seps.size()) { Chunk c; c.span = s; out_.push_back(std::move(c)); }
            else split_recursive(s, next);
        }
        if (!good.empty()) merge(good, sep, join_len);
    }

    // TextSplitter._merge_splits. The Python version pops from the front of a
    // list, which is O(n) per pop. Here the window is just two indices.
    void merge(const std::vector<Span>& sp, const Separator& sep, std::size_t sep_len) {
        const std::size_t size = o_.chunk_size, overlap = o_.chunk_overlap;
        std::size_t start = 0, end = 0, total = 0;
        for (std::size_t k = 0; k < sp.size(); ++k) {
            const std::size_t len = sp[k].size();
            if (total + len + (end > start ? sep_len : 0) > size && end > start) {
                emit_joined(sp, start, end, sep, sep_len);
                while (total > overlap || (total + len + (end > start ? sep_len : 0) > size && total > 0)) {
                    total -= sp[start].size() + (end - start > 1 ? sep_len : 0);
                    ++start;
                }
            }
            end = k + 1;
            total += len + (end - start > 1 ? sep_len : 0);
        }
        if (end > start) emit_joined(sp, start, end, sep, sep_len);
    }

    void emit_joined(const std::vector<Span>& sp, std::size_t a, std::size_t b,
                     const Separator& sep, std::size_t sep_len) {
        // Fast path: the pieces sit next to each other in the input (with
        // exactly one separator between them if we drop separators), so the
        // joined chunk is just one span of the original text.
        bool contiguous = true;
        for (std::size_t i = a + 1; i < b && contiguous; ++i)
            contiguous = sp[i].b == sp[i - 1].e + sep_len;
        if (contiguous) { emit_span(Span{sp[a].b, sp[b - 1].e}); return; }

        Chunk c;
        c.owned = true;
        for (std::size_t i = a; i < b; ++i) {
            if (i > a) c.text += sep.s32;
            for (std::size_t j = sp[i].b; j < sp[i].e; ++j) c.text.push_back(cp(d_[j]));
        }
        if (o_.strip_whitespace) {
            std::size_t x = 0, y = c.text.size();
            while (x < y && is_py_space(c.text[x])) ++x;
            while (y > x && is_py_space(c.text[y - 1])) --y;
            c.text = c.text.substr(x, y - x);
        }
        if (!c.text.empty()) out_.push_back(std::move(c));
    }

    void emit_span(Span s) {
        if (o_.strip_whitespace) {
            while (s.b < s.e && is_py_space(cp(d_[s.b]))) ++s.b;
            while (s.e > s.b && is_py_space(cp(d_[s.e - 1]))) --s.e;
        }
        if (s.e > s.b) { Chunk c; c.span = s; out_.push_back(std::move(c)); }
    }
};

RecursiveSplitter::RecursiveSplitter(Options opts) : opts_(std::move(opts)) {
    if (opts_.chunk_size == 0) throw std::invalid_argument("chunk_size must be > 0");
    if (opts_.chunk_overlap > opts_.chunk_size)
        throw std::invalid_argument("chunk_overlap must be <= chunk_size");
    if (opts_.separators.empty()) opts_.separators = {U"\n\n", U"\n", U" ", U""};
    for (const auto& s : opts_.separators) {
        Separator sep;
        sep.s32 = s;
        for (char32_t c : s) {
            if (c > 0xFF) sep.fits8 = false;
            if (c > 0xFFFF) sep.fits16 = false;
            sep.s8.push_back(static_cast<char>(static_cast<unsigned char>(c)));
            sep.s16.push_back(static_cast<char16_t>(c));
        }
        seps_.push_back(std::move(sep));
    }
}

std::vector<Chunk> RecursiveSplitter::split(int kind, const void* data, std::size_t n) const {
    switch (kind) {
        // std::string_view / u16string_view / u32string_view give us fast,
        // memchr-style find() for free, so the template uses char types.
        case 1: return Run<char>(*this, static_cast<const char*>(data), n).go();
        case 2: return Run<char16_t>(*this, static_cast<const char16_t*>(data), n).go();
        case 4: return Run<char32_t>(*this, static_cast<const char32_t*>(data), n).go();
        default: throw std::invalid_argument("unknown string kind");
    }
}

}  // namespace fastsplit
