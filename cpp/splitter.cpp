#include "splitter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace fastsplit {

namespace {

constexpr std::size_t npos = static_cast<std::size_t>(-1);

// Code point value of one element. `char` may be signed, so go via unsigned char.
template <class C>
inline char32_t cp(C c) {
    if constexpr (sizeof(C) == 1) return static_cast<unsigned char>(c);
    else return static_cast<char32_t>(c);
}

// First index of code unit c in [p, p + n), or npos. For 1-byte strings this
// is memchr. libc++/libstdc++ search 2- and 4-byte strings one unit at a time,
// which made scanning for "\n" the hottest loop on any text with a code
// point above U+00FF (CJK, emoji, ...). memchr on the low byte is
// vectorised; each byte hit is checked for alignment and the full unit.
// Text where that byte is common (e.g. U+0Axx scripts for "\n") makes too
// many false hits, so after a few we fall back to the plain loop.
template <class C>
inline std::size_t find_unit(const C* p, std::size_t n, C c) {
    if constexpr (sizeof(C) == 1) {
        const void* r = std::memchr(p, static_cast<unsigned char>(c), n);
        return r ? static_cast<std::size_t>(static_cast<const C*>(r) - p) : npos;
    } else {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
        const unsigned char lo = static_cast<unsigned char>(static_cast<std::uint32_t>(c) & 0xFF);
        const unsigned char* b = reinterpret_cast<const unsigned char*>(p);
        const std::size_t nb = n * sizeof(C);
        std::size_t at = 0;
        for (int misses = 0; misses < 32;) {
            const void* r = std::memchr(b + at, lo, nb - at);
            if (!r) return npos;
            std::size_t off = static_cast<std::size_t>(static_cast<const unsigned char*>(r) - b);
            if (off % sizeof(C) == 0 && p[off / sizeof(C)] == c) return off / sizeof(C);
            ++misses;
            at = off + 1;
        }
        for (std::size_t i = (at + sizeof(C) - 1) / sizeof(C); i < n; ++i)
            if (p[i] == c) return i;
        return npos;
#else
        for (std::size_t i = 0; i < n; ++i)
            if (p[i] == c) return i;
        return npos;
#endif
    }
}

// First index of needle in [p, p + n), or npos. needle is not empty.
template <class C>
inline std::size_t find_text(const C* p, std::size_t n, std::basic_string_view<C> needle) {
    const std::size_t m = needle.size();
    if (m > n) return npos;
    std::size_t i = 0;
    while (true) {
        std::size_t r = find_unit(p + i, n - m + 1 - i, needle[0]);
        if (r == npos) return npos;
        i += r;
        if (std::equal(needle.begin() + 1, needle.end(), p + i + 1)) return i;
        ++i;
    }
}

// Shortest text a node list can match.
std::size_t min_length(const std::vector<Node>& seq) {
    std::size_t n = 0;
    for (const Node& nd : seq) {
        if (nd.type == Node::Class) n += nd.min;
        else if (nd.type == Node::Repeat) n += nd.min * min_length(nd.alts[0]);
        else if (nd.type == Node::Alt) {
            std::size_t best = npos;
            for (const auto& alt : nd.alts) best = std::min(best, min_length(alt));
            n += best == npos ? 0 : best;
        }
    }
    return n;
}

// Is there a repeated group that can match ""? It would repeat forever.
bool empty_repeat(const std::vector<Node>& seq) {
    for (const Node& nd : seq) {
        if (nd.type == Node::Repeat && min_length(nd.alts[0]) == 0) return true;
        for (const auto& alt : nd.alts)
            if (empty_repeat(alt)) return true;
    }
    return false;
}

// Can the node list only match empty text?
bool always_empty(const std::vector<Node>& seq) {
    for (const Node& nd : seq) {
        if (nd.type == Node::Class && nd.max > 0) return false;
        if (nd.type == Node::Repeat && nd.max > 0 && !always_empty(nd.alts[0])) return false;
        if (nd.type == Node::Alt)
            for (const auto& alt : nd.alts)
                if (!always_empty(alt)) return false;
    }
    return true;
}

// The one character a node matches, if there is only one.
bool literal(const Node& f, char32_t& c) {
    if (f.type != Node::Class || f.min != 1 || f.max != 1 || f.cc.negate || f.cc.space ||
        f.cc.ranges.size() != 1 || f.cc.ranges[0].first != f.cc.ranges[0].second)
        return false;
    c = f.cc.ranges[0].first;
    return true;
}

// Collect the classes that can match the first character consumed from
// seq[i:] followed by `then` (a stack of continuations). Returns false if that
// whole program can match without consuming anything.
bool first_classes(const std::vector<Node>& seq, std::size_t i,
                   const std::vector<std::pair<const std::vector<Node>*, std::size_t>>& then,
                   std::vector<const CharClass*>& out) {
    for (; i < seq.size(); ++i) {
        const Node& nd = seq[i];
        if (nd.type == Node::Class) {
            out.push_back(&nd.cc);
            if (nd.min > 0) return true;
        } else if (nd.type == Node::Repeat) {
            // The group itself never matches "" (the constructor checks).
            first_classes(nd.alts[0], 0, {}, out);
            if (nd.min > 0) return true;
        } else if (nd.type == Node::Alt) {
            auto rest = then;
            rest.emplace_back(&seq, i + 1);
            bool all = true;
            for (const auto& alt : nd.alts) all = first_classes(alt, 0, rest, out) && all;
            return all;
        }
        // Lookarounds consume nothing; skipping them only widens the set.
    }
    if (then.empty()) return false;
    auto up = then;
    auto [s, j] = up.back();
    up.pop_back();
    return first_classes(*s, j, up, out);
}

}  // namespace

// One split of one document, for one character width C. With Measured, piece
// lengths come from a LengthFn (tokens) instead of the span's size.
template <class C, bool Measured = false>
class Run {
public:
    Run(const RecursiveSplitter& s, const C* data, std::size_t n, const LengthFn* measure = nullptr)
        : s_(s), o_(s.opts_), d_(data), n_(n), measure_(measure) {}

    std::vector<Chunk> go() {
        // Short-text shortcut. When the separator is kept, the pieces of a
        // split always concatenate back to the text, and if the text is
        // shorter than chunk_size every piece is too, so LangChain merges
        // them all into one chunk: the (stripped) text itself. Skipping the
        // separator search matters for corpora of many small files.
        // Not with keep_separator=False: there, pieces are re-joined with the
        // separator and empty pieces are dropped, which can change the text.
        // Not when Measured either: token counts of the pieces needn't add up
        // to the token count of the whole.
        if (!Measured && o_.keep != KeepSeparator::None && n_ < o_.chunk_size) {
            emit_span(Span{0, n_});
            return std::move(out_);
        }
        split_recursive(Span{0, n_}, 0);
        return std::move(out_);
    }

private:
    const RecursiveSplitter& s_;
    const Options& o_;
    const C* d_;
    std::size_t n_;
    const LengthFn* measure_;
    std::vector<Chunk> out_;

    // A piece and its length in the unit chunk_size is given in. Plain spans
    // already know their length, so only measured ones carry it.
    struct MeasuredSpan : Span {
        std::size_t len = 0;
        std::size_t size() const { return len; }
    };
    using Piece = std::conditional_t<Measured, MeasuredSpan, Span>;

    using View = std::basic_string_view<C>;

    // Positions of every "\n" in the document, built on first use. Most
    // separators of code languages start with "\n" (VB6 has 14 of them), and
    // split_recursive searches a piece for each separator in turn, so without
    // this every one of them rescans the same newlines. With it, the text is
    // scanned once and each search walks this list.
    mutable std::vector<std::uint32_t> nl_;
    mutable bool nl_built_ = false;

    bool indexable(View needle) const {
        return !needle.empty() && needle[0] == C('\n') && n_ <= UINT32_MAX;
    }

    const std::vector<std::uint32_t>& newlines() const {
        if (!nl_built_) {
            nl_built_ = true;
            // Rough guess (one line per ~40 characters) to avoid most regrowth.
            nl_.reserve(n_ / 40 + 16);
            for (std::size_t i = 0;; ++i) {
                std::size_t r = find_unit(d_ + i, n_ - i, C('\n'));
                if (r == npos) break;
                i += r;
                nl_.push_back(static_cast<std::uint32_t>(i));
            }
        }
        return nl_;
    }

    // First newline position >= from.
    std::vector<std::uint32_t>::const_iterator nl_from(std::size_t from) const {
        const auto& nl = newlines();
        return std::lower_bound(nl.begin(), nl.end(), static_cast<std::uint32_t>(from));
    }

    // Absolute index of needle in [from, span.e), or npos.
    std::size_t find_in(const Span& span, std::size_t from, View needle) const {
        if (indexable(needle)) {
            const std::size_t m = needle.size();
            for (auto it = nl_from(from); it != nl_.end() && *it + m <= span.e; ++it)
                if (std::equal(needle.begin() + 1, needle.end(), d_ + *it + 1)) return *it;
            return npos;
        }
        std::size_t r = find_text(d_ + from, span.e - from, needle);
        return r == npos ? npos : from + r;
    }

    bool fits(const Separator& sep) const {
        if (sep.kind != SepKind::Literal) return true;
        if constexpr (sizeof(C) == 1) return sep.fits8;
        else if constexpr (sizeof(C) == 2) return sep.fits16;
        else return true;
    }

    View sep_view(const Separator& sep) const {
        if constexpr (sizeof(C) == 1) return View(sep.s8);
        else if constexpr (sizeof(C) == 2) return View(sep.s16);
        else return View(sep.s32);
    }

    // Absolute index of the next match of sep in [from, span.e), or npos.
    // The match length goes to `len`. (Not used for AtEnd, which split_on
    // handles on its own.)
    std::size_t find(const Span& span, const Separator& sep, std::size_t from, std::size_t& len) const {
        if (sep.kind == SepKind::Pattern) return find_pattern(span, sep, from, len);
        len = sep.size();
        return find_in(span, from, sep_view(sep));
    }

    // Leftmost match, tried start by start with re's priorities, like
    // re.search on the substring: nothing (lookarounds included) can see outside
    // the span, because LangChain calls re on the piece, not the whole text.
    std::size_t find_pattern(const Span& span, const Separator& sep, std::size_t from, std::size_t& len) const {
        const Cont top{&sep.pattern, 0, nullptr};
        View pre;
        if constexpr (sizeof(C) == 1) { if (!sep.prefix_fits8) return npos; pre = View(sep.prefix8); }
        else if constexpr (sizeof(C) == 2) { if (!sep.prefix_fits16) return npos; pre = View(sep.prefix16); }
        else pre = View(sep.prefix32);
        const std::size_t plen = pre.size();
        auto try_at = [&](std::size_t i) {
            if (sep.use_first && !sep.may_start(cp(d_[i + plen]))) return false;
            std::size_t end;
            if (!match(&top, i, span, end)) return false;
            len = end - i;
            return true;
        };
        View behind;
        if constexpr (sizeof(C) == 1) { if (!sep.behind_fits8) return npos; behind = View(sep.behind8); }
        else if constexpr (sizeof(C) == 2) { if (!sep.behind_fits16) return npos; behind = View(sep.behind16); }
        else behind = View(sep.behind32);
        if (!behind.empty()) {
            // The match starts right after an occurrence of this text, which
            // may itself lie before `from`.
            const std::size_t w = behind.size();
            for (std::size_t at = from - std::min(w, from - span.b); at < span.e; ++at) {
                at = find_in(span, at, behind);
                if (at == npos || at + w + sep.min_len > span.e) return npos;
                if (try_at(at + w)) return at + w;
            }
            return npos;
        }
        if (sep.line_start && n_ <= UINT32_MAX) {
            // The start of the piece counts as the start of a line.
            if (from == span.b && from + sep.min_len <= span.e && try_at(from)) return from;
            for (auto it = nl_from(from > span.b ? from - 1 : from); it != nl_.end(); ++it) {
                const std::size_t i = std::size_t{*it} + 1;
                if (i + sep.min_len > span.e) return npos;
                if (try_at(i)) return i;
            }
            return npos;
        }
        if (indexable(pre)) {
            // Walk the newline list (see newlines()).
            for (auto it = nl_from(from); it != nl_.end(); ++it) {
                const std::size_t i = *it;
                if (i + sep.min_len > span.e) return npos;
                if (std::equal(pre.begin() + 1, pre.end(), d_ + i + 1) && try_at(i)) return i;
            }
            return npos;
        }
        for (std::size_t i = from; i + sep.min_len <= span.e; ++i) {
            if (plen) {
                // Jump to the next occurrence of the literal prefix.
                std::size_t r = find_text(d_ + i, span.e - i, pre);
                if (r == npos) return npos;
                i += r;
                if (i + sep.min_len > span.e) return npos;
            }
            if (try_at(i)) return i;
        }
        return npos;
    }

    // Backtracking matcher. `k` is the rest of the program (a node list, a
    // position in it, and what follows once that list is done), so each
    // choice point simply tries its options in re's order and returns the
    // first one for which the whole rest matches.
    struct Cont {
        const std::vector<Node>* seq;
        std::size_t i;
        const Cont* next;
    };

    bool match(const Cont* k, std::size_t pos, const Span& in, std::size_t& out) const {
        while (k && k->i == k->seq->size()) k = k->next;
        if (!k) { out = pos; return true; }
        const Node& nd = (*k->seq)[k->i];
        const Cont rest{k->seq, k->i + 1, k->next};
        switch (nd.type) {
            case Node::Class: {
                std::size_t n = 0;
                while (n < nd.max && pos + n < in.e && nd.cc.match(cp(d_[pos + n]))) ++n;
                if (n < nd.min) return false;
                if (nd.greedy) {
                    for (std::size_t c = n + 1; c-- > nd.min;)
                        if (match(&rest, pos + c, in, out)) return true;
                } else {
                    for (std::size_t c = nd.min; c <= n; ++c)
                        if (match(&rest, pos + c, in, out)) return true;
                }
                return false;
            }
            case Node::Repeat: {
                // The group can match in only one way at each position, so the
                // places where a repeat can end form a single list. A loop
                // finds them, not recursion: there may be millions.
                const Cont sub{&nd.alts[0], 0, nullptr};
                std::size_t at = pos, end;
                if (!nd.greedy) {
                    for (std::size_t n = 0;; ++n, at = end) {
                        if (n >= nd.min && match(&rest, at, in, out)) return true;
                        if (n == nd.max || !match(&sub, at, in, end)) return false;
                    }
                }
                std::vector<std::size_t> ends;  // where the rest may start
                for (std::size_t n = 0;; ++n, at = end) {
                    if (n >= nd.min) ends.push_back(at);
                    if (n == nd.max || !match(&sub, at, in, end)) break;
                }
                for (std::size_t c = ends.size(); c-- > 0;)
                    if (match(&rest, ends[c], in, out)) return true;
                return false;
            }
            case Node::Alt:
                for (const auto& alt : nd.alts) {
                    const Cont sub{&alt, 0, &rest};
                    if (match(&sub, pos, in, out)) return true;
                }
                return false;
            case Node::NotAhead:
            case Node::Ahead: {
                const Cont sub{&nd.alts[0], 0, nullptr};
                std::size_t ignored;
                if (match(&sub, pos, in, ignored) != (nd.type == Node::Ahead)) return false;
                return match(&rest, pos, in, out);
            }
            case Node::NotBehind:
            case Node::Behind: {
                // Fixed width (re insists), so there's one place to start from.
                const Cont sub{&nd.alts[0], 0, nullptr};
                std::size_t ignored;
                const bool found = pos - in.b >= nd.width && match(&sub, pos - nd.width, in, ignored);
                if (found != (nd.type == Node::Behind)) return false;
                return match(&rest, pos, in, out);
            }
        }
        return false;
    }

    static Piece piece(std::size_t b, std::size_t e) {
        Piece p{};
        p.b = b;
        p.e = e;
        return p;
    }

    // LangChain's _split_text_with_regex, but returning spans. Every mode
    // produces contiguous pieces of the original text:
    //   None : [p0] [p1] [p2]           (separators dropped)
    //   Start: [p0] [sep p1] [sep p2]
    //   End  : [p0 sep] [p1 sep] [p2]
    // Like re.split, the search for the next match starts where the last
    // match ended (matches never overlap; their length can vary).
    // An empty match cuts between two characters, and the next search starts one
    // character later.
    // `hit`/`len`: the first match, if the caller already found it (npos:
    // search for it here).
    std::vector<Piece> split_on(const Span& span, const Separator& sep,
                               std::size_t hit = npos, std::size_t len = 0) const {
        std::vector<Piece> out;
        auto push = [&](std::size_t b, std::size_t e) {
            if (e > b) out.push_back(piece(b, e));  // LangChain drops empty pieces
        };
        if (sep.kind == SepKind::AtEnd) {
            // re.split("($)", t) cuts before a final "\n" and at the very end,
            // in every keep_separator mode: "ab\n" -> ["ab", "\n"], "ab" -> ["ab"].
            std::size_t cut = (span.e > span.b && cp(d_[span.e - 1]) == U'\n') ? span.e - 1 : span.e;
            push(span.b, cut);
            push(cut, span.e);
            return out;
        }
        if (sep.is_empty()) {
            out.reserve(span.size());
            for (std::size_t i = span.b; i < span.e; ++i) out.push_back(piece(i, i + 1));
            return out;
        }
        std::size_t pos = span.b;
        if (hit == npos) hit = find(span, sep, pos, len);
        if (o_.keep == KeepSeparator::Start) {
            push(span.b, hit == npos ? span.e : hit);
            while (hit != npos) {
                std::size_t nlen = 0;
                std::size_t nxt = find(span, sep, hit + std::max<std::size_t>(len, 1), nlen);
                push(hit, nxt == npos ? span.e : nxt);
                hit = nxt;
                len = nlen;
            }
            return out;
        }
        while (hit != npos) {
            if (o_.keep == KeepSeparator::End) push(pos, hit + len);
            else push(pos, hit);
            pos = hit + len;
            hit = find(span, sep, hit + std::max<std::size_t>(len, 1), len);
        }
        push(pos, span.e);
        return out;
    }

    // RecursiveCharacterTextSplitter._split_text
    void split_recursive(const Span& text, std::size_t first) {
        const auto& seps = s_.seps_;
        std::size_t chosen = seps.size() - 1, next = seps.size();
        // The first match of the chosen separator, reused by split_on.
        std::size_t hit = npos, hit_len = 0;
        for (std::size_t i = first; i < seps.size(); ++i) {
            if (seps[i].is_empty()) { chosen = i; break; }
            // "$" matches every text, so re.search always finds it.
            if (seps[i].kind == SepKind::AtEnd) { chosen = i; next = i + 1; break; }
            std::size_t len;
            if (fits(seps[i]) && (hit = find(text, seps[i], text.b, len)) != npos) {
                chosen = i; next = i + 1; hit_len = len; break;
            }
        }
        const Separator& sep = seps[chosen];
        std::vector<Piece> splits = split_on(text, sep, hit, hit_len);
        // LangChain collects the pieces shorter than chunk_size in a list
        // ("good splits") and merges it when a long piece comes. Those pieces
        // are always a run of consecutive splits, so we merge the run
        // [good, k) in place instead of copying it.
        std::size_t good = 0;
        for (std::size_t k = 0; k < splits.size(); ++k) {
            Piece& s = splits[k];
            // Measured here, not in split_on: LangChain measures a piece only
            // once it has dealt with the ones before it, so a length function
            // that raises does so at the same point.
            if constexpr (Measured) s.len = measure_->piece(s);
            if (s.size() < o_.chunk_size) continue;
            if (k > good) merge(splits.data() + good, k - good, sep);
            good = k + 1;
            // Out of separators: LangChain appends the piece as-is, without
            // strip(). (Hypothesis found this one: text=" ", chunk_size=1.)
            if (next >= seps.size()) { Chunk c; c.span = s; out_.push_back(std::move(c)); }
            else split_recursive(s, next);
        }
        if (splits.size() > good) merge(splits.data() + good, splits.size() - good, sep);
    }

    // TextSplitter._merge_splits. The Python version pops from the front of a
    // list, which is O(n) per pop. Here the window is just two indices.
    void merge(const Piece* sp, std::size_t count, const Separator& sep) {
        std::size_t sep_len;
        if constexpr (Measured) sep_len = measure_->text(o_.keep == KeepSeparator::None ? sep.join : std::u32string());
        else sep_len = o_.keep == KeepSeparator::None ? sep.join.size() : 0;
        const std::size_t size = o_.chunk_size, overlap = o_.chunk_overlap;
        std::size_t start = 0, end = 0, total = 0;
        for (std::size_t k = 0; k < count; ++k) {
            const std::size_t len = sp[k].size();
            if (total + len + (end > start ? sep_len : 0) > size && end > start) {
                emit_joined(sp, start, end, sep);
                while (total > overlap || (total + len + (end > start ? sep_len : 0) > size && total > 0)) {
                    total -= sp[start].size() + (end - start > 1 ? sep_len : 0);
                    ++start;
                }
            }
            end = k + 1;
            total += len + (end - start > 1 ? sep_len : 0);
        }
        if (end > start) emit_joined(sp, start, end, sep);
    }

    void emit_joined(const Piece* sp, std::size_t a, std::size_t b, const Separator& sep) {
        // Fast path: the pieces sit next to each other in the input (with
        // exactly one separator between them if we drop separators), so the
        // joined chunk is just one span of the original text.
        // If the join string differs from the matched text (regex escapes),
        // the input never contains the joined chunk, so we must build it.
        const bool joined_differs = o_.keep == KeepSeparator::None && !sep.join_is_match;
        // (Patterns always have join_is_match == false, so their gap is never used.)
        const std::size_t gap = o_.keep == KeepSeparator::None ? sep.size() : 0;
        bool contiguous = !(joined_differs && b - a > 1);
        for (std::size_t i = a + 1; i < b && contiguous; ++i)
            contiguous = sp[i].b == sp[i - 1].e + gap;
        if (contiguous) { emit_span(Span{sp[a].b, sp[b - 1].e}); return; }

        const std::u32string none;
        const std::u32string& join = o_.keep == KeepSeparator::None ? sep.join : none;
        std::size_t total = (b - a - 1) * join.size();
        for (std::size_t i = a; i < b; ++i) total += sp[i].e - sp[i].b;
        std::u32string text;
        text.reserve(total);
        for (std::size_t i = a; i < b; ++i) {
            if (i > a) text += join;
            const std::size_t n = sp[i].e - sp[i].b, at = text.size();
            text.resize(at + n);
            const C* from = d_ + sp[i].b;
            char32_t* to = &text[at];
            for (std::size_t j = 0; j < n; ++j) to[j] = cp(from[j]);
        }
        std::size_t x = 0, y = text.size();
        if (o_.strip_whitespace) {
            while (x < y && is_py_space(text[x])) ++x;
            while (y > x && is_py_space(text[y - 1])) --y;
        }
        if (x == y) return;
        // Where the k-th character of `text` comes from in the input. Characters
        // of a re-joined separator get the positions right after the previous piece.
        auto origin = [&](std::size_t k) {
            for (std::size_t i = a;; ++i) {
                const std::size_t n = sp[i].e - sp[i].b + (i + 1 < b ? join.size() : 0);
                if (k < n) return sp[i].b + k;
                k -= n;
            }
        };
        Chunk c;
        c.owned = true;
        c.span.b = origin(x);
        c.span.e = std::max(origin(y - 1) + 1, c.span.b);
        text.resize(y);
        if (x) text.erase(0, x);
        c.text = std::move(text);
        out_.push_back(std::move(c));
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
    if (!opts_.joins.empty() && opts_.joins.size() != opts_.separators.size())
        throw std::invalid_argument("joins must have one entry per separator");
    if (!opts_.specs.empty() && opts_.specs.size() != opts_.separators.size())
        throw std::invalid_argument("patterns must have one entry per separator");
    for (std::size_t k = 0; k < opts_.separators.size(); ++k) {
        const auto& s = opts_.separators[k];
        Separator sep;
        sep.s32 = s;
        sep.join = opts_.joins.empty() ? s : opts_.joins[k];
        sep.join_is_match = sep.join == s;
        if (!opts_.specs.empty()) {
            sep.kind = opts_.specs[k].kind;
            sep.pattern = opts_.specs[k].pattern;
            if (sep.kind != SepKind::Literal) sep.join_is_match = false;
            if (sep.kind == SepKind::Pattern) {
                if (empty_repeat(sep.pattern))
                    throw std::invalid_argument("a repeated group must not match empty text");
                sep.min_len = min_length(sep.pattern);
                // Patterns that match "" in some places and text in others would
                // need all of re.split's empty-match rules; the Python side never
                // sends one.
                if (sep.min_len == 0 && !always_empty(sep.pattern))
                    throw std::invalid_argument("pattern separators must match empty text always or never");
                if (!sep.pattern.empty() && sep.pattern[0].type == Node::Behind) {
                    char32_t c;
                    for (const Node& f : sep.pattern[0].alts[0]) {
                        if (!literal(f, c)) { sep.behind32.clear(); break; }
                        sep.behind32.push_back(c);
                    }
                    for (char32_t b : sep.behind32) {
                        if (b > 0xFF) sep.behind_fits8 = false;
                        if (b > 0xFFFF) sep.behind_fits16 = false;
                        sep.behind8.push_back(static_cast<char>(static_cast<unsigned char>(b)));
                        sep.behind16.push_back(static_cast<char16_t>(b));
                    }
                }
                if (!sep.pattern.empty() && sep.pattern[0].type == Node::NotBehind) {
                    // "(?m:^)" arrives as "(?<![^\n])".
                    const auto& behind = sep.pattern[0].alts[0];
                    sep.line_start = behind.size() == 1 && behind[0].type == Node::Class &&
                                     behind[0].min == 1 && behind[0].max == 1 && behind[0].cc.negate &&
                                     !behind[0].cc.space && behind[0].cc.ranges.size() == 1 &&
                                     behind[0].cc.ranges[0] == std::pair<char32_t, char32_t>(U'\n', U'\n');
                }
                for (const Node& f : sep.pattern) {
                    char32_t c;
                    if (!literal(f, c)) break;
                    sep.prefix32.push_back(c);
                    if (c > 0xFF) sep.prefix_fits8 = false;
                    if (c > 0xFFFF) sep.prefix_fits16 = false;
                    sep.prefix8.push_back(static_cast<char>(static_cast<unsigned char>(c)));
                    sep.prefix16.push_back(static_cast<char16_t>(c));
                }
                std::vector<const CharClass*> firsts;
                // min_len > prefix length is required so that the character
                // after the prefix always exists when we look it up.
                if (sep.min_len > sep.prefix32.size() &&
                    first_classes(sep.pattern, sep.prefix32.size(), {}, firsts)) {
                    sep.use_first = true;
                    for (const CharClass* cc : firsts) sep.first_cc.push_back(*cc);
                    for (char32_t c = 0; c < 256; ++c)
                        for (const CharClass& cc : sep.first_cc)
                            if (cc.match(c)) { sep.first8[c] = true; break; }
                }
            }
        }
        for (char32_t c : s) {
            if (c > 0xFF) sep.fits8 = false;
            if (c > 0xFFFF) sep.fits16 = false;
            sep.s8.push_back(static_cast<char>(static_cast<unsigned char>(c)));
            sep.s16.push_back(static_cast<char16_t>(c));
        }
        seps_.push_back(std::move(sep));
    }
}

namespace {

template <class C>
std::vector<Chunk> run(const RecursiveSplitter& s, const void* data, std::size_t n, const LengthFn* measure) {
    const C* d = static_cast<const C*>(data);
    return measure ? Run<C, true>(s, d, n, measure).go() : Run<C>(s, d, n).go();
}

}  // namespace

std::vector<Chunk> RecursiveSplitter::split(int kind, const void* data, std::size_t n,
                                            const LengthFn* measure) const {
    switch (kind) {
        case 1: return run<char>(*this, data, n, measure);
        case 2: return run<char16_t>(*this, data, n, measure);
        case 4: return run<char32_t>(*this, data, n, measure);
        default: throw std::invalid_argument("unknown string kind");
    }
}

}  // namespace fastsplit
