#include "pretokenize.h"

#include <algorithm>
#include <thread>
#include <unordered_map>

#include "unicode_tables.h"

namespace pbpe {
namespace {

enum Cls : uint8_t { LETTER, DIGIT, SPACE, PUNCT };  // PUNCT = [^\s\w] or '_'

template <size_t N>
bool in(const unicode::Range (&t)[N], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (t[mid].hi < cp)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < N && t[lo].lo <= cp;
}

Cls classify(uint32_t cp) {
    if (cp == '_') return PUNCT;
    if (in(unicode::k_digit, cp)) return DIGIT;  // \d is a subset of \w
    if (in(unicode::k_word, cp)) return LETTER;
    if (in(unicode::k_space, cp)) return SPACE;
    return PUNCT;
}

struct AsciiTable {
    Cls cls[128];
    AsciiTable() {
        for (uint32_t c = 0; c < 128; ++c) cls[c] = classify(c);
    }
};
const AsciiTable kAscii;

// Decode one character at i: its length in bytes and class. Invalid UTF-8 (incl. overlong forms,
// surrogates, > U+10FFFF, truncated sequences): one byte, class PUNCT -- like surrogateescape.
inline void decode(const uint8_t* s, size_t n, size_t i, size_t& len, Cls& cls) {
    const uint8_t b = s[i];
    if (b < 0x80) {
        len = 1;
        cls = kAscii.cls[b];
        return;
    }
    uint32_t cp;
    size_t need;
    uint8_t lo = 0x80, hi = 0xBF;  // allowed range of the second byte
    if (b >= 0xC2 && b <= 0xDF) {
        need = 1;
        cp = b & 0x1F;
    } else if (b >= 0xE0 && b <= 0xEF) {
        need = 2;
        cp = b & 0x0F;
        if (b == 0xE0) lo = 0xA0;
        if (b == 0xED) hi = 0x9F;
    } else if (b >= 0xF0 && b <= 0xF4) {
        need = 3;
        cp = b & 0x07;
        if (b == 0xF0) lo = 0x90;
        if (b == 0xF4) hi = 0x8F;
    } else {
        len = 1;
        cls = PUNCT;
        return;
    }
    for (size_t k = 1; k <= need; ++k) {  // truncated or malformed -> one invalid byte
        if (i + k >= n) {
            len = 1;
            cls = PUNCT;
            return;
        }
        const uint8_t c = s[i + k];
        const uint8_t l = k == 1 ? lo : 0x80, h = k == 1 ? hi : 0xBF;
        if (c < l || c > h) {
            len = 1;
            cls = PUNCT;
            return;
        }
        cp = (cp << 6) | (c & 0x3F);
    }
    len = need + 1;
    cls = classify(cp);
}

inline bool ascii_space(uint8_t b) { return b < 0x80 && kAscii.cls[b] == SPACE; }

}  // namespace

size_t gpt2_piece_end(const uint8_t* s, size_t n, size_t i) {
    // 's 't 're 've 'm 'll 'd
    if (s[i] == '\'' && i + 1 < n) {
        const uint8_t c = s[i + 1];
        if (c == 's' || c == 't' || c == 'm' || c == 'd') return i + 2;
        if (i + 2 < n) {
            const uint8_t c2 = s[i + 2];
            if ((c == 'r' && c2 == 'e') || (c == 'v' && c2 == 'e') || (c == 'l' && c2 == 'l')) return i + 3;
        }
    }
    auto run = [&](size_t p, Cls want) {
        size_t len;
        Cls c;
        while (p < n) {
            decode(s, n, p, len, c);
            if (c != want) break;
            p += len;
        }
        return p;
    };
    size_t len;
    Cls c;
    decode(s, n, i, len, c);
    // " ?X+" for X in letters, digits, punctuation: the optional space is tried first
    if (s[i] == ' ' && i + 1 < n) {
        size_t len1;
        Cls c1;
        decode(s, n, i + 1, len1, c1);
        if (c1 != SPACE) return run(i + 1, c1);
    }
    if (c != SPACE) return run(i, c);
    // \s+(?!\S) | \s+
    size_t p = i, last = i;
    int m = 0;
    while (p < n) {
        size_t l;
        Cls cc;
        decode(s, n, p, l, cc);
        if (cc != SPACE) break;
        last = p;
        p += l;
        ++m;
    }
    if (p == n || m == 1) return p;  // whole run (end of text), or \s+ with a single character
    return last;                     // leave the last whitespace character for the next piece
}

void gpt2_split(std::string_view data, std::vector<std::pair<size_t, size_t>>& out) {
    const auto* s = reinterpret_cast<const uint8_t*>(data.data());
    const size_t n = data.size();
    for (size_t i = 0; i < n;) {
        const size_t e = gpt2_piece_end(s, n, i);
        out.emplace_back(i, e - i);
        i = e;
    }
}

std::vector<std::pair<std::string_view, int64_t>> gpt2_count(const std::vector<std::string_view>& docs,
                                                              int threads, size_t region_bytes) {
    if (threads <= 0) threads = int(std::max(1u, std::thread::hardware_concurrency()));
    size_t total = 0;
    for (auto d : docs) total += d.size();
    const size_t target =
        region_bytes ? region_bytes : std::max<size_t>(1 << 16, total / (size_t(threads) * 8) + 1);

    // Regions: (doc, begin, end). A cut at j needs s[j-1] ASCII non-whitespace and s[j] ASCII
    // whitespace: no pattern branch can match across that position, and pieces ending right
    // before it never look further (runs stop at whitespace anyway).
    struct Region {
        size_t doc, begin, end;
    };
    std::vector<Region> regions;
    for (size_t d = 0; d < docs.size(); ++d) {
        const auto* s = reinterpret_cast<const uint8_t*>(docs[d].data());
        const size_t n = docs[d].size();
        size_t begin = 0;
        while (begin < n) {
            size_t j = begin + target;
            while (j < n && !(ascii_space(s[j]) && s[j - 1] < 0x80 && !ascii_space(s[j - 1]))) ++j;
            if (j >= n) j = n;
            regions.push_back({d, begin, j});
            begin = j;
        }
    }

    using Map = std::unordered_map<std::string_view, int64_t>;
    std::vector<Map> maps(threads);
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(threads);
    for (int w = 0; w < threads; ++w) {
        pool.emplace_back([&, w] {
            try {
                Map& m = maps[w];
                for (size_t r = w; r < regions.size(); r += threads) {
                    const Region& g = regions[r];
                    const auto* s = reinterpret_cast<const uint8_t*>(docs[g.doc].data());
                    for (size_t i = g.begin; i < g.end;) {
                        const size_t e = gpt2_piece_end(s, g.end, i);
                        ++m[std::string_view(docs[g.doc].data() + i, e - i)];
                        i = e;
                    }
                }
            } catch (...) {
                errors[w] = std::current_exception();
            }
        });
    }
    for (auto& t : pool) t.join();
    for (auto& e : errors)
        if (e) std::rethrow_exception(e);
    for (int w = 1; w < threads; ++w) {
        for (const auto& [k, v] : maps[w]) maps[0][k] += v;
        Map().swap(maps[w]);
    }
    return {maps[0].begin(), maps[0].end()};
}

}  // namespace pbpe
