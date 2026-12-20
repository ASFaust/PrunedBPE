#include "refine.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <thread>

namespace pbpe {

Refiner::Refiner(const std::vector<std::string>& docs, const std::vector<Op>& ops) : ops_(ops) {
    // Token strings and liveness from the op log.
    for (int t = 0; t < kNumBytes; ++t) {
        str_.push_back(std::string(1, char(t)));
        alive_.push_back(1);
    }
    for (const Op& op : ops) {
        PBPE_CHECK(op.kind != GAP, "refine: not available for vocabularies with gap tokens");
        if (op.kind == MERGE) {
            str_.push_back(str_[op.a] + str_[op.b]);
            alive_.push_back(1);
        } else {
            alive_[op.a] = 0;
        }
    }
    size_t total = 0;
    for (const auto& d : docs) total += d.size();
    PBPE_CHECK(total < size_t(std::numeric_limits<int32_t>::max()), "refine: corpus too large (2 GiB limit)");
    text_.reserve(total);
    for (const auto& d : docs) {
        if (d.empty()) continue;
        doc_start_.push_back(pos_t(text_.size()));
        text_ += d;
    }
    doc_start_.push_back(pos_t(text_.size()));
    hist_.fill(0);
    for (unsigned char c : text_) ++hist_[c];

    // Trie over the live tokens. Of several live tokens with the same bytes only the lowest id is
    // parsed with (like the encoder); the others are "shadows": unused, free to replace.
    root_.fill(-1);
    node_tok_.assign(1, -1);
    in_trie_.assign(str_.size(), 0);
    shadows_.assign(str_.size(), 0);
    shadow_of_.assign(str_.size(), -1);
    for (tok_t t = 0; t < tok_t(str_.size()); ++t) {
        if (!alive_[t]) continue;
        const int32_t node = trie_find(str_[t]);
        if (node >= 0 && node_tok_[node] >= 0) {
            shadow_of_[t] = node_tok_[node];
            ++shadows_[node_tok_[node]];
        } else {
            trie_insert(t);
        }
    }
    count_.assign(str_.size(), 0);
    where_.resize(str_.size());
}

// Node at which the string s ends, or -1 if the trie has no such path.
int32_t Refiner::trie_find(std::string_view s) const {
    int32_t node = root_[uint8_t(s[0])];
    for (size_t i = 1; i < s.size() && node >= 0; ++i) {
        const auto it = edge_.find((uint64_t(uint32_t(node)) << 8) | uint8_t(s[i]));
        node = it == edge_.end() ? -1 : it->second;
    }
    return node;
}

void Refiner::trie_insert(tok_t t) {
    const std::string& s = str_[t];
    int32_t node = root_[uint8_t(s[0])];
    if (node < 0) {
        node = root_[uint8_t(s[0])] = int32_t(node_tok_.size());
        node_tok_.push_back(-1);
    }
    for (size_t i = 1; i < s.size(); ++i) {
        auto [it, fresh] = edge_.emplace((uint64_t(uint32_t(node)) << 8) | uint8_t(s[i]), int32_t(node_tok_.size()));
        if (fresh) node_tok_.push_back(-1);
        node = it->second;
    }
    node_tok_[node] = t;
    in_trie_[t] = 1;
    longest_ = std::max(longest_, s.size());
}

void Refiner::parse_segment(pos_t lo, pos_t hi, std::vector<tok_t>& out, std::vector<int32_t>& best,
                            std::vector<tok_t>& from, bool cuts) {
    const size_t m = hi - lo;
    const char* text = text_.data() + lo;
    best.assign(m + 1, std::numeric_limits<int32_t>::max());
    from.resize(m + 1);
    best[0] = 0;
    size_t far = 0;  // furthest end of a token match starting before i
    for (size_t i = 0; i < m; ++i) {
        if (cuts && i > 0 && far <= i) cut_[lo + i] = 1;
        const int32_t bi = best[i] + 1;  // finite: every byte is a token
        int32_t node = root_[uint8_t(text[i])];
        size_t j = i + 1;
        while (node >= 0) {
            const tok_t tok = node_tok_[node];
            if (tok >= 0) {
                if (bi < best[j]) {
                    best[j] = bi;
                    from[j] = tok;
                }
                far = std::max(far, j);
            }
            if (j == m) break;
            const auto it = edge_.find((uint64_t(uint32_t(node)) << 8) | uint8_t(text[j]));
            if (it == edge_.end()) break;
            node = it->second;
            ++j;
        }
    }
    out.resize(best[m]);
    size_t k = out.size();
    for (size_t i = m; i > 0; i -= str_[from[i]].size()) out[--k] = from[i];
}

void Refiner::pair_add(tok_t a, tok_t b, cnt_t d) {
    const uint64_t key = pair_key(a, b);
    if (d > 0) {
        const cnt_t c = (pairs_[key] += d);
        if (c >= min_pair_count_) heap_.emplace(c, key);
    } else {
        const auto it = pairs_.find(key);
        if ((it->second += d) == 0) pairs_.erase(it);
    }
}

void Refiner::initial_parse(int threads) {
    const size_t n = text_.size(), n_docs = doc_start_.size() - 1;
    tok_at_.assign(n, -1);
    cut_.assign(n + 1, 0);
    if (threads <= 0) threads = default_threads();
    threads = std::max(1, std::min<int>(threads, int(n_docs)));
    std::vector<std::thread> pool;
    for (int w = 0; w < threads; ++w) {
        pool.emplace_back([&, w] {
            std::vector<tok_t> toks, from;
            std::vector<int32_t> best;
            for (size_t d = w; d < n_docs; d += threads) {
                parse_segment(doc_start_[d], doc_start_[d + 1], toks, best, from, true);
                pos_t p = doc_start_[d];
                for (tok_t t : toks) {
                    tok_at_[p] = t;
                    p += pos_t(str_[t].size());
                }
            }
        });
    }
    for (auto& t : pool) t.join();
    for (pos_t s : doc_start_) cut_[s] = 1;
    length_ = 0;
    for (size_t d = 0; d < n_docs; ++d) {
        tok_t prev = -1;
        for (pos_t p = doc_start_[d]; p < doc_start_[d + 1];) {
            const tok_t t = tok_at_[p];
            ++count_[t];
            where_[t].push_back(p);
            if (prev >= 0) ++pairs_[pair_key(prev, t)];
            prev = t;
            ++length_;
            p += pos_t(str_[t].size());
        }
    }
    for (const auto& [key, c] : pairs_)
        if (c >= min_pair_count_) heap_.emplace(c, key);
    parsed_ = true;
}

// Parse the segments around the given byte spans again and update all counts; returns the change
// in length. With commit = false nothing is changed (a dry run: what would the change be?).
int64_t Refiner::reparse(std::vector<std::pair<pos_t, pos_t>>& spans, bool commit) {
    int64_t delta = 0;
    std::sort(spans.begin(), spans.end());
    std::vector<tok_t> old, fresh, from;
    std::vector<int32_t> best;
    pos_t done = 0;  // everything before this cut is up to date
    for (const auto& [x, y] : spans) {
        if (y <= done) continue;
        pos_t lo = std::max(x, done), hi = y;
        while (!cut_[lo]) --lo;
        lo = std::max(lo, done);
        while (!cut_[hi]) ++hi;
        done = hi;
        old.clear();
        for (pos_t p = lo; p < hi; p += pos_t(str_[tok_at_[p]].size())) old.push_back(tok_at_[p]);
        parse_segment(lo, hi, fresh, best, from, false);
        ++stats_.segments;
        stats_.segment_bytes += hi - lo;
        delta += int64_t(fresh.size()) - int64_t(old.size());
        if (!commit || fresh == old) continue;
        // neighbours across the two cuts (none at a document boundary)
        const bool doc_lo = std::binary_search(doc_start_.begin(), doc_start_.end(), lo);
        const bool doc_hi = std::binary_search(doc_start_.begin(), doc_start_.end(), hi);
        tok_t prev = -1, next = doc_hi ? -1 : tok_at_[hi];
        if (!doc_lo) {
            pos_t q = lo - 1;
            while (tok_at_[q] < 0) --q;
            prev = tok_at_[q];
        }
        auto account = [&](const std::vector<tok_t>& seq, cnt_t d) {
            tok_t left = prev;
            for (tok_t t : seq) {
                count_[t] += d;
                if (left >= 0) pair_add(left, t, d);
                left = t;
            }
            if (next >= 0 && left >= 0) pair_add(left, next, d);
        };
        account(old, -1);
        std::fill(tok_at_.begin() + lo, tok_at_.begin() + hi, -1);
        pos_t p = lo;
        for (tok_t t : fresh) {
            tok_at_[p] = t;
            where_[t].push_back(p);
            p += pos_t(str_[t].size());
        }
        account(fresh, +1);
    }
    if (commit) length_ += delta;
    return delta;
}

// What removing token k costs exactly: the growth of the shortest parse without it (dry run
// over the segments that hold its occurrences). At most count(k) * (cover(k) - 1).
cnt_t Refiner::removal_cost(tok_t k) {
    if (!in_trie_[k] || count_[k] == 0) return 0;
    std::vector<std::pair<pos_t, pos_t>> spans;
    std::vector<pos_t>& w = where_[k];
    size_t kept = 0;
    for (pos_t p : w)
        if (tok_at_[p] == k) w[kept++] = p;  // drop stale positions while we are here
    w.resize(kept);
    std::sort(w.begin(), w.end());
    w.erase(std::unique(w.begin(), w.end()), w.end());
    for (pos_t p : w) spans.emplace_back(p, pos_t(p + str_[k].size()));
    const int32_t node = trie_find(str_[k]);
    node_tok_[node] = -1;
    const cnt_t cost = reparse(spans, false);
    node_tok_[node] = k;
    return cost;
}

// The fewest other live tokens that spell token k.
int Refiner::cover(tok_t k) const {
    const std::string& s = str_[k];
    const size_t m = s.size();
    std::vector<int> best(m + 1, std::numeric_limits<int>::max());
    best[0] = 0;
    for (size_t i = 0; i < m; ++i) {
        const int bi = best[i] + 1;
        int32_t node = root_[uint8_t(s[i])];
        size_t j = i + 1;
        while (node >= 0) {
            if (node_tok_[node] >= 0 && !(i == 0 && j == m) && bi < best[j]) best[j] = bi;
            if (j == m) break;
            const auto it = edge_.find((uint64_t(uint32_t(node)) << 8) | uint8_t(s[j]));
            if (it == edge_.end()) break;
            node = it->second;
            ++j;
        }
    }
    return best[m];
}

// Every occurrence of the string s in the text (within documents): its span is added to
// `spans`, and the cuts inside it are cleared (a token now matches across them).
void Refiner::occurrences_of_string(const std::string& s, std::vector<std::pair<pos_t, pos_t>>& spans) {
    size_t r = 0;  // search for the needle's rarest byte, then compare
    for (size_t i = 1; i < s.size(); ++i)
        if (hist_[uint8_t(s[i])] < hist_[uint8_t(s[r])]) r = i;
    const size_t len = s.size();
    const char* base = text_.data();
    for (size_t d = 0; d + 1 < doc_start_.size(); ++d) {
        const size_t ds = doc_start_[d], de = doc_start_[d + 1];
        if (de - ds < len) continue;
        const char* q = base + ds + r;
        const char* end = base + de - (len - r) + 1;  // last admissible position of the rare byte + 1
        while (q < end && (q = static_cast<const char*>(std::memchr(q, s[r], end - q)))) {
            const char* start = q - r;
            if (std::memcmp(start, s.data(), len) == 0) {
                const pos_t x = pos_t(start - base);
                std::fill(cut_.begin() + x + 1, cut_.begin() + x + len, 0);
                spans.emplace_back(x, pos_t(x + len));
            }
            ++q;
        }
    }
}

// The most frequent adjacent pair that does not involve `banned`; c = the adjacencies that can
// be merged for sure (a run a a a counts half).
bool Refiner::best_pair(tok_t banned, tok_t& a, tok_t& b, cnt_t& c) {
    std::vector<std::array<int64_t, 3>> top;
    top_pairs(banned, 1, top);
    if (top.empty()) return false;
    a = tok_t(top[0][0]), b = tok_t(top[0][1]), c = top[0][2];
    return true;
}

// The m most frequent such pairs, as (a, b, c).
void Refiner::top_pairs(tok_t banned, int m, std::vector<std::array<int64_t, 3>>& out) {
    std::vector<std::pair<cnt_t, uint64_t>> skipped;
    tok_t a, b;
    cnt_t c;
    out.clear();
    while (!heap_.empty() && int(out.size()) < m) {
        const auto [cnt, key] = heap_.top();
        const auto it = pairs_.find(key);
        if (it == pairs_.end() || it->second != cnt) {
            heap_.pop();  // stale
            continue;
        }
        if (cnt < min_pair_count_) break;
        a = key_first(key);
        b = key_second(key);
        c = a == b ? cnt / 2 : cnt;
        auto spaces = [&](tok_t t) { return str_[t].find_first_not_of(' ') == std::string::npos; };
        bool forbidden = space_prefix_ && str_[b].back() == ' ' && !(spaces(a) && spaces(b));
        if (forbidden && space_prefix_ == 2) {
            const std::string ab = str_[a] + str_[b];
            forbidden = is_word_byte(uint8_t(ab[ab.find_last_not_of(' ')]));
        }
        if (!forbidden && (ban_start_[uint8_t(str_[a][0])] || ban_end_[uint8_t(str_[b].back())])) {
            const std::string ab = str_[a] + str_[b];
            forbidden = ab.find_first_not_of(ab[0]) != std::string::npos;
        }
        if (!(a == banned || b == banned || c < min_pair_count_ || forbidden)) out.push_back({a, b, c});
        skipped.push_back(heap_.top());
        heap_.pop();
    }
    for (const auto& e : skipped) heap_.push(e);
}

// Exact gain of adding the concatenation of (a, b) to the vocabulary: by how much the shortest
// parse gets shorter (dry run over the segments that contain the string). At least the pair
// count; more where the string also occurs with another segmentation.
cnt_t Refiner::add_gain(tok_t a, tok_t b) {
    std::string s = str_[a] + str_[b];
    const int32_t node = trie_find(s);
    if (node >= 0 && node_tok_[node] >= 0) return 0;  // exists already
    const tok_t z = tok_t(str_.size());
    str_.push_back(std::move(s));
    alive_.push_back(1);
    in_trie_.push_back(0);
    shadows_.push_back(0);
    shadow_of_.push_back(-1);
    count_.push_back(0);
    where_.emplace_back();
    trie_insert(z);
    std::vector<std::pair<pos_t, pos_t>> spans;
    occurrences_of_string(str_[z], spans);
    const cnt_t gain = -reparse(spans, false);
    node_tok_[trie_find(str_[z])] = -1;
    str_.pop_back();
    alive_.pop_back();
    in_trie_.pop_back();
    shadows_.pop_back();
    shadow_of_.pop_back();
    count_.pop_back();
    where_.pop_back();
    return gain;
}

// Replace k by the concatenation of (a, b); returns by how much the parse got shorter.
int64_t Refiner::apply(tok_t k, tok_t a, tok_t b) {
    std::vector<std::pair<pos_t, pos_t>> spans;
    ops_.push_back({DELETE, k, -1, -1});
    alive_[k] = 0;
    if (in_trie_[k]) {
        node_tok_[trie_find(str_[k])] = -1;
        in_trie_[k] = 0;
        for (pos_t p : where_[k])
            if (tok_at_[p] == k) spans.emplace_back(p, pos_t(p + str_[k].size()));
    } else {
        --shadows_[shadow_of_[k]];
    }
    std::vector<pos_t>().swap(where_[k]);
    const tok_t z = tok_t(str_.size());
    str_.push_back(str_[a] + str_[b]);
    {
        const int32_t node = trie_find(str_.back());
        PBPE_CHECK(node < 0 || node_tok_[node] < 0, "refine: the new token already exists");
    }
    alive_.push_back(1);
    in_trie_.push_back(0);
    shadows_.push_back(0);
    shadow_of_.push_back(-1);
    count_.push_back(0);
    where_.emplace_back();
    ops_.push_back({MERGE, a, b, z});
    trie_insert(z);
    occurrences_of_string(str_[z], spans);
    return -reparse(spans, true);
}

// Undo the last apply(k, ...): the newest token goes, k comes back. The shortest parse is a
// function of the vocabulary, so the parse and all counts return to what they were.
void Refiner::revert(tok_t k) {
    const tok_t z = tok_t(str_.size()) - 1;
    std::vector<std::pair<pos_t, pos_t>> spans;
    for (pos_t p : where_[z])
        if (tok_at_[p] == z) spans.emplace_back(p, pos_t(p + str_[z].size()));
    node_tok_[trie_find(str_[z])] = -1;
    alive_[k] = 1;
    if (shadow_of_[k] >= 0) {
        ++shadows_[shadow_of_[k]];
    } else {
        trie_insert(k);
        occurrences_of_string(str_[k], spans);
    }
    reparse(spans, true);
    PBPE_CHECK(count_[z] == 0, "refine: revert left occurrences of the removed token");
    str_.pop_back();
    alive_.pop_back();
    in_trie_.pop_back();
    shadows_.pop_back();
    shadow_of_.pop_back();
    count_.pop_back();
    where_.pop_back();
    ops_.pop_back();
    ops_.pop_back();
}

int Refiner::live() const {
    int n = 0;
    for (uint8_t a : alive_) n += a;
    return n;
}

// Remove token k (DELETE op) and parse the segments that held it again; returns the growth.
int64_t Refiner::remove(tok_t k) {
    std::vector<std::pair<pos_t, pos_t>> spans;
    ops_.push_back({DELETE, k, -1, -1});
    alive_[k] = 0;
    if (in_trie_[k]) {
        node_tok_[trie_find(str_[k])] = -1;
        in_trie_[k] = 0;
        for (pos_t p : where_[k])
            if (tok_at_[p] == k) spans.emplace_back(p, pos_t(p + str_[k].size()));
    } else {
        --shadows_[shadow_of_[k]];
    }
    std::vector<pos_t>().swap(where_[k]);
    return reparse(spans, true);
}

void Refiner::prune(int target_live, int candidates, int threads) {
    if (!parsed_) {
        initial_parse(threads);
        stats_.length_before = length_;
    }
    int n_live = live();
    std::vector<std::pair<cnt_t, tok_t>> cand;
    while (n_live > target_live) {
        cand.clear();
        tok_t k = -1;
        cnt_t cost = std::numeric_limits<cnt_t>::max();
        for (tok_t t = kNumBytes; t < tok_t(str_.size()); ++t) {
            if (!alive_[t]) continue;
            if (!in_trie_[t]) {  // a duplicate of another token's bytes: free
                k = t;
                cost = 0;
                break;
            }
            if (shadows_[t] == 0) cand.emplace_back(count_[t], t);
        }
        if (k < 0) {
            if (cand.empty()) break;
            const size_t n_cand = std::min(cand.size(), size_t(std::max(1, candidates)));
            std::partial_sort(cand.begin(), cand.begin() + n_cand, cand.end());
            for (size_t i = 0; i < n_cand && cost > 0; ++i) {
                const cnt_t c = cand[i].first == 0 ? 0 : removal_cost(cand[i].second);
                if (c < cost) cost = c, k = cand[i].second;
            }
        }
        const int64_t grew = remove(k);
        PBPE_CHECK(grew == cost, "prune: removal cost differs from its dry run");
        ++stats_.pruned;
        stats_.prune_cost += grew;
        --n_live;
    }
    stats_.length_after = length_;
}

void Refiner::run(const RefineConfig& cfg) {
    min_pair_count_ = cfg.min_pair_count;
    space_prefix_ = cfg.space_prefix;
    std::fill(ban_start_, ban_start_ + 256, 0);
    std::fill(ban_end_, ban_end_ + 256, 0);
    for (unsigned char ch : cfg.ban_start) ban_start_[ch] = 1;
    for (unsigned char ch : cfg.ban_end) ban_end_[ch] = 1;
    if (!parsed_) {
        initial_parse(cfg.threads);
        stats_.length_before = length_;
    }
    std::vector<std::pair<cnt_t, tok_t>> cand;
    std::vector<uint8_t> tabu;  // tokens whose trial replace failed since the last success
    int fails = 0;
    auto accepted = [&] { return stats_.replaces + stats_.trial_replaces; };
    while (cfg.max_replaces < 0 || accepted() < cfg.max_replaces) {
        // The cheapest removal among the least used tokens.
        tabu.resize(str_.size(), 0);
        cand.clear();
        for (tok_t t = kNumBytes; t < tok_t(str_.size()); ++t)
            if (alive_[t] && shadows_[t] == 0 && !tabu[t]) cand.emplace_back(count_[t], t);
        if (cand.empty()) break;
        const size_t n_cand = std::min(cand.size(), size_t(std::max(1, cfg.candidates)));
        std::partial_sort(cand.begin(), cand.begin() + n_cand, cand.end());
        cnt_t cost = std::numeric_limits<cnt_t>::max();
        tok_t k = -1;
        for (size_t i = 0; i < n_cand; ++i) {
            const auto [cnt, t] = cand[i];
            const cnt_t c = cnt == 0 ? 0 : cfg.exact_removal ? removal_cost(t) : cnt * (cover(t) - 1);
            if (c < cost) {
                cost = c;
                k = t;
            }
        }
        tok_t a, b;
        cnt_t c;
        if (cfg.exact_add > 0) {
            // Exact gain of the most frequent pairs (cached: it changes slowly); take the best.
            std::vector<std::array<int64_t, 3>> top;
            top_pairs(k, cfg.exact_add, top);
            if (top.empty()) break;
            c = -1;
            for (const auto& t : top) {
                const uint64_t key = pair_key(tok_t(t[0]), tok_t(t[1]));
                auto& [g, stamp, cnt] = add_cache_[key];
                if (stamp == 0 || accepted() + 1 - stamp >= 16 || cnt != t[2]) {
                    g = add_gain(tok_t(t[0]), tok_t(t[1]));
                    stamp = accepted() + 1;
                    cnt = t[2];
                    ++stats_.add_evals;
                }
                if (g > c) c = g, a = tok_t(t[0]), b = tok_t(t[1]);
            }
        } else if (!best_pair(k, a, b, c)) {
            break;
        }
        const cnt_t bound = c - cost;
        if (bound >= cfg.min_gain) {
            // Guaranteed with the cover bound. With the exact removal cost it can fall short in
            // rare cases (removing k may break up some of the (a, b) adjacencies): then undo.
            const int64_t before = length_;
            const int64_t gain = apply(k, a, b);
            PBPE_CHECK(cfg.exact_removal || cfg.exact_add > 0 || gain >= bound,
                       "refine: a replace gained less than its bound");
            if (gain >= cfg.min_gain) {
                ++stats_.replaces;
                stats_.bound_gain += bound;
                std::fill(tabu.begin(), tabu.end(), 0);
                fails = 0;
            } else {
                revert(k);
                PBPE_CHECK(length_ == before, "refine: revert did not restore the parse");
                tabu[k] = 1;
                ++stats_.shortfalls;
            }
            continue;
        }
        // Not guaranteed: try it, keep it only if the parse really gets shorter.
        if (fails >= cfg.trials) break;
        const int64_t before = length_;
        const int64_t gain = apply(k, a, b);
        if (gain >= cfg.min_gain) {
            ++stats_.trial_replaces;
            stats_.trial_gain += gain;
            std::fill(tabu.begin(), tabu.end(), 0);
            fails = 0;
        } else {
            revert(k);
            PBPE_CHECK(length_ == before, "refine: revert did not restore the parse");
            tabu[k] = 1;
            ++fails;
            ++stats_.trial_fails;
        }
    }
    stats_.length_after = length_;
}

bool Refiner::verify() const {
    Refiner fresh(std::vector<std::string>(), {});
    fresh.text_ = text_;
    fresh.hist_ = hist_;
    fresh.doc_start_ = doc_start_;
    fresh.str_ = str_;
    fresh.alive_ = alive_;
    fresh.in_trie_.assign(str_.size(), 0);
    fresh.count_.assign(str_.size(), 0);
    fresh.where_.resize(str_.size());
    fresh.root_.fill(-1);
    fresh.node_tok_.assign(1, -1);
    fresh.edge_.clear();
    fresh.min_pair_count_ = min_pair_count_;
    for (tok_t t = 0; t < tok_t(str_.size()); ++t)
        if (in_trie_[t]) fresh.trie_insert(t);
    fresh.initial_parse(1);
    if (fresh.tok_at_ != tok_at_ || fresh.length_ != length_ || fresh.count_ != count_) return false;
    if (fresh.pairs_.size() != pairs_.size()) return false;
    for (const auto& [key, c] : pairs_) {
        const auto it = fresh.pairs_.find(key);
        if (it == fresh.pairs_.end() || it->second != c) return false;
    }
    for (size_t p = 0; p < cut_.size(); ++p)
        if (cut_[p] && !fresh.cut_[p]) return false;  // a cut we rely on must be a true cut
    return true;
}

}  // namespace pbpe
