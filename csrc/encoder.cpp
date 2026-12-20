#include "encoder.h"

#include <string_view>
#include <unordered_map>

#include "pretokenize.h"

#include <algorithm>
#include <limits>
#include <queue>
#include <thread>

namespace pbpe {

Encoder::Encoder(const std::vector<Op>& ops) : ops_(ops) {
    for (const Op& op : ops) has_gaps_ |= op.kind == GAP;
    PBPE_CHECK(ops.size() < size_t(kNever), "too many ops");
    std::vector<uint8_t> alive;
    for (int t = 0; t < kNumBytes; ++t) {
        rule_.push_back({-1, -1});
        del_rank_.push_back(kNever);
        blen_.push_back(1);
        arity_.push_back(0);
        is_gap_.push_back(0);
        alive.push_back(1);
    }
    auto live = [&](tok_t t) { return t >= 0 && t < tok_t(rule_.size()) && alive[t]; };
    for (size_t r = 0; r < ops.size(); ++r) {
        const Op& op = ops[r];
        if (op.kind == MERGE || op.kind == GAP) {
            const bool gap = op.kind == GAP;
            PBPE_CHECK(live(op.a) && live(op.b), "op log: merge of a dead token at op " + std::to_string(r));
            PBPE_CHECK(op.z == tok_t(rule_.size()), "op log: merge ids must be consecutive at op " + std::to_string(r));
            const int ar = gap ? 1 : arity_[op.a] + arity_[op.b];
            PBPE_CHECK(gap ? (arity_[op.a] == 0 && arity_[op.b] == 0) : ar <= 1,
                       "op log: template arity > 1 at op " + std::to_string(r));
            rule_.push_back({op.a, op.b});
            del_rank_.push_back(kNever);
            blen_.push_back(blen_[op.a] + blen_[op.b]);
            arity_.push_back(uint8_t(ar));
            is_gap_.push_back(gap);
            alive.push_back(1);
            merge_ranks_[gap ? gap_key(op.a, op.b) : pair_key(op.a, op.b)].push_back(int32_t(r));
        } else if (op.kind == DELETE) {
            PBPE_CHECK(op.a >= kNumBytes && live(op.a), "op log: bad delete at op " + std::to_string(r));
            del_rank_[op.a] = int32_t(r);
            alive[op.a] = 0;
        } else {
            PBPE_CHECK(false, "op log: unknown op kind");
        }
    }
    expansion_.resize(rule_.size());
    for (size_t t = kNumBytes; t < rule_.size(); ++t)
        if (del_rank_[t] != kNever) expand_at(tok_t(t), del_rank_[t], expansion_[t]);

    // External ids: bytes first, then surviving tokens in creation order.
    int_to_ext_.assign(rule_.size(), -1);
    for (size_t t = 0; t < rule_.size(); ++t) {
        if (!alive[t]) continue;
        int_to_ext_[t] = int32_t(ext_to_int_.size());
        ext_to_int_.push_back(tok_t(t));
    }
    // Token strings, built bottom-up. For templates: bytes = prefix + suffix, and the prefix.
    std::vector<std::string> bytes(rule_.size()), pre(rule_.size());
    for (size_t t = 0; t < rule_.size(); ++t) {
        if (t < size_t(kNumBytes)) {
            bytes[t] = std::string(1, char(t));
            continue;
        }
        const tok_t a = rule_[t][0], b = rule_[t][1];
        bytes[t] = bytes[a] + bytes[b];
        if (arity_[a] == 1)
            pre[t] = pre[a];
        else if (arity_[b] == 1)
            pre[t] = bytes[a] + pre[b];
        else if (arity_[t] == 1)  // gap token: the hole sits between a and b
            pre[t] = bytes[a];
    }
    for (tok_t t : ext_to_int_) {
        vocab_.push_back(bytes[t]);
        prefix_.push_back(pre[t]);
        ext_arity_.push_back(arity_[t]);
    }
    if (!has_gaps_) build_trie();
}

// What t consists of at time `time`: its rule, with parts deleted before `time` expanded.
// A gap token's hole appears as kHole between its two parts.
void Encoder::expand_at(tok_t t, int32_t time, std::vector<tok_t>& out) const {
    for (int i = 0; i < 2; ++i) {
        if (i == 1 && is_gap_[t]) out.push_back(kHole);
        const tok_t c = rule_[t][i];
        if (c < kNumBytes || del_rank_[c] >= time)
            out.push_back(c);
        else
            expand_at(c, time, out);
    }
}

std::vector<tok_t> Encoder::encode_internal(const std::string& text) const {
    const size_t n = text.size();
    if (n == 0) return {};
    PBPE_CHECK(n < (size_t(1) << 32), "input must be < 4 GiB");

    std::vector<tok_t> sym(n);
    std::vector<slot_t> prv(n), nxt(n), child(n, -1), parent(n, -1);
    std::vector<uint32_t> off(n);
    for (size_t i = 0; i < n; ++i) {
        sym[i] = tok_t(static_cast<unsigned char>(text[i]));
        prv[i] = slot_t(i) - 1;
        nxt[i] = i + 1 < n ? slot_t(i + 1) : -1;
        off[i] = uint32_t(i);
    }

    using Ev = std::pair<uint64_t, slot_t>;  // ((rank << 32) | offset, slot)
    std::priority_queue<Ev, std::vector<Ev>, std::greater<Ev>> heap;
    auto push_merge = [&](slot_t p, int32_t t) {
        const slot_t q = nxt[p];
        if (q < 0) return;
        auto it = merge_ranks_.find(pair_key(sym[p], sym[q]));
        if (it == merge_ranks_.end()) return;
        const auto& rs = it->second;
        auto r = std::upper_bound(rs.begin(), rs.end(), t);
        if (r == rs.end()) return;
        heap.push({(uint64_t(*r) << 32) | off[p], p});
    };
    auto push_gap = [&](slot_t p, int32_t t) {
        if (p < 0 || nxt[p] < 0 || nxt[nxt[p]] < 0) return;
        auto it = merge_ranks_.find(gap_key(sym[p], sym[nxt[nxt[p]]]));
        if (it == merge_ranks_.end()) return;
        // lower_bound: a gap op also applies to occurrences created while it runs (rank == t);
        // rank t can only be this skip-pair's own op.
        const auto& rs = it->second;
        auto r = std::lower_bound(rs.begin(), rs.end(), t);
        if (r == rs.end()) return;
        heap.push({(uint64_t(*r) << 32) | off[p], p});
    };
    // Candidates that change when the unit at p changes: pairs at prev(p), p; skip-pairs at
    // prev(prev(p)), prev(p), p.
    auto push_around = [&](slot_t p, int32_t t) {
        const slot_t l = prv[p];
        if (l >= 0) push_merge(l, t);
        push_merge(p, t);
        if (has_gaps_) {
            if (l >= 0) push_gap(prv[l], t);
            push_gap(l, t);
            push_gap(p, t);
        }
    };
    auto push_delete = [&](slot_t p) {
        const int32_t d = del_rank_[sym[p]];
        if (d != kNever) heap.push({(uint64_t(d) << 32) | off[p], p});
    };

    auto unit_bytes = [&](slot_t x) {
        uint32_t b = 0;
        for (; x >= 0; x = child[x]) b += blen_[sym[x]];
        return b;
    };
    // Replace the top-level unit p by the items ex (tokens, or kHole where p's hole content
    // re-enters the list; without kHole the content moves to the template among ex).
    auto expand_unit = [&](slot_t p, const std::vector<tok_t>& ex, int32_t r) {
        const slot_t c = child[p], L = prv[p], R = nxt[p];
        uint32_t o = off[p];
        slot_t last = -1;
        for (size_t i = 0; i < ex.size(); ++i) {
            const tok_t t = ex[i];
            slot_t s;
            if (t == kHole) {
                s = c;
                parent[c] = -1;
                o += unit_bytes(c);
            } else {
                s = p;
                if (i > 0) {
                    s = slot_t(sym.size());
                    sym.push_back(-1);
                    prv.push_back(-1);
                    nxt.push_back(-1);
                    off.push_back(0);
                    child.push_back(-1);
                    parent.push_back(-1);
                }
                sym[s] = t;
                off[s] = o;
                o += blen_[t];
                child[s] = (c >= 0 && arity_[t] == 1) ? c : -1;
                if (child[s] >= 0) {
                    parent[c] = s;
                    o += unit_bytes(c);  // the next item starts after the hole content
                }
            }
            if (i > 0) {
                nxt[last] = s;
                prv[s] = last;
            }
            last = s;
        }
        prv[p] = L;  // ex[0] is always a token, placed at p
        nxt[last] = R;
        if (R >= 0) prv[R] = last;
        for (slot_t x = p;; x = nxt[x]) {
            if (x != c) push_delete(x);
            if (x == last) break;
        }
        slot_t x = p;
        for (int k = 0; k < 2 && prv[x] >= 0; ++k) x = prv[x];
        for (;; x = nxt[x]) {
            push_merge(x, r);
            if (has_gaps_) push_gap(x, r);
            if (x == last) break;
        }
    };

    for (size_t i = 0; i + 1 < n; ++i) push_merge(slot_t(i), -1);
    if (has_gaps_)
        for (size_t i = 0; i + 2 < n; ++i) push_gap(slot_t(i), -1);

    while (!heap.empty()) {
        const auto [key, p] = heap.top();
        heap.pop();
        const int32_t r = int32_t(key >> 32);
        const Op& op = ops_[r];
        if (sym[p] != op.a) continue;
        if (op.kind == MERGE) {
            const slot_t q = nxt[p];
            if (q < 0 || sym[q] != op.b) continue;
            sym[p] = op.z;
            if (child[p] < 0) child[p] = child[q];
            if (child[p] >= 0) parent[child[p]] = p;
            nxt[p] = nxt[q];
            if (nxt[q] >= 0) prv[nxt[q]] = p;
            sym[q] = -1;
            push_around(p, r);
            push_delete(p);
        } else if (op.kind == GAP) {
            const slot_t q = nxt[p];
            if (q < 0) continue;
            const slot_t s = nxt[q];
            if (s < 0 || sym[s] != op.b) continue;
            sym[p] = op.z;
            child[p] = q;
            parent[q] = p;
            nxt[p] = nxt[s];
            if (nxt[s] >= 0) prv[nxt[s]] = p;
            prv[q] = nxt[q] = -1;
            sym[s] = -1;
            push_around(p, r);
            push_delete(p);
        } else {
            // On unseen input the occurrence may sit in a hole: unfold the enclosing templates,
            // outermost first, until it is top-level. Training text never needs this.
            std::vector<tok_t> scratch;
            while (parent[p] >= 0) {
                slot_t root = p;
                while (parent[root] >= 0) root = parent[root];
                scratch.clear();
                expand_at(sym[root], r, scratch);
                expand_unit(root, scratch, r);
            }
            expand_unit(p, expansion_[op.a], r);
        }
    }

    std::vector<tok_t> out;
    for (slot_t x = 0; x >= 0; x = nxt[x])
        for (slot_t c = x; c >= 0; c = child[c]) out.push_back(sym[c]);  // prefix order
    return out;
}

std::vector<int32_t> Encoder::encode(const std::string& text) const {
    std::vector<tok_t> ids = encode_internal(text);
    for (auto& t : ids) {
        t = int_to_ext_[t];
        PBPE_CHECK(t >= 0, "encoder produced a deleted token (internal error)");
    }
    return ids;
}

std::vector<int32_t> Encoder::encode_pretokenized(const std::string& text) const {
    std::vector<std::pair<size_t, size_t>> pieces;
    gpt2_split(text, pieces);
    std::unordered_map<std::string_view, std::pair<size_t, size_t>> cache;  // piece -> (start, len) in out
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 1);
    for (const auto& [o, l] : pieces) {
        const std::string_view piece(text.data() + o, l);
        auto it = cache.find(piece);
        if (it != cache.end()) {
            const auto [st, ln] = it->second;
            for (size_t k = 0; k < ln; ++k) {
                const int32_t v = out[st + k];  // copy first: push_back may reallocate
                out.push_back(v);
            }
            continue;
        }
        const std::vector<int32_t> ids = encode(std::string(piece));
        cache.emplace(piece, std::make_pair(out.size(), ids.size()));
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

template <class F>
static std::vector<std::vector<int32_t>> parallel_map(const std::vector<std::string>& texts, int threads, F f) {
    std::vector<std::vector<int32_t>> out(texts.size());
    if (threads <= 0) threads = default_threads();
    threads = std::max(1, std::min<int>(threads, int(texts.size())));
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(threads);
    for (int w = 0; w < threads; ++w) {
        pool.emplace_back([&, w] {
            try {
                for (size_t i = w; i < texts.size(); i += threads) out[i] = f(texts[i]);
            } catch (...) {
                errors[w] = std::current_exception();
            }
        });
    }
    for (auto& t : pool) t.join();
    for (auto& e : errors)
        if (e) std::rethrow_exception(e);
    return out;
}

// Prefix order: a template opens a hole (its suffix is pending) that the next unit fills; a plain
// token completes the current unit and thereby closes all pending holes of the chain.
std::vector<std::vector<int32_t>> Encoder::encode_batch(const std::vector<std::string>& texts, int threads) const {
    return parallel_map(texts, threads, [this](const std::string& t) { return encode(t); });
}

std::vector<std::vector<int32_t>> Encoder::encode_batch_pretokenized(const std::vector<std::string>& texts,
                                                                     int threads) const {
    return parallel_map(texts, threads, [this](const std::string& t) { return encode_pretokenized(t); });
}

void Encoder::build_trie() {
    trie_root_.fill(-1);
    trie_token_.assign(1, -1);
    for (int32_t id = 0; id < int32_t(vocab_.size()); ++id) {
        const std::string& s = vocab_[id];
        if (s.empty()) continue;
        int32_t node = trie_root_[uint8_t(s[0])];
        if (node < 0) {
            node = trie_root_[uint8_t(s[0])] = int32_t(trie_token_.size());
            trie_token_.push_back(-1);
        }
        for (size_t i = 1; i < s.size(); ++i) {
            const uint64_t key = (uint64_t(uint32_t(node)) << 8) | uint8_t(s[i]);
            auto [it, fresh] = trie_edge_.emplace(key, int32_t(trie_token_.size()));
            if (fresh) trie_token_.push_back(-1);
            node = it->second;
        }
        if (trie_token_[node] < 0) trie_token_[node] = id;  // equal byte strings: the lowest id
    }
}

std::vector<int32_t> Encoder::encode_shortest(const std::string& text) const {
    PBPE_CHECK(!has_gaps_, "encode_shortest: not available for vocabularies with gap tokens");
    const size_t n = text.size();
    // best[i]: fewest tokens covering text[0, i); from[i]: the last token of such a cover.
    std::vector<int32_t> best(n + 1, std::numeric_limits<int32_t>::max());
    std::vector<int32_t> from(n + 1, -1);
    best[0] = 0;
    for (size_t i = 0; i < n; ++i) {
        const int32_t bi = best[i] + 1;  // every byte is a token, so best[i] is finite
        int32_t node = trie_root_[uint8_t(text[i])];
        size_t j = i + 1;
        while (node >= 0) {
            const int32_t tok = trie_token_[node];
            if (tok >= 0 && bi < best[j]) {
                best[j] = bi;
                from[j] = tok;
            }
            if (j == n) break;
            const auto it = trie_edge_.find((uint64_t(uint32_t(node)) << 8) | uint8_t(text[j]));
            if (it == trie_edge_.end()) break;
            node = it->second;
            ++j;
        }
    }
    std::vector<int32_t> out(n ? best[n] : 0);
    size_t k = out.size();
    for (size_t i = n; i > 0; i -= vocab_[from[i]].size()) out[--k] = from[i];
    return out;
}

std::vector<std::vector<int32_t>> Encoder::encode_batch_shortest(const std::vector<std::string>& texts,
                                                                 int threads) const {
    PBPE_CHECK(!has_gaps_, "encode_shortest: not available for vocabularies with gap tokens");
    return parallel_map(texts, threads, [this](const std::string& t) { return encode_shortest(t); });
}

std::string Encoder::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    std::vector<int32_t> open;
    auto close_all = [&] {
        while (!open.empty()) {
            const int32_t t = open.back();
            open.pop_back();
            out.append(vocab_[t], prefix_[t].size(), std::string::npos);
        }
    };
    for (int32_t id : ids) {
        PBPE_CHECK(id >= 0 && id < int32_t(vocab_.size()), "token id out of range: " + std::to_string(id));
        if (ext_arity_[id]) {
            out += prefix_[id];
            open.push_back(id);
        } else {
            out += vocab_[id];
            close_all();
        }
    }
    close_all();  // tolerate a truncated sequence
    return out;
}

}  // namespace pbpe
