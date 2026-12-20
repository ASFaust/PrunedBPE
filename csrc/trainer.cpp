#include "trainer.h"

#include <algorithm>
#include <limits>
#include <unordered_set>

namespace pbpe {

// ---------------------------------------------------------------------------------------
// construction
// ---------------------------------------------------------------------------------------

Trainer::Trainer(const std::vector<std::string>& docs, const std::vector<int64_t>& weights, bool gaps,
                 int space_prefix, const std::string& ban_start, const std::string& ban_end)
    : gaps_(gaps), space_prefix_(space_prefix) {
    for (unsigned char c : ban_start) ban_start_[c] = 1, edge_bans_ = true;
    for (unsigned char c : ban_end) ban_end_[c] = 1, edge_bans_ = true;
    PBPE_CHECK(weights.empty() || weights.size() == docs.size(), "weights must match docs");
    size_t total = 0;
    for (const auto& d : docs) {
        PBPE_CHECK(d.size() < (size_t(1) << 32), "a single document must be < 4 GiB");
        total += d.size();
    }
    PBPE_CHECK(total < size_t(std::numeric_limits<slot_t>::max()) / 2, "corpus too large (sample it)");

    sym_.reserve(total);
    prv_.reserve(total);
    nxt_.reserve(total);
    off_.reserve(total);
    wgt_.reserve(total);
    newmark_.reserve(total);
    child_.reserve(total);

    for (int t = 0; t < kNumBytes; ++t) {
        rule_.push_back({-1, -1});
        alive_.push_back(1);
        tcount_.push_back(0);
        blen_.push_back(1);
        ends_space_.push_back(t == ' ');
        all_space_.push_back(t == ' ');
        word_end_.push_back(is_word_byte(t));
        first_byte_.push_back(uint8_t(t));
        last_byte_.push_back(uint8_t(t));
        uniform_.push_back(1);
        arity_.push_back(0);
        is_gap_.push_back(0);
        hole_count_.push_back(0);
        flat_.emplace_back();
        livepar_.emplace_back();
        tokpos_.emplace_back();
        tokmark_.push_back(0);
        lheap_.emplace_back();
        rheap_.emplace_back();
        dirtytok_mark_.push_back(0);
    }

    for (size_t d = 0; d < docs.size(); ++d) {
        const std::string& s = docs[d];
        const int64_t w = weights.empty() ? 1 : weights[d];
        PBPE_CHECK(w > 0 && w <= std::numeric_limits<int32_t>::max(), "weights must be in [1, 2^31)");
        if (s.empty()) {
            heads_.push_back(-1);
            continue;
        }
        const slot_t base = slot_t(sym_.size());
        const slot_t n = slot_t(s.size());
        for (slot_t i = 0; i < n; ++i) {
            const tok_t b = tok_t(static_cast<unsigned char>(s[i]));
            sym_.push_back(b);
            prv_.push_back(i > 0 ? base + i - 1 : -1);
            nxt_.push_back(i + 1 < n ? base + i + 1 : -1);
            off_.push_back(uint32_t(i));
            wgt_.push_back(int32_t(w));
            newmark_.push_back(0);
            child_.push_back(-1);
            tcount_[b] += w;
        }
        total_len_ += w * n;
        heads_.push_back(base);
        contrib(base, base + n - 1, +1, /*push all*/ 2);
    }
    // Initial token counts were set directly; the dirty pairs from contrib still need flushing.
    flush();
}

tok_t Trainer::new_token(tok_t a, tok_t b, bool gap) {
    const tok_t z = tok_t(rule_.size());
    rule_.push_back({a, b});
    alive_.push_back(1);
    tcount_.push_back(0);
    blen_.push_back(blen_[a] + blen_[b]);
    ends_space_.push_back(ends_space_[b]);
    all_space_.push_back(!gap && all_space_[a] && all_space_[b]);
    word_end_.push_back(all_space_[b] ? word_end_[a] : word_end_[b]);
    first_byte_.push_back(first_byte_[a]);
    last_byte_.push_back(last_byte_[b]);
    uniform_.push_back(!gap && uniform_[a] && uniform_[b] && first_byte_[a] == first_byte_[b]);
    arity_.push_back(gap ? 1 : arity_[a] + arity_[b]);
    is_gap_.push_back(gap);
    hole_count_.push_back(0);
    if (gap) gap_tokens_.push_back(z);
    if (gap)
        flat_.push_back({a, kHole, b});
    else
        flat_.push_back({a, b});
    livepar_.emplace_back();
    tokpos_.emplace_back();
    tokmark_.push_back(0);
    lheap_.emplace_back();
    rheap_.emplace_back();
    dirtytok_mark_.push_back(0);
    if (a >= kNumBytes) livepar_[a].push_back(z);
    if (b >= kNumBytes && b != a) livepar_[b].push_back(z);
    ++live_;
    return z;
}

slot_t Trainer::alloc_slot() {
    PBPE_CHECK(sym_.size() < size_t(std::numeric_limits<slot_t>::max()), "slot space exhausted");
    sym_.push_back(-1);
    prv_.push_back(-1);
    nxt_.push_back(-1);
    off_.push_back(0);
    wgt_.push_back(0);
    newmark_.push_back(0);
    child_.push_back(-1);
    return slot_t(sym_.size() - 1);
}

// ---------------------------------------------------------------------------------------
// incremental counting
// ---------------------------------------------------------------------------------------

slot_t Trainer::run_start(slot_t x) const {
    while (prv_[x] >= 0 && sym_[prv_[x]] == sym_[x]) x = prv_[x];
    return x;
}

slot_t Trainer::run_end(slot_t x) const {
    while (nxt_[x] >= 0 && sym_[nxt_[x]] == sym_[x]) x = nxt_[x];
    return x;
}

void Trainer::add_pair(uint64_t key, cnt_t delta) {
    PairInfo& pi = pairs_[key];
    pi.count += delta;
    if (pi.mark != pair_epoch_) {
        pi.mark = pair_epoch_;
        dirty_pairs_.push_back(key);
    }
}

void Trainer::add_tok(tok_t t, cnt_t delta) {
    tcount_[t] += delta;
    if (dirtytok_mark_[t] != dirtytok_epoch_) {
        dirtytok_mark_[t] = dirtytok_epoch_;
        dirty_toks_.push_back(t);
    }
}

// Add (sign=+1) or remove (sign=-1) the pair (and skip-pair) contributions of the stretch
// s..e (inclusive, list order). Runs touching the edited segment must lie wholly inside, so
// they are counted whole; partial runs at the stretch ends are unaffected by the edit and
// cancel out between the -1 and +1 passes.
// push_mode: 0 = don't record positions, 1 = record candidates touching a slot created in
// the current edit, 2 = record all.
void Trainer::contrib(slot_t s, slot_t e, int sign, int push_mode) {
    const cnt_t w = cnt_t(wgt_[s]) * sign;
    auto is_new = [&](slot_t x) { return newmark_[x] == edit_epoch_; };
    auto want = [&](slot_t x, slot_t y) { return push_mode == 2 || (push_mode == 1 && (is_new(x) || is_new(y))); };
    slot_t x = s;
    for (;;) {
        const tok_t a = sym_[x];
        const bool run_ok = pair_ok(a, a);
        cnt_t run = 1;
        while (x != e && sym_[nxt_[x]] == a) {
            const slot_t y = nxt_[x];
            if (run_ok && want(x, y)) pairs_[pair_key(a, a)].pos.push_back(x);
            x = y;
            ++run;
        }
        if (run >= 2 && run_ok) add_pair(pair_key(a, a), w * (run / 2));
        if (x == e) break;
        const slot_t y = nxt_[x];
        if (pair_ok(a, sym_[y])) {
            const uint64_t key = pair_key(a, sym_[y]);
            add_pair(key, w);
            if (want(x, y)) pairs_[key].pos.push_back(x);
        }
        x = y;
    }
    if (!gaps_) return;
    for (x = s; x != e && nxt_[x] != e; x = nxt_[x]) {
        const slot_t y = nxt_[x], z = nxt_[y];
        if (!gap_ok(sym_[x], sym_[z])) continue;
        const uint64_t key = gap_key(sym_[x], sym_[z]);
        add_pair(key, w);
        if (push_mode == 2 || (push_mode == 1 && (is_new(x) || is_new(y) || is_new(z))))
            pairs_[key].pos.push_back(x);
    }
}

// The stretch whose contributions can change when first..last is rewritten: the runs around
// it, and (with gaps) at least two units on each side, for skip-pairs.
void Trainer::stretch(slot_t first, slot_t last, slot_t& s, slot_t& e) const {
    const slot_t L = prv_[first], R = nxt_[last];
    s = first;
    if (L >= 0) {
        s = run_start(L);
        if (gaps_ && s == L && prv_[L] >= 0) s = prv_[L];
    }
    e = last;
    if (R >= 0) {
        e = run_end(R);
        if (gaps_ && e == R && nxt_[R] >= 0) e = nxt_[R];
    }
}

uint32_t Trainer::unit_bytes(slot_t x) const {
    uint32_t n = 0;
    for (; x >= 0; x = child_[x]) n += blen_[sym_[x]];
    return n;
}

// Replace the segment first..last (inclusive, list order) by the n items ns. An item is a token,
// or kHole: there the unit `hole` (the content of a removed template) re-enters the list,
// unfrozen. Without a kHole item, `hole` moves into the hole of the one template among ns.
void Trainer::replace(slot_t first, slot_t last, const tok_t* ns, int n, slot_t hole) {
    PBPE_CHECK(n > 0 && ns[0] != kHole, "replace: bad item list (internal error)");
    const slot_t L = prv_[first], R = nxt_[last];
    const int32_t w = wgt_[first];
    slot_t s, e;
    stretch(first, last, s, e);
    contrib(s, e, -1, 0);

    auto& old = scratch_old_;
    old.clear();
    for (slot_t x = first;; x = nxt_[x]) {
        old.push_back(x);
        add_tok(sym_[x], -w);
        if (x == last) break;
    }

    ++edit_epoch_;
    auto& nw = scratch_new_;
    nw.clear();
    uint32_t o = off_[first];
    size_t used = 0;
    cnt_t ntok = 0;
    for (int i = 0; i < n; ++i) {
        const tok_t t = ns[i];
        if (t == kHole) {
            PBPE_CHECK(hole >= 0 && off_[hole] == o, "replace: hole content out of place (internal error)");
            o += unit_bytes(hole);
            hole_count_[sym_[hole]] -= w;
            add_tok(sym_[hole], 0);  // it may have become deletable
            newmark_[hole] = edit_epoch_;
            nw.push_back(hole);
            continue;
        }
        const slot_t sl = used < old.size() ? old[used++] : alloc_slot();
        sym_[sl] = t;
        off_[sl] = o;
        o += blen_[t];
        wgt_[sl] = w;
        newmark_[sl] = edit_epoch_;
        child_[sl] = (hole >= 0 && arity_[t] == 1) ? hole : -1;
        if (child_[sl] >= 0) o += unit_bytes(hole);  // the next item starts after the hole content
        add_tok(t, w);
        if (t >= kNumBytes) tokpos_[t].push_back(sl);
        nw.push_back(sl);
        ++ntok;
    }
    for (size_t i = used; i < old.size(); ++i) {
        sym_[old[i]] = -1;
        prv_[old[i]] = nxt_[old[i]] = -1;
        child_[old[i]] = -1;
    }
    prv_[nw[0]] = L;
    if (L >= 0) nxt_[L] = nw[0];
    for (int i = 0; i + 1 < n; ++i) {
        nxt_[nw[i]] = nw[i + 1];
        prv_[nw[i + 1]] = nw[i];
    }
    nxt_[nw[n - 1]] = R;
    if (R >= 0) prv_[R] = nw[n - 1];

    contrib(L >= 0 ? s : nw[0], R >= 0 ? e : nw[n - 1], +1, 1);
    total_len_ += cnt_t(w) * (ntok - cnt_t(old.size()));
}

void Trainer::flush() {
    auto mark = [&](tok_t t) {
        if (dirtytok_mark_[t] != dirtytok_epoch_) {
            dirtytok_mark_[t] = dirtytok_epoch_;
            dirty_toks_.push_back(t);
        }
    };
    for (uint64_t key : dirty_pairs_) {
        auto it = pairs_.find(key);
        if (it == pairs_.end()) continue;
        const cnt_t c = it->second.count;
        const tok_t a = key_first(key), b = key_second(key);
        mark(a);
        mark(b);
        PBPE_CHECK(c >= 0, "negative pair count (internal error)");
        if (c == 0) {
            pairs_.erase(it);
            continue;
        }
        if (is_gap_key(key)) {
            gheap_.push({c, key});
            continue;
        }
        pheap_.push({c, key});
        if (a >= kNumBytes) lheap_[a].push({c, key});
        if (b >= kNumBytes) rheap_[b].push({c, key});
    }
    dirty_pairs_.clear();
    ++pair_epoch_;

    for (tok_t t : dirty_toks_) {
        if (t < kNumBytes || !alive_[t]) continue;
        cost_heap_.push({deletion_cost(t), t});
        cnt_t net;
        uint64_t key;
        if (best_extension(t, net, key)) inv_heap_.push({net, t});
    }
    dirty_toks_.clear();
    ++dirtytok_epoch_;
}

cnt_t Trainer::count_of(uint64_t key) const {
    auto it = pairs_.find(key);
    return it == pairs_.end() ? 0 : it->second.count;
}

cnt_t Trainer::pair_count(tok_t a, tok_t b) const { return count_of(pair_key(a, b)); }
cnt_t Trainer::gap_count(tok_t a, tok_t b) const { return count_of(gap_key(a, b)); }

// Lazy max-heap: every pair has an entry >= its current count (we push on every change),
// so the first entry that matches its current count is the true maximum.
bool Trainer::heap_top(std::priority_queue<HeapEntry>& h, uint64_t& key, cnt_t& c) {
    while (!h.empty()) {
        const auto [hc, k] = h.top();
        const cnt_t cur = count_of(k);
        if (cur == hc) {
            key = k;
            c = cur;
            return true;
        }
        h.pop();
        if (cur > 0 && cur < hc) h.push({cur, k});
    }
    return false;
}

// ---------------------------------------------------------------------------------------
// primitive ops
// ---------------------------------------------------------------------------------------

tok_t Trainer::merge(tok_t a, tok_t b) {
    PBPE_CHECK(is_alive(a) && is_alive(b), "merge of a dead token");
    const uint64_t key = pair_key(a, b);
    auto it = pairs_.find(key);
    PBPE_CHECK(it != pairs_.end() && it->second.count > 0, "merge of a pair that does not occur");
    PBPE_CHECK(pair_ok(a, b), "merge would create a token with two holes");
    const tok_t z = new_token(a, b, false);
    std::vector<slot_t> pos;
    pos.swap(it->second.pos);

    if (a != b) {
        for (slot_t p : pos) {
            if (sym_[p] != a) continue;
            const slot_t q = nxt_[p];
            if (q < 0 || sym_[q] != b) continue;
            const slot_t c = child_[p] >= 0 ? child_[p] : child_[q];  // at most one is a template
            replace(p, q, &z, 1);
            child_[p] = c;
        }
    } else {
        // Runs are rewritten whole, greedily from the left: a^L -> z^(L/2) [a].
        auto& toks = scratch_toks_;
        for (slot_t p : pos) {
            if (sym_[p] != a) continue;
            const slot_t q = nxt_[p];
            if (q < 0 || sym_[q] != a) continue;
            const slot_t rs = run_start(p), re = run_end(p);
            int len = 1;
            for (slot_t x = rs; x != re; x = nxt_[x]) ++len;
            toks.assign(len / 2, z);
            if (len % 2) toks.push_back(a);
            replace(rs, re, toks.data(), int(toks.size()));
        }
    }
    PBPE_CHECK(count_of(key) == 0, "pair survived its merge (internal error)");
    flush();
    record({MERGE, a, b, z});
    return z;
}

// Gap merge: every a x b (three consecutive units) becomes the unit z(x), repeatedly, always at
// the leftmost occurrence, until none is left. Occurrences created by the op itself are
// included, so nested brackets collapse completely: ((x)) -> z(z(x)). Overlapping occurrences
// (a a b b) resolve left to right. The encoder uses the same worklist order.
tok_t Trainer::gap_merge(tok_t a, tok_t b) {
    PBPE_CHECK(gaps_, "gap merges need a Trainer constructed with gaps=True");
    PBPE_CHECK(is_alive(a) && is_alive(b), "gap merge of a dead token");
    PBPE_CHECK(gap_ok(a, b), "gap merge of a template");
    const uint64_t key = gap_key(a, b);
    auto it = pairs_.find(key);
    PBPE_CHECK(it != pairs_.end() && it->second.count > 0, "gap merge of a skip-pair that does not occur");
    const tok_t z = new_token(a, b, true);
    // (document offset, slot): documents are independent, so ordering them by offset alone is fine
    using Item = std::pair<uint32_t, slot_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> work;
    auto take_new = [&] {
        auto f = pairs_.find(key);
        if (f == pairs_.end()) return;
        for (slot_t p : f->second.pos) work.push({off_[p], p});
        f->second.pos.clear();
    };
    take_new();
    while (!work.empty()) {
        const slot_t p = work.top().second;
        work.pop();
        if (sym_[p] != a) continue;
        const slot_t q = nxt_[p];
        if (q < 0) continue;
        const slot_t r = nxt_[q];
        if (r < 0 || sym_[r] != b) continue;
        gap_replace(p, z);
        take_new();
    }
    PBPE_CHECK(count_of(key) == 0, "skip-pair survived its gap merge (internal error)");
    flush();
    record({GAP, a, b, z});
    return z;
}

// p, q = next(p), r = next(q)  ->  z at p with q in its hole; r is freed.
void Trainer::gap_replace(slot_t p, tok_t z) {
    const slot_t q = nxt_[p], r = nxt_[q];
    const slot_t L = prv_[p], R = nxt_[r];
    const int32_t w = wgt_[p];
    slot_t s, e;
    stretch(p, r, s, e);
    contrib(s, e, -1, 0);

    add_tok(sym_[p], -w);
    add_tok(sym_[r], -w);
    add_tok(z, w);
    total_len_ -= w;
    ++edit_epoch_;
    sym_[p] = z;
    newmark_[p] = edit_epoch_;
    child_[p] = q;
    tokpos_[z].push_back(p);
    hole_count_[sym_[q]] += w;
    add_tok(sym_[q], 0);  // no longer deletable
    prv_[q] = nxt_[q] = -1;
    sym_[r] = -1;
    prv_[r] = nxt_[r] = -1;
    child_[r] = -1;
    nxt_[p] = R;
    if (R >= 0) prv_[R] = p;

    contrib(L >= 0 ? s : p, R >= 0 ? e : p, +1, 1);
}

void Trainer::remove_token(tok_t k) {
    PBPE_CHECK(k >= kNumBytes && is_alive(k), "can only remove live non-byte tokens");
    PBPE_CHECK(hole_count_[k] == 0, "cannot remove a token that sits in a hole");
    const std::vector<tok_t> fk = flat_[k];
    std::vector<slot_t> pos;
    pos.swap(tokpos_[k]);
    for (slot_t p : pos)
        if (sym_[p] == k) replace(p, p, fk.data(), int(fk.size()), child_[p]);
    PBPE_CHECK(tcount_[k] == 0, "token survived its removal (internal error)");

    alive_[k] = 0;
    --live_;
    ++tok_epoch_;
    std::vector<tok_t> parents;
    parents.swap(livepar_[k]);
    std::vector<tok_t> nf;
    for (tok_t u : parents) {
        if (!alive_[u] || tokmark_[u] == tok_epoch_) continue;
        tokmark_[u] = tok_epoch_;
        nf.clear();
        for (tok_t t : flat_[u]) {
            if (t == k)
                nf.insert(nf.end(), fk.begin(), fk.end());
            else
                nf.push_back(t);
        }
        flat_[u] = nf;
        for (tok_t t : fk)
            if (t >= kNumBytes) livepar_[t].push_back(u);
        add_tok(u, 0);  // its deletion cost changed
    }
    flat_[k].clear();
    flush();
    record({DELETE, k, -1, -1});
}

void Trainer::record(const Op& op) {
    ops_.push_back(op);
    steps_.push_back({total_len_, live_});
}

// ---------------------------------------------------------------------------------------
// recycling candidates
// ---------------------------------------------------------------------------------------

// Extra tokens produced by expanding every occurrence of k.
cnt_t Trainer::flat_tokens(tok_t k) const {
    cnt_t n = 0;
    for (tok_t t : flat_[k]) n += t != kHole;
    return n;
}

// Tokens sitting in a hole cannot be deleted during training (see docs): infinite cost.
cnt_t Trainer::deletion_cost(tok_t k) const {
    if (hole_count_[k] > 0) return std::numeric_limits<cnt_t>::max() / 4;
    return (flat_tokens(k) - 1) * tcount_[k];
}

// Length reduction of: merge pair `key` (count g) into a new token, then delete k.
// Occurrences of k swallowed by the merge are not expanded.
cnt_t Trainer::net_gain(tok_t k, uint64_t key, cnt_t g) const {
    if (hole_count_[k] > 0) return std::numeric_limits<cnt_t>::min() / 4;  // not deletable
    const cnt_t m = cnt_t(key_first(key) == k) + cnt_t(key_second(key) == k);
    const cnt_t l1 = flat_tokens(k) - 1;
    return g - l1 * (tcount_[k] - m * g);
}

// Best "extension" of k: merge k with its most frequent left or right neighbour and delete
// what is left of k. The top of each side heap dominates the rest of that side.
bool Trainer::best_extension(tok_t k, cnt_t& net, uint64_t& key) {
    bool found = false;
    if (hole_count_[k] > 0) return false;
    for (auto* h : {&lheap_[k], &rheap_[k]}) {
        uint64_t kk;
        cnt_t g;
        if (!heap_top(*h, kk, g) || g < min_pair_count_) continue;
        const cnt_t n = net_gain(k, kk, g);
        if (!found || n > net) {
            net = n;
            key = kk;
            found = true;
        }
    }
    return found;
}

// Up to two live tokens with the smallest deletion cost (lazy min-heap, validated).
bool Trainer::cheapest_tokens(tok_t out[2], int& n) {
    n = 0;
    std::pair<cnt_t, tok_t> taken[2];
    while (n < 2 && !cost_heap_.empty()) {
        const auto [c, k] = cost_heap_.top();
        cost_heap_.pop();
        if (!alive_[k]) continue;
        const cnt_t cur = deletion_cost(k);
        if (cur != c) {
            if (cur > c) cost_heap_.push({cur, k});
            continue;
        }
        if (n == 1 && out[0] == k) continue;  // duplicate entry
        taken[n] = {c, k};
        out[n++] = k;
    }
    for (int i = 0; i < n; ++i) cost_heap_.push(taken[i]);
    return n > 0;
}

bool Trainer::top_extension(tok_t& k, cnt_t& net, uint64_t& key) {
    while (!inv_heap_.empty()) {
        const auto [n0, t] = inv_heap_.top();
        if (!alive_[t]) {
            inv_heap_.pop();
            continue;
        }
        cnt_t n1;
        uint64_t kk;
        if (!best_extension(t, n1, kk)) {
            inv_heap_.pop();
            continue;
        }
        if (n1 == n0) {
            k = t;
            net = n1;
            key = kk;
            return true;
        }
        inv_heap_.pop();
        if (n1 < n0) inv_heap_.push({n1, t});
    }
    return false;
}

// ---------------------------------------------------------------------------------------
// freeze cost / unlock gain (gap tokens)
// ---------------------------------------------------------------------------------------

// Estimated count of the last merge that will still be made: the R-th largest pair count,
// R = free vocab slots (at least 1). Recomputed every 64 ops.
cnt_t Trainer::cut_count(const TrainConfig& cfg) {
    if (cut_stamp_ != size_t(-1) && ops_.size() - cut_stamp_ < 1024) return cut_count_;
    cut_stamp_ = ops_.size();
    const size_t R = size_t(std::max(1, cfg.vocab_size - live_));
    std::vector<cnt_t> cs;
    cs.reserve(pairs_.size());
    for (const auto& [k, info] : pairs_)
        if (!is_gap_key(k) && info.count >= cfg.min_pair_count) cs.push_back(info.count);
    if (cs.size() < R) {
        cut_count_ = cfg.min_pair_count;
    } else {
        std::nth_element(cs.begin(), cs.begin() + (R - 1), cs.end(), std::greater<cnt_t>());
        cut_count_ = std::max(cs[R - 1], cfg.min_pair_count);
    }
    return cut_count_;
}

// Would the pair (a, b) still be merged (count + extra >= cut)?
bool Trainer::blocks(tok_t a, tok_t b, cnt_t cut, cnt_t extra) const {
    return pair_ok(a, b) && count_of(pair_key(a, b)) + extra >= cut;
}

// Mean number of mergeable pairs a gap merge would freeze per occurrence (0..2), from a sample.
double Trainer::freeze_penalty(uint64_t key, cnt_t cut, int sample) {
    auto it = pairs_.find(key);
    if (it == pairs_.end() || it->second.pos.empty()) return 0.0;
    const auto& pos = it->second.pos;
    const tok_t a = key_first(key), b = key_second(key);
    const size_t n = pos.size(), start = size_t(sample_seed_++ % n);
    const size_t step = std::max<size_t>(1, n / size_t(4 * sample));
    int valid = 0, hits = 0;
    for (size_t i = 0, j = start; i < n && valid < sample; i += step, j = (j + step) % n) {
        const slot_t p = pos[j];
        if (sym_[p] != a) continue;
        const slot_t q = nxt_[p];
        if (q < 0 || nxt_[q] < 0 || sym_[nxt_[q]] != b) continue;
        ++valid;
        hits += blocks(a, sym_[q], cut, 0) + blocks(sym_[q], b, cut, 0);
    }
    return valid ? double(hits) / valid : 0.0;
}

// Estimated number of merges (tokens) unlocked by deleting gap token g: its occurrences release
// their hole content x, forming (l, x) and (x, r) with the parts around the hole. Those pairs get
// all released occurrences at once, so their counts are extrapolated from the sample.
double Trainer::unlock_gain(tok_t g, cnt_t cut, int sample) {
    const auto& fk = flat_[g];
    size_t h = 0;
    while (h < fk.size() && fk[h] != kHole) ++h;
    if (h == 0 || h + 1 >= fk.size()) return 0.0;
    const tok_t l = fk[h - 1], r = fk[h + 1];
    const auto& pos = tokpos_[g];
    const size_t n = pos.size();
    if (n == 0) return 0.0;
    const size_t start = size_t(sample_seed_++ % n);
    const size_t step = std::max<size_t>(1, n / size_t(4 * sample));
    std::vector<tok_t> xs;
    for (size_t i = 0, j = start; i < n && int(xs.size()) < sample; i += step, j = (j + step) % n) {
        const slot_t p = pos[j];
        if (sym_[p] == g && child_[p] >= 0) xs.push_back(sym_[child_[p]]);
    }
    if (xs.empty()) return 0.0;
    std::sort(xs.begin(), xs.end());
    const double scale = double(tcount_[g]) / double(xs.size());
    double gain = 0;
    for (size_t i = 0; i < xs.size();) {
        size_t j = i;
        while (j < xs.size() && xs[j] == xs[i]) ++j;
        const cnt_t share = cnt_t(double(j - i) * scale);  // released occurrences with this x
        gain += double(share) * (blocks(l, xs[i], cut, share) + blocks(xs[i], r, cut, share));
        i = j;
    }
    return gain;
}

// ---------------------------------------------------------------------------------------
// training loop
// ---------------------------------------------------------------------------------------

void Trainer::train(const TrainConfig& cfg, const std::function<void(const Op&, const StepInfo&)>& cb) {
    PBPE_CHECK(cfg.vocab_size >= kNumBytes, "vocab_size must be >= 256");
    PBPE_CHECK(cfg.min_pair_count >= 1, "min_pair_count must be >= 1");
    if (cfg.min_pair_count != min_pair_count_) {
        // Candidates were ranked under the old threshold: re-rank all live tokens.
        min_pair_count_ = cfg.min_pair_count;
        for (tok_t t = kNumBytes; t < num_tokens(); ++t)
            if (alive_[t]) add_tok(t, 0);
        flush();
    }
    auto emit = [&](size_t from) {
        if (!cb) return;
        for (size_t i = from; i < ops_.size(); ++i) cb(ops_[i], steps_[i]);
    };
    auto involves = [](uint64_t P, tok_t k) { return key_first(P) == k || key_second(P) == k; };

    for (;;) {
        if (cfg.max_ops >= 0 && int64_t(ops_.size()) >= cfg.max_ops) break;
        const bool full = live_ >= cfg.vocab_size;

        uint64_t p1 = 0, p2 = 0;
        cnt_t g1 = 0, g2 = 0;
        if (heap_top(pheap_, p1, g1)) {
            const HeapEntry top = pheap_.top();
            pheap_.pop();
            if (!heap_top(pheap_, p2, g2)) g2 = 0;
            pheap_.push(top);
        }

        // Value of an option = length reduction after spending one vocab slot (see docs).
        enum { NONE, NEW, RECYCLE } kind = NONE;
        cnt_t best_value = 0;
        uint64_t best_pair = 0;
        tok_t best_tok = -1;
        if (!full && g1 >= cfg.min_pair_count) {
            kind = NEW;
            best_value = g1;
            best_pair = p1;
        }
        if (gaps_ && !full && live_ >= cfg.gap_after) {
            // The raw count is an upper bound of a gap's value, so only the top few gap
            // candidates can win, and only if their raw count beats the best option so far.
            const int kTop = cfg.gap_freeze_weight > 0 ? 4 : 1;
            HeapEntry taken[4];
            int nt = 0;
            uint64_t gk;
            cnt_t gg;
            while (nt < kTop && heap_top(gheap_, gk, gg)) {
                taken[nt++] = gheap_.top();
                gheap_.pop();
                if (gg < cfg.min_pair_count) break;
                double v = double(gg) * cfg.gap_scale;
                if (kind != NONE && v <= double(best_value)) break;
                if (cfg.gap_freeze_weight > 0) {
                    auto& [pen, stamp] = freeze_cache_[gk];  // slowly changing: refresh every 32 ops
                    if (stamp == 0 || ops_.size() + 1 - stamp >= 32) {
                        pen = freeze_penalty(gk, cut_count(cfg), cfg.gap_sample);
                        stamp = ops_.size() + 1;
                    }
                    v -= cfg.gap_freeze_weight * double(gg) * pen;
                }
                if (v > double(kind == NONE ? 0 : best_value)) {
                    kind = NEW;
                    best_value = cnt_t(v);
                    best_pair = gk;
                }
            }
            for (int i = 0; i < nt; ++i) gheap_.push(taken[i]);
        }
        if (cfg.recycle && live_ > kNumBytes) {
            auto consider = [&](tok_t k, uint64_t P, cnt_t net) {
                // Every token, recycled or new, must cover at least min_pair_count occurrences.
                if (net < cfg.min_recycle_gain || count_of(P) < cfg.min_pair_count) return;
                const cnt_t other = full ? 0 : (P == p1 ? g2 : g1);
                const cnt_t v = net + other;
                if (kind == NONE || v > best_value) {
                    kind = RECYCLE;
                    best_value = v;
                    best_pair = P;
                    best_tok = k;
                }
            };
            tok_t ks[2];
            int nk = 0;
            cheapest_tokens(ks, nk);
            for (int i = 0; i < nk; ++i) {
                const tok_t k = ks[i];
                if (!involves(p1, k))
                    consider(k, p1, net_gain(k, p1, g1));
                else if (g2 > 0 && !involves(p2, k))
                    consider(k, p2, net_gain(k, p2, g2));
            }
            tok_t k;
            cnt_t net;
            uint64_t P;
            if (top_extension(k, net, P)) consider(k, P, net);
            // Gap templates: deleting one also unlocks the merges of the units it releases.
            if (gaps_ && cfg.gap_freeze_weight > 0 && !gap_tokens_.empty()) {
                const cnt_t cut = cut_count(cfg);
                size_t w = 0;
                for (tok_t t : gap_tokens_) {
                    if (!alive_[t]) continue;
                    gap_tokens_[w++] = t;
                    if (hole_count_[t] > 0) continue;
                    // Unlock gains change slowly: cached per template, refreshed every 32 ops.
                    auto& [gain, stamp] = unlock_cache_[t];
                    if (stamp == 0 || ops_.size() + 1 - stamp >= 32) {
                        gain = unlock_gain(t, cut, cfg.gap_sample);
                        stamp = ops_.size() + 1;  // +1: 0 means "never computed"
                    }
                    const double unlock = cfg.gap_freeze_weight * gain;
                    if (!involves(p1, t))
                        consider(t, p1, net_gain(t, p1, g1) + cnt_t(unlock));
                    else if (g2 > 0 && !involves(p2, t))
                        consider(t, p2, net_gain(t, p2, g2) + cnt_t(unlock));
                }
                gap_tokens_.resize(w);
            }
        }
        if (kind == NONE) break;

        const size_t first_new_op = ops_.size();
        const tok_t a = key_first(best_pair), b = key_second(best_pair);
        const cnt_t g = count_of(best_pair);
        if (kind == NEW && is_gap_key(best_pair)) {
            // Skip-pair counts include overlapping occurrences, and the op also applies to
            // occurrences it creates (nesting), so g only estimates the gain.
            const cnt_t before = total_len_;
            gap_merge(a, b);
            PBPE_CHECK(total_len_ < before, "gap merge did not shorten the encoding (internal error)");
        } else if (kind == NEW) {
            const cnt_t predicted = total_len_ - g;
            merge(a, b);
            PBPE_CHECK(total_len_ == predicted, "merge changed the length unexpectedly (internal error)");
        } else {
            const cnt_t predicted = total_len_ - net_gain(best_tok, best_pair, g);
            merge(a, b);
            remove_token(best_tok);
            PBPE_CHECK(total_len_ == predicted, "recycle changed the length unexpectedly (internal error)");
        }
        emit(first_new_op);
    }
}

// ---------------------------------------------------------------------------------------
// inspection
// ---------------------------------------------------------------------------------------

// For templates: the bytes around the hole, concatenated.
std::string Trainer::token_bytes(tok_t t) const {
    PBPE_CHECK(t >= 0 && t < num_tokens(), "token id out of range");
    if (t < kNumBytes) return std::string(1, char(t));
    return token_bytes(rule_[t][0]) + token_bytes(rule_[t][1]);
}

// A unit in prefix order: the token, then the unit in its hole (a chain, since arity <= 1).
void Trainer::serialize(slot_t x, std::vector<tok_t>& out) const {
    for (; x >= 0; x = child_[x]) out.push_back(sym_[x]);
}

std::vector<std::vector<tok_t>> Trainer::sequences() const {
    std::vector<std::vector<tok_t>> out;
    out.reserve(heads_.size());
    for (slot_t h : heads_) {
        out.emplace_back();
        for (slot_t x = h; x >= 0; x = nxt_[x]) serialize(x, out.back());
    }
    return out;
}

void Trainer::verify() const {
    std::unordered_map<uint64_t, cnt_t> pc;
    std::vector<cnt_t> tc(rule_.size(), 0), hc(rule_.size(), 0);
    cnt_t len = 0;
    std::unordered_set<uint64_t> need_pos;  // (candidate, slot) must be indexed
    auto slotkey = [](uint64_t a, slot_t s) { return a * 1000003ULL ^ uint64_t(uint32_t(s)); };

    for (slot_t h : heads_) {
        if (h < 0) continue;
        PBPE_CHECK(prv_[h] < 0, "verify: head has a predecessor");
        const cnt_t w = wgt_[h];
        std::vector<slot_t> units;
        uint32_t expect_off = 0;
        for (slot_t x = h; x >= 0; x = nxt_[x]) {
            if (nxt_[x] >= 0) PBPE_CHECK(prv_[nxt_[x]] == x, "verify: broken links");
            PBPE_CHECK(off_[x] == expect_off, "verify: offset mismatch");
            units.push_back(x);
            // the unit: a chain of templates ending in a plain token
            uint32_t ubytes = 0;
            for (slot_t c = x; c >= 0; c = child_[c]) {
                const tok_t a = sym_[c];
                PBPE_CHECK(a >= 0 && alive_[a], "verify: dead token in sequence");
                PBPE_CHECK((child_[c] >= 0) == (arity_[a] == 1), "verify: hole/arity mismatch");
                if (c != x) {
                    PBPE_CHECK(prv_[c] < 0 && nxt_[c] < 0, "verify: hole unit still linked");
                    hc[a] += w;
                }
                tc[a] += w;
                len += w;
                ubytes += blen_[a];
            }
            expect_off += ubytes;
        }
        const size_t n = units.size();
        for (size_t i = 0; i < n;) {  // adjacent pairs, runs counted as floor(L/2)
            const tok_t a = sym_[units[i]];
            size_t j = i;
            while (j + 1 < n && sym_[units[j + 1]] == a) {
                if (pair_ok(a, a)) need_pos.insert(slotkey(pair_key(a, a), units[j]));
                ++j;
            }
            if (j > i && pair_ok(a, a)) pc[pair_key(a, a)] += w * cnt_t((j - i + 1) / 2);
            if (j + 1 < n && pair_ok(a, sym_[units[j + 1]])) {
                pc[pair_key(a, sym_[units[j + 1]])] += w;
                need_pos.insert(slotkey(pair_key(a, sym_[units[j + 1]]), units[j]));
            }
            i = j + 1;
        }
        if (gaps_)
            for (size_t i = 0; i + 2 < n; ++i) {
                const tok_t a = sym_[units[i]], b = sym_[units[i + 2]];
                if (!gap_ok(a, b)) continue;
                pc[gap_key(a, b)] += w;
                need_pos.insert(slotkey(gap_key(a, b), units[i]));
            }
    }
    PBPE_CHECK(len == total_len_, "verify: total length mismatch");
    for (size_t t = 0; t < rule_.size(); ++t) {
        PBPE_CHECK(tc[t] == tcount_[t], "verify: token count mismatch for " + std::to_string(t));
        PBPE_CHECK(hc[t] == hole_count_[t], "verify: hole count mismatch for " + std::to_string(t));
    }
    for (const auto& [k, c] : pc) PBPE_CHECK(count_of(k) == c, "verify: pair count mismatch");
    for (const auto& [k, info] : pairs_) {
        PBPE_CHECK(info.count == 0 || pc.count(k), "verify: phantom pair count");
        for (slot_t s : info.pos) need_pos.erase(slotkey(k, s));
    }
    PBPE_CHECK(need_pos.empty(), "verify: adjacency missing from the position index");

    // token positions and expansions
    int live = 0;
    for (size_t t = 0; t < rule_.size(); ++t) {
        if (!alive_[t]) continue;
        ++live;
        if (t < size_t(kNumBytes)) continue;
        std::string s;
        int holes = 0;
        for (tok_t u : flat_[t]) {
            if (u == kHole) {
                ++holes;
                continue;
            }
            PBPE_CHECK(alive_[u], "verify: expansion contains a dead token");
            holes += arity_[u];
            s += token_bytes(u);
        }
        PBPE_CHECK(holes == arity_[t], "verify: expansion has the wrong number of holes");
        PBPE_CHECK(s == token_bytes(tok_t(t)), "verify: expansion does not spell the token");
    }
    PBPE_CHECK(live == live_, "verify: live count mismatch");
    std::unordered_set<uint64_t> tpos;
    for (size_t t = kNumBytes; t < rule_.size(); ++t)
        for (slot_t s : tokpos_[t]) tpos.insert(slotkey(t, s));
    for (slot_t h : heads_)
        for (slot_t x = h; x >= 0; x = nxt_[x])
            for (slot_t c = x; c >= 0; c = child_[c])
                if (sym_[c] >= kNumBytes)
                    PBPE_CHECK(tpos.count(slotkey(uint64_t(sym_[c]), c)), "verify: token missing from position index");
}

}  // namespace pbpe
