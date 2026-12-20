// Incremental BPE trainer with token recycling.
//
// Training is the least-cost policy of the MDP in docs/framework.md: state = live tokens +
// parse of the corpus, actions = add a merge / gap token, delete or recycle a token, cost =
// change in encoded length (exact here) plus estimated future-cost terms (slot value, freeze
// cost / unlock gain). Every step takes the action with the lowest estimated cost.
//
// The corpus is a set of documents stored as one doubly linked list over flat arrays
// ("slots"). Pair counts are maintained incrementally: every edit of the sequence
// subtracts the contribution of the affected stretch, applies the change, and adds the
// contribution back. Counts are exact: a run of L identical tokens a contributes
// floor(L/2) to count(a, a), which is the number of merges greedy left-to-right
// replacement performs. Hence every op changes the encoding length by exactly the
// predicted amount, which the trainer asserts.
//
// With gaps enabled, skip-pairs (a, _, b) are counted as well and can become template tokens
// (GAP ops). A slot then holds a unit: a token plus, for templates, the slot of the unit in its
// hole (child_), which is no longer part of the list. Skip-pair counts include overlapping
// occurrences, so for GAP ops the length change is only bounded, not predicted exactly.
//
// See docs/algorithm.md for the decision rule.
#pragma once

#include <array>
#include <functional>
#include <queue>
#include <unordered_map>

#include "common.h"

namespace pbpe {

struct TrainConfig {
    int vocab_size = 1024;         // live tokens at the end, including the 256 bytes
    bool recycle = true;           // allow deleting tokens to reuse their vocab slot
    cnt_t min_pair_count = 2;      // don't create tokens for pairs rarer than this
    cnt_t min_recycle_gain = 1;    // a recycle must shorten the encoding by at least this
    int64_t max_ops = -1;          // hard cap on the number of ops (-1: none)
    // Gap tokens (Trainer built with gaps=true). A gap merge freezes the unit in its hole, which
    // blocks later merges, so gaps can be held back until the vocab has grown (gap_after live
    // tokens) and their counts discounted (gap_scale) when competing with pair merges.
    int gap_after = 0;
    double gap_scale = 1.0;
    // Freeze cost / unlock gain (0 = off). A gap merge a x b -> G(x) blocks the pairs (a, x) and
    // (x, b); deleting G releases them. Each such pair whose count is at least the estimated
    // final merge count (the R-th largest pair count, R = free vocab slots) is valued at one
    // token per occurrence, times this weight. Estimated from up to gap_sample occurrences.
    double gap_freeze_weight = 0.0;
    int gap_sample = 256;
};

struct StepInfo {
    cnt_t length;  // weighted encoding length after the op
    int32_t live;  // live tokens after the op (incl. bytes)
};

class Trainer {
public:
    // docs: raw bytes; weights: per-document multiplicity (empty = all 1);
    // gaps: also learn 1-gap template tokens.
    // space_prefix: no merge may create a token that ends in a space, except a run of spaces: a
    // space then always belongs to what follows it (" word", never "word "). One convention
    // instead of a mix of both; a constraint on the merge actions, like word boundaries but
    // far weaker (tokens still cross words: " of the").
    explicit Trainer(const std::vector<std::string>& docs, const std::vector<int64_t>& weights = {},
                     bool gaps = false, int space_prefix = 0, const std::string& ban_start = "",
                     const std::string& ban_end = "");
    // ban_start / ban_end: bytes that no token longer than one byte may start / end with, except
    // a run of that byte alone. (space_prefix = 1 is ban_end = " ".)
    // space_prefix = 2: only after a word (letter, digit, _, non-ASCII): "word " is forbidden,
    // ", " and "\n    " are not.

    // Run the policy until the vocab is full and no action has negative estimated cost
    // (or max_ops is hit).
    // cb is called after every op; throwing from it aborts training (state stays consistent).
    void train(const TrainConfig& cfg, const std::function<void(const Op&, const StepInfo&)>& cb = {});

    // Primitive ops (also used by tests).
    tok_t merge(tok_t a, tok_t b);
    tok_t gap_merge(tok_t a, tok_t b);
    void remove_token(tok_t k);

    const std::vector<Op>& ops() const { return ops_; }
    const std::vector<StepInfo>& steps() const { return steps_; }
    cnt_t length() const { return total_len_; }
    int live_tokens() const { return live_; }
    bool is_alive(tok_t t) const { return t >= 0 && t < num_tokens() && alive_[t]; }
    int num_tokens() const { return int(rule_.size()); }
    std::array<tok_t, 2> rule(tok_t t) const { return rule_.at(t); }
    cnt_t pair_count(tok_t a, tok_t b) const;
    cnt_t gap_count(tok_t a, tok_t b) const;
    int arity(tok_t t) const { return arity_.at(t); }
    bool gaps() const { return gaps_; }
    cnt_t token_count(tok_t t) const { return tcount_.at(t); }
    std::string token_bytes(tok_t t) const;
    std::vector<tok_t> expansion(tok_t t) const { return flat_.at(t); }
    std::vector<std::vector<tok_t>> sequences() const;

    // Recount everything from scratch and compare with the incremental state. Throws on mismatch.
    void verify() const;

private:
    struct PairInfo {
        cnt_t count = 0;
        std::vector<slot_t> pos;  // left slots of adjacencies (lazy: may be stale)
        uint32_t mark = 0;        // dirty-list epoch
    };
    using HeapEntry = std::pair<cnt_t, uint64_t>;

    // --- sequence ---
    std::vector<tok_t> sym_;
    std::vector<slot_t> prv_, nxt_;
    std::vector<uint32_t> off_;   // byte offset of the token start within its document
    std::vector<int32_t> wgt_;
    std::vector<uint32_t> newmark_;
    std::vector<slot_t> child_;   // unit in the hole of a template token (-1: none)
    std::vector<slot_t> heads_;
    uint32_t edit_epoch_ = 0;
    cnt_t total_len_ = 0;

    // --- tokens ---
    std::vector<std::array<tok_t, 2>> rule_;
    std::vector<uint8_t> alive_;
    std::vector<cnt_t> tcount_;
    std::vector<uint32_t> blen_;   // bytes of the token itself (templates: without the hole)
    std::vector<uint8_t> arity_;   // 1 for templates
    std::vector<uint8_t> is_gap_;  // created by a GAP op
    std::vector<std::vector<tok_t>> flat_;     // current expansion of a live token into live tokens
                                               // (templates: kHole or one template marks the hole)
    std::vector<cnt_t> hole_count_;            // weighted occurrences sitting in a hole (not deletable)
    std::vector<std::vector<tok_t>> livepar_;  // live tokens whose flat_ contains this token (lazy)
    std::vector<std::vector<slot_t>> tokpos_;  // slots holding this token (lazy), non-byte tokens only
    std::vector<tok_t> gap_tokens_;            // tokens created by GAP ops (some may be dead)
    cnt_t cut_count_ = 0;                      // estimated count of the last merge to be made
    size_t cut_stamp_ = size_t(-1);            // ops_.size() when cut_count_ was computed
    uint64_t sample_seed_ = 0;
    std::unordered_map<tok_t, std::pair<double, size_t>> unlock_cache_;  // token -> (gain, ops_.size())
    std::unordered_map<uint64_t, std::pair<double, size_t>> freeze_cache_;  // gap key -> (penalty, ops_.size())
    std::vector<uint32_t> tokmark_;
    uint32_t tok_epoch_ = 0;
    int live_ = kNumBytes;
    bool gaps_ = false;
    int space_prefix_ = 0;
    bool edge_bans_ = false;
    uint8_t ban_start_[256] = {}, ban_end_[256] = {};
    std::vector<uint8_t> first_byte_, last_byte_, uniform_;  // token -> first / last byte, one byte repeated
    // token -> its bytes end in a space / are all spaces / its last non-space byte is a word byte
    std::vector<uint8_t> ends_space_, all_space_, word_end_;
    cnt_t min_pair_count_ = 2;  // threshold the extension heap was built with

    // --- pairs ---
    std::unordered_map<uint64_t, PairInfo> pairs_;
    std::priority_queue<HeapEntry> pheap_;  // adjacent pairs
    std::priority_queue<HeapEntry> gheap_;  // skip-pairs (gap candidates)
    std::vector<std::priority_queue<HeapEntry>> lheap_, rheap_;  // pairs (k, x) / (x, k) per token

    // --- recycling candidates ---
    std::priority_queue<std::pair<cnt_t, tok_t>, std::vector<std::pair<cnt_t, tok_t>>,
                        std::greater<std::pair<cnt_t, tok_t>>> cost_heap_;  // min deletion cost
    std::priority_queue<std::pair<cnt_t, tok_t>> inv_heap_;                 // max "extend" net gain

    // --- dirty tracking (flushed after each op) ---
    std::vector<uint64_t> dirty_pairs_;
    uint32_t pair_epoch_ = 1;
    std::vector<tok_t> dirty_toks_;
    std::vector<uint32_t> dirtytok_mark_;
    uint32_t dirtytok_epoch_ = 1;

    // --- ops ---
    std::vector<Op> ops_;
    std::vector<StepInfo> steps_;

    // scratch
    std::vector<slot_t> scratch_old_, scratch_new_;
    std::vector<tok_t> scratch_toks_;

    tok_t new_token(tok_t a, tok_t b, bool gap);
    bool pair_ok(tok_t a, tok_t b) const {
        if (space_prefix_ && ends_space_[b] && !(all_space_[a] && all_space_[b]) &&
            (space_prefix_ == 1 || (all_space_[b] ? word_end_[a] : word_end_[b])))
            return false;
        if (edge_bans_ && !(uniform_[a] && uniform_[b] && first_byte_[a] == first_byte_[b]) &&
            (ban_start_[first_byte_[a]] || ban_end_[last_byte_[b]]))
            return false;
        return arity_[a] + arity_[b] <= 1;
    }
    bool gap_ok(tok_t a, tok_t b) const { return arity_[a] == 0 && arity_[b] == 0; }
    void stretch(slot_t first, slot_t last, slot_t& s, slot_t& e) const;
    void gap_replace(slot_t p, tok_t z);
    void serialize(slot_t x, std::vector<tok_t>& out) const;
    slot_t alloc_slot();
    slot_t run_start(slot_t x) const;
    slot_t run_end(slot_t x) const;
    void contrib(slot_t s, slot_t e, int sign, int push_mode);
    void add_pair(uint64_t key, cnt_t delta);
    void add_tok(tok_t t, cnt_t delta);
    void replace(slot_t first, slot_t last, const tok_t* ns, int n, slot_t hole = -1);
    uint32_t unit_bytes(slot_t x) const;
    cnt_t flat_tokens(tok_t k) const;
    void flush();
    cnt_t count_of(uint64_t key) const;
    bool heap_top(std::priority_queue<HeapEntry>& h, uint64_t& key, cnt_t& c);
    cnt_t deletion_cost(tok_t k) const;
    bool best_extension(tok_t k, cnt_t& net, uint64_t& key);
    cnt_t net_gain(tok_t k, uint64_t key, cnt_t g) const;
    bool cheapest_tokens(tok_t out[2], int& n);
    bool top_extension(tok_t& k, cnt_t& net, uint64_t& key);
    void record(const Op& op);
    cnt_t cut_count(const TrainConfig& cfg);
    bool blocks(tok_t a, tok_t b, cnt_t cut, cnt_t extra) const;
    double freeze_penalty(uint64_t key, cnt_t cut, int sample);
    double unlock_gain(tok_t g, cnt_t cut, int sample);
};

}  // namespace pbpe
