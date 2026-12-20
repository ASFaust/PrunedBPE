// Refinement under the shortest-parse transition (docs/framework.md, docs/algorithm.md).
//
// After normal training the vocabulary is improved further with the parse the shortest-
// segmentation encoder uses: state = the vocabulary, parse = the shortest segmentation of the
// corpus (kept exactly, updated locally), action = replace token k by the concatenation of two
// adjacent tokens (a, b):
//
//     gain  >=  count(a, b)  -  count(k) * (cover(k) - 1)
//
// count(a, b) = adjacencies in the current parse (rewriting them is one valid parse, the shortest
// is no longer); cover(k) = the fewest other tokens that spell k (re-spelling every k is one valid
// parse). The replace with the cheapest k and the most frequent pair is taken while this bound
// is at least min_gain. After that, optionally (trials), replaces without a guaranteed gain are
// tried and kept only if the parse really gets shorter. Each replace is appended to the op log
// as DELETE k, MERGE (a, b).
//
// Local updates: a position of the text is a *cut* if no vocabulary token matches the text across
// it. Every parse has a token boundary at every cut, so the shortest parse is the concatenation
// of the shortest parses of the segments between cuts (they are 6-16 bytes long on average).
// After a replace only the segments that contain an occurrence of k (in the parse) or of the new
// token's string (anywhere in the text) are parsed again, and token counts, pair counts and the
// total length are adjusted by exactly what changed. The result is identical to parsing
// everything from scratch (verify()).
#pragma once

#include <array>
#include <queue>
#include <string_view>
#include <unordered_map>

#include "common.h"

namespace pbpe {

struct RefineConfig {
    cnt_t min_pair_count = 2;   // a new token covers at least this many adjacencies
    cnt_t min_gain = 1;         // a replace must be guaranteed to shorten the parse by this much
    int64_t max_replaces = -1;  // cap (-1: none)
    int candidates = 64;        // removal candidates per step: the least used tokens
    int threads = 0;            // for the initial parse (0 = default_threads())
    // Once no replace has a guaranteed gain: also try replaces without one (apply, keep only if
    // the parse really got shorter, else undo) until this many have failed in a row. 0 = off.
    int trials = 0;
    // Removal cost of a candidate: exact (dry-run re-parse of its occurrences) instead of the
    // cover bound count(k) * (cover(k) - 1).
    bool exact_removal = true;
    // Gain of the new token: exact (dry-run re-parse where its string occurs) for this many of
    // the most frequent pairs, the best of them is taken. 0: the pair count of the top pair.
    int exact_add = 0;
    // No new token may end in a space, except a run of spaces (see Trainer).
    int space_prefix = 0;  // 1: always, 2: only after a word
    std::string ban_start, ban_end;  // bytes no new token may start / end with (see Trainer)
};

struct RefineStats {
    int64_t length_before = 0;  // tokens of the shortest parse, before and after
    int64_t length_after = 0;
    int64_t replaces = 0;
    int64_t bound_gain = 0;     // sum of the guaranteed gains of the replaces taken
    int64_t trial_replaces = 0; // replaces without a guaranteed gain that were kept
    int64_t trial_gain = 0;     // what those gained
    int64_t trial_fails = 0;    // trials undone
    int64_t add_evals = 0;      // dry runs of an add
    int64_t pruned = 0;         // tokens removed by prune()
    int64_t prune_cost = 0;     // what that cost (tokens)
    int64_t shortfalls = 0;     // replaces predicted to gain that did not, undone (exact_removal only)
    int64_t segments = 0;       // segments parsed again
    int64_t segment_bytes = 0;
};

class Refiner {
public:
    // docs: the training corpus; ops: the op log of a merge-only training run.
    Refiner(const std::vector<std::string>& docs, const std::vector<Op>& ops);

    void run(const RefineConfig& cfg);
    // Remove tokens until `target_live` are left (bytes included): always the one that is
    // cheapest to lose (exact growth of the shortest parse, among the `candidates` least used).
    // For vocabularies trained larger than needed. Appends DELETE ops.
    void prune(int target_live, int candidates = 64, int threads = 0);
    int live() const;

    const std::vector<Op>& ops() const { return ops_; }  // the input log plus the replaces
    const RefineStats& stats() const { return stats_; }
    int64_t length() const { return length_; }
    // The maintained parse, counts and length equal a from-scratch shortest parse (slow; tests).
    bool verify() const;

private:
    using pos_t = uint32_t;

    std::vector<Op> ops_;
    RefineStats stats_;
    std::string text_;                // all documents, concatenated
    std::vector<pos_t> doc_start_;    // offsets of the documents, plus text_.size() at the end
    std::vector<std::string> str_;    // internal id -> bytes
    std::vector<uint8_t> alive_;
    std::vector<uint8_t> in_trie_;    // alive and the one token of its byte string that is parsed with
    std::vector<int32_t> shadows_;    // live tokens with the same bytes that are not in the trie
    std::vector<tok_t> shadow_of_;    // for such a token: the one in the trie (-1 otherwise)

    // Trie over the live tokens: root children indexed directly, deeper edges hashed.
    std::array<int32_t, 256> root_;
    std::unordered_map<uint64_t, int32_t> edge_;
    std::vector<tok_t> node_tok_;
    size_t longest_ = 1;

    // The parse: tok_at_[p] = token starting at byte p, -1 inside a token. cut_[p] = 1 if no token
    // matches the text across p (never set wrongly; may miss cuts that removals created).
    std::vector<tok_t> tok_at_;
    std::vector<uint8_t> cut_;
    int64_t length_ = 0;
    std::vector<cnt_t> count_;                     // token -> occurrences in the parse
    std::vector<std::vector<pos_t>> where_;        // token -> start positions (may hold stale ones)
    std::unordered_map<uint64_t, cnt_t> pairs_;    // adjacent pair -> count (within documents)
    std::priority_queue<std::pair<cnt_t, uint64_t>> heap_;  // lazy max-heap over pairs_
    cnt_t min_pair_count_ = 2;
    int space_prefix_ = 0;
    uint8_t ban_start_[256] = {}, ban_end_[256] = {};
    std::array<int64_t, 256> hist_{};  // byte histogram of the corpus (string search)
    bool parsed_ = false;

    int32_t trie_find(std::string_view s) const;
    void trie_insert(tok_t t);
    // Shortest parse of text_[lo, hi) (lo, hi cuts): the tokens in order. With `cuts`, also marks
    // the cuts inside (initial parse).
    void parse_segment(pos_t lo, pos_t hi, std::vector<tok_t>& out, std::vector<int32_t>& best,
                       std::vector<tok_t>& from, bool cuts);
    void initial_parse(int threads);
    int64_t reparse(std::vector<std::pair<pos_t, pos_t>>& spans, bool commit);
    cnt_t removal_cost(tok_t k);
    void pair_add(tok_t a, tok_t b, cnt_t d);
    int cover(tok_t k) const;
    void occurrences_of_string(const std::string& s, std::vector<std::pair<pos_t, pos_t>>& spans);
    bool best_pair(tok_t banned, tok_t& a, tok_t& b, cnt_t& c);
    void top_pairs(tok_t banned, int m, std::vector<std::array<int64_t, 3>>& out);
    cnt_t add_gain(tok_t a, tok_t b);
    struct AddCache { cnt_t gain = 0; int64_t stamp = 0; cnt_t count = 0; };
    std::unordered_map<uint64_t, AddCache> add_cache_;
    int64_t apply(tok_t k, tok_t a, tok_t b);
    void revert(tok_t k);
    int64_t remove(tok_t k);
};

}  // namespace pbpe
