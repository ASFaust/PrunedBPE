// Encoding = replaying the training ops on new input.
//
// Instead of applying each op to the whole input in turn (O(ops * n)), we keep a min-heap of
// pending events keyed by (op rank, byte offset):
//   * every adjacency (a, b) created at time t schedules the first MERGE of (a, b) with rank > t;
//   * every occurrence of a token that gets deleted later schedules its DELETE.
// Popping events in rank order reproduces the training replay exactly (ties within a rank are
// resolved left to right, matching greedy run handling), in O(n log n) regardless of vocab size.
// GAP ops work the same way on skip-pairs (three consecutive units); their output is a tree,
// written in prefix order (a template token is followed by the unit in its hole).
// Deleting a template releases the unit in its hole back into the sequence. Deleting a token
// that sits *in* a hole (possible on unseen input only; training never does it) first unfolds
// the enclosing templates, outermost first, until the occurrence is top-level.
#pragma once

#include <array>
#include <limits>
#include <unordered_map>

#include "common.h"

namespace pbpe {

class Encoder {
public:
    explicit Encoder(const std::vector<Op>& ops);

    std::vector<int32_t> encode(const std::string& text) const;  // external ids
    std::vector<std::vector<int32_t>> encode_batch(const std::vector<std::string>& texts, int threads) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    // Shortest segmentation: the fewest tokens of the final vocabulary that cover the text
    // (dynamic program over byte positions, O(n * longest token)). Depends on the vocabulary
    // only, not on the order of the training ops. Ties: the longest last token, then the
    // lowest id. Merge-only vocabularies (no templates).
    std::vector<int32_t> encode_shortest(const std::string& text) const;
    std::vector<std::vector<int32_t>> encode_batch_shortest(const std::vector<std::string>& texts,
                                                            int threads) const;

    // With GPT-2-style pretokenization: split, encode every distinct piece once (per call).
    std::vector<int32_t> encode_pretokenized(const std::string& text) const;
    std::vector<std::vector<int32_t>> encode_batch_pretokenized(const std::vector<std::string>& texts,
                                                               int threads) const;

    // Internal ids (as used in the op log), mostly for tests.
    std::vector<tok_t> encode_internal(const std::string& text) const;

    int vocab_size() const { return int(vocab_.size()); }
    // external id -> bytes; for templates the bytes before and after the hole (prefix + suffix)
    const std::vector<std::string>& vocab() const { return vocab_; }
    const std::vector<std::string>& prefixes() const { return prefix_; }  // templates: bytes before the hole
    const std::vector<uint8_t>& arities() const { return ext_arity_; }
    const std::vector<tok_t>& ext_to_int() const { return ext_to_int_; }  // external id -> internal id
    const std::vector<Op>& ops() const { return ops_; }

private:
    static constexpr int32_t kNever = std::numeric_limits<int32_t>::max();

    std::vector<Op> ops_;
    bool has_gaps_ = false;
    std::vector<std::array<tok_t, 2>> rule_;
    std::vector<int32_t> del_rank_;
    std::vector<std::vector<tok_t>> expansion_;  // deleted tokens: what they expand into
    std::unordered_map<uint64_t, std::vector<int32_t>> merge_ranks_;
    std::vector<uint32_t> blen_;
    std::vector<uint8_t> arity_;  // internal ids
    std::vector<uint8_t> is_gap_;
    std::vector<std::string> prefix_;  // external ids
    std::vector<uint8_t> ext_arity_;
    std::vector<int32_t> int_to_ext_;
    std::vector<tok_t> ext_to_int_;
    std::vector<std::string> vocab_;

    void expand_at(tok_t t, int32_t time, std::vector<tok_t>& out) const;

    // Trie over the vocabulary's byte strings (merge-only vocabularies): node 0 is the root,
    // the children of the root are indexed directly, deeper edges are hashed by (node, byte).
    std::array<int32_t, 256> trie_root_{};
    std::unordered_map<uint64_t, int32_t> trie_edge_;
    std::vector<int32_t> trie_token_;  // node -> external id of the token ending here, or -1
    void build_trie();
};

}  // namespace pbpe
