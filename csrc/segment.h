// Shortest segmentation of a byte string into tokens of a fixed vocabulary.
//
// A trie over the tokens' byte strings (the root's children are indexed directly, deeper edges
// are hashed by (node, byte)) and a dynamic program over byte positions: best[j] = the fewest
// tokens that cover the first j bytes. O(n * longest token). Ties: the longest last token, then
// the lowest id. Empty strings in the vocabulary are ignored (dead ids). Every byte value must be
// a token for arbitrary input to be coverable; otherwise encode() throws on uncoverable text.
#pragma once

#include <array>
#include <limits>
#include <string_view>
#include <unordered_map>

#include "common.h"

namespace pbpe {

class Segmenter {
public:
    Segmenter() { root_.fill(-1); }
    explicit Segmenter(const std::vector<std::string>& vocab) : len_(vocab.size()) {
        root_.fill(-1);
        token_.assign(1, -1);
        for (int32_t id = 0; id < int32_t(vocab.size()); ++id) {
            const std::string& s = vocab[id];
            len_[id] = uint32_t(s.size());
            if (s.empty()) continue;
            int32_t node = root_[uint8_t(s[0])];
            if (node < 0) {
                node = root_[uint8_t(s[0])] = int32_t(token_.size());
                token_.push_back(-1);
            }
            for (size_t i = 1; i < s.size(); ++i) {
                const uint64_t key = (uint64_t(uint32_t(node)) << 8) | uint8_t(s[i]);
                auto [it, fresh] = edge_.emplace(key, int32_t(token_.size()));
                if (fresh) token_.push_back(-1);
                node = it->second;
            }
            if (token_[node] < 0) token_[node] = id;  // equal byte strings: the lowest id
        }
    }

    std::vector<int32_t> encode(std::string_view text) const {
        constexpr int32_t kInf = std::numeric_limits<int32_t>::max();
        const size_t n = text.size();
        std::vector<int32_t> best(n + 1, kInf), from(n + 1, -1);
        best[0] = 0;
        for (size_t i = 0; i < n; ++i) {
            if (best[i] == kInf) continue;
            const int32_t bi = best[i] + 1;
            int32_t node = root_[uint8_t(text[i])];
            size_t j = i + 1;
            while (node >= 0) {
                const int32_t tok = token_[node];
                if (tok >= 0 && bi < best[j]) {
                    best[j] = bi;
                    from[j] = tok;
                }
                if (j == n) break;
                const auto it = edge_.find((uint64_t(uint32_t(node)) << 8) | uint8_t(text[j]));
                if (it == edge_.end()) break;
                node = it->second;
                ++j;
            }
        }
        PBPE_CHECK(best[n] != kInf, "shortest segmentation: the vocabulary cannot cover this text");
        std::vector<int32_t> out(best[n]);
        size_t k = out.size();
        for (size_t i = n; i > 0; i -= len_[from[i]]) out[--k] = from[i];
        return out;
    }

private:
    std::array<int32_t, 256> root_;
    std::unordered_map<uint64_t, int32_t> edge_;
    std::vector<int32_t> token_;  // node -> id of the token ending here, or -1
    std::vector<uint32_t> len_;   // id -> byte length
};

}  // namespace pbpe
