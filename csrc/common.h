// Shared types for the PrunedBPE core.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

namespace pbpe {

using tok_t = int32_t;   // token id (internal ids are never reused)
using slot_t = int32_t;  // index into the working-sequence arrays
using cnt_t = int64_t;   // (weighted) counts

constexpr int kNumBytes = 256;

// Thread count when the caller passes threads <= 0. Never "all cores of the machine":
//   1. PRUNEDBPE_THREADS, if set to a positive number;
//   2. else the cores this process may run on (respects taskset / cpusets), at most kAutoThreadCap.
constexpr int kAutoThreadCap = 16;
inline int default_threads() {
    if (const char* e = std::getenv("PRUNEDBPE_THREADS")) {
        const int n = std::atoi(e);
        if (n > 0) return n;
    }
    int n = int(std::thread::hardware_concurrency());
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) n = CPU_COUNT(&set);
#endif
    return std::max(1, std::min(n, kAutoThreadCap));
}
// In a token's expansion: where the hole content of a deleted gap token goes.
constexpr tok_t kHole = -2;

// Candidate keys: an adjacent pair (a, b), or a skip-pair (a, _, b) for gap merges (top bit set).
// Both live in the same count table and heap, so they compete directly.
constexpr uint64_t kGapBit = uint64_t(1) << 63;
inline uint64_t pair_key(tok_t a, tok_t b) {
    return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
}
inline uint64_t gap_key(tok_t a, tok_t b) { return pair_key(a, b) | kGapBit; }
inline bool is_gap_key(uint64_t k) { return (k & kGapBit) != 0; }
inline tok_t key_first(uint64_t k) { return tok_t((k & ~kGapBit) >> 32); }
inline tok_t key_second(uint64_t k) { return tok_t(uint32_t(k)); }

// The training history is a list of operations. Replaying it on any input
// reproduces exactly what training did to the corpus, which is how encoding works.
//   MERGE  (a, b) -> z : every non-overlapping adjacent (a, b), greedy left to right, becomes z.
//                        z is always the next unused internal id.
//   DELETE a            : every remaining occurrence of a is expanded into the tokens it was
//                         made of (with already-deleted parts expanded recursively); a is gone.
//   GAP    (a, b) -> z : every a x b of three consecutive units (left to right, non-overlapping)
//                        becomes the unit z(x): z is a template "a _ b" whose hole holds x.
//                        Serialized in prefix order: z followed by x.
// Units: a token plus, if the token is a template (arity 1), the unit filling its hole.
enum OpKind : int32_t { MERGE = 0, DELETE = 1, GAP = 2 };

struct Op {
    OpKind kind;
    tok_t a;
    tok_t b;  // MERGE/GAP only (-1 otherwise)
    tok_t z;  // MERGE/GAP only: the id created (-1 otherwise)
};

#define PBPE_CHECK(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) throw std::runtime_error(std::string("prunedbpe: ") + (msg)); \
    } while (0)

// A byte that is part of a word: letter, digit, underscore, or any byte of a non-ASCII character.
inline bool is_word_byte(int c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c >= 0x80;
}

}  // namespace pbpe
