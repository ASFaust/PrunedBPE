// C++ implementation of the GPT-2-style pretokenization pattern
//
//   's|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+|[\s\S]
//
// on raw bytes, matching Python's `re` exactly (character classes generated from Python, see
// tools/gen_unicode_tables.py). Bytes that are not valid UTF-8 behave like Python's
// surrogateescape: each such byte is one character of class "other".
#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common.h"

namespace pbpe {

// End of the piece starting at i (data[i..end) must start at a piece boundary).
size_t gpt2_piece_end(const uint8_t* data, size_t n, size_t i);

// Append the pieces of data as (offset, length).
void gpt2_split(std::string_view data, std::vector<std::pair<size_t, size_t>>& out);

// Count unique pieces over all documents, using `threads` threads (0 = all cores).
// Documents are cut into regions at positions where no piece can span (an ASCII whitespace byte
// after an ASCII non-whitespace byte), so regions are scanned independently.
// region_bytes: target region size (0 = automatic; small values are for tests).
std::vector<std::pair<std::string_view, int64_t>> gpt2_count(const std::vector<std::string_view>& docs,
                                                              int threads, size_t region_bytes = 0);

}  // namespace pbpe
