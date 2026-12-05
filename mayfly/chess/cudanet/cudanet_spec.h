// every file in chess/cudanet/ is written against this header,
// change it only together with everything that uses it
#pragma once
#include <cstdint>

namespace cudanet {

constexpr int kD = 1024;          // width
constexpr int kLayers = 16;
constexpr int kHeads = 16;
constexpr int kDh = 64;           // kD / kHeads
constexpr int kFF = 2048;         // feed-forward width
constexpr int kTokens = 65;       // CLS + 64 squares, token 0 is CLS
constexpr int kMoves = 4162;      // policy rows
constexpr int kMaxBatch = 48;     // the search never asks for more
constexpr int kMaxBatchLimit = 1024;   // MAYFLY_CUDANET_MAX_BATCH may size the buffers up to this
constexpr float kLnEps = 1e-5f;
// v5s and v6s numbers. the weight file carries its own and the backend refuses a file that differs

// weight file is the magic MFCNW001, a uint32 length, a JSON header, zero padding to a multiple
// of 256, then the tensors at 256 aligned offsets. linear weights keep torchs [out, in] layout

// rows = B * kTokens, row r = b * kTokens + t. about 1.4 MB of buffers a position

// cuBLASLts own GELU epilogue is the tanh approximation,
// which ChessNet doesnt use, so GELU is a kernel

}  // namespace cudanet
