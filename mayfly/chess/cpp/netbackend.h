// post-processing stays in the backend so the numbers match the python bit for bit
#pragma once
#include <cstdint>
#include <vector>

namespace mayfly {

constexpr int kMoves = 4162;   // from*64+to (4096) + 66 underpromotions

struct NetBatch {
    int B = 0;
    int wide = 0;                    // max(widths)
    std::vector<int64_t> ids;        // B*64, side to move frame
    std::vector<float> cast;         // B*4, castling rights own K, own Q, their K, their Q
    std::vector<int64_t> hm;         // B, min(halfmove clock, 100)
    std::vector<int64_t> ep;         // B, 0 or the mirrored ep square + 1
    std::vector<int64_t> I;          // B*wide, legal moves as policy indices, 0 padded
    std::vector<uint8_t> M;          // B*wide, 1 on a legal move
    std::vector<int> widths;         // B
};

struct NetResult {
    std::vector<float> policy;       // B*4162
    std::vector<float> val;          // B
    std::vector<float> qv;           // B*wide
};

class NetBackend {
public:
    virtual ~NetBackend() = default;
    // once per batch, synchronous. throw on failure
    virtual void evaluate(const NetBatch& in, NetResult& out) = 0;
};

}  // namespace mayfly
