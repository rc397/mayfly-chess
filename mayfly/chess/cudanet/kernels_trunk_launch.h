// keep in step with kernels_trunk.cu
#pragma once

#ifndef CUDANET_LAUNCHCFG
#define CUDANET_LAUNCHCFG
namespace cudanet { struct LaunchCfg { unsigned gx = 1, gy = 1, gz = 1, bx = 1, by = 1, bz = 1, shmem = 0; }; }
#endif

namespace cudanet {
namespace launch {

inline LaunchCfg embed(int B)
{
    LaunchCfg c;
    c.gx = 65;
    c.gy = B > 0 ? (unsigned)B : 1u;
    c.bx = 256;
    return c;
}

inline LaunchCfg layernorm(int rows)
{
    LaunchCfg c;
    c.gx = rows > 0 ? (unsigned)rows : 1u;
    c.bx = 256;
    return c;
}

// nz splits the 65 query rows so small batches still give enough blocks, about 160 or more
inline LaunchCfg attention(int B)
{
    LaunchCfg c;
    const unsigned b = B > 0 ? (unsigned)B : 1u;
    unsigned nz = (160u + 16u * b - 1u) / (16u * b);
    if (nz < 1u) nz = 1u;
    if (nz > 5u) nz = 5u;
    c.gx = 16;
    c.gy = b;
    c.gz = nz;
    c.bx = 128;
    return c;
}

// 160 threads, five warps, one per 16 query rows
inline LaunchCfg attention_mma(int B)
{
    LaunchCfg c;
    c.gx = 16;
    c.gy = B > 0 ? (unsigned)B : 1u;
    c.bx = 160;
    return c;
}

inline LaunchCfg add_f16_f32(int n)
{
    LaunchCfg c;
    unsigned long long blocks = ((n > 0 ? (unsigned long long)n : 4ull) / 4ull + 255ull) / 256ull;
    if (blocks < 1ull) blocks = 1ull;
    if (blocks > 8192ull) blocks = 8192ull;
    c.gx = (unsigned)blocks;
    c.bx = 256;
    return c;
}

inline LaunchCfg gelu(int n)
{
    LaunchCfg c;
    const unsigned long long nn = n > 0 ? (unsigned long long)n : 1ull;
    const unsigned long long items = (nn % 8ull == 0ull) ? nn / 8ull : ((nn % 2ull == 0ull) ? nn / 2ull : nn);
    unsigned long long blocks = (items + 255ull) / 256ull;
    if (blocks < 1ull) blocks = 1ull;
    if (blocks > 8192ull) blocks = 8192ull;
    c.gx = (unsigned)blocks;
    c.bx = 256;
    return c;
}

}  // namespace launch
}  // namespace cudanet
