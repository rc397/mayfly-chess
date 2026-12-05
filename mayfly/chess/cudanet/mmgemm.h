// same contract as Gemm linear plus the epilogues cuBLASLt cant
// do, exact GELU and the residual straight into the f32 stream
#pragma once
#include <memory>
#include <string>

#include <cuda_runtime_api.h>
#include <cuda_fp16.h>

#include "nvrtc_loader.h"

namespace cudanet {

enum class MmEpi : int { Bias = 0, BiasGelu = 1, BiasResidual = 2, BiasF32 = 3 };

// acc is 0 fp32, 1 fp16, 2 fp16 within a k tile then fp32.
// minb is the blocks per SM its registers are capped for
struct MmCfg {
    int acc, bm, bn, bk, wm, wn, st, minb;
    std::string name() const;
    int threads() const { return wm * wn * 32; }
    int shmem() const { return st * (bm + bn) * bk * 2; }
    bool fits(int N, int K) const { return N % bn == 0 && K % bk == 0; }
};

const MmCfg* mm_configs(int* count);

class MmGemm {
public:
    MmGemm(const std::string& kernel_dir, int device, cudaStream_t stream, const std::string& defines = "");
    ~MmGemm();
    MmGemm(const MmGemm&) = delete;
    MmGemm& operator=(const MmGemm&) = delete;

    // Yh for Bias and BiasGelu, Yf otherwise. bias may be null
    void run(const MmCfg& cfg, const __half* X, const __half* W, const float* bias, __half* Yh, float* Yf, int M,
             int N, int K, MmEpi epi);

    static MmCfg pick(int N, int K, int acc);

private:
    CUfunction fn(const MmCfg& cfg);

    int device_ = 0;
    cudaStream_t stream_ = nullptr;
    std::unique_ptr<KernelModule> mod_;
    struct Fn;
    std::unique_ptr<Fn> fns_;
};

}  // namespace cudanet
