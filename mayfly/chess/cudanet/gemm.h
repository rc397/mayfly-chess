#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>

#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cublasLt.h>

namespace cudanet {

// ACC16 accumulates in fp16, which GeForce cards run at twice the
// fp32 rate. the GELU modes use cuBLASLts epilogue (tanh, not erf)
enum class Mode { F16_BIAS, F32_BIAS_RESIDUAL, F32_BIAS, F16_BIAS_ACC16, F16_GELU_BIAS, F16_GELU_BIAS_ACC16 };

// MAYFLY_CUDANET_TUNE, 0 the heuristics first algorithm, 1 the
// fastest heuristic candidate, 2 also the configurable variants
int tune_level();

class Gemm {
 public:
  Gemm(cudaStream_t stream, size_t workspace_bytes = 32 << 20);
  ~Gemm();
  Gemm(const Gemm&) = delete;
  Gemm& operator=(const Gemm&) = delete;

  void linear(const __half* X, const __half* W, const float* bias, void* Y, int rows, int out, int in, Mode mode);

  // optional, linear builds it on first use anyway
  void plan(int rows, int out, int in, Mode mode, bool with_bias = true);

  size_t workspace_bytes() const { return ws_bytes_; }
  size_t plan_count() const { return plans_.size(); }

 private:
  struct Plan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W
    cublasLtMatrixLayout_t b = nullptr;   // X
    cublasLtMatrixLayout_t d = nullptr;   // Y, also C
    cublasLtMatmulAlgo_t algo{};
    size_t ws = 0;
    bool tuned = false;
  };
  // rows, out, in, mode, has bias, pointer alignment in bytes
  using Key = std::tuple<int, int, int, int, int, unsigned>;

  void tune_plan(Plan& p, const Key& key, const __half* X, const __half* W, const void* alpha, const void* beta);
  int tune_ = 0;

  Plan& get_plan(int rows, int out, int in, Mode mode, bool has_bias, unsigned align, const void* bias_dev);
  const __half* half_bias(const float* bias, int out);
  static void destroy(Plan& p);

  cudaStream_t stream_ = nullptr;
  cublasLtHandle_t lt_ = nullptr;
  void* ws_ = nullptr;
  size_t ws_bytes_ = 0;
  std::map<Key, Plan> plans_;
  std::map<const float*, std::pair<__half*, int>> half_bias_;   // f32 bias pointer to its half copy and length
  // alpha and beta live as long as the Gemm, so even a captured pointer to them stays valid
  const float one_ = 1.0f;
  const float zero_ = 0.0f;
  const __half one_h_ = __float2half(1.0f);
  const __half zero_h_ = __float2half(0.0f);
};

}  // namespace cudanet
