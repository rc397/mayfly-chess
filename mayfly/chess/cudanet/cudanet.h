#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cudanet {

constexpr int kMaxWide = 256;     // chess has at most 218 legal moves

class CudaNet {
public:
    // empty kernel_dir means env MAYFLY_CUDANET_SRC, else
    // the directory of the module holding this code
    CudaNet(const std::string& weights_path, int device, const std::string& kernel_dir = "");
    ~CudaNet();
    CudaNet(const CudaNet&) = delete;
    CudaNet& operator=(const CudaNet&) = delete;

    // ids [B*64], cast [B*4], hm [B], ep [B], I [B*wide], M
    // [B*wide] in. pol [B*wide], val [B], qv [B*wide] out
    void evaluate(int B, int wide, const int64_t* ids, const float* cast, const int64_t* hm, const int64_t* ep,
                  const int64_t* I, const uint8_t* M, float* pol, float* val, float* qv);

    // evaluate in two halves for a caller that works while
    // the card runs. at most two batches on the card
    void begin(int B, int wide, const int64_t* ids, const float* cast, const int64_t* hm, const int64_t* ep,
               const int64_t* I, const uint8_t* M);
    void end(float* pol, float* val, float* qv);

    // off by default, they add events to the stream
    void eval_times_on(bool on);
    std::vector<double> eval_times();
    static const char* eval_times_names();

    const std::string& fingerprint() const;

    int max_batch() const;

    std::vector<double> profile(int B, int reps);
    static const char* profile_names();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace cudanet
