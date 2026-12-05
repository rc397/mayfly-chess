#pragma once
#include <map>
#include <memory>
#include <string>

#include <torch/script.h>

#include "netbackend.h"
// reading back the full (B, 4162) policy blocked behind other
// processes on a shared card, so only the legal moves come back

namespace mayfly {

class TorchNetBackend2 : public NetBackend {
public:
    TorchNetBackend2(const std::string& ts_path, const std::string& device = "cuda", bool use_graph = true);
    ~TorchNetBackend2() override;
    void evaluate(const NetBatch& in, NetResult& out) override;
    double bench_forward(int iters);

private:
    struct Graph;
    std::pair<at::Tensor, at::Tensor> forward(const at::Tensor& ids, const at::Tensor& cast,
                                              const at::Tensor& hm, const at::Tensor& ep);
    torch::jit::Module mod_;
    torch::Device dev_;
    bool graph_;
    std::map<int, std::unique_ptr<Graph>> graphs_;
    bool have_pool_ = false;
    std::pair<unsigned long long, unsigned long long> pool_{0, 0};
    at::Tensor last_ids_, last_cast_, last_hm_, last_ep_;
};

}  // namespace mayfly
