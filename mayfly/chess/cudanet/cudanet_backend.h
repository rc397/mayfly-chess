// no CUDA header here, so pyext.cpp can include it like torchnet.h
#pragma once
#include <string>

#include "../cpp/netbackend.h"
#include "../cpp/search2.h"

namespace mayfly2 {
Net* make_cuda_net(const std::string& weights_path, int device);

std::string cuda_net_fingerprint(Net* net);
}  // namespace mayfly2

namespace mayfly {
// CudaNet only hands back the logits at the legal moves, so this scatters
// them into the full rows and leaves the rest 0. thats all the search reads
NetBackend* make_cuda_backend(const std::string& weights_path, int device);
}  // namespace mayfly
