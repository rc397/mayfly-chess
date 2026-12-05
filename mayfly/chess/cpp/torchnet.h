// no torch header here so pyext.cpp compiles without LibTorch
#pragma once
#include <string>

#include "search2.h"

namespace mayfly2 {
// throws when the trace cant be loaded, nullptr in a build without LibTorch
Net* make_torch_net(const std::string& ts_path, const std::string& device, bool graph);
}  // namespace mayfly2
