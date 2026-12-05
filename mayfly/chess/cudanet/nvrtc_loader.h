// compiled to a cubin for the devices own compute capability,
// never PTX, which a driver older than the toolkit cant load
#pragma once

#include <string>

#include "cuda_dyn.h"

#ifndef CUDANET_LAUNCHCFG
#define CUDANET_LAUNCHCFG
namespace cudanet {
struct LaunchCfg {
    unsigned gx = 1, gy = 1, gz = 1, bx = 1, by = 1, bz = 1, shmem = 0;
};
}  // namespace cudanet
#endif

namespace cudanet {

class KernelModule {
public:
    KernelModule(const std::string& source, const std::string& name, int device);
    ~KernelModule();
    KernelModule(const KernelModule&) = delete;
    KernelModule& operator=(const KernelModule&) = delete;

    CUfunction get(const char* kernel) const;

    int device() const { return device_; }
    int sm() const { return sm_; }  // major * 10 + minor, 86 or 120 say
    CUcontext context() const { return ctx_; }
    CUmodule module() const { return mod_; }
    bool from_cache() const { return from_cache_; }
    const std::string& cache_path() const { return cache_path_; }

private:
    int device_ = 0;
    int sm_ = 0;
    CUcontext ctx_ = nullptr;
    CUmodule mod_ = nullptr;
    bool from_cache_ = false;
    std::string cache_path_;
};

// the calling thread must have the devices primary context current, cudaSetDevice(device) is enough
void launch_kernel(CUfunction f, const LaunchCfg& c, CUstream s, void** args);

// needed once per function before a launch with more than 48 KB of dynamic shared memory
void set_max_dynamic_shmem(CUfunction f, int bytes);

std::string read_text_file(const std::string& path);

std::string sha1_hex(const std::string& bytes);

}  // namespace cudanet
