// every CUDA entry point is loaded at run time, no import libraries
#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublasLt.h>
#include <nvrtc.h>

#include <string>

// the argument is macro expanded before its pasted, so the
// member gets the versioned name when the header maps one
#define CUDANET_FN(name) decltype(&::name) name = nullptr;
// the ones cuda_runtime.h overloads in c++, so the C entry points type is spelled out
#define CUDANET_FN_T(name, type) type name = nullptr;

#define CUDANET_DRIVER_FNS(X) \
    X(cuInit) \
    X(cuDriverGetVersion) \
    X(cuDeviceGet) \
    X(cuDevicePrimaryCtxRetain) \
    X(cuDevicePrimaryCtxRelease) \
    X(cuCtxSetCurrent) \
    X(cuCtxGetCurrent) \
    X(cuCtxSynchronize) \
    X(cuModuleLoadData) \
    X(cuModuleUnload) \
    X(cuModuleGetFunction) \
    X(cuLaunchKernel) \
    X(cuFuncSetAttribute) \
    X(cuFuncGetAttribute) \
    X(cuGetErrorString) \
    X(cuGetErrorName)

#define CUDANET_RUNTIME_FNS(X) \
    X(cudaRuntimeGetVersion) \
    X(cudaSetDevice) \
    X(cudaGetDevice) \
    X(cudaGetDeviceCount) \
    X(cudaGetDeviceProperties) \
    X(cudaDeviceGetAttribute) \
    X(cudaFree) \
    X(cudaFreeHost) \
    X(cudaMemcpy) \
    X(cudaMemcpyAsync) \
    X(cudaMemset) \
    X(cudaMemsetAsync) \
    X(cudaMemGetInfo) \
    X(cudaStreamCreateWithFlags) \
    X(cudaStreamDestroy) \
    X(cudaStreamSynchronize) \
    X(cudaStreamBeginCapture) \
    X(cudaStreamEndCapture) \
    X(cudaStreamIsCapturing) \
    X(cudaGraphLaunch) \
    X(cudaGraphUpload) \
    X(cudaGraphExecDestroy) \
    X(cudaGraphDestroy) \
    X(cudaGetLastError) \
    X(cudaPeekAtLastError) \
    X(cudaGetErrorString) \
    X(cudaGetErrorName) \
    X(cudaEventCreateWithFlags) \
    X(cudaEventRecord) \
    X(cudaEventSynchronize) \
    X(cudaEventElapsedTime) \
    X(cudaEventDestroy) \
    X(cudaDeviceSynchronize)

// the C entry points' types (aliases, so no comma travels through a macro argument)
namespace cudanet {
using fn_cudaMalloc = cudaError_t(CUDARTAPI*)(void**, size_t);
using fn_cudaMallocHost = cudaError_t(CUDARTAPI*)(void**, size_t);
using fn_cudaHostAlloc = cudaError_t(CUDARTAPI*)(void**, size_t, unsigned int);
using fn_cudaEventCreate = cudaError_t(CUDARTAPI*)(cudaEvent_t*);
using fn_cudaGraphInstantiate = cudaError_t(CUDARTAPI*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
}  // namespace cudanet

#define CUDANET_RUNTIME_FNS_T(X) \
    X(cudaMalloc, fn_cudaMalloc) \
    X(cudaMallocHost, fn_cudaMallocHost) \
    X(cudaHostAlloc, fn_cudaHostAlloc) \
    X(cudaEventCreate, fn_cudaEventCreate) \
    X(cudaGraphInstantiate, fn_cudaGraphInstantiate)

#define CUDANET_CUBLASLT_FNS(X) \
    X(cublasLtGetVersion) \
    X(cublasLtCreate) \
    X(cublasLtDestroy) \
    X(cublasLtMatmulDescCreate) \
    X(cublasLtMatmulDescDestroy) \
    X(cublasLtMatmulDescSetAttribute) \
    X(cublasLtMatrixLayoutCreate) \
    X(cublasLtMatrixLayoutDestroy) \
    X(cublasLtMatrixLayoutSetAttribute) \
    X(cublasLtMatmulPreferenceCreate) \
    X(cublasLtMatmulPreferenceDestroy) \
    X(cublasLtMatmulPreferenceSetAttribute) \
    X(cublasLtMatmulAlgoGetHeuristic) \
    X(cublasLtMatmul) \
    X(cublasLtGetStatusString) \
    X(cublasLtGetStatusName)

#define CUDANET_NVRTC_FNS(X) \
    X(nvrtcVersion) \
    X(nvrtcCreateProgram) \
    X(nvrtcDestroyProgram) \
    X(nvrtcCompileProgram) \
    X(nvrtcGetProgramLogSize) \
    X(nvrtcGetProgramLog) \
    X(nvrtcGetCUBINSize) \
    X(nvrtcGetCUBIN) \
    X(nvrtcGetErrorString)

namespace cudanet {

struct Cuda {
    CUDANET_DRIVER_FNS(CUDANET_FN)
    CUDANET_RUNTIME_FNS(CUDANET_FN)
    CUDANET_RUNTIME_FNS_T(CUDANET_FN_T)
    CUDANET_CUBLASLT_FNS(CUDANET_FN)
    CUDANET_NVRTC_FNS(CUDANET_FN)

    std::string driver_path, runtime_path, cublaslt_path, nvrtc_path;
};

// loads once, thread safe. a failed load throws naming the
// missing DLL or symbol and the next call tries again
Cuda& cuda();

[[noreturn]] void fail_cu(CUresult r, const char* what);
[[noreturn]] void fail_rt(cudaError_t r, const char* what);
[[noreturn]] void fail_lt(cublasStatus_t r, const char* what);
[[noreturn]] void fail_nvrtc(nvrtcResult r, const char* what);

inline void check_cu(CUresult r, const char* what)
{
    if (r != CUDA_SUCCESS) fail_cu(r, what);
}
inline void check_rt(cudaError_t r, const char* what)
{
    if (r != cudaSuccess) fail_rt(r, what);
}
inline void check_lt(cublasStatus_t r, const char* what)
{
    if (r != CUBLAS_STATUS_SUCCESS) fail_lt(r, what);
}
inline void check_nvrtc(nvrtcResult r, const char* what)
{
    if (r != NVRTC_SUCCESS) fail_nvrtc(r, what);
}

}  // namespace cudanet
