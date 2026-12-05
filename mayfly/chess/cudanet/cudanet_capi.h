#pragma once
#include <stdint.h>

#ifdef CUDANET_BUILD
#define CUDANET_API __declspec(dllexport)
#else
#define CUDANET_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

// returns a handle, or NULL with the reason in err
CUDANET_API void* cudanet_create(const char* weights_path, int device, char* err, int err_len);

// returns 0, or -1 with the reason in err
CUDANET_API int cudanet_evaluate(void* handle, int B, int wide, const int64_t* ids, const float* cast,
                                 const int64_t* hm, const int64_t* ep, const int64_t* I, const uint8_t* M,
                                 float* pol, float* val, float* qv, char* err, int err_len);

CUDANET_API int cudanet_fingerprint(void* handle, char* buf, int buf_len);

CUDANET_API int cudanet_max_batch(void* handle);

// returns how many were written, or -1
CUDANET_API int cudanet_profile(void* handle, int B, int reps, double* ms, int n, char* err, int err_len);

CUDANET_API int cudanet_profile_names(char* buf, int buf_len);

CUDANET_API void cudanet_destroy(void* handle);

#ifdef __cplusplus
}
#endif
