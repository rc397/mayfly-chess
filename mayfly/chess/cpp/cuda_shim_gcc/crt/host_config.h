/* a stand-in, not NVIDIAs file. the real one only matters under nvcc so this is empty */
#pragma once
#if defined(__CUDACC__)
#error "cuda_shim_gcc is for host-only gcc compilation"
#endif
