// gpu.h — single-source CUDA/HIP portability layer (runtime, BLASLt, RTC, modules).
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#define ROE_HIP 1
typedef hipblasLtHandle_t ltHandle_t;
typedef hipblasLtMatmulDesc_t ltDesc_t;
typedef hipblasLtMatrixLayout_t ltLayout_t;
typedef hipblasLtMatmulPreference_t ltPref_t;
typedef hipblasLtMatmulHeuristicResult_t ltResult_t;
typedef hipblasLtMatmulAlgo_t ltAlgo_t;
typedef hipblasOperation_t ltOp_t;
typedef hipDataType ltType_t;
#define ltCreate hipblasLtCreate
#define ltDescCreate(d) hipblasLtMatmulDescCreate(d, HIPBLAS_COMPUTE_32F, HIP_R_32F)
#define ltDescSet hipblasLtMatmulDescSetAttribute
#define ltLayoutCreate hipblasLtMatrixLayoutCreate
#define ltLayoutSet hipblasLtMatrixLayoutSetAttribute
#define ltPrefCreate hipblasLtMatmulPreferenceCreate
#define ltPrefDestroy hipblasLtMatmulPreferenceDestroy
#define ltPrefSet hipblasLtMatmulPreferenceSetAttribute
#define ltHeuristic hipblasLtMatmulAlgoGetHeuristic
#define ltMatmul hipblasLtMatmul
#define LT_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
#define LT_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
#define LT_EPILOGUE HIPBLASLT_MATMUL_DESC_EPILOGUE
#define LT_EPI_BIAS HIPBLASLT_EPILOGUE_BIAS
#define LT_BIAS_PTR HIPBLASLT_MATMUL_DESC_BIAS_POINTER
#define LT_BIAS_TYPE HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE
#define LT_BATCH_COUNT HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT
#define LT_BATCH_STRIDE HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET
#define LT_PREF_WORKSPACE HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
#define LT_OP_N HIPBLAS_OP_N
#define LT_OP_T HIPBLAS_OP_T
#define LT_R_32F HIP_R_32F
#define LT_R_16BF HIP_R_16BF
#define LT_R_16F HIP_R_16F
typedef hipStream_t gpuStream_t;
typedef hipEvent_t gpuEvent_t;
typedef hipGraph_t gpuGraph_t;
typedef hipGraphExec_t gpuGraphExec_t;
typedef hipError_t gpuError_t;
typedef hipblasHandle_t blasHandle_t;
typedef hipModule_t gpuModule_t;
typedef hipFunction_t gpuFunction_t;
typedef hipStreamCaptureStatus gpuCaptureStatus_t;
typedef hiprtcProgram gpuRtcProgram_t;
typedef hiprtcResult gpuRtcResult_t;
#define gpuCaptureNone hipStreamCaptureStatusNone
#define gpuRtcSuccess HIPRTC_SUCCESS
#define gpuRtcGetErrorString hiprtcGetErrorString
#define gpuRtcCreateProgram hiprtcCreateProgram
#define gpuRtcCompileProgram hiprtcCompileProgram
#define gpuRtcGetProgramLogSize hiprtcGetProgramLogSize
#define gpuRtcGetProgramLog hiprtcGetProgramLog
#define gpuRtcGetCodeSize hiprtcGetCodeSize
#define gpuRtcGetCode hiprtcGetCode
#define gpuRtcDestroyProgram hiprtcDestroyProgram
#define gpuModuleLoadData hipModuleLoadData
#define gpuModuleUnload hipModuleUnload
#define gpuModuleGetFunction hipModuleGetFunction
#define gpuModuleLaunchKernel hipModuleLaunchKernel
#define gpuStreamIsCapturing hipStreamIsCapturing
#define gpuGetDevice hipGetDevice
#define gpuRuntimeGetVersion hipRuntimeGetVersion
#define gpuDeviceGetMPCount(out, dev) hipDeviceGetAttribute(out, hipDeviceAttributeMultiprocessorCount, dev)
#define gpuSuccess hipSuccess
#define gpuGetErrorString hipGetErrorString
#define gpuGetLastError hipGetLastError
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuHostAlloc(p, n) hipHostMalloc(p, n, hipHostMallocDefault)
#define gpuFreeHost hipHostFree
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuMemsetAsync hipMemsetAsync
#define gpuMemset hipMemset
#define SHFL_XOR(v, o) __shfl_xor(v, o, WARP_SIZE)
#define SHFL_DOWN(v, o) __shfl_down(v, o, WARP_SIZE)
#define SHFL_UP(v, o) __shfl_up(v, o, WARP_SIZE)
#define SHFL_IDX(v, l) __shfl(v, l, WARP_SIZE)
#define BALLOT_32(p) ((uint32_t)__ballot(p))
#define ANY_32(p) (__any(p))
#define SYNC_WARP() __builtin_amdgcn_wave_barrier()
#define gpuMemcpyToSymbol hipMemcpyToSymbol
#define gpuMemcpy hipMemcpy
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define gpuStreamCreate(s) hipStreamCreateWithFlags(s, hipStreamNonBlocking)
#define gpuStreamCreatePrio(s, p) hipStreamCreateWithPriority(s, hipStreamNonBlocking, p)
#define gpuStreamPriorityRange hipDeviceGetStreamPriorityRange
#define gpuStreamDestroy hipStreamDestroy
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuStreamWaitEvent(s, e) hipStreamWaitEvent(s, e, 0)
#define gpuEventCreate(e) hipEventCreateWithFlags(e, hipEventDisableTiming)
#define gpuEventCreateTimed hipEventCreate
#define gpuEventRecord hipEventRecord
#define gpuEventSynchronize hipEventSynchronize
#define gpuEventQuery hipEventQuery
#define gpuEventElapsedTime hipEventElapsedTime
#define gpuEventDestroy hipEventDestroy
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuStreamBeginCapture(s) hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal)
#define gpuStreamEndCapture hipStreamEndCapture
#define gpuGraphInstantiate(e, g) hipGraphInstantiate(e, g, NULL, NULL, 0)
#define gpuGraphLaunch hipGraphLaunch
#define gpuGraphDestroy hipGraphDestroy
#define gpuGraphExecDestroy hipGraphExecDestroy
#define blasCreate hipblasCreate
#define blasSetStream hipblasSetStream
#define blasSgemm hipblasSgemm
#define blasSgemmStridedBatched hipblasSgemmStridedBatched
#define BLAS_OP_N HIPBLAS_OP_N
#define BLAS_OP_T HIPBLAS_OP_T
#define BLAS_OK HIPBLAS_STATUS_SUCCESS
#define WARP_SIZE 32
#else
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>
#define ROE_CUDA 1
typedef cublasLtHandle_t ltHandle_t;
typedef cublasLtMatmulDesc_t ltDesc_t;
typedef cublasLtMatrixLayout_t ltLayout_t;
typedef cublasLtMatmulPreference_t ltPref_t;
typedef cublasLtMatmulHeuristicResult_t ltResult_t;
typedef cublasLtMatmulAlgo_t ltAlgo_t;
typedef cublasOperation_t ltOp_t;
typedef cudaDataType ltType_t;
#define ltCreate cublasLtCreate
#define ltDescCreate(d) cublasLtMatmulDescCreate(d, CUBLAS_COMPUTE_32F, CUDA_R_32F)
#define ltDescSet cublasLtMatmulDescSetAttribute
#define ltLayoutCreate cublasLtMatrixLayoutCreate
#define ltLayoutSet cublasLtMatrixLayoutSetAttribute
#define ltPrefCreate cublasLtMatmulPreferenceCreate
#define ltPrefDestroy cublasLtMatmulPreferenceDestroy
#define ltPrefSet cublasLtMatmulPreferenceSetAttribute
#define ltHeuristic cublasLtMatmulAlgoGetHeuristic
#define ltMatmul cublasLtMatmul
#define LT_TRANSA CUBLASLT_MATMUL_DESC_TRANSA
#define LT_TRANSB CUBLASLT_MATMUL_DESC_TRANSB
#define LT_EPILOGUE CUBLASLT_MATMUL_DESC_EPILOGUE
#define LT_EPI_BIAS CUBLASLT_EPILOGUE_BIAS
#define LT_BIAS_PTR CUBLASLT_MATMUL_DESC_BIAS_POINTER
#define LT_BIAS_TYPE CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE
#define LT_BATCH_COUNT CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT
#define LT_BATCH_STRIDE CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET
#define LT_PREF_WORKSPACE CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
#define LT_OP_N CUBLAS_OP_N
#define LT_OP_T CUBLAS_OP_T
#define LT_R_32F CUDA_R_32F
#define LT_R_16BF CUDA_R_16BF
#define LT_R_16F CUDA_R_16F
typedef cudaStream_t gpuStream_t;
typedef cudaEvent_t gpuEvent_t;
typedef cudaGraph_t gpuGraph_t;
typedef cudaGraphExec_t gpuGraphExec_t;
typedef cudaError_t gpuError_t;
typedef cublasHandle_t blasHandle_t;
typedef CUmodule gpuModule_t;
typedef CUfunction gpuFunction_t;
typedef cudaStreamCaptureStatus gpuCaptureStatus_t;
typedef nvrtcProgram gpuRtcProgram_t;
typedef nvrtcResult gpuRtcResult_t;
#define gpuCaptureNone cudaStreamCaptureStatusNone
#define gpuRtcSuccess NVRTC_SUCCESS
#define gpuRtcGetErrorString nvrtcGetErrorString
#define gpuRtcCreateProgram nvrtcCreateProgram
#define gpuRtcCompileProgram nvrtcCompileProgram
#define gpuRtcGetProgramLogSize nvrtcGetProgramLogSize
#define gpuRtcGetProgramLog nvrtcGetProgramLog
#define gpuRtcGetCodeSize nvrtcGetPTXSize
#define gpuRtcGetCode nvrtcGetPTX
#define gpuRtcDestroyProgram nvrtcDestroyProgram
#define gpuModuleLoadData(m, p) (cuModuleLoadData(m, p) == CUDA_SUCCESS ? cudaSuccess : cudaErrorUnknown)
#define gpuModuleUnload(m) (cuModuleUnload(m) == CUDA_SUCCESS ? cudaSuccess : cudaErrorUnknown)
#define gpuModuleGetFunction(f, m, n) (cuModuleGetFunction(f, m, n) == CUDA_SUCCESS ? cudaSuccess : cudaErrorUnknown)
#define gpuModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, sm, st, args, ex) \
    (cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sm, (CUstream)(st), args, ex) == CUDA_SUCCESS ? cudaSuccess : cudaErrorUnknown)
#define gpuStreamIsCapturing cudaStreamIsCapturing
#define gpuGetDevice cudaGetDevice
#define gpuRuntimeGetVersion cudaRuntimeGetVersion
#define gpuDeviceGetMPCount(out, dev) cudaDeviceGetAttribute(out, cudaDevAttrMultiProcessorCount, dev)
#define gpuSuccess cudaSuccess
#define gpuGetErrorString cudaGetErrorString
#define gpuGetLastError cudaGetLastError
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuHostAlloc(p, n) cudaMallocHost(p, n)
#define gpuFreeHost cudaFreeHost
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuMemsetAsync cudaMemsetAsync
#define gpuMemset cudaMemset
#define SHFL_XOR(v, o) __shfl_xor_sync(0xffffffffu, v, o, WARP_SIZE)
#define SHFL_DOWN(v, o) __shfl_down_sync(0xffffffffu, v, o, WARP_SIZE)
#define SHFL_UP(v, o) __shfl_up_sync(0xffffffffu, v, o, WARP_SIZE)
#define SHFL_IDX(v, l) __shfl_sync(0xffffffffu, v, l, WARP_SIZE)
#define BALLOT_32(p) ((uint32_t)__ballot_sync(0xffffffffu, p))
#define ANY_32(p) (__any_sync(0xffffffffu, p))
#define SYNC_WARP() __syncwarp()
#define gpuMemcpyToSymbol cudaMemcpyToSymbol
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define gpuStreamCreate(s) cudaStreamCreateWithFlags(s, cudaStreamNonBlocking)
#define gpuStreamCreatePrio(s, p) cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, p)
#define gpuStreamPriorityRange cudaDeviceGetStreamPriorityRange
#define gpuStreamDestroy cudaStreamDestroy
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuStreamWaitEvent(s, e) cudaStreamWaitEvent(s, e, 0)
#define gpuEventCreate(e) cudaEventCreateWithFlags(e, cudaEventDisableTiming)
#define gpuEventCreateTimed cudaEventCreate
#define gpuEventRecord cudaEventRecord
#define gpuEventSynchronize cudaEventSynchronize
#define gpuEventQuery cudaEventQuery
#define gpuEventElapsedTime cudaEventElapsedTime
#define gpuEventDestroy cudaEventDestroy
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuStreamBeginCapture(s) cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)
#define gpuStreamEndCapture cudaStreamEndCapture
#define gpuGraphInstantiate(e, g) cudaGraphInstantiate(e, g, 0)
#define gpuGraphLaunch cudaGraphLaunch
#define gpuGraphDestroy cudaGraphDestroy
#define gpuGraphExecDestroy cudaGraphExecDestroy
#define blasCreate cublasCreate
#define blasSetStream cublasSetStream
#define blasSgemm cublasSgemm
#define blasSgemmStridedBatched cublasSgemmStridedBatched
#define BLAS_OP_N CUBLAS_OP_N
#define BLAS_OP_T CUBLAS_OP_T
#define BLAS_OK CUBLAS_STATUS_SUCCESS
#define WARP_SIZE 32
#endif

[[noreturn]] static inline void gpu_die(const char* file, int line, const char* kind, const char* msg,
                                       const char* hint) {
    fprintf(stderr, "%s:%d %s error%s%s\n%s", file, line, kind, msg ? " " : "", msg ? msg : "", hint ? hint : "");
    fflush(stdout);
    fflush(stderr);
    _exit(1);
}

#define GPU_CHECK(x)                                                                                                  \
    do {                                                                                                              \
        gpuError_t err = (x);                                                                                         \
        if (err != gpuSuccess)                                                                                        \
            gpu_die(__FILE__, __LINE__, "GPU", gpuGetErrorString(err),                                                \
                    "hint: verify a GPU driver/device is available (check 'nvidia-smi' or 'rocminfo'), "             \
                    "or use CPU-only flags (--help, --list-envs, --dump-config)\n");                                  \
    } while (0)

#define BLAS_CHECK(x)                                                          \
    do {                                                                       \
        if ((x) != BLAS_OK) gpu_die(__FILE__, __LINE__, "BLAS", NULL, NULL);   \
    } while (0)
