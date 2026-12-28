/*
 * Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cstddef>
#include <memory>
#include <type_traits>
#include <vector>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <atomic>

#include <sycl/sycl.hpp>

#define warpSize (item.get_sub_group().get_max_local_range()[0])

using cudaError_t = int;
constexpr int cudaSuccess = 0;
constexpr int cudaErrorMemoryAllocation = 2;
inline unsigned int __activemask() { return 0; }
// Sticky launch error, set by gpu4pyscf_detail::launch_kernel when a launch
// is rejected (bad shared-memory size, synchronous sycl::exception), so the
// CUDA-style `err = cudaGetLastError(); if (err != cudaSuccess)` checks at
// call sites see SYCL launch failures. Asynchronous kernel faults are not
// reported here.
constexpr int cudaErrorInvalidConfiguration = 9;
inline thread_local int gpu4pyscf_last_launch_error = 0;
inline thread_local char gpu4pyscf_last_launch_error_msg[512] = "no error";
inline int cudaGetLastError() {
  int e = gpu4pyscf_last_launch_error;
  gpu4pyscf_last_launch_error = 0;
  return e;
}
inline int cudaPeekAtLastError() { return gpu4pyscf_last_launch_error; }
inline void checkCudaErrors(int) { }
inline const char* cudaGetErrorString(int e) {
  if (e == cudaErrorMemoryAllocation) return "device memory allocation failed";
  return e == 0 ? "no error" : gpu4pyscf_last_launch_error_msg;
}

#define cudaGetDevice(ptr) (syclGetDevice(ptr))

#if defined(__SYCL_DEVICE_ONLY__)
#define printf(...) sycl::ext::oneapi::experimental::printf(__VA_ARGS__)
#endif

extern "C" {
  SYCL_EXTERNAL unsigned __attribute__((overloadable)) intel_get_slice_id(void);
  SYCL_EXTERNAL unsigned __attribute__((overloadable)) intel_get_subslice_id(void);
  SYCL_EXTERNAL unsigned __attribute__((overloadable)) intel_get_eu_id(void);
}
inline void __trap() { __builtin_trap(); }

enum cudaFuncAttribute {
  cudaFuncAttributeMaxDynamicSharedMemorySize = 0,
  cudaFuncAttributePreferredSharedMemoryCarveout = 1,
};

enum cudaFuncCache {
  cudaFuncCachePreferNone   = 0,
  cudaFuncCachePreferShared = 1,
  cudaFuncCachePreferL1     = 2,
  cudaFuncCachePreferEqual  = 3
};

#ifndef cudaFuncSetAttribute
#define cudaFuncSetAttribute(...) (cudaSuccess)
#endif

#ifndef cudaFuncSetCacheConfig
#define cudaFuncSetCacheConfig(...) (cudaSuccess)
#endif

#define CUDA_VERSION 12040
#define __maxnreg__(x)

#define __global__ __attribute__((always_inline))
// Overridable so a library can opt out of forced inlining of device helpers
// (CUDA's __device__ does not force inlining; the IGC compile time of
// fully flattened kernels grows steeply).
#ifndef GPU4PYSCF_DEVICE_ATTR
//#define GPU4PYSCF_DEVICE_ATTR __attribute__((always_inline))
#define GPU4PYSCF_DEVICE_ATTR
#endif
#define __device__ GPU4PYSCF_DEVICE_ATTR
#define __forceinline__ inline __attribute__((always_inline))
#define __host__ __attribute__((always_inline))
#define __constant__ inline constexpr

using cudaStream_t = sycl::queue&;
namespace syclex = sycl::ext::oneapi;
using float2 = sycl::float2;
using double2 = sycl::double2;

#define rnorm3d(d1,d2,d3) (1 / sycl::length(sycl::double3((d1), (d2), (d3))))
#define norm3d(d1,d2,d3) (sycl::length(sycl::double3((d1), (d2), (d3))))
// Kernel launches use 3D nd_ranges. Retrieve the current work-item so device
// helpers can call the barrier without declaring a local variable named item.
#define __syncthreads() \
    (sycl::group_barrier(syclex::this_work_item::get_nd_item<3>().get_group()))
static inline int __syncthreads_or(int predicate) {
  auto group = syclex::this_work_item::get_nd_item<3>().get_group();
  sycl::group_barrier(group);
  return sycl::any_of_group(group, predicate != 0);
}
#define __syncwarps() (sycl::group_barrier(item.get_sub_group()))
#define __threadfence_block() (sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::work_group))
// Optional 4th arg (width) is accepted for CUDA parity; callers pass warpSize,
// which equals the full sub-group here.
#define __shfl_down_sync(mask, val, delta, ...) (sycl::shift_group_left((item.get_sub_group()), (val), (delta)))
#define __ballot_sync(mask, predicate) (sycl::reduce_over_group(item.get_sub_group(), (predicate) ? (0x1 << item.get_sub_group().get_local_linear_id()) : 0, sycl::plus<>()))
#define __popc(x) (sycl::popcount(x))

template <typename T> __attribute__((always_inline)) auto ceil(T x) { return sycl::ceil(x); }
template <typename T> __attribute__((always_inline)) auto ceilf(T x) { return sycl::ceil(x); }
template <typename T> __attribute__((always_inline)) auto sqrtf(T x) { return sycl::sqrt(x); }
template <typename T> __attribute__((always_inline)) auto sqrt(T x) { return sycl::sqrt(x); }
template <typename T> __attribute__((always_inline)) auto rsqrt(T x) { return sycl::rsqrt(x); }
template <typename T> __attribute__((always_inline)) auto min(T x, T y) { return sycl::min(x, y); }
template <typename T> __attribute__((always_inline)) auto max(T x, T y) { return sycl::max(x, y); }
template <typename T> __attribute__((always_inline)) auto exp(T x) { return sycl::exp(x); }
template <typename T> __attribute__((always_inline)) auto expf(T x) { return sycl::exp(x); }
template <typename T> __attribute__((always_inline)) auto fabs(T x) -> std::enable_if_t<std::is_same_v<T, double>, double> { return sycl::fabs(x); }
template <typename T> __attribute__((always_inline)) auto fabsf(T x) -> std::enable_if_t<std::is_same_v<T, float>, float> { return sycl::fabs(x); }
template <typename T> __attribute__((always_inline)) auto erf(T x) { return sycl::erf(x); }
template <typename T> __attribute__((always_inline)) auto floor(T x) { return sycl::floor(x); }
template <typename T> __attribute__((always_inline)) auto floorf(T x) { return sycl::floor(x); }
template <typename T> __attribute__((always_inline)) auto pow(T x, int n) { return sycl::pown(x, n); }
template <typename T, typename U> __attribute__((always_inline)) auto pow(T x, U n) { return sycl::pow(x, n); }
template <typename T> __attribute__((always_inline)) typename std::enable_if<std::is_same<T, float>::value, float>::type logf(T x) { return sycl::log(x); }
template <typename T> __attribute__((always_inline)) auto log(T x) { return sycl::log(x); }
template <typename T> __attribute__((always_inline)) void sincos(T x, T* sptr, T* cptr) { *sptr = sycl::sincos(x, cptr); }
#ifndef NAN
#define NAN std::numeric_limits<float>::quiet_NaN()
#endif

namespace constants {
    constexpr double pi = 3.141592653589793238462643383279502884;
}
#ifndef M_PI
#define M_PI constants::pi
#endif

namespace compat {
  struct double3 {
    double x, y, z;
    constexpr double3() : x(0.0), y(0.0), z(0.0) {}
    constexpr double3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
  };
}
using double3 = compat::double3;

template <typename T1, typename T2>
static inline T1
atomicAdd(T1* addr, const T2 val) {
    sycl::atomic_ref<T1,
        sycl::memory_order::acq_rel,
        sycl::memory_scope::device,
        sycl::access::address_space::generic_space> atom(*(addr));
    return atom.fetch_add(static_cast<T1>((val)));
}
template <typename T1, typename T2>
static inline T1
atomicMax(T1* addr, const T2 val) {
    sycl::atomic_ref<T1,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::generic_space> atom(*(addr));
    return atom.fetch_max(static_cast<T1>((val)));
}
template <typename T>
static inline typename std::enable_if<std::is_integral<T>::value, T>::type
atomicOr(T* addr, const T val) {
    sycl::atomic_ref<T,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::generic_space> atom(*(addr));
    return atom.fetch_or((val));
}

template <class T>
using sycl_device_global = sycl::ext::oneapi::experimental::device_global<T>;

#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20230200
#define GPU4PYSCF_IMPL_SYCL_GET_MULTI_PTR(accessor) \
  accessor.get_multi_ptr<sycl::access::decorated::no>().get()
#else
#define GPU4PYSCF_IMPL_SYCL_GET_MULTI_PTR(accessor) accessor.get_pointer()
#endif

// =====================================================================
// Queue management — DECLARATIONS ONLY
//
// Implementation lives in sycl_api_python.cpp, compiled into ONE .so
// (libgsycl.so).  All other .so files (libgdft, libgint, ...) link
// against libgsycl.so so the process has exactly ONE sycl::queue* per
// device.
//
// Ownership model: Python owns the queues.  On `import cupy`,
// cupy/cuda.py creates one in-order dpctl.SyclQueue per GPU and calls
// sycl_set_queue_ptr(device_id, q.addressof_ref()) for each.  C++ never
// creates queues and never enumerates devices — Python is authoritative.
//
// Contract for C++ callers: sycl_get_queue_ptr() will throw if called
// before Python has registered a queue for the current device.  In
// practice this means any C++ path reachable from Python is safe, since
// `import cupy` runs first; standalone C++ test binaries must call
// sycl_set_queue_ptr() themselves.
//
// Thread safety: g_current_device is std::atomic — any thread can read
// the current device id.  sycl_set_device() / sycl_set_queue_ptr() are
// serialised by an internal mutex.
// =====================================================================

extern "C" {
  int   sycl_get_device_id();
  void* sycl_get_queue_ptr();
  void* sycl_get_queue_ptr_for(int device_id);
  void  sycl_set_queue_ptr(int device_id, void* queue_ptr);
  void  sycl_set_device(int device_id);
}

// Convenience: return typed sycl::queue* for C++ callers
static inline sycl::queue* sycl_get_queue() {
  return static_cast<sycl::queue*>(sycl_get_queue_ptr());
}

static inline int syclGetDevice(int* id) {
  *id = sycl_get_device_id();
  return 0;
}

static inline void syclSetDevice(int id) {
  sycl_set_device(id);
}

// --- CUDA-compat device-property helpers ---

struct cudaDeviceProp {
  int multiProcessorCount;
};

static inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int /*device*/) {
  prop->multiProcessorCount = static_cast<int>(
    sycl_get_queue()->get_device().get_info<sycl::info::device::max_compute_units>());
  return cudaSuccess;
}

enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount };

static inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr /*attr*/, int /*device*/) {
  *value = static_cast<int>(
    sycl_get_queue()->get_device().get_info<sycl::info::device::max_compute_units>());
  return cudaSuccess;
}

// --- CUDA-compat memory helpers (use current thread's queue) ---

static inline cudaError_t cudaMalloc(void** ptr, size_t size) {
  *ptr = sycl::malloc_device(size, *sycl_get_queue());
  return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}

static inline void cudaFree(void* ptr) {
  sycl::free(ptr, *(sycl_get_queue()));
}

// Like CUDA's cudaMemset on device memory: asynchronous to the host and
// ordered on the (in-order) queue before later kernels. No wait: every
// caller zeroes a device task counter or output buffer that only later
// work on the same queue reads, and a wait here drained the whole queue
// before each launch.
static inline void cudaMemset(void* ptr, int val, size_t size) {
  sycl_get_queue()->memset(ptr, static_cast<unsigned char>(val), size);
}

// Async variant: on SYCL the queue is in-order, so submitting on the given
// stream has exactly CUDA's async-on-stream ordering semantics.
static inline cudaError_t cudaMemsetAsync(void* ptr, int val, size_t size,
                                          cudaStream_t stream) {
  stream.memset(ptr, static_cast<unsigned char>(val), size);
  return cudaSuccess;
}
static inline cudaError_t cudaMemsetAsync(void* ptr, int val, size_t size) {
  return cudaMemsetAsync(ptr, val, size, *sycl_get_queue());
}

static inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  stream.wait();
  return cudaSuccess;
}
static inline cudaError_t cudaStreamSynchronize() {
  return cudaStreamSynchronize(*sycl_get_queue());
}

// --- CUDA-compat 2D memcpy + zero-copy helpers ---
// Same names and signatures as the CUDA runtime, so .cu files call the
// plain CUDA API with no ifdefs and no invented wrapper names.

enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4
};

static inline cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch,
                                            const void *src, size_t spitch,
                                            size_t width, size_t height,
                                            cudaMemcpyKind kind,
                                            cudaStream_t stream) {
  (void)kind; // ext_oneapi_memcpy2d is direction-agnostic for USM pointers
  stream.ext_oneapi_memcpy2d(dst, dpitch, src, spitch, width, height);
  return cudaSuccess;
}

// Mirror the CUDA headers, where the async copy defaults to stream 0.
static inline cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch,
                                            const void *src, size_t spitch,
                                            size_t width, size_t height,
                                            cudaMemcpyKind kind) {
  return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind,
                           *sycl_get_queue());
}

// 1D async copy: enqueued on the given stream (in-order queue => ordered
// with respect to everything else on that queue), returns immediately.
static inline cudaError_t cudaMemcpyAsync(void* dst, const void* src,
                                          size_t count, cudaMemcpyKind kind,
                                          cudaStream_t stream) {
  (void)kind; // USM pointers: direction is implicit in the addresses
  stream.memcpy(dst, src, count);
  return cudaSuccess;
}
static inline cudaError_t cudaMemcpyAsync(void* dst, const void* src,
                                          size_t count, cudaMemcpyKind kind) {
  return cudaMemcpyAsync(dst, src, count, kind, *sycl_get_queue());
}

static inline cudaError_t cudaHostGetDevicePointer(void **pDevice, void *hHost,
                                                   unsigned int /*flags*/) {
  // Host USM allocations are directly device-accessible; no mapping needed.
  *pDevice = hHost;
  return cudaSuccess;
}
// Typed overload, as in the CUDA runtime API (cuda_runtime.h template).
template <class T>
static inline cudaError_t cudaHostGetDevicePointer(T **pDevice, void *hHost,
                                                   unsigned int flags) {
  return cudaHostGetDevicePointer((void **)pDevice, hHost, flags);
}

// __constant__ tables are device_globals on SYCL; same call as CUDA.
template <class T>
static inline cudaError_t cudaMemcpyToSymbol(sycl_device_global<T> &symbol,
                                             const void *src, size_t count,
                                             size_t offset = 0,
                                             cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
  (void)kind;
  sycl_get_queue()->memcpy(symbol, src, count, offset).wait();
  return cudaSuccess;
}

// Async variant: enqueued on the given stream, not waited on (in-order queue
// keeps it ordered with respect to later work on the same queue).
template <class T>
static inline cudaError_t cudaMemcpyToSymbolAsync(sycl_device_global<T> &symbol,
                                                   const void *src, size_t count,
                                                   size_t offset,
                                                   cudaMemcpyKind kind,
                                                   cudaStream_t stream) {
  (void)kind;
  stream.memcpy(symbol, src, count, offset);
  return cudaSuccess;
}
template <class T>
static inline cudaError_t cudaMemcpyToSymbolAsync(sycl_device_global<T> &symbol,
                                                   const void *src, size_t count,
                                                   size_t offset = 0,
                                                   cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
  return cudaMemcpyToSymbolAsync(symbol, src, count, offset, kind,
                                 *sycl_get_queue());
}

static inline cudaError_t cudaDeviceSynchronize() {
  sycl_get_queue()->wait();
  return cudaSuccess;
}
