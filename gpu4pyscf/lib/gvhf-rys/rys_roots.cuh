#pragma once

#define MAX_ORDER       9
#define DEGREE          13
#define DEGREE1         (DEGREE+1)
#define INTERVAL        2.5
#define INTERVALS       40

#include "gpu_compat.h"

static_assert(DEGREE1 % 2 == 0, "ROOT_RW_DATA double2 layout requires even DEGREE1");

#ifdef USE_SYCL
#include "rys_roots_dat.cu"
static inline double2 rys_ldg_d2(const double2 *p) { return *p; }
#else
extern DEVICE_CONST double ROOT_SMALLX_R0[];
extern DEVICE_CONST double ROOT_SMALLX_R1[];
extern DEVICE_CONST double ROOT_SMALLX_W0[];
extern DEVICE_CONST double ROOT_SMALLX_W1[];
extern DEVICE_CONST double ROOT_LARGEX_R_DATA[];
extern DEVICE_CONST double ROOT_LARGEX_W_DATA[];
extern DEVICE_CONST double ROOT_RW_DATA[];
__device__ __forceinline__ static double2 rys_ldg_d2(const double2 *p) { return __ldg(p); }
#endif
