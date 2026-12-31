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

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// General Ozaki-II (Chinese Remainder Theorem, CRT) INT8 Tensor Core Engine
//
// Parameters:
//   S (num_moduli) : number of pairwise coprime CRT moduli (supported: 7..15).
//                    Each additional modulus increases b by ~4 bits (~16x
//                    smaller error) at a linear cost of one INT8 GEMM.
//   b              : number of retained mantissa bits per operand (analogous
//                    to cuBLAS/cuEST mantissa bit count), after row-wise L2
//                    norm scaling (independent of contraction length K).
//
// Supported S -> b mapping:
//  S |  b | decimal digits
// ---+----+---------------
//  7 | 26 |           7.83  (above FP32: 24-bit significand, 7.22 digits)
//  8 | 30 |           9.03
//  9 | 34 |          10.24
// 10 | 38 |          11.44
// 11 | 42 |          12.64
// 12 | 45 |          13.55
// 13 | 49 |          14.75
// 14 | 53 |          15.95  (full FP64: 53-bit significand, 15.95 digits)
// 15 | 56 |          16.86  (full FP64 + 3 guard bits)
// ============================================================================
//
// Error against FP64 for each element C_ij = <a_i, b_j> (contraction length K):
//   Worst-case quantization bound : |C_hat_ij - C_ij| <= (2 * sqrt(K) * 2^(-b) + K * 2^(-2*b)) * ||a_i||_2 * ||b_j||_2
//   Typical (RMS) error    : RMS(|C_hat_ij - C_ij|) ~ sqrt(1/6) * 2^(-b) * ||a_i||_2 * ||b_j||_2

#define OZAKI2_MIN_MODULI 7
#define OZAKI2_MAX_MODULI 15
#define OZAKI2_QUANTIZATION_N_MODULI_PER_GROUP 3
#define OZAKI2_QUANTIZATION_N_GROUPS (((OZAKI2_MAX_MODULI) - 1 + (OZAKI2_QUANTIZATION_N_MODULI_PER_GROUP) - 1) / (OZAKI2_QUANTIZATION_N_MODULI_PER_GROUP)) // = 5

// Sentinel exponent for all-zero or out-of-bounds padded rows (below FP64 min exponent -1074)
#define OZAKI2_EXP_FOR_ZERO (-10000)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define NVIDIA_TENSOR_CORE_AVAILABLE 1
#else
#define NVIDIA_TENSOR_CORE_AVAILABLE 0
#endif


// Portable unsigned 128-bit integer represented as two 64-bit words: value = hi * 2^64 + lo.
struct uint128_t
{
    uint64_t lo;
    uint64_t hi;
};

__device__ __forceinline__ bool uint128_ge(uint128_t a, uint128_t b)
{
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo);
}

__device__ __forceinline__ bool uint128_gt(uint128_t a, uint128_t b)
{
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

__device__ __forceinline__ uint128_t uint128_add(uint128_t a, uint128_t b)
{
    uint64_t lo = a.lo + b.lo;
    uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
    return {lo, a.hi + b.hi + carry};
}

__device__ __forceinline__ uint128_t uint128_sub(uint128_t a, uint128_t b)
{
    uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    return {a.lo - b.lo, a.hi - b.hi - borrow};
}

__device__ __forceinline__ uint128_t uint128_shift_left(uint128_t a, int shift)
{
    if (shift == 0) {
        return a;
    }
    return {a.lo << shift, (a.hi << shift) | (a.lo >> (64 - shift))};
}

// Multiply 128-bit integer a by 32-bit unsigned integer u (assumes a * u < 2^128).
__device__ __forceinline__ uint128_t uint128_mul_u32(uint128_t a, uint32_t u)
{
    uint64_t lo0 = (uint64_t)(uint32_t)a.lo * (uint64_t)u;
    uint64_t lo1 = (uint64_t)(uint32_t)(a.lo >> 32) * (uint64_t)u + (lo0 >> 32);
    uint64_t product_lo = (lo0 & 0xFFFFFFFFULL) | (lo1 << 32);
    uint64_t product_hi = (lo1 >> 32) + a.hi * (uint64_t)u;
    return {product_lo, product_hi};
}

// Correctly rounded (IEEE-754 round-to-nearest-even) conversion of unsigned 128-bit integer to double.
__device__ __forceinline__ double uint128_to_double(uint128_t x)
{
    if (x.hi == 0ULL) {
        return (double)x.lo;
    }
    int leading_zero_count = __clzll(x.hi);
    int bit_shift = 64 - leading_zero_count; // 1..64
    uint64_t top64;
    if (bit_shift == 64) {
        top64 = x.hi | ((x.lo != 0ULL) ? 1ULL : 0ULL);
    } else {
        uint64_t sticky = ((x.lo << (64 - bit_shift)) != 0ULL) ? 1ULL : 0ULL;
        top64 = (x.hi << (64 - bit_shift)) | (x.lo >> bit_shift) | sticky;
    }
    return ldexp((double)top64, bit_shift);
}


__device__ static constexpr int crt_moduli[OZAKI2_MAX_MODULI] = {
    256, 255, 253, 251, 247, 241, 239, 233,
    229, 227, 223, 217, 211, 199, 197
};

// CRT modular inverse weights, indexed directly by S (0..6 unused/sentinel, 7..15 supported).
// For each S in [7, 15] and s in [0, S), with P_S = prod_{k=0..S-1} p_k:
//   crt_weight_factor[S][s] = (P_S / p_s)^(-1) mod p_s
__device__ static constexpr int crt_weight_factor[OZAKI2_MAX_MODULI + 1][OZAKI2_MAX_MODULI] = {
    {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1},                               // S=0..6 (unused)
    {201, 214, 195, 168, 36, 149, 41, 0, 0, 0, 0, 0, 0, 0, 0},              // S=7
    {225, 83, 180, 158, 68, 132, 33, 115, 0, 0, 0, 0, 0, 0, 0},             // S=8
    {77, 242, 119, 221, 106, 230, 164, 146, 161, 0, 0, 0, 0, 0, 0},         // S=9
    {15, 46, 83, 64, 217, 18, 66, 131, 34, 54, 0, 0, 0, 0, 0},              // S=10
    {209, 142, 90, 177, 63, 240, 205, 150, 147, 100, 163, 0, 0, 0, 0},      // S=11
    {185, 211, 124, 76, 72, 231, 45, 78, 45, 217, 10, 149, 0, 0, 0},        // S=12
    {195, 1, 238, 224, 245, 161, 24, 60, 112, 29, 185, 156, 46, 0, 0},      // S=13
    {37, 214, 183, 15, 175, 197, 95, 149, 210, 153, 206, 136, 172, 142, 0}, // S=14
    {225, 137, 191, 181, 120, 1, 140, 80, 65, 63, 95, 80, 48, 128, 91}      // S=15
};

// Precomputed magic multipliers ceil(2^38 / p) for division-free 32-bit modulo
__device__ static constexpr int crt_mod_operation_magic_multiplier_32[OZAKI2_MAX_MODULI] = {
    1073741825, 1077952577, 1086473941, 1095131104,
    1112866021, 1140572228, 1150116766, 1179733507,
    1200340205, 1210915890, 1232636355, 1266718466,
    1302738896, 1381296015, 1395319325
};

// Retained mantissa bit-width per operand for each S (same as 'b' in the header comments)
static constexpr int crt_mantissa_bits[OZAKI2_MAX_MODULI + 1] = {
    -1, -1, -1, -1, -1, -1, -1, // S=0..6 (unused)
    26, 30, 34, 38, 42, 45, 49, 53, 56
};

// 32-bit magic multipliers ceil(2^32 / p_s) for fast_mod_centered_i32 on |group remainder| < 2^26.
__device__ static constexpr int crt_mod_magic_32[OZAKI2_MAX_MODULI] = {
    16777216, 16843010, 16976156, 17111424, 17388532,
    17821441, 17970575, 18433336, 18755316, 18920561,
    19259943, 19792476, 20355296, 21582751, 21801865
};

// Hierarchical quantization tables: pack the 14 odd moduli (s = 1..14) into 5 groups of up to 3 moduli,
// with group products Q_g = prod_{s in group g} p_s < 2^24 and 64-bit magic multipliers ceil(2^64 / Q_g).
// Math: To feed INT8 Tensor Cores in Ozaki-II, each FP64 value is first rounded to a 64-bit integer
//   q = round(v * scale) (up to 56 bits for S=15), and then split into S small int8 residues (q mod p_s).
//   Modulus s = 0 (p_0 = 256) is just the low 8 bits (q & 0xFF). For the 14 odd moduli p_s, since p_s
//   divides its 3-modulus group product Q_g, we have the exact identity: (q mod Q_g) mod p_s == q mod p_s.
// Reason: On GPUs, 64-bit __mul64hi is emulated using multiple 32-bit IMAD instructions, whereas 32-bit
//   __mulhi is a single native instruction. Reducing int64 q modulo the 14 odd moduli directly requires
//   14 expensive __mul64hi calls per element. Reducing q modulo the 5 group products Q_g < 2^24 first
//   cuts __mul64hi calls from 14 to 5 (2.8x fewer) and shrinks q into a small 32-bit group remainder
//   (|r_g| < 2^26), from which all 14 individual int8 residues (r_g mod p_s) are extracted via fast 32-bit __mulhi.
__device__ static constexpr int crt_quantization_moduli_group_Q[OZAKI2_QUANTIZATION_N_GROUPS] = {
    16193265, 14226953, 12112039, 10210501, 39203
};
__device__ static constexpr long long crt_quantization_moduli_group_magic_64[OZAKI2_QUANTIZATION_N_GROUPS] = {
    1139161501632LL, 1296605399183LL, 1523008972619LL, 1806644362869LL, 470544194926653LL
};

// Exact 128-bit CRT tables: P = prod_{s=0}^{S-1} p_s and P_s = P / p_s (lo/hi 64-bit words).
// For all S in [7, 15], P < 2^117 and S * P < 2^121 < 2^128, so all CRT calculations never overflow 128 bits.
__device__ static constexpr uint128_t crt_P[OZAKI2_MAX_MODULI + 1] = {
    {0ULL, 0ULL}, // S=0
    {0ULL, 0ULL}, // S=1
    {0ULL, 0ULL}, // S=2
    {0ULL, 0ULL}, // S=3
    {0ULL, 0ULL}, // S=4
    {0ULL, 0ULL}, // S=5
    {0ULL, 0ULL}, // S=6
    {58977489938315520ULL, 0ULL}, // S=7
    {13741755155627516160ULL, 0ULL}, // S=8
    {10915438108077425920ULL, 170ULL}, // S=9
    {5940744656495767296ULL, 38724ULL}, // S=10
    {15067229165177942272ULL, 8635523ULL}, // S=11
    {4515027797022836992ULL, 1873908668ULL}, // S=12
    {11886917412631472896ULL, 395394728999ULL}, // S=13
    {4313323678840499456ULL, 78683551070929ULL}, // S=14
    {1174537340939018496ULL, 15500659560973059ULL}, // S=15
};

__device__ static constexpr uint128_t crt_P_s[OZAKI2_MAX_MODULI + 1][OZAKI2_MAX_MODULI] = {
    {{0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{230380820071545ULL, 0ULL}, {231284274267904ULL, 0ULL}, {233112608451840ULL, 0ULL}, {234970079435520ULL, 0ULL}, {238775262908160ULL, 0ULL}, {244719875262720ULL, 0ULL}, {246767740327680ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{53678731076669985ULL, 0ULL}, {53889235904421632ULL, 0ULL}, {54315237769278720ULL, 0ULL}, {54748028508476160ULL, 0ULL}, {55634636257601280ULL, 0ULL}, {57019730936213760ULL, 0ULL}, {57496883496349440ULL, 0ULL}, {58977489938315520ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{12292429416557426565ULL, 0ULL}, {12340635022112553728ULL, 0ULL}, {12438189449164826880ULL, 0ULL}, {12537298528441040640ULL, 0ULL}, {12740331702990693120ULL, 0ULL}, {13057518384392951040ULL, 0ULL}, {13166786320664021760ULL, 0ULL}, {13505845195874254080ULL, 0ULL}, {13741755155627516160ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{4923122428393536239ULL, 151ULL}, {15865794889407402240ULL, 151ULL}, {1117161682854304512ULL, 153ULL}, {5168178604845276416ULL, 154ULL}, {14363221080197286144ULL, 156ULL}, {12577621463671627520ULL, 160ULL}, {487954849785577728ULL, 162ULL}, {3667343227670107904ULL, 166ULL}, {1878671870531945216ULL, 169ULL}, {10915438108077425920ULL, 170ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{9498401182895035953ULL, 33732ULL}, {14744142259326340864ULL, 33864ULL}, {9319382318285735168ULL, 34132ULL}, {8805696310504440576ULL, 34404ULL}, {11711576132242380544ULL, 34961ULL}, {904487194921091328ULL, 35832ULL}, {16580211133636075264ULL, 36131ULL}, {6160800527213791488ULL, 37062ULL}, {13115457507013647616ULL, 37709ULL}, {17619224445314718464ULL, 38041ULL}, {5940744656495767296ULL, 38724ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{13564464506462572425ULL, 7319955ULL}, {8192145522063537920ULL, 7348661ULL}, {11610859033663405312ULL, 7406753ULL}, {10821459787379788544ULL, 7465771ULL}, {14208082598388006656ULL, 7586674ULL}, {11806280560781302016ULL, 7775554ULL}, {790721625665767168ULL, 7840622ULL}, {8728141098305036544ULL, 8042526ULL}, {5255691670690583808ULL, 8183007ULL}, {4895681375416722176ULL, 8255104ULL}, {16316249373622441728ULL, 8403177ULL}, {15067229165177942272ULL, 8635523ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{2856679438622281195ULL, 1544510660ULL}, {12995506300418200832ULL, 1550567564ULL}, {14921038373317707520ULL, 1562825015ULL}, {14378494070860534016ULL, 1575277804ULL}, {9532888318922042624ULL, 1600788376ULL}, {814748374065257216ULL, 1640642029ULL}, {821566352090907904ULL, 1654371251ULL}, {15410108445117100800ULL, 1696973085ULL}, {2146298093140086528ULL, 1726614537ULL}, {18417846158903040256ULL, 1741826999ULL}, {11634220124358604032ULL, 1773070533ULL}, {6345373174502941440ULL, 1822095525ULL}, {4515027797022836992ULL, 1873908668ULL}, {0ULL, 0ULL}, {0ULL, 0ULL}},
    {{15076886074547409325ULL, 307357621370ULL}, {3561583463884739328ULL, 308562945376ULL}, {17807584496695537920ULL, 311002178145ULL}, {2074988676265768704ULL, 313480283151ULL}, {15476879947112217344ULL, 318556886926ULL}, {14560973849309773056ULL, 326487763779ULL}, {15917751476414259968ULL, 329219878957ULL}, {4452064342517490944ULL, 337697644081ULL}, {2838206839557531904ULL, 343596292886ULL}, {12696059027213790976ULL, 346623572999ULL}, {9366795533668250368ULL, 352841036192ULL}, {8350664713835836672ULL, 362597009543ULL}, {13046816069486083840ULL, 372907824980ULL}, {11886917412631472896ULL, 395394728999ULL}, {0ULL, 0ULL}},
    {{220760818601826849ULL, 60549451410051ULL}, {655667584330686208ULL, 60786900239110ULL}, {3212771844206163200ULL, 61267429094755ULL}, {2944399602746299136ULL, 61755615780769ULL}, {5232577419030800128ULL, 62755706724587ULL}, {9266516889044791552ULL, 64318089464618ULL}, {18297292396694990592ULL, 64856316154698ULL}, {10059704011596790016ULL, 66526435884004ULL}, {5724425181547236608ULL, 67688469698572ULL}, {10813178410327354112ULL, 68284843880938ULL}, {584312761690160896ULL, 69509684129924ULL}, {3320726065509730560ULL, 71431610880060ULL}, {6125339443130841856ULL, 73462841521199ULL}, {17432977000996656896ULL, 77892761612929ULL}, {4313323678840499456ULL, 78683551070929ULL}},
};


// Standalone warp-level 4x (8x8) shared-memory matrix load.
// Uses PTX ldmatrix on NVIDIA SM >= 80, and a portable warp-shuffle fallback elsewhere.
__device__ __forceinline__ void ldmatrix_m8n8_x4_shared_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr
)
{
#if NVIDIA_TENSOR_CORE_AVAILABLE
    uint32_t smem_address = __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_address));
#else
    int tid_in_warp = threadIdx.x & 31; // threadIdx.x % 32
    int row = tid_in_warp >> 2;         // tid_in_warp / 4
    int col = tid_in_warp & 3;          // tid_in_warp % 4
    unsigned long long smem_address = (unsigned long long)smem_ptr;
    const uint32_t* p0 = (const uint32_t*)__shfl_sync(0xffffffff, smem_address, row, 32);
    const uint32_t* p1 = (const uint32_t*)__shfl_sync(0xffffffff, smem_address, row + 8, 32);
    const uint32_t* p2 = (const uint32_t*)__shfl_sync(0xffffffff, smem_address, row + 16, 32);
    const uint32_t* p3 = (const uint32_t*)__shfl_sync(0xffffffff, smem_address, row + 24, 32);
    r0 = p0[col];
    r1 = p1[col];
    r2 = p2[col];
    r3 = p3[col];
#endif
}

#if !NVIDIA_TENSOR_CORE_AVAILABLE
// Helper for portable 4-element packed int8 dot product (exact fallback for dp4a/mma)
__device__ __forceinline__ int dot4_s8(uint32_t a, uint32_t b)
{
    int sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int8_t va = (int8_t)((a >> (i * 8)) & 0xFF); // extract byte i: (a / 256^i) % 256 as signed int8
        int8_t vb = (int8_t)((b >> (i * 8)) & 0xFF); // extract byte i: (b / 256^i) % 256 as signed int8
        sum += (int)va * (int)vb;
    }
    return sum;
}
#endif

// Standalone warp-level INT8 Tensor Core MMA (m16n8k32, INT32 accumulation).
// Uses PTX mma.m16n8k32 on NVIDIA SM >= 80, and a portable warp-shuffle fallback elsewhere.
__device__ __forceinline__ void mma_m16n8k32_s32_s8_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3
)
{
#if NVIDIA_TENSOR_CORE_AVAILABLE
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    int tid_in_warp = threadIdx.x & 31; // threadIdx.x % 32
    int row = tid_in_warp >> 2;         // tid_in_warp / 4 (row in 0..7)
    int col = tid_in_warp & 3;          // tid_in_warp % 4 (col pair in 0..3)
    int accumulate0 = c0;
    int accumulate1 = c1;
    int accumulate2 = c2;
    int accumulate3 = c3;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int a_src_idx = (row << 2) + k;  // row * 4 + k
        int b_src_idx0 = (col << 3) + k; // col * 8 + k
        int b_src_idx1 = b_src_idx0 + 4; // (2 * col + 1) * 4 + k
        uint32_t A_row0_lower_K = __shfl_sync(0xffffffff, a0, a_src_idx, 32);
        uint32_t A_row0_upper_K = __shfl_sync(0xffffffff, a2, a_src_idx, 32);
        uint32_t A_row8_lower_K = __shfl_sync(0xffffffff, a1, a_src_idx, 32);
        uint32_t A_row8_upper_K = __shfl_sync(0xffffffff, a3, a_src_idx, 32);
        uint32_t B_col0_lower_K = __shfl_sync(0xffffffff, b0, b_src_idx0, 32);
        uint32_t B_col0_upper_K = __shfl_sync(0xffffffff, b1, b_src_idx0, 32);
        uint32_t B_col1_lower_K = __shfl_sync(0xffffffff, b0, b_src_idx1, 32);
        uint32_t B_col1_upper_K = __shfl_sync(0xffffffff, b1, b_src_idx1, 32);
        accumulate0 += dot4_s8(A_row0_lower_K, B_col0_lower_K) + dot4_s8(A_row0_upper_K, B_col0_upper_K);
        accumulate1 += dot4_s8(A_row0_lower_K, B_col1_lower_K) + dot4_s8(A_row0_upper_K, B_col1_upper_K);
        accumulate2 += dot4_s8(A_row8_lower_K, B_col0_lower_K) + dot4_s8(A_row8_upper_K, B_col0_upper_K);
        accumulate3 += dot4_s8(A_row8_lower_K, B_col1_lower_K) + dot4_s8(A_row8_upper_K, B_col1_upper_K);
    }
    d0 = accumulate0;
    d1 = accumulate1;
    d2 = accumulate2;
    d3 = accumulate3;
#endif
}

// Pure INT32 division-free modulo: returns x mod p in [0, p).
// Preconditions: |x| < 2^31, p >= 129 (so magic = ceil(2^38 / p) fits in positive int32;
// used here for CRT moduli p in [197, 256]).
__device__ __forceinline__ int fast_mod_positive(int x, int p, int magic)
{
    int q = __mulhi(x, magic) >> 6; // floor(x * ceil(2^38 / p) / 2^38) ~= x / p
    int r = x - q * p;
    if (r < 0) { r += p; }
    if (r >= p) { r -= p; }
    return r;
}

// Pure INT32 division-free centered modulo: returns r = x - p * round(x / p) in [-p/2, p/2].
// Preconditions: |x| < 2^26, p >= 3 (so magic32 = ceil(2^32 / p) fits in positive int32;
// used here for odd CRT moduli p in [197, 255] so r fits in signed int8 [-127, 127]).
__device__ __forceinline__ int fast_mod_centered_i32(int x, int p, int magic32)
{
    int q = __mulhi(x, magic32);
    int r = x - q * p;
    int half = p >> 1;
    if (r > half) { r -= p; }
    if (r > half) { r -= p; }
    if (r < -half) { r += p; }
    if (r < -half) { r += p; }
    return r;
}

// Pure INT64 division-free centered modulo: returns r = x - p * round(x / p) in [-p/2, p/2].
// Preconditions: |x| <= 2^57, 3 <= p < 2^29 (so magic = ceil(2^64 / p) fits in positive int64,
// and |x - q * p| < 3 * p < 2^31, making the low-32-bit remainder exact; used for odd CRT moduli
// p in [197, 255] so r fits in signed int8 [-127, 127]).
__device__ __forceinline__ int fast_mod_centered_i64(long long x, int p, long long magic)
{
    long long q = __mul64hi(x, magic);
    int r = (int)((uint32_t)x - (uint32_t)q * (uint32_t)p);
    int half = p >> 1; // p / 2
    if (r > half) { r -= p; }
    if (r > half) { r -= p; }
    if (r < -half) { r += p; }
    return r;
}

__device__ __forceinline__ int swizzle_smem_128b(int row, int col)
{
    int swizzle_offset = (row & 7) << 4; // (row % 8) * 16 bytes
    return col ^ swizzle_offset;         // XOR 16-byte chunk index with (row % 8) to avoid smem bank conflicts
}

// 128-thread block sum reduction (used for Cauchy-Schwarz L2 row norms).
__device__ __forceinline__ double block_reduce_sum_128(double val)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, off, 32);
    }
    __shared__ double sm_warp[8];
    int tid = threadIdx.x;
    int n_warps = blockDim.x >> 5;
    if ((tid & 31) == 0) {       // (tid % 32) == 0
        sm_warp[tid >> 5] = val; // tid / 32
    }
    __syncthreads();
    double sum = 0.0;
    for (int w = 0; w < n_warps; w++) {
        sum += sm_warp[w];
    }
    return sum;
}

// Quantize 4 FP64 values (v0..v3) into S CRT residue streams (packed as uint32_t per modulus).
// For each j in {0..3} and modulus p_s = crt_moduli[s]:
//   1. q_j = round(v_j * scale)  (64-bit signed integer)
//   2. Centered signed residue in int8 [-128, 127]:
//        s == 0 (p_0 = 256) : r_{0,j} = ((q_j + 128) mod 256) - 128  (low 8 bits of q_j)
//        s >= 1 (odd p_s)   : r_{s,j} = q_j - p_s * round(q_j / p_s) in [-(p_s-1)/2, (p_s-1)/2]
//   3. Pack (r_{s,0}, r_{s,1}, r_{s,2}, r_{s,3}) into uint32_t and store at output[s * stride_s + offset_4bytes].
template<int S>
__device__ __forceinline__ void quantize_4_values_to_moduli(
    double v0, double v1, double v2, double v3, double scale,
    int8_t* __restrict__ output, size_t stride_s, size_t offset_4bytes
)
{
    long long q[4] = {
        llrint(v0 * scale), llrint(v1 * scale),
        llrint(v2 * scale), llrint(v3 * scale)
    };
    uint32_t p0 = ((uint32_t)(uint8_t)(q[0] & 0xFF)) |
                  (((uint32_t)(uint8_t)(q[1] & 0xFF)) << 8) |
                  (((uint32_t)(uint8_t)(q[2] & 0xFF)) << 16) |
                  (((uint32_t)(uint8_t)(q[3] & 0xFF)) << 24);
    *(uint32_t*)(output + offset_4bytes) = p0;

    // Hierarchical 32-bit group reduction: reduce int64 q[j] modulo 3-modulus products Q_g < 2^24
    // (only ceil((S-1)/3) __mul64hi instead of S-1), then extract each mod p_s via 32-bit __mulhi.
    #pragma unroll
    for (int i_group = 0; i_group < OZAKI2_QUANTIZATION_N_GROUPS; i_group++) {
        const int s_start = 1 + i_group * OZAKI2_QUANTIZATION_N_MODULI_PER_GROUP;
        if (s_start >= S) {
            break;
        }
        const int group_Q = crt_quantization_moduli_group_Q[i_group];
        const long long magic_64 = crt_quantization_moduli_group_magic_64[i_group];
        int group_Q_remainder[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            long long qg = __mul64hi(q[j], magic_64);
            group_Q_remainder[j] = (int)((uint32_t)q[j] - (uint32_t)qg * (uint32_t)group_Q);
        }
        #pragma unroll
        for (int i_s_in_group = 0; i_s_in_group < OZAKI2_QUANTIZATION_N_MODULI_PER_GROUP; i_s_in_group++) {
            const int s = s_start + i_s_in_group;
            if (s >= S) {
                break;
            }
            const int p = crt_moduli[s];
            const int magic_32 = crt_mod_magic_32[s];
            uint32_t packed_4_i8 = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int r = fast_mod_centered_i32(group_Q_remainder[j], p, magic_32);
                packed_4_i8 |= ((uint32_t)(uint8_t)r) << (j * 8);
            }
            *(uint32_t*)(output + (size_t)s * stride_s + offset_4bytes) = packed_4_i8;
        }
    }
}

// General dense row-major FP64 -> S-moduli INT8 row quantizer with Cauchy-Schwarz L2 scaling.
// Call from a 128-thread block with i_row = blockIdx.x.
// Exact math for row i_row on column slice k in [i_col_start, min(i_col_start + n_col_chunk, n_col)):
//   1. norm = sqrt(sum_k matrix[i_row, k]^2)
//   2. exp_row = (norm > 0) ? floor(log2(norm)) : OZAKI2_EXP_FOR_ZERO
//   3. scale = 2^((b_bits - 1) - exp_row)
//   4. For each k in [0, n_col_chunk) (zero-padded past valid columns) and each modulus p_s:
//        output_i8[s, i_row, k] = centered_mod(round(v_k * scale), p_s) in [-128, 127].
// Data layout:
//   output_i8             : [S, n_row_padded, n_col_chunk] row-major int8 residues (plane s at s * n_row_padded * n_col_chunk).
//   output_exp2_exponents : [n_row_padded] int per-row ilogb(||row||_2), or OZAKI2_EXP_FOR_ZERO for zero/padded rows.
template<int S>
__device__ __forceinline__ void ozaki2_row_scale_norm2_and_quantize(
    const double* __restrict__ matrix, int i_row, int n_row, int n_col, int i_col_start, int n_col_chunk, int n_row_padded,
    int8_t* __restrict__ output_i8, int* __restrict__ output_exp2_exponents
)
{
    int tid = threadIdx.x;
    size_t stride_s = (size_t)n_row_padded * n_col_chunk;

    if (i_row >= n_row) {
        if (tid == 0) {
            output_exp2_exponents[i_row] = OZAKI2_EXP_FOR_ZERO;
        }
        return;
    }

    int k_valid = (n_col - i_col_start > n_col_chunk) ? n_col_chunk : (n_col - i_col_start);
    const double* p_matrix_element = matrix + (size_t)i_row * n_col + i_col_start;

    double sum2 = 0.0;
    for (int k = tid; k < k_valid; k += blockDim.x) {
        double v = p_matrix_element[k];
        sum2 = fma(v, v, sum2);
    }
    double norm = sqrt(block_reduce_sum_128(sum2));
    int exp_row = (norm > 0.0) ? ilogb(norm) : OZAKI2_EXP_FOR_ZERO;
    if (tid == 0) {
        output_exp2_exponents[i_row] = exp_row;
    }
    if (exp_row == OZAKI2_EXP_FOR_ZERO) {
        return;
    }

    constexpr int b_bits = crt_mantissa_bits[S];
    double scale = ldexp(1.0, (b_bits - 1) - exp_row);
    int n_4element_group = n_col_chunk / 4;
    for (int i_4element_group = tid; i_4element_group < n_4element_group; i_4element_group += blockDim.x) {
        int i_in_4element = i_4element_group * 4;
        size_t off = (size_t)i_row * n_col_chunk + i_in_4element;
        double v0 = (i_in_4element < k_valid) ? p_matrix_element[i_in_4element] : 0.0;
        double v1 = (i_in_4element + 1 < k_valid) ? p_matrix_element[i_in_4element + 1] : 0.0;
        double v2 = (i_in_4element + 2 < k_valid) ? p_matrix_element[i_in_4element + 2] : 0.0;
        double v3 = (i_in_4element + 3 < k_valid) ? p_matrix_element[i_in_4element + 3] : 0.0;
        quantize_4_values_to_moduli<S>(v0, v1, v2, v3, scale, output_i8, stride_s, off);
    }
}

// Reconstruct an FP64 output element from its unreduced 128-bit CRT sum R in [0, S*P) and row exponents.
template<int S>
__device__ __forceinline__ double ozaki2_reconstruct_fp64(
    uint128_t r, int exp_a, int exp_b
)
{
    constexpr int b_bits = crt_mantissa_bits[S];
    constexpr uint128_t P = crt_P[S];
    // Reduce R in [0, S*P) (S <= 15 < 16) into [0, P) via 4-step binary subtraction of (P << bit).
    #pragma unroll
    for (int bit = 3; bit >= 0; bit--) {
        uint128_t P_shifted = uint128_shift_left(P, bit);
        if (uint128_ge(r, P_shifted)) {
            r = uint128_sub(r, P_shifted);
        }
    }
    constexpr uint128_t P_half = {(P.lo >> 1) | (P.hi << 63), P.hi >> 1};
    bool is_neg = uint128_gt(r, P_half);
    uint128_t mag = is_neg ? uint128_sub(P, r) : r;
    double val = uint128_to_double(mag);
    return ldexp(is_neg ? -val : val, exp_a + exp_b - 2 * (b_bits - 1));
}

// General rectangular Ozaki-II 32x32 INT8 Tensor Core tile GEMM + CRT reconstruction.
// Computes C[i_C_row_start:i_C_row_start+32, i_C_col_start:i_C_col_start+32] = A * B^T over k in [i_K_start, i_K_end)
// and writes the resulting 32x32 FP64 block into shared memory output_tile[32][32].
// Returns false if the entire tile is zero (caller can skip post-processing).
// Requires 128 threads (4 warps). Supports rectangular M != N via separate M_padded, N_padded.
// Data layout:
//   A_i8 / B_i8                        : [S, M_padded, n_K_chunk] / [S, N_padded, n_K_chunk] row-major int8 CRT residues.
//   A_exp2_exponents / B_exp2_exponents: [M_padded] / [N_padded] int per-row ilogb(||row||_2), or OZAKI2_EXP_FOR_ZERO.
template<int S>
__device__ __forceinline__ bool ozaki2_gemm_tile_32x32_to_smem(
    const int8_t* __restrict__ A_i8,
    const int8_t* __restrict__ B_i8,
    const int* __restrict__ A_exp2_exponents,
    const int* __restrict__ B_exp2_exponents,
    int M, int N, int M_padded, int N_padded,
    int i_C_row_start, int i_C_col_start,
    int i_K_start, int i_K_end, int n_K_chunk,
    double output_tile[32][32]
)
{
    int tid = threadIdx.x;

    int* tile_active_ptr = (int*)&output_tile[0][0]; // Reuse the first 4 bytes of output_tile
    if (tid == 0) {
        *tile_active_ptr = 0;
    }
    __syncthreads();
    if (tid < 32) {
        int a_nz = __any_sync(0xffffffff, A_exp2_exponents[i_C_row_start + tid] > OZAKI2_EXP_FOR_ZERO);
        int b_nz = __any_sync(0xffffffff, B_exp2_exponents[i_C_col_start + tid] > OZAKI2_EXP_FOR_ZERO);
        if (tid == 0 && a_nz && b_nz) {
            *tile_active_ptr = 1;
        }
    }
    __syncthreads();
    int active = *tile_active_ptr;
    __syncthreads(); // Ensure all threads finish reading the flag before output_tile is reused as sm_A.
    if (!active) {
        return false;
    }

    int i_warp = tid >> 5; // tid / 32, values in [0, 4)
    int tid_in_warp = tid & 31; // tid % 32
    int warp_m = i_warp >> 1; // i_warp / 2, values in [0, 2)
    int warp_n = i_warp & 1; // i_warp % 2, values in [0, 2)

    // Running CRT fractional sum (C_int / P) for the 8 output elements owned by this thread:
    //   Block computes 32x32 = 1024 elements across 128 threads (4 warps x distinct 16x16 quadrants),
    //   so each warp owns 256 elements and each of its 32 threads owns 256 / 32 = 8 elements:
    //     [2] = two 16x8 MMA column halves making up this warp's 16x16 quadrant
    //     [4] = four output elements (2 rows x 2 cols) per thread in each 16x8 MMA (128 / 32 = 4)
    // Split 128-bit CRT accumulators: keep low 64 bits in registers
    // and high 64 bits in 8 KB shared memory ([8][128], bank-conflict-free).
    // Total smem = 16 KB (8 KB output_tile + 8 KB crt_R_hi).
    uint64_t crt_R_lo[2][4];
    __shared__ uint64_t crt_R_hi[2*4][128];
    #pragma unroll
    for (int i_mma = 0; i_mma < 2; i_mma++) {
        #pragma unroll
        for (int i_element = 0; i_element < 4; i_element++) {
            crt_R_lo[i_mma][i_element] = 0ULL;
            crt_R_hi[i_mma * 4 + i_element][tid] = 0ULL;
        }
    }

    // Reuse output_tile's 8 KB shared memory for sm_A (32x128 = 4 KB) and sm_B (32x128 = 4 KB) during the K loop
    int8_t* sm_A = reinterpret_cast<int8_t*>(output_tile);
    int8_t* sm_B = sm_A + 32 * 128;

    size_t stride_A = (size_t)M_padded * n_K_chunk;
    size_t stride_B = (size_t)N_padded * n_K_chunk;
    int load_row = tid >> 3;       // tid / 8 (row in 16x128B half-tile)
    int load_col = (tid & 7) << 4; // (tid % 8) * 16 bytes (int4 vector offset)
    int swizzled_col_0 = swizzle_smem_128b(load_row, load_col);
    int swizzled_col_1 = swizzle_smem_128b(load_row + 16, load_col);

    const size_t row_offset_A0 = (size_t)(i_C_row_start + load_row) * n_K_chunk + load_col;
    const size_t row_offset_A1 = row_offset_A0 + (size_t)16 * n_K_chunk;
    const size_t row_offset_B0 = (size_t)(i_C_col_start + load_row) * n_K_chunk + load_col;
    const size_t row_offset_B1 = row_offset_B0 + (size_t)16 * n_K_chunk;

    #pragma unroll 1
    for (int s = 0; s < S; s++) {
        const int8_t* g_A0 = A_i8 + (size_t)s * stride_A + row_offset_A0;
        const int8_t* g_A1 = A_i8 + (size_t)s * stride_A + row_offset_A1;
        const int8_t* g_B0 = B_i8 + (size_t)s * stride_B + row_offset_B0;
        const int8_t* g_B1 = B_i8 + (size_t)s * stride_B + row_offset_B1;

        int accumulate[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

        for (int k = i_K_start; k < i_K_end; k += 128) {
            *(int4*)(sm_A + load_row * 128 + swizzled_col_0) = *(const int4*)(g_A0 + k);
            *(int4*)(sm_A + (load_row + 16) * 128 + swizzled_col_1) = *(const int4*)(g_A1 + k);
            *(int4*)(sm_B + load_row * 128 + swizzled_col_0) = *(const int4*)(g_B0 + k);
            *(int4*)(sm_B + (load_row + 16) * 128 + swizzled_col_1) = *(const int4*)(g_B1 + k);
            __syncthreads();

            int a_row = warp_m * 16 + (tid_in_warp & 15); // ldmatrix.x4 row for A: tid_in_warp % 16
            int a_col = (tid_in_warp >> 4) << 4; // ldmatrix.x4 16B col half for A: (tid_in_warp / 16) * 16
            int b_row = warp_n * 16 + ((tid_in_warp >> 4) << 3) + (tid_in_warp & 7); // ldmatrix.x4 row for B: (tid_in_warp / 16) * 8 + (tid_in_warp % 8)
            int b_col = ((tid_in_warp >> 3) & 1) << 4; // ldmatrix.x4 16B col half for B: ((tid_in_warp / 8) % 2) * 16

            #pragma unroll
            for (int k_warp = 0; k_warp < 128; k_warp += 32) {
                const void* a_ptr = sm_A + a_row * 128 + swizzle_smem_128b(a_row, k_warp + a_col);
                const void* b_ptr = sm_B + b_row * 128 + swizzle_smem_128b(b_row, k_warp + b_col);
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                ldmatrix_m8n8_x4_shared_b16(a0, a1, a2, a3, a_ptr);
                ldmatrix_m8n8_x4_shared_b16(b00, b01, b10, b11, b_ptr);

                mma_m16n8k32_s32_s8_s8(
                    accumulate[0][0], accumulate[0][1], accumulate[0][2], accumulate[0][3],
                    a0, a1, a2, a3, b00, b01,
                    accumulate[0][0], accumulate[0][1], accumulate[0][2], accumulate[0][3]
                );
                mma_m16n8k32_s32_s8_s8(
                    accumulate[1][0], accumulate[1][1], accumulate[1][2], accumulate[1][3],
                    a0, a1, a2, a3, b10, b11,
                    accumulate[1][0], accumulate[1][1], accumulate[1][2], accumulate[1][3]
                );
            }
            __syncthreads();
        }

        // For each output element (i_mma, i_element) and modulus p = crt_moduli[s]:
        //   r0 = accumulate mod p                 (exact INT32 dot product reduced into [0, p))
        //   u  = (r0 * q) mod p                   where q = (P / p)^(-1) mod p
        //   R  += u * P_s                         where P_s = P / p (exact 128-bit sum; R < S*P < 2^121 < 2^128)
        // Final reduction (R mod P) and centering into [-P/2, P/2] are performed once in ozaki2_reconstruct_fp64.
        const int p = crt_moduli[s];
        const int q = crt_weight_factor[S][s];
        const int magic = crt_mod_operation_magic_multiplier_32[s];
        const uint128_t Ps = crt_P_s[S][s];
        #pragma unroll
        for (int i_mma = 0; i_mma < 2; i_mma++) {
            #pragma unroll
            for (int i_element = 0; i_element < 4; i_element++) {
                int idx = i_mma * 4 + i_element;
                int r0 = fast_mod_positive(accumulate[i_mma][i_element], p, magic);
                uint32_t u = (uint32_t)fast_mod_positive(r0 * q, p, magic);
                uint128_t prod = uint128_mul_u32(Ps, u);
                uint128_t sum = uint128_add({crt_R_lo[i_mma][i_element], crt_R_hi[idx][tid]}, prod);
                crt_R_lo[i_mma][i_element] = sum.lo;
                crt_R_hi[idx][tid] = sum.hi;
            }
        }
    }

    int row = tid_in_warp >> 2; // tid_in_warp / 4
    int col = tid_in_warp & 3;  // tid_in_warp % 4
    int local_row_0 = warp_m * 16 + row;
    int local_row_1 = local_row_0 + 8;
    int exp2_exponent_A_0 = (i_C_row_start + local_row_0 < M) ? A_exp2_exponents[i_C_row_start + local_row_0] : OZAKI2_EXP_FOR_ZERO;
    int exp2_exponent_A_8 = (i_C_row_start + local_row_1 < M) ? A_exp2_exponents[i_C_row_start + local_row_1] : OZAKI2_EXP_FOR_ZERO;

    #pragma unroll
    for (int i_mma = 0; i_mma < 2; i_mma++) {
        int local_col_0 = warp_n * 16 + i_mma * 8 + col * 2;
        int local_col_1 = local_col_0 + 1;
        int global_col_0 = i_C_col_start + local_col_0;
        int global_col_1 = i_C_col_start + local_col_1;
        int exp2_exponent_B_0 = (global_col_0 < N) ? B_exp2_exponents[global_col_0] : OZAKI2_EXP_FOR_ZERO;
        int exp2_exponent_B_1 = (global_col_1 < N) ? B_exp2_exponents[global_col_1] : OZAKI2_EXP_FOR_ZERO;
        int i_mma_4 = i_mma * 4;
        uint128_t R_00 = {crt_R_lo[i_mma][0], crt_R_hi[i_mma_4 + 0][tid]};
        uint128_t R_01 = {crt_R_lo[i_mma][1], crt_R_hi[i_mma_4 + 1][tid]};
        uint128_t R_10 = {crt_R_lo[i_mma][2], crt_R_hi[i_mma_4 + 2][tid]};
        uint128_t R_11 = {crt_R_lo[i_mma][3], crt_R_hi[i_mma_4 + 3][tid]};
        output_tile[local_row_0][local_col_0] = (exp2_exponent_A_0 > OZAKI2_EXP_FOR_ZERO && exp2_exponent_B_0 > OZAKI2_EXP_FOR_ZERO)
                                                ? ozaki2_reconstruct_fp64<S>(R_00, exp2_exponent_A_0, exp2_exponent_B_0) : 0.0;
        output_tile[local_row_0][local_col_1] = (exp2_exponent_A_0 > OZAKI2_EXP_FOR_ZERO && exp2_exponent_B_1 > OZAKI2_EXP_FOR_ZERO)
                                                ? ozaki2_reconstruct_fp64<S>(R_01, exp2_exponent_A_0, exp2_exponent_B_1) : 0.0;
        output_tile[local_row_1][local_col_0] = (exp2_exponent_A_8 > OZAKI2_EXP_FOR_ZERO && exp2_exponent_B_0 > OZAKI2_EXP_FOR_ZERO)
                                                ? ozaki2_reconstruct_fp64<S>(R_10, exp2_exponent_A_8, exp2_exponent_B_0) : 0.0;
        output_tile[local_row_1][local_col_1] = (exp2_exponent_A_8 > OZAKI2_EXP_FOR_ZERO && exp2_exponent_B_1 > OZAKI2_EXP_FOR_ZERO)
                                                ? ozaki2_reconstruct_fp64<S>(R_11, exp2_exponent_A_8, exp2_exponent_B_1) : 0.0;
    }
    __syncthreads();
    return true;
}
