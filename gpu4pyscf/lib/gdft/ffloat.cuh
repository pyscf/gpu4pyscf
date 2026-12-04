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

struct ffloat { float hi; float lo; };
__device__ __forceinline__ ffloat double_to_ffloat(double a) {
    float hi = (float)a; return {hi, (float)(a - (double)hi)};
}
__device__ __forceinline__ double ffloat_to_double(ffloat a) {
    return (double)a.hi + (double)a.lo;
}
__device__ __forceinline__ ffloat two_sum(float a, float b) {
    float s = __fadd_rn(a, b); float v = __fsub_rn(s, a);
    return {s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v))};
}
__device__ __forceinline__ ffloat quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b); return {s, __fsub_rn(b, __fsub_rn(s, a))};
}
__device__ __forceinline__ ffloat ffloat_add(ffloat a, ffloat b) {
    ffloat s = two_sum(a.hi, b.hi); s.lo = __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo)); return s;
}
__device__ __forceinline__ ffloat ffloat_sub(ffloat a, ffloat b) {
    return ffloat_add(a, {-b.hi, -b.lo});
}
__device__ __forceinline__ ffloat ffloat_mul(ffloat a, ffloat b) {
    float p = __fmul_rn(a.hi, b.hi);
    float e = __fmaf_rn(a.hi, b.hi, -p);
    e = __fmaf_rn(a.hi, b.lo, e);
    e = __fmaf_rn(a.lo, b.hi, e);
    return {p, e};
}
__device__ __forceinline__ ffloat ffloat_rcp(ffloat a) {
    a = quick_two_sum(a.hi, a.lo);
    float x0 = __frcp_rn(a.hi);
    float r = __fmaf_rn(-a.lo, x0, __fmaf_rn(-a.hi, x0, 1.0f));
    return quick_two_sum(x0, __fmul_rn(x0, r));
}
