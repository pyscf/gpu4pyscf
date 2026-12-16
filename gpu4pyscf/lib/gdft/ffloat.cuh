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

struct ffloat {
    float hi;
    float lo;
};

constexpr ffloat FFLOAT_ZERO = {0.0f, 0.0f};
constexpr ffloat FFLOAT_ONE = {1.0f, 0.0f};

__device__ __forceinline__ ffloat double_to_ffloat(double a)
{
    float hi = (float)a;
    float lo = (float)(a - (double)hi);
    return {hi, lo};
}

__device__ __forceinline__ double ffloat_to_double(ffloat a)
{
    return (double)a.hi + (double)a.lo;
}

__device__ __forceinline__ ffloat exact_add(float a, float b)
{
    float s = __fadd_rn(a, b);
    float v = __fsub_rn(s, a);
    float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
    return {s, e};
}

__device__ __forceinline__ ffloat exact_add_ordered(float a, float b)
{ // assuming |a| >= |b|
    float s = __fadd_rn(a, b);
    float e = __fsub_rn(b, __fsub_rn(s, a));
    return {s, e};
}

__device__ __forceinline__ ffloat ffloat_sub_unnormalized(ffloat a, ffloat b)
{
    ffloat s = exact_add(a.hi, -b.hi);
    return {s.hi, __fadd_rn(s.lo, __fsub_rn(a.lo, b.lo))};
}

__device__ __forceinline__ ffloat ffloat_add_unnormalized(ffloat a, ffloat b)
{
    ffloat s = exact_add(a.hi, b.hi);
    return {s.hi, __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo))};
}

__device__ __forceinline__ ffloat ffloat_sqr_unnormalized(ffloat a)
{
    float p = __fmul_rn(a.hi, a.hi);
    float e = __fmaf_rn(a.hi, a.hi, -p);
    e = __fmaf_rn(2.0f * a.hi, a.lo, e);
    e = __fmaf_rn(a.lo, a.lo, e);
    return {p, e};
}

__device__ __forceinline__ ffloat ffloat_add(ffloat a, ffloat b)
{
    ffloat s = exact_add(a.hi, b.hi);
    float t = __fadd_rn(a.lo, b.lo);
    return exact_add_ordered(s.hi, __fadd_rn(s.lo, t));
}

__device__ __forceinline__ ffloat ffloat_mul(ffloat a, ffloat b)
{
    float p = __fmul_rn(a.hi, b.hi);
    float e = __fmaf_rn(a.hi, b.hi, -p);
    e = __fmaf_rn(a.hi, b.lo, e);
    e = __fmaf_rn(a.lo, b.hi, e);
    return {p, e};
}

__device__ __forceinline__ ffloat ffloat_rcp(ffloat a)
{
    float x0 = __fdividef(1.0f, a.hi);
    float r = __fmaf_rn(-a.lo, x0, __fmaf_rn(-a.hi, x0, 1.0f));
    return {x0, __fmul_rn(x0, r)};
}