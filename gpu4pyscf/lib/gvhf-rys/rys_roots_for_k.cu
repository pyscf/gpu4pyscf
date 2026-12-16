/*
 * Copyright 2025 The PySCF Developers. All Rights Reserved.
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

#include "gvhf-rys/rys_roots.cu"

__device__ __forceinline__
void rys_roots_for_k(const RysDesc &desc, int count, double theta, double rr, double *rw,
                     double omega, double lr_factor, double sr_factor)
{
    setup_context();
    rys_roots_for_k(desc, count, theta, rr, rw, omega, lr_factor, sr_factor,
                    blockDim_x, blockDim_y, threadIdx_y);
}
