#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "gpu_compat.h"

#define BLOCK_SIZE      16

// Add exchanged entries of [k, i, j, aux] in place. ki_idx is an involution: exchanging
// twice returns to the original momentum. A NULL map leaves momentum fixed.
// naux counts doubles, so complex data uses twice the auxiliary dimension.
__global__ static
void symmetrize_cderi_kernel(double *out, const int *ki_idx,
                             int nkpts, int nao, int naux)
{
    setup_context();
    int i = blockIdx_x;
    int j = blockIdx_y;
    if (i < j) return;
    // One block owns both (i,j) and (j,i), across every momentum and aux.
    size_t size = (size_t)nkpts * naux;
    size_t k_stride = (size_t)nao * nao * naux;
    size_t ij = ((size_t)i * nao + j) * naux;
    size_t ji = ((size_t)j * nao + i) * naux;
    for (size_t ka = threadIdx_x; ka < size; ka += blockDim_x) {
        int k = ka / naux;
        int aux = ka % naux;
        int partner_k = ki_idx == NULL ? k : ki_idx[k];
        // On an AO diagonal, the two momentum orientations share this block.
        if (i == j && k > partner_k) continue;
        size_t p = k * k_stride + ij + aux;
        size_t partner = partner_k * k_stride + ji + aux;
        double sum = out[p] + out[partner];
        out[p] = sum;
        if (p != partner) out[partner] = sum;
    }
}

// Add exchanged entries of [i, L, j, G] in place. image_conj maps L to -L.
// nG counts doubles, including both components of complex Fourier integrals.
__global__ static
void symmetrize_ft_bvk_kernel(double *out, const int *image_conj,
                              int ncells, int nao, int nG)
{
    setup_context();
    int i = blockIdx_x;
    int j = blockIdx_y;
    if (i < j) return;
    // One block owns both AO orientations across all images and G components.
    size_t size = (size_t)ncells * nG;
    size_t ij = (size_t)i * ncells * nao + j;
    size_t ji = (size_t)j * ncells * nao + i;
    for (size_t Lg = threadIdx_x; Lg < size; Lg += blockDim_x) {
        int L = Lg / nG;
        int g = Lg % nG;
        int partner_L = image_conj[L];
        if (i == j && L > partner_L) continue;
        size_t p = (ij + (size_t)L * nao) * nG + g;
        size_t partner = (ji + (size_t)partner_L * nao) * nG + g;
        double sum = out[p] + out[partner];
        out[p] = sum;
        if (p != partner) out[partner] = sum;
    }
}

__global__ static
void fill_indexed_triu_kernel(double *out, int *tril_idx, int *ki_idx,
                              int npairs, int nao, int naux)
{
    setup_context();
    int pair_id = blockIdx_x * BLOCK_SIZE + threadIdx_y;
    if (pair_id >= npairs) {
        return;
    }
    int pair_ij = tril_idx[pair_id];
    int kp = blockIdx_y;
    size_t Nao = nao;
    size_t Naux = naux;
    // Keep linear (k, i, j) offsets in 64-bit size_t to match Nao and avoid 32-bit truncation.
    size_t ij = pair_ij + kp * Nao * Nao;
    int i = pair_ij / nao;
    int j = pair_ij - nao * i;
    int ki = ki_idx[kp];
    size_t ji = (ki * Nao + j) * Nao + i;
    if (ji == ij) return;

    for (int aux_id = threadIdx_x; aux_id < naux; aux_id += blockDim_x) {
        out[ji*Naux+aux_id] = out[ij*Naux+aux_id];
    }
}

__global__ static
void fill_bvk_triu_kernel(double *out, int *pair_address, int *conj_mapping,
                          int bvk_ncells, int nao, int naux)
{
    setup_context();
    int ij = pair_address[blockIdx_x];
    int r = ij / nao;
    int j = ij - nao * r;
    int i = r / bvk_ncells;
    int cell_j = r - bvk_ncells * i;
    int cell_conj = conj_mapping[cell_j];
    int ji = j * (bvk_ncells * nao) + cell_conj * nao + i;
    if (ji == ij) return;

    size_t Naux = naux;
    for (int aux_id = threadIdx_x; aux_id < naux; aux_id += blockDim_x) {
        out[ji*Naux+aux_id] = out[ij*Naux+aux_id];
    }
}

__global__ static
void fill_bvk_triu_naux1_kernel(double *out, int *pair_address, int *conj_mapping,
                                int npairs, int bvk_ncells, int nao)
{
    setup_context();
    int pair_id = global_x;
    if (pair_id >= npairs) return;
    int ij = pair_address[pair_id];
    int r = ij / nao;
    int j = ij - nao * r;
    int i = r / bvk_ncells;
    int cell_j = r - bvk_ncells * i;
    int cell_conj = conj_mapping[cell_j];
    int ji = j * (bvk_ncells * nao) + cell_conj * nao + i;
    if (ji == ij) return;
    out[ji] = out[ij];
}

__global__ static
void fill_bvk_triu_axis0_kernel(double *out, int *conj_mapping, int bvk_ncells, int nao)
{
    setup_context();
    int j = global_x;
    int i = global_y;
    if (i >= nao || j >= nao || i <= j) {
        return;
    }
    size_t nao2 = (size_t)nao * nao;
    size_t ij = (size_t)i * nao + j;
    size_t ji = (size_t)j * nao + i;
    for (int k = 0; k < bvk_ncells; ++k) {
        int ck = conj_mapping[k];
        out[ji + ck*nao2] = out[ij + k*nao2];
    }
}

// Contiguous [*, nao, nao] doubles.
__global__ static
void scale_matrix_diagonal_kernel(double *a, const int *shell_ids, int nao,
                                  size_t size)
{
    setup_context();
    size_t p = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (p >= size) return;
    int i = p / nao % nao;
    int j = p % nao;
    if (shell_ids[i] == shell_ids[j]) a[p] *= .5;
}

// Contiguous [*, nao, nao, naux] doubles; naux includes complex components.
// Each block handles one AO pair, with adjacent threads on adjacent auxiliaries.
__global__ static
void scale_tensor_diagonal_kernel(double *a, const int *shell_ids, int nao,
                                  int naux, size_t nbatch)
{
    setup_context();
    size_t pair = blockIdx_x;
    int i = pair / nao;
    int j = pair % nao;
    if (shell_ids[i] != shell_ids[j]) return;
    size_t offset = pair * naux;
    size_t stride = (size_t)nao * nao * naux;
    for (size_t b = 0; b < nbatch; ++b) {
        for (size_t k = threadIdx_x; k < naux; k += blockDim_x) {
            a[b * stride + offset + k] *= .5;
        }
    }
}

extern "C" {
int scale_matrix_diagonal(double *a, const int *shell_ids, int nao,
                           size_t size, cudaStream_t stream)
{
    auto threads = make_block(256);
    auto blocks = make_grid((size + 255) / 256);
    LAUNCH_KERNEL(scale_matrix_diagonal_kernel, blocks, threads, 0, stream,
        a, shell_ids, nao, size);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in scale_matrix_diagonal: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int scale_tensor_diagonal(double *a, const int *shell_ids, int nao,
                           int naux, size_t nbatch, cudaStream_t stream)
{
    auto threads = make_block(256);
    auto blocks = make_grid((size_t)nao * nao);
    LAUNCH_KERNEL(scale_tensor_diagonal_kernel, blocks, threads, 0, stream,
        a, shell_ids, nao, naux, nbatch);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in scale_tensor_diagonal: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int symmetrize_cderi(double *out, const int *ki_idx,
                     int nkpts, int nao, int naux, cudaStream_t stream)
{
    if (nkpts == 0 || nao == 0 || naux == 0) return 0;
    auto blocks = make_grid(nao, nao);
    auto threads = make_block(256);
    LAUNCH_KERNEL(symmetrize_cderi_kernel, blocks, threads, 0, stream,
        out, ki_idx, nkpts, nao, naux);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in symmetrize_cderi: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int symmetrize_ft_bvk(double *out, const int *image_conj,
                     int ncells, int nao, int nG, cudaStream_t stream)
{
    if (ncells == 0 || nao == 0 || nG == 0) return 0;
    auto blocks = make_grid(nao, nao);
    auto threads = make_block(256);
    LAUNCH_KERNEL(symmetrize_ft_bvk_kernel, blocks, threads, 0, stream,
        out, image_conj, ncells, nao, nG);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in symmetrize_ft_bvk: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int fill_indexed_triu(double *out, int *tril_idx, int *ki_idx,
                      int npairs, int nkpts, int nao, int naux, cudaStream_t stream)
{
    auto threads = make_block(32, BLOCK_SIZE);
    auto blocks = make_grid((npairs+BLOCK_SIZE-1)/BLOCK_SIZE, nkpts);
    LAUNCH_KERNEL(fill_indexed_triu_kernel, blocks, threads, 0, stream,
        out, tril_idx, ki_idx, npairs, nao, naux);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in fill_indexed_triu: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int fill_bvk_triu(double *out, int *pair_address, int *conj_mapping,
                  int npairs, int bvk_ncells, int nao, int naux, cudaStream_t stream)
{
    auto threads = make_block(256);
    if (naux == 1) {
        auto blocks = make_grid((npairs+255)/256);
        LAUNCH_KERNEL(fill_bvk_triu_naux1_kernel, blocks, threads, 0, stream,
            out, pair_address, conj_mapping, npairs, bvk_ncells, nao);
    } else {
        auto blocks = make_grid(npairs);
        LAUNCH_KERNEL(fill_bvk_triu_kernel, blocks, threads, 0, stream,
            out, pair_address, conj_mapping, bvk_ncells, nao, naux);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in fill_bvk_triu: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int fill_bvk_triu_axis0(double *out, int *conj_mapping, int nao, int bvk_ncells, cudaStream_t stream)
{
    int nao_b = (nao + BLOCK_SIZE-1) / BLOCK_SIZE;
    auto threads = make_block(BLOCK_SIZE, BLOCK_SIZE);
    auto blocks = make_grid(nao_b, nao_b);
    LAUNCH_KERNEL(fill_bvk_triu_axis0_kernel, blocks, threads, 0, stream,
        out, conj_mapping, bvk_ncells, nao);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in fill_bvk_triu_axis0: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
}
