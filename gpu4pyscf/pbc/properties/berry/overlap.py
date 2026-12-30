# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''
Neighboring-k-point overlaps for Wannier-center calculations.
Reference:
- tutorial: https://arxiv.org/abs/1202.1831v1
- working equations: PhysRevB.47.1651, PhysRevB.89.155114
- reference codes: https://github.com/pyscf/pyscf/blob/master/pyscf/pbc/tools/pywannier90.py
'''

import itertools
import operator

import cupy as cp
import numpy as np
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.lib.kpts_helper import is_zero

from gpu4pyscf.pbc.df import ft_ao
from gpu4pyscf.pbc.lib.kpts import KPointSampling
from gpu4pyscf.pbc.lib.kpts_helper import _get_kmesh, _normalize_kpts, kpts_to_bvkmesh

__all__ = [
    'KPointMesh',
    'build_ao_links',
    'build_mmn',
    'periodic_ao_overlap',
]


def _asnumpy(array):
    if isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return np.asarray(array)


def _direction_index(direction):
    direction = operator.index(direction)
    if direction not in (0, 1, 2):
        raise ValueError(f'direction must be 0, 1, or 2; got {direction}')
    return direction


def _commensurate_bvkmesh(cell, kpts):
    # FTOpt folds outer BvK images without a twist phase. Every absolute
    # k-point, not just the spacing of the mesh, must be commensurate.
    kmesh = kpts.kmesh
    if kmesh is not None and kpts.is_compatible_with_bvkmesh(kmesh):
        return kmesh
    # Infer from coordinates to include shifts in the periodicity check.
    try:
        return kpts_to_bvkmesh(
            cell, kpts.kpts, precision=1e-10, bound_by_supmol=False)
    except RuntimeError as err:
        raise ValueError(
            'The GPU Fourier transform requires k-points commensurate '
            'with a finite BvK mesh') from err


class KPointMesh(KPointSampling):
    '''Topology of a full, uniform Monkhorst-Pack mesh.

    Attributes:
        kpts : numpy.ndarray, shape (nkpts, 3)
            Input Cartesian k-points in Bohr^-1.
        kpts_scaled : numpy.ndarray, shape (nkpts, 3)
            Input k-points in fractional reciprocal coordinates.
        kmesh : numpy.ndarray, shape (3,)
            Sampling mesh dimensions, not the phase-compatible BvK mesh.
        addresses : numpy.ndarray, shape (nkpts, 3)
            Integer mesh addresses, ordered by wrapped fractional coordinates.
        index_by_address : dict
            Map from a mesh-address tuple to the corresponding input index.
    '''

    @classmethod
    def from_ksampling(cls, cell, kpts, kmesh=None, tol=1e-7):
        '''Construct mesh addresses for Berry links and closed strings.

        Args:
            cell : pyscf.pbc.gto.Cell
                Periodic cell passed to the mesh lookup helper.
            kpts : KPointSampling
                Full uniform sampling. Coordinates, input order, and generation
                metadata are retained. Shifted and reordered meshes are allowed;
                symmetry-reduced KPoints objects are unsupported.

        Kwargs:
            kmesh : array_like of int, shape (3,), optional
                Sampling dimensions along the reciprocal lattice vectors.
                If omitted, obtained from _get_kmesh(cell, kpts).
                An unidentified mesh is unsupported.
                These are sampling dimensions, not periodic BvK dimensions.
            tol : float
                Tolerance in fractional reciprocal coordinates for identifying
                mesh points and checking uniform spacing. Default is 1e-7.

        Returns:
            KPointMesh with addresses and index_by_address initialized for
            neighbors() and strings().
        '''
        if isinstance(kpts, KPoints):
            raise NotImplementedError(
                'Symmetry-reduced k-point meshes are not supported. '
                'Run the SCF calculation on the full Monkhorst-Pack mesh.')
        kpts, _ = _normalize_kpts(cell, kpts)

        if kmesh is None:
            kmesh, with_gamma_point = _get_kmesh(cell, kpts)
            if kmesh is None:
                raise NotImplementedError('requires an explicit kmesh')
        else:
            with_gamma_point = is_zero(kpts.kpts_scaled[0])

        self = cls.__new__(cls)
        self.__dict__.update(kpts.__dict__)
        self.kmesh = kmesh
        self.with_gamma_point = with_gamma_point
        nkpts = len(self)
        if np.prod(kmesh) != nkpts:
            raise ValueError(
                'A full Monkhorst-Pack mesh is required: '
                f'prod(kmesh)={np.prod(self.kmesh)}, nkpts={nkpts}')

        # Wrapped coordinates determine addresses even when input points have
        # been reordered or shifted across reciprocal-lattice boundaries.
        wrapped = np.mod(self.kpts_scaled, 1.)
        wrapped[np.abs(wrapped - 1.) < tol] = 0.
        wrapped[np.abs(wrapped) < tol] = 0.
        mesh_coords = (wrapped - wrapped.min(axis=0)) * self.kmesh
        addresses = np.rint(mesh_coords).astype(int)
        if np.max(np.abs(mesh_coords - addresses) / self.kmesh) > tol:
            raise ValueError('k-points are not uniformly spaced on kmesh')
        self.addresses = addresses % self.kmesh
        self.index_by_address = {
            tuple(address): k for k, address in enumerate(self.addresses)}
        if len(self.index_by_address) != nkpts:
            raise ValueError('A full Monkhorst-Pack mesh is required')
        return self

    def neighbors(self, direction):
        '''Return neighbors along reciprocal axis direction (0, 1, or 2).

        Returns:
            neighbor_indices : numpy.ndarray of int, shape (nkpts,)
                Indices into the original kpts array.
            image_shifts : numpy.ndarray of int, shape (nkpts, 3)
                Reciprocal-lattice shifts satisfying
                kpts[neighbor_indices] + image_shifts @ reciprocal_vectors
                = kpts + reciprocal_step(direction). Closing links retain
                the reciprocal shift across the Brillouin-zone boundary.
        '''
        direction = _direction_index(direction)

        nkpts = len(self)
        neighbor_indices = np.empty(nkpts, dtype=int)
        image_shifts = np.empty((nkpts, 3), dtype=int)
        step = np.zeros(3)
        step[direction] = 1. / self.kmesh[direction]

        for k, address in enumerate(self.addresses):
            neighbor_address = address.copy()
            neighbor_address[direction] += 1
            neighbor_address[direction] %= self.kmesh[direction]
            neighbor = self.index_by_address[tuple(neighbor_address)]
            neighbor_indices[k] = neighbor

            target = self.kpts_scaled[k] + step
            shift = np.rint(target - self.kpts_scaled[neighbor]).astype(int)
            image_shifts[k] = shift

        return neighbor_indices, image_shifts

    def strings(self, direction):
        '''Return oriented closed strings along axis direction (0, 1, or 2).

        Returns:
            numpy.ndarray of int, shape (nstrings, kmesh[direction])
                Input k-point indices ordered along the positive reciprocal
                direction. nstrings = nkpts / kmesh[direction]; rows follow
                the lexicographic order of the two transverse mesh addresses.
        '''
        direction = _direction_index(direction)

        transverse = [dim for dim in range(3) if dim != direction]
        strings = []
        for transverse_address in itertools.product(
                *(range(self.kmesh[dim]) for dim in transverse)):
            address = np.zeros(3, dtype=int)
            address[transverse] = transverse_address
            string = []
            for parallel_address in range(self.kmesh[direction]):
                address[direction] = parallel_address
                string.append(self.index_by_address[tuple(address)])
            strings.append(string)
        return np.asarray(strings, dtype=int)

    def reciprocal_step(self, direction):
        '''Return the positive step along reciprocal axis 0, 1, or 2.

        Returns:
            numpy.ndarray, shape (3,)
                Cartesian reciprocal vector divided by kmesh[direction],
                in Bohr^-1.
        '''
        direction = _direction_index(direction)
        return (self.reciprocal_vectors()[direction] /
                self.kmesh[direction])


def periodic_ao_overlap(cell, kpt, neighbor_kpt):
    '''Compute the overlap of cell-periodic Bloch AO factors.

    Args:
        cell : pyscf.pbc.gto.Cell
            Periodic cell defining the AO basis.
        kpt, neighbor_kpt : array_like, shape (3,)
            Cartesian k-points in Bohr^-1. For a closing link,
            neighbor_kpt must include the reciprocal-lattice image shift,
            e.g. k_0 + G, rather than only the wrapped k_0.

    Returns:
        cupy.ndarray, shape (nao, nao)
            Dimensionless overlap <f_mu,k | f_nu,k'> integrated over the
            reference cell, with f_mu,k(r) = exp(-i k.r) phi_mu,k(r).
            Rows belong to kpt and columns to neighbor_kpt.
    '''
    kpt = _asnumpy(kpt).reshape(3)
    neighbor_kpt = _asnumpy(neighbor_kpt).reshape(3)
    # Gv already contains the full momentum transfer, so q is zero.
    return ft_ao.ft_aopair(
        cell, (neighbor_kpt - kpt).reshape(1, 3),
        kpti_kptj=np.asarray([kpt, neighbor_kpt]), q=np.zeros(3))[0]


def build_ao_links(cell, kpts, kmesh=None, topology=None):
    """
    Build the forward cell-periodic AO links in all three directions.

    cell must be three-dimensional. kpts is a full uniform sampling in
    Bohr^-1; kmesh is its three integer dimensions. An optional KPointMesh
    topology supplies the same cell and sampling. Shifted meshes must be
    commensurate with a finite BvK supercell.

    Return a complex128 CuPy array (3, nkpts, nao, nao), with rows at k and
    columns at k+b_d/N_d, including reciprocal images on closing links.
    All directions share one analytical Fourier-transform kernel call.
    """
    if cell.dimension != 3:
        raise NotImplementedError('AO Berry links require a 3D cell')
    if topology is None:
        topology = KPointMesh.from_ksampling(cell, kpts, kmesh)
    reciprocal_steps = np.asarray([
        topology.reciprocal_step(direction) for direction in range(3)])
    ft_opt = ft_ao.FTOpt(cell, _commensurate_bvkmesh(cell, topology))
    ft_opt.permutation_symmetry = False
    ft_kernel = ft_opt.gen_ft_kernel(kpts=topology)
    # raw[k,d] is <u_mu,k+b_d | u_nu,k>; its adjoint is the forward link.
    raw = ft_kernel(-reciprocal_steps, q=np.zeros(3))
    return raw.conj().transpose(1, 0, 3, 2)


def build_mmn(cell, mo_coeff_kpts, kpts, kmesh=None, topology=None):
    '''Build M_mn(k,b) = <u_mk | u_n,k+b> for all three mesh directions.

    Args:
        cell : pyscf.pbc.gto.Cell
            Three-dimensional periodic cell defining the AO basis.
        mo_coeff_kpts : array_like, shape (nkpts, nao, nband)
            Bloch orbital coefficients in the same k-point order as kpts.
            Supply occupied orbitals for Berry phases and polarization.
        kpts : array_like, shape (nkpts, 3), or KPointSampling
            Full uniform mesh in Cartesian coordinates, in Bohr^-1.
            Shifted meshes must be compatible with a finite BvK supercell.
        kmesh : array_like of int, shape (3,), optional
            Sampling mesh dimensions. Inferred from kpts if omitted.
        topology : KPointMesh, optional
            Precomputed topology for the same cell and kpts. When supplied,
            its kpts and kmesh are used.

    Returns:
        cupy.ndarray, shape (3, nkpts, nband, nband)
            Dimensionless overlaps for b_d = reciprocal_vectors[d]/kmesh[d].
            The first axis selects d = 0, 1, 2. Rows are bands at k and
            columns are bands at its +b_d neighbor, including the reciprocal
            image shift on closing links. All directions share one Fourier
            transform and are held in GPU memory.
    '''
    if cell.dimension != 3:
        raise NotImplementedError(
            'Wannier-center polarization currently supports 3D cells only')
    if topology is None:
        topology = KPointMesh.from_ksampling(cell, kpts, kmesh)
    nkpts = len(topology)

    mo_coeff_kpts = cp.asarray(mo_coeff_kpts)
    if (mo_coeff_kpts.ndim != 3 or
            mo_coeff_kpts.shape[:2] != (nkpts, cell.nao)):
        raise ValueError(
            'mo_coeff_kpts must have shape '
            f'({nkpts}, {cell.nao}, nband); got {mo_coeff_kpts.shape}')

    neighbor_indices = cp.asarray(np.asarray([
        topology.neighbors(direction)[0] for direction in range(3)]))
    s_ao = build_ao_links(cell, kpts, kmesh, topology=topology)
    return cp.matmul(
        mo_coeff_kpts.conj().transpose(0, 2, 1)[None],
        cp.matmul(s_ao, mo_coeff_kpts[neighbor_indices]))
