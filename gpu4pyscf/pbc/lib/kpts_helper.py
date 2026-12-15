# Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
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

from functools import reduce
from fractions import Fraction
from itertools import zip_longest
import numpy as np
import cupy as cp
from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.gto.cell import make_kpts
from pyscf.pbc.lib.kpts_helper import group_by_conj_pairs, is_zero
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.tools import k2gamma
from gpu4pyscf.pbc.lib.kpts import KPointSampling

def _as_kpts_array(kpts):
    '''Extract coordinates without changing None or single-point inputs.'''
    if isinstance(kpts, (KPointSampling, KPoints)):
        return kpts.kpts
    return kpts

def kpts_to_bvkmesh(cell, kpts, precision=None, rcut=None, bound_by_supmol=False):
    '''Infer a mesh for constructing a BvK supercell with periodic boundary
    conditions for the given k-points.

    The k-points need not include Gamma, and prod(bvkmesh) need not equal
    len(kpts). For example, a shifted [2, 2, 2] Monkhorst-Pack mesh can be
    represented by a [2, 2, 2] supercell with antiperiodic boundary conditions.
    However, this function returns [4, 4, 4], corresponding to a larger
    supercell with periodic boundary conditions.

    Args:
        cell : Cell
            Provides the reciprocal lattice and lattice-sum cutoff.
        kpts : ndarray of shape (nkpts, 3), sampling object, or None
            Absolute k-points in Bohr^-1. None selects Gamma.

    Kwargs:
        precision : float
            Tolerance for fractional k-point reconstruction. Defaults to
            max(1e-6, cell.precision * 1e2).
        rcut : float
            Lattice-sum radius used to set the rational-search denominator
            limit and fallback mesh. Defaults to using cell.nimgs.
        bound_by_supmol : bool
            If True, the k-mesh is bound by the radius cutoff.
            If False, the k-mesh are not capped by the radius cutoff.

    Returns:
        Integer ndarray of shape (3,) giving the BvK replication counts.
    '''
    if kpts is None:
        return np.ones(3, dtype=int)

    if isinstance(kpts, KPointSampling):
        if kpts.kmesh is not None and kpts.scaled_center is None:
            bvkmesh = kpts.kmesh.copy()
            if not kpts.with_gamma_point:
                bvkmesh[bvkmesh % 2 == 0] *= 2
            return bvkmesh
    elif is_zero(_as_kpts_array(kpts)):
        return np.ones(3, dtype=int)

    if isinstance(kpts, (KPointSampling, KPoints)):
        scaled_kpts = kpts.kpts_scaled
    else:
        kpts = np.asarray(kpts).reshape(-1, 3)
        scaled_kpts = cell.get_scaled_kpts(kpts)
        logger.debug3(cell, '    scaled_kpts kpts %s', scaled_kpts)

    if rcut is None:
        bvkmesh = np.asarray(cell.nimgs) * 2 + 1
    else:
        nimgs = cell.get_bounding_sphere(rcut)
        bvkmesh = nimgs * 2 + 1

    if precision is None:
        precision = max(1e-6, cell.precision * 1e2)

    for i in range(3):
        floats = scaled_kpts[:,i]
        uniq_floats_idx = np.unique((floats/precision+.5).astype(int), return_index=True)[1]
        uniq_floats = floats[uniq_floats_idx]
        fracs = [Fraction(x).limit_denominator(int(bvkmesh[i])+10) for x in uniq_floats]
        denominators = np.unique([x.denominator for x in fracs])
        common_denominator = reduce(np.lcm, denominators)
        fs = [(x * common_denominator).numerator for x in fracs]
        if cell.verbose >= logger.DEBUG3:
            logger.debug3(cell, 'dim=%d common_denominator %d  error %g',
                          i, common_denominator, abs(fs - np.rint(fs)).max())
            logger.debug3(cell, '    unique kpts %s', uniq_floats)
            logger.debug3(cell, '    frac kpts %s', fracs)
        if abs(uniq_floats - np.rint(fs)/common_denominator).max() < precision:
            bvkmesh[i] = common_denominator
        elif not bound_by_supmol:
            raise RuntimeError(f'Unable to find Monkhorst-Pack k-point mesh for {kpts}')
    return bvkmesh

def conj_images_in_bvk_cell(bvkmesh, return_pair=False):
    '''Map BvK images from L to -L modulo the supercell lattice.

    bvkmesh gives the number of primitive cells along each direction in the
    periodic BvK supercell (returned by kpts_to_bvkmesh). It is not MP k-point
    mesh.

    Return an integer array of length prod(bvkmesh).
    If return_pair is True, return each image pair once, including self-pairs.
    '''
    # Image inversion uses the same indices as a Gamma-centered MP mesh.
    return conjugate_kmesh_indices(bvkmesh, with_gamma_point=True, return_pair=return_pair)

def conjugate_kmesh_indices(kmesh, with_gamma_point=True, return_pair=False):
    '''Return the index of the -k partner of each MP mesh point.

    kmesh gives the sampling mesh, not the periodic BvK mesh.
    Points must follow cell.make_kpts(kmesh, with_gamma_point=with_gamma_point)
    ordering, with no additional shift or symmetry reduction. Wrapping points
    into the first Brillouin zone does not change the map.

    Return an integer array of length prod(kmesh). If return_pair is True,
    return an (npairs, 2) array with each pair once, including self-pairs.
    '''
    indices = [np.arange(n) for n in kmesh]
    if with_gamma_point:
        partners = [(-idx) % n for idx, n in zip(indices, kmesh)]
    else:
        # For k_j = (j + .5)/n - .5, negating k_j gives index n-1-j.
        partners = [n-1-idx for idx, n in zip(indices, kmesh)]
    nx, ny, nz = kmesh
    conj_kx, conj_ky, conj_kz = partners
    mapping = (conj_kx[:,None,None]*(ny*nz) +
               conj_ky[None,:,None]*nz + conj_kz).ravel()
    if not return_pair:
        return mapping

    idx = np.arange(len(mapping))
    mask = idx <= mapping
    return np.stack((idx[mask], mapping[mask])).T

def _kmesh_for_kpt_pairing(cell, kpts):
    # The generator metadata gives the point ordering on a standard mesh.
    if kpts.kmesh is not None and kpts.scaled_center is None:
        assert kpts.with_gamma_point is not None
        return kpts.kmesh, kpts.with_gamma_point

    # Check the actual coordinates to account for arbitrary mesh shifts.
    points = kpts.kpts
    bvkmesh = kpts_to_bvkmesh(cell, points, rcut=cell.rcut+10, bound_by_supmol=True)
    return _get_kmesh(cell, points, bvkmesh)

def conjugate_kpt_indices(cell, kpts):
    '''Return the index of -k for each k, in the input sampling order.

    Partners are matched modulo reciprocal lattice vectors, independently of
    the sampling's time_reversal flag. Raise ValueError for an unpaired point.
    '''
    kpts, _ = _normalize_kpts(cell, kpts)
    kmesh, with_gamma_point = _kmesh_for_kpt_pairing(cell, kpts)
    if kmesh is not None:
        return conjugate_kmesh_indices(kmesh, with_gamma_point, return_pair=False)

    partners = np.empty(kpts.nkpts, dtype=int)
    for k, k_conj in group_by_conj_pairs(cell, kpts.kpts, return_kpts_pairs=False):
        if k_conj is None:
            raise ValueError('Each sampled k-point must have a -k partner')
        partners[k] = k_conj
        partners[k_conj] = k
    return partners

def iter_kpt_pairs(cell, kpts, time_reversal_symmetry=None):
    '''Pair k and -k modulo reciprocal lattice vectors.

    Args:
        cell : Cell
            Provides the reciprocal lattice.
        kpts : KPointSampling, KPoints, array_like, or None
            A sampling object supplies its full set of points. Cartesian
            coordinates in Bohr^-1 can have shape (3,) or (nkpts, 3).
            None selects Gamma.
        time_reversal_symmetry : bool or None
            Enable or disable pairing explicitly. None uses the sampling
            object's time_reversal flag and defaults to True for raw input.

    Returns:
        Iterable of (i, j)
            Indices refer to the input order. Each distinct k/-k pair appears
            once. A self-conjugate point gives (i, i), and a point without a
            partner gives (i, None). With pairing disabled, every point gives
            (i, None).
    '''
    kpts, _ = _normalize_kpts(cell, kpts)
    if time_reversal_symmetry is None:
        time_reversal_symmetry = kpts.time_reversal
    if not time_reversal_symmetry:
        return zip_longest(range(kpts.nkpts), ())

    kmesh, with_gamma_point = _kmesh_for_kpt_pairing(cell, kpts)
    if kmesh is not None:
        return conjugate_kmesh_indices(kmesh, with_gamma_point, return_pair=True)
    return group_by_conj_pairs(cell, kpts.kpts, return_kpts_pairs=False)

def kk_adapted_iter(kmesh, with_gamma_point=True, return_pair_index=True):
    '''Group orbital k-point pairs by momentum transfer q = kj - ki.

    kmesh is the k-point sampling mesh supplied to
    cell.make_kpts(kmesh, with_gamma_point=with_gamma_point)

    qmesh is the transfer mesh. It has the same value as the kmesh for orbitals.
    qmesh must include gamma, regardless whether kpts are generated with
    "with_gamma_point", because the common k-shift in kj and ki cancels.
    For off-gamma sampling [2, 3, 1], qmesh is [2, 3, 1], not the larger
    periodic BvK mesh [4, 3, 1] (by kpts_to_bvkmesh).

    The transfer k-points for qmesh have the same ordering as
    qpts = cell.make_kpts(qmesh, with_gamma_point=True).

    Return is an iterator for unique transfer k-point pairs, including
    self-conjugate transfers. Each item in the iterator is
    (q_idx, minus_q_idx, ki_idx, kj_idx),
    where the first two indices select q and -q from qpts. ki_idx and kj_idx are
    arrays index the k-points satisfying kj - ki = q . ki_idx is sorted.

    Don't use the q_idx and minus_q_idx to index orbital k-points. It should
    only be used for transfer mesh (though transfer mesh can be identical to the
    kmesh when with_gamma_point=True).
    '''
    kmesh = np.asarray(kmesh)
    nkpts = np.prod(kmesh)
    # The transfer mesh (qmesh) always includes Gamma, regardless of
    # with_gamma_point.
    qmesh_pairs = conjugate_kmesh_indices(kmesh, with_gamma_point=True, return_pair=True)

    if not return_pair_index:
        return qmesh_pairs

    # double_translation_indices was originally used for Gamma-included
    # meshes. Given orbital indices i and j, kk_conserv[i, j] gives the index
    # of kj - ki on that same mesh.
    # For off-Gamma sampling, this array instead indexes the transfer mesh,
    # which follows the cell.make_kpts(kmesh, with_gamma_point=True) ordering.
    # To see why the same mapping works, consider one axis with n points:
    # off-Gamma coordinates are k_j = (j + .5)/n - .5. Shifting every point
    # by s = .5 - .5/n gives k_j + s = j/n, the Gamma-containing mesh with
    # the same index ordering. Each pair (i, j) keeps its transfer because
    # (k_j + s) - (k_i + s) = k_j - k_i. Thus off-Gamma meshes give the same
    # transfer index.
    kk_conserv = k2gamma.double_translation_indices(kmesh)

    # Evaluate ((kp[x], kp_conj[x], *np.where(kk_conserv == kp[x]))
    #           for x in independent_idx)
    # It is slow to execute np.where(kk_conserv == kp[x]).
    # np.unique is significantly faster

    _, inv_idx, counts = np.unique(
        kk_conserv.ravel(), return_inverse=True, return_counts=True)
    idx = np.argsort(inv_idx, kind='stable')
    splits = counts.cumsum()[:-1]
    kk_addrs = np.split(idx, splits)

    return ((q, q_conj, *divmod(kk_addrs[q], nkpts)) for q, q_conj in qmesh_pairs)

def reset_kpts(kpts, cell):
    '''
    Update the absolute k-points of an object wrt the input cell,
    while preserving the same fractional (scaled) k-point coordinates.
    '''
    if isinstance(kpts, KPointSampling):
        return kpts.reset(cell)
    assert isinstance(kpts, KPoints)
    if hasattr(kpts, 'reset'):
        kpts = kpts.reset(cell)
    else: # kpts.reset() is not available in pyscf 2.10
        kpts.cell = cell
        kpts._built = False
        kpts.kpts = kpts.kpts_ibz = cell.get_abs_kpts(kpts.kpts_scaled)
        kpts.build(space_group_symmetry=cell.space_group_symmetry,
                   time_reversal_symmetry=kpts.time_reversal)
    return kpts

def fft_matrix(kmesh, with_gamma_point=True):
    '''Fourier coefficients from a periodic BvK supercell to MP k-points.

    kmesh gives the Monkhorst-Pack sampling mesh, not the larger periodic BvK
    mesh used by integral routines. If with_gamma_point is False, each even
    dimension is doubled to form the periodic supercell. Odd meshes are
    unchanged.

    The result has shape (bvk_ncells, nkpts). For example, shifted [2, 3, 1]
    sampling gives a (12, 6) matrix. Its coefficients are exp(1j*L.dot(k)),
    with no normalization factor, and transform integrals as

    S_k = einsum('iLj,LK->Kij', S_bvk, fft_matrix)

    Rows follow translation_vectors_for_kmesh for the periodic supercell.
    Columns follow cell.make_kpts(kmesh, with_gamma_point=with_gamma_point).
    '''
    kmesh = np.asarray(kmesh)
    nkpts = np.prod(kmesh)
    nx, ny, nz = kmesh
    if with_gamma_point:
        bvkmesh = kmesh
        kx = np.fft.fftfreq(nx)
        ky = np.fft.fftfreq(ny)
        kz = np.fft.fftfreq(nz)
    else:
        # For even n, kpts_to_bvkmesh creates larger BvK mesh, which requires
        # twice cells for periodic boundaries
        bvkmesh = np.where(kmesh % 2 == 0, 2*kmesh, kmesh)
        # cell.make_kpts(with_gamma_point=False) uses this ks ordering
        kx = (np.arange(nx) + .5) / nx - .5
        ky = (np.arange(ny) + .5) / ny - .5
        kz = (np.arange(nz) + .5) / nz - .5
    Lx = np.arange(bvkmesh[0])
    Ly = np.arange(bvkmesh[1])
    Lz = np.arange(bvkmesh[2])
    Fx = cp.exp(cp.asarray(2j*np.pi * Lx[:,None] * kx))
    Fy = cp.exp(cp.asarray(2j*np.pi * Ly[:,None] * ky))
    Fz = cp.exp(cp.asarray(2j*np.pi * Lz[:,None] * kz))
    expLk = (Fx[:,None,None,:,None,None] *
             Fy[None,:,None,None,:,None] *
             Fz[None,None,:,None,None,:])
    return expLk.reshape(np.prod(bvkmesh), nkpts)

def _normalize_kpts(cell, kpts):
    """Return a sampling object and whether the input represents a single point.

    None selects Gamma; None and a (3,) coordinate array use the single-point
    output convention. A (nkpts, 3) array or sampling object retains the k-point
    axis, including for Gamma-only sampling.

    Arrays are Cartesian coordinates in Bohr^-1. The cell supplies the lattice
    vectors needed to construct KPointSampling. Existing KPointSampling and CPU
    KPoints instances are returned unchanged, preserving their metadata.
    """
    if isinstance(kpts, (KPointSampling, KPoints)):
        return kpts, False
    if kpts is None:
        return KPointSampling.gamma_point(cell), True
    kpts, is_single_kpt = _format_kpts_array(kpts)
    return KPointSampling.from_kpts(cell, kpts), is_single_kpt

def _format_kpts_array(kpts):
    '''Normalize k-points to an (nkpts, 3) array and flag single-point input.

    PySCF kpts convention:
        The input form determines whether integral results have a k-point axis.
        For one-electron integrals such as the overlap matrix:

        * None selects a single Gamma point and returns (nao, nao).
        * An array of shape (3,) selects a single k-point and returns (nao, nao).
        * An array of shape (nkpts, 3) selects a batch and returns
          (nkpts, nao, nao), even when nkpts == 1. For example,
          kpts=[[0, 0, 0]] retains the leading axis of length one.

        With None, the supplied cell is sampled at Gamma with periodic boundary
        conditions. Integrals are real when the operator permits it. Explicit
        single-point or batched input may produce complex arrays even when
        their values could be represented as real numbers.

        When present, axes are ordered as (spin, kpts, components, nao, nao).
        Ordinary one-electron integrals have no spin or component axis. Their
        derivatives have shape (ncomp, nao, nao) for single-point input and
        (nkpts, ncomp, nao, nao) for batched input.

    Args:
        kpts: None, array_like, KPointSampling, or CPU KPoints instance
            Sampling in the convention above. A sampling object supplies
            its full kpts array, rather than kpts_ibz, and is treated as a batch.

    Returns:
        kpts: ndarray of shape (nkpts, 3)
            Normalized sampling. None becomes a zero array of shape (1, 3).
        is_single_kpt: bool
            True for None or a (3,) input; False for batched input.
            This describes the input form, not whether sampling is at Gamma.
            The helper only normalizes sampling; callers use this flag to
            determine whether to omit the k-point axis from their output.
    '''
    is_single_kpt = True
    if kpts is None:
        return np.zeros((1, 3)), is_single_kpt

    if isinstance(kpts, (KPointSampling, KPoints)):
        return kpts.kpts, not is_single_kpt

    kpts = np.asarray(kpts)
    if kpts.ndim == 1:
        return kpts.reshape(1, 3), is_single_kpt

    assert kpts.ndim == 2
    return kpts, not is_single_kpt

def _get_kmesh(cell, kpts, bvkmesh=None):
    '''Identify a complete MP k-point mesh in cell.make_kpts ordering.

    If kpts are generated by cell.make_kpts, return (kmesh, with_gamma_point),
    which can be used to reconstruct kpts. Other parameters of cell.make_kpts
    are not supported.

    If kpts do not match the complete cell.make_kpts output, or just a subset of
    the output, return (None, None).

    bvkmesh gives the periodic BvK supercell dimensions returned by kpts_to_bvkmesh().
    '''
    if isinstance(kpts, KPointSampling):
        return kpts.kmesh, kpts.with_gamma_point

    if bvkmesh is None:
        kmesh = kpts_to_bvkmesh(cell, kpts)
    else:
        kmesh = np.array(bvkmesh, copy=True)

    with_gamma_point = False
    if np.prod(kmesh) == len(kpts):
        with_gamma_point = abs(kpts[0]).max() < 1e-10

    # Assume kpts comes directly from cell.make_kpts, with no extra shift,
    # reordering or symmetry reduction. The BvK mesh must be the minimal
    # periodic embedding, not a larger user-selected or cutoff-limited mesh.
    # Under these assumptions, its size is 1, 2, 4 or 8 times len(kpts).
    if np.prod(kmesh) != len(kpts):
        kmesh[kmesh % 2 == 0] //= 2

    if np.prod(kmesh) == len(kpts):
        reference = make_kpts(cell, kmesh, with_gamma_point=with_gamma_point)
        diff = cell.get_scaled_kpts(reference - kpts)
        # Handle wrap_around=True. Equivalent k-points can differ by integer
        diff -= np.rint(diff)
        if abs(diff).max() < 1e-7:
            return kmesh, with_gamma_point

    return None, None
