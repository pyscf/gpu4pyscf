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

"""Full uniform k meshes, shared with GPU Berry postprocessing."""
import itertools
import operator
import numpy as np
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.lib.kpts_helper import is_zero
from gpu4pyscf.pbc.lib.kpts import KPointSampling
from gpu4pyscf.pbc.lib.kpts_helper import _normalize_kpts, _get_kmesh


def _direction_index(direction):
    direction = operator.index(direction)
    if direction not in (0, 1, 2):
        raise ValueError(f'direction must be 0, 1, or 2; got {direction}')
    return direction


def _periodic_axis_values(values, tol):
    values = np.mod(values, 1.)
    values[np.abs(values - 1.) < tol] = 0.
    values[np.abs(values) < tol] = 0.
    values = np.sort(values)

    unique = []
    for value in values:
        if not unique or value - unique[-1] > tol:
            unique.append(value)
        else:
            unique[-1] = .5 * (unique[-1] + value)
    return np.asarray(unique)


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

    @classmethod
    def from_field_kpts(cls, cell, kpts, kmesh=None, tol=1e-7):
        """Also accept raw full meshes without sampling metadata for field SCF."""
        if not isinstance(kpts, (KPoints, KPointSampling)):
            kpts = kpts.get() if hasattr(kpts, 'get') else np.asarray(kpts)
            if kpts.ndim != 2 or kpts.shape[1] != 3 or not len(kpts):
                raise ValueError(f'kpts must have shape (nk, 3), got {kpts.shape}')
            kpts = KPointSampling.from_kpts(cell, kpts)
        if not isinstance(kpts, KPoints) and kpts.kmesh is None and kmesh is None:
            scaled = kpts.kpts_scaled
            if not np.all(np.isfinite(scaled)):
                raise ValueError('kpts must be finite')
            kmesh = np.array([len(_periodic_axis_values(v, tol)) for v in scaled.T])
        self = cls.from_ksampling(cell, kpts, kmesh, tol)
        self.cell = cell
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
