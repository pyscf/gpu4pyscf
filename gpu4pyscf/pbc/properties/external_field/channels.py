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

'''Spin-resolved occupied spaces sharing one geometry/AO-link cache.

Occupation weights are spatial-orbital multiplicities: 2 for KRKS, 1 per
KUKS spin channel. They are inferred by the mean-field adapter, not a
user-selectable spin scaling.
'''
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import cupy as cp
from .field_state import FieldState, _read_branch
from .operator import enthalpy


class SpinLayout:
    '''Pack unequal alpha/beta vo spaces without padding occupied bands.

    A spin rotation has shape (Nk, nmo-nocc_s, nocc_s), which differs between
    the two spins. ``pack`` stores both as one flat vector and ``unpack``
    splits it back into the two arrays.
    '''
    def __init__(self, nk, nmo, nocc):
        self.nocc = tuple(nocc)
        self.shapes = tuple((nk, nmo-n, n) for n in nocc)
        self.sizes = tuple(int(np.prod(s)) for s in self.shapes)
        self.offsets = np.cumsum((0,)+self.sizes)

    def pack(self, values):
        return cp.concatenate([v.ravel() for v in values])

    def unpack(self, vector):
        vector = cp.asarray(vector).ravel()
        if vector.size != self.offsets[-1]:
            raise ValueError('Invalid spin orbital-rotation size')
        return tuple(vector[a:b].reshape(s) for a, b, s in
                     zip(self.offsets[:-1], self.offsets[1:], self.shapes))

    def rotate(self, coeff, direction, step):
        '''Apply the packed rotation ``step*direction`` to both spins.'''
        from .optimizer import rotation
        return cp.stack([rotation(c, x, step, n)[0] for c, x, n in
                         zip(coeff, self.unpack(direction), self.nocc)])

    def max_norm(self, direction):
        '''Largest per-k Frobenius norm over both spins, used to bound the step.'''
        return max(float(cp.max(cp.linalg.norm(x, axis=(-2, -1))))
                   for x in self.unpack(direction))


@dataclass
class SpinFieldResult:
    '''Field results of the two spin channels combined.

    ``channels`` holds the per-spin ``FieldResult`` objects. ``phases``,
    ``gradient`` (via a property) and the stacked ``hamiltonian`` keep the
    spin axis first; polarization and enthalpy are summed over spins.
    '''
    channels: tuple
    phases: tuple
    electronic: object
    ionic: object
    polarization: object
    enthalpy: float
    hamiltonian: object
    polarization_complete: bool

    @property
    def gradient(self):
        return tuple(c.data.gradient for c in self.channels)


class SpinFieldState:
    '''Independent accepted branches and orbital links, shared AO geometry.

    Both spins share the geometry-only data of the first channel (topology,
    field, gamma, active directions, lattice, AO links and the derivative
    optimizer). Any attribute that is not set here is delegated to it.
    '''
    occupation_weights = (1, 1)

    def __init__(self, cell, kpts, electric_field, singular_tol=1e-10, ao_links=None):
        first = FieldState(cell, kpts, electric_field, singular_tol=singular_tol,
                           ao_links=ao_links, occupation_weight=1)
        second = FieldState(cell, kpts, electric_field, singular_tol=singular_tol,
                            ao_links=first.ao_links, occupation_weight=1)
        self.channels = (first, second)
        self.branch = self.result = self.branch_nocc = None

    def __getattr__(self, name):
        channels = self.__dict__.get('channels')
        if channels is None:
            raise AttributeError(name)
        return getattr(channels[0], name)

    @property
    def ao_links(self):
        return self.channels[0].ao_links

    @ao_links.setter
    def ao_links(self, links):
        for channel in self.channels:
            channel.ao_links = links

    def evaluate(self, coeff, overlap, reference=None, with_hamiltonian=True,
                 full_polarization=True):
        '''Evaluate both spins; see FieldState.evaluate for the arguments.'''
        if len(coeff) != 2:
            raise ValueError('KUKS requires two occupied coefficient channels')
        if self.channels[0].ao_links is None:
            self.ao_links = self.channels[0]._build_links()
        references = (None, None) if reference is None else reference
        if len(references) != 2:
            raise ValueError('KUKS requires two independent Berry branches')
        results = tuple(s.evaluate(c, overlap, reference=r,
                        with_hamiltonian=with_hamiltonian,
                        full_polarization=full_polarization)
                        for s, c, r in zip(self.channels, coeff, references))
        complete = all(r.polarization_complete for r in results)
        ionic = results[0].ionic
        electronic = sum(r.electronic for r in results) if complete else None
        polar = ionic+electronic if complete else None
        # Each channel evaluator contains its ionic term; count it once.
        energy = sum(r.enthalpy for r in results)-enthalpy(self.cell, self.electric_field, ionic)
        h = cp.stack([r.hamiltonian for r in results]) if with_hamiltonian else None
        return SpinFieldResult(results, tuple(r.phases for r in results),
                               electronic, ionic, polar, energy, h, complete)

    def accept(self, result):
        '''Commit the accepted branch of each spin channel.'''
        for state, channel in zip(self.channels, result.channels):
            state.accept(channel)
        self.branch = tuple(s.branch for s in self.channels)
        self.result = result

    def reset(self):
        for channel in self.channels:
            channel.reset()
        self.branch = self.result = self.branch_nocc = None

    def save_branch(self, path, nocc):
        '''Save both spin branches in the version-2 two-channel JSON format.'''
        if self.result is None or not self.result.polarization_complete:
            raise RuntimeError('Complete the polarization before saving a branch')
        data = self.identity()
        data.update(version=2, occupation_weights=list(self.occupation_weights),
                    nocc=list(nocc), phases=[[p.tolist() for p in channel] for channel in self.branch])
        Path(path).write_text(json.dumps(data, indent=2)+'\n')

    def load_branch(self, path):
        '''Load both spin branches, rejecting single-channel files.'''
        branches, counts = _read_branch(path, self.topology, self.occupation_weights)
        for channel, phases, n in zip(self.channels, branches, counts):
            channel.branch, channel.branch_nocc = phases, n
        self.branch, self.branch_nocc = branches, counts
        return self
