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

'''Common electric-enthalpy mixin of the periodic external-field solvers.

At fixed integer occupations, minimize H = E_KS - Omega E.P with
C_o^H S C_o = I. This module holds what KRKS and KUKS share: the entry
point, initialization, the zero-field bootstrap, the hooks of the ordinary
SCF/DIIS driver, the CG/Newton dispatch, convergence and the Berry branch
life cycle. The occupation-dependent hooks live in krks.py and kuks.py.

See Souza, Iniguez and Vanderbilt, Phys. Rev. Lett. 89, 117602 (2002),
doi:10.1103/PhysRevLett.89.117602.
'''
from dataclasses import dataclass

import numpy as np
import cupy as cp
from pyscf import lib
from gpu4pyscf.lib import logger

from .field_state import polarization, save_branch, load_branch
from .operator import OrbitalState


@dataclass
class OrbitalBasis:
    '''Fixed-geometry arrays shared by the solver hooks.

    Attributes:
        overlap: AO overlap matrix S.
        x: Canonical orthogonalization X = S^(-1/2).
        hcore: Core Hamiltonian.
    '''
    overlap: object
    x: object
    hcore: object


def _band_gap(energies, occupied):
    '''Lowest empty minus highest occupied orbital energy, over all k points.'''
    return (np.where(occupied, np.inf, energies).min()
            - np.where(occupied, energies, -np.inf).max())


def add_external_field(mf, electric_field=(0., 0., 0.), solver='scf',
                       singular_tol=1e-10, orbital_optimizer=None):
    '''Return ``mf`` extended by a homogeneous periodic electric field.

    Args:
        mf : GPU KRKS or collinear KUKS on a full k mesh. An existing
            external-field wrapper is unwrapped first, keeping its orbitals.
        electric_field : Cartesian field vector in Hartree atomic units.
        solver : ``'scf'`` reuses the ordinary SCF/DIIS driver with the field
            operator added to the Fock matrix. ``'cg'`` minimizes the
            enthalpy by orbital conjugate gradients. ``'newton'`` (alias
            ``'ciah'``) uses the augmented KS+Berry Hessian.
        singular_tol : Minimum singular value accepted for occupied Berry links.
        orbital_optimizer : Optional replacement for the CG/Newton minimizer,
            called as ``optimizer(mf, mo_coeff)`` and returning the new
            orbitals and their ``OrbitalState``.

    Returns:
        The mean field with the ``ExternalFieldKRKS`` or ``ExternalFieldKUKS``
        mixin. Call ``kernel()`` to solve it;
        ``undo_external_field()`` removes the mixin again.
    '''
    from gpu4pyscf.pbc.dft.krks import KRKS
    from gpu4pyscf.pbc.dft.kuks import KUKS
    if not isinstance(mf, (KRKS, KUKS)):
        raise TypeError('Periodic external_field requires a GPU KRKS or KUKS instance')
    if not isinstance(mf, KUKS) and mf.cell.spin != 0:
        raise NotImplementedError('Only nonmagnetic closed-shell KRKS is supported')
    if getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('Spinor/X2C external fields are unsupported')
    if getattr(mf, 'smearing_method', None) is not None:
        raise NotImplementedError('Smearing is unsupported')
    if solver == 'ciah':
        solver = 'newton'
    if solver not in ('scf', 'cg', 'newton'):
        raise ValueError('Use solver=scf/cg/newton')
    base = mf.undo_external_field() if isinstance(mf, ExternalField) else mf
    from .krks import ExternalFieldKRKS
    from .kuks import ExternalFieldKUKS
    mixin = ExternalFieldKUKS if isinstance(base, KUKS) else ExternalFieldKRKS
    return lib.set_class(mixin(base, electric_field, solver, singular_tol,
                              orbital_optimizer),
                         (mixin, base.__class__))


class ExternalField:
    '''Marker base class of the external-field mixins.'''
    __name_mixin__ = 'ExternalField'


class ExternalFieldSCF(ExternalField):
    '''Electric-enthalpy mixin shared by the KRKS and KUKS solvers.

    With ``solver='scf'`` the ordinary SCF driver runs unchanged except for
    three hooks: ``get_fock`` adds the Hermitian field operator, ``make_rdm1``
    tracks the orbitals produced by the driver, and ``get_grad`` reports the
    field residual. The ``cg`` and ``newton`` solvers bypass the driver and
    rotate orbitals directly.

    Subclasses define ``occupation_weights`` and ``_field_state_cls`` and
    implement the occupation-dependent hooks: ``_initialize_field``,
    ``_evaluate_field``, ``_gradient``, ``_field_hamiltonian``, ``get_grad``,
    ``_occupied``, ``_counts`` and ``_spin_pairs``.
    '''
    # Attributes this mixin adds to the ordinary mean-field object.
    _keys = {'electric_field', 'solver', 'singular_tol', 'conv_tol_dm',
             'orbital_optimizer', 'max_stepsize', 'e_ks', 'e_field',
             'ah_max_cycle', 'ah_start_tol', 'ah_level_shift', 'ah_lindep',
             'max_line_search',
             'ao_links', 'nocc', 'history'}

    def __init__(self, mf, electric_field, solver, singular_tol, orbital_optimizer):
        self.__dict__.update(mf.__dict__)
        self.electric_field = np.asarray(electric_field, dtype=float)
        if self.electric_field.shape != (3,) or not np.all(np.isfinite(self.electric_field)):
            raise ValueError('electric_field must be a finite Cartesian vector')
        self.solver = solver
        self.singular_tol = singular_tol
        self.orbital_optimizer = orbital_optimizer
        # Joint convergence criteria: enthalpy (mf.conv_tol), orbital gradient
        # and density change.
        self.conv_tol_grad = getattr(mf, 'conv_tol_grad', None) or np.sqrt(mf.conv_tol)
        self.conv_tol_dm = max(np.sqrt(mf.conv_tol), 1e-7)
        # Orbital optimizer controls, shared by CG and Newton.
        self.max_stepsize = .15
        self.max_line_search = 25
        # Augmented-Hessian (CIAH) microiteration controls.
        self.ah_max_cycle = 20
        self.ah_start_tol = .1
        self.ah_level_shift = 0.
        self.ah_lindep = 1e-14
        # Solver state, populated by kernel().
        self._field_state = None
        self._branch = self._initial_branch = None
        self.history = []
        self._bootstrap_ready = mf.converged
        self.converged = False
        self.e_ks = self.e_field = None
        self._field_running = False
        self._active_only = False
        # The field operator is not time-reversal symmetric in general.
        self.time_reversal_symmetry = False

    def undo_external_field(self):
        '''Remove the field mixin, retaining current orbitals and settings.'''
        obj = lib.view(self, lib.drop_class(self.__class__, ExternalField))
        # Drop the mixin's attributes from the view; ``self`` keeps them.
        for key in self._keys | {
                '_basis', '_field_state', '_branch', '_initial_branch', '_result',
                '_field_dm', '_field_running', '_active_only', '_density_norm',
                '_last_dm', '_cput1', '_newton_start', '_restart_path',
                '_bootstrap_ready',
                # KUKS additions.
                '_channel_layout', '_spin_electrons'}:
            obj.__dict__.pop(key, None)
        return obj

    def _bootstrap_scf(self):
        '''Ordinary mean-field view, used only for the zero-field bootstrap.'''
        return self.undo_external_field()

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        logger.info(self, 'Periodic electric field (a.u.) = %s; solver = %s',
                    self.electric_field, self.solver)
        return self

    def reset(self, cell=None):
        '''Discard the field state; geometry links are rebuilt on the next run.'''
        super().reset(cell)
        self._bootstrap_ready = False
        self._field_state = None
        self._branch = self._initial_branch = None
        for key in ('ao_links', '_basis', '_result', '_field_dm'):
            self.__dict__.pop(key, None)
        self.converged = False
        return self

    # ------------------------------------------------------------------
    # Initialization: occupations, metric and the zero-field reference.
    # ------------------------------------------------------------------

    @staticmethod
    def _occupied_first(coeff, occupied):
        '''Reorder each k point's orbitals so that occupied bands come first.'''
        return cp.stack([c[:, np.r_[np.flatnonzero(o), np.flatnonzero(~o)]]
                         for c, o in zip(coeff, occupied)])

    def _initialize_field_state(self):
        '''Build the geometry data: metric, hcore and the field state.'''
        overlap = cp.asarray(super().get_ovlp())
        se, su = cp.linalg.eigh(overlap)
        if float(se.min()) < 1e-9:
            raise ValueError('Near-linear-dependent AO basis; external field requires a nonsingular metric')
        # Canonical orthogonalization X = S^(-1/2). eig() and energy_tot(dm)
        # both use it, so orbitals and densities stay mutually consistent.
        self._basis = OrbitalBasis(overlap, su / cp.sqrt(se)[:, None, :],
                                    cp.asarray(super().get_hcore()))
        self._check_orthonormal()
        if self._field_state is None:
            self._field_state = self._field_state_cls(
                self.cell, self.kpts, self.electric_field, singular_tol=self.singular_tol,
                ao_links=getattr(self, 'ao_links', None))
        if getattr(self, '_restart_path', None) is not None:
            self._field_state.load_branch(self._restart_path)
            self._restart_path = None
        if self._field_state.branch_nocc not in (None, self.nocc):
            raise ValueError('Branch state occupied band count does not match')
        # newton() may already carry a branch from its source mean field.
        if self._field_state.branch is not None:
            self._initial_branch = self._field_state.branch

    def _check_orthonormal(self):
        '''Require S-orthonormal occupied orbitals once, before any evaluation.'''
        error = 0.
        for coeff, nocc in zip(self._occupied(), self._counts()):
            if nocc:
                error = max(error, float(cp.max(cp.abs(
                    coeff.conj().swapaxes(-1, -2) @ self._basis.overlap @ coeff
                    - cp.eye(nocc)))))
        if error > 1e-7:
            raise ValueError(f'Occupied orbitals are not S-orthonormal: {error:.3g}')

    def _check_zener_gap(self, occupied):
        '''Reject a metallic reference or a field beyond the discrete Zener scale.

        The field shifts the electronic energy by E.a_alpha per cell along a
        string. Over the N_alpha cells of a closed string the drop
        N_alpha*E.a_alpha must stay below the zero-field gap, otherwise
        occupied and empty bands cross. The check is skipped when the
        zero-field orbital energies are not available.

        Args:
            occupied: Boolean mask selecting the occupied input orbitals in
                ``self.mo_energy``.
        '''
        energies = cp.asnumpy(self.mo_energy) if self.mo_energy is not None else None
        if energies is None:
            return
        drops = self._field_state.topology.kmesh * abs(
            self._field_state.lattice @ self.electric_field)
        for energies_spin, mask in self._spin_pairs(energies, occupied):
            gap = _band_gap(energies_spin, mask)
            if gap <= 0 or np.any(drops >= gap):
                raise ValueError('Zero-field state is metallic or field exceeds discrete Zener scale')

    # ------------------------------------------------------------------
    # Energy and gradient evaluation.
    # ------------------------------------------------------------------

    def evaluate_orbitals(self, coeff, reference=None, with_operator=False):
        '''Evaluate the electric enthalpy and its orbital gradient.

        Trial evaluation does not commit a Berry branch or diagonalize H_E.
        During SCF/CG/Newton only active string directions are evaluated;
        outside the solver this callback returns complete three-component polarization.

        Args:
            coeff: Orbitals with the ``nocc`` occupied bands first.
            reference: Berry phases of the accepted branch to stay close to.
            with_operator: Also build the Hermitian field operator H_E.

        Returns:
            OrbitalState: ``(enthalpy, e_ks, dm, fock, result, gradient)``.
            ``fock`` is the KS Fock matrix without the field operator and
            ``result`` the ``FieldResult``.
        '''
        dm = super().make_rdm1(coeff, self.mo_occ)
        v = super().get_veff(self.cell, dm)
        f = self._basis.hcore + v
        e_ks = float(super().energy_tot(dm, self._basis.hcore, v))
        result = self._evaluate_field(coeff, reference=reference, with_operator=with_operator,
            full_polarization=not self._active_only)
        return OrbitalState(e_ks + result.enthalpy, e_ks, dm, f, result,
                            self._gradient(coeff, f, result))

    @staticmethod
    def reference_state(state):
        '''Accepted Berry phases of a state, used as the branch of trial steps.'''
        return state.result.phases

    def _accept(self, coeff, state):
        '''Commit accepted orbitals together with their Berry branch.'''
        self.mo_coeff = coeff
        self.e_tot, self.e_ks = state.enthalpy, state.e_ks
        self._result = state.result
        self.e_field = self._result.enthalpy
        self._field_dm = state.dm.copy()
        self._field_state.accept(self._result)
        self._branch = self._result.phases
        # Orbital energies of the generally noncanonical occupied gauge.
        self.mo_energy = cp.real(cp.diagonal(
            coeff.conj().swapaxes(-1, -2) @ state.fock @ coeff, axis1=-2, axis2=-1))
        self.scf_summary.update(e_ks=self.e_ks, e_field=self.e_field)
        if self.solver != 'scf':
            self.cycles = len(self.history)

    # ------------------------------------------------------------------
    # Solvers.
    # ------------------------------------------------------------------
    def kernel(self, dm0=None, mo_coeff=None, mo_occ=None, **kwargs):
        '''Converge the electric enthalpy and return it.

        Without ``mo_coeff``, a temporary ordinary SCF first converges the
        zero-field reference. With ``mo_coeff`` and ``mo_occ``, start from
        those orbitals instead; their occupations must be integers.
        '''
        # Establish a complete initial branch once, update active directions
        # throughout SCF/CG, then restore complete observables on convergence.
        self._active_only = False
        cput0 = logger.init_timer(self)
        try:
            self._kernel(dm0, mo_coeff, mo_occ, **kwargs)
        finally:
            self._active_only = False
        self._complete_polarization()
        logger.timer(self, 'external-field %s' % self.solver, *cput0)
        return self.e_tot

    def _complete_polarization(self):
        '''Evaluate the inactive string directions at the converged orbitals.'''
        if not (self.converged and self._field_state is not None
                and not self._result.polarization_complete):
            return
        # No additional KS density/J/XC evaluation is needed here.
        self._result = self._evaluate_field(self.mo_coeff, reference=self._branch, full_polarization=True)
        self._field_state.accept(self._result)
        self._branch = self._result.phases
        self.e_field = self._result.enthalpy
        self.e_tot = self.e_ks+self.e_field
        self.scf_summary.update(e_field=self.e_field)
        if self.history:
            self.history[-1].update(polarization=self.polarization().tolist(),
                                    polarization_complete=True)

    def _kernel(self, dm0=None, mo_coeff=None, mo_occ=None, **kwargs):
        bootstrap_converged = self.converged or self._bootstrap_ready
        self.history = []
        self.converged = False
        start = self.__dict__.pop('_newton_start', None)
        if mo_coeff is None and start is not None:
            mo_coeff, mo_occ = start
        if mo_coeff is None:
            # _zero_field_orbitals raises unless the bootstrap converged.
            mo_coeff, mo_occ = self._zero_field_orbitals(dm0, bootstrap_converged)
            bootstrap_converged = True
        elif mo_occ is None:
            raise ValueError('mo_occ is required with mo_coeff')
        c = self._initialize_field(mo_coeff, mo_occ)
        state = self.evaluate_orbitals(c, self._initial_branch, True)
        self._accept(c, state)
        self._initial_branch = self._branch
        if not np.any(self.electric_field) and self.solver != 'newton':
            # Zero field: the reference orbitals only need to be stationary.
            self.converged = bool(bootstrap_converged and
                float(cp.linalg.norm(state.gradient)) < self.conv_tol_grad)
            return self.e_tot
        self._active_only = True
        if self.solver in ('cg', 'newton') or self.orbital_optimizer is not None:
            # _record() logs the wall time of each CG/Newton step against this reference.
            self._cput1 = logger.init_timer(self)
            self._optimize_orbitals(c, state)
        else:
            self._run_scf_driver(**kwargs)
        if not self.converged:
            logger.warn(self, 'External-field %s did not converge in %d cycles',
                        self.solver, self.max_cycle)
        return self.e_tot

    def _zero_field_orbitals(self, dm0, bootstrap_converged):
        '''Converge a temporary ordinary SCF and return its orbitals.

        The temporary view is discarded afterwards; no secondary SCF object is
        stored on the wrapper.
        '''
        base = self._bootstrap_scf()
        base.converged = bootstrap_converged
        if not base.converged:
            base.kernel(dm0=dm0)
        if not base.converged:
            raise RuntimeError('Zero-field bootstrap did not converge')
        self.mo_energy = base.mo_energy
        return base.mo_coeff, base.mo_occ

    def _optimize_orbitals(self, c, state):
        '''Run the CG or Newton orbital optimizer, or a custom replacement.'''
        from .optimizer import minimize, LineSearchError
        if self.solver == 'newton':
            from .newton import minimize
        optimizer = self.orbital_optimizer or minimize
        try:
            if self.solver == 'newton' and self.orbital_optimizer is None:
                c, state = optimizer(self, c, state=state)
            else:
                c, state = optimizer(self, c)
        except LineSearchError as error:
            # Keep the last accepted orbitals and branch for inspection.
            self._accept(error.coeff, error.state)
            raise
        self._accept(c, state)

    def _run_scf_driver(self, **kwargs):
        '''Solve with the ordinary SCF/DIIS driver and the field hooks below.'''
        # The driver supplies DIIS, logging, density construction, checkpoints
        # and the callback lifecycle.
        self._field_running = True
        self._last_dm = super().make_rdm1(self.mo_coeff, self.mo_occ)
        self._density_norm = 0.
        try:
            super().scf(dm0=self._last_dm, **kwargs)
        finally:
            self._field_running = False
        final = self.evaluate_orbitals(self.mo_coeff, self._branch)
        self._accept(self.mo_coeff, final)
        # The driver stops on |get_grad| and the energy change. Recheck all
        # three criteria here before reporting convergence.
        self.converged = bool(self.converged and
            float(cp.linalg.norm(final.gradient)) < self.conv_tol_grad and
            self._density_norm < self.conv_tol_dm)

    scf = kernel

    # ------------------------------------------------------------------
    # Hooks used by the ordinary SCF driver while _field_running is set.
    # ------------------------------------------------------------------
    def make_rdm1(self, mo_coeff=None, mo_occ=None, **kwargs):
        '''Density matrix; during the SCF run also track the driver's orbitals.

        The ordinary driver calls this after each diagonalization. The new
        orbitals become the current Berry state, and the density change feeds
        the convergence residual reported by ``get_grad``.
        '''
        dm = super().make_rdm1(mo_coeff, mo_occ, **kwargs)
        if self._field_running and mo_coeff is not None:
            self.mo_coeff, self.mo_occ = mo_coeff, mo_occ
            self._density_norm = float(cp.asnumpy(cp.linalg.norm(dm-self._last_dm)))
            self._last_dm = dm
            result = self._evaluate_field(mo_coeff,
                reference=self._branch, full_polarization=not self._active_only)
            self._field_state.accept(result)
            self._result, self._branch = result, result.phases
            self._field_dm = dm.copy()
        return dm

    def get_fock(self, h1e=None, s1e=None, vhf=None, dm=None, *args, **kwargs):
        '''Fock matrix with the Hermitian field operator added to hcore.'''
        if self._field_state is None:
            return super().get_fock(h1e, s1e, vhf, dm, *args, **kwargs)
        if h1e is None:
            h1e = self._basis.hcore
        if self._result.hamiltonian is None:
            self._result.hamiltonian = self._field_hamiltonian()
        # Pass H_E as a one-electron addition to base DIIS/damping machinery.
        return super().get_fock(h1e+self._result.hamiltonian, s1e, vhf, dm,
                                *args, **kwargs)

    def _result_for_density(self, dm):
        '''Berry result of an integer occupied projector on the current branch.

        SCF strips orbital tags from dm. Reuse a result only when its density
        matches exactly; otherwise recover an S-orthonormal occupied gauge.
        Fractional/non-idempotent densities do not define this functional.
        This trial evaluation never commits a Berry branch.
        '''
        dm = cp.asarray(dm)
        cached = getattr(self, '_field_dm', None)
        if cached is not None and dm.shape == cached.shape and cp.array_equal(dm, cached):
            return self._result
        spin_resolved = len(self.occupation_weights) == 2
        expected = (2,) + self._basis.overlap.shape if spin_resolved else self._basis.overlap.shape
        if dm.shape != expected:
            raise ValueError('Density shape does not match the external-field spin/k mesh')
        if not bool(cp.all(cp.isfinite(dm))):
            raise ValueError('External-field density must be finite')
        densities = dm if spin_resolved else (dm,)
        ranks = self.nocc if spin_resolved else (self.nocc,)
        sx = self._basis.overlap @ self._basis.x
        coeff = [self._projector_coefficients(sx.conj().swapaxes(-1, -2) @ density @ sx, weight, rank)
                 for density, weight, rank in zip(densities, self.occupation_weights, ranks)]
        c = coeff[0] if len(coeff) == 1 else cp.stack(coeff)
        return self._evaluate_field(c, reference=self._branch,
                                    full_polarization=not self._active_only)

    def _projector_coefficients(self, projector, weight, rank):
        '''Orbitals of an occupied projector ``X^H dm X`` with eigenvalues weight/0.

        The returned coefficients hold the ``rank`` occupied orbitals first,
        followed by the virtual ones.
        '''
        if float(cp.max(cp.abs(projector-projector.conj().swapaxes(-1, -2)))) > 1e-7:
            raise ValueError('External-field density must be Hermitian')
        occupations, u = cp.linalg.eigh((projector+projector.conj().swapaxes(-1, -2))*.5)
        target = cp.zeros_like(occupations)
        if rank:
            target[:, -rank:] = weight
        if float(cp.max(cp.abs(occupations-target))) > 1e-7:
            raise ValueError('External-field energy requires a fixed integer occupied projector; '
                             'use evaluate_orbitals for orbital trials')
        return self._basis.x @ u[:, :, ::-1]

    def energy_tot(self, dm=None, h1e=None, vhf=None):
        '''Electric enthalpy of a density: KS energy plus the Berry field coupling.

        ``dm`` must be the density of the fixed integer occupied projector.
        Another valid projector is evaluated on the current branch without
        being committed.
        '''
        if self._field_state is None:
            return float(super().energy_tot(dm, h1e, vhf))
        if dm is None:
            dm = super().make_rdm1(self.mo_coeff, self.mo_occ)
        result = self._result_for_density(dm)
        # result.enthalpy is only the field coupling -Omega E.P;
        # e is the ordinary KS total energy at the same density.
        e = float(super().energy_tot(dm, h1e, vhf))
        if result is self._result:
            self.e_ks, self.e_field = e, result.enthalpy
        return e+result.enthalpy

    def eig(self, h, s, **kwargs):
        '''Diagonalize in the canonical basis of this mixin.

        Sharing ``self._basis.x`` with ``_result_for_density`` keeps orbitals
        and densities consistent throughout the field run.
        '''
        if not self._field_running:
            return super().eig(h, s, **kwargs)
        x = self._basis.x
        f = x.conj().swapaxes(-1, -2) @ h @ x
        e, u = cp.linalg.eigh((f+f.conj().swapaxes(-1, -2))*.5)
        return e, x @ u

    # ------------------------------------------------------------------
    # Iteration records and convergence.
    # ------------------------------------------------------------------
    def _record(self, cycle, state, old, **diagnostics):
        '''Append one accepted CG/Newton step to ``history`` and the callback.

        The callback receives the environment of the ordinary SCF driver
        (``mf``, ``cycle``, ``e_tot``, ``norm_gorb``, ...), plus the history
        ``row`` with the optimizer diagnostics.
        '''
        row = dict(cycle=cycle+1, enthalpy=float(state.enthalpy), e_ks=state.e_ks,
                   delta_e=float(state.enthalpy-old.enthalpy),
                   gradient_norm=float(cp.asnumpy(cp.linalg.norm(state.gradient))),
                   density_norm=float(cp.asnumpy(cp.linalg.norm(state.dm-old.dm))),
                   polarization=(None if state.result.polarization is None else
                                 state.result.polarization.tolist()),
                   polarization_complete=state.result.polarization_complete,
                   solver=self.solver, **diagnostics)
        self.history.append(row)
        logger.info(self, 'external-field %s cycle %d H=%.12g |g|=%.3g |dD|=%.3g',
                    self.solver, cycle+1, row['enthalpy'], row['gradient_norm'], row['density_norm'])
        self._cput1 = logger.timer(self, 'external-field %s cycle= %d' % (self.solver, cycle+1),
                                   *self._cput1)
        if self.callback:
            self.callback(dict(mf=self, cycle=cycle, e_tot=state.enthalpy,
                               last_hf_e=old.enthalpy, norm_gorb=row['gradient_norm'],
                               norm_ddm=row['density_norm'], mo_coeff=self.mo_coeff,
                               mo_occ=self.mo_occ, dm=state.dm, fock=state.fock,
                               vhf=state.fock-self._basis.hcore, row=row))

    def _is_converged(self, state, old):
        '''Joint convergence of enthalpy, orbital gradient and density.'''
        return (abs(state.enthalpy-old.enthalpy) < self.conv_tol and
                float(cp.asnumpy(cp.linalg.norm(state.gradient))) < self.conv_tol_grad and
                float(cp.asnumpy(cp.linalg.norm(state.dm-old.dm))) < self.conv_tol_dm)

    # ------------------------------------------------------------------
    # Unsupported operations and public helpers.
    # ------------------------------------------------------------------
    def to_gpu(self):
        raise NotImplementedError('Convert the ordinary mean field before add_external_field')

    def to_cpu(self):
        raise NotImplementedError('Convert the ordinary mean field before add_external_field')

    def get_bands(self, *args, **kwargs):
        # Interpolating H_E to arbitrary new k points is nontrivial: it depends
        # on occupied orbitals and neighboring Berry links, not just density.
        raise NotImplementedError('External-field arbitrary k-point bands are unsupported')

    def as_scanner(self):
        raise NotImplementedError('External-field geometry scanning needs link-cache reset')

    def Hessian(self):
        raise NotImplementedError('External-field Hessian is not implemented')

    # Keep method-style compatibility; implementations live outside the mixin.
    polarization = polarization
    save_branch = save_branch
    load_branch = load_branch

    def newton(self):
        '''Return a copy using the full KS+Berry augmented-Hessian optimizer.

        Reuse current orbitals on kernel(), while branch state is independent
        of the source wrapper. Geometry AO links may be shared read-only.
        '''
        out = self.copy()
        out.solver = 'newton'
        out.orbital_optimizer = None
        out._field_state = None
        out._branch = None
        out._initial_branch = self._branch
        if self._field_state is not None:
            out.ao_links = self._field_state.ao_links
        if getattr(self, 'mo_coeff', None) is not None and getattr(self, 'mo_occ', None) is not None:
            out._newton_start = (self.mo_coeff, self.mo_occ)
        out.history = []
        out.converged = False
        return out

    def stress(self, *args, **kwargs):
        raise NotImplementedError('External-field stress is not implemented')
