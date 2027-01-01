# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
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
PCM family solvent model
'''
# pylint: disable=C0103
import ctypes
from packaging.version import Version
import numpy
import cupy
from cupyx.scipy.special import erf
from pyscf import lib
from pyscf import gto
from pyscf.dft import gen_grid
from pyscf.dft.LebedevGrid import LEBEDEV_ORDER, MakeAngularGrid
from pyscf.data import radii
from pyscf.data.elements import is_ghost_atom
from pyscf.data.elements import charge as charge_of_element
from gpu4pyscf.solvent import _attach_solvent
from gpu4pyscf.solvent._solvent_data import solvent_db, resolve_solvent_name
from gpu4pyscf.gto import int3c1e
from gpu4pyscf.gto.int3c1e import int1e_grids
from gpu4pyscf.lib import logger, utils
from gpu4pyscf.lib.cupy_helper import dist_matrix, load_library, get_avail_mem
from cupyx.scipy.linalg import lu_factor, lu_solve
from cupyx.scipy.sparse.linalg import LinearOperator, gmres, minres

# Static (zero-frequency) dielectric constant of water at 298 K
EPS_WATER = 78.3553

# Optical (high-frequency) dielectric constant of water, roughly the square of
# its refractive index. See the QChem manual, the non-equilibrium PCM section.
EPS_OPTICAL_WATER = 1.78

# With lowmem_intermediate_storage = 'auto', the matrix-free iterative solver is
# selected when the dense O(ngrids**2) intermediates are estimated to exceed
# this fraction of the available GPU memory.
LOWMEM_AUTO_MEM_FRACTION = 0.5

try:
    libsolvent = load_library('libsolvent')
except OSError:
    libsolvent = None

@lib.with_doc(_attach_solvent._for_scf.__doc__)
def pcm_for_scf(mf, solvent_obj=None, dm=None):
    if isinstance(solvent_obj, str):
        solvent_obj = PCM(mf.mol, solvent_obj)
    if solvent_obj is None:
        solvent_obj = PCM(mf.mol)
    return _attach_solvent._for_scf(mf, solvent_obj, dm)

def pcm_for_tdscf(method, *args, **kwargs):
    msg = ('Solvent model for TDDFT methods must be initialized at SCF level. '
           'The TDDFT can then be applied as a submethod of the SCF object. '
           'For example, mf.PCM().TDA(equilibrium_solvation=False)')
    raise RuntimeError(msg)

# Inject PCM to SCF, TODO: add it to other methods later
from gpu4pyscf import scf
from gpu4pyscf import tdscf
scf.hf.RHF.PCM = pcm_for_scf
scf.uhf.UHF.PCM = pcm_for_scf
tdscf.rhf.TDBase.PCM = pcm_for_tdscf

def natm_without_ghost(mol):
    return sum(1 for element in mol.elements if not is_ghost_atom(element))

def atom_coords_without_ghost(mol, unit='Bohr'):
    nonghost_mask = [not is_ghost_atom(element) for element in mol.elements]
    return mol.atom_coords(unit=unit)[nonghost_mask]

def atom_charges_without_ghost(mol):
    nonghost_mask = [not is_ghost_atom(element) for element in mol.elements]
    return mol.atom_charges()[nonghost_mask]

def element_index_without_ghost(mol):
    return [charge_of_element(e) for e in mol.elements if not is_ghost_atom(e)]

# TABLE II,  J. Chem. Phys. 122, 194110 (2005)
XI = {
    6: 4.84566077868,
    14: 4.86458714334,
    26: 4.85478226219,
    38: 4.90105812685,
    50: 4.89250673295,
    86: 4.89741372580,
    110: 4.90101060987,
    146: 4.89825187392,
    170: 4.90685517725,
    194: 4.90337644248,
    302: 4.90498088169,
    350: 4.86879474832,
    434: 4.90567349080,
    590: 4.90624071359,
    770: 4.90656435779,
    974: 4.90685167998,
    1202: 4.90704098216,
    1454: 4.90721023869,
    1730: 4.90733270691,
    2030: 4.90744499142,
    2354: 4.90753082825,
    2702: 4.90760972766,
    3074: 4.90767282394,
    3470: 4.90773141371,
    3890: 4.90777965981,
    4334: 4.90782469526,
    4802: 4.90749125553,
    5294: 4.90762073452,
    5810: 4.90792902522,
}

modified_Bondi = radii.VDW.copy()
modified_Bondi[1] = 1.1/radii.BOHR      # modified version
#radii_table = bondi * 1.2
PI = numpy.pi

def switch_h(x):
    '''
    switching function (eq. 3.19)
    J. Chem. Phys. 133, 244111 (2010)
    notice the typo in the paper
    '''
    y = x**3 * (10.0 - 15.0*x + 6.0*x**2)
    y[x<0] = 0.0
    y[x>1] = 1.0
    return y

def gen_surface(mol, ng=302, rad=modified_Bondi, surface_discretization_method = "SWIG"):
    '''J. Phys. Chem. A 1999, 103, 11060-11079'''
    unit_sphere = cupy.asarray(MakeAngularGrid(ng))

    natm = natm_without_ghost(mol)
    if natm != mol.natm:
        logger.warn(mol, f"{mol.natm - natm} ghost atoms detected. PCM grids are assigned to real atoms only.")
    atom_coords = cupy.asarray(atom_coords_without_ghost(mol))
    N_J = ng * cupy.ones(natm)
    element_index = element_index_without_ghost(mol)
    R_J = cupy.asarray([rad[chg] for chg in element_index])
    if surface_discretization_method.upper() == "SWIG":
        R_sw_J = R_J * (14.0 / N_J)**0.5
        alpha_J = 1.0/2.0 + R_J/R_sw_J - ((R_J/R_sw_J)**2 - 1.0/28)**0.5
        R_in_J = R_J - alpha_J * R_sw_J

    grid_coords = []
    weights = []
    charge_exp = []
    switch_fun = []
    R_vdw = []
    norm_vec = []
    area = []
    gslice_by_atom = []
    p0 = p1 = 0
    for ia in range(natm):
        r_vdw = R_J[ia]

        atom_grid = r_vdw * unit_sphere[:,:3] + atom_coords[ia,:]
        riJ = dist_matrix(atom_grid, atom_coords)

        w = unit_sphere[:,3] * 4.0 * PI
        xi = XI[ng] / (r_vdw * w**0.5)

        if surface_discretization_method.upper() == "SWIG":
            diJ = (riJ - R_in_J) / R_sw_J
            diJ[:,ia] = 1.0
            diJ[diJ < 1e-8] = 0.0
            fiJ = switch_h(diJ)
        elif surface_discretization_method.upper() == "ISWIG":
            fiJ = 1 - 0.5 * (erf(xi[:, None] * (R_J[None, :] - riJ)) + erf(xi[:, None] * (R_J[None, :] + riJ)))
            fiJ[:,ia] = 1.0
            fiJ[fiJ < 1e-8] = 0
        else:
            raise NotImplementedError(f"surface_discretization_method = {surface_discretization_method} not recognized")

        swf = cupy.prod(fiJ, axis=1)
        idx = w*swf > 1e-12

        p0, p1 = p1, p1+sum(idx).get()
        gslice_by_atom.append([p0,p1])
        grid_coords.append(atom_grid[idx,:3])
        weights.append(w[idx])
        switch_fun.append(swf[idx])
        norm_vec.append(unit_sphere[idx,:3])
        charge_exp.append(xi[idx])
        R_vdw.append(cupy.ones(idx.sum().get()) * r_vdw)
        area.append(w[idx]*r_vdw**2*swf[idx])

    grid_coords = cupy.vstack(grid_coords)
    norm_vec = cupy.vstack(norm_vec)
    weights = cupy.concatenate(weights)
    charge_exp = cupy.concatenate(charge_exp)
    switch_fun = cupy.concatenate(switch_fun)
    area = cupy.concatenate(area)
    R_vdw = cupy.concatenate(R_vdw)

    surface = {
        'ng': ng,
        'gslice_by_atom': gslice_by_atom,
        'grid_coords': grid_coords,
        'weights': weights,
        'charge_exp': charge_exp,
        'switch_fun': switch_fun,
        'R_vdw': R_vdw,
        'norm_vec': norm_vec,
        'area': area,
        'atom_coords': atom_coords
    }
    if surface_discretization_method.upper() == "SWIG":
        surface.update({
            'R_in_J': R_in_J,
            'R_sw_J': R_sw_J,
        })
    elif surface_discretization_method.upper() == "ISWIG":
        surface.update({
            'R_J': R_J,
        })
    return surface

def get_F_A(surface):
    '''
    generate F and A matrix in  J. Chem. Phys. 133, 244111 (2010)
    '''
    R_vdw = surface['R_vdw']
    switch_fun = surface['switch_fun']
    weights = surface['weights']
    A = weights*R_vdw**2*switch_fun
    return switch_fun, A

def get_D_S_slow(surface, with_S=True, with_D=False):
    '''
    generate D and S matrix in  J. Chem. Phys. 133, 244111 (2010)
    The diagonal entries of S is not filled
    '''
    charge_exp  = surface['charge_exp']
    grid_coords = surface['grid_coords']
    switch_fun  = surface['switch_fun']
    norm_vec    = surface['norm_vec']
    R_vdw       = surface['R_vdw']

    xi_i, xi_j = cupy.meshgrid(charge_exp, charge_exp, indexing='ij')
    xi_ij = xi_i * xi_j / (xi_i**2 + xi_j**2)**0.5
    rij = dist_matrix(grid_coords, grid_coords)
    xi_r_ij = xi_ij * rij
    cupy.fill_diagonal(rij, 1)
    S = erf(xi_r_ij) / rij
    cupy.fill_diagonal(S, charge_exp * (2.0 / PI)**0.5 / switch_fun)

    D = None
    if with_D:
        nrij = grid_coords.dot(norm_vec.T) - cupy.sum(grid_coords * norm_vec, axis=-1)
        D = S*nrij/rij**2 -2.0*xi_r_ij/PI**0.5*cupy.exp(-xi_r_ij**2)*nrij/rij**3
        cupy.fill_diagonal(D, -charge_exp * (2.0 / PI)**0.5 / (2.0 * R_vdw))
    return D, S

def get_D_S(surface, with_S=True, with_D=False, stream=None):
    ''' Efficiently generating D matrix and S matrix in PCM models '''
    charge_exp  = surface['charge_exp']
    grid_coords = surface['grid_coords']
    switch_fun  = surface['switch_fun']
    norm_vec    = surface['norm_vec']
    R_vdw       = surface['R_vdw']
    n = charge_exp.shape[0]
    S = cupy.empty([n,n])
    D = None
    S_ptr = ctypes.cast(S.data.ptr, ctypes.c_void_p)
    D_ptr = lib.c_null_ptr()
    if with_D:
        D = cupy.empty([n,n])
        D_ptr = ctypes.cast(D.data.ptr, ctypes.c_void_p)
    if stream is None:
        stream = cupy.cuda.get_current_stream()
    err = libsolvent.pcm_d_s(
        D_ptr, S_ptr,
        ctypes.cast(grid_coords.data.ptr, ctypes.c_void_p),
        ctypes.cast(norm_vec.data.ptr, ctypes.c_void_p),
        ctypes.cast(R_vdw.data.ptr, ctypes.c_void_p),
        ctypes.cast(charge_exp.data.ptr, ctypes.c_void_p),
        ctypes.cast(switch_fun.data.ptr, ctypes.c_void_p),
        ctypes.c_int(n),
        ctypes.cast(stream.ptr, ctypes.c_void_p)
    )
    if err != 0:
        raise RuntimeError('Failed in generating PCM D and S matrices.')
    return D, S

def left_multiply_S(surface, right_vector, transpose = None, stream = None):
    charge_exp  = surface['charge_exp']
    if "grid_coords_column_major" not in surface:
        grid_coords = surface['grid_coords']
        grid_coords = cupy.ascontiguousarray(grid_coords.T)
        surface["grid_coords_column_major"] = grid_coords
    else:
        grid_coords = surface["grid_coords_column_major"]
    if "S_diag" not in surface:
        switch_fun  = surface['switch_fun']
        S_diag = numpy.sqrt(2 / numpy.pi) * charge_exp / switch_fun
        surface["S_diag"] = S_diag
    else:
        S_diag = surface["S_diag"]
    n = charge_exp.shape[0]
    assert right_vector.size == n
    S_dot_v = cupy.empty(n)
    if stream is None:
        stream = cupy.cuda.get_current_stream()
    err = libsolvent.pcm_left_multiply_s(
        ctypes.cast(S_dot_v.data.ptr, ctypes.c_void_p),
        ctypes.cast(right_vector.data.ptr, ctypes.c_void_p),
        ctypes.cast(grid_coords.data.ptr, ctypes.c_void_p),
        ctypes.cast(charge_exp.data.ptr, ctypes.c_void_p),
        ctypes.cast(S_diag.data.ptr, ctypes.c_void_p),
        ctypes.c_int(n),
        ctypes.cast(stream.ptr, ctypes.c_void_p),
    )
    if err != 0:
        raise RuntimeError('Failed in pcm_left_multiply_s')
    S_dot_v = S_dot_v.reshape(right_vector.shape)
    return S_dot_v

def left_solve_S(surface, right_vector, conv_tol = 1e-10, transpose = None, stream = None):
    charge_exp  = surface['charge_exp']
    switch_fun  = surface['switch_fun']
    if "S_diag" not in surface:
        switch_fun  = surface['switch_fun']
        S_diag = numpy.sqrt(2 / numpy.pi) * charge_exp / switch_fun
        surface["S_diag"] = S_diag
    else:
        S_diag = surface["S_diag"]
    n = charge_exp.shape[0]

    def _left_multiply_S(v):
        return left_multiply_S(surface, v, stream = stream)

    S_diag_1 = 1 / S_diag
    def _S_preconditioner(v): # Inverse of S diagonal
        return S_diag_1 * v

    operator_S = LinearOperator(shape = (n, n),
                                matvec = _left_multiply_S,
                                dtype = right_vector.dtype)
    # Preconditioning is necessary, because the diagonal of S (1/switch_fun) is very large (1e10), and S is ill-conditioned
    preconditioner_S = LinearOperator(shape = (n, n),
                                      matvec = _S_preconditioner,
                                      dtype = right_vector.dtype)

    assert right_vector.size == n
    b = right_vector.reshape(n)
    x0 = _S_preconditioner(b)
    solution, info = minres(operator_S, b, x0, tol = conv_tol, M = preconditioner_S, maxiter = 100)
    assert info == 0, f"CPCM S inversion with MINRES not converged in {info} iterations!"

    solution = solution.reshape(right_vector.shape)
    return solution

def left_multiply_D(surface, right_vector, transpose = False, stream = None):
    charge_exp  = surface['charge_exp']
    grid_coords = surface['grid_coords']
    norm_vec    = surface['norm_vec']
    R_vdw       = surface['R_vdw']
    n = charge_exp.shape[0]
    assert right_vector.size == n
    assert type(transpose) is bool
    D_dot_v = cupy.empty(n)
    if stream is None:
        stream = cupy.cuda.get_current_stream()
    err = libsolvent.pcm_left_multiply_d(
        ctypes.cast(D_dot_v.data.ptr, ctypes.c_void_p),
        ctypes.cast(right_vector.data.ptr, ctypes.c_void_p),
        ctypes.cast(grid_coords.data.ptr, ctypes.c_void_p),
        ctypes.cast(norm_vec.data.ptr, ctypes.c_void_p),
        ctypes.cast(R_vdw.data.ptr, ctypes.c_void_p),
        ctypes.cast(charge_exp.data.ptr, ctypes.c_void_p),
        ctypes.c_int(n),
        ctypes.c_bool(transpose),
        ctypes.cast(stream.ptr, ctypes.c_void_p),
    )
    if err != 0:
        raise RuntimeError('Failed in pcm_left_multiply_d')
    D_dot_v = D_dot_v.reshape(right_vector.shape)
    return D_dot_v

def left_solve_K_IEFPCM(surface, _intermediates, right_vector, conv_tol = 1e-10, transpose = False, stream = None):
    charge_exp  = surface['charge_exp']
    switch_fun  = surface['switch_fun']
    R_vdw       = surface['R_vdw']
    f_epsilon = _intermediates['f_epsilon']
    A = _intermediates['A']
    n = charge_exp.shape[0]
    assert right_vector.size == n

    if not transpose:
        def _left_multiply_K(v):
            Sv = left_multiply_S(surface, v, stream = stream)
            DASv = left_multiply_D(surface, A * Sv, stream = stream)
            return Sv - f_epsilon/(2.0*PI) * DASv
    else:
        def _left_multiply_K(v):
            DT_v = left_multiply_D(surface, v, transpose = True, stream = stream)
            SADT_v = left_multiply_S(surface, A * DT_v, stream = stream)
            Sv = left_multiply_S(surface, v, stream = stream)
            return Sv - f_epsilon/(2.0*PI) * SADT_v

    S_diag = numpy.sqrt(2 / numpy.pi) * charge_exp / switch_fun
    D_diag = -numpy.sqrt(0.5 / numpy.pi) * charge_exp / R_vdw
    K_diag = (S_diag - f_epsilon/(2.0*PI) * D_diag * A * S_diag)
    K_diag_1 = 1 / K_diag
    def _K_preconditioner(v):
        return K_diag_1 * v

    operator_K = LinearOperator(shape = (n, n),
                                matvec = _left_multiply_K,
                                dtype = right_vector.dtype)
    preconditioner_K = LinearOperator(shape = (n, n),
                                      matvec = _K_preconditioner,
                                      dtype = right_vector.dtype)
    b = right_vector.reshape(n)
    x0 = _K_preconditioner(b)
    if Version(cupy.__version__) < Version("14.0.0"):
        solution, info = gmres(operator_K, b, x0, tol = conv_tol, M = preconditioner_K, maxiter = 100)
    else:
        solution, info = gmres(operator_K, b, x0, rtol = 0, atol = conv_tol, M = preconditioner_K, maxiter = 100)
    assert info == 0, f"IEFPCM K inversion with GMRES not converged in {info} iterations!"

    solution = solution.reshape(right_vector.shape)
    return solution

def left_solve_K_SSVPE(surface, _intermediates, right_vector, conv_tol = 1e-10, transpose = None, stream = None):
    charge_exp  = surface['charge_exp']
    switch_fun  = surface['switch_fun']
    R_vdw       = surface['R_vdw']
    f_epsilon = _intermediates['f_epsilon']
    A = _intermediates['A']
    n = charge_exp.shape[0]
    assert right_vector.size == n

    def _left_multiply_K(v):
        Sv = left_multiply_S(surface, v, stream = stream)
        DASv = left_multiply_D(surface, A * Sv, stream = stream)
        DT_v = left_multiply_D(surface, v, transpose = True, stream = stream)
        SADT_v = left_multiply_S(surface, A * DT_v, stream = stream)
        return Sv - f_epsilon/(4.0*PI) * (DASv + SADT_v)

    S_diag = numpy.sqrt(2 / numpy.pi) * charge_exp / switch_fun
    D_diag = -numpy.sqrt(0.5 / numpy.pi) * charge_exp / R_vdw
    K_diag = (S_diag - f_epsilon/(2.0*PI) * D_diag * A * S_diag)
    K_diag_1 = 1 / K_diag
    def _K_preconditioner(v):
        return K_diag_1 * v

    operator_K = LinearOperator(shape = (n, n),
                                matvec = _left_multiply_K,
                                dtype = right_vector.dtype)
    preconditioner_K = LinearOperator(shape = (n, n),
                                      matvec = _K_preconditioner,
                                      dtype = right_vector.dtype)
    b = right_vector.reshape(n)
    x0 = _K_preconditioner(b)
    solution, info = minres(operator_K, b, x0, tol = conv_tol, M = preconditioner_K, maxiter = 100)
    assert info == 0, f"SSVPE K inversion with MINRES not converged in {info} iterations!"

    solution = solution.reshape(right_vector.shape)
    return solution

def _normalize_lowmem_option(val):
    '''Validate the value of PCM.lowmem_intermediate_storage.

    Allowed values are True, False (None is treated as False) and 'auto'.
    '''
    if isinstance(val, str):
        if val.lower() == 'auto':
            return 'auto'
    elif val is None or isinstance(val, (bool, numpy.bool_)):
        return bool(val)
    elif isinstance(val, (int, numpy.integer)) and val in (0, 1):
        return bool(val)
    raise ValueError(
        f"lowmem_intermediate_storage must be True, False or 'auto', got {val!r}")

def _use_lowmem(pcmobj):
    '''Whether the matrix-free (lowmem) solver is used for pcmobj.

    An explicit True/False setting is returned as is. For 'auto', the decision
    made in PCM.build() is returned, so that the energy, gradient, Hessian and
    TDSCF code paths consistently work with the intermediates that were built.

    Note: for 'auto', if the decision has not been made yet (PCM.build() has
    not been called since the last reset()), this function calls
    pcmobj.build(), which generates the surface and the intermediates.
    '''
    flag = getattr(pcmobj, 'lowmem_intermediate_storage', False)
    if not (isinstance(flag, str) and flag == 'auto'):
        return bool(flag)
    resolved = getattr(pcmobj, '_lowmem_resolved', None)
    if resolved is None:
        pcmobj.build()
        resolved = pcmobj._lowmem_resolved
    return resolved

def estimate_dense_intermediate_bytes(method, ngrids):
    '''Estimated peak GPU memory (in bytes) of the dense PCM intermediates.

    C-PCM and COSMO hold S and the lu_factor workspace. IEF-PCM and SS(V)PE
    additionally hold D and K.
    '''
    if method.upper() in ['C-PCM', 'CPCM', 'COSMO']:
        nmat = 2
    else:
        nmat = 4
    return nmat * ngrids * ngrids * 8

def from_cpu(method):
    out = lib.to_gpu(method, out=PCM(method.mol))
    out.reset()
    out.eps = method.eps
    out.eps_optical = getattr(method, 'eps_optical', None)
    return out

class PCM(lib.StreamObject):
    '''PCM with optional dielectric overrides.

    Attributes ``eps`` and ``eps_optical`` can be overwritten.

    Changing ``solvent`` preserves overrides. Setting them to ``None`` can
    restore its default.
    '''

    solvent = ''
    eps_optical = None

    from gpu4pyscf.lib.utils import to_gpu, device

    _keys = {
        'method', 'vdw_scale', 'surface', 'r_probe', 'intopt',
        'mol', 'radii_table', 'atom_radii', 'lebedev_order', 'lmax', 'eta',
        'solvent', 'eps', 'eps_optical', 'max_cycle', 'conv_tol', 'state_id', 'frozen',
        'frozen_dm0_for_finite_difference_without_response',
        'equilibrium_solvation', 'e', 'v', 'v_grids_n',
        'lowmem_intermediate_storage', 'surface_discretization_method',
    }

    def __init__(self, mol, solvent=None):
        self.mol = mol
        self.stdout = mol.stdout
        self.verbose = mol.verbose
        self.max_memory = mol.max_memory
        self.method = 'C-PCM'

        self.vdw_scale = 1.2 # default value in qchem
        self.surface = {}
        self.r_probe = 0.0
        self.radii_table = None
        self.lebedev_order = 29
        # True: matrix-free iterative solver, nothing of size O(ngrids**2) is stored.
        # False: dense matrices and LU factorization of K.
        # 'auto': choose lowmem mode if the dense intermediates do not fit
        # comfortably in the available GPU memory (decided in build()).
        self.lowmem_intermediate_storage = False
        self._lowmem_resolved = None
        self.eps = None
        self.solvent = solvent or ''
        self.surface_discretization_method = "SWIG"

        self.max_cycle = 20
        self.conv_tol = 1e-7
        self.state_id = 0

        self.frozen = False
        self.frozen_dm0_for_finite_difference_without_response = None
        self.equilibrium_solvation = False

        self.e = None
        self.v = None
        self.v_grids_n = None
        self._intermediates = {}

    def __setattr__(self, key, val):
        if key == 'solvent':
            val = self._set_solvent(val)
        elif key == 'lowmem_intermediate_storage':
            val = _normalize_lowmem_option(val)
            old = self.__dict__.get(key, None)
        super().__setattr__(key, val)
        if key in ('solvent', 'eps', 'eps_optical'):
            self.reset()
        elif key == 'lowmem_intermediate_storage':
            # The intermediates (and the 'auto' decision) were built for the
            # previous setting. Rebuild them for the new one on next use.
            if '_intermediates' in self.__dict__ and val != old:
                self.reset()

    def _set_solvent(self, solvent):
        return resolve_solvent_name(solvent)

    def get_eps(self):
        '''Return the static dielectric constant.'''
        if self.eps is not None:
            return self.eps
        if self.solvent:
            return solvent_db[self.solvent][5]
        return EPS_WATER

    def get_eps_optical(self):
        '''The optical (high-frequency) dielectric constant of the solvent.

        Only the fast, electronic part of the solvent polarization follows a
        vertical excitation. Its response is governed by the optical dielectric
        constant rather than the static one (see .equilibrium_solvation).
        '''
        if self.eps_optical is not None:
            return self.eps_optical
        if self.solvent:
            return solvent_db[self.solvent][0]**2
        eps = self.get_eps()
        if abs(eps - EPS_WATER) > 1e-6:
            logger.warn(self, 'eps_optical was not specified for eps=%g. The '
                        'optical dielectric constant of water (%g) is applied '
                        'in the non-equilibrium solvation. Please set '
                        '.eps_optical to the square of the refractive index of '
                        'the solvent in use.', eps, EPS_OPTICAL_WATER)
        return EPS_OPTICAL_WATER

    def dump_flags(self, verbose=None):
        logger.info(self, '******** %s ********', self.__class__)
        logger.info(self, 'lebedev_order = %s (%d grids per sphere)',
                    self.lebedev_order, LEBEDEV_ORDER[self.lebedev_order])
        logger.info(self, 'solvent = %s', self.solvent)
        logger.info(self, 'eps_optical = %s', self.get_eps_optical())
        logger.info(self, 'eps = %s', self.get_eps())
        logger.info(self, 'frozen = %s'       , self.frozen)
        logger.info(self, 'equilibrium_solvation = %s', self.equilibrium_solvation)
        logger.debug2(self, 'radii_table %s', self.radii_table)
        lowmem = self.lowmem_intermediate_storage
        if lowmem == 'auto':
            lowmem = getattr(self, '_lowmem_resolved', None)
            if lowmem is None:
                logger.info(self, 'lowmem_intermediate_storage = auto '
                            '(decided in build() based on the available GPU memory)')
            else:
                logger.info(self, 'lowmem_intermediate_storage = auto (resolved to %s)', lowmem)
        if lowmem:
            logger.info(self, 'running in lowmem PCM mode, nothing with size O(ngrids**2) is stored')
            logger.info(self, 'Iterative inversion convergence tolerance for K^-1 = %s', self.conv_tol)
        return self

    def _resolve_lowmem(self):
        '''Decide whether the lowmem solver is used for the current surface.'''
        flag = self.lowmem_intermediate_storage
        if flag != 'auto':
            return bool(flag)
        ngrids = self.surface['grid_coords'].shape[0]
        dense_bytes = estimate_dense_intermediate_bytes(self.method, ngrids)
        avail_mem = get_avail_mem()
        use_lowmem = dense_bytes > LOWMEM_AUTO_MEM_FRACTION * avail_mem
        if use_lowmem:
            logger.info(self, 'lowmem_intermediate_storage = auto: dense %s intermediates '
                        'for %d surface grids require ~%.2f GB, more than %g of the '
                        'available GPU memory (%.2f GB). Switching to lowmem PCM mode '
                        '(matrix-free iterative solver).',
                        self.method, ngrids, dense_bytes/1e9, LOWMEM_AUTO_MEM_FRACTION,
                        avail_mem/1e9)
        else:
            logger.debug(self, 'lowmem_intermediate_storage = auto: dense %s intermediates '
                         'for %d surface grids require ~%.2f GB, available GPU memory '
                         '%.2f GB. Using dense PCM mode.',
                         self.method, ngrids, dense_bytes/1e9, avail_mem/1e9)
        return use_lowmem

    def build(self, ng=None):
        if self.radii_table is None:
            vdw_scale = self.vdw_scale
            self.radii_table = vdw_scale * modified_Bondi + self.r_probe
        mol = self.mol
        if ng is None:
            ng = LEBEDEV_ORDER[self.lebedev_order]

        self.surface = gen_surface(mol, rad=self.radii_table, ng=ng,
                                   surface_discretization_method = self.surface_discretization_method)
        self._intermediates = {}

        epsilon = self.get_eps()
        inf = float('inf')
        if self.method.upper() in ['C-PCM', 'CPCM']:
            f_epsilon = (epsilon-1.)/epsilon if epsilon != inf else 1.0
        elif self.method.upper() == 'COSMO':
            f_epsilon = (epsilon - 1.0)/(epsilon + 1.0/2.0) if epsilon != inf else 1.0
        elif self.method.upper() in ['IEF-PCM', 'IEFPCM']:
            f_epsilon = (epsilon - 1.0)/(epsilon + 1.0) if epsilon != inf else 1.0
        elif self.method.upper() == 'SS(V)PE':
            f_epsilon = (epsilon - 1.0)/(epsilon + 1.0) if epsilon != inf else 1.0
        else:
            raise RuntimeError(f"Unknown implicit solvent model: {self.method}")

        self._lowmem_resolved = self._resolve_lowmem()
        if not self._lowmem_resolved:
            if self.method.upper() in ['C-PCM', 'CPCM', 'COSMO']:
                _, S = get_D_S(self.surface, with_S = True, with_D = False)
                K = S
                S = None
                # R = -f_epsilon * cupy.eye(K.shape[0])
            elif self.method.upper() in ['IEF-PCM', 'IEFPCM']:
                _, A = get_F_A(self.surface)
                D, S = get_D_S(self.surface, with_S = True, with_D = True)
                DA = D*A
                DAS = cupy.dot(DA, S)
                K = S - f_epsilon/(2.0*PI) * DAS
                DA = DAS = None
                # R = -f_epsilon * (cupy.eye(K.shape[0]) - 1.0/(2.0*PI)*DA)
            elif self.method.upper() == 'SS(V)PE':
                _, A = get_F_A(self.surface)
                D, S = get_D_S(self.surface, with_S = True, with_D = True)
                DA = D*A
                DAS = cupy.dot(DA, S)
                K = S - f_epsilon/(4.0*PI) * (DAS + DAS.T)
                DA = DAS = None
                # R = -f_epsilon * (cupy.eye(K.shape[0]) - 1.0/(2.0*PI)*DA)
            else:
                raise RuntimeError(f"Unknown implicit solvent model: {self.method}")

            # Warning: lu_factor function requires a work space of the same size as K
            K_LU, K_LU_pivot = lu_factor(K, overwrite_a = True, check_finite = False)
            K = None

            if self.if_method_in_CPCM_category:
                intermediates = {
                    'K_LU': cupy.asarray(K_LU),
                    'K_LU_pivot': cupy.asarray(K_LU_pivot),
                    'f_epsilon': f_epsilon,
                }
            else:
                intermediates = {
                    'S': cupy.asarray(S),
                    'D': cupy.asarray(D),
                    'A': cupy.asarray(A),
                    'K_LU': cupy.asarray(K_LU),
                    'K_LU_pivot': cupy.asarray(K_LU_pivot),
                    'f_epsilon': f_epsilon,
                }
            self._intermediates.update(intermediates)

        else:
            self._intermediates['f_epsilon'] = f_epsilon
            if self.method.upper() in ['C-PCM', 'CPCM', 'COSMO']:
                pass
            elif self.method.upper() in ['IEF-PCM', 'IEFPCM', 'SS(V)PE']:
                _, A = get_F_A(self.surface)
                self._intermediates['A'] = cupy.asarray(A)

        charge_exp  = self.surface['charge_exp']
        grid_coords = self.surface['grid_coords']
        atom_coords = atom_coords_without_ghost(mol)
        atom_charges = atom_charges_without_ghost(mol)

        intopt = int3c1e.VHFOpt(mol)
        intopt.build(1e-14)
        self.intopt = intopt

        int2c2e = mol._add_suffix('int2c2e')
        fakemol_charge = gto.fakemol_for_charges(grid_coords.get(), expnt=charge_exp.get()**2)
        fakemol_nuc = gto.fakemol_for_charges(atom_coords)
        v_ng = gto.mole.intor_cross(int2c2e, fakemol_nuc, fakemol_charge)
        v_grids_n = numpy.dot(atom_charges, v_ng)
        self.v_grids_n = cupy.asarray(v_grids_n)

    @property
    def ngrids(self):
        if self.surface is None or 'grid_coords' not in self.surface:
            self.build()
        return self.surface['grid_coords'].shape[0]

    def kernel(self, dm):
        self.e, self.v = self._get_vind(dm)
        return self.e, self.v

    def _get_vind(self, dms):
        if (not self._intermediates or
            not any(isinstance(x, cupy.ndarray) for x in self._intermediates.values())):
            self.build()
        assert dms is not None
        v_left = self._get_vgrids(dms, with_nuc = True)
        v_right = v_left

        if self.frozen_dm0_for_finite_difference_without_response is not None:
            frozen_dm0 = self.frozen_dm0_for_finite_difference_without_response
            v_right = self._get_vgrids(frozen_dm0, with_nuc = True)

        b = self.left_multiply_R(v_right.T)
        q = self.left_solve_K(b).T

        vK_1 = self.left_solve_K(v_right.T, K_transpose = True)
        qt = self.left_multiply_R(vK_1, R_transpose = True).T
        q_sym = (q + qt)/2.0

        vmat = self._get_vmat(q_sym)
        epcm = 0.5 * cupy.dot(v_left[0], q_sym[0])
        if self.frozen_dm0_for_finite_difference_without_response is not None:
            # This factor of two originates from the derivative of the PCM energy:
            # E^PCM = 0.5 * D @ I3c @ (0.5*(K^-1 @ R + R^T @ (K^-1)^T)) @ I3c @ D
            # dE^PCM/dG = 0.5 * dD/dG @ I3c @ (0.5*(K^-1 @ R + R^T @ (K^-1)^T)) @ I3c @ D
            #           + 0.5 * dD @ d(I3c @ (0.5*(K^-1 @ R + R^T @ (K^-1)^T)) @ I3c)/dG @ D
            #           + 0.5 * dD @ I3c @ (0.5*(K^-1 @ R + R^T @ (K^-1)^T)) @ I3c @ dD/dG
            # when G is the electric field, I3c, K, R doesn't depend on G, so
            # dE^PCM/dG = dD/dG @ I3c @ (0.5*(K^-1 @ R + R^T @ (K^-1)^T)) @ I3c @ D
            # when we are trying to take the numerical derivative of the above expression,
            # and we want to remove the PCM response from electric field,
            # E^PCM(dG) = D(dG) @ I3c @ (0.5*(K^-1 @ R + R^T @ (K^-1)^T)) @ I3c @ D(0)
            # where D(dG) is the perturbed density, optimized during the perturbed SCF,
            # we sometimes call it left dm,
            # and D(0) is the unperturbed density, not optimized in the perturbed SCF,
            # we call it frozen dm0 or right dm0.
            # Compared to the original E^{PCM}, the factor of 0.5 disappears.
            #
            # Refer to https://github.com/pyscf/gpu4pyscf/pull/423 for more discussion.
            epcm *= 2

        self._intermediates['q'] = q[0]
        self._intermediates['q_sym'] = q_sym[0]
        self._intermediates['v_grids'] = v_right[0]
        return epcm, vmat[0]

    def _get_qsym(self, dms, with_nuc = False):
        if (not self._intermediates or
            not any(isinstance(x, cupy.ndarray) for x in self._intermediates.values())):
            self.build()
        v_grids = self._get_vgrids(dms, with_nuc)

        b = self.left_multiply_R(v_grids.T)
        q = self.left_solve_K(b).T

        vK_1 = self.left_solve_K(v_grids.T, K_transpose = True)
        qt = self.left_multiply_R(vK_1, R_transpose = True).T
        q_sym = (q + qt)/2.0

        return q_sym[0], q[0]

    def _get_vgrids(self, dms, with_nuc = False):
        if (not self._intermediates or
            not any(isinstance(x, cupy.ndarray) for x in self._intermediates.values())):
            self.build()
        nao = dms.shape[-1]
        dms = dms.reshape(-1,nao,nao)
        if dms.shape[0] == 2:
            dms = (dms[0] + dms[1]).reshape(-1,nao,nao)
        if not isinstance(dms, cupy.ndarray):
            dms = cupy.asarray(dms)
        v_grids_e = self._get_v(dms)
        if with_nuc:
            v_grids = self.v_grids_n - v_grids_e
        else:
            v_grids = -1.0 * v_grids_e

        return v_grids

    def _get_v(self, dms):
        '''
        return electrostatic potential on surface
        '''
        charge_exp  = self.surface['charge_exp']
        grid_coords = self.surface['grid_coords']
        v_grids_e = int1e_grids(self.mol, grid_coords, dm = dms, charge_exponents = charge_exp**2, intopt = self.intopt)
        return v_grids_e

    def _get_vmat(self, q):
        assert q.ndim == 2
        charge_exp  = self.surface['charge_exp']
        grid_coords = self.surface['grid_coords']
        vmat = -int1e_grids(self.mol, grid_coords, charges = q, charge_exponents = charge_exp**2, intopt = self.intopt)
        return vmat

    def nuc_grad_method(self, grad_method):
        raise DeprecationWarning

    def grad(self, dm):
        '''This function computes intermediates for Gradients. It is intended
        for internal use only and should not be called directly by users.
        '''
        from gpu4pyscf.solvent.grad.pcm import grad_qv, grad_nuc, grad_solver
        de_solvent = grad_qv(self, dm)
        de_solvent+= grad_solver(self, dm)
        de_solvent+= grad_nuc(self, dm)
        return de_solvent

    def Hessian(self, hess_method):
        raise DeprecationWarning

    def hess(self, dm):
        '''This function computes intermediates for Hessian. It is intended
        for internal use only and should not be called directly by users.
        '''
        from gpu4pyscf.solvent.hessian.pcm import (
            analytical_hess_nuc, analytical_hess_qv, analytical_hess_solver)
        de_solvent  =    analytical_hess_nuc(self, dm, verbose=self.verbose)
        de_solvent +=     analytical_hess_qv(self, dm, verbose=self.verbose)
        de_solvent += analytical_hess_solver(self, dm, verbose=self.verbose)
        return de_solvent

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self._intermediates = None
        self._lowmem_resolved = None
        self.surface = None
        self.intopt = None
        self.e = None
        self.v = None
        self.v_grids_n = None
        self.frozen_dm0_for_finite_difference_without_response = None
        return self

    def _B_dot_x(self, dms):
        if (not self._intermediates or
            not any(isinstance(x, cupy.ndarray) for x in self._intermediates.values())):
            self.build()
        if self.frozen_dm0_for_finite_difference_without_response is not None:
            dms = self.frozen_dm0_for_finite_difference_without_response
        out_shape = dms.shape
        nao = dms.shape[-1]
        dms = dms.reshape(-1,nao,nao)

        v_grids = -self._get_v(dms)

        b = self.left_multiply_R(v_grids.T)
        q = self.left_solve_K(b).T

        vK_1 = self.left_solve_K(v_grids.T, K_transpose = True)
        qt = self.left_multiply_R(vK_1, R_transpose = True).T
        q_sym = (q + qt)/2.0

        vmat = self._get_vmat(q_sym)
        return vmat.reshape(out_shape)

    @property
    def if_method_in_CPCM_category(self):
        return self.method.upper() in ['C-PCM', 'CPCM', "COSMO"]

    def left_multiply_R(self, right_vector, R_transpose = False):
        f_epsilon = self._intermediates['f_epsilon']
        if self.if_method_in_CPCM_category:
            # R = -f_epsilon * cupy.eye(K.shape[0])
            return -f_epsilon * right_vector
        else:
            # R = -f_epsilon * (cupy.eye(K.shape[0]) - 1.0/(2.0*PI)*DA)
            if not _use_lowmem(self):
                A = self._intermediates['A']
                D = self._intermediates['D']
                DA = D*A
                if R_transpose:
                    DA = DA.T
                return -f_epsilon * (right_vector - 1.0/(2.0*PI) * cupy.dot(DA, right_vector))
            else:
                A = self._intermediates['A']
                if not R_transpose:
                    Av = A.reshape(right_vector.shape) * right_vector # Avoid multiplying shape (n,1) and (n,) resulting (n,n)
                    return -f_epsilon * (right_vector - 1.0/(2.0*PI) * left_multiply_D(self.surface, Av))
                else:
                    DT_v = left_multiply_D(self.surface, right_vector, transpose = True)
                    ADT_v = A.reshape(right_vector.shape) * DT_v # Avoid multiplying shape (n,1) and (n,) resulting (n,n)
                    return -f_epsilon * (right_vector - 1.0/(2.0*PI) * ADT_v)

    def left_solve_K(self, right_vector, K_transpose = False):
        ''' K^{-1} @ right_vector '''
        if not _use_lowmem(self):
            K_LU       = self._intermediates['K_LU']
            K_LU_pivot = self._intermediates['K_LU_pivot']
            return lu_solve((K_LU, K_LU_pivot), right_vector, trans = K_transpose, overwrite_b = False, check_finite = False)
        else:
            if self.method.upper() in ['C-PCM', 'CPCM', 'COSMO']:
                return left_solve_S(self.surface, right_vector, self.conv_tol)
            elif self.method.upper() in ['IEF-PCM', 'IEFPCM']:
                return left_solve_K_IEFPCM(self.surface, self._intermediates, right_vector, self.conv_tol, transpose = K_transpose)
            elif self.method.upper() == 'SS(V)PE':
                return left_solve_K_SSVPE(self.surface, self._intermediates, right_vector, self.conv_tol)
            else:
                raise RuntimeError(f"Unknown implicit solvent model: {self.method}")

    def to_cpu(self):
        from pyscf.solvent.pcm import PCM
        out = utils.to_cpu(self, PCM(self.mol))
        out.reset()
        out.eps = self.get_eps()
        out.eps_optical = self.get_eps_optical()
        return out
