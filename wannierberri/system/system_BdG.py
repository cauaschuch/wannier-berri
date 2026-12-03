"""BdG system builder. The k-space assembly remains in the existing backend."""
import numpy as np

from ..symmetry.BdG_pairing import Pairing, normalize_channels
from ..fourier.rvectors import Rvectors
from .system_R import System_R


class System_BdG(System_R):
    """Build the electron-block container used by the existing BdG backend.

    gap : float or sequence of complex
        Pairing amplitudes in eV, one per channel.
    channel : None, list[int], or list[list[int]]
        Spatial orbital indices, not spinor indices. None/[] pairs all.
    soc : bool
        Whether the input Hamiltonian includes SOC (legacy default True).
    spinful : bool or None
        Whether the input has explicit spin-interlaced degrees of freedom.
        None preserves legacy behavior: spinful=soc. No automatic doubling.
    pairing : None or {'constant','extended_s','harmonic','lattice'}
        None selects constant unless irrep or l is given, then harmonic.
    irrep : str or None
        Mulliken label. None in a generated mode discovers all irreps.
    l : int or sequence of int or None
        Harmonic degrees. None searches 0 through l_max.
    parity : None, 'even', 'odd', 'mixed'
        Momentum parity filter in this intraorbital model.
    basis_idx : int or None
        Copy index within a selected irrep and sector.
    eta : sequence of complex or None
        Coefficients of the components of one copy. Default first component.
    pairing_R, pairing_bonds : integer reduced real-space translations
        Seeds for symmetry-completed lattice harmonics.
    k_coordinates : 'reduced' or 'cartesian'
        Coordinates of k passed to Pairing.calculate_Pairing_mat(k).
        Cartesian k is in inverse Angstrom; reduced k includes 2*pi internally.
    k_ref : float
        Reference inverse Angstrom used to make continuum harmonics dimensionless.
    symmetry_frame : ndarray or None
        Columns are conventional orthonormal axes in input Cartesian frame.
    class_map : dict or None
        Optional explicit table label -> computed conjugacy class index mapping.
    normalize_eta : bool
        Normalize eta to unit Euclidean norm by default.
    show_irreps, show_basis : bool
        Print available irreps/generated basis coefficients.

    Notes
    -----
    This class intentionally keeps the existing electron-only real-space Ham
    storage and leaves the hole/pairing blocks to the downstream k-space code.
    Neither arbitrary orbital sewing matrices nor nonsymmorphic gap symmetry
    are implemented here. Scalar input assumes the reduced singlet Nambu block.
    """

    def __init__(self, system, silent=True, mu=0.0, parity=None,
                 channel=None, gap=5e-3, irrep=None, soc=True,
                 only_intra=True, show_irreps=True, *, spinful=None,
                 pairing=None, l=None, l_max=3, basis_idx=None, eta=None,
                 pairing_R=(1,0,0), pairing_bonds=None,
                 k_coordinates='reduced', k_ref=1., symmetry_frame=None,
                 class_map=None, normalize_eta=True, show_basis=False):
        if not isinstance(system, System_R):
            raise TypeError(f'system must be System_R, got {type(system)}')
        if not only_intra:
            raise NotImplementedError('Interorbital pairing is not supported yet')
        if system.spacegroup is None:
            raise ValueError('Define the normal-system space group first; for System_HR use set_spacegroup(sg)')
        self.needed_R_matrices = set()
        self.silent = silent
        self.is_phonon = False
        self.has_soc = bool(soc)
        self.spinful = self.has_soc if spinful is None else bool(spinful)
        if self.has_soc and not self.spinful:
            raise ValueError('soc=True requires spinful=True')
        normal_dim = int(system.num_wann)
        if normal_dim < 1 or (self.spinful and normal_dim % 2):
            raise ValueError('Invalid normal Hamiltonian dimension for selected spin basis')
        pairing_dim = normal_dim // 2 if self.spinful else normal_dim
        gap, channel, _ = normalize_channels(gap, channel, pairing_dim)
        ham_ks = system.get_R_mat('Ham')
        if ham_ks.ndim != 3 or ham_ks.shape[1:] != (normal_dim,normal_dim):
            raise ValueError('Ham_R must have shape (nR, num_wann, num_wann)')
        self.num_wann = 2 * normal_dim
        self.real_lattice = system.real_lattice
        self.periodic = system.periodic
        self.rvec = Rvectors(
            lattice=system.real_lattice,
            iRvec=system.rvec.iRvec,
            shifts_left_red=np.concatenate([system.rvec.shifts_left_red]*2,axis=0),
        )
        self.system_ee_rvec = system.rvec.copy()
        self._XX_R = {}
        self.force_internal_terms_only = system.force_internal_terms_only
        ham_bdg_R = np.zeros((ham_ks.shape[0],self.num_wann,self.num_wann),complex)
        ham_bdg_R[:,:normal_dim,:normal_dim] = ham_ks
        self.set_R_mat('Ham',ham_bdg_R)
        self.spacegroup = system.spacegroup
        self.pointgroup = system.pointgroup
        self.BdG_params = dict(
            gap=gap, mu=mu, parity=parity, channel=channel,
            spacegroup=self.spacegroup,
            spacegroup_idx=int(self.spacegroup.number_str.split('.')[0]),
            pointgroup=self.pointgroup, real_lattice=self.real_lattice,
            irrep=irrep, soc=self.has_soc, spinful=self.spinful,
            dimension=pairing_dim, pairing=pairing, l=l, l_max=l_max,
            basis_idx=basis_idx, eta=eta, pairing_R=pairing_R,
            pairing_bonds=pairing_bonds, k_coordinates=k_coordinates,
            k_ref=k_ref, symmetry_frame=symmetry_frame, class_map=class_map,
            normalize_eta=normalize_eta,
        )
        self.Pairing = Pairing(self.BdG_params)
        if show_irreps:
            self.Pairing.show_irreps()
        if show_basis:
            self.Pairing.show_basis()

            