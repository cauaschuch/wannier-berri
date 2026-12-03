# I need to transform Ham_R to Ham_K to build the 2Nx2N SC BdG Ham,
#
#
#
#
#

from functools import cached_property
import os
import warnings
import numpy as np

from ..symmetry.point_symmetry import PointGroup
from ..symmetry.BdG_pairing import Pairing
from ..utility import cached_einsum
from ..fourier.rvectors import Rvectors
from ..w90files.soc import SOC

from .system_R import System_R


class System_BdG(System_R):

    """
    A system that builds the BdG Hamiltonian based on the System_R

    Parameters:
    ----------
    mu : float
        the chemical potential of your system, suggested to use the Fermi energy level i.e 14.5943 (in eV units) 
    gap : float | list[float]
        the SC gap (or gaps if multiband) of your system, define as a float or a list, in eV, 
        for Nb gap = 1.55e-3
        for MgB2 gap = [6.8e-3,1.8e-3]
    channel : list[bool]
        by default, the list is empty and all the orbitals will be considered
        for MgB2 for example, the user can specify []...
        # I NEED TO think the easier way for the user to select the channels, from the position_num and orbital of the Wannierization
    parity : str
        use 'even'/'odd'/'mixed', the suggested irreps will appear if you dont have previous knowledge
    irrep : str
        ex: A1g, T2g, Eu, Au...., default is None (which means extended s-wave)
        Notation of the irreps in Mulliken symbols
    """

    def __init__(self,
                 system,
                 silent=True,
                 mu=0.0,
                 parity='even',
                 channel=[],#IT SHOULD HAVE SG AND IRREP FEATURES TO BUILD GAP HAM
                 gap=5e-3, #if not none can build based in the vectors of the cell, i.e (),N_slab default
                irrep=None,soc=True,only_intra=True,show_irreps=True
                 ):
        self.needed_R_matrices = set()
        self.silent = silent
        ham_ks=system.get_R_mat('Ham')

        #print('Kohm-Sham Hamiltonian:',ham_ks.shape)

        assert isinstance(system, System_R), f"system_up must be an instance of System_R, got {type(system)}"
        self.is_phonon = False
        if channel==[]:
            #irrep="Extended s-wave"
            channel.append([i for i in range(system.num_wann)])
            print('CHANNEL:',channel)
        else:
            print('CHANNEL:',channel)
        #self.num_wann_scalar = 1*system.num_wann
        self.num_wann = 2*system.num_wann
        self.real_lattice = system.real_lattice
        self.periodic = system.periodic
       # print(system.rvec.shifts_left_red.shape)
        shifts_left_bdg = np.concatenate( [system.rvec.shifts_left_red] * 2, axis=0)
        self.rvec = Rvectors(
        lattice=system.real_lattice,
        iRvec=system.rvec.iRvec,
        shifts_left_red=shifts_left_bdg#WANNIER CENTERS OF THE BdG HAMILTONIAN?
    )
        self.system_ee_rvec=system.rvec.copy()
        self.has_soc = soc# HOW TO DEFINE
        #self.wannier_centers_cart = np.zeros((self.num_wann, 3), dtype=float)
        self._XX_R = dict()
#        self.wannier_centers_cart[::2] = system.wannier_centers_cart
#        self.wannier_centers_cart[1::2] =system.wannier_centers_cart
#        self.pointgroup = PointGroup()
        self.force_internal_terms_only = any(
            [system.force_internal_terms_only])
        #Ham is ([ham_ks,0],[0,0]) now
        ham_2Nx2N = np.zeros((ham_ks.shape[0], self.num_wann, self.num_wann), dtype=complex)

        ham_2Nx2N[:, :int(self.num_wann/2), :int(self.num_wann/2)] = ham_ks
        #print('BdG Hamiltonian:',ham_2Nx2N.shape)
        self.set_R_mat('Ham', ham_2Nx2N)
        if system.spacegroup is None:
            raise ValueError("You need to define space group previously in your normal system definition\nif it is a system_hr use system_HR.set_spacegroup(sg)")
        else:
            #print(f'SPACE GROUP DETECTED!\n Ref. Sg: {system.spacegroup.number_str}\nRef: Pg: {system.pointgroup.__str__()}')
            self.spacegroup=system.spacegroup
            self.pointgroup=system.pointgroup




        if only_intra:
            gap=gap if isinstance(gap, (list, tuple, np.ndarray)) else [gap]
            pairing_dim=int(self.num_wann/4) if self.has_soc else int(self.num_wann/2)
            all_orbitals = set(range(pairing_dim))
            unassigned_orbitals = sorted(list(all_orbitals - set().union(*channel)))

            if unassigned_orbitals:
                gap.append(0.0)
                channel.append(unassigned_orbitals)
            print(gap,channel)
        else:
            raise ValueError("inter orbital pairing not supported yet")
        self.BdG_params={
            "gap": gap,
            "mu": mu,
            "parity": parity,
            "channel": channel,
            "spacegroup": self.spacegroup,
            "spacegroup_idx":int(self.spacegroup.number_str.split(".")[0]),
            "pointgroup": self.pointgroup,
            "irrep":irrep,
            "soc":self.has_soc,
            "dimension":pairing_dim
        }

        self.Pairing=Pairing(self.BdG_params)
        if show_irreps:
            self.Pairing.show_irreps()



#        from ..symmetry.point_symmetry import PointGroup
#
#        pg_reference = PointGroup(spacegroup=self.spacegroup)
#
#        print("Existing PG size:", self.pointgroup.size)
#        print("Reference PG size:", pg_reference.size)
#
#        same_pg = (
#            self.pointgroup.size == pg_reference.size
#            and all(
#                sym in pg_reference.symmetries
#                for sym in self.pointgroup.symmetries
#            )
#        )
#
#        print("Equivalent point groups:", same_pg)
#
#        symmetries = self.pointgroup.symmetries
#
#        unitary = [sym for sym in symmetries if not sym.TR]
#        antiunitary = [sym for sym in symmetries if sym.TR]
#
#        print("Space group:", self.Pairing.spacegroup_idx)
#        print("Point group:", self.Pairing.pointgroup_idx)
#        print("Total operations:", len(symmetries))
#        print("Unitary operations:", len(unitary))
#        print("Antiunitary operations:", len(antiunitary))