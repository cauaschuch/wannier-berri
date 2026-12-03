from functools import cached_property
import numpy as np
from ..utility import alpha_A, beta_A
from .data_K import Data_K
from ..system.system_R import System_R
from ..symmetry.BdG_pairing import Pairing

class Data_K_BdG(Data_K, System_R):
    """ The Data_K class for systems defined by R-space matrix elements (Wannier/TB)"""

    def __init__(self, system,**parameters):
        super().__init__(system,  **parameters)
        self.nhalf,self.nfull=int(self.num_wann/2),self.num_wann

        self.Pairing=system.Pairing
        if system.rvec is not None:
            self.rvec = system.rvec.copy()
            self.rvec_ee = system.system_ee_rvec.copy()
            self.rvec_hh = system.system_ee_rvec.copy()
            print('DEBUG DATA_K_?:',self.NKFFT.shape,self.dK)
            self.rvec_ee.set_fft_R_to_k(NK=self.NKFFT, #num_wann=self.nhalf,
                                fftlib=self.fftlib,
                                dK=self.dK,k_list=self.k_list)
            self.rvec_hh.set_fft_R_to_k(NK=self.NKFFT, #num_wann=self.nhalf,
                                fftlib=self.fftlib,
                                dK=None if self.dK is None else -self.dK,#HERE SHOULD BE -self.dK
                                k_list=None if self.k_list is None else -self.k_list)
            self.rvec.set_fft_R_to_k(NK=self.NKFFT, #num_wann=self.nfull,
                                fftlib=self.fftlib,
                                dK=self.dK,k_list=self.k_list)
            #WHICH OF THESE I NEED TO USE IN FACT? self.dK or self.k_list to do the BdG  ∆(k)
        #self.dK = dK
        self._bar_quantities = {}
        self._covariant_quantities = {}
        self._XX_R = {}



    @cached_property
    def HH_K(self):
        ham_r=self.Ham_R[:, :self.nhalf, :self.nhalf]
       # print(ham_r.shape)
        ham_k = self.rvec_ee.R_to_k(ham_r, hermitian=True)
        ham_minus_k=self.rvec_hh.R_to_k(ham_r, hermitian=True)
        #print(ham_k.shape)
        #print(self.dK,self.k_list)
        nkpt=ham_k.shape[0]
        HH_BdG = np.zeros((nkpt, self.nfull, self.nfull), dtype=complex)
        #print(HH_BdG.shape)
        I = np.eye(self.nhalf)
        ####normal-state Bloch Hamiltonian H(k) measured relative to the chemical potential \mu

        HH_BdG[:, :self.nhalf, :self.nhalf] = ham_k - self.Pairing.mu*I
        HH_BdG[:, self.nhalf:, self.nhalf:] = -ham_minus_k.conj() + self.Pairing.mu*I
        if self.k_list is not None and len(self.k_list) > 0:
            kpoints = np.asarray(self.k_list)
        else:
            kpoints = self.dK

        Delta = self.Pairing.calculate_Pairing_mat(kpoints)
        #Delta = self.Pairing.calculate_Pairing_mat(self.dK)
        #pairing matrix ∆(k)
        #Delta=self.Pairing.calculate_Pairing_mat(self.dK)#kx,ky,kz
        HH_BdG[:, :self.nhalf, self.nhalf:] = Delta
        HH_BdG[:, self.nhalf:, :self.nhalf] = Delta.conj().swapaxes(-1, -2)#Delta.conj().T

        return HH_BdG

    def get_R_mat(self, key):
        memoize_R = ['Ham', 'AA', 'OO', 'BB', 'CC', 'CCab', 'GG', 'soc']
        try:
            return self._XX_R[key]
        except KeyError:
            if key == 'OO':
                res = self._OO_R()
            elif key == 'CCab':
                res = self._CCab_R()
            elif key == 'FF':
                res = self._FF_R()
            else:
                X_R = self.system.get_R_mat(key)
                res = self.rvec.apply_expdK(X_R)
            if key in memoize_R:
                self.set_R_mat(key, res)
        return res


    def _OO_R(self):
        # We do not multiply by expdK, because it is already accounted in AA_R
        OO = self.rvec.derivative(self.get_R_mat('AA'))
        return OO[:, :, :, beta_A, alpha_A] - OO[:, :, :, alpha_A, beta_A]

    def _CCab_R(self):
        if self._CCab_antisym:
            CCab = np.zeros((self.rvec.nRvec, self.num_wann, self.num_wann, 3, 3), dtype=complex)
            CCab[:, :, :, alpha_A, beta_A] = -0.5j * self.get_R_mat('CC')
            CCab[:, :, :, beta_A, alpha_A] = 0.5j * self.get_R_mat('CC')
            return CCab
        else:
            return self.rvec.apply_expdK(self.system.get_R_mat('CCab'))

    def _FF_R(self):
        if self._FF_antisym:
            return -1j * self.rvec.derivative(self.get_R_mat('AA')).swapaxes(3, 4)
        # self.cRvec_wcc[:, :, :, :, None] * self.get_R_mat('AA')[:, :, :, None, :]
        else:
            return self.rvec.apply_expdK(self.system.get_R_mat('FF'))

    def Xbar(self, name, der=0):
        key = (name, der)
        if key not in self._bar_quantities:
            self._bar_quantities[key] = self._R_to_k_H(
                self.get_R_mat(name).copy(), der=der, hermitian=(name in ['AA', 'SS', 'OO']))
        return self._bar_quantities[key]

    def _R_to_k_H(self, XX_R, der=0, hermitian=True):
        """ converts from real-space matrix elements in Wannier gauge to
            k-space quantities in k-space.
            der [=0] - defines the order of comma-derivative
            hermitian [=True] - consider the matrix hermitian
            WARNING: the input matrix is destroyed, use np.copy to preserve it"""
        return self._rotate((self.rvec.R_to_k(XX_R, hermitian=hermitian, der=der))[self.select_K])

    @cached_property
    def expdK_corners_tetra(self):
        vertices = self.Kpoint.vertices_fullBZ
        # we omit the wcc phases here, because they do not affect the energies
        return np.exp(2j * np.pi * self.rvec.iRvec.dot(vertices.T)).T


    def E_K_corners_tetra(self):
        _ = self.E_K  # to ensure that the bands are selected
        expdK = self.expdK_corners_tetra
        _Ecorners = np.zeros((self.nk, 4, self.num_wann), dtype=float)
        for iv, _exp in enumerate(expdK):
            _Ham_R = self.Ham_R[:, :, :] * _exp[:, None, None]
            _HH_K = self.rvec.R_to_k(_Ham_R, hermitian=True)
            _Ecorners[:, iv, :] = np.linalg.eigvalsh(_HH_K)
        self.select_bands(_Ecorners)
        Ecorners = np.zeros((self.nk_selected, 4, self.nb_selected), dtype=float)
        for iv, _exp in enumerate(expdK):
            Ecorners[:, iv, :] = _Ecorners[:, iv, :][self.select_K, :][:, self.select_B]
        Ecorners = self.phonon_freq_from_square(Ecorners)
        return Ecorners

    @cached_property
    def expdK_corners_parallel(self):
        dK2 = self.Kpoint.dK_fullBZ / 2
        # we omit the wcc phases here, because they do not affect the energies
        expdK = np.exp(2j * np.pi * self.rvec.iRvec * dK2[None, :])
        return np.array([1. / expdK, expdK])

    def E_K_corners_parallel(self):
        _ = self.E_K  # to ensure that the bands are selected
        expdK = self.expdK_corners_parallel
        Ecorners = np.zeros((self.nk_selected, 2, 2, 2, self.nb_selected), dtype=float)
        for ix in 0, 1:
            for iy in 0, 1:
                for iz in 0, 1:
                    _expdK = expdK[ix, :, 0] * expdK[iy, :, 1] * expdK[iz, :, 2]
                    _Ham_R = self.Ham_R[:, :, :] * _expdK[:, None, None]
                    _HH_K = self.rvec.R_to_k(_Ham_R, hermitian=True)
                    E = np.linalg.eigvalsh(_HH_K)
                    Ecorners[:, ix, iy, iz, :] = E[self.select_K, :][:, self.select_B]
        Ecorners = self.phonon_freq_from_square(Ecorners)
        return Ecorners