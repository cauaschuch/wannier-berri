import numpy as np
from .BdG_aux import SG_in_PG_dict, CHARACTER_TABLES
# start with 32 Point groups, verify nonsymmorphic etc/ non centrossymetric SGs
#calculate SG with TB model, via IrRep

# The pairing may be first used like show_basis gap functions 
#pairing can be like this: delta_0, or like [delta_0], or for multi-channels like [delta_0,delta_1....]
#then the user can evaluate/test with them 
#select l value (l=0 (s-wave),1 (p-wave),2 (d-wave),3 (f-wave)...,4 (g-wave))
# By default, extended s-wave pairing
#select the CHANNEL: this is a list numbering each WF involved in the pairing. ie channel=[0,1,2], by default every WF is True
#if there will be two channels you can define as channel=[[0],[1,2]] for example
#
# how to strucutre: first i will have the "normal Hamiltonian idxs etc, then it will return "
#
#
#
class Pairing():
    def __init__(self,BdG_params):
        for key, value in BdG_params.items():
            setattr(self, key, value)
            print(key,value)
        self.pointgroup_idx=self.get_point_group()
        self.R_momentum, self.R_spin = (self.get_symmetry_operations())
        self.nsym = len(self.R_momentum)

        if self.irrep is None:
            self.pairing_symmetry=None
        else:
            self.pairing_symmetry=self.select_pairing_symmetry

        self.check_character_table()
    def show_irreps(self):
        irreps = self.get_irreps()

        print(f"Space group: {self.spacegroup_idx}")
        print(f"Point group: {self.pointgroup_idx}")
        print("Available irreducible representations: (for more info, please check Bilbao Sevrer)")

        for irrep, characters in irreps.items():
            print(f"  {irrep}:{characters}")

    def get_point_group(self):
        for pg, sg_list in SG_in_PG_dict.items():
            if self.spacegroup_idx in sg_list:
                return pg

        raise ValueError(f"Invalid space group: {self.spacegroup_idx}")

    def get_irreps(self):
        irreps = CHARACTER_TABLES[self.pointgroup_idx]["irreps"]
    
        return irreps
        
    def select_pairing_symmetry(self):
        SG=int(self.spacegroup.number_str.split(".")[0])

        # build a dict or something that maps each point group to space group or something like this, 
        if SG in ["164"]:# PAY ATENTION 
            print('Select your gap function irrep: ')
        pass

    def calculate_Pairing_mat(self,k):
        # different functions to create the gap size, the gap functions and assign them to the correct order
        if self.pairing_symmetry is None:
            return channels(self)
            #return self.channel_s_extended()
        else:
            a=k
            pass


    def get_symmetry_operations(self):
    
        symmetries = [
            sym for sym in self.pointgroup.symmetries
            if not sym.TR
        ]
    
        R_momentum = np.array([
            sym.iInv * sym.R
            for sym in symmetries
        ])
    
        R_spin = np.array([
            sym.R
            for sym in symmetries
        ])
    
        return R_momentum, R_spin
    
    def check_character_table(self):
    
        irreps = self.get_irreps()
    
        group_order = sum(
            abs(characters[0])**2
            for characters in irreps.values()
        )
    
        print("Group order from characters:", group_order)
        print("Number of unitary operations:", self.nsym)
    
        print("Consistent:", np.isclose(group_order, self.nsym))


    def channel_s_extended(self):
        
        Delta0=5e-3#self.gap
        
        sigma_y = np.array([
            [0,-1j],
            [1j,0]
        ],dtype=complex)
        ###THE PROBLEM OF SPIN ORDERING IS INTERLACED find the correct way to this

        Delta_spin = 1j*Delta0*sigma_y
        #Delta = np.kron(Delta_spin,np.eye(self.dimension))
        if self.soc:
            print('HERE')
            Delta = np.kron(np.eye(self.dimension),Delta_spin)
        else:
            print('HERE')
            Delta = Delta0*np.kron(np.eye(self.dimension),np.array([[1]]))
        print('DELTA:',Delta)
        return Delta



def channels(self):
    # later here I will add something to call for each block the determined pairing function, like D4h(self,'A1g')*Matrix[...]
    orbital_gaps = np.zeros(self.dimension, dtype=complex)
    for gap_N_val, orb_group in zip(self.gap, self.channel):
        for N in orb_group:
            if 0 <= N < self.dimension:
                orbital_gaps[N] = gap_N_val

    #Delta_0 = np.diag(orbital_gaps)

    i_sigma_y = 1j *np.array([[0, -1j], [1j, 0]], dtype=complex)

    if self.soc:
        Delta = np.zeros((2*self.dimension,2*self.dimension), dtype=complex)
        for i in range(self.dimension):
            Delta[2*i:2*i+2,2*i:2*i+2] = (
                orbital_gaps[i] * i_sigma_y
            )
    else:
        Delta = np.zeros((self.dimension,self.dimension), dtype=complex)
        for i in range(self.dimension):
            Delta[i,i] = (
                orbital_gaps[i]
            )
    return Delta

