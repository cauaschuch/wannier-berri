"""Static, intraorbital BdG pairing in a spin-interlaced Wannier basis.

The public evaluation interface is calculate_Pairing_mat(k). k is reduced
reciprocal momentum by default, with shape (3,) or (...,3). The returned
matrix has the normal Hamiltonian dimension on its last two axes.
"""
from math import factorial, sqrt
import warnings
import numpy as np

from .BdG_aux import (SG_in_PG_dict, CHARACTER_TABLES,
                      class_representatives, class_sizes)

SIGMA = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]], complex)
ISY = 1j * SIGMA[1]
SPIN_GAPS = np.concatenate([ISY[None], SIGMA @ ISY], axis=0)
TOL = 1e-7


def normalize_channels(gap, channel, dimension):
    gaps = np.atleast_1d(np.asarray(gap, complex))
    if gaps.ndim != 1 or not len(gaps) or not np.all(np.isfinite(gaps)):
        raise ValueError('gap must be a finite scalar or 1D sequence')
    if channel is None or len(channel) == 0:
        groups = [list(range(dimension))]
    elif all(isinstance(i, (int, np.integer)) for i in channel):
        groups = [list(channel)]
    else:
        groups = [list(g) for g in channel]
    if len(gaps) != len(groups):
        raise ValueError('One gap amplitude is required per orbital channel')
    orbital_gaps = np.zeros(dimension, complex)
    seen = set()
    for value, group in zip(gaps, groups):
        if not group:
            raise ValueError('Empty orbital channel')
        for i in group:
            if not isinstance(i, (int, np.integer)) or not 0 <= i < dimension:
                raise IndexError(f'Invalid spatial orbital index: {i}')
            if i in seen:
                raise ValueError(f'Orbital {i} is assigned twice')
            seen.add(i)
            orbital_gaps[i] = value
    return gaps.tolist(), groups, orbital_gaps


def monomials(l):
    return [(a,b,l-a-b) for a in range(l,-1,-1) for b in range(l-a,-1,-1)]


def weights(exps):
    return np.array([sqrt(factorial(sum(e))/np.prod([float(factorial(a)) for a in e])) for e in exps])


def harmonic_space(l):
    """Orthonormal symmetric-tensor coefficients with zero trace (Laplacian)."""
    exps = monomials(l)
    w = weights(exps)
    if l < 2:
        return exps, w, np.eye(len(exps))
    lower = {e:i for i,e in enumerate(monomials(l-2))}
    lap = np.zeros((len(lower), len(exps)))
    for j,e in enumerate(exps):
        for a in range(3):
            if e[a] >= 2:
                p = list(e); p[a] -= 2
                lap[lower[tuple(p)], j] += w[j]*e[a]*(e[a]-1)
    _,s,vh = np.linalg.svd(lap, full_matrices=True)
    rank = np.count_nonzero(s > max(lap.shape)*np.finfo(float).eps*s[0])
    return exps, w, vh[rank:].T


def polynomial_rotation(R, exps, w):
    """Representation of f(R.T @ k) in weighted monomial coordinates."""
    index = {e:i for i,e in enumerate(exps)}
    M = np.zeros((len(exps), len(exps)))
    for j,e in enumerate(exps):
        terms = {(0,0,0): 1.}
        for axis,power in enumerate(e):
            for _ in range(power):
                nxt = {}
                for p,c in terms.items():
                    for a in range(3):
                        q = list(p); q[a] += 1; q = tuple(q)
                        nxt[q] = nxt.get(q,0.) + c*R[a,axis]
                terms = nxt
        for p,c in terms.items():
            i = index[p]; M[i,j] = c*w[j]/w[i]
    return M


def canonical_columns(P, rank, tol=TOL):
    """Deterministic orthonormal basis of a real projector's range."""
    cols = []
    for v in P.T:
        v = v.copy()
        for q in cols:
            v -= q*np.dot(q,v)
        n = np.linalg.norm(v)
        if n > tol:
            cols.append(v/n)
        if len(cols) == rank:
            break
    if len(cols) != rank:
        raise RuntimeError('Could not extract independent basis vectors')
    return np.column_stack(cols)


class Pairing:
    def __init__(self, BdG_params):
        defaults = dict(pairing=None, irrep=None, l=None, l_max=3, parity=None,
                        basis_idx=None, eta=None, pairing_R=(1,0,0),
                        pairing_bonds=None, k_coordinates='reduced', k_ref=1.,
                        symmetry_frame=None, class_map=None, normalize_eta=True)
        self.__dict__.update(defaults)
        self.__dict__.update(BdG_params)
        self.spinful = bool(BdG_params.get('spinful', BdG_params.get('soc', True)))
        self.soc = bool(BdG_params.get('soc', self.spinful))
        if self.soc and not self.spinful:
            raise ValueError('SOC requires explicit spin in this implementation')
        self.dimension = int(self.dimension)
        if self.dimension < 1:
            raise ValueError('dimension must be positive')
        self.gap, self.channel, self.orbital_gaps = normalize_channels(self.gap, self.channel, self.dimension)
        self.D_orb = np.diag(self.orbital_gaps)
        self.pointgroup_idx = self.get_point_group()
        self.R_momentum, self.R_spin = self.get_symmetry_operations()
        self.nsym = len(self.R_momentum)
        self.conjugacy_classes = self.get_conjugacy_classes()
        self.pairing = self.pairing or ('harmonic' if self.irrep is not None or self.l is not None else 'constant')
        self.real_lattice = np.asarray(BdG_params['real_lattice'] if 'real_lattice' in BdG_params else self.pointgroup.real_lattice, float)
        self.recip_lattice = 2*np.pi*np.linalg.inv(self.real_lattice).T
        self.basis_functions = {}
        self.sectors = {}
        self.sector_labels = {}
        self.selected = None
        self.validate_pairing()
        self.prepare_pairing()

    def get_point_group(self):
        for pg, numbers in SG_in_PG_dict.items():
            if self.spacegroup_idx in numbers:
                return pg
        raise ValueError(f'Invalid space group: {self.spacegroup_idx}')

    def get_irreps(self):
        return CHARACTER_TABLES[self.pointgroup_idx]['irreps']

    def show_irreps(self):
        print(f'Space group: {self.spacegroup_idx}; point group: {self.pointgroup_idx}')
        for name, chars in self.get_irreps().items():
            print(f'  {name}: {chars}')

    def get_symmetry_operations(self):
        rotations = []
        for sym in self.pointgroup.symmetries:
            if sym.TR:
                continue
            R = np.asarray(sym.iInv*sym.R, float)
            if not np.allclose(R.T@R,np.eye(3),atol=TOL,rtol=0):
                raise ValueError('Expected Cartesian orthogonal symmetry matrices')
            if not any(np.linalg.norm(R-Q)<TOL for Q in rotations):
                rotations.append(R)
        if not rotations:
            raise ValueError('No unitary point-group operations')
        R = np.array(rotations)
        return R, np.linalg.det(R)[:,None,None]*R

    def get_conjugacy_classes(self):
        remaining = set(range(self.nsym))
        classes = []
        while remaining:
            i = min(remaining)
            cls = set()
            for h in self.R_momentum:
                distances = np.linalg.norm(self.R_momentum-h@self.R_momentum[i]@h.T,axis=(1,2))
                j = int(np.argmin(distances))
                if distances[j] > TOL:
                    raise ValueError('Point-group conjugation is not closed')
                cls.add(j)
            if not cls <= remaining:
                raise ValueError('Inconsistent conjugacy classes')
            classes.append(sorted(cls)); remaining -= cls
        return classes

    def show_conjugacy_classes(self):
        for i,cls in enumerate(self.conjugacy_classes):
            print(i, cls, '\n', np.round(self.R_momentum[cls[0]],5))

    def _map_classes(self):
        pg = self.pointgroup_idx
        labels = CHARACTER_TABLES[pg]['classes']
        refs = class_representatives(pg)
        sizes = class_sizes(pg)
        chars = np.array(list(self.get_irreps().values()),complex)
        if len(self.conjugacy_classes)!=len(labels) or sum(sizes)!=self.nsym:
            raise ValueError('Unitary point group differs from the crystallographic character table')
        frame = np.eye(3) if self.symmetry_frame is None else np.asarray(self.symmetry_frame,float)
        if frame.shape != (3,3) or not np.allclose(frame.T@frame,np.eye(3),atol=TOL):
            raise ValueError('symmetry_frame must be an orthogonal 3x3 matrix (columns are axes)')
        refs = frame @ refs @ frame.T
        candidates = []
        for cls in self.conjugacy_classes:
            R = self.R_momentum[cls[0]]
            possible = [j for j,Q in enumerate(refs) if sizes[j]==len(cls)
                        and abs(np.trace(R)-np.trace(Q))<TOL
                        and abs(np.linalg.det(R)-np.linalg.det(Q))<TOL]
            if not possible:
                raise ValueError('Class signature not found in character table')
            candidates.append(possible)
        assignment = {}
        if self.class_map is not None:
            if set(self.class_map)!=set(labels):
                raise ValueError('class_map must map every table class label to a computed class index')
            for label,i in self.class_map.items():
                j=labels.index(label)
                if not isinstance(i,(int,np.integer)) or not 0<=i<len(candidates) or j not in candidates[i] or i in assignment:
                    raise ValueError(f'Invalid class assignment for {label}')
                assignment[i]=j
        else:
            # First resolve unique invariant signatures. Then match ambiguous axes.
            for i,poss in enumerate(candidates):
                if len(poss)==1:
                    assignment[i]=poss[0]
            for i,poss in enumerate(candidates):
                if i in assignment:
                    continue
                poss=[j for j in poss if j not in assignment.values()]
                exact=[j for j in poss if any(np.linalg.norm(self.R_momentum[g]-refs[j])<TOL for g in self.conjugacy_classes[i])]
                if len(exact)==1:
                    assignment[i]=exact[0]
                elif poss and all(np.allclose(chars[:,j],chars[:,poss[0]]) for j in poss):
                    assignment[i]=poss[0]
            for i,poss in enumerate(candidates):
                if i not in assignment:
                    poss=[j for j in poss if j not in assignment.values()]
                    if len(poss)==1:
                        assignment[i]=poss[0]
                    else:
                        raise ValueError('Ambiguous conventional axes: provide symmetry_frame or class_map; use show_conjugacy_classes()')
        if len(set(assignment.values()))!=len(labels):
            raise ValueError('Class assignment is not bijective')
        cols=np.empty(self.nsym,int)
        for i,cls in enumerate(self.conjugacy_classes):
            cols[cls]=assignment[i]
        self.class_columns=cols
        return chars[:,cols]

    def check_character_table(self):
        chars=self._map_classes()
        gram=chars@chars.conj().T/self.nsym
        norms=np.real(np.diag(gram))
        # Some conventional real tables combine a complex-conjugate pair.
        if not np.allclose(gram,np.diag(norms),atol=TOL) or not np.all(np.isclose(norms,1)|np.isclose(norms,2)):
            raise ValueError('Character table fails orthogonality')
        dims=np.array([row[0].real for row in self.get_irreps().values()])
        if not np.isclose(np.sum(dims**2/norms),self.nsym):
            raise ValueError('Character table fails completeness')
        self.character_rows={name:(chars[i],int(dims[i]),norms[i]) for i,name in enumerate(self.get_irreps())}
        return True

    def validate_pairing(self):
        if self.pairing not in ('constant','extended_s','harmonic','lattice'):
            raise ValueError(f'Unknown pairing model: {self.pairing}')
        if self.irrep is not None and self.irrep not in self.get_irreps():
            raise ValueError(f'{self.irrep} is not an irrep of {self.pointgroup_idx}')
        if self.parity not in (None,'even','odd','mixed'):
            raise ValueError('parity must be even, odd, mixed or None')
        if self.parity=='odd' and not self.spinful:
            raise ValueError('Reduced scalar BdG supports singlet pairing only')
        if self.k_coordinates not in ('reduced','cartesian'):
            raise ValueError('k_coordinates must be reduced or cartesian')
        if not np.isfinite(self.k_ref) or self.k_ref<=0:
            raise ValueError('k_ref must be positive (inverse Angstrom)')
        if self.pairing in ('constant','extended_s'):
            if self.parity=='odd' or (self.irrep is not None and not np.allclose(self.get_irreps()[self.irrep],1)):
                raise ValueError('This pairing requires the totally symmetric even spin-momentum channel')
            if self.l is not None or self.basis_idx is not None or self.eta is not None:
                raise ValueError('l, basis_idx and eta apply to generated pairing modes')
        if self.pairing=='lattice' and self.l is not None:
            raise ValueError('l is a continuum harmonic label; use parity for lattice pairing')
        if self.irrep is not None and 'i' in CHARACTER_TABLES[self.pointgroup_idx]['classes']:
            idx=CHARACTER_TABLES[self.pointgroup_idx]['classes'].index('i')
            char=self.get_irreps()[self.irrep]
            if self.parity in ('even','odd') and not np.isclose(char[idx]/char[0],1 if self.parity=='even' else -1):
                raise ValueError('Requested inversion parity conflicts with irrep')
        if self.irrep is not None and not np.allclose(self.orbital_gaps,self.orbital_gaps[0]):
            warnings.warn('Irrep labels refer to the spin-momentum factor; unequal orbital gaps may break full crystal symmetry',stacklevel=2)

    def _allow_parity(self, odd):
        return (self.spinful or not odd) and self.parity not in (('even',) if odd else ('odd',))

    def _harmonic_sector(self,l):
        exps,w,Q=harmonic_space(l)
        reps=np.array([Q.T@polynomial_rotation(R,exps,w)@Q for R in self.R_momentum])
        if l%2:
            reps=np.array([np.kron(A,B) for A,B in zip(self.R_spin,reps)])
        def evaluate(k):
            values=np.prod((k[...,None,:]/self.k_ref)**np.array(exps),axis=-1)*w
            return values@Q
        labels = [" ".join(f"{axis}^{a}" if a>1 else axis for axis,a in zip(("qx","qy","qz"),e) if a) or "1" for e in exps]
        self.sector_labels[l]=(labels,w[:,None]*Q)
        return reps,evaluate,bool(l%2)

    def _bond_star(self):
        seeds=self.pairing_bonds if self.pairing_bonds is not None else [self.pairing_R]
        seeds=np.atleast_2d(np.asarray(seeds,float))
        if seeds.shape[1]!=3 or not np.allclose(seeds,np.rint(seeds),atol=TOL,rtol=0):
            raise ValueError('pairing bonds must be integer reduced real-space translations')
        def canonical(v):
            n=np.rint(v).astype(int)
            if not np.allclose(v,n,atol=TOL,rtol=0):
                raise ValueError('Symmetry maps bond outside integer lattice translations')
            sign=next((1 if a>0 else -1 for a in n if a),1)
            return tuple(sign*n),sign
        inv=np.linalg.inv(self.real_lattice)
        bonds=sorted({canonical((R@(r@self.real_lattice))@inv)[0] for r in seeds for R in self.R_momentum})
        return bonds,canonical

    def _lattice_sector(self,odd):
        bonds,canon=self._bond_star()
        if odd:
            bonds=[b for b in bonds if any(b)]
        if not bonds:
            raise ValueError('Odd lattice pairing needs nonzero bonds')
        cart=np.array(bonds)@self.real_lattice
        index={b:i for i,b in enumerate(bonds)}
        inv=np.linalg.inv(self.real_lattice)
        reps=[]
        for R,S in zip(self.R_momentum,self.R_spin):
            M=np.zeros((len(bonds),len(bonds)))
            for j,r in enumerate(cart):
                b,sgn=canon((R@r)@inv)
                M[index[b],j]=sgn if odd else 1
            reps.append(np.kron(S,M) if odd else M)
        def evaluate(k):
            return (np.sin if odd else np.cos)(k@cart.T)
        labels=[f"{'sin' if odd else 'cos'}(k.R{b})" for b in bonds]
        self.sector_labels['odd' if odd else 'even']=(labels,np.eye(len(bonds)))
        return np.array(reps),evaluate,odd

    def _project_sector(self,key,reps,evaluate,odd):
        n=reps.shape[1]
        if not np.allclose(reps@reps.transpose(0,2,1),np.eye(n),atol=TOL):
            raise RuntimeError('Nonorthogonal trial representation')
        self.sectors[key]=(evaluate,odd)
        for name,(chars,d,norm) in self.character_rows.items():
            if self.irrep is not None and name!=self.irrep:
                continue
            P=np.einsum('g,gij->ij',chars.conj(),reps)*(d/(norm*self.nsym))
            if np.max(np.abs(P.imag))>TOL:
                raise NotImplementedError('Complex irrep projectors must be handled separately')
            P=P.real
            if not np.allclose(P@P,P,atol=TOL):
                raise RuntimeError(f'Non-idempotent projector for {name}; check class labels')
            rank=int(round(np.trace(P)))
            if rank==0:
                continue
            if rank%d:
                raise RuntimeError(f'Rank {rank} is not divisible by irrep dimension {d}')
            B=canonical_columns(P,rank)
            if rank==d:
                copies=[B]
            else:
                # Split repeated copies by a real symmetric commuting operator.
                # Fixed seed is for reproducibility, not a physical convention.
                small=np.array([B.T@R@B for R in reps])
                rng=np.random.default_rng(12345)
                copies=None
                for _ in range(8):
                    A=rng.normal(size=(rank,rank)); A=(A+A.T)/2
                    C=np.mean(small@A@small.transpose(0,2,1),axis=0)
                    vals,V=np.linalg.eigh((C+C.T)/2)
                    if all(np.ptp(vals[i:i+d])<TOL and (i==0 or vals[i]-vals[i-1]>TOL) for i in range(0,rank,d)):
                        copies=[]
                        for i in range(0,rank,d):
                            W=B@V[:,i:i+d]; copies.append(canonical_columns(W@W.T,d))
                        break
                if copies is None:
                    raise RuntimeError(f'Could not separate repeated copies of {name}')
            for C in copies:
                if not np.allclose(reps@C,C@(C.T@reps@C),atol=TOL):
                    raise RuntimeError(f'Noninvariant irrep copy for {name}')
            self.basis_functions.setdefault(name,{})[key]=copies

    def generate_basis(self):
        self.check_character_table()
        self.basis_functions.clear(); self.sectors.clear(); self.sector_labels.clear(); self.selected=None
        if self.pairing=='harmonic':
            if self.l is None and (not isinstance(self.l_max,(int,np.integer)) or self.l_max<0):
                raise ValueError("l_max must be a nonnegative integer")
            ls=list(range(self.l_max+1)) if self.l is None else np.atleast_1d(self.l).tolist()
            if not ls or any(not isinstance(l,(int,np.integer)) or l<0 for l in ls):
                raise ValueError('l/l_max must specify nonnegative integers')
            for l in sorted(set(ls)):
                if self._allow_parity(l%2):
                    self._project_sector(l,*self._harmonic_sector(l))
        elif self.pairing=='lattice':
            for odd in (False,True):
                if self._allow_parity(odd):
                    self._project_sector('odd' if odd else 'even',*self._lattice_sector(odd))
        return self.basis_functions

    def show_basis(self):
        for name,sectors in self.basis_functions.items():
            for key,copies in sectors.items():
                print(f'{name}, sector={key}: {len(copies)} copies, {copies[0].shape[1]} components each')
                for i,C in enumerate(copies):
                    print(f'  basis_idx={i}:')
                    labels, transform = self.sector_labels[key]
                    odd = self.sectors[key][1]
                    for j,coeff in enumerate(C.T):
                        rows=coeff.reshape(3,-1) if odd else coeff[None,:]
                        for tag,row in zip(('dx','dy','dz') if odd else ('psi',),rows):
                            terms=transform@row
                            expr=' '.join(f'{a:+.6g}*{m}' for a,m in zip(terms,labels) if abs(a)>TOL) or '0'
                            print(f'    component {j}: {tag} = {expr}')
        if not self.basis_functions:
            print('No generated bases (constant or extended_s mode, or empty search).')

    def select_basis(self,irrep, l=None, basis_idx=None, eta=None, *, sector=None):
        if irrep not in self.basis_functions:
            raise ValueError(f'No generated basis for {irrep}')
        available=self.basis_functions[irrep]
        key=sector if sector is not None else l
        if key is None:
            if len(available)!=1:
                raise ValueError('Select l or sector explicitly: '+str(list(available)))
            key=next(iter(available))
        if key not in available:
            raise ValueError(f'No basis in sector {key}')
        copies=available[key]
        if basis_idx is None:
            if len(copies)!=1:
                raise ValueError(f'Select basis_idx explicitly (0 to {len(copies)-1})')
            basis_idx=0
        if not isinstance(basis_idx,(int,np.integer)) or not 0<=basis_idx<len(copies):
            raise ValueError('Invalid basis_idx')
        C=copies[basis_idx]
        if eta is None:
            eta=np.eye(C.shape[1],dtype=complex)[0]
        eta=np.asarray(eta,complex)
        if eta.shape!=(C.shape[1],) or not np.all(np.isfinite(eta)) or np.linalg.norm(eta)==0:
            raise ValueError(f'eta must contain {C.shape[1]} finite components, not all zero')
        if self.normalize_eta:
            eta=eta/np.linalg.norm(eta)
        self.selected=[(key,C@eta)]
        self.selected_irrep=irrep
        return self

    def select_mixture(self, irrep, terms):
        """Combine sectors/copies of one irrep; coefficients are NOT normalized.

        Each term is (sector, basis_idx, eta_vector). The coefficient vectors
        use the independently generated component conventions of each copy.
        This does not enforce equivalent order-parameter orientations across
        different copies of a multidimensional irrep.
        """
        if self.pairing not in ('harmonic','lattice'):
            raise ValueError('Mixtures require generated pairing')
        if irrep not in self.basis_functions:
            raise ValueError(f'No generated basis for {irrep}')
        selected=[]
        for key,i,eta in terms:
            copies=self.basis_functions[irrep][key]
            if not isinstance(i,(int,np.integer)) or not 0<=i<len(copies):
                raise ValueError('Invalid basis_idx')
            C=copies[i]; eta=np.asarray(eta,complex)
            if eta.shape!=(C.shape[1],) or not np.all(np.isfinite(eta)):
                raise ValueError('Invalid component coefficients')
            selected.append((key,C@eta))
        if not selected or not any(np.any(c) for _,c in selected):
            raise ValueError('Mixture must contain nonzero coefficients')
        self.selected=selected; self.selected_irrep=irrep
        return self

    def prepare_pairing(self):
        if self.pairing=='constant':
            self.pairing_function=self.constant_pairing
        elif self.pairing=='extended_s':
            bonds,_=self._bond_star()
            if not any(any(b) for b in bonds):
                raise ValueError('extended_s requires a nonzero bond')
            self._extended_cart=np.array(bonds)@self.real_lattice
            self.pairing_function=self.extended_s_pairing
        else:
            self.generate_basis()
            self.pairing_function=self.generated_pairing
            if self.irrep is not None:
                if self.irrep not in self.basis_functions:
                    raise ValueError(f'No basis for {self.irrep} in requested sectors')
                available=self.basis_functions[self.irrep]
                if len(available)==1:
                    key=next(iter(available))
                    if len(available[key])==1 or self.basis_idx is not None:
                        self.select_basis(self.irrep,sector=key,basis_idx=self.basis_idx,eta=self.eta)
                # Multiple sectors/copies are deliberately not chosen silently.

    def constant_pairing(self,k):
        return np.ones(k.shape[:-1],complex),np.zeros(k.shape[:-1]+(3,),complex)

    def extended_s_pairing(self,k):
        return np.mean(np.cos(k@self._extended_cart.T),axis=-1),np.zeros(k.shape[:-1]+(3,),complex)

    def generated_pairing(self,k):
        if self.selected is None:
            raise ValueError('No pairing basis selected; use show_basis() and select_basis()')
        psi=np.zeros(k.shape[:-1],complex)
        d=np.zeros(k.shape[:-1]+(3,),complex)
        for key,coeff in self.selected:
            evaluate,odd=self.sectors[key]
            values=evaluate(k)
            if odd:
                d+=values@coeff.reshape(3,-1).T
            else:
                psi+=values@coeff
        return psi,d

    def calculate_Pairing_mat(self,k):
        """Return Delta(k), eV; no change to the original single-k contract."""
        k=np.asarray(k,float)
        if k.ndim==0 or k.shape[-1]!=3 or not np.all(np.isfinite(k)):
            raise ValueError('k must have shape (3,) or (...,3) and be finite')
        cart=k@self.recip_lattice if self.k_coordinates=='reduced' else k
        psi,d=self.pairing_function(cart)
        if not self.spinful:
            if np.any(np.abs(d)>TOL):
                raise ValueError('Triplet pairing requires explicit spin')
            return psi[...,None,None]*self.D_orb
        Phi=np.einsum('...a,aij->...ij',np.concatenate([psi[...,None],d],axis=-1),SPIN_GAPS)
        D=np.einsum('ab,...ij->...aibj',self.D_orb,Phi)
        return D.reshape(k.shape[:-1]+(2*self.dimension,2*self.dimension))

    def channel_s_extended(self,k=None):
        """Legacy method name; original implementation was constant s-wave."""
        if self.spinful:
            return np.kron(self.D_orb,ISY)
        return self.D_orb.copy()


def channels(self):
    """Legacy constant gap helper."""
    return self.channel_s_extended()


