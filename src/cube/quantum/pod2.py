"""Projection-operator diabatization (Ghan et al., DOI 10.1021/acs.jctc.0c00887).

Cube's historical POD2 includes the pairwise Löwdin correction (POD2L in
the paper). The uncorrected matrix elements are raw_hamiltonian_hartree.
"""
import numpy as np

from .coupling import host, lowdin


def _ao_groups(mol, atom_groups, ao_order, xp):
    if len(atom_groups) != 2 or any(not len(group) for group in atom_groups):
        raise ValueError('POD needs two nonempty atom selections')
    atoms = [i for group in atom_groups for i in group]
    if any(type(i) is not int or not 0 <= i < mol.natm for i in atoms) or len(set(atoms)) != len(atoms):
        raise ValueError('POD atom selections must be distinct, disjoint and in range')
    slices = mol.aoslice_by_atom()
    inverse = np.arange(mol.nao_nr())
    if ao_order is not None:
        order = np.asarray(ao_order)
        if order.dtype.kind not in 'iu' or not np.array_equal(np.sort(order), inverse):
            raise ValueError('POD requires a complete permutation of the AO indices')
        inverse = np.argsort(order)
    groups = []
    for group in atom_groups:
        indices = np.concatenate([inverse[slices[i, 2]:slices[i, 3]] for i in group])
        if not len(indices):
            raise ValueError('each POD fragment requires at least one AO')
        nuclear_charge = sum(int(mol.atom_charge(i)) for i in group)
        nocc = (nuclear_charge + 1) // 2  # VOTCA neutral-reference convention
        groups.append((xp.asarray(indices), nocc))
    return groups


def _diagonalize(groups, fock, overlap, xp):
    """None for overlap means the full AO basis was orthogonalized before partitioning."""
    spaces = []
    for ao, nocc in groups:
        block = fock[xp.ix_(ao, ao)]
        if overlap is None:
            energies, coeff = xp.linalg.eigh(block)
        else:
            # Local canonical orthogonalization solves F C = S C eps.
            metric = overlap[xp.ix_(ao, ao)]
            values, vectors = xp.linalg.eigh(metric)
            if float(values[0]) <= 1e-8 * float(values[-1]):
                raise ValueError('POD2 fragment AO overlap is singular or ill-conditioned')
            transform = vectors / xp.sqrt(values)
            energies, rotation = xp.linalg.eigh(transform.T @ block @ transform)
            coeff = transform @ rotation
        columns = xp.arange(len(energies))
        coeff *= xp.where(coeff[xp.argmax(xp.abs(coeff), axis=0), columns] < 0, -1., 1.)
        spaces.append((ao, host(energies), coeff, nocc))
    return spaces


def project(mol, atom_groups, fock, overlap, carriers, config, orbital_indices, xp,
            ao_order=None, *, method='pod2'):
    """Use original atom numbers, including when the AO matrices have been reordered.

    POD2GS retains A and projects A out of B for each orbital pair. Swap
    the groups (and their explicit orbital lists) to retain B instead.
    """
    return project_many(mol, atom_groups, fock, overlap, carriers, config, orbital_indices,
                        xp, ao_order, methods=(method,))[method]


def project_many(mol, atom_groups, fock, overlap, carriers, config, orbital_indices, xp,
                 ao_order=None, *, methods):
    """Retain the method-keyed result schema for a single POD calculation."""
    from .config import single_method
    methods, carriers = tuple(methods), tuple(carriers)
    if single_method(methods) not in {'pod', 'pod2', 'pod2l', 'pod2gs'}:
        raise ValueError('expected one of pod, pod2, pod2l, pod2gs')
    if not carriers or any(c not in ('hole', 'electron') for c in carriers):
        raise ValueError('POD requires hole and/or electron')
    groups = _ao_groups(mol, atom_groups, ao_order, xp)
    shape = (mol.nao_nr(), mol.nao_nr())
    for matrix in (fock, overlap):
        if (matrix.shape != shape or xp.iscomplexobj(matrix)
                or not bool(xp.all(xp.isfinite(matrix)))
                or not bool(xp.allclose(matrix, matrix.T, atol=1e-11, rtol=1e-10))):
            raise ValueError('POD requires real, finite, symmetric AO matrices of the dimer')
    out = {method: {} for method in methods}
    if 'pod' in out:
        # Transform the complete AO space, including any bridging atoms.
        orthogonal, _, _ = lowdin(fock, overlap)
        spaces = _diagonalize(groups, orthogonal, None, xp)
        _couplings(out, ('pod',), spaces, orthogonal, None, carriers, config, orbital_indices, xp)
    local_methods = tuple(method for method in methods if method != 'pod')
    if local_methods:
        spaces = _diagonalize(groups, fock, overlap, xp)
        _couplings(out, local_methods, spaces, fock, overlap, carriers, config, orbital_indices, xp)
    return out


def _couplings(out, methods, spaces, fock, overlap, carriers, config, orbital_indices, xp):
    from pyscf.data.nist import HARTREE2EV

    (ao_a, ea, ca, occ_a), (ao_b, eb, cb, occ_b) = spaces
    cross = xp.ix_(ao_a, ao_b)
    family = 'POD' if overlap is None else 'POD2'
    for carrier in carriers:
        explicit = (orbital_indices or {}).get(carrier)
        selected = []
        for side, (_, levels, _, occupied) in enumerate(spaces):
            sector = np.arange(occupied) if carrier == 'hole' else np.arange(occupied, len(levels))
            if not len(sector) or occupied > len(levels):
                raise ValueError(f'no {family} {carrier} reference orbitals on fragment {side+1}')
            frontier = sector[-1] if carrier == 'hole' else sector[0]
            if explicit is None:
                chosen = sector[np.abs(levels[sector]-levels[frontier])*HARTREE2EV <= config.degeneracy_tolerance_ev].tolist()
            else:
                chosen = list(explicit[side])
                if not chosen or len(set(chosen)) != len(chosen) or any(type(i) is not int or i not in sector for i in chosen):
                    raise ValueError(f'{family} orbital index outside selected carrier sector or duplicated')
            selected.append(chosen)
        ia, ib = selected
        left, right = ca[:, ia], cb[:, ib]
        raw = host(left.T @ fock[cross] @ right)
        s = np.zeros_like(raw) if overlap is None else host(left.T @ overlap[cross] @ right)
        denominator = 1 - s*s
        if np.any(denominator <= 1e-8):
            raise ValueError('POD2 fragment orbital pair overlap is singular or ill-conditioned')
        for method in methods:
            if method == 'pod':
                j = raw * HARTREE2EV
                scheme = 'global_ao_lowdin'
            elif method == 'pod2gs':
                # <A|F|B - s A> / ||B - s A||, separately for each A,B pair.
                j = (raw - ea[ia, None]*s) / np.sqrt(denominator) * HARTREE2EV
                scheme = 'pairwise_gram_schmidt_keep_a'
            else:
                j = (raw - .5*(ea[ia, None]+eb[None, ib])*s) / denominator * HARTREE2EV
                scheme = 'pairwise_lowdin'
            if not np.all(np.isfinite(j)):
                raise ValueError(f'nonfinite {method.upper()} coupling')
            out[method][carrier] = dict(
                status='ok', coupling_ev=j.tolist(), coupling_mev=(1000*j).tolist(),
                scalar_magnitude_ev=float(abs(j[0, 0])) if j.shape == (1, 1) else None,
                orbital_indices_a=ia, orbital_indices_b=ib, neutral_reference_occupied=[occ_a, occ_b],
                orbital_energies_a_ev=(ea[ia]*HARTREE2EV).tolist(),
                orbital_energies_b_ev=(eb[ib]*HARTREE2EV).tolist(),
                pair_overlap=s.tolist(), raw_hamiltonian_hartree=raw.tolist(),
                orthogonalization=scheme, density='converged_dimer')
