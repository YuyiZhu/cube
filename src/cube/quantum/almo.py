"""Two-fragment ALMO(MSDFT) and ALMO(MSDFT2) ground-state transfer.

Mao et al., https://arxiv.org/abs/1909.00093; Q-Chem 5.3 Eqs. 10.110-119.
Occupied orbitals are optimized over the AO subspace of each fragment.
"""
import numpy as np

from .coupling import ApplicabilityError
from .diabatic import _array, _keys
from .geometry import normalize_atoms


def _validate(data, constrained=False):
    extra = ("charge", "spin", "population_difference_targets") if constrained else ("occupations",)
    _keys(data, ("atoms", "basis", "xc", "fragments", *extra),
          ("grid_level", "threads", "max_iterations"))
    try:
        atoms = normalize_atoms(data["atoms"])
        frags = data["fragments"]
        occupations = None if constrained else np.asarray(data["occupations"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid atoms or occupations") from exc
    if not isinstance(frags, list) or len(frags) != 2 or not all(isinstance(f, list) and f for f in frags):
        raise ValueError("fragments must contain two lists of one-based atom indices")
    ids = frags[0] + frags[1]
    if not all(type(i) is int for i in ids) or sorted(ids) != list(range(1, len(atoms)+1)):
        raise ValueError("fragment atom indices must partition the molecule")
    if constrained:
        if any(type(data[k]) is not int for k in ("charge", "spin")):
            raise ValueError("charge and spin must be integers")
    else:
        if occupations.shape != (2, 2, 2) or occupations.dtype.kind not in "iu" or np.any(occupations < 0):
            raise ValueError("occupations must be integer [state,fragment,alpha/beta] counts")
        delta = occupations[0].astype(float) - occupations[1]
        if np.any(delta.sum(axis=0)) or np.abs(delta).sum() != 2:
            raise ValueError("the states must transfer a single electron and conserve each total spin population")
    if not isinstance(data["basis"], str) or not data["basis"].strip():
        raise ValueError("basis must name a PySCF Gaussian basis")
    if not isinstance(data["xc"], str) or data["xc"].lower() not in (
            "hf", "lda,vwn", "pbe", "pbe0", "b3lyp", "blyp", "bp86"):
        raise ValueError("choose HF, LDA,VWN, PBE, PBE0, B3LYP, BLYP or BP86")
    for key, default in (("threads", 1), ("max_iterations", 200), ("grid_level", 3)):
        x = data.get(key, default)
        if type(x) is not int or not (0 <= x <= 9 if key == "grid_level" else x > 0):
            raise ValueError(f"invalid {key}")
    return atoms, frags, occupations


def _occupied(c, s):
    """Return a normalized determinant without changing its occupied span."""
    if c.shape[1] == 0:
        return c, c.T
    gram = c.T @ s @ c
    w, u = np.linalg.eigh(gram)
    if w[0] < 1.e-10 * max(1., w[-1]):
        raise ApplicabilityError("linearly dependent ALMO occupied orbitals")
    return c @ ((u/np.sqrt(w)) @ u.T), (u/w) @ u.T @ c.T


def _optimize(mf, h, s, maps, numbers, f0, maxiter):
    """Minimize E[P] for P=C(C^T S C)^-1 C^T by varying only local blocks of C."""
    from scipy.optimize import minimize

    index, guess = [], []
    for spin in (0, 1):
        for m, n in zip(maps, numbers[:, spin]):
            if not n:
                continue
            if n > m.shape[1]:
                raise ValueError("fragment occupations exceed available orbitals")
            vec = np.linalg.eigh(m.T @ f0[spin] @ m)[1][:, :n]
            index.append((spin, m, vec.shape))
            guess.append(vec.ravel())

    def unpack(x):
        pos = 0
        blocks = [[], []]
        for spin, m, (rows, cols) in index:
            count = rows * cols
            blocks[spin].append(m @ x[pos:pos+count].reshape(rows, cols))
            pos += count
        return [_occupied(np.hstack(b) if b else np.empty((len(s), 0)), s) for b in blocks]

    def objective(x):
        pairs = unpack(x)
        dm = np.stack([c @ c.T for c, _ in pairs])
        veff = mf.get_veff(dm=dm)
        energy = mf.energy_tot(dm=dm, h1e=h, vhf=veff)
        # dE/dC = 2 (I - S P) F C (C^T S C)^-1, separately for each spin.
        derivs = []
        for spin, (_, dual) in enumerate(pairs):
            a = (h + veff[spin]) @ dual.T
            derivs.append(2 * (a - s @ dm[spin] @ a))
        pos = [0, 0]
        grad = []
        for spin, m, (_, n) in index:
            grad.append((m.T @ derivs[spin][:, pos[spin]:pos[spin]+n]).ravel())
            pos[spin] += n
        return energy, np.concatenate(grad)

    opt = minimize(objective, np.concatenate(guess), jac=True, method="L-BFGS-B",
                   options={"gtol": 1e-8, "ftol": 1.e-15, "maxiter": maxiter, "maxls": 30})
    err = float(np.max(abs(opt.jac)))
    if not opt.success or not np.isfinite(err) or err > 1.e-5:
        raise ApplicabilityError(f"ALMO optimization did not converge, maximum derivative {err:.3g}")
    return [c for c, _ in unpack(opt.x)], float(opt.fun), dict(iterations=int(opt.nit), max_derivative=err)


def _transition(left, right, s):
    overlap, density = 1., []
    for a, b in zip(left, right):
        cross = b.T @ s @ a
        if cross.size and np.linalg.svd(cross, compute_uv=False)[-1] <= 1.e-9:
            raise ApplicabilityError("singular occupied cross-overlap in transition density")
        overlap *= np.linalg.det(cross)
        density.append(a @ np.linalg.solve(cross, b.T))
    if abs(overlap) < 1.e-12:
        raise ApplicabilityError("determinant overlap is below numerical cutoff")
    return float(overlap), np.stack(density)


def _energy(mf, h, dm, exchange):
    """Bare one-electron, nuclear, Hartree and scaled exact-exchange terms."""
    from pyscf.scf.hf import get_jk

    j, k = get_jk(mf.mol, dm, hermi=0)
    v = j.sum(axis=0) - exchange * k
    return (mf.mol.energy_nuc() + np.einsum("ij,ji", h, dm.sum(axis=0))
            + 0.5 * np.einsum("xij,xji", dm, v))


def calculate(method, data):
    """Optimize both charge-localized states and form the nonorthogonal Hamiltonian."""
    atoms, fragments, occ = _validate(data)
    from pyscf import dft, gto, lib
    from pyscf.data.nist import HARTREE2EV

    with lib.with_omp_threads(data.get("threads", 1)):
        na, nb = map(int, occ[0].sum(axis=0))
        charge = sum(gto.charge(element) for element, _ in atoms) - na - nb
        mol = gto.M(atom=atoms, unit="Angstrom", basis=data["basis"], charge=charge,
                    spin=na-nb, verbose=0)
        mf = dft.UKS(mol)
        mf.xc = data["xc"]
        mf.grids.level = data.get("grid_level", 3)
        mf.small_rho_cutoff = 0.
        h, s = mf.get_hcore(), mf.get_ovlp()
        maps = []
        slices = mol.aoslice_by_atom()
        for frag in fragments:
            idx = np.concatenate([np.arange(*slices[i-1, 2:]) for i in frag])
            w, u = np.linalg.eigh(s[np.ix_(idx, idx)])
            if w[0] <= 1.e-10:
                raise ApplicabilityError("singular fragment AO metric")
            m = np.zeros((len(s), len(idx)))
            m[idx, :] = u / np.sqrt(w)
            maps.append(m)
        f0 = h + mf.get_veff(dm=mf.get_init_guess(key="minao"))
        states = [_optimize(mf, h, s, maps, numbers, f0, data.get("max_iterations", 200))
                  for numbers in occ]
        overlap, dm = _transition(states[0][0], states[1][0], s)
        if method == "almo":
            # Original MSDFT: mean of E_KS-E_HF computed on the same occupied spaces.
            correction = np.mean([energy - _energy(mf, h, np.stack([q@q.T for q in c]), 1.)
                                  for c, energy, _ in states])
            normalized = _energy(mf, h, dm, 1.) + correction
        else:
            # Exact exchange uses the nonsymmetric transition density. Only the
            # semilocal XC term uses the Hermitian part of this density.
            ni = mf._numint
            omega, _, hybrid = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
            if omega:
                raise ValueError("range separation is not supported in this MSDFT2 implementation")
            sym = 0.5 * (dm + dm.transpose(0, 2, 1))
            _, exc, _ = ni.nr_uks(mol, mf.grids, mf.xc, sym)
            normalized = _energy(mf, h, dm, hybrid) + exc
    details = dict(model="ALMO(MSDFT2)" if method == "msdft2" else "ALMO(MSDFT)",
                   basis=data["basis"], xc=data["xc"], charge=int(charge), spin=na-nb,
                   grid_level=mf.grids.level, optimizations=[o for _, _, o in states])
    return (np.array([e for _, e, _ in states]) * HARTREE2EV, overlap,
            float(overlap * normalized * HARTREE2EV), details)


def constrained_states(data):
    """Solve a single Mulliken population-difference constraint on each UKS state."""
    atoms, fragments, _ = _validate(data, constrained=True)
    targets = _array(data["population_difference_targets"], (2,), "population_difference_targets")
    if abs(targets[1]-targets[0]) < 1.e-6:
        raise ValueError("choose two distinct population constraints")
    from pyscf import dft, gto, lib
    from pyscf.data.nist import HARTREE2EV
    from scipy.linalg import eigvalsh
    from scipy.optimize import brentq

    with lib.with_omp_threads(data.get("threads", 1)):
        mol = gto.M(atom=atoms, unit="Angstrom", basis=data["basis"], charge=data["charge"],
                    spin=data["spin"], verbose=0)
        mf = dft.UKS(mol)
        mf.xc = data["xc"]
        mf.grids.level = data.get("grid_level", 3)
        mf.small_rho_cutoff = 0.
        mf.max_cycle = data.get("max_iterations", 200)
        mf.conv_tol = 1.e-11
        mf.conv_tol_grad = 1.e-8
        mf.chkfile = None
        h0, s = mf.get_hcore(), mf.get_ovlp()
        weights = -np.ones(mol.nao)
        for i in fragments[0]:
            a, b = mol.aoslice_by_atom()[i-1, 2:]
            weights[a:b] = 1
        op = s * (weights[:, None] + weights[None, :]) * .5
        limits = eigvalsh(op, s)
        lo = sum(limits[:n].sum() for n in mol.nelec)
        hi = sum(limits[::-1][:n].sum() for n in mol.nelec)
        if np.any(targets <= lo) or np.any(targets >= hi):
            raise ValueError(f"choose attainable Mulliken population differences in ({lo}, {hi})")

        def solve(v):
            mf.get_hcore = lambda mol=None: h0 + v * op
            mf.kernel()
            if not mf.converged:
                raise ApplicabilityError(f"CDFT inner SCF failed at multiplier {v:.8g} hartree")
            return float(np.einsum("ij,ji", op, mf.make_rdm1().sum(axis=0)))

        q0 = solve(0.)
        states, energies, multipliers, populations = [], [], [], []
        for target in targets:
            if abs(q0-target) < 1.e-9:
                v = 0.
            else:
                endpoint = np.copysign(.02, q0-target)
                for attempt in range(12):
                    if (solve(endpoint)-target)*(q0-target) <= 0.:
                        break
                    endpoint *= 2
                else:
                    raise ApplicabilityError("could not bracket the CDFT constraint")
                v = brentq(lambda x: solve(x)-target, min(0., endpoint), max(0., endpoint), xtol=1.e-11)
            population = solve(v)
            if abs(population-target) > 1.e-6:
                raise ApplicabilityError("CDFT population residual exceeds 1e-6 e")
            # Remove the Lagrange term from the physical diagonal energy.
            energies.append(float((mf.e_tot-v*population)*HARTREE2EV))
            states.append([c[:, occ > .5].copy() for c, occ in zip(mf.mo_coeff, mf.mo_occ)])
            multipliers.append(float(v*HARTREE2EV))
            populations.append(population)
        overlap, dm = _transition(*states, s)
        transition = float(overlap*np.einsum("ij,ji", dm.sum(axis=0), op))
    rows = [[dict(target=float(q), multiplier_ev=v, transition=transition)] for q, v in zip(targets, multipliers)]
    return dict(energies_ev=energies, overlap=overlap, constraints=rows), populations
