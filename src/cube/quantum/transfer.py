"""Frozen-geometry fragment couplings from CPU PySCF or GPU4PySCF.

DIPRO uses converged dimer orbitals/Hamiltonian (Baumeier et al. 2010,
DOI:10.1039/C002337J). ``frozen_density`` uses a different Hamiltonian:
one Fock/KS construction at the sum of isolated neutral fragment densities.
The latter is an explicitly defined neutral frozen-density approximation,
NOT a charged FO-DFT method or a claim to reproduce every FO-DFT flavour.
See Schober, Reuter & Oberhofer, JCP 144, 054103 (2016),
DOI:10.1063/1.4940920, Sec. II (preprint Sec. II.3.1),
https://arxiv.org/html/1512.00200, and FHI-aims manual, Sec. 3.48.
Original abstract excerpt: "the construction of the Hamiltonian".
"""
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import time

import numpy as np

from .coupling import ApplicabilityError, energy_splitting, gmh, host, lowdin
from .config import METHODS, POD_METHODS, SCFConfig, canonical, single_method, check_scales, pod_only
from .geometry import normalize_fragment as _atoms, read_xyz as read_xyz


def _versions():
    versions = {}
    for name in ('numpy', 'pyscf', 'gpu4pyscf-cuda13x', 'cupy-cuda13x', 'cutensor-cu13',
                 'gpu4pyscf-cuda12x', 'cupy-cuda12x', 'cutensor-cu12'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def fo_density(mfa, mfb, metric, xp):
    """Neutral H(2n)@DA variant. Orthogonalize the entire occupied space."""
    occupied = [xp.asarray(m.mo_coeff)[:, xp.asarray(m.mo_occ) > 0] for m in (mfa, mfb)]
    na, nb = (a.shape[0] for a in occupied)
    count = occupied[0].shape[1]
    c = xp.zeros((na+nb, count+occupied[1].shape[1]))
    c[:na, :count], c[na:, count:] = occupied
    gram = c.T @ metric @ c
    eig = xp.linalg.eigvalsh(gram)
    if float(eig[0]) <= 1e-8*float(eig[-1]):
        raise ApplicabilityError('linearly dependent occupied fragment orbitals in FO-DFT')
    # Identical to 2 (C G^-1/2) (C G^-1/2)^T without constructing the square root.
    dm = 2*c @ xp.linalg.solve(gram, c.T)
    return (dm + dm.T)/2


def calculate_transfer(fragment_a, fragment_b, *, config=None, methods=('dipro',),
                       carriers=('hole', 'electron'), assume_equivalent=False,
                       orbital_indices=None, moo_scale_ev=None):
    """Compute couplings; explicit orbital_indices map carrier -> (A indices, B indices).

    Orbital indices are zero-based in the isolated fragment MO order for DIPRO
    and in the fragment Fock-block eigenvalue order for POD2.
    Default near-degenerate HOMO/LUMO manifolds are selected together. Coupling
    blocks are returned without compressing them into an ambiguous scalar rate.
    The supermolecule is neutral and closed-shell. POD2 uses its AO blocks
    directly. The other methods also require neutral closed-shell monomers.
    No coordinates are optimized, and no external MM embedding is implied.
    """
    started = time.perf_counter()
    config = config or SCFConfig()
    config.validate()
    methods, carriers = tuple(map(canonical, methods)), tuple(carriers)
    if single_method(methods) not in METHODS:
        raise ValueError(f'select one method from {METHODS}')
    check_scales(moo_scale_ev or {}, methods, carriers)
    if not carriers or len(set(carriers)) != len(carriers) or any(c not in ('hole', 'electron') for c in carriers):
        raise ValueError('carriers must select hole and/or electron without duplicates')
    if type(assume_equivalent) is not bool:
        raise ValueError('assume_equivalent must be boolean')
    if orbital_indices is not None:
        if not isinstance(orbital_indices, dict) or any(k not in carriers for k in orbital_indices):
            raise ValueError('orbital_indices must map requested carriers to (A indices, B indices)')
        if any(not isinstance(v, (tuple, list)) or len(v) != 2 for v in orbital_indices.values()):
            raise ValueError('each explicit selection needs both A and B orbital indices')
    a, b = _atoms(fragment_a), _atoms(fragment_b)
    from pyscf import gto, lib
    lib.num_threads(config.threads)
    xp = np
    device = None
    gpu_runtime = None
    if config.backend == 'gpu':
        import cupy as xp
        device = xp.cuda.runtime.getDeviceProperties(xp.cuda.runtime.getDevice())['name']
        device = device.decode() if isinstance(device, bytes) else str(device)
        from gpu4pyscf.lib import cutensor
        gpu_runtime = {'driver_version': xp.cuda.runtime.driverGetVersion(),
                       'runtime_version': xp.cuda.runtime.runtimeGetVersion(),
                       'tensor_contraction_engine': cutensor.contract_engine or 'cutensor',
                       'projection_array_module': xp.__name__}

    def sync():
        if config.backend == 'gpu':
            xp.cuda.get_current_stream().synchronize()

    def molecule(atoms):
        # Same spherical/cartesian convention, basis and atom order in every SCF.
        mol = gto.M(atom=atoms, basis=config.basis, unit=config.unit,
                    charge=0, spin=0, cart=False, verbose=0,
                    max_memory=config.max_memory_mb)
        if any(mol.atom_charge(i) <= 0 for i in range(mol.natm)):
            raise ValueError('ghost atoms are not supported in this isolated-fragment basis convention')
        return mol

    md = molecule(a+b)

    def mean_field(mol):
        mf = mol.RHF() if config.xc.lower() == 'hf' else mol.RKS(xc=config.xc)
        mf = mf.density_fit(auxbasis=config.auxbasis)
        mf.conv_tol, mf.max_cycle = config.conv_tol, config.max_cycle
        mf.conv_tol_grad = min(math.sqrt(config.conv_tol), 1e-7)
        mf.direct_scf_tol = 1e-13
        if hasattr(mf, 'grids'):
            mf.grids.level = config.grid_level
        return mf.to_gpu() if config.backend == 'gpu' else mf

    timings, scf_records = {}, {}

    def run(mol, label):
        mf = mean_field(mol)
        sync()
        t = time.perf_counter()
        mf.kernel()
        sync()
        timings[label] = time.perf_counter()-t
        if not mf.converged or not math.isfinite(float(mf.e_tot)):
            raise RuntimeError(f'{label} SCF did not converge; no coupling is emitted')
        if config.backend == 'gpu' and not isinstance(mf.mo_coeff, xp.ndarray):
            raise RuntimeError('GPU request produced host MO coefficients')
        scf_records[label] = {'converged': bool(mf.converged), 'energy_hartree': float(mf.e_tot),
                              'cycles': int(mf.cycles) if hasattr(mf, 'cycles') else None,
                              'class': type(mf).__module__+'.'+type(mf).__name__}
        return mf

    mfa = mfb = None
    if not pod_only(methods):
        ma, mb = molecule(a), molecule(b)
        na, nb = ma.nao_nr(), mb.nao_nr()
        if md.nao_nr() != na+nb or md.aoslice_by_atom()[len(a)-1, 3] != na:
            raise ValueError('fragment/dimer AO mapping is inconsistent')
        mfa, mfb = run(ma, 'fragment_a'), run(mb, 'fragment_b')
    need_dimer = bool(set(methods) - {'frozen_density', 'fo_dft', 'moo'})
    mfd = run(md, 'dimer') if need_dimer else mean_field(md)
    s = xp.asarray(mfd.get_ovlp())
    if mfa is not None and not (xp.allclose(s[:na, :na], xp.asarray(mfa.get_ovlp()), atol=1e-11, rtol=1e-10) and xp.allclose(s[na:, na:], xp.asarray(mfb.get_ovlp()), atol=1e-11, rtol=1e-10)):
        raise ValueError('isolated and dimer AO metrics do not match')
    operators = {}
    if need_dimer:
        operators['dipro'] = xp.asarray(mfd.get_fock(dm=mfd.make_rdm1()))
    if 'fo_dft' in methods:
        sync()
        t = time.perf_counter()
        operators['fo_dft'] = xp.asarray(mfd.get_fock(dm=fo_density(mfa, mfb, s, xp)))
        sync()
        timings['fo_dft_fock'] = time.perf_counter()-t
    if 'frozen_density' in methods:
        sync()
        t = time.perf_counter()
        dm = xp.zeros((na+nb, na+nb))
        dm[:na, :na], dm[na:, na:] = mfa.make_rdm1(), mfb.make_rdm1()
        # Baumeier et al. (2010), noSCF approximation, and the neutral-density
        # Hamiltonian distinctions discussed by Schober et al. (2016).
        # Here P=P_A (direct sum) P_B is explicitly the AO-density sum, not a
        # determinant formed by orthogonalizing all occupied fragment orbitals.
        # No call to kernel() on this density, and no occupation reset/charge claim.
        operators['frozen_density'] = xp.asarray(mfd.get_fock(dm=dm))
        sync()
        timings['frozen_density_fock'] = time.perf_counter()-t

    return _evaluate_transfer(mfa, mfb, mfd, operators, s, config=config,
                              methods=methods, carriers=carriers,
                              assume_equivalent=assume_equivalent, orbital_indices=orbital_indices,
                              xp=xp, scf_records=scf_records, timings=timings, started=started,
                              device=device, gpu_runtime=gpu_runtime, a=a, b=b, moo_scale_ev=moo_scale_ev)


def _evaluate_transfer(mfa, mfb, mfd, operators, s, *, config, methods, carriers,
                       assume_equivalent, orbital_indices, xp, scf_records, timings,
                       started, device, gpu_runtime, a, b, ao_order=None, atom_groups=None,
                       moo_scale_ev=None):
    """Shared projection algebra for live SCF and saved complete MO data."""
    from pyscf.data.nist import HARTREE2EV
    single_method(methods)
    md = mfd.mol
    legacy_methods = tuple(m for m in methods if m not in POD_METHODS)
    if legacy_methods:
        na, nb = mfa.mol.nao_nr(), mfb.mol.nao_nr()
    need_dimer = 'dipro' in operators

    def sync():
        if config.backend == 'gpu':
            xp.cuda.get_current_stream().synchronize()

    def select(mf, carrier, explicit=None):
        energies, occupied = host(mf.mo_energy), host(mf.mo_occ) > 0
        sector = np.flatnonzero(occupied if carrier == 'hole' else ~occupied)
        if not len(sector):
            raise ApplicabilityError(f'no {carrier} frontier orbitals available')
        frontier = sector[-1] if carrier == 'hole' else sector[0]
        if explicit is None:
            indices = sector[abs(energies[sector]-energies[frontier])*HARTREE2EV <= config.degeneracy_tolerance_ev].tolist()
        else:
            indices = list(explicit)
            if not indices or len(set(indices)) != len(indices) or any(type(i) is not int or i not in sector for i in indices):
                raise ValueError('explicit orbital indices must be unique zero-based indices in the carrier occupation sector')
        c = xp.asarray(mf.mo_coeff[:, indices]).copy()
        for j in range(c.shape[1]):
            anchor = int(xp.argmax(xp.abs(c[:, j])))
            if float(c[anchor, j]) < 0:
                c[:, j] *= -1  # deterministic display gauge; |V| is gauge invariant
        return indices, c

    output = {}
    max_projection_residual = 0.0
    for carrier in carriers if legacy_methods else ():
        explicit = None if orbital_indices is None else orbital_indices.get(carrier)
        ia, ca = select(mfa, carrier, None if explicit is None else explicit[0])
        ib, cb = select(mfb, carrier, None if explicit is None else explicit[1])
        n_a, n_b = len(ia), len(ib)
        c = xp.zeros((na+nb, n_a+n_b))
        c[:na, :n_a], c[na:, n_a:] = ca, cb
        overlap = c.T @ s @ c
        projected, effective, orthogonalizer = {}, {}, None
        for name, operator in operators.items():
            h = c.T @ operator @ c
            eff, orthogonalizer, _ = lowdin(h, overlap)
            projected[name], effective[name] = h, eff
        results = {}
        for method in legacy_methods:
            if method == 'et_fmo':
                # HAB79 ET-FMO. Apply Valeev's two-orbital correction per pair.
                # DIPRO instead orthogonalizes the entire selected manifold.
                raw = host(projected['dipro'])*HARTREE2EV
                cross = host(overlap[:n_a, n_a:])
                if np.any(1-cross**2 <= 1e-8):
                    raise ApplicabilityError('singular ET-FMO frontier orbital pair')
                ea, eb = np.diag(raw)[:n_a, None], np.diag(raw)[None, n_a:]
                hab = raw[:n_a, n_a:]
                denom = 1-cross**2
                values = (hab-cross*(ea+eb)/2)/denom
                center = ((ea+eb)/2-cross*hab)/denom
                offset = (ea-eb)/(2*np.sqrt(denom))
                results[method] = dict(status='ok', coupling_ev=values.tolist(),
                    coupling_mev=(values*1000).tolist(),
                    scalar_magnitude_ev=float(abs(values[0, 0])) if values.size == 1 else None,
                    pair_overlap=cross.tolist(), raw_hamiltonian_ev=raw.tolist(),
                    site_a_ev=(center+offset).tolist(), site_b_ev=(center-offset).tolist(),
                    density='converged_dimer', orthogonalization='pairwise_lowdin')
                continue
            if method == 'moo':
                scale = moo_scale_ev[carrier]
                values = host(overlap[:n_a, n_a:]) * scale
                results[method] = dict(status='ok', scale_ev=scale,
                                       coupling_ev=values.tolist(), coupling_mev=(1000*values).tolist(),
                                       scalar_magnitude_ev=float(abs(values[0, 0])) if values.size == 1 else None)
                continue
            if method in ('dipro', 'frozen_density', 'fo_dft'):
                block = effective[method][:n_a, n_a:]*HARTREE2EV
                values = host(block)
                results[method] = {
                    'status': 'ok', 'coupling_ev': values.tolist(),
                    'coupling_mev': (values*1000).tolist(),
                    'scalar_magnitude_ev': float(abs(values[0, 0])) if values.shape == (1, 1) else None,
                    'frobenius_norm_ev': float(xp.linalg.norm(block)),
                    'singular_values_ev': host(xp.linalg.svd(block, compute_uv=False)).tolist(),
                    'raw_hamiltonian_hartree': host(projected[method]).tolist(),
                    'orthogonal_hamiltonian_hartree': host(effective[method]).tolist(),
                    'density': {'dipro': 'converged_dimer', 'frozen_density': 'sum_isolated_neutral_fragments',
                                'fo_dft': 'neutral_orthogonalized_occupied_fragments'}[method],
                }
                continue
            try:
                if n_a != 1 or n_b != 1:
                    raise ApplicabilityError('two-state method rejected: selected fragment manifolds contain more than one orbital per fragment')
                occ = host(mfd.mo_occ) > 0
                sector = np.flatnonzero(occ if carrier == 'hole' else ~occ)
                pair = sector[-2:] if carrier == 'hole' else sector[:2]
                if len(pair) != 2:
                    raise ApplicabilityError('two dimer frontier orbitals are required')
                pair_coeff = xp.asarray(mfd.mo_coeff[:, pair])
                weights = (c @ orthogonalizer).T @ s @ pair_coeff
                singular = xp.linalg.svd(weights, compute_uv=False)
                leakage = max(0.0, 1-float(singular[-1])**2)
                if leakage > config.max_pair_leakage:
                    raise ApplicabilityError('dimer frontier pair does not span the selected fragment subspace')
                energies = host(mfd.mo_energy[pair])
                if method == 'esid':
                    value = energy_splitting(energies, host(xp.diag(effective['dipro'])),
                                             equivalent=assume_equivalent,
                                             tolerance=config.site_tolerance_ev/HARTREE2EV)
                    details = {'equivalent_fragment_assumption': assume_equivalent}
                elif method == 'orbital_fcd':
                    # Mulliken difference of populations P_A-P_B, symmetrized in AO space.
                    signs = xp.ones(na+nb)
                    signs[na:] = -1.
                    q = host(pair_coeff.T @ ((signs[:, None]+signs[None, :])*s/2) @ pair_coeff)
                    contrast = math.hypot(q[1,1]-q[0,0], 2*q[0,1])
                    if contrast <= 1e-10:
                        raise ApplicabilityError('orbital FCD undefined: no fragment charge contrast')
                    value = abs(float((energies[1]-energies[0])*q[0,1]))/contrast
                    details = dict(approximation='orbital_Mulliken_population_difference',
                                   population_difference=q.tolist())
                else:
                    # AO position integrals use CPU libcint; SCF and projection are GPU
                    # when requested. Nuclear dipole is a common diagonal offset and
                    # cancels in the GMH expression for orthonormal orbital states.
                    ao_dipole = -xp.asarray(md.intor('int1e_r', comp=3, hermi=1))
                    if ao_order is not None:
                        ao_dipole = ao_dipole[:, ao_order, :][:, :, ao_order]
                    dipoles = xp.einsum('pi,xpq,qj->xij', pair_coeff, ao_dipole, pair_coeff)
                    details = gmh(energies, host(dipoles))
                    value = details.pop('magnitude')
                    details.update({'approximation': 'single_particle_orbital_GMH_not_many_electron_GMH',
                                    'dipoles_au': host(dipoles).tolist(), 'ao_dipole_integrals_backend': 'cpu_libcint'})
                results[method] = {'status': 'ok', 'scalar_magnitude_ev': value*HARTREE2EV,
                                   'scalar_magnitude_mev': value*HARTREE2EV*1000,
                                   'dimer_orbital_indices': pair.tolist(), 'pair_subspace_leakage': leakage, **details}
            except ApplicabilityError as exc:
                results[method] = {'status': 'not_applicable', 'reason': str(exc)}
        if need_dimer:
            # Complete, not truncated, dimer MO expansion checks AO mapping:
            # F_sub = U eps U^T, U=C_frag^T S C_dimer. Same operator as DIPRO.
            u = c.T @ s @ xp.asarray(mfd.mo_coeff)
            reconstructed = (u*xp.asarray(mfd.mo_energy)[None, :]) @ u.T
            residual = float(xp.max(xp.abs(reconstructed-projected['dipro'])))
            max_projection_residual = max(max_projection_residual, residual)
            if residual > 1e-6:
                raise RuntimeError('dimer Fock/MO projection residual exceeds 1e-6 Hartree')
        output[carrier] = {'orbital_indices_a': ia, 'orbital_indices_b': ib,
                           'fragment_overlap': host(overlap).tolist(), 'methods': results}
    pod_methods = tuple(m for m in methods if m in POD_METHODS)
    if pod_methods:
        from .pod2 import project_many
        if atom_groups is None:
            atom_groups = (list(range(len(a))), list(range(len(a), len(a)+len(b))))
        pods = project_many(md, atom_groups, operators['dipro'], s, carriers, config,
                            orbital_indices, xp, ao_order, methods=pod_methods)
        for name, pod in pods.items():
            for carrier, result in pod.items():
                output.setdefault(carrier, {'methods': {}})['methods'][name] = result
    sync()
    request = {'fragment_a': a, 'fragment_b': b, 'config': asdict(config),
               'methods': methods, 'carriers': carriers, 'assume_equivalent': assume_equivalent,
               'orbital_indices': orbital_indices}
    if moo_scale_ev:
        request['moo_scale_ev'] = moo_scale_ev
    complete = all(r['status'] == 'ok' for c in output.values() for r in c['methods'].values())
    return {'schema': 'cube-transfer-1', 'status': 'completed' if complete else 'partial', 'input': request,
            'input_sha256': hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
            'backend': config.backend, 'device': device, 'gpu_runtime': gpu_runtime, 'versions': _versions(),
            'scf': scf_records, 'timings_seconds': {**timings, 'total': time.perf_counter()-started},
            'maximum_complete_mo_projection_residual_hartree': max_projection_residual if need_dimer and legacy_methods else None,
            'results': output,
            'scope': 'neutral_closed_shell_frozen_geometry_no_MM_embedding'}
