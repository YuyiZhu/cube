"""Real two-state electronic couplings. See docs/research/diabatic.md for input conventions."""
import numpy as np

from .coupling import ApplicabilityError, gmh, lowdin


def _keys(data, required, optional=()):
    if not isinstance(data, dict) or not set(required) <= data.keys() <= set(required) | set(optional):
        raise ValueError(f"expected keys {required}, optional {optional}")


def _array(value, shape, name):
    try:
        a = np.asarray(value)
        if a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all():
            return a.astype(float)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"{name} requires finite real numbers of shape {shape}")


def _result(v, **details):
    v = float(v)
    if not np.isfinite(1000 * v):
        raise ValueError("non-finite electronic coupling")
    return dict(status="ok", scalar_magnitude_ev=abs(v), coupling_ev=[[v]],
                coupling_mev=[[1000*v]], **details)


def _orthogonalize(energies_ev, s, hab, **details):
    if abs(s) >= 1:
        raise ApplicabilityError("normalized diabats require |overlap| < 1")
    h = np.array([[energies_ev[0], hab], [hab, energies_ev[1]]])
    heff, _, _ = lowdin(h, np.array([[1., s], [s, 1.]]))
    return _result(heff[0, 1], overlap=float(s), hamiltonian_ev=h.tolist(),
                   orthogonal_hamiltonian_ev=heff.tolist(), **details)


def _cdft(data):
    # Wu / Van Voorhis convention, H + V W with eigenvalue E + V N.
    _keys(data, ("energies_ev", "overlap", "constraints"))
    e = _array(data["energies_ev"], (2,), "energies_ev")
    s = float(_array(data["overlap"], (), "overlap"))
    constraints = data["constraints"]
    if not isinstance(constraints, list) or len(constraints) != 2 or constraints == [[], []]:
        raise ValueError("supply one constraint list per state and at least one constraint")
    estimates = e * s
    for i, rows in enumerate(constraints):
        if not isinstance(rows, list):
            raise ValueError("expected a list of constraints for each state")
        for row in rows:
            names = ("multiplier_ev", "target", "transition")
            _keys(row, names)
            v, n, w = (float(_array(row[key], (), key)) for key in names)
            estimates[i] += v * (n * s - w)
    return _orthogonalize(e, s, estimates.mean(), model="CDFT-CI",
                          hab_estimates_ev=estimates.tolist(),
                          source="externally_constrained_states")


def evaluate(method, data):
    """Evaluate one method-specific JSON object. Energies and couplings are in eV."""
    if method == "gmh":
        _keys(data, ("energies_ev", "dipoles_au"), ("axis",))
        axis = _array(data["axis"], (3,), "axis") if "axis" in data else None
        result = gmh(_array(data["energies_ev"], (2,), "energies_ev"),
                     _array(data["dipoles_au"], (3, 2, 2), "dipoles_au"), axis=axis)
        return _result(result["magnitude"], model="GMH", magnitude_only=True,
                       axis=result["axis"], projected_dipoles_au=result["projected_dipoles"])
    if method == "fcd":
        _keys(data, ("energies_ev", "charge_difference_e"))
        e = _array(data["energies_ev"], (2,), "energies_ev")
        q = _array(data["charge_difference_e"], (2, 2), "charge_difference_e")
        # Mulliken partitioning can give unequal forward/backward transition populations.
        q = (q + q.T) / 2
        contrast = np.hypot(q[1, 1] - q[0, 0], 2*q[0, 1])
        if contrast < 1.e-10:
            raise ApplicabilityError("FCD needs nonzero charge contrast or transition charge")
        return _result(abs((e[1]-e[0])*q[0, 1])/contrast, model="FCD", magnitude_only=True,
                       symmetrized_charge_difference_e=q.tolist())
    if method == "cdft":
        if isinstance(data, dict) and "atoms" in data:
            from .almo import constrained_states
            inputs, populations = constrained_states(data)
            return {**_cdft(inputs), "source": "pyscf_mulliken_population_difference",
                    "population_differences": populations, "ci_input": inputs}
        return _cdft(data)
    if method in ("almo", "msdft2"):
        from .almo import calculate
        e, s, hab, details = calculate(method, data)
        return _orthogonalize(e, s, hab, **details)
    raise ValueError(f"unsupported state method {method!r}")
