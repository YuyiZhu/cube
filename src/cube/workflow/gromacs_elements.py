"""Resolve missing GROMACS element metadata for explicitly labelled real atoms."""
import math
import re


def element_from_name_mass(name, mass):
    from MDAnalysis.guesser.tables import SYMB2Z, masses

    label = re.fullmatch(r'([A-Za-z]{1,2})[0-9]*', str(name))
    symbol = label[1].capitalize() if label else None
    reference = masses.get(symbol, masses.get(symbol.upper())) if symbol else None
    if (symbol not in SYMB2Z or reference is None or mass is None
            or not math.isclose(float(mass), reference, abs_tol=0.1, rel_tol=0)):
        raise ValueError(f'TPR atom {name!r} (mass {mass} Da) has no reliable element; '
                         'provide atomic numbers in the GROMACS topology')
    return symbol


def ensure_elements(universe):
    from MDAnalysis.exceptions import NoDataError

    atoms = universe.atoms
    try:
        elements = atoms.elements
    except NoDataError:
        elements = [''] * len(atoms)
    if all(elements):
        return
    symbols = [element or element_from_name_mass(name, mass)
               for element, name, mass in zip(elements, atoms.names, atoms.masses, strict=True)]
    universe.add_TopologyAttr('elements', symbols)
