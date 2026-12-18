"""Dependency-free electronic-structure settings shared by the CLI and API."""
from dataclasses import dataclass
import math

POD_METHODS = ('pod', 'pod2', 'pod2l', 'pod2gs')
CHECKPOINT_METHODS = ('dipro', 'et_fmo', 'fo_dft', 'esid', 'orbital_gmh', 'orbital_fcd', 'moo', *POD_METHODS)
METHODS = (*CHECKPOINT_METHODS, 'frozen_density')
STATE_METHODS = ('gmh', 'fcd', 'cdft', 'almo', 'msdft2')
EXTERNAL_METHODS = ('indo_s', 'zindo_s', 'scc_dftb', 'fo_dftb', 'dftb1', 'dftb3')
DATA_METHODS = (*STATE_METHODS, *EXTERNAL_METHODS, 'aom', 'moo')


def canonical(name):
    if not isinstance(name, str):
        raise ValueError('expected a transfer method name')
    key = name.strip().lower().replace('-', '_').replace('/', '_')
    return {'esd': 'esid', 'pos2gs': 'pod2gs', 'cdft_ci': 'cdft', 'ef_fmo': 'et_fmo',
            'ms_dft2': 'msdft2', 'fodft': 'fo_dft', 'pod2_l': 'pod2l',
            'pod2_gs': 'pod2gs'}.get(key, key)


def single_method(methods):
    """Preserve the one-element sequence used in settings and report schemas."""
    if len(methods) != 1:
        raise ValueError('select exactly one transfer method per calculation')
    return methods[0]


def pod_only(methods):
    return bool(methods) and set(methods) <= set(POD_METHODS)


def needs_monomers(settings):
    return 'method-data-dir' not in settings and not pod_only(settings.get('transfer-integrals-method'))


def check_scales(scales, methods, carriers):
    required = set(carriers) if 'moo' in methods else set()
    if set(scales) != required:
        raise ValueError('give one signed moo_scale_ev per requested carrier only when using MOO')
    for value in scales.values():
        if type(value) not in (int, float) or not math.isfinite(value) or not value:
            raise ValueError('MOO requires a finite, nonzero scale in eV')


@dataclass(frozen=True)
class SCFConfig:
    backend: str = 'cpu'
    basis: str = 'def2-svp'
    xc: str = 'b3lyp'
    auxbasis: str = 'def2-universal-jkfit'
    unit: str = 'Angstrom'
    conv_tol: float = 1e-10
    max_cycle: int = 100
    grid_level: int = 3
    threads: int = 4
    max_memory_mb: int = 4000
    degeneracy_tolerance_ev: float = 0.01
    site_tolerance_ev: float = 0.001
    max_pair_leakage: float = 0.15

    def validate(self):
        if self.backend not in ('cpu', 'gpu') or self.unit not in ('Angstrom', 'Bohr'):
            raise ValueError('backend must be cpu/gpu and unit Angstrom/Bohr')
        for name in ('basis', 'xc', 'auxbasis'):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f'{name} must be a nonempty string')
        for name in ('max_cycle', 'threads', 'max_memory_mb'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.grid_level) is not int or not 0 <= self.grid_level <= 9:
            raise ValueError('grid_level must be an integer in [0,9]')
        for name in ('conv_tol', 'degeneracy_tolerance_ev', 'site_tolerance_ev'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        value = self.max_pair_leakage
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError('max_pair_leakage must be in [0,1)')
