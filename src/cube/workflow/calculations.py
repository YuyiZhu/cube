"""Calculation entry registry and dependency-free routing of shared modules.

Register new calculation types here (or through register_calculation). A solver
is a callable(control, preparation_report, *, resume) returning a result dict.
Import expensive solver dependencies inside that callable, never in the parser.
"""
from dataclasses import dataclass
import re
from typing import Callable

EXTRACTION = 'get_dimers_monomers'
FRAGMENT_EXTRACTION = 'get_dimers_monomers_fragments'
EXTRACTION_ALIASES = ('get_dimer', FRAGMENT_EXTRACTION)
KMC = 'kmc'
DOS = 'dos'
EXCITON_TRANSPORT = 'exciton-transport'
SURFACE_DYNAMICS = 'surface-hopping-dynamics'
QUANTUM_SECTIONS = ('two-fragment', 'two-mol', 'one-mol', 'reorganization-energy')
MODULE_SECTIONS = (EXTRACTION, *QUANTUM_SECTIONS, KMC, EXCITON_TRANSPORT, SURFACE_DYNAMICS, DOS, 'polymer')
PREPARATION = (EXTRACTION, 'one-mol', 'two-mol', 'two-fragment', 'reorganization-energy')
MODULE_ORDER = ('polymer', *PREPARATION, DOS, KMC, EXCITON_TRANSPORT, SURFACE_DYNAMICS)


@dataclass(frozen=True)
class CalculationType:
    modules: tuple[str, ...]
    solver: Callable | None = None
    unavailable_reason: str | None = None
    required_modules: tuple[str, ...] = ()


CALCULATIONS: dict[str, CalculationType] = {}


def register_calculation(name, calculation):
    if not re.fullmatch(r'[a-z][a-z0-9-]*', name) or name in (*MODULE_SECTIONS, 'end', *EXTRACTION_ALIASES):
        raise ValueError('calculation name must be a distinct lowercase section name')
    if name in CALCULATIONS:
        raise ValueError(f'calculation already registered: {name}')
    if not isinstance(calculation, CalculationType):
        raise TypeError('expected a CalculationType')
    if len(set(calculation.modules)) != len(calculation.modules) or not set(calculation.modules) <= set(MODULE_SECTIONS):
        raise ValueError('calculation modules must be unique registered modules')
    if calculation.solver is not None and not callable(calculation.solver):
        raise TypeError('solver must be callable')
    if not set(calculation.required_modules) <= set(calculation.modules):
        raise ValueError('required modules must belong to the calculation')
    CALCULATIONS[name] = calculation


def _charge_result(control,preparation_report,*,resume):
    if KMC in preparation_report['tasks'] and 'charge-carrier' in preparation_report['module_owners'].get(KMC,[]):
        result=preparation_report['tasks'][KMC]
        field = control.sections[KMC].get('electric-field-v-m', (0,0,0))
        return {**result,'scope':('static_finite_field_single_carrier_transport' if any(field)
                                  else 'static_zero_field_single_carrier_transport')}
    return {'status':'prepared','reason':'kmc_not_requested',
            'note':'parameter preparation completed; no mobility simulation was requested'}


def _surface_result(control, preparation_report, *, resume):
    return preparation_report['tasks'][SURFACE_DYNAMICS]


def _exciton_result(control, preparation_report, *, resume):
    return preparation_report['tasks'][EXCITON_TRANSPORT]


def _dos_result(control, preparation_report, *, resume):
    return preparation_report['tasks'][DOS]


register_calculation('charge-carrier', CalculationType((*PREPARATION, KMC), solver=_charge_result))
register_calculation('density-of-states', CalculationType((DOS,), solver=_dos_result, required_modules=(DOS,)))
register_calculation('exciton', CalculationType((EXTRACTION, EXCITON_TRANSPORT),
    solver=_exciton_result, required_modules=(EXCITON_TRANSPORT,)))
register_calculation('surface-hopping', CalculationType((EXTRACTION, SURFACE_DYNAMICS),
    solver=_surface_result, required_modules=(SURFACE_DYNAMICS,)))


def section_names():
    return (*CALCULATIONS, *MODULE_SECTIONS)


def route_sections(available, entries, only=None, *, module_switches=None):
    """Compose main workflows and independently requested shared modules.

    Submodule do=1 requests execution without a main calculation; do=0 disables
    that submodule. Omitted do retains automatic main-workflow/legacy dispatch.
    --only narrows the selected union and never overrides an explicit do=0.
    """
    switches = module_switches or {}
    extraction = FRAGMENT_EXTRACTION if FRAGMENT_EXTRACTION in available else EXTRACTION
    def named(module):
        return extraction if module in (EXTRACTION,*EXTRACTION_ALIASES) else module
    order = tuple(map(named,MODULE_ORDER))
    supported = {name:tuple(map(named,cal.modules)) for name,cal in CALCULATIONS.items()}
    required = {name:tuple(map(named,cal.required_modules)) for name,cal in CALCULATIONS.items()}
    requested = {named(s) for s in (only or ())}
    if not requested <= set(available):
        raise ValueError('--only must name a section present in input')
    entry_filter = requested.intersection(CALCULATIONS)
    module_filter = requested.intersection(order)
    selected = [name for name in CALCULATIONS if name in entries and (not entry_filter or name in entry_filter)]
    enabled = [name for name in selected if entries[name]['do'] == 1]
    disabled = [name for name in selected if entries[name]['do'] == 0]
    if entries:
        owners = {module: [name for name in enabled if module in supported[name]
                           and entries[name].get(module, 1) == 1]
                  for module in order}
    else:
        owners = {module: ['legacy'] for module in order}
    for module in order:
        if switches.get(module) == 0:
            owners[module] = []
        elif switches.get(module) == 1:
            # Module requests are independent of main selection and ownership.
            owners[module] = [name for name in owners[module] if name != 'legacy']+['standalone']
    tasks = [module for module in order if module in available and owners[module]
             and (not module_filter or module in module_filter)]
    calculations = enabled if not module_filter else []
    return {'routing': 'calculation_entries' if entries else 'legacy_modules',
            'requested_modules': [module for module in tasks if switches.get(module) == 1],
            'module_switches': {module: switches.get(module) for module in order if module in available},
            'enabled_calculations': enabled, 'calculation_tasks': calculations,
            'disabled_tasks': disabled, 'tasks': tasks,
            'module_owners': {module: owners[module] for module in tasks},
            'skipped_modules': {module: ('disabled_by_module_do' if switches.get(module) == 0 else
                                        'no_enabled_calculation_requires_module' if not owners[module]
                                        else 'not_selected_by_only')
                                for module in order if module in available and module not in tasks},
            'unsupported_tasks': [name for name in calculations if CALCULATIONS[name].unavailable_reason],
            'pending_solvers': [name for name in calculations if CALCULATIONS[name].solver is None],
            'entry_points': {name: {'do': entries[name]['do'], 'selected': name in selected,
                                   'modules': list(supported[name]),
                                   'required_modules': list(required[name]),
                                   'missing_required_modules': [m for m in required[name]
                                                                if m not in tasks or name not in owners[m]],
                                   'module_selection': {module: entries[name].get(module, 1)
                                                        for module in supported[name]},
                                   'solver_available': CALCULATIONS[name].solver is not None,
                                   'unavailable_reason': CALCULATIONS[name].unavailable_reason}
                             for name in CALCULATIONS if name in entries}}
