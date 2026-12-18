"""Validate KMC settings without importing NumPy or any QC/MD backend."""
import json
import math
from pathlib import Path
import re
from .xtp_rates import DEFAULT_PAIR_MODEL, PAIR_MODELS

FIELDS={'do','input','manifest','couplings','reorganization','output','carriers','temperature','duration',
        'electron-duration','hole-duration','trap-sites','capture-start','capture-duration','capture-trajectories',
        'trajectories','samples','max-events','seed','fit-start','relative-tolerance','trace-trajectories',
        'site-energy-model','site-energies','pair-reorganization-model','exact-max-sites','backend','electric-field-v-m'}


def check_trap_sites(selected, ids):
    """IDs are case sensitive. Both sides of the partition must be present."""
    if not selected:
        return
    available = set(ids)
    unknown = set(selected) - available
    if unknown:
        raise ValueError('unknown KMC trap-sites: ' + ', '.join(sorted(unknown)))
    if not available.difference(selected):
        raise ValueError('kmc trap-sites must leave at least one site outside the trap set')


def check_selection(settings, ids):
    selected = settings.get('trap-sites')
    check_trap_sites(selected, ids)
    start = settings.get('capture-start')
    if start and start != 'outside' and start[5:] not in ids:
        raise ValueError(f'unknown KMC capture-start site: {start[5:]}')


def normalize(settings,base):
    s=settings
    if set(s)-FIELDS:raise ValueError('unknown KMC settings')
    def real(name,default,positive=True):
        value=float(s.get(name,default))
        if not math.isfinite(value) or (positive and value<=0):raise ValueError(f'kmc {name} must be finite and positive')
        return value
    def integer(name,default,minimum=1):
        value=s.get(name,str(default))
        if not value.isdecimal() or int(value)<minimum:raise ValueError(f'kmc {name} must be an integer >= {minimum}')
        return int(value)
    n={'temperature':real('temperature',300),'duration':real('duration',1e-9),
       'trajectories':integer('trajectories',128),'samples':integer('samples',51,5),
       'max-events':integer('max-events',1000000),'seed':integer('seed',42,0),
       'fit-start':real('fit-start',.5),'relative-tolerance':real('relative-tolerance',.25),
       'trace-trajectories':integer('trace-trajectories',3,0),'exact-max-sites':integer('exact-max-sites',512),
       'backend':s.get('backend','python').lower(),
       'carriers':[v.strip().lower() for v in s.get('carriers','hole,electron').split(',')]}
    if n['backend'] not in ('python','gpu'):raise ValueError('material KMC backend must be python or gpu')
    if 'trap-sites' in s:
        selected = [v.strip() for v in s['trap-sites'].split(',')]
        if (len(set(selected)) != len(selected)
                or not all(re.fullmatch(r'[A-Za-z0-9_-]+', v) for v in selected)):
            raise ValueError('kmc trap-sites requires unique, nonempty site IDs separated by commas')
        n['trap-sites'] = selected
    if 'capture-start' in s:
        if 'trap-sites' not in n:
            raise ValueError('kmc capture-start requires trap-sites')
        start = s['capture-start'].strip()
        if start != 'outside' and not re.fullmatch(r'site:[A-Za-z0-9_-]+', start):
            raise ValueError('kmc capture-start must be outside or site:ID')
        if start != 'outside' and start[5:] in n['trap-sites']:
            raise ValueError('kmc capture-start must be outside trap-sites')
        n['capture-start'] = start
        n['capture-trajectories'] = integer('capture-trajectories', n['trajectories'])
        if n['capture-trajectories'] > 2_000_000:
            raise ValueError('kmc capture-trajectories must not exceed 2000000')
        if 'capture-duration' in s:
            n['capture-duration'] = real('capture-duration', n['duration'])
    elif {'capture-duration', 'capture-trajectories'}.intersection(s):
        raise ValueError('kmc capture-duration and capture-trajectories require capture-start')
    field = [float(x) for x in s.get('electric-field-v-m', '0,0,0').replace(',', ' ').split()]
    if len(field) != 3 or not all(map(math.isfinite, field)):
        raise ValueError('electric-field-v-m requires three finite Cartesian components in V/m')
    n['electric-field-v-m'] = field
    if n['fit-start']>=.9:raise ValueError('kmc fit-start must be >0 and <0.9')
    if not n['carriers'] or len(set(n['carriers']))!=len(n['carriers']) or not set(n['carriers'])<={'hole','electron'}:
        raise ValueError('kmc carriers must select hole and/or electron without duplicates')
    for carrier in ('electron', 'hole'):
        key = f'{carrier}-duration'
        if key in s:
            if carrier not in n['carriers']:
                raise ValueError(f'kmc {key} requires {carrier} in carriers')
            n[key] = real(key, n['duration'])
    if n['trajectories']*n['samples']>10_000_000:raise ValueError('too many KMC observation points; reduce trajectories or samples')
    for key in ('input','manifest','couplings','reorganization','site-energies'):
        if s.get(key,'').strip():
            path=(base/Path(s[key]).expanduser()).resolve()
            if not path.is_file():raise ValueError(f'kmc {key} file not found: {path}')
            n[key]=str(path)
    if 'input' in n and any(k in n for k in ('manifest','couplings','reorganization','site-energies')):
        raise ValueError('kmc input network and manifest/couplings/reorganization sources are mutually exclusive')
    model=s.get('site-energy-model')
    if 'input' in n and model is not None:
        raise ValueError('kmc input already supplies free_energy_ev; remove site-energy-model '
                         'or assemble a network from a manifest')
    if model is not None and model not in ('uniform','four-point-adiabatic','dos'):
        raise ValueError('site-energy-model must be uniform, four-point-adiabatic or dos')
    if (model == 'dos') != ('site-energies' in n):
        raise ValueError('site-energy-model=dos requires site-energies from the matching frames')
    if model is not None:n['site-energy-model']=model
    if 'input' not in n or 'pair-reorganization-model' in s:
        model = s.get('pair-reorganization-model', DEFAULT_PAIR_MODEL)
        if model not in PAIR_MODELS:
            raise ValueError('pair-reorganization-model must be one of ' + ', '.join(PAIR_MODELS))
        n['pair-reorganization-model'] = model
    n['output']=str((base/Path(s.get('output','cube-results/charge-carrier')).expanduser()).resolve())
    if any(n['output']==n.get(key) for key in ('input','manifest','couplings','reorganization')):
        raise ValueError('KMC output must not overwrite a source file')
    return n


def preflight(settings,tasks,*,extraction='get_dimers_monomers'):
    if 'input' in settings:
        if 'trap-sites' in settings:
            data = json.loads(Path(settings['input']).read_bytes())
            try:
                ids = [str(site['id']) for site in data['sites']]
            except (KeyError, TypeError) as exc:
                raise ValueError('KMC trap-sites requires a network with site IDs') from exc
            check_selection(settings, ids)
        return
    for source,module in (('manifest',extraction),('couplings','two-mol'),('reorganization','reorganization-energy')):
        if source not in settings and module not in tasks:
            raise ValueError(f'$kmc needs {source}=existing_file or an enabled ${module} stage; no MD/QC tasks were started')
    if 'site-energy-model' not in settings:
        raise ValueError('$kmc QC assembly requires an explicit site-energy-model; no MD/QC tasks were started')
