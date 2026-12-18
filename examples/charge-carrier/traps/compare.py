"""Compare matched zero-field electron calculations for the side-trap example."""
import argparse
import hashlib
import json
from pathlib import Path


DEFAULT = Path(__file__).resolve().parents[3] / 'build/charge-carrier/traps'


def read(directory):
    result = json.loads((directory / 'result.json').read_text())
    checksum = result.pop('result_sha256', None)
    if checksum != hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest():
        raise ValueError(f'{directory}: result checksum mismatch')
    settings = result['input']['settings']
    if (result['schema'] != 'cube-charge-transport-1' or result['status'] != 'completed'
            or 'electron' not in result['carriers'] or any(settings['electric-field-v-m'])):
        raise ValueError(f'{directory}: need a completed zero-field electron calculation')
    carrier = result['carriers']['electron']
    for estimate in ('exact_reference', 'estimate'):
        if 'einstein_mobility_tensor_cm2_Vs' not in carrier[estimate]:
            raise ValueError(f'{directory}: need both exact and sampled Einstein mobilities')
    return result['input']['network'], settings['temperature'], carrier


def backbone(network, excluded):
    sites = {str(s['id']): (s['position_angstrom'], s['free_energy_ev']['electron'])
             for s in network['sites'] if str(s['id']) not in excluded}
    edges = {(str(e['source']), str(e['target']), tuple(e['image'])):
             (e['coupling_ev']['electron'], e['reorganization_ev']['electron'])
             for e in network['pairs'] if str(e['source']) in sites and str(e['target']) in sites}
    return network['lattice_angstrom'], sites, edges


def compare(host, explicit):
    bare, temperature, first = read(host)
    network, other_temperature, second = read(explicit)
    stats = second['trap_statistics']
    if (temperature != other_temperature
            or backbone(bare, set()) != backbone(network, set(stats['site_ids']))):
        raise ValueError('temperature, lattice or host electron network differs between the two runs')
    print(f'Electron transport at {temperature:g} K, zero field')
    print('mu_xx [cm^2/(V s)]          host     with traps    ratio')
    for key in ('exact_reference', 'estimate'):
        a, b = [run[key]['einstein_mobility_tensor_cm2_Vs'][0][0] for run in (first, second)]
        if a <= 0:
            raise ValueError('host x mobility must be positive for this comparison')
        print(f'{key:20} {a:12.7g} {b:12.7g} {b/a:9.4%}')
    print('Trap sites:', ', '.join(stats['site_ids']))
    for key in ('stationary', 'sampled'):
        print(f"{key} occupation: {stats[key]['trapped_fraction']:.4%}")
    duration = stats['stationary']['mean_trapped_sojourn_s']
    if duration is not None:
        print(f'Mean trap visit (stationary): {duration * 1e12:.5g} ps')
    sampled = stats['sampled']
    print(f"Captures: {sampled['captures']}, releases: {sampled['releases']}, {stats['exchange_sampling']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host', type=Path, nargs='?', default=DEFAULT / 'host')
    parser.add_argument('explicit', type=Path, nargs='?', default=DEFAULT / 'explicit')
    args = parser.parse_args()
    try:
        compare(args.host, args.explicit)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(f'cannot compare the two results ({exc})')
