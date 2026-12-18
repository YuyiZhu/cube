"""Analytical periodic graphs, parameter integrity and charge workflow wiring."""
from contextlib import redirect_stdout
import copy
import csv
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cube.workflow.control import load_input
from cube.transport.config import normalize

HAS_NUMPY=importlib.util.find_spec('numpy') is not None
ROOT=Path(__file__).resolve().parents[1]


class CarrierControlTests(unittest.TestCase):
    def test_requested_parent_syntax_and_early_missing_data_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);path=p/'input'
            path.write_text('$charge-carrier\ndo=0\nget_dimers_monomers=1\none-mol=1\ntwo-mol=1\nreorganization-energy=1\nkmc=1\n$end\n')
            self.assertEqual(load_input(path).plan()['tasks'],[])
            path.write_text(path.read_text().replace('do=0','do=1'))
            with self.assertRaisesRegex(ValueError,'settings are missing'):load_input(path).execution_plan()
            path.write_text('$charge-carrier\ndo=1\nkmc=1\n$end\n$kmc\n$end\n')
            with self.assertRaisesRegex(ValueError,'needs manifest'):load_input(path).execution_plan()

    def test_closed_kmc_ignores_unused_paths_and_strict_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);path=p/'input'
            path.write_text('$charge-carrier\ndo=0\nkmc=0\n$end\n$kmc\ndo=0\ninput=missing.json\nbackend=unused\n$end\n')
            self.assertEqual(load_input(path).plan()['tasks'],[])
            for settings in ({'samples':'4'},{'duration':'nan'},{'fit-start':'1'}, {'backend':'unavailable'},{'seed':'-1'},
                             {'electron-duration':'0'}, {'hole-duration':'inf'}, {'carriers':'hole','electron-duration':'1e-9'}):
                with self.assertRaises(ValueError):normalize(settings,p)


@unittest.skipUnless(HAS_NUMPY,'install transport extra for KMC physics tests')
class CarrierPhysicsTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np
        self.data=json.loads((ROOT/'examples/charge-carrier/chain.json').read_text())

    def test_periodic_self_image_diffusion_matches_analytic_and_marcus(self):
        from cube.transport.network import build_rates,exact_diffusion
        from cube.rates import marcus
        ids,edges,rows,pi,rank=build_rates(self.data,'hole',300.)
        reference=exact_diffusion(len(ids),edges,pi)
        expected=marcus(.01,.3,0.,300.)*1e-18
        self.np.testing.assert_allclose(reference['diffusion_tensor_m2_s'],self.np.diag([expected,0,0]),rtol=1e-13,atol=1e-30)
        self.assertEqual(rank,1)
        self.np.testing.assert_allclose(edges[0].displacement,[1e-9,0,0],atol=1e-25)
        self.np.testing.assert_array_equal(edges[1].displacement,[-1e-9,0,0])

    def dimer(self,periodic=False):
        data=copy.deepcopy(self.data)
        data['sites'].append({'id':'B','position_angstrom':[5,0,0],'free_energy_ev':{'hole':.02,'electron':-.01}})
        pair=data['pairs'][0];pair.update(id='AB',target='B',image=[0,0,0])
        if periodic:
            other=copy.deepcopy(pair);other.update(id='AB_img_minus_a',image=[-1,0,0]);data['pairs'].append(other)
        return data

    def test_disordered_closed_dimer_has_detailed_balance_and_zero_diffusion(self):
        from cube.transport.network import build_rates,exact_diffusion
        from cube.rates import KB
        ids,edges,rows,pi,rank=build_rates(self.dimer(),'hole',300.)
        self.assertAlmostEqual(edges[0].rate/edges[1].rate,math.exp(-.02/(KB*300)),places=13)
        self.assertAlmostEqual(pi[1]/pi[0],math.exp(-.02/(KB*300)),places=13)
        reference=exact_diffusion(2,edges,pi)
        self.np.testing.assert_allclose(reference['diffusion_tensor_m2_s'],0,atol=1e-34)
        self.assertEqual(rank,0)

    def test_bounded_network_separates_transient_slope_from_transport(self):
        from cube.transport.simulation import analyze
        grid = self.np.linspace(0., 1., 5)
        positions = self.np.zeros((4, 5, 3))
        positions[:2, 3:, 0] = 1e-9
        result = analyze(grid, positions, 300., .5, .25, rank=0)
        self.np.testing.assert_array_equal(result['diffusion_tensor_m2_s'], self.np.zeros((3, 3)))
        self.np.testing.assert_array_equal(result['einstein_mobility_tensor_cm2_Vs'], self.np.zeros((3, 3)))
        self.assertGreater(result['finite_window_fit']['diffusion_tensor_m2_s'][0][0], 0.)

    def test_parallel_periodic_channels_and_triclinic_vectors_are_preserved(self):
        from cube.transport.network import build_rates
        data=self.dimer(periodic=True)
        data['lattice_angstrom']=[[10,2,0],[0,10,1],[0,0,10]]
        ids,edges,_,_,rank=build_rates(data,'hole',300.)
        self.assertEqual(len(edges),4);self.assertEqual(rank,1)
        self.np.testing.assert_allclose(edges[2].displacement,[-5e-10,-2e-10,0],atol=1e-25)

    def test_missing_parameters_duplicates_and_disconnection_are_rejected(self):
        from cube.transport.network import build_rates
        cases=[]
        data=copy.deepcopy(self.data);del data['pairs'][0]['coupling_ev']['hole'];cases.append(data)
        data=copy.deepcopy(self.data);p=copy.deepcopy(data['pairs'][0]);p['id']='reverse';p['image']=[-1,0,0];data['pairs'].append(p);cases.append(data)
        data=self.dimer();data['pairs'][0]['coupling_ev']['hole']=0.;cases.append(data)
        data=copy.deepcopy(self.data);data['pairs'][0]['reorganization_ev']['hole']=-1;cases.append(data)
        for data in cases:
            with self.assertRaises(ValueError):build_rates(data,'hole',300.)

    def test_directional_periodic_cycle_matches_independent_finite_field_drift(self):
        from cube.transport.network import prepare_rates
        from cube.transport.xtp_rates import XTP_KB_EV_K, XTP_HBAR_EV_S
        np = self.np
        data = self.dimer()
        data['sites'].append({'id':'C', 'position_angstrom':[3,4,0], 'free_energy_ev':{'hole':-.03,'electron':.04}})
        base = data['pairs'][0]
        for identity, a, b, image, forward, reverse in (
                ('AB', 'A','B',[0,0,0],.20,.45), ('BC','B','C',[0,0,0],.30,.25),
                ('CA','C','A',[1,1,0],.36,.32)):
            pair = base if identity == 'AB' else copy.deepcopy(base)
            pair.update(id=identity, source=a, target=b, image=image)
            pair['reorganization_ev'] = {c:{'forward':forward,'reverse':reverse} for c in ('hole','electron')}
            if pair is not base:
                data['pairs'].append(pair)
        kt = XTP_KB_EV_K * 300
        for carrier, charge in [('hole',1), ('electron',-1)]:
            _, edges, rows, pi, rank, mobility, reference = prepare_rates(data, carrier, 300., exact_max_sites=1)
            self.assertEqual(rank, 1)
            self.assertIsNone(reference)
            def field_drift(field):
                generator = np.zeros((3, 3))
                local = np.zeros((3, 3))
                for e, row in zip(edges, rows, strict=True):
                    d = np.array(e.displacement)
                    lam = row['reorganization_ev']
                    delta = row['delta_g_ev'] - charge*(field @ d)
                    rate = (2*math.pi/XTP_HBAR_EV_S * row['coupling_ev']**2
                            / math.sqrt(4*math.pi*lam*kt) * math.exp(-(lam+delta)**2/(4*lam*kt)))
                    generator[e.source, e.target] += rate
                    generator[e.source, e.source] -= rate
                    local[e.source] += rate*d
                system = generator.T.copy()
                system[-1] = 1.
                prob = np.linalg.solve(system, [0,0,1])
                return prob, prob @ local
            prob, baseline = field_drift(np.zeros(3))
            np.testing.assert_allclose(pi, prob, rtol=1e-12)
            self.assertGreater(np.linalg.norm(baseline), .01)
            np.testing.assert_allclose(mobility['zero_field_drift_m_s'], baseline, atol=1e-12)
            for field_step in (1000., 500.):
                derivative = np.array([(field_drift(axis)[1] - field_drift(-axis)[1]) / (2*field_step)
                                       for axis in field_step*np.eye(3)]).T
                np.testing.assert_allclose(mobility['tensor_cm2_Vs'], 1e4*charge*derivative, rtol=1e-8, atol=1e-11)

    def test_stationary_response_with_rarely_visited_jump_state(self):
        from cube.models import Edge
        from cube.transport.response import stationary_response

        # Symmetric rates give uniform time occupancy even though the fifth
        # site's jump flux is more than twelve orders of magnitude smaller.
        rates = self.np.array([
            [0, 1, 1e-4, 1e-2, 1e-13],
            [1, 0, 1e-13, 1e-3, 1e-14],
            [1e-4, 1e-13, 0, 1, 1e-14],
            [1e-2, 1e-3, 1, 0, 1e-13],
            [1e-13, 1e-14, 1e-14, 1e-13, 0],
        ])
        edges = [Edge(i, j, rates[i, j], (0., 0., 0.))
                 for i, j in zip(*rates.nonzero())]
        pi, _, _ = stationary_response(5, edges, [], .025, rank=0)
        self.np.testing.assert_allclose(pi, .2, rtol=1e-9)

    def test_directional_symmetric_limit_and_bounded_dimer(self):
        from cube.transport.network import prepare_rates
        from cube.transport.xtp_rates import XTP_KB_EV_K
        for data in (self.data, self.dimer()):
            data['pairs'][0]['reorganization_ev']['hole'] = {'forward':.30,'reverse':.30}
            _, _, _, _, rank, mobility, reference = prepare_rates(data, 'hole', 300.)
            einstein = self.np.array(reference['diffusion_tensor_m2_s'])*1e4/(300*XTP_KB_EV_K)
            self.np.testing.assert_allclose(mobility['tensor_cm2_Vs'], einstein, atol=1e-20)
            if data is not self.data:
                self.assertEqual(rank, 0)
                self.np.testing.assert_array_equal(mobility['tensor_cm2_Vs'], self.np.zeros((3,3)))

    def test_piecewise_constant_observations_do_not_interpolate_future_hops(self):
        from cube.models import Edge
        from cube.transport.simulation import simulate
        class Fixed:
            def __init__(self,values):self.values=iter(values)
            def uniform(self):return next(self.values)
        settings=normalize({'trajectories':'1','duration':'1','samples':'5','max-events':'20','trace-trajectories':'1'},ROOT)
        with patch('cube.transport.simulation.IndependentRNG',side_effect=[Fixed([.5]),Fixed([math.exp(-.3),.2,math.exp(-2.)])]),redirect_stdout(io.StringIO()):
            grid,positions,traces,counts,capped=simulate(1,[Edge(0,0,1.,(1.,0,0))],[1.],settings,'hole')
        self.np.testing.assert_array_equal(positions[0,:,0],[0,0,1,1,1])
        self.assertEqual(counts,[1]);self.assertEqual(capped,[])

    def test_sparse_outgoing_adapter_preserves_generic_engine_trajectory(self):
        from cube import Engine,Graph
        from cube.transport.network import build_rates
        from cube.transport.simulation import OutgoingGraph,IndependentRNG
        ids,edges,_,_,_=build_rates(self.dimer(periodic=True),'hole',300.)
        adjacency=[[] for _ in ids]
        for i,e in enumerate(edges):adjacency[e.source].append((i,e))
        sparse=OutgoingGraph(adjacency,0);dense=Graph(len(ids),edges)
        a=Engine(sparse,rng=IndependentRNG(2345));b=Engine(dense,rng=IndependentRNG(2345))
        for _ in range(300):
            source=sparse.site
            x,y=a.step(),b.step()
            self.assertEqual(adjacency[source][x.event][0],y.event)
            self.assertEqual(x.state,y.state);self.assertEqual(x.position,y.position);self.assertEqual(x.time,y.time)

    def test_ensemble_diffusion_agrees_with_analytic_within_uncertainty(self):
        from cube.transport.network import build_rates,exact_diffusion
        from cube.transport.simulation import simulate,analyze
        ids,edges,_,pi,rank=build_rates(self.data,'hole',300.)
        settings=normalize({'trajectories':'512','duration':'2e-10','samples':'31','seed':'37821','trace-trajectories':'0'},ROOT)
        with redirect_stdout(io.StringIO()):grid,positions,_,_,capped=simulate(len(ids),edges,pi,settings,'hole')
        self.assertEqual(capped,[])
        result=analyze(grid,positions,300.,.5,.5,rank)
        actual=result['diffusion_tensor_m2_s'][0][0];sem=result['diffusion_tensor_sem_m2_s'][0][0]
        exact=exact_diffusion(1,edges,pi)['diffusion_tensor_m2_s'][0][0]
        self.assertLess(abs(actual-exact),4*sem)
        self.assertGreater(sem,0)


@unittest.skipUnless(HAS_NUMPY,'install transport extra for task integration tests')
class CarrierWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        (self.root/'network.json').write_text((ROOT/'examples/charge-carrier/chain.json').read_text())
        self.path=self.root/'input'

    def control(self,parent=True,standalone=False,cap=1000000):
        self.path.write_text('$charge-carrier\ndo='+str(int(parent))+'\nget_dimers_monomers=0\none-mol=0\ntwo-mol=0\nreorganization-energy=0\nkmc=1\n$end\n'
            +'$kmc\n'+('do=1\n' if standalone else '')+'input=network.json\noutput=result\ncarriers=hole\ntrajectories=32\nduration=1e-10\nsamples=11\nrelative-tolerance=10\nmax-events='+str(cap)+'\n$end\n')
        return load_input(self.path)

    def test_parent_and_standalone_kmc_use_same_task_and_audited_resume(self):
        from cube.workflow.runner import run_workflow
        control=self.control(parent=True,standalone=True)
        self.assertEqual(control.plan()['tasks'],['kmc'])
        self.assertEqual(control.plan()['module_owners']['kmc'],['charge-carrier','standalone'])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run_workflow(control),0)
            self.assertEqual(run_workflow(control,resume=True),0)
        report=json.loads((self.root/'cube-results/workflow.json').read_text())
        self.assertEqual(report['calculations']['charge-carrier']['status'],'completed')
        self.assertTrue(report['tasks']['kmc']['outputs']['network']['reused'])
        record = json.loads((self.root/'result/result.json').read_text())
        self.assertEqual(record['carriers']['hole']['xtp_rate_comparison']['reason'], 'no_site_four_point_terms')
        self.assertFalse((self.root/'result/hole_xtp_rates.csv').exists())
        (self.root/'result/hole.kmc').write_text('tampered')
        with self.assertRaisesRegex(ValueError,'missing/changed'):run_workflow(control,resume=True)

    def test_carrier_durations_reach_observation_grids_and_report(self):
        import numpy as np
        from cube.workflow.runner import run_workflow
        self.control()
        self.path.write_text(self.path.read_text().replace(
            'carriers=hole', 'carriers=electron,hole\nelectron-duration=3e-10'))
        with redirect_stdout(io.StringIO()):
            run_workflow(load_input(self.path))
        result=json.loads((self.root/'result/result.json').read_text())
        for carrier, duration in [('electron',3e-10), ('hole',1e-10)]:
            self.assertEqual(result['carriers'][carrier]['duration_s'],duration)
            with np.load(self.root/'result'/f'{carrier}_samples.npz') as samples:
                self.assertEqual(samples['time_s'][-1],duration)

    def test_standalone_without_active_parent_and_event_cap_partial(self):
        from cube.workflow.runner import run_workflow
        control=self.control(parent=False,standalone=True,cap=1)
        with redirect_stdout(io.StringIO()):self.assertEqual(run_workflow(control),2)
        report=json.loads((self.root/'cube-results/workflow.json').read_text())
        self.assertEqual(report['calculations']['charge-carrier']['status'],'disabled')
        result=json.loads((self.root/'result/result.json').read_text())
        self.assertEqual(result['carriers']['hole']['estimate']['reason'],'event_cap_reached')
        self.assertNotIn('diffusion_tensor_m2_s',result['carriers']['hole']['estimate'])

    def test_output_directory_cannot_overwrite_network_input(self):
        from cube.workflow.runner import run_workflow
        self.control()
        original=(self.root/'network.json').read_bytes()
        self.path.write_text(self.path.read_text().replace('output=result','output=.'))
        with self.assertRaisesRegex(ValueError,'overwrite a source file'):
            run_workflow(load_input(self.path))
        self.assertEqual((self.root/'network.json').read_bytes(),original)

    def test_independent_kmc_does_not_complete_a_parent_that_deselected_it(self):
        from cube.workflow.runner import run_workflow
        self.control(parent=True,standalone=True,cap=1)
        self.path.write_text(self.path.read_text().replace('kmc=1','kmc=0'))
        with redirect_stdout(io.StringIO()):self.assertEqual(run_workflow(load_input(self.path)),2)
        report=json.loads((self.root/'cube-results/workflow.json').read_text())
        self.assertEqual(report['calculations']['charge-carrier']['status'],'prepared')
        self.assertEqual(report['tasks']['kmc']['status'],'partial')

    def test_qc_assembly_uses_material_origins_and_checks_pair_reorganization(self):
        from cube.transport.assembly import assemble
        manifest={'schema':'cube-dimers-1','coordinate_unit':'Angstrom','lattice_angstrom':[[10,0,0],[0,10,0],[0,0,10]],
            'monomers':[{'id':str(i),'coordinates_angstrom':[[0,0,0]],'transport_position_angstrom':[5*(i-1),0,0]} for i in (1,2)],
            'dimers':[{'id':'1_2','mol_i':'1','mol_j':'2','image':[0,0,0]}]}
        (self.root/'manifest.json').write_text(json.dumps(manifest))
        (self.root/'couplings.csv').write_text('dimer,mol_i,mol_j,VH_meV\n1_2,1,2,10\n')
        paths={}
        for i in (1,2):
            data={'schema':'cube-reorganization-1','status':'completed','results':{'hole':{
                'relaxation_ev':{'charged_relaxation':.18,'neutral_relaxation':.12},
                'energies_hartree':{'Eq_Rq':-9.,'E0_R0':-10.}}}}
            path=self.root/f'reorg{i}.json';path.write_text(json.dumps(data));paths[str(i)]=str(path)
        settings={'carriers':['hole'],'site-energy-model':'uniform','pair-reorganization-model':'four-point-equivalent'};sources={}
        data=assemble(self.root/'manifest.json',self.root/'couplings.csv',paths,settings,sources)
        self.assertEqual(data['sites'][1]['position_angstrom'],[5,0,0])
        self.assertAlmostEqual(data['pairs'][0]['coupling_ev']['hole'],.01)
        self.assertAlmostEqual(data['pairs'][0]['reorganization_ev']['hole'],.3)
        # Exercise the public control path with all expensive preparation stages
        # disabled and existing quantum outputs, rather than a prebuilt network.
        manifest['dimers'].append({'id':'1_2_img_m1','mol_i':'1','mol_j':'2','image':[-1,0,0]})
        (self.root/'manifest.json').write_text(json.dumps(manifest))
        with (self.root/'couplings.csv').open('a') as f:f.write('1_2_img_m1,1,2,10\n')
        (self.root/'reorg-index.json').write_text(json.dumps(paths))
        self.path.write_text('$charge-carrier\ndo=1\nget_dimers_monomers=0\none-mol=0\ntwo-mol=0\nreorganization-energy=0\nkmc=1\n$end\n'
            '$kmc\nmanifest=manifest.json\ncouplings=couplings.csv\nreorganization=reorg-index.json\nsite-energy-model=uniform\ncarriers=hole\n'
            'output=assembled\ntrajectories=32\nduration=1e-10\nsamples=11\nrelative-tolerance=10\n$end\n')
        from cube.workflow.runner import run_workflow
        with redirect_stdout(io.StringIO()):self.assertEqual(run_workflow(load_input(self.path)),0)
        assembled=json.loads((self.root/'assembled/network.json').read_text())
        self.assertEqual(assembled['sites'][1]['position_angstrom'],[5,0,0])
        self.assertEqual(len(assembled['pairs']),2)
        path=self.root/'reorg2.json';bad=json.loads(path.read_text());bad['results']['hole']['relaxation_ev']['charged_relaxation']=.3;path.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError,'inequivalent'):assemble(self.root/'manifest.json',self.root/'couplings.csv',paths,settings,{})
        from cube.transport.network import build_rates
        from cube.rates import KB
        manifest.update(frame=7,time_ps=23.)
        site_csv = self.root/'sites.csv'
        site_csv.write_text('frame,time_ps,mol,IE_site_eV,EA_site_eV\n7,23,2,6.1,3.1\n7,23,1,6,3\n')
        for carrier, sign in (('hole',1), ('electron',-1)):
            for i in (1,2):
                p = Path(paths[str(i)])
                existing = json.loads(p.read_text())
                existing['results']['electron'] = existing['results']['hole']
                p.write_text(json.dumps(existing))
            (self.root/'both.csv').write_text('dimer,mol_i,mol_j,VH_meV,VL_meV\n1_2,1,2,10,10\n1_2_img_m1,1,2,10,10\n')
            options = {'carriers':[carrier], 'site-energy-model':'dos','site-energies':str(site_csv),
                       'pair-reorganization-model':'four-point-mean'}
            data = assemble(self.root/'manifest.json',self.root/'both.csv',paths,options,{},manifest=manifest)
            _,_,rows,_,_ = build_rates(data,carrier,300.)
            self.assertAlmostEqual(rows[0]['delta_g_ev'], sign*.1)
            self.assertAlmostEqual(rows[1]['delta_g_ev'], -sign*.1)
            self.assertAlmostEqual(rows[0]['rate_s_1']/rows[1]['rate_s_1'], math.exp(-sign*.1/(KB*300)))
            self.assertAlmostEqual(rows[0]['reorganization_ev'],.36)
        site_csv.write_text('frame,time_ps,mol,EA_site_eV\n7,23,1,3.1\n')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            assemble(self.root/'manifest.json',self.root/'both.csv',paths,options,{},manifest=manifest)

    def test_four_points_to_directional_xtp_rates_via_control(self):
        from cube.transport.assembly import HARTREE_EV
        from cube.workflow.runner import run_workflow
        sites = [{'id': key, 'transport_position_angstrom': [i*5, 0, 0]}
                 for i, key in enumerate(('A', 'B'))]
        manifest = {'schema': 'cube-dimers-1', 'coordinate_unit': 'Angstrom',
                    'lattice_angstrom': [[10,0,0],[0,10,0],[0,0,10]], 'monomers': sites,
                    'dimers': [{'id':'AB', 'mol_i':'A', 'mol_j':'B', 'image':[0,0,0]},
                               {'id':'BA_img', 'mol_i':'B', 'mol_j':'A', 'image':[1,0,0]}]}
        (self.root/'manifest.json').write_text(json.dumps(manifest))
        (self.root/'pairs.csv').write_text('dimer,mol_i,mol_j,VL_meV\nAB,A,B,10\nBA_img,B,A,10\n')
        for key, neutral, charged, site in [('A', .08, .22, 0.), ('B', .13, .17, .05)]:
            row = {'relaxation_ev': {'neutral_relaxation':neutral, 'charged_relaxation':charged},
                   'energies_hartree': {'Eq_Rq': site/HARTREE_EV, 'E0_R0':0.}}
            (self.root/f'{key}.json').write_text(json.dumps({'schema':'cube-reorganization-1',
                             'status':'completed', 'results':{'electron':row}}))
        (self.root/'index.json').write_text(json.dumps({'A':'A.json', 'B':'B.json'}))
        self.path.write_text('$kmc\ndo=1\nmanifest=manifest.json\ncouplings=pairs.csv\n'
                             'reorganization=index.json\nsite-energy-model=four-point-adiabatic\n'
                             'carriers=electron\noutput=out\ntrajectories=32\nsamples=11\n'
                             'duration=1e-10\nrelative-tolerance=100\n$end\n')
        with redirect_stdout(io.StringIO()):
            run_workflow(load_input(self.path))
        output = self.root/'out'
        record = json.loads((output/'result.json').read_text())
        name = 'electron_xtp_rates.csv'
        self.assertIn(name, record['output_sha256'])
        carrier = record['carriers']['electron']
        self.assertTrue(carrier['xtp_rate_comparison']['used_for_trajectories'])
        self.assertNotIn('einstein_mobility_tensor_cm2_Vs', carrier['estimate'])
        self.assertNotIn('einstein_mobility_tensor_cm2_Vs', carrier['exact_reference'])
        self.assertEqual(carrier['mobility']['method'], 'stationary_drift_field_derivative')
        with (output/name).open() as stream:
            ab, ba, image_ba, image_ab = list(csv.DictReader(stream))
        # Independently computed by tests/reference/xtp_carrier_rates.cc using XTP 92d06d7a.
        for row, ref, lam in [(ab,103052501523.57903,.25), (ba,235491668742.87726,.35)]:
            self.assertTrue(math.isclose(float(row['xtp_rate_s_1']), ref, rel_tol=2e-13))
            self.assertAlmostEqual(float(row['xtp_inner_lambda_ev']), lam)
            self.assertAlmostEqual(float(row['kmc_lambda_ev']), lam)
            self.assertEqual(row['kmc_rate_s_1'], row['xtp_rate_s_1'])
            self.assertEqual(row['xtp_status'], 'ok')
        self.assertEqual(image_ba['xtp_rate_s_1'], ba['xtp_rate_s_1'])
        self.assertEqual(image_ab['xtp_rate_s_1'], ab['xtp_rate_s_1'])
        self.assertEqual(image_ba['image_a'], '1')
        self.assertEqual(image_ab['image_a'], '-1')
        p_a, p_b = carrier['stationary_probabilities']
        self.assertAlmostEqual(p_b / p_a, float(ab['kmc_rate_s_1'])/float(ba['kmc_rate_s_1']), places=13)
        rates = json.loads((output/'electron_rates.json').read_text())
        self.assertEqual(rates[0]['rate_s_1'], float(ab['kmc_rate_s_1']))
        channel = (output/'electron.kmc').read_text().splitlines()[2].split()
        self.assertEqual(float(channel[2]), float(ab['xtp_rate_s_1']))
        (output/name).write_text('incomplete comparison\n')
        with self.assertRaisesRegex(ValueError, 'missing/changed'):
            run_workflow(load_input(self.path), resume=True)

        # An older averaged archive with the original site terms can be upgraded.
        data = json.loads((output/'network.json').read_text())
        for pair in data['pairs']:
            pair['reorganization_ev']['electron'] = .30
        data['provenance']['pair_reorganization_model'] = 'four-point-mean'
        (self.root/'archived.json').write_text(json.dumps(data))
        self.path.write_text('$kmc\ndo=1\ncarriers=electron\ninput=archived.json\noutput=restored\n'
                             'duration=1e-11\ntrajectories=8\nsamples=5\n$end\n')
        with redirect_stdout(io.StringIO()):
            run_workflow(load_input(self.path))
        self.assertEqual(rates, json.loads((self.root/'restored/electron_rates.json').read_text()))
        del data['provenance']['site_four_point_relaxation_ev']
        (self.root/'archived.json').write_text(json.dumps(data))
        self.path.write_text(self.path.read_text().replace('$end','pair-reorganization-model=four-point-directional\n$end'))
        with self.assertRaisesRegex(ValueError, 'needs both lambdas'):
            run_workflow(load_input(self.path))


if __name__=='__main__':unittest.main()
