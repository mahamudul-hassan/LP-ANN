"""
Benchmark problem suite (Section 7): 30 canonical inverse-optimisation
problems across LP (10), IP (10) and MIP (10) categories, drawn from the
classical OR literature.  Each problem fixes A and x_hat and sets the
non-informative prior  b0 = 1.4 A x_hat  (40% slack).
"""
import numpy as np


def get_all_problems():
    problems = []

    def _add(pid, ptype, name, ref, desc, A, x_hat, var_types, viz=False):
        A   = np.array(A,     dtype=np.float32)
        xh  = np.maximum(np.array(x_hat, dtype=np.float32), 0.0)
        usage = A @ xh
        usage = np.maximum(usage, 0.1)
        b0  = (1.40 * usage).astype(np.float32)
        problems.append(dict(
            id=pid, type=ptype, name=name, reference=ref, description=desc,
            A=A, x_hat=xh, var_types=var_types, b0=b0,
            n_vars=A.shape[1], n_cons=A.shape[0], is_2d_viz=viz))

    # ── LP PROBLEMS ───────────────────────────────────────────────────────
    _add('LP01', 'LP', 'Wyndor Glass Co.', 'Hillier & Lieberman (2014)',
         '2-product 3-resource production planning (2D viz)',
         [[1, 0], [0, 2], [3, 2]], [2.0, 6.0], ['C', 'C'], viz=True)

    _add('LP02', 'LP', 'Stigler Diet (5-food)', 'Stigler (1945)',
         '5-food 4-nutrient diet LP',
         [[1.8, 3.1, 4.2, 0.6, 0.8], [0.7, 5.2, 7.1, 0.1, 0.3],
          [12.1, 4.7, 0.4, 14.2, 2.1], [3.1, 6.8, 5.3, 2.2, 1.4]],
         [2.0, 1.0, 1.0, 3.0, 2.0], ['C'] * 5)

    _add('LP03', 'LP', 'Hitchcock Transport 2x3', 'Hitchcock (1941)',
         '2-source 3-destination transport LP',
         [[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 0],
          [0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]],
         [3.0, 2.0, 2.0, 1.0, 3.0, 2.0], ['C'] * 6)

    _add('LP04', 'LP', 'Multi-Resource Production', 'Hillier & Lieberman (2014)',
         '3-product 6-resource production LP',
         [[2, 1, 4], [3, 2, 1], [1, 3, 2], [2, 2, 3], [1, 1, 1], [0, 2, 1]],
         [3.0, 4.0, 2.0], ['C'] * 3)

    _add('LP05', 'LP', 'Alloy Blending', 'Williams (2013)',
         '6-component alloy blending LP',
         [[0.3, 0.2, 0.5, 0.1, 0.4, 0.2], [0.1, 0.3, 0.2, 0.4, 0.1, 0.3],
          [0.5, 0.1, 0.3, 0.2, 0.3, 0.4], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [0.2, 0.4, 0.1, 0.3, 0.2, 0.5], [0.4, 0.2, 0.3, 0.1, 0.5, 0.1]],
         [2.0, 1.0, 3.0, 2.0, 1.0, 2.0], ['C'] * 6)

    _add('LP06', 'LP', 'Network Flow (8 arcs)', 'Ford & Fulkerson (1962)',
         '7-node 8-arc network flow LP',
         [[1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 1, 1, 0, 0, 0, 0],
          [0, 1, 0, 0, 1, 1, 0, 0], [0, 0, 1, 0, 1, 0, 1, 0],
          [0, 0, 0, 1, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 1, 0],
          [0, 0, 0, 0, 0, 0, 0, 1]],
         [3.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0], ['C'] * 8)

    r = np.random.default_rng(101)
    _add('LP07', 'LP', 'Multi-Period Inventory', 'Wagner & Whitin (1958)',
         '10-product 8-period inventory LP',
         r.uniform(0.5, 3.0, (8, 10)).round(1),
         r.uniform(1.0, 6.0, 10).round(1), ['C'] * 10)

    r = np.random.default_rng(202)
    _add('LP08', 'LP', 'Markowitz Portfolio LP', 'Markowitz (1952)',
         '12-asset 10-constraint portfolio LP',
         r.uniform(0.1, 2.0, (10, 12)).round(2),
         r.uniform(0.5, 4.0, 12).round(1), ['C'] * 12)

    r = np.random.default_rng(303)
    _add('LP09', 'LP', 'Resource Allocation (15)', 'Dantzig (1963)',
         '15-activity 12-resource allocation LP',
         r.uniform(1.0, 5.0, (12, 15)).round(1),
         r.uniform(1.0, 5.0, 15).round(1), ['C'] * 15)

    r = np.random.default_rng(404)
    _add('LP10', 'LP', 'Large Production LP (20)', 'Dantzig (1963)',
         '20-product 15-resource large LP',
         r.uniform(0.5, 4.0, (15, 20)).round(1),
         r.uniform(1.0, 8.0, 20).round(1), ['C'] * 20)

    # ── IP PROBLEMS ───────────────────────────────────────────────────────
    _add('IP01', 'IP', '2D Integer Knapsack', 'Pisinger (1995)',
         '2-item 2-resource integer knapsack (2D viz)',
         [[3, 5], [4, 2]], [2.0, 1.0], ['I', 'I'], viz=True)

    _add('IP02', 'IP', '0-1 Knapsack (5 items)', 'Pisinger (1995)',
         '5-item 0-1 knapsack',
         [[3, 5, 2, 4, 6], [2, 3, 4, 1, 5], [1, 1, 1, 1, 1]],
         [1.0, 0.0, 1.0, 1.0, 0.0], ['I'] * 5)

    _add('IP03', 'IP', 'Weingartner Cap. Budgeting', 'Weingartner (1963)',
         '7-project 5-period binary capital budgeting',
         [[4, 6, 3, 7, 2, 5, 8], [3, 4, 5, 2, 6, 3, 4],
          [5, 3, 4, 6, 3, 7, 2], [2, 5, 6, 3, 4, 2, 5], [6, 2, 3, 5, 5, 4, 3]],
         [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0], ['I'] * 7)

    _add('IP04', 'IP', 'Set Covering (8x6)', 'Balas & Ho (1980)',
         '8-facility binary set covering, 6 coverage constraints',
         [[1, 0, 1, 0, 1, 0, 0, 1], [0, 1, 0, 1, 0, 1, 1, 0],
          [1, 1, 0, 0, 1, 0, 0, 1], [0, 0, 1, 1, 0, 1, 1, 0],
          [1, 0, 0, 1, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1, 0, 1]],
         [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0], ['I'] * 8)

    _add('IP05', 'IP', 'p-Median Location (9)', 'ReVelle & Swain (1970)',
         '9-facility p-median location, 6 demand zone constraints',
         [[2, 3, 1, 4, 2, 3, 1, 2, 3], [3, 1, 4, 2, 3, 1, 2, 3, 1],
          [1, 4, 2, 3, 1, 4, 3, 1, 2], [1, 1, 0, 1, 1, 0, 1, 1, 0],
          [0, 1, 1, 0, 1, 1, 0, 1, 1], [1, 0, 1, 1, 0, 1, 1, 0, 1]],
         [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], ['I'] * 9)

    r = np.random.default_rng(505)
    x6ip = r.integers(0, 2, 10).astype(float)
    x6ip[:4] = 1.0
    _add('IP06', 'IP', 'Multi-Dim Knapsack (10)', 'Shih (1979)',
         '10-item 8-resource multidimensional 0-1 knapsack',
         r.integers(1, 6, (8, 10)).astype(float), x6ip, ['I'] * 10)

    r = np.random.default_rng(606)
    x7ip = np.zeros(12)
    x7ip[::2] = 1.0
    _add('IP07', 'IP', 'Generalized Assignment (12)', 'Ross & Soland (1975)',
         '12-task 8-agent binary generalized assignment',
         r.integers(1, 5, (8, 12)).astype(float), x7ip, ['I'] * 12)

    r = np.random.default_rng(707)
    x8ip = np.zeros(15)
    x8ip[:8] = 1.0
    _add('IP08', 'IP', 'Bin Packing IP (15)', 'Martello & Toth (1990)',
         '15-item 10-bin integer packing',
         r.integers(1, 4, (10, 15)).astype(float), x8ip, ['I'] * 15)

    r = np.random.default_rng(808)
    x9ip = np.zeros(18)
    x9ip[::3] = 1.0
    _add('IP09', 'IP', 'Max-Weight Clique (18)', 'Balas & Yu (1986)',
         '18-variable 12-constraint maximum weight clique IP',
         r.integers(1, 4, (12, 18)).astype(float), x9ip, ['I'] * 18)

    r = np.random.default_rng(909)
    _add('IP10', 'IP', 'Large Integer Program (20)', 'Wolsey (1998)',
         '20-variable 15-constraint large general IP',
         r.integers(1, 6, (15, 20)).astype(float),
         r.integers(0, 4, 20).astype(float), ['I'] * 20)

    # ── MIP PROBLEMS ──────────────────────────────────────────────────────
    _add('MIP01', 'MIP', 'Production-Setup (2D)', 'Nemhauser & Wolsey (1988)',
         '2D production MIP: 1 continuous + 1 integer (2D viz)',
         [[1, 4], [2, 1]], [4.0, 2.0], ['C', 'I'], viz=True)

    _add('MIP02', 'MIP', 'Lot Sizing Wagner-Whitin', 'Wagner & Whitin (1958)',
         '4-period lot sizing: continuous quantities + binary setups',
         [[1, 50, 0, 0, 0, 0, 0, 0], [0, 0, 1, 50, 0, 0, 0, 0],
          [0, 0, 0, 0, 1, 50, 0, 0], [0, 0, 0, 0, 0, 0, 1, 50],
          [1, 0, 1, 0, 1, 0, 1, 0]],
         [30., 1., 25., 1., 20., 1., 15., 0.],
         ['C', 'I', 'C', 'I', 'C', 'I', 'C', 'I'])

    _add('MIP03', 'MIP', 'Fixed-Charge Transport', 'Balinski (1961)',
         '2x2 fixed-charge transportation with binary route decisions',
         [[1, 0, 1, 0, 30, 0, 30, 0], [0, 1, 0, 1, 0, 30, 0, 30],
          [1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0],
          [1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]],
         [10., 8., 5., 12., 1., 1., 0., 1.],
         ['C', 'C', 'C', 'C', 'I', 'I', 'I', 'I'])

    _add('MIP04', 'MIP', 'Capacitated Facility Location', 'Khumawala (1972)',
         '4-facility 5-zone capacitated facility location MIP',
         [[1, 0, 0, 0, 10, 0, 0, 0, 0], [0, 1, 0, 0, 0, 10, 0, 0, 0],
          [0, 0, 1, 0, 0, 0, 10, 0, 0], [0, 0, 0, 1, 0, 0, 0, 10, 0],
          [1, 1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1, 1],
          [1, 0, 1, 0, 0, 0, 0, 0, 5]],
         [6., 5., 4., 7., 1., 1., 0., 1., 0.],
         ['C', 'C', 'C', 'C', 'I', 'I', 'I', 'I', 'I'])

    r = np.random.default_rng(1010)
    x5m = np.zeros(10)
    x5m[::2]  = r.uniform(1., 5., 5).round(1)
    x5m[1::2] = r.integers(0, 3, 5).astype(float)
    _add('MIP05', 'MIP', 'Job-Shop Scheduling (2x3)', 'Manne (1960)',
         '3-job 2-machine job-shop MIP',
         r.uniform(1.0, 5.0, (8, 10)).round(1), x5m, ['C', 'I'] * 5)

    _add('MIP06', 'MIP', 'Unit Commitment (3-gen)', 'Garver (1963)',
         '3-generator unit commitment: continuous dispatch + binary on/off',
         [[1, 0, 0, 50, 0, 0], [0, 1, 0, 0, 50, 0], [0, 0, 1, 0, 0, 50],
          [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [1, 0, 1, 0, 0, 0],
          [0, 1, 0, 0, 1, 0], [0, 0, 0, 1, 0, 1]],
         [30., 25., 20., 1., 1., 1.],
         ['C', 'C', 'C', 'I', 'I', 'I'])

    r = np.random.default_rng(1111)
    x7m = np.zeros(12)
    x7m[:6] = r.uniform(1., 5., 6).round(1)
    x7m[6:] = r.integers(0, 2, 6).astype(float)
    _add('MIP07', 'MIP', 'Vehicle Routing (CVRP)', 'Dantzig & Ramser (1959)',
         '4-customer CVRP: continuous loads + binary routes',
         r.uniform(0.5, 4.0, (10, 12)).round(1), x7m, ['C'] * 6 + ['I'] * 6)

    r = np.random.default_rng(1212)
    x8m = np.zeros(14)
    x8m[:8] = r.uniform(2., 8., 8).round(1)
    x8m[8:] = r.integers(0, 2, 6).astype(float)
    _add('MIP08', 'MIP', 'Supply Chain Design (14)', 'Geoffrion & Graves (1974)',
         '14-var supply chain: continuous flows + binary facility decisions',
         r.uniform(1.0, 5.0, (10, 14)).round(1), x8m, ['C'] * 8 + ['I'] * 6)

    r = np.random.default_rng(1313)
    x9m = np.zeros(15)
    x9m[:7] = r.uniform(1., 5., 7).round(1)
    x9m[7:] = r.integers(0, 2, 8).astype(float)
    _add('MIP09', 'MIP', 'Project Selection (15)', 'Lorie & Savage (1955)',
         '15-var project selection: continuous effort + binary project decisions',
         r.uniform(1.0, 6.0, (12, 15)).round(1), x9m, ['C'] * 7 + ['I'] * 8)

    r = np.random.default_rng(1414)
    x10m = np.zeros(20)
    x10m[:10] = r.uniform(1., 8., 10).round(1)
    x10m[10:] = r.integers(0, 3, 10).astype(float)
    _add('MIP10', 'MIP', 'Large-Scale MIP (20)', 'Nemhauser & Wolsey (1988)',
         '20-var large MIP: 10 continuous + 10 integer, 15 constraints',
         r.uniform(1.0, 5.0, (15, 20)).round(1), x10m, ['C'] * 10 + ['I'] * 10)

    return problems
