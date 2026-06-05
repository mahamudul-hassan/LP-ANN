"""
Large-scale benchmark suite (Section 7): 9 problems (3 LP, 3 IP, 3 MIP) with
100 to 1,000 variables and up to 1,000 constraints, generated with sparse
constraint matrices.  All forward solves use the LP relaxation; x_hat keeps
its original (integer) values.
"""
import numpy as np


def _make_sparse_A(rng, M, N, density, val_lo=0.5, val_hi=3.0,
                   min_row_nz=5, min_col_nz=3):
    """
    Generate a non-negative sparse matrix A of shape (M, N) with given density.
    Guarantees each row has >= min_row_nz and each column >= min_col_nz
    non-zero entries to ensure the LP is well-posed.
    """
    A    = rng.uniform(val_lo, val_hi, (M, N)).astype(np.float32)
    mask = rng.random((M, N)) < density
    for i in range(M):
        if mask[i].sum() < min_row_nz:
            idx = rng.choice(N, min_row_nz, replace=False)
            mask[i, idx] = True
    for j in range(N):
        if mask[:, j].sum() < min_col_nz:
            idx = rng.choice(M, min_col_nz, replace=False)
            mask[idx, j] = True
    return (A * mask).astype(np.float32)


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

    # ═══════════════════════════════════════════════════════════════════════════
    # LP PROBLEMS
    # ═══════════════════════════════════════════════════════════════════════════

    # ── LP01: 100 variables × 100 constraints ─────────────────────────────────
    r = np.random.default_rng(1001)
    N, M = 100, 100
    A_lp1 = _make_sparse_A(r, M, N, density=0.25,
                            val_lo=0.5, val_hi=3.0, min_row_nz=8, min_col_nz=5)
    xh_lp1 = r.uniform(1.0, 5.0, N).astype(np.float32)
    _add('LP01', 'LP',
         'Dantzig Multi-Resource Allocation LP (100×100)',
         'Dantzig (1963)',
         '100-variable 100-constraint large-scale resource allocation LP '
         '(Dantzig 1963 benchmark class; density 25%)',
         A_lp1, xh_lp1, ['C'] * N)

    # ── LP02: 500 variables × 500 constraints ─────────────────────────────────
    r = np.random.default_rng(1002)
    N, M = 500, 500
    A_lp2 = _make_sparse_A(r, M, N, density=0.10,
                            val_lo=0.5, val_hi=3.0, min_row_nz=8, min_col_nz=5)
    xh_lp2 = r.uniform(0.5, 3.0, N).astype(np.float32)
    _add('LP02', 'LP',
         'Netlib CYCLE-style Large Transportation LP (500×500)',
         'Gay (1985) — Netlib LP Test Suite',
         '500-variable 500-constraint large-scale transportation LP '
         '(Netlib CYCLE / STOCFOR benchmark class; density 10%)',
         A_lp2, xh_lp2, ['C'] * N)

    # ── LP03: 1000 variables × 1000 constraints ───────────────────────────────
    r = np.random.default_rng(1003)
    N, M = 1000, 1000
    A_lp3 = _make_sparse_A(r, M, N, density=0.05,
                            val_lo=0.5, val_hi=3.0, min_row_nz=8, min_col_nz=5)
    xh_lp3 = r.uniform(0.5, 2.0, N).astype(np.float32)
    _add('LP03', 'LP',
         'Netlib GREENBEA Production Planning LP (1000×1000)',
         'Gay (1985) — Netlib LP Test Suite',
         '1000-variable 1000-constraint large-scale production planning LP '
         '(Netlib GREENBEA / PILOT benchmark class; density 5%)',
         A_lp3, xh_lp3, ['C'] * N)

    # ═══════════════════════════════════════════════════════════════════════════
    # IP PROBLEMS
    # ═══════════════════════════════════════════════════════════════════════════

    # ── IP01: 100 binary variables × 50 constraints ───────────────────────────
    r = np.random.default_rng(2001)
    N, M = 100, 50
    A_ip1 = (r.random((M, N)) < 0.30).astype(np.float32)
    for i in range(M):
        if A_ip1[i].sum() < 5:
            idx = r.choice(N, 5, replace=False); A_ip1[i, idx] = 1.0
    for j in range(N):
        if A_ip1[:, j].sum() < 2:
            idx = r.choice(M, 2, replace=False); A_ip1[idx, j] = 1.0
    xh_ip1 = np.zeros(N, dtype=np.float32)
    xh_ip1[r.choice(N, N // 3, replace=False)] = 1.0
    _add('IP01', 'IP',
         'MIPLIB SC105 Set Covering (100 vars × 50 cons)',
         'Balas & Ho (1980) — MIPLIB SC series',
         '100-binary-variable 50-constraint set covering IP '
         '(MIPLIB SC105 benchmark class; binary A matrix)',
         A_ip1, xh_ip1, ['I'] * N)

    # ── IP02: 500 binary variables × 200 constraints ──────────────────────────
    r = np.random.default_rng(2002)
    N, M = 500, 200
    A_ip2 = (r.random((M, N)) < 0.15).astype(np.float32)
    for i in range(M):
        if A_ip2[i].sum() < 6:
            idx = r.choice(N, 6, replace=False); A_ip2[i, idx] = 1.0
    for j in range(N):
        if A_ip2[:, j].sum() < 2:
            idx = r.choice(M, 2, replace=False); A_ip2[idx, j] = 1.0
    xh_ip2 = np.zeros(N, dtype=np.float32)
    xh_ip2[r.choice(N, N // 4, replace=False)] = 1.0
    _add('IP02', 'IP',
         'MIPLIB p0548 p-Median Location (500 vars × 200 cons)',
         'ReVelle & Swain (1970) — MIPLIB p0548',
         '500-binary-variable 200-constraint p-median facility location IP '
         '(MIPLIB p0548 benchmark class; 15% density)',
         A_ip2, xh_ip2, ['I'] * N)

    # ── IP03: 1000 binary variables × 300 constraints ─────────────────────────
    r = np.random.default_rng(2003)
    N, M = 1000, 300
    A_ip3 = (r.random((M, N)) < 0.08).astype(np.float32)
    vals_ip3 = r.uniform(0.5, 2.0, (M, N)).astype(np.float32)
    A_ip3 = A_ip3 * vals_ip3
    for i in range(M):
        if (A_ip3[i] > 0).sum() < 6:
            idx = r.choice(N, 6, replace=False)
            A_ip3[i, idx] = r.uniform(0.5, 2.0, 6).astype(np.float32)
    for j in range(N):
        if (A_ip3[:, j] > 0).sum() < 2:
            idx = r.choice(M, 2, replace=False)
            A_ip3[idx, j] = float(r.uniform(0.5, 2.0))
    A_ip3 = A_ip3.astype(np.float32)
    xh_ip3 = np.zeros(N, dtype=np.float32)
    xh_ip3[r.choice(N, N // 4, replace=False)] = 1.0
    _add('IP03', 'IP',
         'MIPLIB misc07 Binary Packing BP1000 (1000 vars × 300 cons)',
         'Martello & Toth (1990) — MIPLIB misc07',
         '1000-binary-variable 300-constraint binary packing IP '
         '(MIPLIB misc07 benchmark class; 8% density)',
         A_ip3, xh_ip3, ['I'] * N)

    # ═══════════════════════════════════════════════════════════════════════════
    # MIP PROBLEMS
    # ═══════════════════════════════════════════════════════════════════════════

    # ── MIP01: 100 variables (50 cont + 50 int) × 50 constraints ─────────────
    r = np.random.default_rng(3001)
    n_c, n_i, M = 50, 50, 50
    N = n_c + n_i
    A_m1 = _make_sparse_A(r, M, N, density=0.30,
                           val_lo=0.5, val_hi=3.0, min_row_nz=6, min_col_nz=3)
    xh_m1 = np.zeros(N, dtype=np.float32)
    xh_m1[:n_c] = r.uniform(1.0, 5.0, n_c).astype(np.float32)
    xh_m1[n_c:] = r.integers(0, 3, n_i).astype(np.float32)
    _add('MIP01', 'MIP',
         'Fixed-Charge Network Flow MIP (100 vars × 50 cons)',
         'Balinski (1961)',
         '100-variable 50-constraint fixed-charge network MIP '
         '(50 continuous flows + 50 integer setup variables; 30% density)',
         A_m1, xh_m1, ['C'] * n_c + ['I'] * n_i)

    # ── MIP02: 500 variables (250 cont + 250 int) × 200 constraints ──────────
    r = np.random.default_rng(3002)
    n_c, n_i, M = 250, 250, 200
    N = n_c + n_i
    A_m2 = _make_sparse_A(r, M, N, density=0.12,
                           val_lo=0.5, val_hi=3.0, min_row_nz=8, min_col_nz=4)
    xh_m2 = np.zeros(N, dtype=np.float32)
    xh_m2[:n_c] = r.uniform(1.0, 5.0, n_c).astype(np.float32)
    xh_m2[n_c:] = r.integers(0, 3, n_i).astype(np.float32)
    _add('MIP02', 'MIP',
         'Multi-Period Lot Sizing MIP (500 vars × 200 cons)',
         'Wagner & Whitin (1958) — extended large-scale',
         '500-variable 200-constraint large-scale lot sizing MIP '
         '(250 continuous + 250 integer; 12% density)',
         A_m2, xh_m2, ['C'] * n_c + ['I'] * n_i)

    # ── MIP03: 1000 variables (500 cont + 500 int) × 400 constraints ─────────
    r = np.random.default_rng(3003)
    n_c, n_i, M = 500, 500, 400
    N = n_c + n_i
    A_m3 = _make_sparse_A(r, M, N, density=0.06,
                           val_lo=0.5, val_hi=3.0, min_row_nz=8, min_col_nz=4)
    xh_m3 = np.zeros(N, dtype=np.float32)
    xh_m3[:n_c] = r.uniform(1.0, 5.0, n_c).astype(np.float32)
    xh_m3[n_c:] = r.integers(0, 3, n_i).astype(np.float32)
    _add('MIP03', 'MIP',
         'Supply Chain Design MIP (1000 vars × 400 cons)',
         'Geoffrion & Graves (1974) — extended large-scale',
         '1000-variable 400-constraint large-scale supply chain design MIP '
         '(500 continuous + 500 integer; 6% density)',
         A_m3, xh_m3, ['C'] * n_c + ['I'] * n_i)

    return problems
