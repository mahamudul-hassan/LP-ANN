"""
Forward LP oracle (Section 1) for the large-scale benchmark, using HiGHS
(highspy) via a single bulk passModel call with a sparse CSR matrix.

All variables are treated as continuous (LP relaxation) for tractability on
instances with up to 1,000 variables / constraints; `var_types` is accepted
for interface compatibility but ignored.  Also provides the gap / optimality
metric helpers.
"""
import numpy as np
import scipy.sparse as sp
import highspy

from .config import C_MIN, C_MAX, OBJ_TOL, FEAS_TOL

_HIGHS_OPTIMAL = highspy.HighsModelStatus.kOptimal


def solve_mip(c: np.ndarray,
              A: np.ndarray,
              b: np.ndarray,
              var_types) -> np.ndarray | None:
    """
    Solve:  max  c^T x
            s.t. A x  <= b
                 x    >= 0

    All variables are treated as Continuous (LP relaxation) regardless of
    var_types.  var_types is accepted for interface compatibility but ignored.

    Uses HiGHS (highspy.HighsLp) for maximum speed:
      • The entire LP is passed in a single bulk call via passModel().
      • scipy.sparse.csr_matrix builds the row-wise sparse representation.
      • No Python-level variable/constraint objects are created.
      • No time limit — HiGHS returns the exact LP optimum.

    Returns
    -------
    np.ndarray of shape (n,) with the primal solution, or None if not optimal.
    """
    N = len(c)
    M = len(b)

    # ── Build CSR representation of A (row-wise, as HiGHS expects) ────────────
    # scipy.csr_matrix is fast and avoids any Python-level loops.
    A_csr = sp.csr_matrix(A.astype(np.float64))

    # ── Populate HighsLp object ────────────────────────────────────────────────
    # We negate the objective because HiGHS minimises by default;
    # maximise c^T x  ≡  minimise  -c^T x.
    lp = highspy.HighsLp()
    lp.num_col_   = N
    lp.num_row_   = M
    lp.col_cost_  = (-np.asarray(c, dtype=np.float64))   # negated for max
    lp.col_lower_ = np.zeros(N, dtype=np.float64)
    lp.col_upper_ = np.full(N, highspy.kHighsInf, dtype=np.float64)
    lp.row_lower_ = np.full(M, -highspy.kHighsInf, dtype=np.float64)
    lp.row_upper_ = np.asarray(b, dtype=np.float64)

    lp.a_matrix_.format_  = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.num_col_ = N
    lp.a_matrix_.num_row_ = M
    lp.a_matrix_.start_   = A_csr.indptr.astype(np.int32)
    lp.a_matrix_.index_   = A_csr.indices.astype(np.int32)
    lp.a_matrix_.value_   = A_csr.data.astype(np.float64)

    # ── Solve ─────────────────────────────────────────────────────────────────
    h = highspy.Highs()
    h.silent()                          # suppress all console output
    h.passModel(lp)
    h.run()

    if h.getModelStatus() == _HIGHS_OPTIMAL:
        sol = np.array(h.allVariableValues(), dtype=np.float32)
        return sol

    return None


def _eval_obj(c, x, var_types):
    """Direct LP objective: c^T x.  No integer rounding (LP relaxation)."""
    return float(c @ x)


def compute_gap(c, x_hat, x_opt, var_types):
    if x_opt is None:
        return float('inf')
    return abs(float(c @ x_hat) - float(c @ x_opt))


def compute_gap_pct(c, x_hat, x_opt, var_types):
    gap   = compute_gap(c, x_hat, x_opt, var_types)
    obj_h = abs(float(c @ x_hat))
    return 100.0 * gap / max(obj_h, 1.0)


def is_optimal(x_hat, x_opt, c, A, b, var_types,
               obj_tol=OBJ_TOL, feas_tol=FEAS_TOL):
    if x_opt is None:
        return False
    fv  = float(np.maximum(A @ x_hat - b, 0).max())
    gap = compute_gap(c, x_hat, x_opt, var_types)
    return fv <= feas_tol and gap <= obj_tol
