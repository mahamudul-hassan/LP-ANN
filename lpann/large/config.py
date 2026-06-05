"""
Global configuration constants for the large-scale (9-problem) benchmark.

Note there is no solver time limit here: HiGHS returns the exact LP optimum.
All forward solves use the LP relaxation, so no integer rounding is applied.
"""
C_MIN, C_MAX = 1.0, 200.0   # objective-coefficient box bounds
OBJ_TOL      = 0.001        # gap tolerance for declaring x_hat optimal
FEAS_TOL     = 0.01         # max allowed constraint violation
