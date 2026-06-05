"""
Global configuration constants for the small-scale (30-problem) benchmark.

These reproduce exactly the constants used in the original monolithic
`model_code.py`:  objective box [C_MIN, C_MAX], optimality / feasibility
tolerances, and the CBC solver time limit.
"""
C_MIN, C_MAX = 1.0, 200.0   # objective-coefficient box bounds
OBJ_TOL      = 0.001        # gap tolerance for declaring x_hat optimal
FEAS_TOL     = 0.01         # max allowed constraint violation
SOLVER_TL    = 8            # CBC time limit (seconds) for final solves
