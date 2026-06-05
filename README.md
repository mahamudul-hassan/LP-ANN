# LP-ANN: Linear-Programming Integrated Alternating Neural Network for Inverse Optimization

Reference implementation and reproducibility code for the paper:

> **A Linear-Programming Integrated Alternating Neural Network Framework for
> Solving Inverse Optimization of Integer Programming and Generalizing to Linear
> and Mixed-Integer Programming.**
> Mahamudul Hassan Siddique, Minhaz Ahmed Likhon, Ahsan Akhtar Hasin, Iqbal Hossain Maruf.

LP-ANN simultaneously recovers both the objective coefficients **c\*** and the
constraint right-hand sides **b\*** from a single observed target solution
**x̂**, so that x̂ becomes optimal for the recovered forward LP / IP / MIP. Two
compact neural networks — an `ObjectiveNet` *f_θ(x̂)* and a feasibility-preserving
`ConstraintNet` *g_φ(x̂)* — are trained in three alternating phases through a
differentiable LP/MIP oracle.

This repository is the modular refactor of the two original experiment scripts,
split into clean Python modules so that every result, table, and figure in the
paper can be reproduced and audited.

---

## Repository layout

```
lpann/
├── common/                 # shared across both experiments
│   ├── networks.py         #   ObjectiveNet  f_θ  +  ConstraintNet  g_φ  (Flax)
│   └── losses.py           #   Phase-1 / Phase-2 / feasibility loss functions
│
├── small/                  # 30-problem benchmark  (paper §5, CBC forward oracle)
│   ├── config.py           #   C_MIN/C_MAX, tolerances, CBC time limit
│   ├── rng.py              #   shared JAX PRNG state (seed 42)
│   ├── plotstyle.py        #   matplotlib rcParams + colour palettes
│   ├── solver.py           #   forward MIP oracle (PuLP + CBC) + gap metrics
│   ├── engine.py           #   InverseMIPJAX — 3-phase LP-ANN training
│   ├── baselines.py        #   InverseASL, InverseCuttingPlane
│   ├── problems.py         #   the 30 canonical LP/IP/MIP benchmark problems
│   ├── runner.py           #   run_one / run_all
│   ├── mathstrings.py      #   LaTeX-ish formulation panels for 2D plots
│   ├── viz.py              #   2D feasible-region plots (LP01/IP01/MIP01)
│   ├── convergence.py      #   training convergence curves
│   ├── analysis.py         #   comparison plots + heatmap + scalability
│   ├── csv_io.py           #   CSV export (results + summaries)
│   ├── failure.py          #   theoretical failure-analysis printer
│   └── main.py             #   entry point  ->  python -m lpann.small.main
│
└── large/                  # 9-problem large-scale study (paper §6, HiGHS oracle)
    ├── ...                 #   same module set as small/, plus:
    ├── solver.py           #   forward LP oracle (HiGHS, sparse CSR, LP relaxation)
    ├── formulations.py     #   appendix-style (c*, b*) formulation export
    └── main.py             #   entry point  ->  python -m lpann.large.main
```

The `common/` package holds the parts that are byte-for-byte identical between
the two experiments (the neural networks and the loss functions). The two
benchmark suites keep their own `solver.py` because they use different forward
oracles: **CBC** (exact integer solves) for the small-scale benchmark and
**HiGHS** (fast LP relaxation) for the large-scale study.

---

## Installation

```bash
python -m venv venv && source venv/bin/activate    # optional
pip install -r requirements.txt
```

Python 3.10–3.12 is recommended. JAX is installed CPU-only by default, which is
sufficient to reproduce all results; the forward-solver call is the bottleneck,
not the gradient computation.

---

## Reproducing the results

### Small-scale benchmark (30 problems, paper §5)

```bash
python -m lpann.small.main
```

Produces, under `csv/` and `plots/`:

* `csv/results_all.csv` — 90 raw runs (30 problems × 3 methods, 8 decimals)
* `csv/summary_by_method.csv`, `csv/summary_by_type.csv`
* `csv/failure_analysis.csv`
* `plots/feasible_{lp,ip,mip}_*.{png,pdf}` — 2D region evolution (b0 → b\*)
* `plots/convergence_*.{png,pdf}` — three-phase training curves
* `plots/main_comparison.*`, `plots/optimality_and_gap.*`,
  `plots/heatmap.*`, `plots/scalability.*`

Expected headline numbers (full budget): LP-ANN mean gap **0.0015 %**,
14/30 certified optimal, **10/10** on the integer-programming subset; both
baselines 0/30 with mean gaps **43.28 %** (ASL) and **44.23 %** (cutting-plane).

### Large-scale study (9 problems up to 1000 vars, paper §6)

```bash
python -m lpann.large.main
```

Additionally writes `txt/formulations_all.{txt,csv}` with the initial and
learned (c\*, b\*) formulations for every problem. Expected: LP-ANN mean gap
**0.563 %** versus **51.19 %** (ASL) and **62.74 %** (cutting-plane).

> ⚠️ The 1000-variable instances involve many forward LP solves and can take a
> long time on CPU. The cutting-plane baseline alone runs up to 1000 iterations
> per problem.

### Quick smoke test

To verify the pipeline end-to-end in a few minutes (results will **not** match
the paper — budgets are deliberately tiny):

```bash
LPANN_QUICK=1 python -m lpann.small.main
LPANN_QUICK=1 python -m lpann.large.main
```

---

## Using LP-ANN as a library

```python
import numpy as np
from lpann.small import InverseMIPJAX, get_all_problems

prob = next(p for p in get_all_problems() if p['id'] == 'IP01')

solver = InverseMIPJAX(prob['A'], prob['b0'], prob['x_hat'], prob['var_types'])
result = solver.fit(p1=300, p2=300, p3_rounds=45,
                    steps_c=50, steps_b=50, patience=20)

print("recovered c*:", result['c'])
print("recovered b*:", result['b'])
print("gap%        :", result['gap_pct'], "optimal:", result['optimal'])
```

`result` also contains `x_opt`, `obj_xhat`, `obj_xopt`, `time`, and the full
per-phase `history` used by the convergence plots.

---

## Method configuration (paper settings)

| Hyperparameter | Symbol | Value |
| --- | --- | --- |
| Phase 1/2 prefetch steps | `p1`, `p2` | 300 |
| Phase 3 rounds | `p3_rounds` (`Rmax`) | 45 |
| Sub-phase gradient steps | `steps_c`, `steps_b` (`Kc`,`Kb`) | 50 |
| Patience (LR-decay) | `patience` (`P`) | 20 |
| Phase 1/2 learning rate | `η1=η2` | 3·10⁻³ |
| Phase 3 learning rate | `η3` | 8·10⁻⁴ |
| Gradient-clip global norm | `τ` | 1.0 |
| Hidden width | `H` | 64 |
| Objective box | `[C_MIN, C_MAX]` | [1, 200] |
| Optimality / feasibility tol. | `ε`, `δ` | 10⁻³, 0.01 |
| ASL iterations | `asl_T` | 600 |
| Cutting-plane iterations | `cp_iter` | 1000 |

All random seeds are fixed (`PRNGKey(42)`, `np.random.seed(42)`) for
deterministic reproduction.

---

## Citation

```bibtex
@article{siddique_lpann_2026,
  title   = {A Linear-Programming Integrated Alternating Neural Network
             Framework for Solving Inverse Optimization of Integer Programming
             and Generalizing to Linear and Mixed-Integer Programming},
  author  = {Siddique, Mahamudul Hassan and Likhon, Minhaz Ahmed and
             Hasin, Ahsan Akhtar and Maruf, Iqbal Hossain},
  year    = {2026}
}
```

## License

Released under the MIT License — see [`LICENSE`](LICENSE).
