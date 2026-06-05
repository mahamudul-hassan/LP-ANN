"""
Shared JAX PRNG state.

The original script kept a module-level `KEY` that the training engine
mutated via `global KEY`.  Splitting the package into modules means that
state must live in one place; the engine imports `rng` and calls
`rng.split(3)` so the deterministic seeding (PRNGKey(42)) is preserved.
"""
import jax

KEY = jax.random.PRNGKey(42)


def split(n):
    """Split the module-level key into `n` keys, advancing global state."""
    global KEY
    keys = jax.random.split(KEY, n)
    KEY = keys[0]
    return keys
