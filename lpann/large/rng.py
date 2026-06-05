"""
Shared JAX PRNG state for the large-scale benchmark (seed 42), mirroring the
original module-level `KEY` so deterministic initialisation is preserved.
"""
import jax

KEY = jax.random.PRNGKey(42)


def split(n):
    """Split the module-level key into `n` keys, advancing global state."""
    global KEY
    keys = jax.random.split(KEY, n)
    KEY = keys[0]
    return keys
