from setuptools import setup, find_packages

setup(
    name="lpann",
    version="1.0.0",
    description="Linear-Programming Integrated Alternating Neural Network "
                "for inverse optimization of LP / IP / MIP problems",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24", "pandas>=2.0", "scipy>=1.10", "matplotlib>=3.7",
        "jax>=0.4.20", "jaxlib>=0.4.20", "flax>=0.7.0", "optax>=0.1.7",
        "PuLP>=2.7", "highspy>=1.5.3",
    ],
)
