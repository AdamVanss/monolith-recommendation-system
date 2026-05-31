from setuptools import setup, find_packages

setup(
    name="monolith-recsys",
    version="0.1.0",
    description="Monolith: Real-Time Recommendation System with Collisionless Embedding Table",
    author="Implementation based on Liu et al., ByteDance 2022",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "tqdm>=4.65.0",
        "matplotlib>=3.7.0",
        "mmh3>=3.0.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0"],
    },
)
