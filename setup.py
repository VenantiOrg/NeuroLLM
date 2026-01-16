from setuptools import setup, find_packages

setup(
    name="neurallm",
    version="0.1.0",
    description="Dendritic Mixture-of-Experts Neural Network",
    author="NeuroLLM Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "pytest-cov>=4.1.0",
            "matplotlib>=3.7.0",
            "tensorboard>=2.13.0",
        ]
    },
)
