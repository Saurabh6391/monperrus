from setuptools import setup, find_packages

setup(
    name="mini_nla",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch",
        "transformers",
        "datasets",
        "accelerate"
    ],
)