#!/usr/bin/env python
from setuptools import find_packages, setup

setup(
    name="opendet2",
    version=0.1,
    author="csuhan",
    url="https://github.com/csuhan/opendet2",
    description="Codebase for open set object detection",
    python_requires=">=3.6",
    # Explicit discovery prevents modern setuptools from treating directories
    # such as configs/, demo/, and Theoretical_Analysis/ as implicit namespace
    # packages in this intentionally flat research repository.
    packages=find_packages(include=("opendet2", "opendet2.*")),
    install_requires=[
        'timm', 'opencv-python'
    ],
)
