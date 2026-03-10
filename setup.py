from setuptools import find_packages
from distutils.core import setup

setup(
    name="neobot",
    version="0.0.0",
    author="",
    license="BSD-3-Clause",
    packages=find_packages(),
    install_requires=[
        "isaacgym",
        "matplotlib",
        "tensorboard",
        "setproctitle",
        "easydict",
        "lxml",
        "open3d",
        "rich",
        "numpy==1.23",
    ],
)
