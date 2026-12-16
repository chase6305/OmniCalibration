"""Optional CPython accelerator. The Python implementation needs no compiler."""

import hashlib
import os
import sys
from pathlib import Path

from setuptools import Extension, setup

source = Path("omnicalib/_bvh.cpp")
digest = hashlib.sha256(source.read_bytes()).hexdigest()
flags = (
    ["/fp:strict"]
    if sys.platform == "win32"
    else [
        "-std=c++11",
        "-fno-fast-math",
        "-ffp-contract=off",
    ]
)
accelerator = Extension(
    "omnicalib._bvh",
    [source.as_posix()],
    language="c++",
    extra_compile_args=flags,
    define_macros=[("BVH_SOURCE_SHA256", f'"{digest}"')],
    optional=True,
)
setup(ext_modules=[] if os.getenv("OMNICALIB_DISABLE_NATIVE") == "1" else [accelerator])
