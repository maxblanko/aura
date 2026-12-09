"""Build the fused CUDA skinning extension in place: run `python noosura/native_cuda/setup.py` on a CUDA + nvcc host."""
from __future__ import annotations

import os
import sys
from typing import List

EXTENSION_NAME = "_noosura_cuda_skinning"
SOURCES = ("binding.cpp", "skinning_kernel.cu")
HEADERS = ("skinning_kernel.h",)


def build(argv: List[str]) -> None:
    """Configure and run setuptools for the CUDA extension, failing fast when the toolchain is missing."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        import torch
        from setuptools import setup
        from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension
    except ImportError as exc:
        raise SystemExit(f"[noosura.native_cuda] build prerequisites missing: {exc}")

    if torch.version.cuda is None:
        raise SystemExit(
            "[noosura.native_cuda] this torch build is CPU-only; nothing to compile, "
            "the PyTorch fallback in noosura.native_cuda stays active."
        )
    if CUDA_HOME is None:
        raise SystemExit("[noosura.native_cuda] CUDA toolkit (nvcc) not found; set CUDA_HOME or CUDA_PATH.")

    # Sources are addressed relative to this directory and the module is emitted next to __init__.py.
    os.chdir(here)
    windows = os.name == "nt"
    extension = CUDAExtension(
        name=EXTENSION_NAME,
        sources=list(SOURCES),
        depends=list(HEADERS),
        include_dirs=[here],
        extra_compile_args={
            "cxx": ["/O2", "/std:c++17"] if windows else ["-O3", "-std=c++17"],
            # No --use_fast_math (IEEE inf semantics are required); FMA contraction off for CPU-fallback parity.
            "nvcc": ["-O3", "--fmad=false"],
        },
    )
    setup(
        name="noosura-native-cuda-skinning",
        version="1.0.0",
        description="Fused CUDA skinning kernels for noosura (bone + Hill-muscle affinity, heat diffusion, Top-4).",
        ext_modules=[extension],
        cmdclass={"build_ext": BuildExtension},
        script_args=list(argv) if argv else ["build_ext", "--inplace"],
        zip_safe=False,
    )


if __name__ == "__main__":
    build(sys.argv[1:])
