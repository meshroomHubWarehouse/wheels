#!/usr/bin/env python3
"""Build one fused-ssim (rahul-goel/fused-ssim) wheel with its CUDA extension.

One script for both Linux and Windows. Run by the linux / windows jobs in
.github/workflows/fused-ssim.yml with these environment variables:

    COMMIT              fused-ssim git commit (full SHA) or tag
    TORCH               torch version                     e.g. 2.11.0
    CUDA                CUDA version installed on runner  e.g. 13.0.3
    CUDA_ARCH           SM list (';' / ',' / space)       e.g. 7.5;8.0;8.6;8.9;9.0;12.0
    OUTPUT_DIR          directory to leave the finished wheel in
    SETUPTOOLS_VERSION  setuptools pin (workflow-level env, not a dispatch input)

fused-ssim is not on PyPI, has no release, and its version is always 1.0.0: the
commit is what identifies a build. The sources are built unmodified.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(cmd, **kwargs) -> None:
    """subprocess.run with the command echoed to the log first, and check=True."""
    print("+ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def requireEnv(name: str) -> str:
    """Fetch an env var or fail fast with a clear message (vs. a KeyError later)."""
    value = os.environ.get(name, "").strip()
    if not value:
        sys.exit(f"missing required env var {name}")
    return value


def main() -> int:
    commit = requireEnv("COMMIT")
    torch = requireEnv("TORCH")
    cuda = requireEnv("CUDA")
    cudaArch = requireEnv("CUDA_ARCH")
    outputDir = Path(requireEnv("OUTPUT_DIR"))
    setuptoolsVersion = requireEnv("SETUPTOOLS_VERSION")

    cudaShort = ".".join(cuda.split(".")[:2]) # 13.0.3 -> 13.0
    cudaFlat = "cu" + cudaShort.replace(".", "") # -> cu130, PyTorch's wheel-index naming

    # fused-ssim reads its own env var, without the dots: "7.5 8.0" -> "75;80".
    arches = [a for a in re.split(r"[;,\s]+", cudaArch.strip()) if a]
    archCompact = ";".join(a.replace(".", "") for a in arches)

    py = sys.executable
    print(f"python={py} fused-ssim={commit} torch={torch} cuda={cuda} ({cudaFlat}) arch='{archCompact}'")
    run([py, "--version"])

    run([py, "-m", "pip", "install", "--upgrade",
         "pip", "build", "wheel", "ninja", f"setuptools=={setuptoolsVersion}"])
    # torch's own index only serves the cu-tagged torch wheel itself; its
    # dependencies (sympy, filelock, ...) come from PyPI.
    run([py, "-m", "pip", "install", f"torch=={torch}",
         "--index-url", f"https://download.pytorch.org/whl/{cudaFlat}",
         "--extra-index-url", "https://pypi.org/simple"])

    # "git clone --branch" does not accept a commit, so fetch it explicitly.
    src = Path(tempfile.mkdtemp()) / "fused-ssim"
    run(["git", "init", "--quiet", src])
    run(["git", "fetch", "--depth", "1", "https://github.com/rahul-goel/fused-ssim", commit], cwd=src)
    run(["git", "checkout", "--quiet", "FETCH_HEAD"], cwd=src)

    buildEnv = dict(os.environ)
    # Only Windows sets CUDA_HOME/CUDA_PATH (via GITHUB_ENV)
    # if present, also prepend its bin dir to PATH as a safety net.
    cudaHome = buildEnv.get("CUDA_HOME") or buildEnv.get("CUDA_PATH")
    if cudaHome:
        buildEnv["CUDA_HOME"] = cudaHome
        buildEnv["PATH"] = str(Path(cudaHome) / "bin") + os.pathsep + buildEnv["PATH"]
    buildEnv["CUDA_ARCHITECTURES"] = archCompact
    buildEnv["MAX_JOBS"] = str(os.cpu_count() or 2)  # parallelism for the ninja backend
    if os.name == "nt":
        # The workflow already exported the vcvarsall env; torch's BuildExtension
        # refuses to build unless told to use it instead of re-activating MSVC.
        buildEnv["DISTUTILS_USE_SDK"] = "1"
        # Extra options for every cl.exe call, including the ones made by nvcc:
        # - the headers of CUDA 13 require the standard conforming preprocessor.
        # - without WIN32_LEAN_AND_MEAN, windows.h defines a "small" macro that
        #   breaks torch's c10/cuda/CUDACachingAllocator.h.
        # - without USE_CUDA, torch's compiled_autograd.h keeps code that MSVC 2022
        #   rejects in .cu files (C2872: 'std': ambiguous symbol). torch's own CUDA
        #   build defines it, and skips that code on Windows.
        buildEnv["CL"] = "/Zc:preprocessor /DWIN32_LEAN_AND_MEAN /DUSE_CUDA"
    # Diagnostic only: printed to the CI log to confirm nvcc resolved correctly.
    subprocess.run(["nvcc", "--version"], env=buildEnv, check=False)

    stage = Path(tempfile.mkdtemp())
    # --no-isolation: reuse the torch/setuptools/ninja already installed above,
    # instead of pip resolving a fresh (non-CUDA-matched) build environment.
    run([py, "-m", "build", "--wheel", "--no-isolation", "--outdir", stage],
        cwd=src, env=buildEnv)

    wheels = sorted(stage.glob("*.whl"))
    if len(wheels) != 1:
        sys.exit(f"expected exactly one wheel in {stage}, found {[w.name for w in wheels]}")
    builtWheel = wheels[0]
    if builtWheel.name.endswith("-none-any.whl"):
        sys.exit(f"{builtWheel.name} is not platform-specific: the CUDA extension wasn't built")
    outputDir.mkdir(parents=True, exist_ok=True)
    finalWheel = outputDir / builtWheel.name
    shutil.copy2(builtWheel, finalWheel)

    # Install as a smoke test: catches a broken/incompatible wheel here rather
    # than downstream in a consumer's environment. The extension is imported
    # directly: "import fused_ssim" only loads it on a machine with a GPU, which
    # the runners don't have (run outside the source tree so it isn't shadowed).
    run([py, "-m", "pip", "install", "--force-reinstall", "--no-deps", finalWheel])
    run([py, "-c",
         "import torch, fused_ssim_cuda as c; "
         "assert hasattr(c, 'fusedssim') and hasattr(c, 'fusedssim_backward'); "
         "print('prebuilt fused_ssim_cuda:', c.__file__)"],
        cwd=tempfile.mkdtemp())
    print(f"::notice::built {finalWheel.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
