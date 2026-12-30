#!/usr/bin/env python3
"""Build one gsplat wheel with its CUDA extension compiled ahead of time.

One script for both Linux and Windows. Run by the linux / windows jobs in
.github/workflows/gsplat.yml with these environment variables:

    VERSION             gsplat version on PyPI            e.g. 1.5.3
    TORCH               torch version                     e.g. 2.11.0
    CUDA                CUDA version installed on runner  e.g. 13.0.3
    CUDA_ARCH           SM list (';' / ',' / space)       e.g. 7.5;8.0;8.6;8.9;9.0;12.0
    OUTPUT_DIR          directory to leave the finished wheel in
    SETUPTOOLS_VERSION  setuptools pin (workflow-level env, not a dispatch input)

The wheel on PyPI is pure Python and JIT-compiles its CUDA sources on first use,
which needs nvcc and a host C++ compiler at runtime, and fails with MSVC
(https://github.com/nerfstudio-project/gsplat/issues/809). The sdist can build
them ahead of time into the ``gsplat.csrc`` extension, which gsplat loads first
when it exists.

The sdist is patched before building: two kernel launchers are explicitly
instantiated with ``const at::Tensor`` parameters that their declaration takes as
``at::Tensor``. It is the same function in C++, but not the same symbol with MSVC,
which then fails to link the extension (LNK2001).

The package version is left untouched, so ``gsplat==1.5.3`` resolves to the
resulting ``cpXY-cpXY-<platform>`` wheel.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

# Source file -> parameters its explicit instantiation wrongly declares const.
CONST_MISMATCHES = {
    "RasterizeToPixels2DGSBwd.cu": (
        "v_means2d", "v_ray_transforms", "v_colors", "v_opacities", "v_normals", "v_densify",
    ),
    "RasterizeToPixelsFromWorld3DGSFwd.cu": ("renders", "alphas", "last_ids"),
}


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


def fetchSdist(version: str, dest: Path) -> Path:
    """Download gsplat's sdist from PyPI (sha256-checked) and return its extracted root.

    Fetched directly rather than with ``pip download``, which would run the
    sdist's setup.py, and so need torch, in an isolated build environment.
    """
    with urllib.request.urlopen(f"https://pypi.org/pypi/gsplat/{version}/json", timeout=30) as resp:
        files = json.load(resp)["urls"]
    sdists = [f for f in files if f["packagetype"] == "sdist"]
    if len(sdists) != 1:
        sys.exit(f"expected exactly one sdist for gsplat {version}, found {len(sdists)}")
    sdist = sdists[0]

    archive = dest / sdist["filename"]
    print(f"downloading {sdist['url']}", flush=True)
    with urllib.request.urlopen(sdist["url"], timeout=60) as resp:
        archive.write_bytes(resp.read())
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != sdist["digests"]["sha256"]:
        sys.exit(f"sha256 mismatch for {archive.name}: {digest} != {sdist['digests']['sha256']}")

    with tarfile.open(archive) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)
    return dest / f"gsplat-{version}"


def patchSources(src: Path) -> None:
    """Make the explicit instantiations match their declaration in Rasterization.h."""
    for filename, params in CONST_MISMATCHES.items():
        path = src / "gsplat" / "cuda" / "csrc" / filename
        code, macro, instantiation = path.read_text(encoding="utf-8").partition("#define __INS__(CDIM)")
        for param in params:
            instantiation, count = re.subn(rf"const at::Tensor {param}\b", f"at::Tensor {param}", instantiation)
            if count != 1:
                sys.exit(f"{path} doesn't instantiate '{param}' as expected; review the patch for this version")
        path.write_text(code + macro + instantiation, encoding="utf-8")


def main() -> int:
    version = requireEnv("VERSION")
    torch = requireEnv("TORCH")
    cuda = requireEnv("CUDA")
    cudaArch = requireEnv("CUDA_ARCH")
    outputDir = Path(requireEnv("OUTPUT_DIR"))
    setuptoolsVersion = requireEnv("SETUPTOOLS_VERSION")

    cudaShort = ".".join(cuda.split(".")[:2]) # 13.0.3 -> 13.0
    cudaFlat = "cu" + cudaShort.replace(".", "") # -> cu130, PyTorch's wheel-index naming

    # PyTorch's cpp_extension reads TORCH_CUDA_ARCH_LIST.
    archSpaced = " ".join(a for a in re.split(r"[;,\s]+", cudaArch.strip()) if a)

    py = sys.executable
    print(f"python={py} gsplat={version} torch={torch} cuda={cuda} ({cudaFlat}) arch='{archSpaced}'")
    run([py, "--version"])

    run([py, "-m", "pip", "install", "--upgrade",
         "pip", "build", "wheel", "ninja", f"setuptools=={setuptoolsVersion}"])
    # torch's own index only serves the cu-tagged torch wheel itself; its
    # dependencies (sympy, filelock, ...) come from PyPI.
    run([py, "-m", "pip", "install", f"torch=={torch}",
         "--index-url", f"https://download.pytorch.org/whl/{cudaFlat}",
         "--extra-index-url", "https://pypi.org/simple"])

    src = fetchSdist(version, Path(tempfile.mkdtemp()))
    patchSources(src)

    buildEnv = dict(os.environ)
    # Only Windows sets CUDA_HOME/CUDA_PATH (via GITHUB_ENV)
    # if present, also prepend its bin dir to PATH as a safety net.
    cudaHome = buildEnv.get("CUDA_HOME") or buildEnv.get("CUDA_PATH")
    if cudaHome:
        buildEnv["CUDA_HOME"] = cudaHome
        buildEnv["PATH"] = str(Path(cudaHome) / "bin") + os.pathsep + buildEnv["PATH"]
    buildEnv["TORCH_CUDA_ARCH_LIST"] = archSpaced
    buildEnv["MAX_JOBS"] = str(os.cpu_count() or 2)  # parallelism for the ninja backend
    if os.name == "nt":
        # The workflow already exported the vcvarsall env; torch's BuildExtension
        # refuses to build unless told to use it instead of re-activating MSVC.
        buildEnv["DISTUTILS_USE_SDK"] = "1"
        # Extra option for every cl.exe call, including the ones made by nvcc:
        # the headers of CUDA 13 require the standard conforming preprocessor.
        buildEnv["CL"] = "/Zc:preprocessor"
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
    # than downstream in a consumer's environment. Its dependencies are needed to
    # import it; torch is already installed, so pip keeps the CUDA build. Also
    # checks gsplat picks the prebuilt extension instead of JIT-compiling it
    # (run outside the source tree so it isn't shadowed).
    run([py, "-m", "pip", "install", finalWheel])
    run([py, "-c",
         "import gsplat.cuda._backend as b, gsplat.csrc as c; "
         "assert b._C is c; print('prebuilt csrc:', c.__file__)"],
        cwd=tempfile.mkdtemp())
    print(f"::notice::built {finalWheel.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
