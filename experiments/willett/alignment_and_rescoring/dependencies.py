"""Install the native Willett word decoder in its Linux CPU environment."""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib import metadata
from pathlib import Path
from zipfile import BadZipFile

_VERSION = "0.0.1+neuralbench.1"
_SOURCE = "https://github.com/fwillett/speechBCI.git"
_REVISION = "522a9605ccf0818def80b6fd80007598e790408e"
_IMPORT = f"""
import sys
from importlib import machinery, metadata
from pathlib import Path
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
if metadata.version('lm-decoder') != {_VERSION!r}:
    raise ImportError('Incompatible Willett decoder distribution')
import lm_decoder
if not isinstance(lm_decoder.__spec__.loader, machinery.ExtensionFileLoader):
    raise ImportError('Expected a native Willett decoder extension')
if len(sys.argv) > 1 and Path(lm_decoder.__file__).resolve().parent != Path(sys.argv[1]).resolve():
    raise ImportError('Expected the binding from the newly built wheel')
from lm_decoder import BrainSpeechDecoder, DecodeNumpy, DecodeOptions, DecodeResource
"""


class SpeechDecoderWheel:
    """Build a loadable decoder wheel against the current CPU PyTorch installation.

    Parameters
    ----------
    directory : pathlib.Path
        Temporary directory for the pinned source, compiler output and wheel.
        The built extension locates OpenFST beside itself and libtorch in the
        interpreter's installed torch package.
    """

    def __init__(self, directory: Path):
        from packaging.tags import sys_tags

        self.directory = directory
        self.tree = directory / "source"
        self.engine = self.tree / "LanguageModelDecoder/runtime/server/x86"
        self.cache = self.engine / "fc_base"
        self.env = os.environ.copy()
        self.env["PATH"] = os.pathsep.join(
            (str(Path(sys.executable).parent), self.env.get("PATH", ""))
        )
        torch = metadata.distribution("torch")
        if torch.version != "1.13.1+cpu":
            raise RuntimeError("The Willett word decoder requires torch==1.13.1+cpu")
        torch_dir = torch.locate_file("torch")
        if not isinstance(torch_dir, (str, os.PathLike)):
            raise RuntimeError(
                "Building the Willett decoder requires an unpacked torch installation"
            )
        self.torch = Path(torch_dir).resolve()
        tag = next(sys_tags())
        platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        self.tag = f"{tag.interpreter}-{tag.abi}-{platform}"
        self.filename = f"lm_decoder-{_VERSION}-{self.tag}.whl"

    def build(self) -> Path:
        """Fetch the released C++ backend and compile its Python extension."""
        if not shutil.which("patchelf", path=self.env["PATH"]):
            raise RuntimeError("Building the word decoder on Linux requires patchelf")
        subprocess.run(
            ["git", "init", "--quiet", str(self.tree)], check=True, env=self.env
        )
        git = ["git", "-C", str(self.tree)]
        subprocess.run(
            [*git, "sparse-checkout", "init", "--cone"], check=True, env=self.env
        )
        subprocess.run(
            [
                *git,
                "sparse-checkout",
                "set",
                "LanguageModelDecoder/runtime/core",
                "LanguageModelDecoder/runtime/server/x86",
            ],
            check=True,
            env=self.env,
        )
        subprocess.run(
            [*git, "remote", "add", "origin", _SOURCE], check=True, env=self.env
        )
        subprocess.run(
            [*git, "fetch", "--depth=1", "--filter=blob:none", "origin", _REVISION],
            check=True,
            env=self.env,
        )
        subprocess.run(
            [*git, "checkout", "--quiet", "--detach", _REVISION], check=True, env=self.env
        )
        build = self.directory / "build"
        extension_dir = self.directory / "extension"
        subprocess.run(
            [
                "cmake",
                "-S",
                str(self.engine),
                "-B",
                str(build),
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DPYTHON_EXECUTABLE={sys.executable}",
                f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extension_dir}",
                f"-DFETCHCONTENT_SOURCE_DIR_LIBTORCH={self.torch}",
            ],
            check=True,
            env=self.env,
        )
        subprocess.run(
            ["cmake", "--build", str(build), "--target", "lm_decoder"],
            check=True,
            env=self.env,
        )
        extension = extension_dir / (
            "lm_decoder" + sysconfig.get_config_var("EXT_SUFFIX")
        )
        openfst = self.cache / "openfst-subbuild/openfst-populate-prefix/lib/libfst.so.8"
        return self.package(extension, openfst)

    def package(self, extension: Path, openfst: Path) -> Path:
        """Package the binding and its OpenFST library with relocatable ELF paths."""
        from wheel.wheelfile import WheelFile

        name = f"lm_decoder-{_VERSION}"
        output = self.directory / self.filename
        info = name + ".dist-info"
        staging = self.directory / "repaired"
        staging.mkdir()
        binary = Path(shutil.copy2(extension, staging))
        library = Path(shutil.copy2(openfst, staging / "libfst.so.8"))
        subprocess.run(
            [
                "patchelf",
                "--set-rpath",
                "$ORIGIN/lm_decoder.libs:$ORIGIN/torch/lib",
                str(binary),
            ],
            check=True,
            env=self.env,
        )
        subprocess.run(
            ["patchelf", "--remove-rpath", str(library)], check=True, env=self.env
        )
        with WheelFile(output, "w") as wheel:
            wheel.write(binary, binary.name)
            wheel.write(library, "lm_decoder.libs/libfst.so.8")
            wheel.write(
                self.tree / "LanguageModelDecoder/LICENSE",
                info + "/licenses/SpeechBCI.txt",
            )
            wheel.write(self.engine / "pybind11/LICENSE", info + "/licenses/pybind11.txt")
            wheel.write(
                self.cache / "openfst-src/COPYING", info + "/licenses/OpenFST.txt"
            )
            wheel.write(
                self.cache / "gflags-src/COPYING.txt", info + "/licenses/gflags.txt"
            )
            wheel.write(self.cache / "glog-src/COPYING", info + "/licenses/glog.txt")
            wheel.writestr(
                info + "/METADATA",
                f"Metadata-Version: 2.1\nName: lm-decoder\nVersion: {_VERSION}\n"
                "Requires-Dist: torch (==1.13.1+cpu)\n\n",
            )
            wheel.writestr(
                info + "/WHEEL",
                "Wheel-Version: 1.0\nGenerator: neuralbench\n"
                f"Root-Is-Purelib: false\nTag: {self.tag}\n\n",
            )
        return output

    def validate(self, wheel: Path):
        """Load the built extension against the installed CPU libraries before installing it."""
        from wheel.wheelfile import WheelFile

        with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
            sandbox = Path(tmp)
            with WheelFile(wheel) as archive:
                archive.extractall(sandbox)
            (sandbox / "torch").symlink_to(self.torch, target_is_directory=True)
            subprocess.run(
                [sys.executable, "-I", "-c", _IMPORT, str(sandbox)],
                check=True,
                cwd=self.directory,
            )

    def from_cache_or_build(self, directory: Path) -> Path:
        """Recover from the local wheel when the installed binding is missing or broken."""
        from wheel.wheelfile import WheelError

        cached = directory / self.filename
        if cached.is_file():
            try:
                self.validate(cached)
                return cached
            except (BadZipFile, WheelError, subprocess.CalledProcessError):
                pass
        wheel = self.build()
        self.validate(wheel)
        return wheel


def ensure_wfst():
    """Reuse the compatible installed binding, or install a verified wheel under a build lock."""
    probe = [sys.executable, "-I", "-c", _IMPORT]
    if subprocess.run(probe, capture_output=True).returncode == 0:
        return
    cache = Path(sys.prefix) / "share/neuralbench/speechbci"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if subprocess.run(probe, capture_output=True).returncode == 0:
            return
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            builder = SpeechDecoderWheel(Path(temp))
            wheel = builder.from_cache_or_build(cache)
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "pip",
                    "install",
                    "--no-index",
                    "--no-deps",
                    "--force-reinstall",
                    str(wheel),
                ],
                check=True,
            )
            subprocess.run(probe, check=True)
            if wheel.parent != cache:
                wheel.replace(cache / wheel.name)
