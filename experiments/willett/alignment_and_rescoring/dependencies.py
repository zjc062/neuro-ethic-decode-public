"""Install the native Willett word decoder in its Linux CPU environment."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib import import_module, machinery, metadata
from pathlib import Path
from zipfile import BadZipFile


def _matches_build(expected, saved, allow_original):
    if saved is None:
        return allow_original
    return json.loads(saved) == expected


def _check_binding(expected, allow_original, directory=None):
    """Import the matching binary in a fresh native interpreter."""
    if directory:
        sys.path.insert(0, directory)
    decoder = metadata.distribution("lm-decoder")
    if (
        decoder.version != expected["wheel_version"]
        or metadata.version("torch") != expected["torch_version"]
    ):
        raise ImportError("Incompatible Willett decoder distribution")
    if not _matches_build(
        expected, decoder.read_text("decoder-build.json"), allow_original
    ):
        raise ImportError("Willett decoder was built with different source settings")
    binding = import_module("lm_decoder")
    if binding.__spec__ is None or not isinstance(
        binding.__spec__.loader, machinery.ExtensionFileLoader
    ):
        raise ImportError("Expected a native Willett decoder extension")
    if directory and (
        binding.__file__ is None
        or Path(binding.__file__).resolve().parent != Path(directory).resolve()
    ):
        raise ImportError("Expected the binding from the newly built wheel")
    for name in ("BrainSpeechDecoder", "DecodeNumpy", "DecodeOptions", "DecodeResource"):
        getattr(binding, name)


def _build_record(settings):
    return {key: value for key, value in settings.items() if key != "wheel_cache"}


def _probe(settings):
    from . import SETTINGS_DIR, load_settings

    record = _build_record(settings)
    # Earlier wheels predate decoder-build.json and used the published settings.
    original = record == load_settings(SETTINGS_DIR / "archived_decoder_build.json")
    return [
        sys.executable,
        "-I",
        str(Path(__file__).resolve()),
        json.dumps(record),
        "allow-original" if original else "require-record",
    ]


class SpeechDecoderWheel:
    """Build a loadable decoder wheel against the current CPU PyTorch installation.

    Parameters
    ----------
    directory : pathlib.Path
        Temporary directory for the decoder source, compiler output and wheel.
        The built extension locates OpenFST beside itself and libtorch in the
        interpreter's installed torch package.
    """

    def __init__(self, directory: Path, build_settings):
        from packaging.tags import sys_tags

        self.settings = build_settings
        self.directory = directory
        self.tree = directory / "source"
        self.engine = self.tree / build_settings["engine_directory"]
        self.cache = self.engine / "fc_base"
        self.env = os.environ.copy()
        self.env["PATH"] = os.pathsep.join(
            (str(Path(sys.executable).parent), self.env.get("PATH", ""))
        )
        torch = metadata.distribution("torch")
        torch_version = build_settings["torch_version"]
        if torch.version != torch_version:
            raise RuntimeError(
                f"The Willett word decoder requires torch=={torch_version}"
            )
        torch_dir = torch.locate_file("torch")
        if not isinstance(torch_dir, (str, os.PathLike)):
            raise RuntimeError(
                "Building the Willett decoder requires an unpacked torch installation"
            )
        self.torch = Path(torch_dir).resolve()
        tag = next(sys_tags())
        platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        self.tag = f"{tag.interpreter}-{tag.abi}-{platform}"
        self.version = build_settings["wheel_version"]
        self.filename = f"lm_decoder-{self.version}-{self.tag}.whl"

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
                self.settings["core_directory"],
                self.settings["engine_directory"],
            ],
            check=True,
            env=self.env,
        )
        subprocess.run(
            [*git, "remote", "add", "origin", self.settings["repository"]],
            check=True,
            env=self.env,
        )
        subprocess.run(
            [
                *git,
                "fetch",
                "--depth=1",
                "--filter=blob:none",
                "origin",
                self.settings["ref"],
            ],
            check=True,
            env=self.env,
        )
        subprocess.run(
            [*git, "checkout", "--quiet", "--detach", "FETCH_HEAD"],
            check=True,
            env=self.env,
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
        openfst = self.cache / self.settings["openfst_library"]
        return self.package(extension, openfst)

    def package(self, extension: Path, openfst: Path) -> Path:
        """Package the binding and its OpenFST library with relocatable ELF paths."""
        from wheel.wheelfile import WheelFile

        name = f"lm_decoder-{self.version}"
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
                info + "/decoder-build.json",
                json.dumps(_build_record(self.settings), indent=2) + "\n",
            )
            wheel.writestr(
                info + "/METADATA",
                f"Metadata-Version: 2.1\nName: lm-decoder\nVersion: {self.version}\n"
                f"Requires-Dist: torch (=={self.settings['torch_version']})\n\n",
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
                [*_probe(self.settings), str(sandbox)],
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


def ensure_wfst(config=None):
    """Reuse the compatible installed binding, or install a verified wheel under a build lock."""
    from . import load_settings

    build_settings = load_settings(config)["decoder_build"]
    probe = _probe(build_settings)
    if subprocess.run(probe, capture_output=True).returncode == 0:
        return
    cache = Path(sys.prefix) / build_settings["wheel_cache"]
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if subprocess.run(probe, capture_output=True).returncode == 0:
            return
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            builder = SpeechDecoderWheel(Path(temp), build_settings)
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


if __name__ == "__main__":
    settings, policy, *directory = sys.argv[1:]
    _check_binding(json.loads(settings), policy == "allow-original", *directory)
