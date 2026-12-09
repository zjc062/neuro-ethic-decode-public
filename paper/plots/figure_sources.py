"""Find published figure inputs using the same sources as the experiments."""

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path


def load_settings(name):
    config_dir = Path(__file__).resolve().parents[2] / "settings" / "configs"
    return json.loads((config_dir / f"{name}.json").read_text(encoding="utf-8"))


def dataset_url(repository, revision):
    return f"https://huggingface.co/datasets/{repository}/resolve/{revision}"


@dataclass(frozen=True)
class TensorFile:
    path: str
    side: int
    data_offset: int
    file_size: int


def read_tensor_row(tensor: TensorFile, row: int, package_dir, release, terms) -> bytes:
    length = 3 * tensor.side**2 * 4
    start = tensor.data_offset + row * length
    end = start + length - 1
    if package_dir is None:
        if os.environ.get("MINDEYE2_NSD_TERMS_ACCEPTED") != "1":
            raise ValueError(
                "MindEye2 requires prior agreement to the NSD terms. After accepting "
                f"{terms}, set MINDEYE2_NSD_TERMS_ACCEPTED=1."
            )
        # Give each range its own cache key so intermediaries cannot reuse a
        # signed Hugging Face redirect that was issued for a different range.
        request = urllib.request.Request(
            f"{release}/{tensor.path}?rowstart={start}",
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            expected = f"bytes {start}-{end}/{tensor.file_size}"
            if (
                response.status != 206
                or response.headers.get("Content-Range") != expected
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                raise ValueError(
                    f"The release server did not return {expected} for {tensor.path}"
                )
            data = response.read(length + 1)
    else:
        path = package_dir / tensor.path
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size != tensor.file_size:
                raise ValueError(
                    f"Size of {path} differs from the configured MindEye2 release"
                )
            stream.seek(start)
            data = stream.read(length)
    if len(data) != length:
        raise ValueError(f"Incomplete tensor row {row} in {tensor.path}")
    return data
