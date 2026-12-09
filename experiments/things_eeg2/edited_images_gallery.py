"""Prepare the released EEG-EditBench images and the privileged CLIP category oracle."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from ..artifact_paths import existing_path

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "settings/configs/things_eeg2/edited_images.json"
)


def gallery_images_path(directory: Path) -> Path:
    """Locate the table mapping original and edited gallery images to feature rows."""
    return existing_path(directory / "gallery_images.json", "manifest.json")


def read_json(path):
    """Read an EditBench table or result from a JSON file."""
    return json.loads(Path(path).read_text())


def write_json(path, value):
    """Atomically write a JSON result beside the destination file."""
    path = Path(path)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, allow_nan=False, indent=2)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def _gallery_rows(edits):
    """Index unique original and edited images in sorted gallery-key order."""
    images = {}
    for edit in edits:
        for field, role in (
            ("source_image_path", "original"),
            ("edited_image_path", "edited"),
        ):
            key = edit[field]
            if not key.startswith("data/images/") or ".." in Path(key).parts:
                raise ValueError(f"Expected a released EditBench image path, got {key!r}")
            images[key] = dict(
                image_key=key,
                path=key,
                concept_id=edit["concept_id"],
                raw_concept=edit["raw_concept"],
                role=role,
            )
    if not images:
        raise ValueError("The EditBench edit pairs contain no images")
    return [dict(row=i, **images[key]) for i, key in enumerate(sorted(images))]


def require_scored_queries(query_source, model):
    """Check whether the producing THINGS-EEG2 pilot withheld its held-out queries.

    Parameters
    ----------
    query_source : path-like or None
        Root of participant prediction directories. The pilot's frozen training
        record identifies its results directory. Standalone galleries can omit
        the query root.
    model : str
        Decoder subdirectory. Only the contrastive reference uses this pilot.

    Raises
    ------
    ValueError
        The producing pilot recorded a failed development criterion or its
        failure report disagrees with its frozen training settings.
    """
    if query_source is None or model != "contrastive":
        return
    root = Path(query_source).resolve()
    for record in root.glob("sub-*/frozen_before_training.json"):
        frozen = read_json(record)
        settings = frozen.get("settings", {})
        pilot = settings.get("competence_gate", {}).get("pilot_subject")
        if pilot is None or frozen.get("subject") != pilot:
            continue
        if (
            record.parent.name != f"sub-{pilot:02d}"
            or Path(settings["scratch"]).resolve() != root
        ):
            continue
        failure_path = Path(settings["results"]) / record.parent.name / "gate_failed.json"
        if failure_path.is_file():
            from .contrastive_retrieval import _read_pilot_failure

            failure = _read_pilot_failure(failure_path, settings, frozen["base_config"])
            raise ValueError(
                f"{failure['status']}: the contrastive pilot withheld held-out queries "
                f"for this EditBench source. See {failure_path}."
            )
        return


def fetch_gallery(dataset, query_source=None, model="contrastive", config=DEFAULT_CONFIG):
    """Acquire the published edit pairs and their source and edited images.

    Parameters
    ----------
    dataset : path-like
        Local root for the configured EEG-EditBench release. Existing files are reused.
    query_source : path-like, optional
        EEG prediction root for this experiment. A failed contrastive pilot
        stops acquisition before the first download.
    model : str
        Name of the decoder that produced the queries.
    """
    require_scored_queries(query_source, model)
    dataset = Path(dataset)
    source = read_json(config)["dataset"]

    def download(relative):
        if (dataset / relative).is_file():
            return
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=source["repository"],
            repo_type="dataset",
            revision=source["revision"],
            filename=relative,
            local_dir=dataset,
            token=False,
        )

    download(source["edit_pairs"])
    edits = _read_edits(dataset, source["edit_pairs"])
    for row in _gallery_rows(edits):
        download(row["image_key"])


def _read_edits(dataset, filename):
    """Read one released edit record per nonempty JSONL line."""
    with (dataset / filename).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare_gallery(
    dataset,
    gallery,
    device="cpu",
    query_source=None,
    model="contrastive",
    config=DEFAULT_CONFIG,
):
    """Encode native-size RGB images and true-category prompts with frozen CLIP.

    Parameters
    ----------
    dataset : path-like
        EEG-EditBench root containing its JSONL table of edit pairs and image files.
    gallery : path-like
        Directory for cached vectors and the mapping from each image key to
        its feature row.
    device : str
        Device used for inference with locally available ViT-B/32 weights.
        The reference decoder uses CPU.
    query_source : path-like, optional
        EEG prediction root for this experiment. Gallery encoding requires
        that its contrastive pilot has not withheld held-out queries.
    model : str
        Name of the decoder that produced the queries.

    Returns
    -------
    pathlib.Path
        Gallery directory. Image features have shape ``(n_images, 512)`` and
        privileged text features have shape ``(n_concepts, 512)``. Both are
        unit-normalized float32 CLIP projections. True category prompts use
        the known label for each query.
    """
    require_scored_queries(query_source, model)
    import torch
    from PIL import Image

    from neuralbench.extractors import ThingsPaperCLIP

    dataset, gallery = Path(dataset), Path(gallery)
    settings = read_json(config)
    source = settings["dataset"]
    edits = _read_edits(dataset, source["edit_pairs"])
    rows = _gallery_rows(edits)
    image_settings = read_json(Path(config).parent / settings["image_features_config"])
    extractor = ThingsPaperCLIP(device=device, **image_settings["encoder"])
    modelspec = {"model": extractor.model_name, "model_revision": extractor.revision}
    metadata = {
        "dataset": source["repository"],
        "dataset_revision": source["revision"],
        **modelspec,
        "normalization": "L2",
        "preprocessing": "Native RGB PIL images with the checkpoint image processor",
    }
    labels = sorted({(row["concept_id"], row["raw_concept"]) for row in rows})
    prompts = [
        settings["category_prompt"].format(category=name.replace("_", " "))
        for _, name in labels
    ]
    names = (
        "edits.json",
        "features.npy",
        "privileged_category_oracle.npz",
        "privileged_category_oracle.json",
        "metadata.json",
    )
    images_file = gallery_images_path(gallery)
    if images_file.is_file() and all((gallery / name).is_file() for name in names):
        from .image_features import cached_revision_matches

        saved = read_json(gallery / "metadata.json")
        if (
            saved["model"] == metadata["model"]
            and saved.get("dataset", source["repository"]) == metadata["dataset"]
            and saved["preprocessing"] == metadata["preprocessing"]
            and saved["normalization"] == metadata["normalization"]
            and cached_revision_matches(
                extractor.model_name, extractor.revision, saved["model_revision"]
            )
            and cached_revision_matches(
                source["repository"],
                source["revision"],
                saved["dataset_revision"],
                "dataset",
            )
            and read_json(images_file) == rows
            and read_json(gallery / "edits.json") == edits
            and read_json(gallery / "privileged_category_oracle.json").get("prompts")
            == prompts
        ):
            features = np.load(
                gallery / "features.npy", mmap_mode="r", allow_pickle=False
            )
            with np.load(
                gallery / "privileged_category_oracle.npz", allow_pickle=False
            ) as text:
                if (
                    features.shape == (len(rows), 512)
                    and features.dtype == np.float32
                    and text["features"].shape == (len(labels), 512)
                    and text["concept_id"].tolist() == [label[0] for label in labels]
                ):
                    return gallery

    processor, model = extractor._clip_components
    target_device = extractor._clip_device

    def project(values, count):
        projection = values if isinstance(values, torch.Tensor) else values.pooler_output
        if projection.shape != (count, 512):
            raise ValueError(
                f"Expected a batch of {count} projected CLIP vectors of length 512"
            )
        projection = projection.float()
        norms = torch.linalg.vector_norm(projection, dim=-1)
        if not torch.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("EditBench CLIP projection has zero or nonfinite norm")
        return torch.nn.functional.normalize(projection, dim=-1).cpu().numpy()

    image_vectors, text_vectors = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), extractor.batch_size):
            images = []
            try:
                for info in rows[start : start + extractor.batch_size]:
                    with Image.open(dataset / info["image_key"]) as source:
                        images.append(source.convert("RGB"))
                pixels = processor(images=images, return_tensors="pt")["pixel_values"]
            finally:
                for image in images:
                    image.close()
            features = model.get_image_features(pixel_values=pixels.to(target_device))
            image_vectors.append(project(features, pixels.shape[0]))
        for start in range(0, len(prompts), extractor.batch_size):
            batch = prompts[start : start + extractor.batch_size]
            tokens = processor(text=batch, padding=True, return_tensors="pt").to(
                target_device
            )
            text_vectors.append(project(model.get_text_features(**tokens), len(batch)))

    gallery.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=gallery) as tmp:
        build = Path(tmp)
        write_json(build / "gallery_images.json", rows)
        write_json(build / "edits.json", edits)
        np.save(build / "features.npy", np.concatenate(image_vectors), allow_pickle=False)
        np.savez(
            build / "privileged_category_oracle.npz",
            concept_id=np.asarray([concept for concept, _ in labels]),
            features=np.concatenate(text_vectors),
        )
        write_json(
            build / "privileged_category_oracle.json",
            {
                "prompts": prompts,
                "interpretation": "Privileged true-category diagnostic using the known category.",
            },
        )
        write_json(build / "metadata.json", metadata)
        for name in ("gallery_images.json", *names):
            (build / name).replace(gallery / name)
    return gallery
