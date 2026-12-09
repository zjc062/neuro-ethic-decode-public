"""Exercise current and historical image tables without loading CLIP weights."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from . import edited_images_gallery as editbench_gallery
from . import image_features as clip_features
from . import retrieval


def test_clip_feature_rows_can_be_reused_under_both_names(tmp_path, monkeypatch):
    image = tmp_path / "training_images" / "cat" / "cat.jpg"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (1, 1)).save(image)
    key = image.relative_to(tmp_path).as_posix()
    row = dict(
        row=0, split="train", stimulus_code=1, concept="cat", image_key=key, path=key
    )
    monkeypatch.setattr(clip_features, "image_rows", lambda dataset, config: [row])
    encode = Mock(return_value=[np.ones(512, dtype=np.float32)])
    extractor = SimpleNamespace(
        model_name="toy", revision="test", batch_size=1, _get_data=encode
    )
    monkeypatch.setattr(clip_features, "ThingsPaperCLIP", lambda **kwargs: extractor)

    output = tmp_path / "clip"
    clip_features.prepare(tmp_path, output)
    index = output / "feature_images.json"
    assert json.loads(index.read_text()) == [row]
    clip_features.prepare(tmp_path, output)
    index.rename(output / "manifest.json")
    clip_features.prepare(tmp_path, output)
    encode.assert_called_once()
    index.write_text("[]")
    with pytest.raises(ValueError, match="different image table"):
        clip_features.prepare(tmp_path, output)


@pytest.mark.parametrize("filename", ["gallery_images.json", "manifest.json"])
def test_editbench_reuses_prepared_gallery(tmp_path, monkeypatch, filename):
    from neuralbench import extractors

    edit = dict(
        source_image_path="data/images/cat.jpg",
        edited_image_path="data/images/edited.jpg",
        concept_id="00001",
        raw_concept="cat",
    )
    source = editbench_gallery.read_json(editbench_gallery.DEFAULT_CONFIG)["dataset"]
    edits = tmp_path / source["edit_pairs"]
    edits.parent.mkdir()
    edits.write_text(json.dumps(edit) + "\n")
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    (gallery / filename).write_text(json.dumps(editbench_gallery._gallery_rows([edit])))
    (gallery / "edits.json").write_text(json.dumps([edit]))
    (gallery / "metadata.json").write_text(
        json.dumps(
            {
                "model": "toy",
                "model_revision": "test",
                "dataset_revision": source["revision"],
                "normalization": "L2",
                "preprocessing": "Native RGB PIL images with the checkpoint image processor",
            }
        )
    )
    (gallery / "privileged_category_oracle.json").write_text(
        json.dumps({"prompts": ["a photo of cat."]})
    )
    np.save(gallery / "features.npy", np.ones((2, 512), dtype=np.float32))
    np.savez(
        gallery / "privileged_category_oracle.npz",
        concept_id=["00001"],
        features=np.ones((1, 512), dtype=np.float32),
    )
    monkeypatch.setattr(
        extractors,
        "ThingsPaperCLIP",
        lambda **kwargs: SimpleNamespace(model_name="toy", revision="test"),
    )

    assert editbench_gallery.prepare_gallery(tmp_path, gallery) == gallery
    assert editbench_gallery.gallery_images_path(gallery).name == filename


@pytest.mark.parametrize(
    "trials,splits",
    [
        ("trials.csv", "stimulus_splits.csv"),
        ("trial_manifest.csv", "stimulus_manifest.csv"),
    ],
)
def test_retrieval_uses_saved_trial_and_split_tables(
    tmp_path, monkeypatch, trials, splits
):
    config = {key: str(tmp_path / key) for key in ("scratch", "results", "clip")}
    scratch, _ = retrieval.paths(config, 1)
    (scratch / "prepared.json").write_text(json.dumps({"config": config}))
    (scratch / trials).write_text("epoch_row,query_id\n0,trial-1\n")
    (scratch / splits).write_text("image_key,partition\ncat.jpg,test\n")
    monkeypatch.setattr(
        retrieval.np, "load", lambda *args, **kwargs: SimpleNamespace(shape=(16740, 512))
    )

    _, _, records, stimuli, _ = retrieval.load_prepared(config, 1)
    assert records.query_id.tolist() == ["trial-1"]
    assert stimuli.partition.tolist() == ["test"]


def test_editbench_uses_configured_release_and_pair_table(tmp_path, monkeypatch):
    import huggingface_hub

    settings = editbench_gallery.read_json(editbench_gallery.DEFAULT_CONFIG)
    settings["dataset"] = dict(
        repository="example/edits", revision="published", edit_pairs="pairs.jsonl"
    )
    config = tmp_path / "edited_images.json"
    config.write_text(json.dumps(settings))
    edit = dict(
        source_image_path="data/images/source.png",
        edited_image_path="data/images/edit.png",
        concept_id="00001",
        raw_concept="animal",
    )

    def fetch(repo_id, repo_type, revision, filename, local_dir, token):
        assert (repo_id, repo_type, revision, token) == (
            "example/edits",
            "dataset",
            "published",
            False,
        )
        dest = local_dir / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(edit) if filename == "pairs.jsonl" else "")

    download = Mock(side_effect=fetch)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    for _ in range(2):
        editbench_gallery.fetch_gallery(tmp_path, config=config)
    assert [call.kwargs["filename"] for call in download.call_args_list] == [
        "pairs.jsonl",
        "data/images/edit.png",
        "data/images/source.png",
    ]


def test_clip_image_rows_use_configured_split_sizes_and_order(tmp_path):
    settings = json.loads(clip_features.DEFAULT_CONFIG.read_text())
    settings["metadata_file"] = "images.npy"
    settings["splits"] = [
        {"name": "test", "folder": "test_images", "count": 1},
        {"name": "train", "folder": "training_images", "count": 1},
    ]
    config = tmp_path / "feature_settings.json"
    config.write_text(json.dumps(settings))
    np.save(
        tmp_path / "images.npy",
        {
            "test_img_concepts": ["tiger"],
            "test_img_files": ["2.jpg"],
            "train_img_concepts": ["tiger"],
            "train_img_files": ["7.jpg"],
        },
    )
    rows = clip_features.image_rows(tmp_path, config)
    assert [r["image_key"] for r in rows] == [
        "test_images/tiger/2.jpg",
        "training_images/tiger/7.jpg",
    ]


def test_local_snapshot_name_matches_prior_release_without_a_download(monkeypatch):
    import huggingface_hub

    lookup = Mock(return_value="/cache/snapshots/recorded-version")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lookup)
    assert clip_features.cached_revision_matches(
        "example/model", "main", "recorded-version"
    )
    assert not clip_features.cached_revision_matches(
        "example/model", "main", "different-version"
    )
    assert all(call.kwargs["local_files_only"] for call in lookup.call_args_list)
