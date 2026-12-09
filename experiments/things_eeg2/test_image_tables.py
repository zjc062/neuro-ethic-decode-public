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
    monkeypatch.setattr(clip_features, "image_rows", lambda dataset: [row])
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
    edits = tmp_path / editbench_gallery.RELEASED_EDIT_PAIRS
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
                "dataset_revision": editbench_gallery.REVISION,
                "normalization": "L2",
                "preprocessing": "Native RGB PIL images with the checkpoint image processor",
            }
        )
    )
    (gallery / "privileged_category_oracle.json").write_text("{}")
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
