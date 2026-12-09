import torch
from torch.torch_version import TorchVersion

from . import recovery


def test_recovered_target_bundle_preserves_trial_order_and_vectors(tmp_path):
    ids = [17, 4, 129]
    features = torch.eye(3, dtype=torch.float32)
    historical = tmp_path / "archived.pt"
    recovered = tmp_path / "recovered.pt"
    torch.save(
        {
            "image_ids": ids,
            "features": features,
            "backend": {"torch": TorchVersion("2.5.1")},
        },
        historical,
    )

    recovery._copy_repaired(historical, recovered)

    bundle = torch.load(recovered, weights_only=True, map_location="cpu")
    assert bundle["image_ids"] == ids
    torch.testing.assert_close(bundle["features"], features, rtol=0, atol=0)
