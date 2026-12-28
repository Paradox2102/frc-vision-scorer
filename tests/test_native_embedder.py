"""DINO model bindings checked with local CPU tensors and no hub access."""

import sys
from types import SimpleNamespace

import pytest

from web import model_device
from web.model_worker import Models


@pytest.mark.parametrize("name", ["timm/fixture", "fixture/dino"])
def test_dino_transforms_unpadded_rgb_and_normalizes_cls(monkeypatch, name):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(model_device, "best_device", lambda: "cpu")
    received = []

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))

        def forward_features(self, x):
            assert not self.training and not torch.is_grad_enabled()
            assert x.dtype == self.weight.dtype and x.shape == (2, 3)
            # Deliberately make patch averages disagree with the CLS token.
            return x.new_tensor([[[3, 4], [99, 0]], [[0, 6], [99, 0]]])

        def forward(self, pixel_values):
            assert name == "fixture/dino", "timm should not use the pooled head"
            return SimpleNamespace(last_hidden_state=self.forward_features(pixel_values))

    def pixels(rgb):
        image = np.asarray(rgb)
        received.append((image.shape, image[0, 0].tolist()))
        return torch.tensor(image[0, 0].tolist())

    if name.startswith("timm/"):
        pytest.importorskip("PIL.Image")

        def transform(crop_pct, is_training):
            assert crop_pct == 0.875 and not is_training
            return pixels

        def model(path, pretrained, num_classes):
            assert path == name and pretrained and num_classes == 0
            return Network()

        module = SimpleNamespace(
            create_model=model,
            data=SimpleNamespace(
                resolve_model_data_config=lambda net: {"crop_pct": 0.875},
                create_transform=transform,
            ),
        )
        monkeypatch.setitem(sys.modules, "timm", module)
    else:

        class Batch(dict):
            def to(self, device, dtype):
                return {"pixel_values": self["pixel_values"].to(device, dtype)}

        def processor(images, return_tensors):
            assert return_tensors == "pt"
            return Batch(pixel_values=torch.stack([pixels(im) for im in images]))

        module = SimpleNamespace(
            AutoModel=SimpleNamespace(from_pretrained=lambda path: Network()),
            AutoImageProcessor=SimpleNamespace(from_pretrained=lambda path: processor),
        )
        monkeypatch.setitem(sys.modules, "transformers", module)

    models = Models()
    frame = np.zeros((24, 17, 3), np.uint8)
    frame[:10, :11] = [10, 20, 30]
    frame[10:] = [40, 50, 60]
    opts = {"dinov3": True}
    models.predict({"op": "embed_spec", "weights": name, "options": opts}, frame)
    assert not received
    opts["shapes"] = [[11, 10], [17, 14]]
    result = models.predict({"op": "embed", "weights": name, "options": opts}, frame)
    assert received == [((10, 11, 3), [30, 20, 10]), ((14, 17, 3), [60, 50, 40])]
    np.testing.assert_allclose(result["vectors"], [[0.6, 0.8], [0.0, 1.0]])
