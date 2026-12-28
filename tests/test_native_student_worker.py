"""Check the model boundary for the shared whole-match evidence pass."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from web import model_device
from web.model_worker import Models


def test_yolo_returns_one_result_per_source_panel(monkeypatch):
    panels = np.arange(4 * 5 * 7 * 3, dtype=np.uint8).reshape(4, 5, 7, 3)

    class Model:
        def __call__(self, images, **options):
            np.testing.assert_array_equal(images, panels)
            assert options == {"conf": 0.4, "imgsz": 640, "verbose": False}
            rows = []
            for i in range(len(images)):
                data = np.array([[i, 1, 5, 4, 0.75, 0]]) if i != 1 else np.empty((0, 6))
                boxes = SimpleNamespace(
                    data=SimpleNamespace(cpu=lambda data=data: data)
                )
                rows.append(SimpleNamespace(names={0: "blue_bumper"}, boxes=boxes))
            return rows

    monkeypatch.setattr(model_device, "best_device", lambda: "cpu")
    monkeypatch.setitem(
        sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: Model())
    )
    response = Models().predict(
        {
            "op": "detect",
            "weights": "local.pt",
            "options": {"batch_rows": 4, "conf": 0.4, "imgsz": 640, "verbose": False},
        },
        panels.reshape(-1, 7, 3),
    )
    assert response["names"] == {0: "blue_bumper"}
    assert [row[0][0] if row else None for row in response["batch_boxes"]] == [
        0,
        None,
        2,
        3,
    ]


def test_parseq_greedy_token_ids_preserve_roster_scores(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from web.students.parseq import PARSeq

    monkeypatch.setattr(model_device, "best_device", lambda: "cpu")
    config = {"embed_dim": 24, "enc_depth": 1, "enc_num_heads": 2, "dec_num_heads": 2}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        net = PARSeq(**config).eval()
    ckpt = tmp_path / "digits.pt"
    torch.save({"config": config, "state_dict": net.state_dict(), "rules": {}}, ckpt)
    tiles = np.random.default_rng(7).integers(
        0, 256, size=(3, 32, 128, 3), dtype=np.uint8
    )
    teams = ["001", "3128", "111"]
    worker = Models()
    header = {"op": "digit_scores", "weights": str(ckpt), "options": {"teams": teams}}
    frame = tiles.reshape(-1, 128, 3)
    original = worker.predict(header, frame)
    assert not original["digit_ids"]
    header["options"]["decode"] = True
    evidence = worker.predict(header, frame)
    assert evidence["logp"] == original["logp"]
    assert evidence["bias"] == original["bias"]
    with torch.inference_mode():
        pixels = torch.from_numpy(tiles).flip(-1).float().div_(255).sub_(0.5).div_(0.5)
        inputs = net.encode(pixels.permute(0, 3, 1, 2))
        tokens = torch.full((3, 1), net.tok.bos_id, dtype=torch.long)
        for _ in range(net.max_label_length):
            width = tokens.shape[1]
            mask = torch.ones((width, width), dtype=torch.bool).triu_(1)
            sequence = net.decode(tokens, inputs, mask, tgt_query_mask=mask)
            next_id = net.head(sequence[:, -1]).argmax(-1, keepdim=True)
            tokens = torch.cat((tokens, next_id), dim=1)
    assert evidence["digit_ids"] == tokens[:, 1:].tolist()
