"""Exercise the shared encoder protocol on CPU, including actual spawned IPC."""

from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pipe

import pytest

torch = pytest.importorskip("torch")

from deploy.runpod.shared_sam3 import Client, dispatch, worker


def test_spawned_scorer_imports_its_own_web_modules(tmp_path):
    web = tmp_path / "frc-1" / "web"
    web.mkdir(parents=True)
    (web / "database.py").write_text("LANE = 'second'")
    (web / "app.py").write_text(
        "import os, database\n"
        "from pathlib import Path\n"
        "from deploy.runpod import shared_sam3\n"
        "assert shared_sam3.client is not None\n"
        "Path('started').write_text(database.LANE + os.environ['FRC_PORT'])\n"
    )
    ctx = torch.multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=worker, args=(1, tmp_path / "frc", tmp_path, None, {}, None, (), ())
    )
    proc.start()
    try:
        proc.join(timeout=30)
        assert proc.exitcode == 0, (tmp_path / "server-8005.log").read_text()
        assert (web.parent / "started").read_text() == "second8005"
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join()


def _slot():
    parent, child = Pipe()
    image = torch.empty(1, 3, 4, 4)
    outputs = [torch.empty_like(image) for _ in range(3)]
    return parent, Client(child, {}, image, outputs, ())


def _encode(batch):
    return [batch * n for n in (2, 3, 4)]


def test_batch_routes_out_of_order_and_preserves_cache():
    lanes = [_slot() for _ in range(4)]
    slots = {p: (c.image, c.outputs) for p, c in lanes}
    with ThreadPoolExecutor(4) as pool:
        futures = {
            i: pool.submit(lanes[i][1], torch.full((1, 3, 4, 4), float(i + 1)))
            for i in (2, 1, 3, 0)
        }
        assert all(p.poll(3) for p in slots)
        assert dispatch(slots, _encode) == 4
        for i, future in futures.items():
            features, _ = future.result(3)
            assert [x.unique().item() for x in features] == [
                (i + 1) * k for k in (2, 3, 4)
            ]
        again = pool.submit(lanes[0][1], torch.zeros_like(lanes[0][1].image))
        assert dispatch(slots, _encode, window_s=0.001) == 1
        assert again.result(3)[0][0].sum() == 0
        assert futures[0].result()[0][0].unique().item() == 2


def test_reject_mismatched_sequence_and_shapes():
    pipe, client = _slot()
    with pytest.raises(ValueError, match="shape"):
        client(torch.zeros(1))
    pipe.send(42)
    with pytest.raises(RuntimeError, match="timed out"):
        client(torch.zeros_like(client.image))
    with pytest.raises(ValueError, match="batch size"):
        dispatch(
            {pipe: (client.image, client.outputs)}, lambda b: [b.repeat(2, 1, 1, 1)]
        )


def _child(pipe, weights, image, outputs):
    client = Client(pipe, weights, image, outputs, ())
    model = torch.nn.Linear(1, 1, bias=False)
    client.bind(model)
    assert not model.weight.requires_grad
    values, _ = client(torch.full_like(image, float(model.weight.item())))
    pipe.send([f.unique().item() for f in values])


def test_spawn_shares_parameters_and_buffers():
    ctx = torch.multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    image = torch.empty(1, 3, 4, 4)
    outputs = [torch.empty_like(image) for _ in range(3)]
    proc = ctx.Process(
        target=_child, args=(child, {"weight": torch.tensor([[7.0]])}, image, outputs)
    )
    proc.start()
    child.close()
    try:
        assert parent.poll(45)
        assert dispatch({parent: (image, outputs)}, _encode) == 1
        assert parent.poll(5) and parent.recv() == [14, 21, 28]
        proc.join(timeout=15)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("length", [1, 3, 4, 6, 7, 8, 10, 21])
def test_predictive_order_tail_and_storage(monkeypatch, reverse, length):
    from types import SimpleNamespace

    from deploy.runpod import shared_sam3

    monkeypatch.setattr(shared_sam3, "features", lambda m, b: (_encode(b), []))
    calls = []
    pipe = SimpleNamespace(send=calls.append)
    client = shared_sam3.PredictiveClient(pipe, {}, None, (), ())
    model = SimpleNamespace(device="cpu")
    images = torch.arange(length).reshape(length, 1, 1, 1)
    state = {"input_batch": SimpleNamespace(img_batch=images)}
    indices = range(length - 1, -1, -1) if reverse else range(length)
    saved = []
    for i in indices:
        features, _ = client.frame(model, state, i, reverse)
        saved.append(features[0])
        assert len(state["_frc_lookahead"][2]) <= 6
    assert [x.item() for x in saved] == [2 * i for i in indices]
    assert calls == [4] * (length // 4) + ([length % 4] if length % 4 else [])


def test_predictive_handles_seeks_and_concurrent_sessions(monkeypatch):
    from types import SimpleNamespace

    from deploy.runpod import shared_sam3

    monkeypatch.setattr(shared_sam3, "features", lambda m, b: (_encode(b), []))
    client = shared_sam3.PredictiveClient(
        SimpleNamespace(send=lambda n: None), {}, None, (), ()
    )
    model = SimpleNamespace(device="cpu")

    def track(offset):
        images = torch.arange(18).reshape(18, 1, 1, 1) + offset
        state = {"input_batch": SimpleNamespace(img_batch=images)}
        for i, rev in [
            (6, False),
            (7, False),
            (4, True),
            (3, True),
            (4, False),
            (16, False),
            (16, True),
            (15, True),
        ]:
            levels, _ = client.frame(model, state, i, rev)
            assert [x.item() for x in levels] == [(i + offset) * k for k in (2, 3, 4)]

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(track, [100, 200]))


def test_temporal_selection_matches_installed_sam3_after_refinement():
    from types import SimpleNamespace

    from deploy.runpod.temporal_sam3 import install_temporal_cache
    from web.field import sam3_tracker  # noqa: F401 - install SAM 3 platform shims

    base = pytest.importorskip("sam3.model.sam3_tracker_base").Sam3TrackerBase
    tracker = SimpleNamespace(
        training=False,
        device="cpu",
        max_obj_ptrs_in_encoder=5,
        mf_threshold=0.01,
        use_memory_selection=True,
        sam_prompt_encoder=SimpleNamespace(get_dense_pe=lambda: torch.ones(2)),
        _get_tpos_enc=lambda pos, device, maximum, dummy: torch.tensor(pos),
    )
    install_temporal_cache(tracker)
    history = {
        i: {"eff_iou_score": torch.tensor([0, 0.01, 0.02, 0.5, -1][i % 5])}
        for i in range(21)
        if i % 8
    }
    history[3] = {}
    for reverse in [False, True]:
        for i in range(21):
            for stride in [1, 2, 3]:
                args = ({"non_cond_frame_outputs": history}, reverse, i, 21, stride)
                assert tracker.frame_filter(*args) == base.frame_filter(tracker, *args)
            history[i] = {"eff_iou_score": torch.tensor(float(i % 2))}
    assert tracker._frc_cache_counts()["selection"]["hits"] > 0
    assert (
        tracker.sam_prompt_encoder.get_dense_pe()
        is tracker.sam_prompt_encoder.get_dense_pe()
    )
    assert tracker._get_tpos_enc([1, 2], "cpu") is tracker._get_tpos_enc((1, 2), "cpu")


@pytest.mark.parametrize("order", [range(2, 15), range(17, 4, -1), range(5, 6)])
@pytest.mark.parametrize("lead", [1, 2])
def test_adaptive_respects_window_and_standalone_prompts(monkeypatch, order, lead):
    from types import SimpleNamespace

    from deploy.runpod import shared_sam3
    from deploy.runpod.temporal_sam3 import install_window

    batches = []

    def encode(model, images):
        batches.append(images.flatten().tolist())
        return _encode(images), []

    monkeypatch.setattr(shared_sam3, "features", encode)
    client = shared_sam3.AdaptiveClient(
        SimpleNamespace(send=lambda n: None), {}, None, (), ()
    )
    state = {
        "input_batch": SimpleNamespace(img_batch=torch.arange(20).reshape(20, 1, 1, 1))
    }

    client.lead = lead

    def stream(st, **kwargs):
        for i in order:
            yield client.frame(model, st, i, order.step < 0)[0][0].item()

    model = SimpleNamespace(
        device="cpu",
        propagate_in_video=stream,
        _get_processing_order=lambda *a: (order, None),
    )
    install_window(model)
    assert client.frame(model, state, 1, False)[0][0].item() == 2
    assert batches == [[1]]
    values = []
    for v in model.propagate_in_video(state):
        assert "_frc_window" not in state
        values.append(v)
    assert values == [2 * i for i in order]
    assert [i for batch in batches[1:] for i in batch] == list(order)
    assert not state["_frc_future"]


def test_temporal_attention_preserves_rotations_and_pointer_tail():
    from types import SimpleNamespace

    from deploy.runpod.attention_sam3 import install_attention
    from web.field import sam3_tracker  # noqa: F401

    attention = pytest.importorskip("sam3.sam.transformer").RoPEAttention
    layer = attention(
        embedding_dim=32,
        num_heads=1,
        kv_in_dim=16,
        rope_k_repeat=True,
        feat_sizes=[4, 4],
    ).eval()
    layer.freqs_cis = layer.freqs_cis.cpu()
    tracker = SimpleNamespace(
        training=False, device="cpu", transformer=SimpleNamespace(encoder=layer)
    )
    q = torch.randn(1, 16, 32)
    k = torch.randn(1, 51, 16)
    v = torch.randn_like(k)
    inputs = [x.clone() for x in (q, k, v)]
    with torch.inference_mode():
        expected = layer(q, k, v, num_k_exclude_rope=3)
        stats = install_attention(tracker)
        got = layer(q, k, v, num_k_exclude_rope=3)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        assert stats["calls"] == 1
    assert all(torch.equal(x, y) for x, y in zip(inputs, (q, k, v), strict=True))


def test_memory_decisions_wait_on_exact_score_and_threshold():
    from unittest.mock import Mock

    from deploy.runpod.temporal_sam3 import MemoryDecisions

    cache = MemoryDecisions()
    score = torch.tensor(0.75)
    ready = Mock()
    ready.query.return_value = False
    cache.pending[score, 0.5] = torch.tensor(True), ready
    assert not cache.read(score, 0.8)
    assert not cache.read(torch.tensor(0.3), 0.5)
    ready.synchronize.assert_not_called()
    assert cache.read(score, 0.5)
    ready.synchronize.assert_called_once()
    assert not cache.pending
    assert cache.stats["waited"] == 1
