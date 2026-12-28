"""Check all fields and aliases against the pinned pre-retirement scorer."""

from tests.test_native_host import native_server  # noqa: F401


def test_settings_reference(native_server, monkeypatch):
    from web import job_config

    client, _ = native_server
    monkeypatch.setattr(job_config, "_runtime_overrides", {})
    for knob in job_config.KNOBS:
        for key in [knob.env, *knob.env_aliases]:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SAM3_TRACK_FPS", "6")
    before = client.get("/api/settings").json()
    assert before == {"knobs": job_config.describe_knobs()}
    for name, val in [("sam2_track_fps", 12), ("team_reader", "jev")]:
        changed = client.post("/api/settings", json={"name": name, "value": val})
        assert changed.status_code == 200
        job_config.set_runtime_override(name, val)
        expected = job_config.describe_knobs()
        assert changed.json()["knob"] in expected
        assert client.get("/api/settings").json() == {"knobs": expected}
