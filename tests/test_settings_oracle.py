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


def test_all_legacy_server_routes_are_registered():
    """Route coverage is separate from the HTTP and WebSocket behavior tests."""
    import ast
    import re
    from pathlib import Path

    from web import job_config

    archived = Path(job_config.__file__).parent
    expected = set()
    for name, prefix in [("app.py", ""), ("scouting/api.py", "/api/scouting")]:
        for node in ast.parse((archived / name).read_text()).body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call) or not isinstance(
                    decorator.func, ast.Attribute
                ):
                    continue
                method = decorator.func.attr
                if method not in {
                    "get",
                    "post",
                    "put",
                    "delete",
                    "patch",
                    "websocket",
                    "head",
                }:
                    continue
                path = prefix + ast.literal_eval(decorator.args[0])
                # The exchange upgrades this GET to a WebSocket. The field
                # drawing handler validates the .jpg suffix inside the route.
                if method == "websocket":
                    method = "get"
                if path == "/api/field2d/{name}.jpg":
                    path = "/api/field2d/{image}"
                expected.add((method, re.sub(r"\{[^}]+\}", "{}", path)))

    host = Path(__file__).resolve().parents[1] / "web/host"
    actual = {
        (method.lower(), re.sub(r"\{[^}]+\}", "{}", path))
        for source in host.glob("*.blood")
        if not source.name.startswith(("annotate", "boxes"))
        for method, path in re.findall(
            r'b\.add\(\.(\w+),\s*"([^"]+)"', source.read_text()
        )
    }
    assert len(expected) == 102
    assert expected <= actual
