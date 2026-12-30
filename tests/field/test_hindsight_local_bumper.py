from types import SimpleNamespace

from scripts.whole_match_local_bumper import edge_owner, exact, pixel_owner, within

BODY = {"main_box": [0, 0, 100, 100], "has_main_box": True, "color": "blue"}
READ = {"box": [20, 88, 80, 112], "color": "blue", "origin": 0}


def test_clipped_body():
    assert within(BODY["main_box"], READ["box"])
    assert not within(BODY["main_box"], [20, 102, 80, 119])
    assert not within(BODY["main_box"], [80, 88, 145, 112])
    assert not within(BODY["main_box"], [20, 1, 80, 9])


def test_unique_pixel_owner():
    assert pixel_owner([BODY], READ["box"], "blue") == 0
    assert pixel_owner([BODY], READ["box"], "red") is None
    assert pixel_owner([BODY, dict(BODY, color="unknown")], READ["box"], "blue") is None


def test_unambiguous_edge_only():
    n = SimpleNamespace(xy=(0, 0))
    p = {"xy": (0.72, 0)}
    assert edge_owner(p, READ, [BODY], [n]) == 0
    assert edge_owner(p, dict(READ, origin=1), [BODY], [n]) is None
    assert edge_owner(p, dict(READ, box=[20, 60, 80, 85]), [BODY], [n]) is None
    assert edge_owner({"xy": (0.81, 0)}, READ, [BODY], [n]) is None
    assert edge_owner(p, READ, [BODY, {}], [n, SimpleNamespace(xy=(1.6, 0))]) is None


def test_one_exact_raw_vote():
    roster = {"1234": "blue", "2345": "blue"}
    good = {"team": "1234", "text": "1234", "p": 0.97}

    def vote(*variants):
        return exact(dict(READ, variants=variants), roster)

    assert vote(good, dict(good, p=0.99))["p"] == 0.99
    assert vote(good, dict(good, team="2345")) is None
    assert vote(dict(good, text="123")) is None
    assert vote(dict(good, p=0.94)) is None
