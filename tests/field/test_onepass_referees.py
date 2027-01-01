"""What a raised arm of a referee means, from the seconds around it."""

import numpy as np
import pytest

from web.field.onepass import referee_net, referees

TIMES = np.arange(60) / 3


def arm(*ups, low=-4.0, high=5.0):
    """How sure an arm is up: high during each (from, to) in seconds."""
    return np.where(np.any([(TIMES >= a - 1e-6) & (TIMES <= b + 1e-6) for a, b in ups], 0), high, low) if ups else np.full(len(TIMES), low)


def test_an_arm_held_up_is_a_foul_signal():
    event, = referees.read(TIMES, arm((5, 6.4)))
    assert event["kind"] == "signal" and 4.5 <= event["from"] <= 5.5 and 6 <= event["to"] <= 7
    assert referees.read(TIMES, arm()) == []


def test_an_arm_that_swings_every_second_is_a_count():
    event, = referees.read(TIMES, arm(*((t, t + 0.34) for t in (4, 5.33, 6.67, 8))))
    assert (event["kind"], event["swings"]) == ("count", 4)
    assert event["from"] < 5 and event["to"] > 7.9


def test_two_swings_are_no_count_and_slow_ones_neither():
    assert all(e["kind"] == "signal" for e in referees.read(TIMES, arm((4, 4.7), (5.7, 6.4))))
    assert all(e["kind"] == "signal" for e in referees.read(TIMES, arm((3, 3.7), (7, 7.7), (11, 11.7), (15, 15.7))))


def test_a_foul_signal_after_a_count_is_still_seen():
    kinds = [e["kind"] for e in referees.read(TIMES, arm((3, 3.34), (4.33, 4.67), (5.67, 6), (12, 13.4)))]
    assert kinds == ["count", "signal"]


def test_a_lower_limit_finds_weaker_signals():
    weak = arm((5, 6.4), high=2.0)
    assert referees.read(TIMES, weak) == [] and len(referees.read(TIMES, weak, limit=1.5)) == 1


@pytest.mark.parametrize("n", [0, 1, 2])
def test_an_official_seen_for_a_moment(n):
    assert referees.read(TIMES[:n], np.full(n, -4.0)) == []


def test_the_picture_has_room_for_a_raised_arm():
    left, top, side = referee_net.window((100, 200, 160, 340))
    assert top < 200 - 0.25 * side and left + side / 2 == 130 and side >= 1.25 * 140


def stripes(wide=40, tall=60):
    return np.repeat(np.where((np.arange(wide) // 3) % 2, 235, 25)[None, :, None], tall, 0).repeat(3, 2).astype(np.uint8)


def test_who_is_dressed_like_an_official():
    assert referees.striped(stripes()) and not referees.striped(stripes().transpose(1, 0, 2))  # across is a sailor
    assert not referees.striped(np.full((60, 40, 3), 230, np.uint8))
    assert referees.yellow(np.full((60, 40, 3), (20, 200, 240), np.uint8)) and referees.yellow(np.full((60, 40, 3), (36, 70, 95), np.uint8))  # also in the dark
    assert not referees.yellow(np.full((60, 40, 3), (200, 235, 240), np.uint8))


class Finder:
    """Says where the one person in the test stands."""

    def __init__(self, box):
        self.box = box

    def predict(self, panel, **_):
        import torch

        boxes = self.box(panel)
        return [type("Seen", (), {"boxes": type("Boxes", (), {"xyxy": torch.tensor(np.array(boxes, np.float32).reshape(-1, 4)), "conf": torch.full((len(boxes),), 0.9)})})]


def watching(box, net):
    from queue import Queue
    from threading import Thread

    w = referees.Watch.__new__(referees.Watch)
    w.area, w.device, w.finder, w.net = (0, 0, 400, 300), "cpu", Finder(box), net
    w.people, w.done, w.held, w.cuts, w.golden, w.error, w.queue = [], [], [], [], [], None, Queue(maxsize=12)
    w.thread = Thread(target=w.work, daemon=True)
    w.thread.start()
    return w


def test_an_official_is_followed_and_read():
    picture = np.full((300, 400, 3), 120, np.uint8)
    picture[120:200, 170:230] = np.repeat(np.where((np.arange(60) // 3) % 2, 235, 25)[None, :, None], 80, 0).repeat(3, 2)

    class Net:
        seen = 0

        def look(self, pictures):
            n = np.arange(self.seen, self.seen + len(pictures))
            self.seen += len(pictures)
            return np.where((n >= 30) & (n < 35), 6.0, -5.0)

    w = watching(lambda p: [(160, 100, 240, 280)], Net())
    for i in range(300):  # half a minute
        w.tap(i, i * 6, picture)
    event, = w.finish(60.0)
    assert event["kind"] == "signal" and 8.5 < event["from"] < 9.6 and event["box"] == [160, 100, 240, 280]


@pytest.mark.parametrize("people, heard", [(1, 1), (3, 0)])
def test_one_in_yellow_is_the_head_referee_and_many_are_volunteers(people, heard):
    picture, boxes = np.full((300, 400, 3), 120, np.uint8), [(20 + 130 * k, 100, 100 + 130 * k, 280) for k in range(people)]
    for x0, y0, x1, y1 in boxes:
        picture[y0:y1, x0:x1] = (20, 200, 240)

    class Net:
        def look(self, pictures):
            return np.where(np.arange(len(pictures)) % 60 < 8, 6.0, -5.0)

    w = watching(lambda p: boxes, Net())
    for i in range(200):
        w.tap(i, i * 6, picture)
    assert bool(w.finish(60.0)) == bool(heard)


def test_an_official_who_takes_the_place_of_a_spectator_is_seen():
    """2026cur QM77: after a minute of somebody else the stripes never made up 40% of the whole time again."""
    plain = np.full((300, 400, 3), 120, np.uint8)
    dressed = plain.copy()
    dressed[120:200, 170:230] = np.repeat(np.where((np.arange(60) // 3) % 2, 235, 25)[None, :, None], 80, 0).repeat(3, 2)

    class Net:
        seen = 0

        def look(self, pictures):
            n = np.arange(self.seen, self.seen + len(pictures))
            self.seen += len(pictures)
            return np.where((n >= 30) & (n < 35), 6.0, -5.0)

    w = watching(lambda p: [(160, 100, 240, 280)], Net())
    for i in range(900):
        w.tap(i, i * 6, plain if i < 600 else dressed)
    event, = w.finish(60.0)
    assert 65 < event["from"] < 75


def test_an_official_the_finder_loses_is_looked_at_where_they_stood():
    """The finder loses people when they raise an arm."""
    picture, searches = np.full((300, 400, 3), 120, np.uint8), iter(range(1000))
    picture[120:200, 170:230] = np.repeat(np.where((np.arange(60) // 3) % 2, 235, 25)[None, :, None], 80, 0).repeat(3, 2)

    class Net:
        seen = 0

        def look(self, pictures):
            n = np.arange(self.seen, self.seen + len(pictures))
            self.seen += len(pictures)
            return np.where((n >= 31) & (n < 36), 6.0, -5.0)

    w = watching(lambda p: [] if 10 <= next(searches) < 13 else [(160, 100, 240, 280)], Net())
    for i in range(300):
        w.tap(i, i * 6, picture)
    assert len(w.finish(60.0)) == 1


def test_a_broken_step_is_told_and_never_blocks():
    w = watching(lambda p: 1 / 0, None)
    for i in range(300):
        w.tap(i, i * 6, np.zeros((300, 400, 3), np.uint8))
    with pytest.raises(ZeroDivisionError):
        w.finish(60.0)
