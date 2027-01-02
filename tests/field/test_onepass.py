"""One-pass engine pieces that need no GPU, video or trained weights."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from scripts.onepass import few_tags
from scripts.onepass.only_2026 import allowed
from web.field.field_model import FieldModel
from web.field.onepass import credit
from web.field.onepass.shots import ShotNet, rates


def test_a_volley_starts_high_and_ends_low():
    rate = np.array([0, 0.4, 0.6, 0.4, 0.3, 0.2, 0.4])
    assert credit.spells(rate).tolist() == [False, False, True, True, True, False, False]


def test_balls_are_counted_where_the_running_total_passes_each_half():
    rate, times = np.array([0.5, 0.5, 1.0, np.nan, 1.0]), np.arange(5) / 10
    assert credit.balls(rate, times, np.ones(5, bool)) == pytest.approx([0.0, 0.2, 0.4])
    assert credit.balls(rate, times, np.zeros(5, bool)) == []


def test_shot_network_ignores_cameras_that_do_not_see_the_robot():
    net = ShotNet().eval()
    z, seen = torch.randn(1, 48, 3, 128), torch.zeros(1, 48, 3)
    seen[..., 1] = 1
    with torch.no_grad():
        a = net.follow(z, seen)
        z[:, :, 0] = 100.0  # the main camera is marked unseen, so this must not matter
        b = net.follow(z, seen)
    assert torch.allclose(a, b)


def test_shot_rates_are_unknown_without_a_view():
    out = rates(ShotNet().eval(), {"254": [(3, 2, np.zeros(128, np.float32))], "2102": []}, 20)
    assert np.isfinite(out["254"][3]).all() and np.isnan(out["254"][4]).all() and np.isnan(out["2102"]).all()


@pytest.mark.parametrize(("name", "keep"), [
    ("hz_2026cur_qm5_f005304.jpg", True), ("aug_comb_00800_hz_2026utwv_qm1_f004956.jpg", True), ("ch_corner_right_005226_0.jpg", True),
    ("mv_2025hop_qm3_main_f00120.jpg", False), ("aug_occ_00012_mv_2025cur_qm1_main_f0.jpg", False),
    ("bumper_equip_0061_jpg.rf.7112aeb12026769e71563.jpg", False), ("rf_frc_train_358_jpg.rf.2faae.jpg", False)])
def test_only_proven_2026_pictures_train_the_generalisation_detector(name, keep):
    assert allowed(name) is keep


def test_tag_matching_recovers_a_known_camera():
    """Draw the 2025 reef end through a known lens, blur it as a broadcast does, and solve it again."""
    fm, size = FieldModel.load("2025-reefscape-welded"), (955, 435)
    R = np.array([[0, 1.0, 0], [0.30, 0, -0.954], [-0.954, 0, -0.30]])  # looks along -x and down, right-handed
    R = np.stack([np.cross(R[1], R[2]), R[1], R[2]])
    at = np.array([8.4, 4.05, 2.1])
    p = np.concatenate([[650, 5, -8, -0.25], cv2.Rodrigues(R)[0].ravel(), -R @ at])
    picture = np.full((size[1], size[0]), 120, np.uint8)
    facing = {t: c for t, (c, area) in few_tags.expected(p, fm, size).items() if area < 0}
    for tag, corners in facing.items():
        art, H = few_tags.template(tag), cv2.getPerspectiveTransform(few_tags.SQUARE, corners.astype(np.float32))
        mask = cv2.warpPerspective(np.full_like(art, 255), H, size)
        picture = np.where(mask > 127, cv2.warpPerspective(art, H, size, flags=cv2.INTER_AREA), picture)
    picture = cv2.cvtColor(cv2.GaussianBlur(picture, (0, 0), 0.6), cv2.COLOR_GRAY2BGR)
    cal, report = few_tags.solve(picture, fm)
    assert report["status"] == "ready", report
    assert np.linalg.norm(np.array(report["camera_at"]) - at) < 0.15
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    for tag, corners in facing.items():
        assert [t for t in fm.tags if few_tags.is_tag(t, corners, grey, fm.tags)] in ([tag], [])  # never another tag
    assert few_tags.is_tag(21, facing[21], grey, fm.tags) and not few_tags.is_tag(21, facing[21][[1, 0, 3, 2]], grey, fm.tags)  # nor its mirror image


def box_look(degrees):
    """A sharp answer relative to the line of sight, the same for all four sides."""
    from web.field.onepass import heading

    away = (np.arange(heading.SIDE) * heading.STEP - degrees + 45) % 90 - 45
    return -0.5 * (away / 6) ** 2


def box_error(got, truth):
    return np.abs((np.degrees(got) - truth + 45) % 90 - 45)


def test_box_angles_from_two_cameras_agree_on_the_field():
    from web.field.onepass import heading

    truth, count = np.linspace(20, 200, 60), 60  # through two quarter turns
    looks = [(t, heading.turned(box_look(truth[t] - b), np.radians(b))) for t in range(count) for b in (75.0, -140.0) if not 20 <= t < 26]
    got, sure = heading.follow(looks, count)
    assert box_error(got, truth).max() < 6 and sure.min() > 0.4 and np.abs(got).max() <= np.pi / 4
    # One wrong picture does not turn the robot.
    odd = [(t, heading.turned(box_look(40 if t == 30 else 0), 0.0)) for t in range(count)]
    assert box_error(heading.follow(odd, count)[0], 0).max() < 10
    far, none = heading.follow([(0, box_look(0))], count)
    assert np.isnan(far[20:]).all() and not none[20:].any()
    assert heading.follow([(t, np.zeros(heading.SIDE)) for t in range(count)], count)[1].max() < 0.02  # a picture that says nothing


def test_which_side_gets_the_vote_does_not_matter():
    import torch

    from web.field.onepass import heading

    class Net(torch.nn.Module):
        def __init__(self, side):
            super().__init__()
            self.side, self.one = side, torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, tilt):
            out = torch.zeros(len(x), heading.BINS)
            out[:, 7 + self.side * heading.SIDE] = 9.0
            return out

    tiles = [np.zeros((heading.H, heading.W, 3), np.uint8)] * 3
    rows = [heading.look(Net(k), tiles, [0.3] * 3) for k in range(4)]
    assert rows[0].shape == (3, heading.SIDE) and (rows[0].argmax(1) == 7).all()
    assert all(np.allclose(r, rows[0], atol=1e-5) for r in rows)
    assert np.allclose(np.exp(rows[0]).sum(1), 1, atol=1e-5)


def test_a_drawn_box_turns_the_short_way():
    from web.field.onepass import layers

    n = 80
    truth = np.radians(np.linspace(0, 200, n))
    folded = (truth + np.pi / 4) % (np.pi / 2) - np.pi / 4
    times, track = np.arange(n) / 10, np.c_[np.linspace(3, 6, n), np.full(n, 4.0)]
    track[40:] += 5  # a jump no robot can make: two parts
    _, _, face = layers.flowing(times, track, np.ones(n, bool), folded, np.ones(n))
    assert np.abs(np.degrees(np.diff(face))).max() < 10
    assert box_error(face, np.degrees(truth)).max() < 4


def test_lens_check_tells_a_nudged_camera_from_a_changed_lens():
    from web.field.calibration import CameraCalibration
    from web.field.field_model import FieldModel
    from web.field.onepass import lens_check

    fm, size, rng = FieldModel.load("2026-rebuilt-welded"), (1920, 720), np.random.default_rng(3)
    eye, target = np.array([8.27, -7.5, 5.5]), np.array([8.27, 3.5, 0.0])
    ahead = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(ahead, right), ahead])

    def camera(f, k1, k2, shift=(0, 0, 0)):
        return CameraCalibration(K=np.array([[f, 0, 960.0], [0, f, 380], [0, 0, 1]]), D=np.array([k1, k2, 0, 0, 0.0]), rvec=cv2.Rodrigues(R)[0],
                                 tvec=(-R @ (eye + shift)).reshape(3, 1), image_size=size, field_season=fm.season, mode="pinhole")

    def seen(cal):
        out = {}
        for i in fm.tags:
            uv = np.array([cal.field_to_image(p) for p in fm.tag_corners_3d(i)])
            if (uv > 5).all() and (uv < np.array(size) - 5).all():
                out[i] = uv + rng.normal(0, 0.3, uv.shape)
        return out

    stored = camera(1150, -0.05, 0.0)
    assert len(seen(stored)) >= lens_check.MIN_TAGS
    assert lens_check.misfit(stored, seen(stored), fm) < 0.02
    nudged, zoomed = camera(1150, -0.05, 0.0, (0.3, 0.1, 0.0)), camera(1200, -0.22, 0.05)
    found = lens_check.compare(seen(nudged), fm, stored, size)
    assert found.verdict == "same" and np.allclose(found.calibration.K, stored.K)
    assert np.linalg.norm(found.calibration.camera_center - nudged.camera_center) < 0.1
    found = lens_check.compare(seen(zoomed), fm, stored, size)
    assert found.verdict == "changed" and found.held_px > 3 * found.free_px
    spot = np.array(found.calibration.image_to_field(zoomed.field_to_image((3.0, 6.0, 0.0))))
    assert np.linalg.norm(spot - (3.0, 6.0)) < 0.15
    few = dict(list(seen(zoomed).items())[:3])
    assert lens_check.compare(few, fm, stored, size).calibration is None


def test_scoreboard_flow_spreads_balls_and_drops_climbs():
    from web.field.onepass.shots import flow

    score = np.zeros(100)
    score[30:] = 12  # twelve balls since the reading a second ago
    score[60:] = 42  # a climb
    score[80:] = 41  # a misread that goes back
    got = flow(score)
    assert abs(got.sum() - 12) < 1e-4 and got[:20].sum() == 0 and got[31:].sum() == 0 and got.max() < 1.3


def test_shot_network_with_a_scoreboard_starts_as_without():
    import torch

    from web.field.onepass.shots import TeamShotNet

    torch.manual_seed(1)
    plain, board = TeamShotNet().eval(), TeamShotNet(board=True).eval()
    board.load_state_dict(plain.state_dict(), strict=False)
    z, seen, spots = torch.randn(1, 6, 50, 3, 128), torch.ones(1, 6, 50, 3), torch.rand(1, 6, 50, 2) * 8
    sides, scored = torch.tensor([[1.0, 1, 1, -1, -1, -1]]), torch.rand(1, 6, 50)
    scored[:, 3:] = float("nan")
    with torch.no_grad():
        assert torch.allclose(plain.follow(z, seen, spots, sides), board.follow(z, seen, spots, sides, scored), atol=1e-5)


def test_a_turned_camera_is_used_from_where_it_came_to_rest():
    from web.field.onepass import lens_check

    rng = np.random.default_rng(5)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (420, 760, 3), np.uint8), (0, 0), 4)
    scene = cv2.normalize(scene, None, 0, 255, cv2.NORM_MINMAX)
    still, turned = scene[20:380, 40:680].copy(), scene[32:392, 70:710].copy()
    robot = still.copy()
    robot[120:, 200:460] = (30, 30, 200)  # fills a good part of the view, but the camera did not move
    times = list(range(10))
    assert lens_check.settled(times, [turned, turned, *[still] * 8])[0] == 2
    assert lens_check.settled(times, [still, robot, *[still] * 5, robot, still, still])[0] == 0


def test_no_robot_scores_more_than_it_shot():
    from web.field.onepass import points

    rng = np.random.default_rng(4)
    ticks, delay = 1500, 27
    rates = {t: np.zeros(ticks) for t in ("1", "2", "3", "4", "5", "6")}
    roster = {t: "red" if t in "123" else "blue" for t in rates}
    truth, score = dict.fromkeys(rates, 0), {"red": np.zeros(ticks), "blue": np.zeros(ticks)}
    for t, accuracy in zip(rates, (0.95, 0.6, 0.85, 0.9, 0.7, 0.8), strict=True):
        for start in rng.integers(50, 1350, 5):
            rates[t][start:start + 40] += 0.8  # eight a second for four seconds
            for s in range(start, start + 40):
                if rng.random() < 0.8 * accuracy:
                    score[roster[t]][min(ticks - 1, s + delay + int(rng.normal(0, 3)))] += 1
                    truth[t] += 1
    score["red"][700] += 15  # a foul while nobody shoots
    rates["1"][660:720] = rates["2"][660:720] = rates["3"][660:720] = 0
    total = {s: np.cumsum(v)[np.arange(ticks) // 5 * 5] for s, v in score.items()}
    found, seen = points.credit(rates, [{s: int(total[s][i]) for s in total} for i in range(ticks)], roster)
    assert abs(seen - delay) <= 6
    assert (15 in [p for _, p in found["red"]["other"]]) and not found["blue"]["other"]
    for side in found.values():
        for t, given in zip(side["teams"], side["given"].sum(1), strict=True):
            assert given <= rates[t].sum() + 1e-6
            assert abs(given - truth[t]) < 0.25 * rates[t].sum()


def test_points_while_the_hub_is_closed_are_not_balls():
    from web.field.onepass import points

    left = np.linspace(140, 0, 1400)
    shift = np.where((left <= 130) & (left > 30), (130 - left) // 25, -1)
    red, blue = (np.where((shift < 0) | (shift % 2 == k), 0.3, 0.0) for k in (0, 1))
    hubs = points.open_hubs(left, {"red": red, "blue": blue})
    assert not hubs["blue"][np.abs(left - 115).argmin()] and hubs["red"][np.abs(left - 115).argmin()]
    assert hubs["blue"][np.abs(left - 95).argmin()] and hubs["red"][np.abs(left - 20).argmin()]
    assert points.open_hubs(left, {"red": red + 0.3, "blue": blue + 0.3}) is None  # another year's game


def test_ball_counter_is_found_on_either_side_and_read_before_the_slash():
    from web.field.onepass import ball_counter

    # The icon and number cut from four broadcasts: blurred, another font, plain, and a playoff without a slash.
    tiles = np.split(cv2.imread(str(Path(__file__).parents[1] / "data/ball_counters_2026.png")), 4)
    assert [ball_counter.read(t[:, 44:]) for t in tiles] == [354, 134, 22, 82]
    picture = np.full((1080, 1920, 3), 60, np.uint8)
    picture[68:112, 38:232], picture[900:944, 1692:1886] = tiles[0], tiles[1]  # red on the left, blue low on the right
    bars = ball_counter.locate([picture] * 3)
    assert abs(bars["red"][0] - 82) <= 2 and abs(bars["blue"][0] - 1736) <= 2 and abs(bars["blue"][1] - 900) <= 2
    assert ball_counter.locate([np.full((1080, 1920, 3), 60, np.uint8)] * 3) is None


def test_ball_count_never_goes_back_or_leaps():
    from web.field.onepass import ball_counter

    assert ball_counter.settle([None, 3, 3, 71, 3, 4, None, 4, 5, 5, 5]).tolist() == [0, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5]


def test_fuel_document_with_the_ball_counter():
    from web.field.onepass import credit

    fps, count = 30.0, 1700
    roster = {"1": "red", "2": "red", "3": "red", "4": "blue", "5": "blue", "6": "blue"}
    frames = [{"frame_num": 3 * i, "robots": [{"team_number": t, "field_pos": [12.0 if s == "red" else 4.0, 1.0 + int(t)], "state": "visible"}
                                              for t, s in roster.items()]} for i in range(count)]
    periods = [{"label": "auto", "start_frame": 0, "end_frame": 600, "start_seconds": 20, "end_seconds": 0},
               {"label": "teleop", "start_frame": 690, "end_frame": 4890, "start_seconds": 140, "end_seconds": 0}]
    rates = {t: np.zeros((count, 2)) for t in roster}
    rates["1"][50:90, 0] = 0.6  # 24 balls, 20 go in
    counter = [{"red": int(np.clip((i - 77) // 2, 0, 20)), "blue": 0} for i in range(count)]
    scores = [{"red": c["red"] + 15 * (i > 400), "blue": 0} for i, c in enumerate(counter)]  # and a foul
    doc = credit.document(rates, frames, scores, roster, periods, fps, ids={"meta": {}}, counter=counter)
    points = doc["point_attribution"]
    assert points["robots"]["1"]["total_points"] > 17 and points["alliance_totals"]["red"]["non_fuel_ignored"] == 15
    assert doc["balls_scored"][-1][1:] == [20, 0]
    plain = credit.document(rates, frames, scores, roster, periods, fps, ids={"meta": {}})
    assert plain["balls_scored"] is None and plain["point_attribution"]["robots"]["1"]["total_points"] > 15


def test_coral_moment_is_open_when_nobody_saw_the_reef():
    from web.field.onepass import reef_times

    times = np.arange(-1600, 0) / 10.0
    logit = np.full((1600, 36), np.nan)
    logit[:, 0] = np.where(times < -90, -4.0, 4.0)  # watched all match
    logit[times > -17, 1] = 4.0  # the picture only came up at the end
    logit[:, 2] = -4.0  # stayed empty
    found = {(e["level"], e["branch"]): e for e in reef_times.scored(logit, times)}
    assert set(found) == {("L2", "A"), ("L2", "B")}
    assert found["L2", "A"]["exact"] and abs(found["L2", "A"]["t"] - (-90 + reef_times.LEAD)) < 0.11
    late = found["L2", "B"]
    assert not late["exact"] and late["window"][0] == -160.0 and abs(late["t"] + 17) < 0.3


def test_reef_counters_of_a_qualification_match_and_a_final():
    from web.field.onepass import reef_counters as R

    strips = cv2.imread(str(Path(__file__).parents[1] / "data/reef_counters_2025.png"))
    for strip, algae, coral in ((strips[:120], {"red": 11, "blue": 6}, {"red": None, "blue": None}), (strips[120:], {"red": 8, "blue": 3}, {"red": 24, "blue": 25})):
        picture = np.zeros((1080, 1920, 3), np.uint8)
        picture[:120] = strip
        at = R.locate([picture] * 3)
        for side in ("red", "blue"):
            a, c = (R.read(picture[y:y + h, x:x + w]) for x, y, w, h in at[side])
            assert (a, c) == (algae[side], coral[side]), side
    assert R.locate([np.zeros((1080, 1920, 3), np.uint8)] * 3) is None
    assert R.settle([0] * 20 + [None, 1, 1, 1, 7, 1, 1] + [2] * 20).tolist()[-1] == 2


def test_score_steps_trust_the_sensor_and_not_the_scorekeeper():
    from web.field.onepass import score_steps as X

    score, algae = np.zeros(300, int), np.zeros(300, int)
    for tick, points, ball in ((50, 6, 1), (90, 4, 1), (130, 5, 0), (170, 9, 1), (210, 2, 0)):
        score[tick:] += points
        algae[tick:] += ball
    got = {e["tick"]: e for e in X.explain(algae, score, auto_end=0)}
    assert got[50]["readings"] == [("processor",)] and got[50]["sensor"]
    assert got[90]["readings"] == [("net",)] and not got[90]["sensor"]
    assert got[130]["readings"] == [("L4",)] and got[210]["readings"] == [("L1",)]
    assert sorted(got[170]["readings"]) == [("net", "L4"), ("processor", "L2")] and not got[170]["sensor"]  # nobody can tell from the score
    assert X.steady([3, 3, 3, None, 88, 3, 3, 3, 7, 7, 7]).tolist() == [3] * 8 + [7] * 3


def test_algae_place_from_its_size_and_human_player_needs_a_ball():
    from types import SimpleNamespace

    from web.field.onepass import algae as A
    from web.field.onepass import pieces as P

    turn = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # looks along +y
    eye = np.array([8.8, -6.0, 3.0])
    cal = SimpleNamespace(K=np.array([[1300.0, 0, 960], [0, 1300, 360], [0, 0, 1]]), D=np.zeros(5), mode="pinhole", rvec=cv2.Rodrigues(turn)[0],
                          tvec=-turn @ eye, camera_center=eye, crop_region=(0, 0, 1920, 720))
    boxes = []
    for ball in ([10.0, 1.0, 1.2], [8.8, 2.0, 2.2]):
        x, y, z = turn @ (np.array(ball) - eye)
        u, v, r = 960 + 1300 * x / z, 360 + 1300 * y / z, 1300 * A.SIZE / 2 / z
        boxes.append((u - r, v - r, u + r, v + r))
    assert np.abs(P.Eye(cal).balls(boxes) - [[10.0, 1.0, 1.2], [8.8, 2.0, 2.2]]).max() < 0.15

    nets = {"red": SimpleNamespace(hp_origin_xy=np.array([7.0, -0.75]))}
    flight = {"spot": np.array([7.1, -0.7, 1.8]), "eye": eye, "side": "red", "start": 10.0, "before": [(10.0, np.array([7.1, -0.7, 1.8]), True)]}
    path = [{"frame_num": f, "robots": [{"team_number": "9", "alliance": "red", "field_pos": [7.4, 1.0]}]} for f in range(0, 400, 3)]
    robots = A.Robots({"frames": path}, 30.0)
    assert A.thrower(flight, robots, nets, hands=1)[0][1] == "human player"
    assert all(who != "human player" for _, who in A.thrower(flight, robots, nets, hands=0))  # nobody gave them a ball


def test_why_a_robot_did_not_climb():
    from types import SimpleNamespace

    from web.field.onepass import algae as A
    from web.field.onepass import climbs as C

    # In the panel: 11 climbs the first red cage. 22 holds the second for four seconds and loses it. 33 stands under the third, which hangs
    # straight. 44 comes at the buzzer. 55 stays away.
    slots = [SimpleNamespace(key=f"red_cage_{i}", alliance="red", xy=np.array([8.774, y])) for i, y in enumerate((3.0, 1.9, 0.8))]
    cages = C.Cages.__new__(C.Cages)
    cages.cal, cages.slots, cages.times, cages.tilt, cages.held = SimpleNamespace(field_to_image=lambda p: None), slots, [], [], []
    cages.top, cages.low = np.array([[100.0, 50], [300, 50], [500, 50]]), np.array([[100.0, 250], [300, 250], [500, 250]])
    seat, view = {"11": 100, "22": 300, "33": 500}, []
    for t in np.arange(81, 102, 0.1):
        tilt = np.array([50.0 if t > 88 else 0.0, 40.0 if 90 < t < 94 else 0.0, 0.0])
        boxes = {k: (x - 60, 80, x + 60, 250) for k, x in seat.items()}
        cages.times.append(t)
        cages.tilt.append(tilt)
        cages.held.append([np.array([[x - 40, 90], [x + 40, 90], [x + 40, 200], [x - 40, 200]], float) for x in seat.values()])
        view.append({"t": t, "robots": [[b, "red", -3.0] for b in boxes.values()], "reads": [((b[0] + 20, 225, b[2] - 20, 248), k, 0.99) for k, b in boxes.items()], "cages": []})
    frames = []
    for f in range(2400, 3060, 3):
        t = f / 30
        spots = {"11": (8.9, 3.1), "22": (8.9, 2.0), "33": (8.9, 0.8), "44": (min(8.9 + max(0.0, 99 - t) * 2.0, 14.0), 0.9), "55": (15.0, 6.0)}
        frames.append({"frame_num": f, "robots": [{"team_number": k, "alliance": "red", "field_pos": v} for k, v in spots.items()]})
    robots = A.Robots({"frames": frames}, 30.0)
    official = {"11": "DeepCage", "22": "Parked", "33": "Parked", "44": "Parked", "55": "None"}
    got = {r["team"]: r for r in C.verdicts(view, cages, robots, official, 100.0)}
    assert {k: r["answer"] for k, r in got.items()} == {"11": "climbed", "22": "tried and failed", "33": "no try seen", "44": "ran out of time", "55": "never tried"}
    assert got["22"]["cage"] == "red_cage_1" and got["11"]["cage"] == "red_cage_0"
    assert got["22"]["sure"] and not got["33"]["sure"] and not got["44"]["sure"]
    for tick in view:  # 33 comes off the floor for a while and falls back
        tick["robots"][2][2] = 3.0 if 95 < tick["t"] < 98 else -3.0
    assert {r["team"]: r["answer"] for r in C.verdicts(view, cages, robots, official, 100.0)}["33"] == "tried and failed"


def test_a_coral_on_a_branch_is_not_a_coral_behind_the_reef():
    from web.field.onepass import ground as D

    reefs = {"blue": np.array([4.5, 4.0]), "red": np.array([13.1, 4.0])}
    eye = np.array([8.4, 4.0, 2.0])  # a barge camera
    assert D.through(eye, np.array([2.8, 4.0]), reefs)  # straight behind the reef
    assert not D.through(eye, np.array([6.5, 4.0]), reefs)  # in front of it
    assert not D.through(eye, np.array([4.0, 7.5]), reefs)  # beside it


def test_nobody_stands_in_a_reef():
    from web.field import algae_geometry as G
    from web.field.field_model import FieldModel
    from web.field.onepass import reefscape

    field = FieldModel.load("2025-reefscape-welded")
    x, y = G.reef_centers(field)["red"]
    seen = {"robots": {3: [{"pos": (x, y - 0.6, 0.0)}, {"pos": (x, y - 1.27, 0.0)}], 6: [{"pos": (8.8, 2.9, 0.0)}]}}
    left = reefscape.outside(seen, field)["robots"]
    assert [r["pos"][1] for r in left[3]] == [y - 1.27]  # scoring from the face, bumpers against the base
    assert len(left[6]) == 1


def test_followed_algae_are_packed_in_broadcast_pixels():
    from scripts.onepass.replay_2025 import packed

    track = {"view": "corner_right", "frames": np.array([300, 303, 306, 315]), "conf": np.full(4, 0.9), "boxes": np.array([[10, 20, 30, 40]] * 4, float)}
    short, crops = {**track, "frames": track["frames"][:2], "boxes": track["boxes"][:2], "conf": track["conf"][:2]}, {"main": [0, 0, 1920, 725], "corner_right": [965, 733, 955, 347]}
    assert packed([track, short], crops, 270, 3) == [[1, 10, [0, 1, 1, 3], [985] * 4, [763] * 4, [10] * 4]]
