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
    out = rates(ShotNet().eval(), {"254": [(3, 2, np.zeros(128, np.float32))], "2102": []}, 20, device="cpu")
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


def test_headings_from_two_cameras_agree_in_field_directions():
    from web.field.onepass import heading

    def look(degrees):  # a sharp answer relative to the line of sight
        away = (np.arange(heading.BINS) * 3 - degrees + 180) % 360 - 180
        return -0.5 * (away / 6) ** 2

    truth, count = np.linspace(20, 200, 60), 60
    looks = [(t, heading.turned(look(truth[t] - b), np.radians(b))) for t in range(count) for b in (75.0, -140.0) if not 20 <= t < 26]
    got, sure = heading.follow(looks, count)
    assert np.abs((np.degrees(got) - truth + 180) % 360 - 180).max() < 6 and sure.min() > 0.5
    # One picture that calls a side the front cannot turn the robot by a quarter.
    odd = [(t, heading.turned(look(90 if t == 30 else 0), 0.0)) for t in range(count)]
    assert np.abs(np.degrees(heading.follow(odd, count)[0])).max() < 10
    assert np.isnan(heading.follow([(0, look(0))], count)[0][20:]).all()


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
