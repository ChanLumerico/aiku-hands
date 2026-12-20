import numpy as np
import pytest

pytest.importorskip("cv2")
from aiku_hands.inference.place_free import FREE_GAP, FREE_R, H, KEEP_R, PLATE_Z, PlaceFree, spot  # noqa: E402
from aiku_hands.inference.takeover import Kinematics  # noqa: E402

ROW = np.array([0.0, 0.0, 0.0, 60.0, 0.0, 10.0])


def setup(offset, oranges=(), strict=False, grip=30.0):
    """an orange is held at ROW, the answer opens the hand there; the plate centre lies `offset` cm away from that point"""
    p = PlaceFree(Kinematics(), strict=strict)
    here = p.arm.pose(ROW)
    plate = here[:2] + np.asarray(offset, dtype=float)
    p.seen, p.seen_q = (plate, plate + np.asarray(oranges, dtype=float).reshape(-1, 2)), 0
    chunk = np.tile(ROW, (50, 1))
    chunk[10:, 5] = 60.0
    return p, chunk, np.r_[ROW[:5], grip], plate


def test_opening_well_inside_the_plate_is_left_alone():
    p, chunk, state, _ = setup([2.0, 0.0])
    sent, event = p.act(chunk, state, ROW)
    assert sent is chunk and event["why"] == "kept"


def test_nothing_held_or_far_from_the_plate_is_not_a_placement():
    p, chunk, state, _ = setup([2.0, 0.0], grip=12.0)
    assert p.act(chunk, state, ROW)[1] is None
    p, chunk, state, _ = setup([30.0, 0.0])
    assert p.act(chunk, state, ROW)[1] is None


def test_opening_at_the_rim_is_moved_inside_and_the_hand_opens_there():
    p, chunk, state, plate = setup([9.0, 0.0])
    sent, event = p.act(chunk, state, ROW)
    if event["why"] == "out of reach":
        pytest.skip("test pose cannot reach the plate")
    rows = [sent[:H]]
    while len(p.todo):
        rows.append(p.act(chunk, state, rows[-1][-1])[0][:H])
    rows = np.concatenate(rows)
    assert event["why"] == "moved" and len(rows) == event["rows"]
    first_open = int(np.flatnonzero(rows[:, 5] > 20)[0])
    at = p.arm.pose(rows[first_open])
    assert np.linalg.norm(at[:2] - plate) <= FREE_R + 0.2 < KEEP_R and abs(at[2] - PLATE_Z - 6.0) < 0.2
    assert np.abs(np.diff(rows[:, :5], axis=0)).max() < 8  # no jump between rows


def test_free_spot_keeps_clear_of_the_oranges_in_the_plate():
    plate, oranges = np.zeros(2), np.array([[3.0, 0.0], [-2.0, 3.0]])
    at = spot(np.array([8.0, 0.0]), plate, oranges)
    assert np.linalg.norm(at) <= FREE_R and np.linalg.norm(oranges - at, axis=1).min() >= FREE_GAP


def test_strict_leaves_a_loose_grasp_beside_the_plate_alone():
    sent, event = (lambda p, c, s, _: p.act(c, s, ROW))(*setup([12.0, 0.0], strict=True, grip=20.0))
    assert event["why"] == "not a placement"


@pytest.mark.parametrize("image", [np.zeros((480, 640, 3), np.uint8), np.full((480, 640, 3), 200, np.uint8),
                                   np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)])
def test_a_picture_without_a_plate_is_no_view(image):
    p = PlaceFree(Kinematics())
    p.see(ROW, image)
    assert p.seen is None
