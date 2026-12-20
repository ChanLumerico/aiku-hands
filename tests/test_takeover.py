import numpy as np
import pytest

from aiku_hands.inference.takeover import H, HeldStill, Kinematics, Stall, Takeover

KIN = Kinematics()
REACH = np.array([0.0, 0.0, 0.0, 60.0, 0.0, 60.0])  # arm out, gripper open
FOLDED = np.array([0.0, -95.0, 95.0, 60.0, 0.0, 60.0])


def first_stall(states, grip, last_row=1500):
    """query at which Stall fires and why; grip(i) = the 25 gripper commands before query i"""
    s = Stall(KIN, last_row)
    for i, q in enumerate(states):
        why = s.update(q, None if i == 0 else np.full(H, grip(i), dtype=float))
        if why:
            return i, why
    return None


def test_open_hand_in_one_place_is_a_stall_after_17_queries():
    assert first_stall([REACH] * 40, lambda i: 60) == (17, "open")


def test_hand_that_opens_and_closes_on_nothing_is_a_stall_after_20_queries():
    state = lambda i: np.r_[REACH[:5], 60.0 if i % 2 else 10.0]  # noqa: E731  the jaw follows its command
    assert first_stall([state(i) for i in range(40)], lambda i: 60 if i % 2 else 10) == (20, "idle")


def test_moving_arm_held_orange_and_late_rows_are_no_stall():
    sweep = [np.r_[8.0 * (i % 12), REACH[1:]] for i in range(59)]
    assert first_stall(sweep, lambda i: 60) is None
    held = [np.r_[REACH[:5], 30.0]] * 59
    assert first_stall(held, lambda i: 10) is None  # 20 units above the command: something is in the jaw
    assert first_stall([REACH] * 40, lambda i: 60, last_row=400) is None  # query 17 comes after row 424


def test_folded_arm_is_a_stall_only_after_it_has_been_out():
    assert first_stall([FOLDED] * 16, lambda i: 60) is None
    assert first_stall([REACH] + [FOLDED] * 10, lambda i: 60) == (4, "folded")


def test_held_still_fires_once_then_starts_over():
    h = HeldStill(KIN)
    held = np.r_[REACH[:5], 30.0]
    fired = [q for q in range(40) if h.update(held, 10.0 if q else None)]
    assert fired == [17, 35]


class Server:
    """answers every query with the same 50 rows"""

    image_keys = ["observation.images.front", "observation.images.wrist"]

    def __init__(self, name, rows, mode="chunk"):
        self.rows, self.asked = np.asarray(rows, dtype=np.float32), 0
        self.info = {"chunk_size": 50, "mode": mode, "ckpt": name}

    def reset(self):
        self.asked = 0

    def infer(self, state, images):
        self.asked += 1
        return self.rows.copy()


def carry_and_release():
    """close, move the arm away, open: one answer of the second policy"""
    rows = np.tile(REACH, (50, 1))
    rows[5:15, 5] = 10.0
    rows[10:, 0] = 60.0
    return rows


def test_second_policy_answers_from_the_stall_until_it_has_put_something_down():
    main, other = Server("main", np.tile(REACH, (50, 1))), Server("other", carry_and_release())
    both = Takeover(main, other)
    both.reset()
    for _ in range(17):
        assert np.array_equal(both.infer(REACH, {}), main.rows)
    assert np.array_equal(both.infer(REACH, {}), other.rows)  # query 17: the stall
    both.infer(REACH, {})  # the release is among the rows executed before this query; one more query passes
    assert (main.asked, other.asked) == (17, 2)
    both.infer(REACH, {})
    assert (main.asked, other.asked) == (18, 2)
    both.reset()
    both.infer(REACH, {})
    assert (main.asked, other.asked) == (1, 0)


def test_orange_held_in_one_place_is_let_go_of():
    closed = np.tile(np.r_[REACH[:5], 10.0], (50, 1))
    both = Takeover(Server("main", closed), Server("other", closed))
    held = np.r_[REACH[:5], 30.0]
    out = [both.infer(held, {}) for _ in range(18)]
    assert all(np.array_equal(c, closed.astype(np.float32)) for c in out[:17])
    assert np.allclose(out[17][:3, 5], [15.3, 20.6, 25.9]) and out[17][-1, 5] == pytest.approx(55.7)
    assert np.array_equal(out[17][:, :5], closed[:, :5].astype(np.float32))


def test_mismatched_policies_are_refused():
    a = Server("a", np.zeros((50, 6)))
    with pytest.raises(ValueError):
        Takeover(a, Server("b", np.zeros((50, 6)), mode="step"))
    b = Server("b", np.zeros((50, 6)))
    b.info["chunk_size"] = 100
    with pytest.raises(ValueError):
        Takeover(a, b)
