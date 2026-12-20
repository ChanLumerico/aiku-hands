"""sim/teacher_8_2.py: the probe reports the rule state without changing a single answer of the 8-2 takeover."""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "sim", REPO / "src", REPO / "tests" / "mock_sim"):
    sys.path.insert(0, str(p))
import teacher_8_2 as tch  # noqa: E402
from aiku_hands.inference import takeover as T  # noqa: E402
from mock_teacher_policies import FakePolicy  # noqa: E402
from mock_world import World  # noqa: E402


def _episode(srv, world, seed, n_queries=72, probe=False):
    """Drive one mock episode: query, execute the first H rows, repeat. Returns chunks and m_t."""
    world.reset(seed)
    srv.reset()
    for _ in range(120):  # warmup at the rest pose, as the generator does
        world.step(np.asarray([27.3, -99.7, 96.6, 67.5, 30.6, 9.0]))
    chunks, mts = [], []
    for _ in range(n_queries):
        state = world.joints.astype(np.float32).copy()
        out = srv.infer(state, world.images())
        chunk, mt = out if probe else (out, None)
        chunks.append(np.array(chunk))
        mts.append(mt)
        for row in chunk[: T.H]:
            world.step(row)
    return chunks, mts


def test_probe_answers_exactly_like_the_takeover():
    plain = T.Takeover(FakePolicy("main"), FakePolicy("other"), "off")
    probed = tch.Probe(T.Takeover(FakePolicy("main"), FakePolicy("other"), "off"))
    w1, w2 = World(), World()
    events = []
    for ep, seed in enumerate((11, 12, 13)):  # modes normal, stall, held
        c1, _ = _episode(plain, w1, seed)
        c2, mts = _episode(probed, w2, seed, probe=True)
        assert len(c1) == len(c2)
        for a, b in zip(c1, c2):
            assert np.array_equal(a, b)
        events += [(ep, m["event"], m["why"], m["release"]) for m in mts if m["event"] or m["release"]]
    kinds = {(e[1], e[2]) for e in events}
    assert ("other", "open") in kinds  # stall episode: parked with the gripper open
    assert ("main", None) in kinds  # hand back after a carried release
    assert any(e[3] for e in events if e[0] == 2)  # held episode: HeldStill release


def test_mt_fields_track_the_rules():
    probed = tch.Probe(T.Takeover(FakePolicy("main"), FakePolicy("other"), "off"))
    w = World()
    _episode(probed, w, 1, n_queries=1, probe=True)  # normal
    _, mts = _episode(probed, w, 2, probe=True)  # stall
    first = next(i for i, m in enumerate(mts) if m["event"] == "other")
    m = mts[first]
    assert m["why"] == "open" and m["model"] == "other" and m["q"] == first
    assert m["stall"]["still_n"] >= 17 and m["stall"]["i"] == first  # 17 queries parked
    assert all(x["model"] == "main" for x in mts[:first])
    back = next(i for i, x in enumerate(mts) if x["event"] == "main")
    assert mts[back]["move_m"] >= T.MOVE_M and mts[back]["model"] == "main"
    assert any(x["dir"]["returning"] for x in mts[first:back])
    assert mts[back]["stall"]["i"] == 0  # history restarts at the hand back


def test_release_reports_the_run_it_fired_on():
    probed = tch.Probe(T.Takeover(FakePolicy("main"), FakePolicy("other"), "off"))
    w = World()
    for seed in (1, 2):
        _episode(probed, w, seed, n_queries=1, probe=True)
    chunks, mts = _episode(probed, w, 3, probe=True)  # held
    i = next(i for i, m in enumerate(mts) if m["release"])
    assert mts[i]["held"]["still_n"] >= 17 and mts[i]["held"]["n"] == 0  # HeldStill history cleared after firing
    grip = chunks[i][:, 5]
    assert np.all(np.diff(grip) >= 0) and grip.max() <= T.OPEN_TO + 1e-6  # gripper column opens


def test_still_run():
    tips = [[0, 0, 0], [0.5, 0, 0], [0.501, 0, 0], [0.502, 0, 0]]
    assert tch.still_run(tips) == 3
    assert tch.still_run([]) == 0
    assert tch.still_run([[0, 0, 0]] * 5) == 5


def test_rule_params_are_the_takeover_constants():
    tk = T.Takeover(FakePolicy("main"), FakePolicy("other"), "off")
    r = tch.rule_params(tk)
    assert (r["H"], r["OPEN"], r["CLOSED"], r["HOLD"], r["STILL_M"], r["MOVE_M"]) == (25, 38.0, 20.0, 8.0, 0.05, 0.08)
    assert (r["OPEN_TO"], r["OPEN_PER_ROW"], r["stall_last_row"], r["held_last_row"]) == (55.7, 5.3, 1500, 1700)
    assert len(r["takeover_py_sha256"]) == 64 and r["place"] == "off"
