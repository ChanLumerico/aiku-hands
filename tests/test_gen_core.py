"""sim/gen_core.py: reused evaluation judge, episode writer, and the recording loop (in process, mock world)."""

import hashlib
import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "sim", REPO / "src", REPO / "tests" / "mock_sim"):
    sys.path.insert(0, str(p))
import gen_core  # noqa: E402
import teacher_server as tch  # noqa: E402
from act_bridge import pack, unpack  # noqa: E402
from aiku_hands.inference import takeover as T  # noqa: E402
from mock_gen_rollout import MockAdapter  # noqa: E402
from mock_teacher_policies import FakePolicy  # noqa: E402
from mock_world import POSES, World, tip  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_reused_helpers_are_compiled_from_the_evaluation_file():
    H = gen_core.load_rollout_helpers()
    src = gen_core.ROLLOUT_SRC
    assert H["reused_source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    for name in gen_core.REUSED:
        obj = H[name]
        code = (obj.__init__ if isinstance(obj, type) else obj).__code__
        assert code.co_filename == str(src), name  # tracebacks point at sim/leisaac_act_rollout.py


def test_protocol_judge_on_the_mock_world():
    H = gen_core.load_rollout_helpers()
    w = World()
    placed = H["PlacedCounter"](w)
    judge = H["ProtocolJudge"](w, placed, 60, 0.10)
    assert placed.ok and judge.release_check
    for o in w.oranges:
        o.set(tip(POSES["plate"]))
    w.joints = np.asarray(POSES["plate"], dtype=float)  # gripper still over the oranges: not released
    w._sync_robot()
    assert judge.update(1) == (3, False, False)
    w.joints = np.asarray(POSES["rest"], dtype=float)
    w._sync_robot()
    out = [judge.update(i) for i in range(2, 62)]
    assert out[-2][2] is False and out[-1] == (3, True, True)  # success on the 60th consecutive step


@needs_ffmpeg
def test_episode_writer_roundtrip(tmp_path):
    final = tmp_path / "episodes" / "ep_00007"
    (tmp_path / "episodes" / "ep_00007.tmp").mkdir(parents=True)  # stale crash leftover
    w = gen_core.EpisodeWriter(final, ["front", "wrist"], 3, 30.0, 18, "veryfast")
    img = {"front": np.zeros((480, 640, 3), np.uint8), "wrist": np.full((480, 640, 3), 200, np.uint8)}
    for t in range(10):
        w.frame(1, t + 1, np.arange(6), img, np.ones(6) * t, 0, t, 0, False,
                {"oranges": np.zeros((3, 3)), "plate": np.zeros(3)})
        w.after(1, False, 0, 0.2)
    w.query({"v": 1, "q": 0, "model": "main", "event": None, "why": None, "move_m": None, "release": False,
             "stall": {"still_n": 1}, "held": {"still_n": 1}, "dir": {}}, 3.0)
    out = w.close({"k": 7})
    assert out["frames"] == 10 and final.is_dir() and not final.with_name("ep_00007.tmp").exists()
    assert final.with_name("ep_00007.partial-1").is_dir()  # never deleted
    z = np.load(final / "steps.npz")
    assert set(gen_core.STEP_KEYS) | set(gen_core.QUERY_KEYS) | {"mt_json"} == set(z.files)
    assert z["action"].shape == (10, 6) and z["oranges"].shape == (10, 3, 3) and z["q_frame"].tolist() == [10]
    assert json.loads(str(z["mt_json"]))[0]["model"] == "main"
    with pytest.raises(FileExistsError):
        gen_core.EpisodeWriter(final, ["front"], 3, 30.0, 18, "veryfast")


class LocalClient:
    """The teacher server's answers, in process (no socket): same reply dict as sim/teacher_server.py serve()."""

    def __init__(self, place=None):
        tk = T.Takeover(FakePolicy("main"), FakePolicy("other"), "off")
        tk.place = place
        self.srv = tch.Probe(tk)
        self.info = self.srv.info

    def reset(self):
        self.srv.reset()

    def call(self, msg):
        act, mt = self.srv.infer(unpack(msg["state"]), {k: unpack(v) for k, v in msg["images"].items()})
        return {"actions": pack(np.asarray(act, np.float32)), "infer_ms": 1.0, "teacher": mt}


class Prog:
    def __init__(self):
        self.ev = []

    def emit(self, ev, **kw):
        self.ev.append((ev, kw))

    def tick(self, **kw):
        pass


def _args(tmp_path, **kw):
    ap = __import__("argparse").ArgumentParser()
    gen_core.add_gen_args(ap)
    a = ap.parse_args(["--out_dir", str(tmp_path), "--cond", "c0", "--n_eps", "3", "--seed_base", "300000",
                       "--post_success_steps", "100"])
    return Namespace(**{**vars(a), **kw})


@needs_ffmpeg
def test_loop_records_every_step(tmp_path):
    a = _args(tmp_path)
    prog = Prog()
    status = gen_core.run(MockAdapter(a.episode_length_s), LocalClient(), a, prog, pack, unpack)
    assert status == "done"
    recs = [json.loads(x) for x in (tmp_path / "rollouts_gen.jsonl").read_text().splitlines()]
    assert [r["seed"] for r in recs] == [300000, 300001, 300002] and [r["ep_index"] for r in recs] == [0, 1, 2]
    normal, stall, held = recs
    # normal: protocol success, then 100 post-success steps of the teacher
    assert normal["success"] and normal["end_reason"] == "protocol_success" and normal["post_steps"] == 100
    z = np.load(tmp_path / normal["episode_dir"] / "steps.npz")
    ph = z["phase"]
    assert normal["frames"] == len(ph) == 120 + normal["episode_len_steps"] + 100
    assert (ph == 0).sum() == 120 and (ph == 1).sum() == normal["success_step"] and (ph == 2).sum() == 100
    last_policy = np.flatnonzero(ph == 1)[-1]
    assert z["j_hold"][last_policy] == 60 and z["j_ok"][last_policy]  # the success step is the 60th held step
    assert z["policy_step"][last_policy] == normal["success_step"]
    assert np.allclose(z["action"][:120], [27.3, -99.7, 96.6, 67.5, 30.6, 9.0])  # warmup = rest pose
    # stall: Stall "open" after 17 parked queries, other takes over; fails by the 1800-step limit
    assert stall["end_reason"] == "policy_time_limit" and stall["episode_len_steps"] == 1800
    sw = [e for e in stall["events"] if e["kind"] == "switch_other"]
    assert sw and sw[0]["why"] == "open" and sw[0]["policy_step"] == 17 * 25 and stall["rows_other"] > 0
    zs = np.load(tmp_path / stall["episode_dir"] / "steps.npz")
    q = sw[0]["query"]
    assert zs["q_event"][q] == 1 and zs["q_model"][q] == 1 and (zs["model"][zs["query"] == q] == 1).all()
    # held: HeldStill release; the released rows are flagged
    assert held["n_release"] >= 1
    zh = np.load(tmp_path / held["episode_dir"] / "steps.npz")
    rq = [e["query"] for e in held["events"] if e["kind"] == "release"][0]
    assert zh["release"][zh["query"] == rq].all() and zh["q_release"][rq] == 1
    # meta.json is the rollouts line (minus the fields added after saving)
    meta = json.loads((tmp_path / held["episode_dir"] / "meta.json").read_text())
    assert meta["seed"] == held["seed"] and meta["events"] == held["events"]
    assert (tmp_path / "conditions" / "c0" / "sim_info.json").exists()


@needs_ffmpeg
def test_disk_guard_stops_before_an_episode(tmp_path):
    a = _args(tmp_path, min_free_gb=1e12)
    prog = Prog()
    assert gen_core.run(MockAdapter(a.episode_length_s), LocalClient(), a, prog, pack, unpack) == "disk_stop"
    ev = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert any(e["type"] == "disk_warning" and e["next_k"] == 0 for e in ev)
    assert not (tmp_path / "rollouts_gen.jsonl").read_text().strip()
    assert [e for e, _ in prog.ev].count("disk_warning") == 1


@needs_ffmpeg
def test_place_rows_are_flagged_and_counted(tmp_path):
    from test_teacher_server import _StubPlace  # plans a 75-row path at query 3, sent over three answers

    a = _args(tmp_path, n_eps=1, post_success_steps=0)
    gen_core.run(MockAdapter(a.episode_length_s), LocalClient(_StubPlace()), a, Prog(), pack, unpack)
    (rec,) = [json.loads(x) for x in (tmp_path / "rollouts_gen.jsonl").read_text().splitlines()]
    ev = [e for e in rec["events"] if e["kind"] == "place"]
    assert len(ev) == 1 and ev[0]["why"] == "moved" and ev[0]["query"] == 3 and ev[0]["rows"] == 75
    assert rec["n_place"] == 1 and rec["place_why"]["moved"] == 1 and rec["rows_place"] == 75
    z = np.load(tmp_path / rec["episode_dir"] / "steps.npz")
    assert z["q_place_why"][3] == gen_core.PLACE_WHY["moved"] and z["q_place_replaced"][3:6].tolist() == [1, 1, 1]
    rows = np.isin(z["query"], [3, 4, 5])
    assert z["place"][rows].all() and not z["place"][~rows].any()
    assert np.allclose(z["action"][rows], 7.0)  # the executed command is the placement path
