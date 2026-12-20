"""scripts/curate_distill.py: which frames each rule keeps, the refusals, and a written dataset that reads back."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import curate_distill as cd  # noqa: E402

H = 25


def _ep(n_warm=120, n_pol=600, n_post=60, open_at=(400,), placed=None):
    """synthetic raw episode: warmup, policy, post; the gripper opens at the given frames (index into the episode)"""
    n = n_warm + n_pol + n_post
    phase = np.r_[np.zeros(n_warm), np.ones(n_pol), np.full(n_post, 2)].astype(np.uint8)
    act = np.zeros((n, 6), np.float32)
    act[:, 5] = 10.0
    for t in open_at:
        act[t:, 5] = 50.0
        act[t + 30:, 5] = 10.0  # closes again a second later (next orange)
    jp = np.full(n, -1, np.int8) if placed is None else placed
    qf = np.arange(n_warm, n_warm + n_pol + n_post, H)
    return {"phase": phase, "action": act, "state": act.copy(), "j_placed": jp, "q_frame": qf}


def test_openings_and_subtract():
    g = np.array([10, 30, 30, 10, 26, 50, 10])
    assert cd.openings(g).tolist() == [1, 4]
    assert cd.subtract((0, 100), [(10, 20), (15, 30), (90, 120)]) == [(0, 10), (30, 90)]
    assert cd.subtract((0, 100), []) == [(0, 100)] and cd.subtract((0, 10), [(0, 10)]) == []


def test_s1_keeps_success_from_policy_start_to_tail_after_last_opening():
    z = _ep(open_at=(300, 500))
    sel = cd.select(z, {"success": True, "events": []}, "s1_raw_success", tail=66)
    assert sel["kind"] == "success" and sel["segment"] == [120, 566] and sel["intervals"] == [[120, 566]]
    assert cd.select(z, {"success": False}, "s1_raw_success", tail=66)["kind"] is None  # s1: failures left out


def test_s2_cuts_the_wait_before_a_switch_and_a_release():
    z = _ep(n_pol=1200, open_at=(1130,))  # the release opens the gripper after its query (q 40 = frame 1120)
    ev = [{"kind": "switch_other", "phase": "policy", "query": 20, "still_n": 17},
          {"kind": "release", "phase": "policy", "query": 40, "held_still_n": 17},
          {"kind": "release", "phase": "post", "query": 47, "held_still_n": 17},  # after success: not a cut
          {"kind": "switch_main", "phase": "policy", "query": 30, "move_m": 0.1}]
    sel = cd.select(z, {"success": True, "events": ev}, "s2_trim_stall", tail=66, keep_q=1)
    qf = z["q_frame"]
    # parked queries 4..20: the first one (keep_q) stays, 5..19 go; same for the release at 40
    assert [c[:2] for c in sel["cuts"]] == [[int(qf[5]), int(qf[20])], [int(qf[25]), int(qf[40])]]
    assert sel["intervals"] == [[120, int(qf[5])], [int(qf[20]), int(qf[25])], [int(qf[40]), 1196]]
    assert len(cd.episodes_out(sel, "split", 50)) == 3 and len(cd.episodes_out(sel, "concat", 50)) == 1
    s1 = cd.select(z, {"success": True, "events": ev}, "s1_raw_success", tail=66)
    assert s1["cuts"] == [] and s1["segment"] == sel["segment"]


def test_s2_partial_success_of_a_failed_episode():
    n = 120 + 1800
    jp = np.full(n, -1, np.int8)
    jp[120:] = 0
    jp[700:720] = 1  # flickers: not stable
    jp[800:] = 1
    jp[1300:] = 2  # second orange in, stays to the end
    z = _ep(n_pol=1800, n_post=0, open_at=(780, 1280), placed=jp)
    sel = cd.select(z, {"success": False, "events": []}, "s2_trim_stall", tail=66, stable=60)
    assert sel["kind"] == "partial_2" and sel["segment"] == [120, 1280 + 66]
    jp2 = jp.copy()
    jp2[1300:] = 0
    jp2[1300:1330] = 2  # gone again after 30 frames: the 1-orange run counts, the 2 does not
    jp2[1330:] = 1
    sel2 = cd.select(dict(z, j_placed=jp2), {"success": False, "events": []}, "s2_trim_stall", tail=66, stable=60)
    assert sel2["kind"] == "partial_1" and sel2["segment"] == [120, 780 + 66]
    jp3 = np.where(jp >= 0, 0, -1).astype(np.int8)
    assert cd.select(dict(z, j_placed=jp3), {"success": False}, "s2_trim_stall", tail=66)["kind"] is None


def _cli(*args):
    return subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "curate_distill.py"), *map(str, args)],
                          capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


LIKE_INFO = {
    "fps": 30, "robot_type": "so101_follower",
    "features": {
        "action": {"dtype": "float32", "shape": [6], "names": ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                                                               "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]},
        "observation.state": {"dtype": "float32", "shape": [6], "names": ["shoulder_pan.pos", "shoulder_lift.pos",
                                                                          "elbow_flex.pos", "wrist_flex.pos",
                                                                          "wrist_roll.pos", "gripper.pos"]},
        "observation.images.wrist": {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"]},
        "observation.images.front": {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"]},
    },
}


def _like(tmp: Path) -> Path:
    d = tmp / "like"
    (d / "meta").mkdir(parents=True)
    (d / "meta" / "info.json").write_text(json.dumps(LIKE_INFO))
    (d / "meta" / "stats.json").write_text(json.dumps(FAKE_STATS))
    return d


def _st(shape, v):
    a = np.full(shape, float(v)).tolist()
    return {"mean": a, "std": np.full(shape, 1.0).tolist(), "min": a, "max": a, "count": [1000]}


# complete enough for lerobot to aggregate new episodes into it (resume); distinct values to recognise it afterwards
FAKE_STATS = {"action": _st(6, 1.5), "observation.state": _st(6, 2.5), "observation.images.front": _st((3, 1, 1), 0.25),
              "observation.images.wrist": _st((3, 1, 1), 0.75)}


def _fake_run(tmp: Path, **man) -> Path:
    rd = tmp / "run"
    rd.mkdir()
    (rd / "manifest.json").write_text(json.dumps({"run_id": "r", "purpose": "generation", "mock": False} | man))
    (rd / "rollouts_gen.jsonl").write_text("")
    return rd


def test_refusals(tmp_path):
    like = _like(tmp_path)
    r = _cli("--run", _fake_run(tmp_path, purpose="repro"), "--rule", "s1_raw_success", "--out", tmp_path / "o",
             "--like", like, "--tail", 40)
    assert r.returncode != 0 and "only generation runs" in r.stderr
    shutil.rmtree(tmp_path / "run")
    r = _cli("--run", _fake_run(tmp_path, mock=True), "--rule", "s1_raw_success", "--out", tmp_path / "o", "--like", like,
             "--tail", 40)
    assert r.returncode != 0 and "--mock run" in r.stderr
    r = _cli("--run", tmp_path / "run", "--rule", "s1_raw_success", "--out", REPO / "runs" / "x", "--like", like)
    assert r.returncode != 0 and "inside the repo" in r.stderr
    (tmp_path / "exists").mkdir()
    r = _cli("--run", tmp_path / "run", "--rule", "s1_raw_success", "--out", tmp_path / "exists", "--like", like)
    assert r.returncode != 0 and "exists" in r.stderr


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_written_dataset_reads_back(tmp_path):
    pytest.importorskip("lerobot")
    cfg = tmp_path / "g.json"
    cfg.write_text(json.dumps({"exp_id": "curate_test", "purpose": "generation", "seed_mode": "per_episode",
                               "seed_base": 300000, "forbidden_seeds": [1000], "post_success_steps": 60, "port": 5895,
                               "conditions": [{"pair": "t5000", "episodes": 2}]}))  # mock modes: normal, stall
    env = dict(os.environ, AIKU_GEN_RUNS=str(tmp_path / "runs"), PYTHONDONTWRITEBYTECODE="1")
    g = subprocess.run([sys.executable, "-B", str(REPO / "sim" / "gen.py"), "run", str(cfg), "--mock"],
                       capture_output=True, text=True, timeout=300, env=env)
    assert g.returncode == 0, g.stdout[-2000:] + g.stderr[-2000:]
    rd, out, like = (tmp_path / "runs" / "latest").resolve(), tmp_path / "ds", _like(tmp_path)
    r = _cli("--run", rd, "--rule", "s2_trim_stall", "--out", out, "--like", like, "--tail", 40, "--allow_mock")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rec = json.loads((out / "distill_curation.json").read_text())
    assert {p["kind"] for p in rec["episodes"]} == {"success", "partial_2"} and rec["totals"]["frames_cut_wait"] > 0
    assert json.loads((out / "meta" / "stats.json").read_text()) == FAKE_STATS
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/ds", root=out, video_backend="pyav")
    want = [sum(b - a for a, b in e) for p in rec["episodes"] for e in p["out_episodes"]]
    assert list(ds.meta.episodes["length"]) == want and len(ds) == rec["totals"]["frames_kept"]
    p = rec["episodes"][-1]  # the stall episode, split at its cuts
    k, (a, _) = p["out_index"][1], p["out_episodes"][1][0]
    z = np.load(Path(p["ep_dir"]) / "steps.npz")
    x = ds[int(ds.meta.episodes["dataset_from_index"][k]) + 3]
    assert np.allclose(x["observation.state"].numpy(), z["state"][a + 3]) and np.allclose(x["action"].numpy(), z["action"][a + 3])
    assert x["task"] == "distill swepl s2_trim_stall" and not (out / "images").exists()
    assert not list((REPO / "scripts").glob("__pycache__"))
    # --in_place: append to an own copy (here the dataset just written), stats kept, refused a second time
    (out / "distill_curation.json").rename(tmp_path / "first_curation.json")
    n_before = len(ds.meta.episodes["length"])
    r = _cli("--run", rd, "--rule", "s1_raw_success", "--out", out, "--human", out, "--in_place", "--tail", 40,
             "--task", "distill second", "--repo_id", "local/ds", "--allow_mock")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rec2 = json.loads((out / "distill_curation.json").read_text())
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["total_episodes"] == n_before + rec2["totals"]["episodes_out"] and info["total_tasks"] == 2
    assert json.loads((out / "meta" / "stats.json").read_text()) == FAKE_STATS
    r = _cli("--run", rd, "--rule", "s1_raw_success", "--out", out, "--human", out, "--in_place", "--tail", 40,
             "--allow_mock")
    assert r.returncode != 0 and "already has synthetic episodes" in r.stderr
