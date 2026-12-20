"""sim/gen.py --mock end to end: teacher server + sim processes, manifest, resume after a crash (no Isaac, no GPU)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

CFG = {
    "exp_id": "distill_test", "purpose": "generation", "seed_mode": "per_episode", "seed_base": 300000,
    "forbidden_seeds": [1000, 61000], "post_success_steps": 60, "port": 5890,
    "conditions": [{"pair": "t3000", "episodes": 2}, {"pair": "t5000", "episodes": 2}],
}


def _gen(runs: Path, *args, env=None, timeout=300):
    e = dict(os.environ, AIKU_GEN_RUNS=str(runs), PYTHONDONTWRITEBYTECODE="1", **(env or {}))
    return subprocess.run([sys.executable, "-B", str(REPO / "sim" / "gen.py"), *args], capture_output=True, text=True,
                          timeout=timeout, env=e)


def _lines(p: Path):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def test_mock_generation_end_to_end(tmp_path):
    cfg = tmp_path / "g.json"
    cfg.write_text(json.dumps(CFG))
    r = _gen(tmp_path / "runs", "run", str(cfg), "--mock")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rd = (tmp_path / "runs" / "latest").resolve()
    recs = _lines(rd / "rollouts_gen.jsonl")
    assert [(x["cond"], x["k"], x["seed"], x["ep_index"]) for x in recs] == [
        ("t3000", 0, 300000, 0), ("t3000", 1, 300001, 1), ("t5000", 0, 300002, 2), ("t5000", 1, 300003, 3)]
    for x in recs:
        d = rd / x["episode_dir"]
        assert {p.name for p in d.iterdir()} == {"front.mp4", "wrist.mp4", "steps.npz", "meta.json"}
    assert not list((rd / "episodes").glob("*.tmp"))
    man = json.loads((rd / "manifest.json").read_text())
    assert man["purpose"] == "generation" and man["seeds"][0]["first"] == 300000 and man["seeds"][1]["last"] == 300003
    t = man["conditions"]["t3000"]["teacher"]
    assert t["name"] == "swepl" and t["place_free"] == "on" and t["rules"]["STILL_M"] == 0.05
    assert t["rules"]["place"] == "on" and man["conditions"]["t3000"]["reused_source_sha256"]
    assert man["teacher_cfg"]["place_free"] == "on" and "rp_r2d0e_t3000ema" in man["conditions"]["t3000"]["main_ckpt"]
    import numpy as np

    z = np.load(rd / recs[0]["episode_dir"] / "steps.npz")
    assert {"place", "q_place_why", "q_place_replaced", "q_place_todo"} <= set(z.files)
    assert len(z["q_place_why"]) == len(z["q_frame"]) and len(z["place"]) == len(z["step"])
    assert all(k in recs[0] for k in ("n_place", "place_why", "rows_place"))
    types = [e["type"] for e in _lines(rd / "events.jsonl")]
    assert types[0] == "run_start" and types[-1] == "run_end" and types.count("cond_done") == 2
    s = _gen(tmp_path / "runs", "summary", "latest", "--target", "500", "--json")
    assert s.returncode == 0 and "projection for 500 episodes" in s.stdout
    assert not list(REPO.joinpath("sim").glob("__pycache__"))


def test_resume_after_a_crash_is_exact(tmp_path):
    cfg = tmp_path / "g.json"
    cfg.write_text(json.dumps(CFG))
    r = _gen(tmp_path / "runs", "run", str(cfg), "--mock", env={"MOCK_GEN_FAIL_K": "1", "MOCK_GEN_FAIL_COND": "t3000"})
    assert r.returncode == 1
    rd = (tmp_path / "runs" / "latest").resolve()
    assert [(x["cond"], x["k"]) for x in _lines(rd / "rollouts_gen.jsonl")] == [("t3000", 0), ("t5000", 0), ("t5000", 1)]
    assert (rd / "episodes" / "ep_00001.tmp").is_dir()  # the crashed episode
    r = _gen(tmp_path / "runs", "run", "--resume", "latest")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    recs = _lines(rd / "rollouts_gen.jsonl")
    assert sorted((x["cond"], x["k"], x["seed"]) for x in recs) == [
        ("t3000", 0, 300000), ("t3000", 1, 300001), ("t5000", 0, 300002), ("t5000", 1, 300003)]
    assert (rd / "episodes" / "ep_00001").is_dir() and (rd / "episodes" / "ep_00001.partial-1").is_dir()


def test_forbidden_seed_is_refused(tmp_path):
    cfg = tmp_path / "g.json"
    cfg.write_text(json.dumps(dict(CFG, seed_base=60999)))  # 60999..61002 contains 61000
    r = _gen(tmp_path / "runs", "run", str(cfg), "--mock")
    assert r.returncode != 0 and "forbidden" in (r.stdout + r.stderr)
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())
