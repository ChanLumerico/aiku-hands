#!/usr/bin/env python
"""Curate raw distillation episodes (runs/gen/<run>, written by sim/gen.py) into a LeRobot v3 dataset, by rule version.

Raw episodes are never changed (design principle A): a rule only selects frame ranges of them. Rules:
  s1_raw_success  successful episodes; warmup (phase 0) left out; the episode ends `tail` frames after the last gripper
                  opening (default: the human demos' median, measured on --like / --human at run time).
  s2_trim_stall   s1, plus: the waiting before a switch to the other policy (Stall: arm parked for still_n queries) and
                  before a HeldStill release (orange held still for still_n queries) is cut, keeping --keep_q queries
                  of it; plus the partial successes of failed episodes: from the start to `tail` frames after the
                  last stable placement (j_placed kept for --stable frames; the rest of the episode is left out).
A cut either splits the episode in two (--cut split, default: no jump inside an episode) or joins the two sides
(--cut concat). Frames are the raw frames: one frame per sim step, state before the step, action = the command the
teacher sent for it (lerobot units), as recorded by sim/gen_core.py.

Output: a LeRobot v3 dataset OUTSIDE the repo (e.g. ~/datasets/distill_s2_v1), fps / robot_type / features / codec
defaults as the human dataset. Two ways, as the fork's corrective datasets (local/tools/p3b/build_corrective_dataset.py):
  --human DIR   copy the human dataset, LeRobotDataset.resume it and append the synthetic episodes under their own task
                string (mixing ratio: the training's task sampler)
  --human DIR --in_place   DIR is already your own copy (e.g. one transferred for this): append to it, no second copy
  --like DIR    (default ~/datasets/cohab_orange) a new dataset with that dataset's fps, robot_type and features
Normalization: after finalize, meta/stats.json is replaced by --stats_from (default: the human / like dataset's), so the
statistics stay those of the human demos. distill_curation.json (next to meta/) records sources, rule, parameters and the
frame ranges of every output episode.

    python scripts/curate_distill.py --run runs/gen/<run> --rule s2_trim_stall --out ~/datasets/distill_s2_v1 --dry_run
    python scripts/curate_distill.py --run runs/gen/<run> --rule s2_trim_stall --out ~/datasets/distill_s2_v1 \\
        --human ~/datasets/orange_correction_dataset
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))
RULE_VERSION = 1  # bump when what a rule selects changes
RULES = {
    "s1_raw_success": {"success_only": True, "trim_waits": False, "partial": False},
    "s2_trim_stall": {"success_only": False, "trim_waits": True, "partial": True},
}
OPEN_TH = 25.0  # a gripper command rising through this = an opening (the same definition on human and sim data)
FEATURES = ("action", "observation.state", "observation.images.front", "observation.images.wrist")
CAMS = {"observation.images.front": "front", "observation.images.wrist": "wrist"}
HUMAN_REPO_ID = "edge-inference/cohab-so101-pick-orange-dataset"  # the fork resumes the human copies under this id
WAIT_KINDS = {"switch_other": "still_n", "release": "held_still_n"}


# ----------------------------------------------------------------------------- selection (pure, tested)
def openings(grip: np.ndarray, th: float = OPEN_TH) -> np.ndarray:
    """frame indices where the gripper command first exceeds th after being at or below it"""
    g = np.asarray(grip, float)
    return np.flatnonzero((g[1:] > th) & (g[:-1] <= th)) + 1


def human_tail(root: Path, th: float = OPEN_TH) -> dict:
    """frames from the last gripper opening to the episode end, per human episode (median is the s1 default tail)"""
    import pyarrow.parquet as pq

    tails = []
    files = sorted((root / "data").glob("*/*.parquet"))
    import pandas as pd

    t = pd.concat([pq.read_table(f, columns=["action", "episode_index"]).to_pandas() for f in files])
    for _, g in t.groupby("episode_index"):
        a = np.stack(g["action"].to_numpy())[:, 5]
        up = openings(a, th)
        if len(up):
            tails.append(len(a) - up[-1])
    v = np.asarray(tails)
    return {"source": str(root), "threshold": th, "n": int(len(v)), "median": int(np.median(v)),
            "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75))}


def subtract(seg: tuple, cuts: list) -> list:
    """[start, end) minus the union of the cut intervals, as a sorted list of non-empty intervals"""
    out, (s, e) = [], seg
    for a, b in sorted(cuts):
        a, b = max(a, s), min(b, e)
        if a >= b:
            continue
        if a > s:
            out.append((s, a))
        s = max(s, b)
    if s < e:
        out.append((s, e))
    return out


def stable_runs(jp: np.ndarray, frames: np.ndarray, min_len: int) -> list:
    """runs (value, start, end) of a constant j_placed >= 1 over the given frames that last at least min_len frames"""
    out, i = [], 0
    v = jp[frames]
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[i] and frames[j + 1] == frames[j] + 1:
            j += 1
        if v[i] >= 1 and j - i + 1 >= min_len:
            out.append((int(v[i]), int(frames[i]), int(frames[j]) + 1))
        i = j + 1
    return out


def select(z: dict, rec: dict, rule: str, tail: int, keep_q: int = 1, stable: int = 60) -> dict:
    """Frame ranges of one raw episode kept by `rule`. Returns {kind, segment, cuts, intervals} (kind None = left out)."""
    r = RULES[rule]
    ph = np.asarray(z["phase"])
    pol = np.flatnonzero(ph == 1)
    n = len(ph)
    out = {"kind": None, "segment": None, "cuts": [], "intervals": [], "why": None}
    if not len(pol):
        return out | {"why": "no policy frames"}
    first, last_pol = int(pol[0]), int(pol[-1])
    up = openings(np.asarray(z["action"])[:, 5])
    if rec.get("success"):
        rel = up[(up >= first) & (up <= last_pol)]
        anchor = int(rel[-1]) if len(rel) else last_pol
        seg, kind = (first, min(anchor + tail, n)), "success"
    elif r["partial"]:
        runs = stable_runs(np.asarray(z["j_placed"]), pol, stable)
        if not runs:
            return out | {"why": "failed, no stable placement"}
        best = max(runs, key=lambda x: (x[0], -x[1]))  # most oranges placed, earliest
        v, t0, t1 = best
        rel = up[(up >= first) & (up <= t0)]
        anchor = int(rel[-1]) if len(rel) else t0
        seg, kind = (first, min(max(anchor + tail, t0 + 1), t1)), f"partial_{v}"
    else:
        return out | {"why": "failed"}
    cuts = []
    if r["trim_waits"]:
        qf = np.asarray(z["q_frame"])
        for e in rec.get("events") or []:
            if e.get("phase") != "policy" or e.get("kind") not in WAIT_KINDS:
                continue
            q, still = int(e["query"]), int(e.get(WAIT_KINDS[e["kind"]]) or 0)
            q0 = q - still + 1 + keep_q  # the parked queries are q - still + 1 .. q; keep the first keep_q of them
            if still > keep_q and 0 <= q0 < q < len(qf):
                cuts.append((int(qf[q0]), int(qf[q]), e["kind"]))
    iv = subtract(seg, [(a, b) for a, b, _ in cuts])
    return out | {"kind": kind, "segment": list(seg), "cuts": [list(c) for c in cuts], "intervals": [list(x) for x in iv]}


def episodes_out(sel: dict, mode: str, min_frames: int) -> list:
    """output episodes of one selection: lists of [start, end) intervals (split: one each, concat: all together)"""
    iv = [tuple(x) for x in sel["intervals"]]
    eps = [[x] for x in iv] if mode == "split" else ([iv] if iv else [])
    return [e for e in eps if sum(b - a for a, b in e) >= min_frames]


# ----------------------------------------------------------------------------- sources
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_run(rd: Path, allow_mock: bool) -> tuple[dict, list]:
    man = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    if man.get("purpose") != "generation":
        sys.exit(f"{rd}: purpose {man.get('purpose')!r} — only generation runs are training data (repro = evaluation)")
    if man.get("mock") and not allow_mock:
        sys.exit(f"{rd}: a --mock run (fake teacher, fake sim): not training data (--allow_mock for tests)")
    recs = [json.loads(x) for x in (rd / "rollouts_gen.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    recs = [r for r in recs if (rd / r.get("episode_dir", "")).is_dir()]
    return man, recs


def load_steps(ep: Path) -> dict:
    with np.load(ep / "steps.npz") as z:
        return {k: z[k] for k in ("phase", "action", "state", "j_placed", "q_frame")}


# ----------------------------------------------------------------------------- writing
def frames(ep: Path, cam: str):
    import av

    with av.open(str(ep / f"{cam}.mp4")) as c:
        for f in c.decode(video=0):
            yield f.to_ndarray(format="rgb24")


def write(ds, ep: Path, z: dict, eps: list, task: str) -> None:
    """add the frames of each output episode (lists of intervals, in frame order) and save them one by one"""
    if not eps:
        return
    end = max(b for e in eps for _, b in e)
    owner = np.full(end, -1)
    for k, e in enumerate(eps):
        for a, b in e:
            owner[a:b] = k
    last = {k: max(b for _, b in e) - 1 for k, e in enumerate(eps)}
    its = {key: frames(ep, cam) for key, cam in CAMS.items()}
    for i in range(end):
        imgs = {key: next(it) for key, it in its.items()}  # raises StopIteration if a video is short
        k = owner[i]
        if k < 0:
            continue
        ds.add_frame({"action": z["action"][i].astype(np.float32), "observation.state": z["state"][i].astype(np.float32),
                      **imgs, "task": task})
        if i == last[k]:
            ds.save_episode(parallel_encoding=False)
    for it in its.values():
        it.close()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, type=Path, help="raw run dir runs/gen/<run> (repeatable)")
    ap.add_argument("--rule", required=True, choices=sorted(RULES))
    ap.add_argument("--out", required=True, type=Path, help="new dataset dir, outside the repo (refused if it exists)")
    ap.add_argument("--human", type=Path, default=None, help="copy this human dataset and append to it")
    ap.add_argument("--like", type=Path, default=Path("~/datasets/cohab_orange"), help="(without --human) fps, "
                    "robot_type, features of the new dataset")
    ap.add_argument("--repo_id", default=None, help=f"dataset id (--human: {HUMAN_REPO_ID}; else local/<out name>)")
    ap.add_argument("--stats_from", type=Path, default=None, help="stats.json to keep (default: --human / --like one)")
    ap.add_argument("--task", default=None, help="task string of the synthetic episodes (default: distill <teacher> <rule>)")
    ap.add_argument("--tail", type=int, default=None, help="frames kept after the last opening (default: human median)")
    ap.add_argument("--keep_q", type=int, default=1, help="s2: queries of each wait that are kept")
    ap.add_argument("--stable", type=int, default=60, help="s2 partial: frames a placement must last")
    ap.add_argument("--no_partial", action="store_true", help="s2 without the partial successes of failed episodes")
    ap.add_argument("--cut", default="split", choices=["split", "concat"])
    ap.add_argument("--min_frames", type=int, default=50, help="output episodes shorter than this are dropped")
    ap.add_argument("--dry_run", action="store_true", help="selection and counts only, nothing written")
    ap.add_argument("--allow_mock", action="store_true", help="accept --mock runs (tests only)")
    ap.add_argument("--in_place", action="store_true", help="with --human: append to that dataset itself (it must be "
                    "your own copy; --out must name it)")
    ap.add_argument("--min_free_gb", type=float, default=5.0, help="stop (and finalize what is written) below this")
    a = ap.parse_args()

    out = a.out.expanduser().resolve()
    if out == REPO or REPO in out.parents:
        sys.exit(f"--out {out} is inside the repo: datasets live outside it")
    if a.in_place:
        if a.human is None or a.human.expanduser().resolve() != out:
            sys.exit("--in_place needs --human DIR with --out DIR (the same directory)")
        if (out / "distill_curation.json").exists():
            sys.exit(f"{out} already has synthetic episodes appended (distill_curation.json): use a fresh copy")
    elif out.exists() and not a.dry_run:
        sys.exit(f"--out {out} exists (datasets are never overwritten)")
    ref = (a.human or a.like).expanduser().resolve()
    info = json.loads((ref / "meta" / "info.json").read_text(encoding="utf-8"))
    stats_from = (a.stats_from or ref / "meta" / "stats.json").expanduser().resolve()
    stats_bytes = stats_from.read_bytes()  # read now: with --in_place the file is rewritten by finalize
    tail = human_tail(ref) if a.tail is None else {"source": "--tail", "median": int(a.tail)}
    rule = a.rule
    if a.no_partial:
        RULES[rule] = dict(RULES[rule], partial=False)

    # --- select ---
    runs, plan, totals = [], [], {"episodes_in": 0, "frames_policy": 0, "frames_segment": 0, "frames_kept": 0,
                                  "frames_cut_wait": 0, "episodes_out": 0, "by_kind": {}, "left_out": {}}
    teacher = None
    for rd in a.run:
        rd = rd.expanduser().resolve()
        man, recs = load_run(rd, a.allow_mock)
        teacher = teacher or man.get("teacher")
        runs.append({"run": str(rd), "run_id": man["run_id"], "teacher": man.get("teacher"),
                     "teacher_cfg": man.get("teacher_cfg"), "git": man.get("git"), "seeds": man.get("seeds"),
                     "n_episodes": len(recs)})
        for r in recs:
            ep = rd / r["episode_dir"]
            z = load_steps(ep)
            sel = select(z, r, rule, tail["median"], a.keep_q, a.stable)
            eps = episodes_out(sel, a.cut, a.min_frames) if sel["kind"] else []
            totals["episodes_in"] += 1
            totals["frames_policy"] += int((z["phase"] == 1).sum())
            if not eps:
                why = sel["why"] or "shorter than --min_frames"
                totals["left_out"][why] = totals["left_out"].get(why, 0) + 1
                continue
            seg = sel["segment"]
            kept = sum(b - a_ for e in eps for a_, b in e)
            totals["frames_segment"] += seg[1] - seg[0]
            totals["frames_kept"] += kept
            totals["frames_cut_wait"] += (seg[1] - seg[0]) - sum(b - a_ for a_, b in sel["intervals"])
            totals["episodes_out"] += len(eps)
            totals["by_kind"][sel["kind"]] = totals["by_kind"].get(sel["kind"], 0) + 1
            plan.append({"run_id": man["run_id"], "ep_dir": str(ep), "ep_index": r["ep_index"], "seed": r["seed"],
                         "pair": r.get("pair") or r.get("cond"), "success": bool(r.get("success")), "kind": sel["kind"],
                         "segment": seg, "cuts": sel["cuts"], "out_episodes": [[list(x) for x in e] for e in eps]})
    task = a.task or f"distill {teacher} {rule}"
    totals["cut_ratio_vs_policy"] = round(1 - totals["frames_kept"] / max(1, totals["frames_policy"]), 4)
    totals["wait_cut_ratio_vs_segment"] = round(totals["frames_cut_wait"] / max(1, totals["frames_segment"]), 4)
    print(f"rule {rule} (v{RULE_VERSION}) · tail {tail['median']} frames ({tail['source']}) · cut {a.cut} · task {task!r}")
    print(json.dumps(totals, indent=1))
    record = {"schema_version": 1, "created": datetime.now(KST).isoformat(timespec="seconds"), "git": git_commit(),
              "rule": rule, "rule_version": RULE_VERSION, "rule_def": RULES[rule],
              "params": {"tail": tail, "keep_q": a.keep_q, "stable": a.stable, "cut": a.cut, "min_frames": a.min_frames,
                         "open_th": OPEN_TH},
              "task": task, "runs": runs, "human": None if a.human is None else str(ref), "like": str(ref),
              "stats_from": str(stats_from), "stats_sha256": hashlib.sha256(stats_bytes).hexdigest(), "totals": totals,
              "episodes": plan}
    if a.dry_run:
        return 0

    # --- write ---
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = time.time()
    if a.human is not None:
        if not a.in_place:
            shutil.copytree(ref, out)
        n0 = json.loads((out / "meta" / "info.json").read_text())["total_episodes"]
        ds = LeRobotDataset.resume(a.repo_id or HUMAN_REPO_ID, root=out, video_backend="pyav", image_writer_threads=4)
    else:
        n0 = 0
        feats = {k: {kk: v for kk, v in info["features"][k].items() if kk in ("dtype", "shape", "names")} for k in FEATURES}
        ds = LeRobotDataset.create(a.repo_id or f"local/{out.name}", fps=int(info["fps"]), features=feats, root=out,
                                   robot_type=info.get("robot_type"), use_videos=True, image_writer_threads=4)
    k_out, stopped = n0, None
    for p in plan:
        free = shutil.disk_usage(out).free / 1e9
        if free < a.min_free_gb:
            stopped = {"why": "disk", "free_gb": round(free, 2), "before": f"{p['run_id']} ep_{p['ep_index']:05d}"}
            print(f"disk free {free:.1f} GB < {a.min_free_gb} GB: stopping, finalizing what is written", flush=True)
            break
        p["out_index"] = list(range(k_out, k_out + len(p["out_episodes"])))
        k_out += len(p["out_episodes"])
        write(ds, Path(p["ep_dir"]), load_steps(Path(p["ep_dir"])), p["out_episodes"], task)
        print(f"  {p['run_id']} ep_{p['ep_index']:05d} {p['kind']} -> episodes {p['out_index']}", flush=True)
    ds.finalize()
    for d in sorted((out / "images").glob("**/*"), reverse=True) + [out / "images"]:  # lerobot leaves the temp dirs
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    before = sha256_file(out / "meta" / "stats.json")
    (out / "meta" / "stats.json").write_bytes(stats_bytes)
    record["episodes"] = [p for p in plan if "out_index" in p]
    record |= {"stopped": stopped, "stats_sha256_replaced": before, "stats_sha256_final": sha256_file(out / "meta" / "stats.json"),
               "human_episodes": n0, "total_episodes": k_out, "write_s": round(time.time() - t0, 1)}
    (out / "distill_curation.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    print(f"wrote {out}: episodes {n0} human + {k_out - n0} synthetic · stats.json = {stats_from} "
          f"(sha256 {record['stats_sha256_final'][:16]}) · {record['write_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
