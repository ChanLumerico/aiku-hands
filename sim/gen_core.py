"""Core of the distillation-data generator: one episode loop shared by the Isaac sim (sim/gen_rollout.py) and the mock
sim (tests/mock_sim/mock_gen_rollout.py). Orchestrated by sim/gen.py.

Fidelity to the evaluation (sim/leisaac_act_rollout.py, ADR-0004):
  * the judge is the evaluation's own code: PlacedCounter, ProtocolJudge, oranges_layout, RateLimiter, to_numpy and
    _pin_leisaac_assets are compiled from that file's source (it launches Isaac Sim when imported, so it cannot be
    imported, and it is not modified). `reused_source_sha256` goes into the manifest.
  * the policy phase is the evaluation loop step for step: query, execute `horizon` rows, per row check LeIsaac
    terminate -> env timeout -> judge.update -> protocol success -> policy time limit, same reset rules.
    With post_success_steps = 0 and seed_mode = stream an episode is an evaluation episode.

What is added (the evaluation loop does not have it):
  * every sim step is recorded: observation (state, front, wrist) BEFORE the step and the command executed in it
    (lerobot units), phase 0 warmup / 1 policy / 2 post-success, the judge after the step, object positions.
  * the teacher's rule state m_t per query (sim/teacher_server.py `teacher` key), switch / release / place events.
  * post-success: after protocol success the teacher keeps running for post_success_steps (phase 2), so curation
    can choose the length of the end-of-task hold. Success itself is decided exactly as in the evaluation.
  * seed_mode per_episode: env.reset(seed = seed_base + k) before episode k, so any episode (e.g. a failed layout)
    can be regenerated on its own. seed_mode stream = the evaluation's single seed stream (env_cfg.seed once).
  * disk guard: free space is checked before every episode; below min_free_gb the run stops with `disk_warning`.

Raw output per episode (immutable, curation reads it): runs/gen/<run>/episodes/ep_XXXXX/
  front.mp4, wrist.mp4  H.264, one frame per sim step, container fps = video_fps (30 = the human dataset's metadata)
  steps.npz             per-step and per-query arrays (STEP_KEYS, QUERY_KEYS), m_t as JSON (`mt_json`)
  meta.json             the episode record (also one line of rollouts_gen.jsonl)
"""

from __future__ import annotations

import argparse
import ast
import contextlib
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

SIM = Path(__file__).resolve().parent
ROLLOUT_SRC = SIM / "leisaac_act_rollout.py"
REUSED = ("to_numpy", "RateLimiter", "PlacedCounter", "ProtocolJudge", "oranges_layout", "_pin_leisaac_assets")
KST = timezone(timedelta(hours=9))
SCHEMA_VERSION = 1
PHASES = {"warmup": 0, "policy": 1, "post": 2}
MODELS = {"main": 0, "other": 1}
EVENTS = {None: 0, "other": 1, "main": 2}
WHY = {None: 0, "open": 1, "folded": 2, "idle": 3}
PLACE_WHY = {None: 0, "kept": 1, "not a placement": 2, "out of reach": 3, "moved": 4}  # place_free.py records
STEP_KEYS = ("step", "phase", "policy_step", "state", "action", "query", "row", "model", "release", "place", "oranges",
             "plate", "j_placed", "j_ok", "j_hold", "j_dist")
QUERY_KEYS = ("q_frame", "q_model", "q_event", "q_why", "q_move_m", "q_release", "q_infer_ms", "q_stall_still_n",
              "q_stall_rows_since_close", "q_stall_q_since_held", "q_stall_res", "q_held_still_n", "q_held_res_med3",
              "q_carrying", "q_returning", "q_place_why", "q_place_replaced", "q_place_todo")
U8 = {"q_model", "q_event", "q_why", "q_release", "q_carrying", "q_returning", "q_place_why", "q_place_replaced"}


# ----------------------------------------------------------------------------- reused evaluation code
def load_rollout_helpers(names=REUSED) -> dict:
    """Compile the named top-level functions/classes of sim/leisaac_act_rollout.py (and nothing else of it)."""
    import time as _time

    import torch

    src = ROLLOUT_SRC.read_text(encoding="utf-8")
    nodes = [n for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    missing = set(names) - {n.name for n in nodes}
    if missing:
        raise RuntimeError(f"{ROLLOUT_SRC.name} no longer defines {sorted(missing)}")
    ns = {"__name__": "leisaac_act_rollout_reused", "torch": torch, "np": np, "time": _time}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROLLOUT_SRC), "exec"), ns)
    ns["reused_source_sha256"] = hashlib.sha256(src.encode("utf-8")).hexdigest()
    ns["reused_names"] = list(names)
    return ns


# ----------------------------------------------------------------------------- small utilities
def now_iso() -> str:
    return datetime.now(KST).isoformat(timespec="milliseconds")


def disk_free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def dir_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 1e6


def ffmpeg_version() -> str | None:
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    try:
        return subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
    except Exception:
        return None


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


class EventLog:
    """events.jsonl of a generation run (docs/05 §2.3 fields + gen types), append-only, one flushed line per event."""

    def __init__(self, path: Path, exp_id: str, run_id: str, t0: float | None = None):
        self.path, self.exp_id, self.run_id, self.t0 = Path(path), exp_id, run_id, t0 or time.time()

    def write(self, type_: str, **kw) -> None:
        rec = {"schema_version": SCHEMA_VERSION, "exp_id": self.exp_id, "run_id": self.run_id, "ts": now_iso(),
               "wall_s": round(time.time() - self.t0, 3), "type": type_}
        rec.update(jsonable(kw))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()


# ----------------------------------------------------------------------------- episode writer
class VideoPipe:
    """Raw RGB frames -> ffmpeg -> H.264 mp4 (no temp files)."""

    def __init__(self, path: Path, fps: float, crf: int, preset: str):
        self.path, self.fps, self.crf, self.preset, self.p, self.n = Path(path), fps, crf, preset, None, 0

    def add(self, frame: np.ndarray) -> None:
        if self.p is None:
            h, w = frame.shape[:2]
            if h % 2 or w % 2:
                raise ValueError(f"odd frame size {w}x{h} (yuv420p needs even)")
            self.p = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                 "-r", f"{self.fps:g}", "-i", "-", "-c:v", "libx264", "-preset", self.preset, "-crf", str(self.crf),
                 "-pix_fmt", "yuv420p", str(self.path)], stdin=subprocess.PIPE)
        self.p.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self.n += 1

    def close(self) -> int:
        if self.p is not None:
            self.p.stdin.close()
            rc = self.p.wait()
            self.p = None
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited {rc} for {self.path}")
        return self.n


class EpisodeWriter:
    """Collects one episode into <ep>.tmp/ and renames it to <ep>/ when complete (a crash leaves only .tmp)."""

    def __init__(self, final: Path, cams: list, n_objects: int, fps: float, crf: int, preset: str):
        self.final, self.cams, self.n_obj = Path(final), list(cams), n_objects
        self.tmp = self.final.with_name(self.final.name + ".tmp")
        if self.final.exists():
            raise FileExistsError(f"{self.final} exists (raw episodes are never overwritten)")
        if self.tmp.exists():  # earlier crash: keep it aside, never delete raw output
            k = 1
            while self.final.with_name(f"{self.final.name}.partial-{k}").exists():
                k += 1
            self.tmp.rename(self.final.with_name(f"{self.final.name}.partial-{k}"))
        self.tmp.mkdir(parents=True)
        self.videos = {c: VideoPipe(self.tmp / f"{c}.mp4", fps, crf, preset) for c in self.cams}
        self.s = {k: [] for k in STEP_KEYS}
        self.q = {k: [] for k in QUERY_KEYS}
        self.mt: list = []

    def frame(self, phase: int, policy_step: int, state, images: dict, action, query: int, row: int, model: int,
              release: bool, objects: dict | None, place: bool = False) -> None:
        s = self.s
        s["step"].append(len(s["step"]))
        s["phase"].append(phase)
        s["policy_step"].append(policy_step)
        s["state"].append(np.asarray(state, dtype=np.float32).reshape(6))
        s["action"].append(np.asarray(action, dtype=np.float32).reshape(6))
        s["query"].append(query)
        s["row"].append(row)
        s["model"].append(model)
        s["release"].append(release)
        s["place"].append(place)
        nan3 = np.full(3, np.nan, np.float32)
        s["oranges"].append(np.asarray(objects["oranges"], np.float32) if objects else np.full((self.n_obj, 3), np.nan, np.float32))
        s["plate"].append(np.asarray(objects["plate"], np.float32) if objects else nan3)
        for k, v in (("j_placed", -1), ("j_ok", False), ("j_hold", -1), ("j_dist", np.nan)):
            s[k].append(v)  # filled by after() once the step has been judged
        for c in self.cams:
            self.videos[c].add(images[c])

    def after(self, n_placed, ok, hold, dist) -> None:
        s = self.s
        s["j_placed"][-1] = -1 if n_placed is None else int(n_placed)
        s["j_ok"][-1] = bool(ok)
        s["j_hold"][-1] = int(hold)
        s["j_dist"][-1] = np.nan if dist is None else float(dist)

    def query(self, mt: dict | None, infer_ms) -> None:
        q, nan = self.q, np.nan
        q["q_frame"].append(len(self.s["step"]))  # index of the frame this query's first row is recorded at
        q["q_infer_ms"].append(nan if infer_ms is None else float(infer_ms))
        self.mt.append(mt)
        if not mt:  # not a teacher server: unknown everywhere (255 in uint8 columns)
            for k in QUERY_KEYS[1:]:
                if k != "q_infer_ms":
                    q[k].append(nan if k in ("q_move_m", "q_stall_res", "q_held_res_med3") else 255 if k in U8 else -1)
            return
        st, he, di = mt.get("stall", {}), mt.get("held", {}), mt.get("dir", {})
        q["q_model"].append(MODELS.get(mt.get("model"), 255))
        q["q_event"].append(EVENTS.get(mt.get("event"), 255))
        q["q_why"].append(WHY.get(mt.get("why"), 255))
        q["q_move_m"].append(nan if mt.get("move_m") is None else float(mt["move_m"]))
        q["q_release"].append(int(bool(mt.get("release"))))
        q["q_stall_still_n"].append(int(st.get("still_n") or 0))
        q["q_stall_rows_since_close"].append(-1 if st.get("rows_since_close") is None else int(min(st["rows_since_close"], 2**31 - 1)))
        q["q_stall_q_since_held"].append(-1 if st.get("q_since_held") is None else int(st["q_since_held"]))
        q["q_stall_res"].append(nan if st.get("res") is None else float(st["res"]))
        q["q_held_still_n"].append(int(he.get("still_n") or 0))
        q["q_held_res_med3"].append(nan if he.get("res_med3") is None else float(he["res_med3"]))
        q["q_carrying"].append(int(bool(di.get("carrying"))))
        q["q_returning"].append(int(bool(di.get("returning"))))
        pl = mt.get("place") or {}  # None: the teacher runs without place_free
        q["q_place_why"].append(PLACE_WHY.get(pl.get("why"), 255))
        q["q_place_replaced"].append(int(bool(pl.get("replaced"))))
        q["q_place_todo"].append(int(pl.get("todo") or 0))

    def n_frames(self) -> int:
        return len(self.s["step"])

    def _arrays(self) -> dict:
        dt = {"step": np.int32, "phase": np.uint8, "policy_step": np.int32, "state": np.float32, "action": np.float32,
              "query": np.int32, "row": np.int16, "model": np.uint8, "release": np.bool_, "place": np.bool_, "oranges": np.float32,
              "plate": np.float32, "j_placed": np.int8, "j_ok": np.bool_, "j_hold": np.int16, "j_dist": np.float32}
        out = {k: np.asarray(v, dtype=dt[k]) for k, v in self.s.items()}
        qdt = {"q_frame": np.int32, "q_model": np.uint8, "q_event": np.uint8, "q_why": np.uint8, "q_move_m": np.float32,
               "q_release": np.uint8, "q_infer_ms": np.float32, "q_stall_still_n": np.int16,
               "q_stall_rows_since_close": np.int32, "q_stall_q_since_held": np.int32, "q_stall_res": np.float32,
               "q_held_still_n": np.int16, "q_held_res_med3": np.float32, "q_carrying": np.uint8, "q_returning": np.uint8,
               "q_place_why": np.uint8, "q_place_replaced": np.uint8, "q_place_todo": np.int16}
        out.update({k: np.asarray(v, dtype=qdt[k]) for k, v in self.q.items()})
        out["mt_json"] = np.array(json.dumps(jsonable(self.mt)))
        return out

    def close(self, meta: dict) -> dict:
        n = {c: v.close() for c, v in self.videos.items()}
        if any(k != self.n_frames() for k in n.values()):
            raise RuntimeError(f"frame count mismatch: videos {n} vs {self.n_frames()} steps")
        np.savez_compressed(self.tmp / "steps.npz", **self._arrays())
        (self.tmp / "meta.json").write_text(json.dumps(jsonable(meta), indent=1), encoding="utf-8")
        os.replace(self.tmp, self.final)
        return {"frames": self.n_frames(), "mb": round(dir_mb(self.final), 3)}

    def abort(self) -> None:
        for v in self.videos.values():
            with contextlib.suppress(Exception):
                v.close()


# ----------------------------------------------------------------------------- CLI shared by the two sims
def add_gen_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--task", default="LeIsaac-SO101-PickOrange-v0")
    ap.add_argument("--policy_host", default="127.0.0.1")
    ap.add_argument("--policy_port", type=int, default=5765)
    ap.add_argument("--out_dir", required=True, help="run directory (runs/gen/<run>)")
    ap.add_argument("--exp_id", default="GEN")
    ap.add_argument("--run_id", default="gen")
    ap.add_argument("--cond", required=True, help="condition name (one teacher pair)")
    ap.add_argument("--pair", default=None, help="teacher pair id, e.g. t5000")
    ap.add_argument("--ep_offset", type=int, default=0, help="global index of this condition's episode k=0")
    ap.add_argument("--n_eps", type=int, required=True, help="episodes of this condition (k = 0 .. n_eps-1)")
    ap.add_argument("--start_k", type=int, default=0, help="resume: first k to generate")
    ap.add_argument("--seed_mode", choices=["per_episode", "stream"], default="per_episode")
    ap.add_argument("--seed_base", type=int, default=None, help="per_episode: episode k resets with seed_base + k")
    ap.add_argument("--seed", type=int, default=None, help="stream: env_cfg.seed (as sim/leisaac_act_rollout.py)")
    ap.add_argument("--episode_length_s", type=float, default=60.0)
    ap.add_argument("--action_horizon", type=int, default=25)
    ap.add_argument("--warmup_steps", type=int, default=120)
    ap.add_argument("--rest", type=float, nargs=6, default=[27.3, -99.7, 96.6, 67.5, 30.6, 9.0])
    ap.add_argument("--step_hz", type=int, default=0)
    ap.add_argument("--success_def", choices=["protocol_v1", "leisaac"], default="protocol_v1")
    ap.add_argument("--success_hold_steps", type=int, default=60)
    ap.add_argument("--release_dist", type=float, default=0.10)
    ap.add_argument("--max_policy_steps", type=int, default=1800)
    ap.add_argument("--post_success_steps", type=int, default=0, help="teacher keeps running this many steps after success")
    ap.add_argument("--video_fps", type=float, default=30.0, help="container fps (every sim step is one frame)")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="veryfast")
    ap.add_argument("--min_free_gb", type=float, default=5.0)
    ap.add_argument("--progress", default=None)


def check_args(a) -> None:
    if a.seed_mode == "per_episode" and a.seed_base is None:
        raise SystemExit("--seed_mode per_episode needs --seed_base")
    if a.seed_mode == "stream" and a.seed is None:
        raise SystemExit("--seed_mode stream needs --seed")
    if not 0 <= a.start_k <= a.n_eps:
        raise SystemExit(f"--start_k {a.start_k} outside 0..{a.n_eps}")
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found: the generator records every episode")


# ----------------------------------------------------------------------------- the loop
def run(ad, client, a, prog, pack, unpack) -> str:
    """Generate episodes k = start_k .. n_eps-1 of one condition. `ad`: sim adapter (reset, step, state, images,
    objects, convert, inference, is_running, env, helpers, max_episode_length, versions). Returns the stop status."""
    H, out = ad.helpers, Path(a.out_dir)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    cond_dir = out / "conditions" / a.cond
    cond_dir.mkdir(parents=True, exist_ok=True)
    elog = EventLog(out / "events.jsonl", a.exp_id, a.run_id)
    info = client.info
    cams = [k.split(".")[-1] for k in info["image_keys"]]
    horizon = min(a.action_horizon, info["chunk_size"])
    if info.get("mode") != "chunk":
        raise RuntimeError("the generator executes chunks (policy_mode chunk); the server answers single actions")
    rate = H["RateLimiter"](a.step_hz)
    max_steps = int(ad.max_episode_length)
    if a.max_policy_steps > 0:
        max_steps = min(max_steps, a.max_policy_steps)
    try:
        placed = H["PlacedCounter"](ad.env)
    except Exception as e:  # as in the evaluation: never let the metric break a rollout
        print(f"[placed] disabled: {type(e).__name__}: {e}")
        placed = lambda: None  # noqa: E731
        placed.ok = False
    judge = H["ProtocolJudge"](ad.env, placed, a.success_hold_steps, a.release_dist)
    n_obj = len(placed.oranges) if getattr(placed, "ok", False) else 3
    rest_lr = np.asarray(a.rest, dtype=np.float32)
    rest = ad.convert(rest_lr[None])
    sim_info = {"teacher_hello": info, "sim": ad.versions(), "ffmpeg": ffmpeg_version(), "cams": cams,
                "horizon": horizon, "max_steps": max_steps, "reused_source": ROLLOUT_SRC.name,
                "reused_source_sha256": H["reused_source_sha256"], "reused_names": H["reused_names"],
                "release_check": judge.release_check, "args": vars(a)}
    (cond_dir / "sim_info.json").write_text(json.dumps(jsonable(sim_info), indent=1, default=str), encoding="utf-8")
    elog.write("cond_sim_start", cond=a.cond, pair=a.pair, start_k=a.start_k, n_eps=a.n_eps, horizon=horizon,
               release_check=judge.release_check, sim=ad.versions())
    prog.emit("start", n_eps=a.n_eps, done_before=a.start_k, max_steps=max_steps, horizon=horizon,
              success_def=a.success_def, warmup_steps=a.warmup_steps, cams=cams, policy={"mode": info.get("mode")})
    rollouts = open(out / "rollouts_gen.jsonl", "a", encoding="utf-8")
    t_run, successes, status = time.time(), 0, "done"
    per_ep = a.seed_mode == "per_episode"
    need_reset = False
    if not per_ep:
        ad.reset(None, first=True)  # the evaluation's initial reset (seed from env_cfg.seed)
    for k in range(a.start_k, a.n_eps):
        ep_index = a.ep_offset + k
        free = disk_free_gb(out)
        if free < a.min_free_gb:
            elog.write("disk_warning", disk_free_gb=round(free, 2), min_free_gb=a.min_free_gb, cond=a.cond, next_k=k)
            prog.emit("disk_warning", disk_free_gb=round(free, 2), next_k=k)
            print(f"[gen] disk free {free:.2f} GB < {a.min_free_gb} GB -> stop before k={k}")
            status = "disk_stop"
            break
        seed_k = a.seed_base + k if per_ep else a.seed
        if per_ep:
            ad.reset(seed_k, first=(k == a.start_k))
            need_reset = False
        elif need_reset:  # as in the evaluation: exactly one reset per episode
            ad.reset(None, first=False)
            need_reset = False
        client.reset()
        judge.reset()
        prog.emit("ep_start", ep=k + 1, ep_index=ep_index)
        w = EpisodeWriter(out / "episodes" / f"ep_{ep_index:05d}", cams, n_obj, a.video_fps, a.crf, a.preset)
        try:
            rec = _episode(ad, client, a, prog, pack, unpack, H, placed, judge, w, rest, rest_lr, cams, horizon,
                           rate, max_steps, k)
        except BaseException:
            w.abort()
            raise
        if rec is None:  # simulation app stopped
            w.abort()
            prog.emit("error", msg="simulation app stopped")
            status = "app_stopped"
            break
        need_reset = rec.pop("_need_reset")
        successes += int(rec["success"])
        rec.update({"schema_version": SCHEMA_VERSION, "exp_id": a.exp_id, "run_id": a.run_id, "ts": now_iso(),
                    "wall_s": round(time.time() - t_run, 3), "cond": a.cond, "pair": a.pair, "ep_index": ep_index,
                    "k": k, "trial": k + 1, "seed": seed_k, "seed_mode": a.seed_mode, "task": a.task,
                    "success_def": a.success_def, "action_horizon": horizon, "warmup_steps": a.warmup_steps,
                    "max_policy_steps": a.max_policy_steps, "post_success_steps": a.post_success_steps,
                    "rest": [round(float(v), 2) for v in a.rest], "teacher": info.get("teacher", {}).get("name"),
                    "episode_dir": f"episodes/ep_{ep_index:05d}"})
        saved = w.close(rec)
        rec.update(saved)
        rec["disk_free_gb"] = round(disk_free_gb(out), 2)
        rollouts.write(json.dumps(jsonable(rec)) + "\n")
        rollouts.flush()
        prog.emit("ep_end", ep=k + 1, ep_index=ep_index, success=rec["success"], steps=rec["episode_len_steps"],
                  duration_s=rec["duration_s"], successes=successes, n_infer=rec["n_inferences"],
                  infer_ms=rec["mean_infer_ms"], max_placed=rec["max_objects_placed"], frames=saved["frames"],
                  mb=saved["mb"], n_switch=rec["n_switch_other"], n_release=rec["n_release"], n_place=rec["n_place"],
                  disk_free_gb=rec["disk_free_gb"], end_reason=rec["end_reason"])
        print(f"[gen] {a.cond} k={k} ep_{ep_index:05d} seed={seed_k}: success={rec['success']} "
              f"({rec['end_reason']}) steps={rec['episode_len_steps']} frames={saved['frames']} "
              f"switch={rec['n_switch_other']} release={rec['n_release']} place={rec['n_place']} {saved['mb']:.1f} MB")
    rollouts.close()
    prog.emit("done", successes=successes, n_eps=a.n_eps, status=status)
    elog.write("cond_sim_end", cond=a.cond, status=status, successes=successes)
    return status


def _episode(ad, client, a, prog, pack, unpack, H, placed, judge, w, rest, rest_lr, cams, horizon, rate, max_steps, k):
    to_numpy = H["to_numpy"]
    # --- warmup: hold the rest pose (the evaluation: outside inference mode, no termination checks) ---
    for _ in range(a.warmup_steps):
        w.frame(PHASES["warmup"], 0, ad.state(), ad.images(cams), rest_lr, -1, -1, 255, False, ad.objects(placed))
        ad.step(rest)
        rate.sleep(ad.env)
    layout = H["oranges_layout"](placed) if getattr(placed, "ok", False) else None
    state0 = ad.state()
    success = time_out = success_leisaac = success_protocol = False
    end_reason = success_step = success_dist = post_end = None
    steps = n_infer = post_n = 0
    infer_s = 0.0
    n_placed = max_placed = None
    protocol = a.success_def == "protocol_v1"
    phase, auto_reset, stop = PHASES["policy"], False, False
    events, rows_other, n_release, n_to_other, n_to_main, rows_place = [], 0, 0, 0, 0, 0
    why_n = {"open": 0, "folded": 0, "idle": 0}
    place_n = {w: 0 for w in PLACE_WHY if w}  # placements looked at (policy phase), by outcome
    t_ep = time.time()
    with ad.inference():
        while ad.is_running() and not stop:
            state, images = ad.state(), ad.images(cams)
            t0 = time.time()
            rep = client.call({"cmd": "infer", "state": pack(np.asarray(state, dtype=np.float32).reshape(-1)),
                               "images": {c: pack(np.asarray(v, dtype=np.uint8)) for c, v in images.items()}})
            chunk = unpack(rep["actions"])
            infer_s += time.time() - t0
            n_infer += 1
            mt = rep.get("teacher")
            actions = ad.convert(chunk)
            w.query(mt, rep.get("infer_ms"))
            model = MODELS.get(mt.get("model"), 255) if mt else 255
            release = bool(mt and mt.get("release"))
            pl = (mt.get("place") or {}) if mt else {}
            placing = bool(pl.get("replaced"))
            if mt and (mt.get("event") or release or pl.get("why")):
                in_policy = phase == PHASES["policy"]
                base = {"frame": w.n_frames(), "policy_step": steps, "query": n_infer - 1,
                        "phase": "policy" if in_policy else "post"}
                if mt.get("event") == "other":
                    events.append(dict(base, kind="switch_other", why=mt.get("why"), still_n=mt["stall"]["still_n"]))
                    if in_policy:
                        n_to_other += 1
                        why_n[mt.get("why")] = why_n.get(mt.get("why"), 0) + 1
                elif mt.get("event") == "main":
                    events.append(dict(base, kind="switch_main", move_m=mt.get("move_m")))
                    n_to_main += int(in_policy)
                if release:
                    events.append(dict(base, kind="release", held_still_n=mt["held"]["still_n"]))
                    n_release += int(in_policy)
                if pl.get("why"):
                    events.append(dict(base, kind="place", why=pl["why"], done=pl.get("done"), dist=pl.get("dist"),
                                       gap=pl.get("gap"), goal=pl.get("goal"), rows=pl.get("rows")))
                    if in_policy:
                        place_n[pl["why"]] = place_n.get(pl["why"], 0) + 1
            for i in range(horizon):
                if i:
                    state, images = ad.state(), ad.images(cams)
                w.frame(phase, steps + post_n + 1, state, images, chunk[i], n_infer - 1, i, model, release,
                        ad.objects(placed), placing)
                terminated, timed_out = ad.step(actions[i: i + 1])
                if phase == PHASES["policy"]:
                    steps += 1
                    rows_other += int(model == MODELS["other"])
                    rows_place += int(placing)
                else:
                    post_n += 1
                if terminated:  # LeIsaac task_done (stricter than protocol_v1); env auto-reset already
                    auto_reset = stop = True
                    if phase == PHASES["policy"]:
                        success = success_leisaac = True
                        end_reason, success_step = "leisaac_success", steps
                    else:
                        post_end = "leisaac_terminated"
                    break
                if timed_out:  # env timeout; auto-reset already
                    auto_reset = stop = True
                    if phase == PHASES["policy"]:
                        time_out, end_reason = True, "env_timeout"
                    else:
                        post_end = "env_timeout"
                    break
                n_now, ok_now, ok_succ = judge.update(steps + post_n)  # objects not yet moved by any reset
                w.after(n_now, ok_now, judge.hold, judge.last_dist)
                if n_now is not None:
                    n_placed = n_now
                    if phase == PHASES["policy"]:
                        max_placed = max(max_placed or 0, n_now)
                if phase == PHASES["policy"]:
                    if protocol and ok_succ:
                        success = success_protocol = True
                        end_reason, success_step, success_dist = "protocol_success", steps, judge.last_dist
                        if a.post_success_steps > 0:
                            phase = PHASES["post"]  # the rest of this chunk and later queries are post-success
                        else:
                            stop = True
                            break
                    elif a.max_policy_steps > 0 and steps >= a.max_policy_steps:
                        time_out, end_reason, stop = True, "policy_time_limit", True
                        break
                elif post_n >= a.post_success_steps:
                    post_end, stop = "done", True
                    break
                rate.sleep(ad.env)
            if not stop:
                el = time.time() - t_ep
                prog.tick(ep=k + 1, steps=steps + post_n, n_infer=n_infer, sps=round((steps + post_n) / max(el, 1e-6), 1),
                          infer_ms=round(1000 * infer_s / n_infer, 1))
    if not ad.is_running():
        return None
    return {
        "_need_reset": not auto_reset,
        "success": success, "success_leisaac": success_leisaac, "success_protocol": success_protocol,
        "end_reason": end_reason, "success_step": success_step, "notes": "timeout" if time_out else "",
        "n_objects_placed": n_placed, "max_objects_placed": max_placed,
        "first_all_placed_step": judge.first_all_placed, "release_check": judge.release_check,
        "min_grip_orange_dist_m": None if judge.last_dist is None else round(judge.last_dist, 4),
        "success_grip_orange_dist_m": None if success_dist is None else round(success_dist, 4),
        "episode_len_steps": steps, "post_steps": post_n, "post_end": post_end,
        "n_inferences": n_infer, "mean_infer_ms": round(1000 * infer_s / max(n_infer, 1), 1),
        "n_switch_other": n_to_other, "n_switch_main": n_to_main, "n_release": n_release, "switch_why": why_n,
        "rows_other": rows_other, "n_place": place_n["moved"], "place_why": place_n, "rows_place": rows_place,
        "events": events, "init_layout": layout,
        "state0": [round(float(v), 2) for v in to_numpy(state0)], "duration_s": round(time.time() - t_ep, 2),
    }


def bridge_modules():
    sys.path.insert(0, str(SIM))
    from act_bridge import BridgeClient, pack, unpack  # noqa: E402

    return BridgeClient, pack, unpack
