#!/usr/bin/env python3
"""Distillation-data generation on the HANDS PC: teacher server + Isaac sim per condition, every sim step recorded.

    python3 sim/gen.py run configs/gen/distill_swepl_pilot.yaml        # live progress; Ctrl-C stops cleanly
    python3 sim/gen.py run --resume latest                           # continue an interrupted run (exact in per_episode)
    python3 sim/gen.py run configs/gen/distill_swepl_pilot.yaml --mock # pipeline test: fake teacher + fake sim (any machine)
    python3 sim/gen.py watch [RUN]                                   # re-attach to a running generation
    python3 sim/gen.py summary [RUN] [--target 500] [--md]          # success, switch/release, time & disk per episode
    python3 sim/gen.py compare RUN --ref <rollouts.jsonl>           # paired check against an evaluation (teacher repro)
    python3 sim/gen.py list

One condition = one teacher pair (sim/teacher_server.py, `envs.policy`) + one sim process (sim/gen_rollout.py,
`envs.sim`), run one after another on the one GPU. Output: runs/gen/<run>/ (git-ignored)
  plan.json  manifest.json  events.jsonl  rollouts_gen.jsonl  progress.jsonl  system.jsonl  logs/
  conditions/<cond>/sim_info.json  episodes/ep_XXXXX/{front.mp4, wrist.mp4, steps.npz, meta.json}
Seeds: per_episode = seed_base + global episode index (never an evaluation seed: config `forbidden_seeds`);
stream = one env seed per condition, as the evaluation (teacher reproduction runs, `purpose: repro`).
Stdlib only (runs with the system python3 or any env); YAML configs need PyYAML, JSON configs do not.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
SIM = REPO / "sim"
MOCK = REPO / "tests" / "mock_sim"
RUNS = Path(os.environ.get("AIKU_GEN_RUNS") or REPO / "runs" / "gen")  # env override: tests write to a tmp dir
sys.path.insert(0, str(SIM))
from eval import (  # noqa: E402  (helpers of the evaluation orchestrator; eval.py itself is unchanged)
    Tail,
    bar,
    find_conda,
    git_info,
    gpu_line,
    hms,
    orchestrator_alive,
    pick_port,
    read_jsonl,
    wilson,
)
from gen_core import EventLog, disk_free_gb, now_iso  # noqa: E402

# Teachers measured on HANDS (h_eval, protocol_v1, 6 pairs x 50 episodes). A config names one; any of these keys set in
# the config (or per condition: main_ckpt, other_ckpt) overrides the preset.
TEACHERS = {
    "8-2": {  # Notion "3. 문제2": 267/300
        "main_ckpt": "rp_r2clean_d0_{pair}/checkpoints/040000/pretrained_model",
        "other_ckpt": "rp_a2s_{pair}/checkpoints/040000/pretrained_model", "ema": False, "place_free": "off"},
    "swepl": {  # h_eval/20261220-*_swepl_*: 283/300 (EMA weights saved as a plain pretrained_model; place_free on)
        "main_ckpt": "rp_r2d0e_{pair}ema/checkpoints/040000/pretrained_model",
        "other_ckpt": "rp_a2s_{pair}/checkpoints/040000/pretrained_model", "ema": False, "place_free": "on"},
}
TEACHER_KEYS = ("main_ckpt", "other_ckpt", "ema", "place_free")

DEFAULTS = {
    "exp_id": "distill",
    "purpose": "generation",  # generation | repro (repro = evaluation of the teacher; curate_distill.py refuses it)
    "teacher": "swepl",  # a TEACHERS preset (or any label, with main_ckpt / other_ckpt / ema / place_free all set)
    "task": "LeIsaac-SO101-PickOrange-v0",
    "ckpt_root": "~/handiku/aiku-hands/runs/rp",
    "seed_mode": "per_episode",
    "seed_base": None,
    "forbidden_seeds": [1000],
    "episode_length_s": 60.0,
    "warmup_steps": 120,
    "rest": [27.3, -99.7, 96.6, 67.5, 30.6, 9.0],
    "action_horizon": 25,
    "success_def": "protocol_v1",
    "success_hold_steps": 60,
    "release_dist": 0.10,
    "max_policy_steps": 1800,
    "post_success_steps": 300,
    "step_hz": 0,
    "video_fps": 30,
    "crf": 18,
    "preset": "veryfast",
    "min_free_gb": 5.0,
    "device": "cuda",
    "port": 5790,
    "envs": {"policy": "lerobot070", "sim": "leisaac"},
    "server_timeout_s": 600,
    "sim_close_grace_s": 90,
    "sysmon_s": 30,
    "conditions": [],  # per condition: pair, episodes, [name, seed (stream), main_ckpt, other_ckpt]
}


# ----------------------------------------------------------------------------- config
def load_cfg(path: str) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml

        user = yaml.safe_load(text)
    except ImportError:
        user = json.loads(text)
    cfg = json.loads(json.dumps(DEFAULTS))
    envs = dict(cfg["envs"], **(user.pop("envs", None) or {}))
    cfg.update(user)
    cfg["envs"] = envs
    preset = TEACHERS.get(str(cfg["teacher"]), {})
    for k in TEACHER_KEYS:
        if cfg.get(k) is None:
            if k not in preset:
                sys.exit(f"teacher {cfg['teacher']!r} is not a preset ({', '.join(TEACHERS)}): set {k} in the config")
            cfg[k] = preset[k]
    if isinstance(cfg["place_free"], bool):  # YAML 1.1 reads a bare on / off as a boolean
        cfg["place_free"] = "on" if cfg["place_free"] else "off"
    if cfg["place_free"] not in ("off", "on", "strict"):
        sys.exit(f"place_free must be off | on | strict, not {cfg['place_free']!r}")
    return cfg


def cond_name(c: dict) -> str:
    return c.get("name") or str(c["pair"])


def plan_conditions(cfg: dict) -> List[dict]:
    """Resolve checkpoints, episode index ranges and seeds; refuse seeds that collide."""
    out, off = [], 0
    root = Path(os.path.expanduser(cfg["ckpt_root"]))
    for c in cfg["conditions"]:
        c = dict(c)
        c["name"] = cond_name(c)
        n = int(c["episodes"])
        c["ep_offset"] = off
        for key in ("main_ckpt", "other_ckpt"):
            p = Path(os.path.expanduser(str(c.get(key) or cfg[key]).format(pair=c["pair"])))
            c[key] = str(p if p.is_absolute() else root / p)
        if cfg["seed_mode"] == "per_episode":
            if cfg.get("seed_base") is None:
                sys.exit("seed_mode per_episode needs seed_base")
            c["seed_base"] = int(cfg["seed_base"]) + off
            c["seeds"] = [c["seed_base"], c["seed_base"] + n - 1]
        else:
            if c.get("seed") is None:
                sys.exit(f"seed_mode stream: condition {c['name']} needs seed")
            c["seeds"] = [int(c["seed"]), int(c["seed"])]
        out.append(c)
        off += n
    if len({c["name"] for c in out}) != len(out):
        sys.exit("condition names must be unique")
    forbidden = set(int(s) for s in cfg.get("forbidden_seeds") or [])
    if cfg["seed_mode"] == "per_episode":
        used = [s for c in out for s in range(c["seeds"][0], c["seeds"][1] + 1)]
        bad = sorted(forbidden.intersection(used))
        if bad:
            sys.exit(f"generation seeds collide with forbidden (evaluation) seeds: {bad[:10]}")
        if cfg.get("purpose") == "generation":
            lo, hi = min(used), max(used)
            near = sorted(s for s in forbidden if lo <= s <= hi)
            if near:
                sys.exit(f"forbidden seeds inside the generation range {lo}..{hi}: {near[:10]}")
    elif cfg.get("purpose") == "generation":
        sys.exit("purpose generation needs seed_mode per_episode (stream seeds are evaluation streams)")
    return out


def seed_list(conds: List[dict], cfg: dict) -> list:
    if cfg["seed_mode"] == "per_episode":
        return [{"cond": c["name"], "first": c["seeds"][0], "last": c["seeds"][1], "n": c["episodes"],
                 "ep_index": [c["ep_offset"], c["ep_offset"] + c["episodes"] - 1]} for c in conds]
    return [{"cond": c["name"], "stream_seed": c["seeds"][0], "n": c["episodes"]} for c in conds]


# ----------------------------------------------------------------------------- run directory helpers
def resolve_run(arg: Optional[str]) -> Path:
    if not arg or arg == "latest":
        p = RUNS / "latest"
        if not p.exists():
            sys.exit(f"no runs yet in {RUNS}")
        return p.resolve()
    p = Path(arg)
    if not p.exists() and (RUNS / arg).exists():
        p = RUNS / arg
    if not p.exists():
        sys.exit(f"no such run: {arg}")
    return p.resolve()


def done_by_cond(rd: Path) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in read_jsonl(rd / "rollouts_gen.jsonl"):
        if (rd / r.get("episode_dir", "")).is_dir():
            out[r["cond"]] = out.get(r["cond"], 0) + 1
    return out


def write_manifest(rd: Path, plan: dict) -> None:
    conds = {}
    for c in plan["_conditions"]:
        f = rd / "conditions" / c["name"] / "sim_info.json"
        si = json.loads(f.read_text()) if f.exists() else {}
        hello = si.get("teacher_hello", {})
        conds[c["name"]] = {
            "pair": c["pair"], "episodes": c["episodes"], "ep_offset": c["ep_offset"], "seeds": c["seeds"],
            "main_ckpt": c["main_ckpt"], "other_ckpt": c["other_ckpt"],
            "teacher": hello.get("teacher"), "policy_info": {k: v for k, v in hello.items() if k != "teacher"},
            "sim": si.get("sim"), "ffmpeg": si.get("ffmpeg"), "reused_source_sha256": si.get("reused_source_sha256"),
            "release_check": si.get("release_check"), "horizon": si.get("horizon"), "max_steps": si.get("max_steps"),
        }
    man = {
        "schema_version": 1, "exp_id": plan["exp_id"], "run_id": rd.name, "purpose": plan["purpose"],
        "teacher": plan["teacher"], "teacher_cfg": {k: plan.get(k) for k in TEACHER_KEYS},
        "created": plan["_created"], "updated": now_iso(), "host": plan["_host"],
        "git": plan["_git"], "config_file": plan.get("_config_file"), "mock": plan.get("_mock", False),
        "seed_mode": plan["seed_mode"], "seeds": seed_list(plan["_conditions"], plan),
        "forbidden_seeds": plan.get("forbidden_seeds"),
        "recording": {k: plan[k] for k in ("video_fps", "crf", "preset", "post_success_steps", "warmup_steps")}
        | {"sim_hz": 60, "frame": "one frame per sim step; container fps = video_fps (the human dataset's 30)"},
        "protocol": {k: plan[k] for k in ("success_def", "success_hold_steps", "release_dist", "max_policy_steps",
                                           "action_horizon", "episode_length_s", "rest", "task")},
        "conditions": conds,
    }
    tmp = rd / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, rd / "manifest.json")


# ----------------------------------------------------------------------------- progress state + rendering
class State:
    def __init__(self, plan: dict):
        self.plan = plan
        self.order = [c["name"] for c in plan["_conditions"]]
        self.c: Dict[str, dict] = {c["name"]: {"stage": "pending", "n_eps": c["episodes"], "done": 0, "succ": 0,
                                              "sw": 0, "rel": 0, "pl": 0, "ep": 0, "steps": 0, "max_steps": None, "sps": None,
                                              "infer_ms": None, "t_stage": None, "load_s": None, "ep_s": [], "mb": [],
                                              "rc": None, "disk": None}
                                   for c in plan["_conditions"]}
        self.t_start, self.ended, self.notes = None, None, []

    def apply(self, e: dict) -> None:
        ev, t, cond = e.get("ev"), e.get("t", time.time()), e.get("cond")
        s = self.c.get(cond) if cond else None
        if ev == "run_start":
            self.t_start, self.ended = t, None
            for n, k in (e.get("done") or {}).items():
                if n in self.c:
                    self.c[n]["done"] = k
                    if k >= self.c[n]["n_eps"]:
                        self.c[n]["stage"] = "done"
        elif ev == "run_end":
            self.ended = e.get("status", "done")
        elif ev == "note":
            self.notes = (self.notes + [e.get("msg", "")])[-3:]
        elif s is None:
            return
        elif ev == "server_start":
            s.update(stage="server", t_stage=t)
        elif ev == "sim_start":
            s.update(stage="loading", t_stage=t)
        elif ev == "start":
            s.update(stage="running", max_steps=e.get("max_steps"))
            if s["t_stage"]:
                s["load_s"] = t - s["t_stage"]
        elif ev == "ep_start":
            s.update(ep=e.get("ep", 0), steps=0)
        elif ev == "step":
            s.update(steps=e.get("steps", 0), sps=e.get("sps"), infer_ms=e.get("infer_ms"))
        elif ev == "ep_end":
            s["done"] = e.get("ep", s["done"])
            s["succ"] += int(bool(e.get("success")))
            s["sw"] += int(e.get("n_switch") or 0)
            s["rel"] += int(e.get("n_release") or 0)
            s["pl"] += int(e.get("n_place") or 0)
            s["ep_s"].append(e.get("duration_s", 0.0))
            s["mb"].append(e.get("mb", 0.0))
            s["disk"] = e.get("disk_free_gb")
        elif ev == "disk_warning":
            self.notes = (self.notes + [f"{cond}: disk {e.get('disk_free_gb')} GB free -> stopped"])[-3:]
        elif ev == "done":
            s["stage"] = "closing"
        elif ev == "error":
            self.notes = (self.notes + [f"{cond}: {e.get('msg', '')}"])[-3:]
        elif ev == "cond_done":
            s.update(stage=e.get("status", "done"), rc=e.get("rc"))

    def done_seen(self, name: str) -> bool:
        return self.c[name]["stage"] in ("closing", "done", "disk_stop")

    def eta(self) -> Optional[float]:
        ep_s = [x for s in self.c.values() for x in s["ep_s"]]
        if not ep_s:
            return None
        ep_avg = sum(ep_s) / len(ep_s)
        loads = [s["load_s"] for s in self.c.values() if s["load_s"]]
        load = sum(loads) / len(loads) if loads else 150.0
        rem = 0.0
        for s in self.c.values():
            if s["stage"] in ("done", "crashed", "aborted", "disk_stop"):
                continue
            left = max(0, s["n_eps"] - s["done"])
            rem += left * ep_avg + (0 if s["stage"] in ("running", "closing") else load + 15)
        return rem


def render(st: State, rd: Path, gpu: str = "") -> List[str]:
    p, now = st.plan, time.time()
    tot = sum(s["n_eps"] for s in st.c.values())
    done = sum(s["done"] for s in st.c.values())
    succ = sum(s["succ"] for s in st.c.values())
    mb = [x for s in st.c.values() for x in s["mb"]]
    disk = next((s["disk"] for s in reversed(list(st.c.values())) if s["disk"] is not None), None)
    el = now - st.t_start if st.t_start else None
    head = f"aiku-hands distill gen · teacher {p['teacher']} · {rd.name}"
    sub = (f"episodes {done}/{tot} · succ {succ}" + (f" ({100 * succ / done:.0f}%)" if done else "")
           + f" · elapsed {hms(el)} · ETA {hms(st.eta())}"
           + (f" · {sum(mb) / 1e3:.2f} GB raw" if mb else "") + (f" · disk free {disk:.1f} GB" if disk else "")
           + (f" · {gpu}" if gpu else ""))
    L = [head, sub, "─" * min(100, max(len(head), len(sub)))]
    for n in st.order:
        s = st.c[n]
        k, m = s["succ"], s["done"]
        rate = f"{k}/{m}" + (f" ({100 * k / m:.0f}%)" if m else "") + f" · sw {s['sw']} · rel {s['rel']} · pl {s['pl']}"
        if s["stage"] == "pending":
            L.append(f" ·  {n:<12} pending ({s['n_eps']} eps)")
        elif s["stage"] == "done":
            L.append(f" ✓  {n:<12} {m}/{s['n_eps']} eps · succ {rate}")
        elif s["stage"] in ("crashed", "aborted", "disk_stop"):
            L.append(f" ✗  {n:<12} {s['stage']} (rc={s['rc']}) after {m} eps, succ {rate}  → logs/sim_{n}.log")
        else:
            L.append(f" ▶  {n:<12} {bar(m / max(s['n_eps'], 1), 20)} {m:>3}/{s['n_eps']} eps · succ {rate}")
            if s["stage"] == "server":
                L.append(f"      starting teacher server … {hms(now - (s['t_stage'] or now))}")
            elif s["stage"] == "loading":
                L.append(f"      loading Isaac Sim (≈2 min) … {hms(now - (s['t_stage'] or now))}")
            elif s["stage"] == "closing":
                L.append("      closing sim …")
            else:
                ms = s["max_steps"] or 0
                extra = [f"{s['sps']:.0f} st/s"] if s["sps"] else []
                extra += [f"infer {s['infer_ms']:.0f} ms"] if s["infer_ms"] else []
                L.append(f"      ep {s['ep']:>3} {bar(s['steps'] / ms if ms else 0, 20)} {s['steps']}/{ms or '?'} steps"
                         + (" · " + " · ".join(extra) if extra else ""))
    for note in st.notes:
        L.append(f" ! {note[:110]}")
    if st.ended:
        L.append(f"── run {st.ended} ──  python3 sim/gen.py summary {rd.name}")
    return L


class Display:
    def __init__(self, rd: Path, plan: dict):
        self.rd, self.st, self.tail = rd, State(plan), Tail(rd / "progress.jsonl")
        self.tty = sys.stdout.isatty()
        self.n_prev, self.t_draw, self.t_gpu, self.gpu = 0, 0.0, 0.0, ""

    def pump(self, force: bool = False) -> None:
        for e in self.tail.read():
            self.st.apply(e)
            if not self.tty and e.get("ev") in ("ep_end", "cond_done", "server_ready", "sim_start", "run_end", "error",
                                                "note", "disk_warning"):
                print(json.dumps({k: e[k] for k in e if k not in ("policy", "tb")}), flush=True)
        if not self.tty:
            return
        now = time.time()
        if not force and now - self.t_draw < 0.5:
            return
        if now - self.t_gpu > 5:
            self.gpu, self.t_gpu = gpu_line(), now
        self.t_draw = now
        cols = shutil.get_terminal_size((110, 30)).columns
        lines = [ln[: cols - 1] for ln in render(self.st, self.rd, self.gpu)]
        sys.stdout.write((f"\x1b[{self.n_prev}F" if self.n_prev else "") + "\x1b[J" + "\n".join(lines) + "\n")
        sys.stdout.flush()
        self.n_prev = len(lines)


# ----------------------------------------------------------------------------- system monitor
def gpu_apps(pgids: set) -> dict:
    """GPU memory of our own processes (process groups of the launched children) and of the whole GPU."""
    if not shutil.which("nvidia-smi"):
        return {}
    out = {}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        u, m, t = [float(x) for x in r.stdout.splitlines()[0].split(",")]
        out.update(gpu_util_pct=u, gpu_mem_used_mb=m, gpu_mem_total_mb=t)
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        ours = 0.0
        for line in r.stdout.splitlines():
            try:
                pid, mem = [x.strip() for x in line.split(",")]
                if os.getpgid(int(pid)) in pgids:
                    ours += float(mem)
            except (ValueError, ProcessLookupError, PermissionError):
                continue
        out["gpu_mem_ours_mb"] = ours
    except Exception:
        pass
    return out


class SysMon(threading.Thread):
    def __init__(self, rd: Path, plan: dict, runner: "Runner"):
        super().__init__(daemon=True)
        self.rd, self.plan, self.runner, self.stop = rd, plan, runner, threading.Event()
        self.t0 = time.time()

    def run(self) -> None:
        while not self.stop.is_set():
            rec = {"schema_version": 1, "exp_id": self.plan["exp_id"], "run_id": self.rd.name, "ts": now_iso(),
                   "wall_s": round(time.time() - self.t0, 1), "disk_free_gb": round(disk_free_gb(self.rd), 2)}
            rec.update(gpu_apps({p.pid for p in self.runner.procs if p.poll() is None}))
            with open(self.rd / "system.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self.stop.wait(self.plan.get("sysmon_s", 30))


# ----------------------------------------------------------------------------- run
class Runner:
    def __init__(self, cfg: dict, rd: Path, mock: bool):
        self.cfg, self.rd, self.mock = cfg, rd, mock
        self.conda = None if mock else find_conda()
        self.procs: List[subprocess.Popen] = []
        for d in ("logs", "episodes", "conditions"):
            (rd / d).mkdir(parents=True, exist_ok=True)
        self.ev_f = open(rd / "progress.jsonl", "a", encoding="utf-8", buffering=1)
        self.elog = EventLog(rd / "events.jsonl", cfg["exp_id"], rd.name)
        self.disp = Display(rd, cfg)

    def ev(self, ev: str, **kw) -> None:
        rec = {"ev": ev, "t": round(time.time(), 3)}
        rec.update(kw)
        self.ev_f.write(json.dumps(rec) + "\n")
        self.ev_f.flush()

    def py(self, env_key: str) -> List[str]:
        if self.mock:
            return [sys.executable, "-B", "-u"]
        return [self.conda, "run", "--no-capture-output", "-n", self.cfg["envs"][env_key], "python", "-B", "-u"]

    def launch(self, cmd: List[str], log: Path, extra_env: Optional[dict] = None) -> subprocess.Popen:
        f = open(log, "ab")
        f.write(("\n$ " + " ".join(cmd) + "\n").encode())
        f.flush()
        env = {k: v for k, v in os.environ.items() if k != "MOCK_GEN_FAIL_K"}  # test hook: only via extra_env
        env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", **(extra_env or {}))
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO), env=env, start_new_session=True)
        self.procs.append(p)
        return p

    def kill(self, p: Optional[subprocess.Popen], grace: float = 10.0) -> None:
        if p is None or p.poll() is not None:
            return
        for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                return
            t0 = time.time()
            while time.time() - t0 < wait:
                if p.poll() is not None:
                    return
                time.sleep(0.2)

    def wait(self, pred, timeout: Optional[float], alive: List[subprocess.Popen]) -> str:
        t0 = time.time()
        while True:
            self.disp.pump()
            if pred():
                return "ok"
            if any(p.poll() is not None for p in alive):
                return "died"
            if timeout is not None and time.time() - t0 > timeout:
                return "timeout"
            time.sleep(0.25)

    def run(self, todo: List[dict], start_k: Dict[str, int]) -> str:
        status = "done"
        for c in todo:
            r = self.run_cond(c, start_k.get(c["name"], 0))
            write_manifest(self.rd, self.cfg)
            if r == "disk_stop":
                self.ev("note", msg="disk below min_free_gb: later conditions not started")
                return "disk_stop"
            if r != "done":
                status = "partial"
        return status

    def run_cond(self, c: dict, k0: int) -> str:
        cfg, name = self.cfg, c["name"]
        port = pick_port(cfg["port"])
        slog = self.rd / "logs" / f"teacher_{name}.log"
        srv_cmd = self.py("policy") + [str(SIM / "teacher_server.py"), "--name", str(cfg["teacher"]), "--place_free",
                                       cfg["place_free"], "--port", str(port)] + (["--ema"] if cfg["ema"] else [])
        if self.mock:
            srv_cmd += ["--mock"]
        else:
            srv_cmd += ["--main_ckpt", c["main_ckpt"], "--other_ckpt", c["other_ckpt"], "--device", cfg["device"]]
        self.ev("server_start", cond=name, port=port)
        self.elog.write("server_start", cond=name, port=port, main_ckpt=c["main_ckpt"], other_ckpt=c["other_ckpt"])
        srv = self.launch(srv_cmd, slog)
        r = self.wait(lambda: slog.exists() and "listening on" in slog.read_text(errors="replace"),
                      cfg["server_timeout_s"], [srv])
        if r != "ok":
            self.ev("note", msg=f"teacher {name} {r} → logs/{slog.name}")
            self.ev("cond_done", cond=name, status="crashed", rc=srv.poll())
            self.elog.write("error", cond=name, where="teacher_server", status=r, exit_code=srv.poll(),
                            traceback_tail=slog.read_text(errors="replace").splitlines()[-30:] if slog.exists() else [])
            self.kill(srv)
            return "crashed"
        self.ev("server_ready", cond=name, port=port)
        script = MOCK / "mock_gen_rollout.py" if self.mock else SIM / "gen_rollout.py"
        cmd = self.py("sim") + [
            str(script), "--task", cfg["task"], "--policy_port", str(port), "--out_dir", str(self.rd),
            "--exp_id", cfg["exp_id"], "--run_id", self.rd.name, "--cond", name, "--pair", str(c["pair"]),
            "--ep_offset", str(c["ep_offset"]), "--n_eps", str(c["episodes"]), "--start_k", str(k0),
            "--seed_mode", cfg["seed_mode"], "--episode_length_s", str(cfg["episode_length_s"]),
            "--action_horizon", str(cfg["action_horizon"]), "--warmup_steps", str(cfg["warmup_steps"]),
            "--rest", *[str(v) for v in cfg["rest"]], "--step_hz", str(cfg["step_hz"]),
            "--success_def", cfg["success_def"], "--success_hold_steps", str(cfg["success_hold_steps"]),
            "--release_dist", str(cfg["release_dist"]), "--max_policy_steps", str(cfg["max_policy_steps"]),
            "--post_success_steps", str(cfg["post_success_steps"]), "--video_fps", str(cfg["video_fps"]),
            "--crf", str(cfg["crf"]), "--preset", cfg["preset"], "--min_free_gb", str(cfg["min_free_gb"]),
            "--progress", str(self.rd / "progress.jsonl"), "--headless", "--enable_cameras",
        ]
        cmd += ["--seed_base", str(c["seed_base"])] if cfg["seed_mode"] == "per_episode" else ["--seed", str(c["seed"])]
        self.ev("sim_start", cond=name)
        self.elog.write("sim_start", cond=name, start_k=k0, n_eps=c["episodes"], seeds=c["seeds"])
        p = self.launch(cmd, self.rd / "logs" / f"sim_{name}.log", extra_env=c.get("_env"))
        self.wait(lambda: self.disp.st.done_seen(name), None, [p])
        if self.disp.st.done_seen(name) and p.poll() is None:  # Isaac Sim sometimes hangs on close
            if self.wait(lambda: p.poll() is not None, cfg["sim_close_grace_s"], []) != "ok":
                self.kill(p)
        rc = p.wait()
        self.disp.pump()
        self.kill(srv)
        done = done_by_cond(self.rd).get(name, 0)
        disk_stop = any(e.get("type") == "disk_warning" and e.get("cond") == name
                        for e in read_jsonl(self.rd / "events.jsonl"))
        status = "disk_stop" if disk_stop else ("done" if done >= c["episodes"] else "crashed")
        self.ev("cond_done", cond=name, status=status, rc=rc)
        self.elog.write("cond_done", cond=name, status=status, exit_code=rc, episodes_done=done)
        if status == "crashed":
            log = self.rd / "logs" / f"sim_{name}.log"
            tail = log.read_text(errors="replace").splitlines()[-30:] if log.exists() else []
            self.elog.write("error", cond=name, where="sim", exit_code=rc, traceback_tail=tail)
            self.ev("note", msg=f"{name} crashed rc={rc} after {done} eps: {(tail or [''])[-1][:80]}")
        self.disp.pump(force=True)
        return status

    def shutdown(self) -> None:
        for p in self.procs:
            self.kill(p, grace=5.0)


def cmd_run(a) -> int:
    if a.resume:
        rd = resolve_run(a.resume)
        cfg = json.loads((rd / "plan.json").read_text())
        mock = cfg.get("_mock", False)
        done = done_by_cond(rd)
        if cfg["seed_mode"] == "stream" and any(done.values()):
            print("note: stream-mode resume restarts the condition's seed stream: later layouts differ from an "
                  "uninterrupted run")
    else:
        if not a.config:
            sys.exit("usage: gen.py run CONFIG.yaml  (or --resume latest)")
        cfg = load_cfg(a.config)
        if a.episodes:
            for c in cfg["conditions"]:
                c["episodes"] = a.episodes
        mock = a.mock
        cfg["_mock"] = mock
        try:
            cfg["_config_file"] = str(Path(a.config).resolve().relative_to(REPO))
        except ValueError:
            cfg["_config_file"] = a.config
        cfg["_conditions"] = plan_conditions(cfg)
        if not mock:
            missing = [p for c in cfg["_conditions"] for p in (c["main_ckpt"], c["other_ckpt"]) if not Path(p).is_dir()]
            if missing:
                print("missing teacher checkpoints:\n  " + "\n  ".join(missing))
                return 2
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        rd = RUNS / f"{stamp}_{Path(a.config).stem}{'_mock' if mock else ''}"
        rd.mkdir(parents=True)
        cfg["_created"] = datetime.now().astimezone().isoformat(timespec="seconds")
        cfg["_host"] = socket.gethostname()
        cfg["_git"] = git_info()
        (rd / "plan.json").write_text(json.dumps(cfg, indent=2))
        done = {}
    for c in cfg["_conditions"]:  # test hook (mock only): crash one episode
        if mock and os.environ.get("MOCK_GEN_FAIL_K") and c["name"] == os.environ.get("MOCK_GEN_FAIL_COND", c["name"]):
            c["_env"] = {"MOCK_GEN_FAIL_K": os.environ["MOCK_GEN_FAIL_K"]}
    free = disk_free_gb(rd)
    if free < cfg["min_free_gb"]:
        EventLog(rd / "events.jsonl", cfg["exp_id"], rd.name).write("disk_warning", disk_free_gb=round(free, 2))
        print(f"disk free {free:.1f} GB < {cfg['min_free_gb']} GB: not starting")
        return 3
    latest = RUNS / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(rd.name)
    (rd / "orchestrator.pid").write_text(str(os.getpid()))
    todo = [c for c in cfg["_conditions"] if done.get(c["name"], 0) < c["episodes"]]
    runner = Runner(cfg, rd, mock)
    write_manifest(rd, cfg)
    mon = SysMon(rd, cfg, runner)
    mon.start()

    def on_sig(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGHUP, on_sig)
    runner.ev("run_start", done=done, n_todo=len(todo), pid=os.getpid())
    runner.elog.write("run_start", cmdline=sys.argv, resume=bool(a.resume), done=done, pid=os.getpid(),
                      git=cfg["_git"], disk_free_gb=round(free, 2))
    status, t0 = "aborted", time.time()
    try:
        status = runner.run(todo, done)
    except KeyboardInterrupt:
        runner.ev("note", msg="interrupted → stopping children (resume: gen.py run --resume latest)")
    finally:
        runner.shutdown()
        mon.stop.set()
        write_manifest(rd, cfg)
        runner.ev("run_end", status=status)
        runner.elog.write("run_end", status=status, total_wall_s=round(time.time() - t0, 1),
                          counts=done_by_cond(rd), disk_free_gb=round(disk_free_gb(rd), 2))
        runner.disp.pump(force=True)
        try:
            (rd / "orchestrator.pid").unlink()
        except FileNotFoundError:
            pass
    print()
    summarize(rd, md=False, target=None)
    return 0 if status == "done" else 1


def cmd_watch(a) -> int:
    rd = resolve_run(a.run)
    t0 = time.time()
    while not (rd / "plan.json").exists():
        if time.time() - t0 > 30:
            sys.exit(f"{rd}: no plan.json")
        time.sleep(0.5)
    disp = Display(rd, json.loads((rd / "plan.json").read_text()))
    if not disp.tty:
        print("(not a TTY: printing events; use `ssh -t` for live bars)")
    try:
        while True:
            disp.pump()
            if disp.st.ended:
                disp.pump(force=True)
                print()
                summarize(rd, md=False, target=None)
                return 0
            if not orchestrator_alive(rd) and time.time() - t0 > 5:
                disp.pump(force=True)
                print(f"\n(orchestrator is not running. resume: python3 sim/gen.py run --resume {rd.name})")
                return 1
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\n(detached; the run keeps going)")
        return 0


# ----------------------------------------------------------------------------- summary / compare / list
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _f(x, fmt="{:.1f}"):
    return "-" if x is None else fmt.format(x)


def summarize(rd: Path, md: bool, target: Optional[int]) -> dict:
    plan = json.loads((rd / "plan.json").read_text())
    recs = read_jsonl(rd / "rollouts_gen.jsonl")
    rows, out = [], {"run": rd.name, "conditions": {}}
    groups = [(c["name"], [r for r in recs if r.get("cond") == c["name"]]) for c in plan["_conditions"]]
    groups.append(("ALL", recs))
    for name, rs in groups:
        n, k = len(rs), sum(bool(r.get("success")) for r in rs)
        lo, hi = wilson(k, n)
        ends: Dict[str, int] = {}
        for r in rs:
            ends[r.get("end_reason") or "?"] = ends.get(r.get("end_reason") or "?", 0) + 1
        s = {"n": n, "success": k, "rate": k / n if n else None, "wilson95": [lo, hi], "end_reasons": ends,
             "policy_steps_mean": _mean([r.get("episode_len_steps") for r in rs]),
             "policy_steps_success_mean": _mean([r.get("episode_len_steps") for r in rs if r.get("success")]),
             "frames_mean": _mean([r.get("frames") for r in rs]), "frames_total": sum(r.get("frames") or 0 for r in rs),
             "mb_mean": _mean([r.get("mb") for r in rs]), "mb_total": sum(r.get("mb") or 0 for r in rs),
             "duration_s_mean": _mean([r.get("duration_s") for r in rs]),
             "switch_per_ep": _mean([r.get("n_switch_other") for r in rs]),
             "eps_with_switch": sum(1 for r in rs if (r.get("n_switch_other") or 0) > 0),
             "release_per_ep": _mean([r.get("n_release") for r in rs]),
             "eps_with_release": sum(1 for r in rs if (r.get("n_release") or 0) > 0),
             "place_per_ep": _mean([r.get("n_place") for r in rs]),
             "eps_with_place": sum(1 for r in rs if (r.get("n_place") or 0) > 0),
             "rows_place_share": (sum(r.get("rows_place") or 0 for r in rs)
                                  / max(1, sum(r.get("episode_len_steps") or 0 for r in rs))),
             "rows_other_share": (sum(r.get("rows_other") or 0 for r in rs)
                                  / max(1, sum(r.get("episode_len_steps") or 0 for r in rs))),
             "post_steps_mean": _mean([r.get("post_steps") for r in rs]),
             "infer_ms_mean": _mean([r.get("mean_infer_ms") for r in rs])}
        out["conditions"][name] = s
        rows.append((name, s))
    sysrecs = read_jsonl(rd / "system.jsonl")
    out["gpu_mem_ours_mb_max"] = max((r.get("gpu_mem_ours_mb") or 0 for r in sysrecs), default=None)
    out["gpu_mem_used_mb_max"] = max((r.get("gpu_mem_used_mb") or 0 for r in sysrecs), default=None)
    out["disk_free_gb_last"] = sysrecs[-1].get("disk_free_gb") if sysrecs else None
    st = State(plan)
    for e in read_jsonl(rd / "progress.jsonl"):
        st.apply(e)
    loads = [s["load_s"] for s in st.c.values() if s["load_s"]]
    out["sim_load_s_mean"] = _mean(loads)
    print(f"run {rd.name} · {plan['exp_id']} · teacher {plan['teacher']} · purpose {plan['purpose']} · "
          f"seed_mode {plan['seed_mode']} · git {plan.get('_git', {}).get('commit', '')[:8]}"
          + (" (MOCK)" if plan.get("_mock") else ""))
    hdr = ["cond", "n", "succ", "rate", "Wilson 95% CI", "steps|succ", "frames/ep", "MB/ep", "s/ep", "switch/ep",
           "eps sw", "release/ep", "eps rel", "place/ep", "eps pl", "rows other", "rows place", "ends"]
    fmt = []
    for name, s in rows:
        fmt.append((name, str(s["n"]), str(s["success"]), _f(s["rate"], "{:.2f}"),
                    "-" if not s["n"] else f"[{s['wilson95'][0]:.2f}, {s['wilson95'][1]:.2f}]",
                    _f(s["policy_steps_success_mean"], "{:.0f}"), _f(s["frames_mean"], "{:.0f}"), _f(s["mb_mean"]),
                    _f(s["duration_s_mean"]), _f(s["switch_per_ep"], "{:.2f}"), str(s["eps_with_switch"]),
                    _f(s["release_per_ep"], "{:.2f}"), str(s["eps_with_release"]), _f(s["place_per_ep"], "{:.2f}"),
                    str(s["eps_with_place"]), f"{100 * s['rows_other_share']:.1f}%", f"{100 * s['rows_place_share']:.1f}%",
                    " ".join(f"{k}:{v}" for k, v in sorted(s["end_reasons"].items()))))
    if md:
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
        for f in fmt:
            print("| " + " | ".join(f) + " |")
    else:
        w = [max(len(h), *(len(f[i]) for f in fmt)) for i, h in enumerate(hdr)]
        print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
        for f in fmt:
            print("  ".join(x.ljust(w[i]) for i, x in enumerate(f)))
    a_ = out["conditions"]["ALL"]
    print(f"GPU memory (ours, max) {_f(out['gpu_mem_ours_mb_max'], '{:.0f}')} MB · GPU used (all, max) "
          f"{_f(out['gpu_mem_used_mb_max'], '{:.0f}')} MB · sim load {_f(out['sim_load_s_mean'], '{:.0f}')} s · "
          f"disk free {_f(out['disk_free_gb_last'])} GB")
    if target and a_["n"]:
        n_cond = len(plan["_conditions"])
        eta = target * a_["duration_s_mean"] + n_cond * ((out["sim_load_s_mean"] or 150) + 30)
        out["projection"] = {"target": target, "eta_s": eta, "disk_gb": target * a_["mb_mean"] / 1e3,
                             "successes": target * a_["rate"]}
        print(f"projection for {target} episodes ({n_cond} conditions): ≈{hms(eta)} · ≈{target * a_['mb_mean'] / 1e3:.1f} GB"
              f" raw · ≈{target * a_['rate']:.0f} successful episodes (at the rate above)")
    print("(n is small: compare by CI overlap, not point estimates; docs/04)")
    return out


def cmd_summary(a) -> int:
    out = summarize(resolve_run(a.run), md=a.md, target=a.target)
    if a.json:
        print(json.dumps(out, indent=1, default=str))
    return 0


def cmd_compare(a) -> int:
    """Pair this run's episodes with an evaluation's rollouts by trial number (stream mode, same seed): does the
    teacher reproduce the evaluation? Layout = plate + orange xy at episode start (`init_layout`)."""
    rd = resolve_run(a.run)
    gen = {r["trial"]: r for r in read_jsonl(rd / "rollouts_gen.jsonl") if (not a.cond or r.get("cond") == a.cond)}
    ref = {r["trial"]: r for r in read_jsonl(Path(a.ref))}
    both = sorted(set(gen) & set(ref))
    if not both:
        sys.exit("no common trials")

    def lay_diff(x, y):
        if not x or not y:
            return None
        p = [*x["plate"], *[v for o in x["oranges"] for v in o]]
        q = [*y["plate"], *[v for o in y["oranges"] for v in o]]
        return max(abs(u - v) for u, v in zip(p, q))

    d = [lay_diff(gen[t].get("init_layout"), ref[t].get("init_layout")) for t in both]
    same = [x is not None and x <= a.tol for x in d]
    g = [bool(gen[t]["success"]) for t in both]
    r = [bool(ref[t]["success"]) for t in both]
    n = len(both)
    kg, kr = sum(g), sum(r)
    b = sum(1 for x, y in zip(g, r) if x and not y)
    c = sum(1 for x, y in zip(g, r) if y and not x)
    lo_g, hi_g = wilson(kg, n)
    lo_r, hi_r = wilson(kr, n)
    print(f"paired trials {n} · same layout (max |Δ| ≤ {a.tol} m) {sum(same)}/{n}")
    print(f"success  gen {kg}/{n} [{lo_g:.2f}, {hi_g:.2f}]  ·  ref {kr}/{n} [{lo_r:.2f}, {hi_r:.2f}]")
    print(f"agree {n - b - c}/{n} · only gen {b} · only ref {c}")
    first_diff = next((t for t, x in zip(both, same) if not x), None)
    if first_diff is not None:
        print(f"first trial with a different layout: {first_diff} (Δ {d[both.index(first_diff)]})")
    return 0


def cmd_list(a) -> int:
    if not RUNS.exists():
        print("no runs")
        return 0
    for rd in sorted(p for p in RUNS.iterdir() if p.is_dir() and not p.is_symlink()):
        if not (rd / "plan.json").exists():
            continue
        plan = json.loads((rd / "plan.json").read_text())
        done = sum(done_by_cond(rd).values())
        tot = sum(c["episodes"] for c in plan["_conditions"])
        live = " (running)" if orchestrator_alive(rd) else ""
        print(f"{rd.name:<55} {done}/{tot} eps{live}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("config", nargs="?")
    r.add_argument("--resume", metavar="RUN")
    r.add_argument("--episodes", type=int, help="override episodes per condition")
    r.add_argument("--mock", action="store_true", help="fake teacher + fake sim (pipeline test, no Isaac, no GPU)")
    w = sp.add_parser("watch")
    w.add_argument("run", nargs="?", default="latest")
    s = sp.add_parser("summary")
    s.add_argument("run", nargs="?", default="latest")
    s.add_argument("--md", action="store_true")
    s.add_argument("--json", action="store_true")
    s.add_argument("--target", type=int, help="project time / disk / successes for this many episodes")
    c = sp.add_parser("compare")
    c.add_argument("run")
    c.add_argument("--ref", required=True, help="rollouts JSONL of the evaluation to pair with (same stream seed)")
    c.add_argument("--cond", default=None)
    c.add_argument("--tol", type=float, default=0.002, help="layout tolerance (m)")
    sp.add_parser("list")
    a = ap.parse_args()
    return {"run": cmd_run, "watch": cmd_watch, "summary": cmd_summary, "compare": cmd_compare,
            "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
