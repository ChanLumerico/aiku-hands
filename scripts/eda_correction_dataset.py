#!/usr/bin/env python
"""EDA of the combined correction dataset (816 episodes = 100 human demonstrations + 716 corrective segments).

    python -B scripts/eda_correction_dataset.py <step> [--root DIR] [--subsample 10] [--device mps|cpu]

Every step reads the dataset (never writes it), writes its figures to `--out/figures/` (PNG 300 dpi + PDF) and
replaces its own section of `--out/summary.json`, so each number of the report can be recomputed from the data.

  verify     sha256 of the downloaded files against code/SHA256SUMS.txt, CRC-32 of the extracted files against the
             zip entries, the task-0 files against the public dataset, sha256 of the two checkpoints
  integrity  §2  counts, features, fps, meta/stats.json against recomputed values, episode lengths per task (816 and
                 the 552-episode list), what the samplers' --task_fraction means in frames, LeRobotDataset load
  dist       §3-A action / state histograms per task, start states
  speed      §3-B |Δa| per step, idle frames, speed of the corrective segments against the human demonstrations
  ending     §3-C the last 1 s and 2 s of every episode (gripper, motion of the grasp point)
  features   §3-D/E decode every `--subsample`-th frame of both cameras once: colour statistics and the globally
                 pooled ResNet18 features of three backbones (4-1, exp7, ImageNet), cached in `--cache`
  visual     §3-D montages, colour statistics per task, how well they tell the source apart
  conflict   §3-E nearest neighbour in task 0 by image feature, difference of the next 25 actions
  all        every step in this order

Time: one frame is one simulator step (1/60 s) although the metadata says 30 fps (README.md §2). Durations in
seconds below use 60 frames per second; the 30 fps reading is reported next to it where it matters.
Nothing here downloads: HF_HUB_OFFLINE=1 is set before lerobot is imported, because LeRobotDataset would otherwise
fetch the public dataset into `--root` when a video file is missing.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import os

os.environ["HF_HUB_OFFLINE"] = "1"  # see the docstring: never let lerobot fetch into the dataset root
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

import argparse
import datetime as _dt
import hashlib
import json
import math
import re
import subprocess
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(REPO / "src"))  # aiku_hands (forward kinematics), also when it is not pip-installed

HOME = Path.home()
DEF = {
    "base": HOME / "datasets/orange_correction",
    "root": HOME / "datasets/orange_correction/orange_correction_dataset",
    "human": HOME / "datasets/cohab_orange",
    "drive": HOME / "datasets/orange_correction/drive",
    "code": HOME / "datasets/orange_correction/code_src/aiku-hands",
    "cache": HOME / "datasets/orange_correction/cache",
    "ckpt41": HOME / "datasets/orange_correction/checkpoints/exp4-1_correction_no_dropout_seed3000/pretrained_model",
    "ckpt7": HOME / "datasets/orange_correction/checkpoints/exp7_stalled_scene_demos_seed3000/pretrained_model",
    "out": REPO / "reports/eda/2026-12-20_orange_correction",
    "config41": REPO / "configs/train/act_orange_2cam_b8_val10_c50_corrective_d0_ema.yaml",
    "config7": REPO / "configs/train/act_orange_2cam_b8_val10_c50_takeover.yaml",
}
FPS_SIM = 60  # frames per second of the simulator steps (README.md §2); the metadata says 30
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMS = ["front", "wrist"]
TASK_NAMES = {0: "human demo", 1: "re-pick left orange", 2: "place help", 3: "align before close",
              4: "policy own steps", 5: "stall takeover"}
EXPECTED_EPISODES = {0: 100, 1: 94, 2: 19, 3: 149, 4: 257, 5: 197}
# categorical slots 1-6 of the dataviz reference palette, in fixed order (task 0 = slot 1)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
CHUNK = 25  # action rows compared in §3-E (n_action_steps of the policies)


# ----------------------------------------------------------------------------------------------------------- utils
def now() -> str:
    return _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=9))).isoformat(timespec="seconds")


def sha256(path: Path, bufsize: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(bufsize):
            h.update(b)
    return h.hexdigest()


def crc32(path: Path, bufsize: int = 1 << 22) -> int:
    c = 0
    with open(path, "rb") as f:
        while b := f.read(bufsize):
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not math.isfinite(v) else round(v, 6)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return str(x).replace(str(HOME), "~")
    return x


def update_summary(out: Path, key: str, value: dict) -> None:
    path = out / "summary.json"
    s = json.loads(path.read_text()) if path.exists() else {}
    s.setdefault("_meta", {})
    s["_meta"].update({"script": "scripts/eda_correction_dataset.py", "updated": now()})
    try:
        s["_meta"]["git_commit"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                                  text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    s[key] = jsonable({"generated": now(), **value})
    path.write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n")
    print(f"[summary] wrote section {key!r} -> {path}")


def savefig(fig, out: Path, name: str, dpi: int = 300) -> None:
    d = out / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(f"[figure] {d / name}.png ({(d / f'{name}.png').stat().st_size / 1e6:.2f} MB) + .pdf")


def plt_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.edgecolor": "#999999", "lines.linewidth": 1.4,
        "pdf.fonttype": 42, "figure.dpi": 100,
    })
    return plt


def q(x, ps=(5, 25, 50, 75, 95)) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {f"q{p:02d}": None for p in ps}
    return {f"q{p:02d}": float(np.percentile(x, p)) for p in ps}


def describe(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()),
            "max": float(x.max()), **q(x)}


def wasserstein1(a, b, n: int = 2001) -> float:
    """W1 between two 1-D samples = mean |quantile difference| on a fine grid."""
    p = np.linspace(0, 1, n)
    return float(np.mean(np.abs(np.quantile(a, p) - np.quantile(b, p))))


# ------------------------------------------------------------------------------------------------------------ data
class Data:
    """Frames and episodes of one LeRobot v3.0 dataset root, read straight from the parquet files (no video)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.fps_meta = int(self.info["fps"])
        self.tasks = pd.read_parquet(self.root / "meta/tasks.parquet")
        files = sorted((self.root / "data").glob("chunk-*/file-*.parquet"))
        cols = ["action", "observation.state", "episode_index", "frame_index", "index", "task_index", "timestamp"]
        tabs = [pq.read_table(f, columns=cols) for f in files]
        # the data files do not all share one schema (fixed_size_list[6] vs list<float>), so convert per file
        self.list_types = {f.name: str(t.schema.field("action").type) for f, t in zip(files, tabs)}

        def col(name, vector=False):
            parts = []
            for t in tabs:
                c = t.column(name).combine_chunks()
                parts.append(c.flatten().to_numpy().reshape(len(c), -1).astype(np.float32) if vector else c.to_numpy())
            return np.concatenate(parts)

        idx = col("index")
        order = np.argsort(idx, kind="stable")
        self.index = idx[order]
        self.action, self.state = col("action", True)[order], col("observation.state", True)[order]
        self.ep_of = col("episode_index")[order]
        self.fi = col("frame_index")[order]
        self.task_of = col("task_index")[order]
        self.ts = col("timestamp")[order]
        efiles = sorted((self.root / "meta/episodes").glob("chunk-*/file-*.parquet"))
        keep = None
        eps = []
        for f in efiles:
            names = pq.read_schema(f).names
            keep = [n for n in names if not n.startswith("stats/")] if keep is None else keep
            eps.append(pq.read_table(f, columns=[n for n in names if not n.startswith("stats/")]).to_pandas())
        self.eps = pd.concat(eps, ignore_index=True).sort_values("episode_index").reset_index(drop=True)
        self.n = len(self.index)
        self.n_eps = len(self.eps)
        self.frm = self.eps["dataset_from_index"].to_numpy()
        self.to = self.eps["dataset_to_index"].to_numpy()
        self.length = self.eps["length"].to_numpy()
        task_index_of = dict(zip(self.tasks.index, self.tasks["task_index"]))
        self.ep_task = np.array([task_index_of[t[0]] for t in self.eps["tasks"]])
        self.task_string = {int(v): k for k, v in task_index_of.items()}

    def episode_stats(self, key: str) -> list[dict]:
        """Per-episode stats of one feature from meta/episodes (mean, std, count, min, max, q..), as stored in the dataset."""
        files = sorted((self.root / "meta/episodes").glob("chunk-*/file-*.parquet"))
        names = [n for n in pq.read_schema(files[0]).names if n.startswith(f"stats/{key}/")]
        df = pd.concat([pq.read_table(f, columns=["episode_index", *names]).to_pandas() for f in files])
        df = df.sort_values("episode_index").reset_index(drop=True)

        def to_np(v):
            if isinstance(v, np.ndarray) and v.dtype == object:
                return np.stack([to_np(x) for x in v])
            return np.asarray(v, dtype=np.float64)

        out = []
        self.count_shape_anomalies = getattr(self, "count_shape_anomalies", {})
        for _, r in df.iterrows():
            e = {n.split("/")[-1]: to_np(r[n]) for n in names}
            if e["count"].shape != (1,):  # one episode stores the count once per dimension; lerobot needs one count
                self.count_shape_anomalies.setdefault(key, []).append([int(r["episode_index"]), e["count"].tolist()])
                e["count"] = e["count"].reshape(-1)[:1]
            out.append(e)
        return out

    def frames_of(self, episodes) -> np.ndarray:
        episodes = list(episodes)
        if not episodes:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate([np.arange(self.frm[e], self.to[e]) for e in episodes])


def load_episode_lists(args) -> dict:
    """The 552-episode list (code zip), the 4-1 and exp7 configs' lists and the 4-1 checkpoint's own list."""
    out = {}
    p = Path(args.code) / "runs/l050/r2_pair_clean.json"
    out["r2_pair_clean"] = json.loads(p.read_text()) if p.exists() else None
    for name, cfg in (("config41", args.config41), ("config7", args.config7)):
        txt = Path(cfg).read_text()
        m = re.search(r"--dataset\.episodes=(\[[^\]]*\])", txt)
        out[name] = json.loads(m.group(1)) if m else None
    for name, ck in (("ckpt41", args.ckpt41), ("ckpt7", args.ckpt7)):
        p = Path(ck) / "train_config.json"
        out[name] = json.loads(p.read_text())["dataset"].get("episodes") if p.exists() else None
    return out


def lerobot_split(episodes: list[int], ep_task: np.ndarray, eval_split: float = 0.1) -> tuple[list[int], list[int]]:
    """lerobot 0.7.0 make_train_eval_datasets: per task, in the order of the list, the last ceil(n*split) are held out."""
    by_task: dict[int, list[int]] = {}
    for e in episodes:
        by_task.setdefault(int(ep_task[e]), []).append(e)
    train, held = [], []
    for eps in by_task.values():
        n_eval = math.ceil(len(eps) * eval_split)
        train += eps[: len(eps) - n_eval]
        held += eps[len(eps) - n_eval:]
    return train, held


def length_table(d: Data, episodes) -> dict:
    episodes = np.asarray(list(episodes))
    rows = {}
    for t in range(6):
        e = episodes[d.ep_task[episodes] == t] if len(episodes) else episodes
        L = d.length[e]
        rows[t] = {"episodes": int(len(e)), "frames": int(L.sum()),
                   **({"median": float(np.median(L)), "q25": float(np.percentile(L, 25)), "q75": float(np.percentile(L, 75)),
                       "iqr": float(np.percentile(L, 75) - np.percentile(L, 25)), "min": int(L.min()), "max": int(L.max()),
                       "mean": float(L.mean())} if len(e) else {})}
    total = int(d.length[episodes].sum()) if len(episodes) else 0
    for t in rows:
        rows[t]["frame_share"] = rows[t]["frames"] / total if total else None
    return {"per_task": rows, "episodes": int(len(episodes)), "frames": total}


def sampler_shares(d: Data, train_eps: list[int], groups: list[tuple[list[int], float]], head: tuple[int, float] = (0, 0.0)):
    """Frames per epoch drawn from each task by GroupFractionSampler (several groups) or TaskFractionSampler (one group),
    following src/aiku_hands/sampling/task_fraction.py. Returns natural and effective shares per task."""
    train_eps = list(train_eps)
    frames_task = {t: int(d.length[[e for e in train_eps if d.ep_task[e] == t]].sum()) for t in range(6)}
    total = sum(frames_task.values())
    in_group = {t for ids, _ in groups for t in ids}
    rest = sum(v for t, v in frames_task.items() if t not in in_group)
    draws = {t: float(v) for t, v in frames_task.items() if t not in in_group}  # the rest: each frame once
    if len(groups) > 1:
        n_epoch = rest / (1 - sum(f for _, f in groups))
        for ids, f in groups:
            n = round(n_epoch * f)
            g_frames = sum(frames_task[t] for t in ids)
            for t in ids:  # a group's draws spread over its tasks in proportion to frames (uniform over its frames)
                draws[t] = n * frames_task[t] / g_frames if g_frames else 0.0
        sampler = "GroupFractionSampler"
    else:
        ids, f = groups[0]
        target = sum(frames_task[t] for t in ids)
        other = total - target
        natural = target / total
        n = round(other * f / (1 - f))
        for t in ids:
            draws[t] = n * frames_task[t] / target
        for t in frames_task:
            if t not in ids:
                draws[t] = float(frames_task[t])
        sampler = "TaskFractionSampler" + ("" if 0 < f < natural else f" (INVALID: fraction {f} >= natural {natural:.4f})")
    epoch = sum(draws.values())
    samples = 40000 * 8  # --steps x --batch_size of both configs
    rows = {}
    for t in range(6):
        if frames_task[t] == 0:
            continue
        rows[t] = {"train_frames": frames_task[t], "natural_share": frames_task[t] / total,
                   "epoch_draws": draws[t], "effective_share": draws[t] / epoch,
                   "draws_per_frame_per_epoch": draws[t] / frames_task[t],
                   "expected_draws_per_frame_40k_steps_b8": draws[t] / frames_task[t] * samples / epoch,
                   "effective_over_natural": (draws[t] / epoch) / (frames_task[t] / total)}
    rest_tasks = [t for t in rows if t not in in_group]
    if rest_tasks:
        nat = sum(rows[t]["natural_share"] for t in rest_tasks)
        eff = sum(rows[t]["effective_share"] for t in rest_tasks)
        rows["rest"] = {"tasks": rest_tasks, "natural_share": nat, "effective_share": eff, "effective_over_natural": eff / nat}
    return {"sampler": sampler, "groups": [[ids, f] for ids, f in groups], "train_frames": total,
            "epoch_length": epoch, "epochs_in_40k_steps_b8": samples / epoch, "per_task": rows,
            "head_boost": {"rows": head[0], "share": head[1]} if head[0] else None}


# --------------------------------------------------------------------------------------------------------- verify
def step_verify(args) -> None:
    drive, root = Path(args.drive), Path(args.root)
    res: dict = {"drive_dir": drive, "dataset_root": root}
    sums = {}
    for line in (drive / "code/SHA256SUMS.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) == 3:
            sums[parts[2]] = (parts[0], int(parts[1]))
    files = {}
    for rel, (h, size) in sums.items():
        p = drive / rel
        if not p.exists():
            files[rel] = {"present": False}
            continue
        got = sha256(p)
        files[rel] = {"present": True, "size": p.stat().st_size, "size_ok": p.stat().st_size == size, "sha256_ok": got == h}
        print(f"[verify] {rel}: sha256 {'OK' if got == h else 'MISMATCH'}")
    res["sha256sums"] = {"listed": len(sums), "present": sum(v["present"] for v in files.values()),
                         "all_present_ok": all(v.get("sha256_ok") for v in files.values() if v["present"]), "files": files}
    # extracted files vs zip entries (CRC-32), and which zip entries are not extracted (or cloned from the public data)
    ext = {"checked": 0, "ok": 0, "missing": [], "mismatch": []}
    total_unc = 0
    for z in sorted((drive / "dataset").glob("orange_correction_dataset_part*.zip")):
        with zipfile.ZipFile(z) as zf:
            for zi in zf.infolist():
                if zi.is_dir():
                    continue
                total_unc += zi.file_size
                rel = Path(zi.filename).relative_to("orange_correction_dataset")
                p = root / rel
                if not p.exists():
                    ext["missing"].append(str(rel))
                    continue
                ext["checked"] += 1
                if p.stat().st_size == zi.file_size and crc32(p) == zi.CRC:
                    ext["ok"] += 1
                else:
                    ext["mismatch"].append(str(rel))
    ext["zip_uncompressed_bytes"] = total_unc
    res["extracted_vs_zip"] = ext
    print(f"[verify] extracted vs zip: {ext['ok']}/{ext['checked']} OK, {len(ext['missing'])} not extracted, "
          f"{len(ext['mismatch'])} mismatch")
    # task-0 files: identical to the public dataset?
    human = Path(args.human)
    same = {}
    for p in sorted(human.rglob("*")):
        if p.is_file() and p.suffix in (".parquet", ".mp4", ".json") and ".cache" not in p.parts:
            rel = p.relative_to(human)
            q_ = root / rel
            same[str(rel)] = bool(q_.exists() and q_.stat().st_size == p.stat().st_size and crc32(q_) == crc32(p))
    res["public_dataset_files_identical"] = {"n": len(same), "identical": sum(same.values()),
                                             "different_or_absent": [k for k, v in same.items() if not v]}
    ck = {}
    for name in ("ckpt41", "ckpt7"):
        p = Path(getattr(args, name))
        ck[name] = {"path": p, "model_safetensors_sha256": sha256(p / "model.safetensors") if (p / "model.safetensors").exists() else None}
    res["checkpoints"] = ck
    update_summary(Path(args.out), "verify", res)


# ------------------------------------------------------------------------------------------------------ integrity
def recomputed_stats(x: np.ndarray) -> dict:
    x = x.astype(np.float64)
    return {"mean": x.mean(0), "std": x.std(0), "min": x.min(0), "max": x.max(0), "count": int(len(x)),
            **{f"q{p:02d}": np.percentile(x, p, axis=0) for p in (1, 10, 50, 90, 99)}}


def aggregate(stats: list[dict]) -> dict:
    from lerobot.datasets.compute_stats import aggregate_feature_stats

    return aggregate_feature_stats([{k: v for k, v in s.items()} for s in stats])


def step_integrity(args) -> None:
    root = Path(args.root)
    d = Data(root)
    h = Data(Path(args.human))
    res: dict = {"dataset_root": root}
    # counts
    counts = {int(t): int((d.ep_task == t).sum()) for t in range(6)}
    frame_task_ok = all(len(np.unique(d.task_of[d.frm[e]:d.to[e]])) == 1 and d.task_of[d.frm[e]] == d.ep_task[e]
                        for e in range(d.n_eps))
    contiguous = bool(np.all(d.index == np.arange(d.n)) and np.all(d.frm[1:] == d.to[:-1]) and d.frm[0] == 0)
    fi_ok = all(np.array_equal(d.fi[d.frm[e]:d.to[e]], np.arange(d.length[e])) for e in range(d.n_eps))
    ep_ok = all(np.all(d.ep_of[d.frm[e]:d.to[e]] == e) for e in range(d.n_eps))
    ts_ok = bool(np.allclose(d.ts, d.fi / d.fps_meta, atol=1e-4))
    res["counts"] = {
        "episodes_meta": d.info["total_episodes"], "episodes_parquet": int(len(np.unique(d.ep_of))),
        "frames_meta": d.info["total_frames"], "frames_parquet": d.n, "tasks_meta": d.info["total_tasks"],
        "episodes_per_task": counts, "expected_per_task": EXPECTED_EPISODES,
        "per_task_ok": counts == EXPECTED_EPISODES, "total_ok": d.n_eps == 816,
        "task_constant_within_episode": frame_task_ok, "index_contiguous": contiguous,
        "frame_index_contiguous": fi_ok, "episode_index_matches": ep_ok, "timestamp_eq_frame_over_fps": ts_ok,
        "task_strings": d.task_string,
        "data_file_action_types": d.list_types,
        "episode_ranges_per_task": {int(t): [int(np.flatnonzero(d.ep_task == t).min()), int(np.flatnonzero(d.ep_task == t).max())]
                                    for t in range(6)},
        "tasks_are_contiguous_ranges": all(np.all(np.diff(np.flatnonzero(d.ep_task == t)) == 1) for t in range(6)),
        # number of contiguous runs of episode indices per task (1 = one block)
        "episode_runs_per_task": {int(t): int(1 + np.sum(np.diff(np.flatnonzero(d.ep_task == t)) > 1)) for t in range(6)},
    }
    # features / fps vs the public dataset
    fa, fb = d.info["features"], h.info["features"]
    feat_cmp = {}
    for k in sorted(set(fa) | set(fb)):
        a, b = fa.get(k), fb.get(k)
        if a is None or b is None:
            feat_cmp[k] = "only in " + ("combined" if b is None else "public")
            continue
        diffs = [f for f in ("dtype", "shape", "names") if a.get(f) != b.get(f)]
        va, vb = a.get("video_info") or a.get("info"), b.get("video_info") or b.get("info")
        if va != vb:
            diffs.append("video_info")
        if set(a) != set(b):
            diffs.append(f"keys {sorted(set(a) ^ set(b))}")
        feat_cmp[k] = "same" if not diffs else diffs
    res["features_vs_public"] = {
        "per_feature": feat_cmp, "all_same": all(v == "same" for v in feat_cmp.values()),
        "fps": [d.info["fps"], h.info["fps"]], "codebase_version": [d.info["codebase_version"], h.info["codebase_version"]],
        "robot_type": [d.info.get("robot_type"), h.info.get("robot_type")],
        "other_info_keys_differ": {k: [d.info.get(k), h.info.get(k)] for k in set(d.info) | set(h.info)
                                   if k not in ("features", "total_episodes", "total_frames", "total_tasks", "splits")
                                   and d.info.get(k) != h.info.get(k)},
    }
    # task 0 == the public dataset (frames)
    n0 = h.n
    res["task0_vs_public"] = {
        "public_frames": n0, "public_episodes": h.n_eps,
        "action_identical": bool(np.array_equal(d.action[:n0], h.action)),
        "state_identical": bool(np.array_equal(d.state[:n0], h.state)),
        "frame_index_identical": bool(np.array_equal(d.fi[:n0], h.fi)),
        "lengths_identical": bool(np.array_equal(d.length[:h.n_eps], h.length)),
        "video_segments_identical": bool(all(
            np.allclose(d.eps[c].to_numpy()[:h.n_eps].astype(float), h.eps[c].to_numpy().astype(float))
            for c in h.eps.columns if c.startswith("videos/"))),
    }
    # stats.json vs recomputed
    stats = json.loads((root / "meta/stats.json").read_text())
    human_stats = json.loads((Path(args.human) / "meta/stats.json").read_text())
    ep0 = np.flatnonzero(d.ep_task == 0)
    fr0 = d.frames_of(ep0)
    lists = load_episode_lists(args)
    s552 = lists["r2_pair_clean"] or lists["config41"]
    tr552, _ = lerobot_split(s552, d.ep_task)
    st = {"stats_json_sha256": sha256(root / "meta/stats.json"),
          "public_stats_json_sha256": sha256(Path(args.human) / "meta/stats.json"),
          "identical_to_public_stats_json": stats == human_stats, "features": {}}
    for key, arr in (("action", d.action), ("observation.state", d.state)):
        js = {k: np.array(v, dtype=np.float64).reshape(-1) for k, v in stats[key].items()}
        r0, rall, r552 = recomputed_stats(arr[fr0]), recomputed_stats(arr), recomputed_stats(arr[d.frames_of(tr552)])
        per_ep = d.episode_stats(key)
        g0, gall = aggregate([per_ep[e] for e in ep0]), aggregate(per_ep)
        w = np.array([per_ep[e]["count"][0] for e in ep0])
        wq0 = {k: np.average(np.stack([per_ep[e][k] for e in ep0]), axis=0, weights=w) for k in js if k.startswith("q")}
        st["features"][key] = {
            "stats_json": js, "recomputed_task0": r0, "recomputed_all816": rall, "recomputed_552_train": r552,
            "lerobot_aggregate_task0": g0, "lerobot_aggregate_all816": gall,
            "max_abs_diff_json_vs_task0": {k: float(np.max(np.abs(js[k] - np.asarray(r0[k], dtype=np.float64).reshape(-1))))
                                           for k in js if k in r0},
            "max_abs_diff_json_vs_lerobot_aggregate_task0": {k: float(np.max(np.abs(js[k] - np.asarray(g0[k], dtype=np.float64).reshape(-1))))
                                                             for k in js if k in g0},
            "max_abs_diff_json_vs_lerobot_aggregate_all816": {k: float(np.max(np.abs(js[k] - np.asarray(gall[k], dtype=np.float64).reshape(-1))))
                                                              for k in js if k in gall},
            "max_abs_diff_json_vs_countweighted_mean_of_episode_quantiles_task0": {k: float(np.max(np.abs(js[k] - wq0[k]))) for k in wq0},
            "all816_minus_json_mean_in_json_std": (rall["mean"] - js["mean"]) / js["std"],
            "all816_over_json_std": rall["std"] / js["std"],
            "552train_minus_json_mean_in_json_std": (r552["mean"] - js["mean"]) / js["std"],
            "552train_over_json_std": r552["std"] / js["std"],
        }
    for cam in CAMS:
        key = f"observation.images.{cam}"
        js = {k: np.array(stats[key][k], dtype=np.float64).reshape(-1) for k in ("mean", "std")}
        per_ep = d.episode_stats(key)
        a0 = aggregate([per_ep[e] for e in ep0])
        aall = aggregate(per_ep)
        st["features"][key] = {
            "stats_json": js,
            "aggregated_episode_stats_task0": {k: np.asarray(a0[k]).reshape(-1) for k in ("mean", "std")},
            "aggregated_episode_stats_all816": {k: np.asarray(aall[k]).reshape(-1) for k in ("mean", "std")},
            "per_task_episode_mean_rgb": {t: np.mean([per_ep[e]["mean"].reshape(-1) for e in np.flatnonzero(d.ep_task == t)], axis=0)
                                          for t in range(6)},
            "per_task_median_episode_std_rgb": {t: np.median([per_ep[e]["std"].reshape(-1) for e in np.flatnonzero(d.ep_task == t)], axis=0)
                                                for t in range(6)},
        }
    # what the checkpoints normalise with
    from safetensors.torch import load_file

    for name in ("ckpt41", "ckpt7"):
        p = Path(getattr(args, name))
        f = p / "policy_preprocessor_step_3_normalizer_processor.safetensors"
        if f.exists():
            sd = load_file(str(f))
            tc = json.loads((p / "train_config.json").read_text())
            st[f"{name}_normalizer"] = {
                "action_mean_equals_stats_json": bool(np.allclose(sd["action.mean"].numpy(), np.array(stats["action"]["mean"]), atol=1e-4)),
                "action_std_equals_stats_json": bool(np.allclose(sd["action.std"].numpy(), np.array(stats["action"]["std"]), atol=1e-4)),
                "state_mean_equals_stats_json": bool(np.allclose(sd["observation.state.mean"].numpy(), np.array(stats["observation.state"]["mean"]), atol=1e-4)),
                "image_mean": {c: sd[f"observation.images.{c}.mean"].flatten().numpy() for c in CAMS},
                "image_std": {c: sd[f"observation.images.{c}.std"].flatten().numpy() for c in CAMS},
                "use_imagenet_stats": tc["dataset"].get("use_imagenet_stats"),
                "train_dataset_root": tc["dataset"].get("root"), "train_episodes": None if tc["dataset"].get("episodes") is None else len(tc["dataset"]["episodes"]),
                "dropout": tc["policy"].get("dropout"), "seed": tc.get("seed"), "steps": tc.get("steps"), "ema": tc.get("ema"),
            }
    st["episode_stats_count_shape_anomalies"] = getattr(d, "count_shape_anomalies", {})
    res["stats"] = st
    # episode lists
    lst = {"r2_pair_clean_len": None if lists["r2_pair_clean"] is None else len(lists["r2_pair_clean"])}
    ref = lists["r2_pair_clean"]
    for k in ("config41", "ckpt41"):
        lst[f"{k}_len"] = None if lists[k] is None else len(lists[k])
        lst[f"{k}_equal_to_r2_pair_clean_in_order"] = lists[k] == ref
        lst[f"{k}_equal_as_set"] = None if lists[k] is None or ref is None else sorted(lists[k]) == sorted(ref)
    lst["r2_pair_clean_unique"] = len(set(ref)) == len(ref) if ref else None
    lst["r2_pair_clean_max"] = max(ref) if ref else None
    lst["r2_pair_clean_per_task"] = {t: int(sum(d.ep_task[e] == t for e in ref)) for t in range(6)} if ref else None
    lst["task4_left_out"] = sorted(set(np.flatnonzero(d.ep_task == 4).tolist()) - set(ref)) if ref else None
    lst["left_out_of_tasks_0_3"] = sorted(set(np.flatnonzero(d.ep_task <= 3).tolist()) - set(ref)) if ref else None
    exp7 = lists["config7"]
    lst["config7_len"] = len(exp7) if exp7 else None
    lst["config7_is_0_99_and_619_815"] = exp7 == list(range(100)) + list(range(619, 816)) if exp7 else None
    lst["config7_per_task"] = {t: int(sum(d.ep_task[e] == t for e in exp7)) for t in range(6)} if exp7 else None
    manifest_p = root / "corrective_manifest.json"
    if manifest_p.exists():
        man = {e["episode_index"]: e for e in json.loads(manifest_p.read_text())}
        part = {}
        for e in np.flatnonzero(d.ep_task == 4):
            p_ = man.get(int(e), {}).get("part")
            part.setdefault(str(p_), [0, 0])
            part[str(p_)][0 if e in set(ref) else 1] += 1
        lst["task4_manifest_part_in_vs_out_of_552"] = part
        held_man = sorted(e for e, m in man.items() if m.get("split") == "held_out")
        lst["task5_manifest_held_out"] = held_man
    res["episode_lists"] = lst
    # lengths
    all_eps = list(range(d.n_eps))
    tr552, he552 = lerobot_split(s552, d.ep_task)
    tr7, he7 = lerobot_split(exp7, d.ep_task) if exp7 else ([], [])
    res["lengths"] = {"all816": length_table(d, all_eps), "list552": length_table(d, s552),
                      "list552_train": length_table(d, tr552), "list552_heldout": length_table(d, he552),
                      "exp7_train": length_table(d, tr7) if exp7 else None,
                      "unit": f"frames; 1 frame = 1/{FPS_SIM} s of simulation (metadata fps {d.fps_meta})"}
    # held-out split of the 552 list under lerobot's rule
    sorted_split = lerobot_split(sorted(s552), d.ep_task)[1]
    res["split552"] = {"train": len(tr552), "heldout": len(he552), "heldout_episodes": sorted(he552),
                       "heldout_per_task": {t: int(sum(d.ep_task[e] == t for e in he552)) for t in range(6)},
                       "heldout_is_tail_of_list": sorted(he552) == sorted(s552[-len(he552):]),
                       "heldout_same_if_list_sorted": sorted(sorted_split) == sorted(he552)}
    if exp7:
        res["split_exp7"] = {"train": len(tr7), "heldout": len(he7), "heldout_episodes": sorted(he7),
                             "task5_heldout_equals_manifest_held_out": sorted(e for e in he7 if d.ep_task[e] == 5) == lst.get("task5_manifest_held_out")}
    # samplers: what --task_fraction means in frames
    g0 = np.flatnonzero(d.ep_task == 0).tolist()
    res["task_fraction_41"] = sampler_shares(d, tr552, [([0], 0.1707), ([4], 0.3293)])
    f0, f4 = (res["task_fraction_41"]["per_task"][t]["train_frames"] for t in (0, 4))
    res["task_fraction_41"]["check_0.1707_over_0.5"] = {"0.1707/0.5": 0.1707 / 0.5, "task0/(task0+task4)_train_frames": f0 / (f0 + f4)}
    frames552 = res["lengths"]["list552"]["per_task"]
    a0, a4 = frames552[0]["frames"], frames552[4]["frames"]
    chk = res["task_fraction_41"]["check_0.1707_over_0.5"]
    chk["task0/(task0+task4)_all552_frames"] = a0 / (a0 + a4)
    n0e, n4e = (sum(d.ep_task[e] == t for e in tr552) for t in (0, 4))
    chk["task0/(task0+task4)_train_episodes"] = n0e / (n0e + n4e)
    full4 = int(d.length[d.ep_task == 4].sum())
    chk["task0/(task0+all257 task4)_frames"] = a0 / (a0 + full4)
    chk["task0/(task0+task4+task5)_all816_frames"] = a0 / (a0 + full4 + int(d.length[d.ep_task == 5].sum()))
    if exp7:
        res["task_fraction_exp7"] = sampler_shares(d, tr7, [([0], 0.5)], head=(25, 0.25))
    del g0
    # LeRobotDataset load (video_backend=pyav), only if every video file is there (otherwise it would download)
    missing = [str(p) for p in {root / d.info["video_path"].format(video_key=f"observation.images.{c}", chunk_index=int(r[f"videos/observation.images.{c}/chunk_index"]), file_index=int(r[f"videos/observation.images.{c}/file_index"]))
                                for _, r in d.eps.iterrows() for c in CAMS} if not p.exists()]
    load = {"video_files_missing": len(missing)}
    if not missing:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        t0 = time.time()
        ds = LeRobotDataset(d.info.get("repo_id", "edge-inference/cohab-so101-pick-orange-dataset"), root=root, video_backend="pyav")
        load.update({"num_episodes": ds.num_episodes, "num_frames": ds.num_frames, "fps": ds.fps, "seconds": time.time() - t0})
        samples = {}
        rng = np.random.default_rng(0)
        for t in range(6):
            e = int(rng.choice(np.flatnonzero(d.ep_task == t)))
            g = int(d.frm[e] + rng.integers(d.length[e]))
            it = ds[g]
            samples[t] = {"episode": e, "global_index": g, "shapes": {k: list(v.shape) for k, v in it.items() if hasattr(v, "shape")},
                          "action_matches_parquet": bool(np.allclose(it["action"].numpy(), d.action[g])),
                          "front_dtype": str(it["observation.images.front"].dtype),
                          "front_range": [float(it["observation.images.front"].min()), float(it["observation.images.front"].max())]}
        load["samples"] = samples
    res["lerobot_load"] = load
    update_summary(Path(args.out), "integrity", res)
    # figure: episode lengths per task, 816 vs 552
    plt = plt_setup()
    fig, ax = plt.subplots(1, 1, figsize=(6.6, 2.6))
    pos = np.arange(6)
    for off, eps, lab, alpha in ((-0.18, all_eps, "all 816", 0.9), (0.18, s552, "552 list (2-1/4-1)", 0.45)):
        data = [d.length[[e for e in eps if d.ep_task[e] == t]] / FPS_SIM for t in range(6)]
        bp = ax.boxplot([x if len(x) else [np.nan] for x in data], positions=pos + off, widths=0.32, patch_artist=True,
                        showfliers=True, flierprops={"markersize": 2.5, "alpha": 0.5}, medianprops={"color": "#191919"})
        for t, b in enumerate(bp["boxes"]):
            b.set_facecolor(COLORS[t]); b.set_alpha(alpha); b.set_edgecolor("#666666")
        ax.plot([], [], "s", color="#999999", alpha=alpha, label=lab)
    ax.set_xticks(pos, [f"{t}\n{TASK_NAMES[t]}" for t in range(6)])
    ax.set_yscale("log")
    ax.set_ylabel(f"episode length [s] (frames / {FPS_SIM})")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Episode length per task (box: IQR, line: median)")
    savefig(fig, Path(args.out), "fig2_episode_lengths")


# ---------------------------------------------------------------------------------------------------- §3-A dist
REST = np.array([27.3, -99.7, 96.6, 67.5, 30.6, 9.0], dtype=np.float32)  # warmup pose of the evaluation (AGENTS.md §1)
OPEN, CLOSED = 38.0, 20.0  # gripper command thresholds of the repo (src/aiku_hands/inference/takeover.py)


def task_groups(d: Data) -> dict[int, np.ndarray]:
    return {t: np.flatnonzero(d.ep_task == t) for t in range(6)}


def nn_dist(query: np.ndarray, ref: np.ndarray, exclude: np.ndarray | None = None, q_groups=None, r_groups=None) -> np.ndarray:
    """L2 distance from each query row to its nearest reference row; rows of the same group are skipped if given."""
    import torch

    qt, rt = torch.from_numpy(query.astype(np.float32)), torch.from_numpy(ref.astype(np.float32))
    out = np.empty(len(query), dtype=np.float32)
    for i in range(0, len(query), 2048):
        dd = torch.cdist(qt[i:i + 2048], rt)
        if q_groups is not None:
            same = torch.from_numpy(q_groups[i:i + 2048][:, None] == r_groups[None, :])
            dd[same] = float("inf")
        out[i:i + 2048] = dd.min(1).values.numpy()
    return out


def step_dist(args) -> None:
    d = Data(Path(args.root))
    stats = json.loads((Path(args.root) / "meta/stats.json").read_text())
    mu, sd = np.array(stats["observation.state"]["mean"], np.float32), np.array(stats["observation.state"]["std"], np.float32)
    G = task_groups(d)
    res: dict = {"units": "lerobot units (joints -100..100, gripper 0..100); normalised = (x - mean) / std of meta/stats.json"}
    per = {}
    for key, arr in (("action", d.action), ("state", d.state)):
        h = arr[d.frames_of(G[0])]
        per[key] = {}
        for t in range(6):
            x = arr[d.frames_of(G[t])]
            per[key][t] = {"mean": x.mean(0), "std": x.std(0), "q05": np.percentile(x, 5, 0), "q50": np.percentile(x, 50, 0),
                           "q95": np.percentile(x, 95, 0),
                           "w1_to_task0": [wasserstein1(x[:, j], h[:, j]) for j in range(6)],
                           "w1_to_task0_in_task0_std": [wasserstein1(x[:, j], h[:, j]) / h[:, j].std() for j in range(6)]}
    res["per_task"] = per
    # start states
    starts = {t: d.state[d.frm[G[t]]] for t in range(6)}
    z = lambda x: (x - mu) / sd  # noqa: E731
    h_frames = d.frames_of(G[0])
    h_state_z = z(d.state[h_frames])
    st = {}
    base_ss = nn_dist(z(starts[0]), z(starts[0]), q_groups=G[0], r_groups=G[0])  # leave-one-out
    base_sf = nn_dist(z(starts[0]), h_state_z, q_groups=G[0], r_groups=d.ep_of[h_frames])
    for t in range(6):
        s_ = starts[t]
        nn_start = base_ss if t == 0 else nn_dist(z(s_), z(starts[0]))
        nn_frame = base_sf if t == 0 else nn_dist(z(s_), h_state_z)
        st[t] = {"n": len(s_), "mean": s_.mean(0), "std": s_.std(0), "median": np.median(s_, 0),
                 "dist_to_rest_l2_arm_median": float(np.median(np.linalg.norm(s_[:, :5] - REST[:5], axis=1))),
                 "nn_to_task0_start_z_l2": describe(nn_start), "nn_to_any_task0_state_z_l2": describe(nn_frame),
                 "frac_nn_any_task0_state_gt_1": float((nn_frame > 1.0).mean())}
    st["_note"] = ("nearest neighbour in the 6-D state normalised by meta/stats.json; task 0 rows are leave-one-out "
                   "(start: other episodes' starts; any state: frames of other episodes)")
    res["start_state"] = st
    update_summary(Path(args.out), "dist", res)

    plt = plt_setup()
    for key, arr in (("action", d.action), ("state", d.state)):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0))
        for j, ax in enumerate(axes.flat):
            lo, hi = (0, 100) if j == 5 else (-100, 100)
            bins = np.linspace(lo, hi, 81)
            for t in range(6):
                x = arr[d.frames_of(G[t]), j]
                hist, e = np.histogram(x, bins=bins, density=True)
                ax.step(e[:-1], hist, where="post", color=COLORS[t], lw=1.6 if t == 0 else 1.0, alpha=1 if t == 0 else 0.85,
                        label=f"{t} {TASK_NAMES[t]}", zorder=3 if t == 0 else 2)
            ax.set_title(JOINTS[j])
            ax.set_yscale("log")
            ax.set_ylim(1e-5, None)
            if j % 3 == 0:
                ax.set_ylabel("density (log)")
        axes[0, 0].legend(frameon=False, fontsize=6, loc="upper left", ncol=1)
        fig.suptitle(f"{key} per joint, per task (lerobot units; task 0 = human, thick)", fontsize=8.5)
        fig.tight_layout()
        savefig(fig, Path(args.out), f"fig3A_{key}_hist")
    fig, axes = plt.subplots(1, 6, figsize=(7.2, 2.4), sharey=False)
    rng = np.random.default_rng(0)
    for j, ax in enumerate(axes):
        for t in range(6):
            y = starts[t][:, j]
            ax.scatter(t + rng.uniform(-0.28, 0.28, len(y)), y, s=3, color=COLORS[t], alpha=0.55, lw=0)
            ax.plot([t - 0.35, t + 0.35], [np.median(y)] * 2, color="#191919", lw=1)
        ax.axhline(REST[j], color="#999999", lw=0.8, ls="--")
        ax.set_xticks(range(6))
        ax.set_title(JOINTS[j], fontsize=7)
        ax.set_xlabel("task")
    axes[0].set_ylabel("start state [lerobot units]")
    fig.suptitle("Start state of every episode per task (black: median, dashed: evaluation warmup pose)", fontsize=8.5)
    fig.tight_layout()
    savefig(fig, Path(args.out), "fig3A_start_state")


# --------------------------------------------------------------------------------------------------- §3-B speed
def runs_below(x: np.ndarray, thr: float, min_len: int) -> np.ndarray:
    """Boolean mask of the entries inside runs of x < thr that last at least min_len entries."""
    below = x < thr
    mask = np.zeros_like(below)
    i, n = 0, len(x)
    while i < n:
        if below[i]:
            j = i
            while j < n and below[j]:
                j += 1
            if j - i >= min_len:
                mask[i:j] = True
            i = j
        else:
            i += 1
    return mask


def fk_tip(units: np.ndarray) -> np.ndarray:
    import torch
    from aiku_hands.losses.grasp_point import SO101GraspPoint

    fk = SO101GraspPoint()
    return fk.tip(torch.from_numpy(units[:, :5].astype(np.float64))).numpy()


def manifest(root: Path) -> dict[int, dict]:
    p = Path(root) / "corrective_manifest.json"
    return {e["episode_index"]: e for e in json.loads(p.read_text())} if p.exists() else {}


def subgroups(d: Data, root: Path) -> dict[str, np.ndarray]:
    """Tasks, plus task 4 split by the manifest's part (policy_success / policy_before / policy_after)."""
    man = manifest(root)
    G = {f"task{t}": np.flatnonzero(d.ep_task == t) for t in range(6)}
    for part in ("policy_success", "policy_before", "policy_after"):
        G[f"task4:{part}"] = np.array([e for e in np.flatnonzero(d.ep_task == 4) if man.get(int(e), {}).get("part") == part])
    return G


def step_speed(args) -> None:
    d = Data(Path(args.root))
    G = subgroups(d, Path(args.root))
    da = np.full(d.n, np.nan, np.float32)  # |Δa|_t = ||a_{t+1} - a_t||_2 over the 6 dims, nan at the last frame
    da_arm = np.full(d.n, np.nan, np.float32)
    disp30 = np.full(d.n, np.nan, np.float32)  # ||a_{t+30} - a_t||_2: 0.5 s displacement (robust to per-step noise)
    tipv = np.full(d.n, np.nan, np.float32)  # grasp-point speed of the action targets [m/s]
    tip = fk_tip(d.action)
    for e in range(d.n_eps):
        a, b = d.frm[e], d.to[e]
        x = d.action[a:b]
        da[a:b - 1] = np.linalg.norm(np.diff(x, axis=0), axis=1)
        da_arm[a:b - 1] = np.linalg.norm(np.diff(x[:, :5], axis=0), axis=1)
        if b - a > 30:
            disp30[a:b - 30] = np.linalg.norm(x[30:] - x[:-30], axis=1)
        tipv[a:b - 1] = np.linalg.norm(np.diff(tip[a:b], axis=0), axis=1) * FPS_SIM
    h = d.frames_of(G["task0"])
    h_da = da[h][np.isfinite(da[h])]
    pct = [10, 15, 20, 25, 30, 40, 50]
    eps_table = {p_: float(np.percentile(h_da, p_)) for p_ in pct}
    EPS_P = 25
    eps = eps_table[EPS_P]
    eps30 = 30 * eps  # net displacement over 0.5 s below 30 * epsilon = mean speed below epsilon, robust to per-step noise
    res: dict = {"definition": {
        "delta_a": "||a_{t+1} - a_t||_2 over all 6 action dims, lerobot units, within an episode",
        "epsilon_percentile_of_human": EPS_P, "epsilon": eps, "epsilon_candidates": eps_table,
        "human_delta_a_exact_zero_fraction": float((h_da == 0).mean()),
        "idle": "frames inside runs of delta_a < epsilon lasting >= 30 steps (0.5 s at 60 steps/s); 15 steps = 0.5 s at the metadata's 30 fps",
        "idle_disp30": f"frames t with ||a_(t+30) - a_t||_2 < 30 * epsilon = {eps30:.4f} (net 0.5 s displacement; robust to per-step noise)",
        "human_disp30_quantiles": q(disp30[h][np.isfinite(disp30[h])], (5, 10, 25, 50)),
        "tip_speed": "speed of the SO-101 grasp point under the action targets (forward kinematics, src/aiku_hands/losses/grasp_point.py), m/s at 60 steps/s",
    }}
    per = {}
    for name, eps_ in G.items():
        if len(eps_) == 0:
            continue
        fr = d.frames_of(eps_)
        x = da[fr]
        ok = np.isfinite(x)
        idle = {}
        for p_ in (15, 20, 25, 30):
            for L in (15, 30):
                m_ = np.concatenate([runs_below(np.nan_to_num(da[d.frm[e]:d.to[e] - 1], nan=np.inf), eps_table[p_] if p_ in eps_table else float(np.percentile(h_da, p_)), L) for e in eps_])
                idle[f"q{p_}_L{L}"] = float(m_.mean())
        per_ep_idle = [runs_below(da[d.frm[e]:d.to[e] - 1], eps, 30).mean() for e in eps_]
        d30 = disp30[fr]
        ok30 = np.isfinite(d30)
        moving = ok & (x >= eps)
        tv = tipv[fr]
        per[name] = {
            "episodes": int(len(eps_)), "steps": int(ok.sum()),
            "delta_a": describe(x[ok]), "delta_a_arm": describe(da_arm[fr][ok]),
            "delta_a_exact_zero_fraction": float((x[ok] == 0).mean()),
            "idle_fraction": idle[f"q{EPS_P}_L30"], "idle_fraction_grid": idle,
            "idle_fraction_per_episode": describe(per_ep_idle),
            "idle_disp30_fraction": float((d30[ok30] < eps30).mean()) if ok30.any() else None,
            "mean_delta_a_moving": float(x[moving].mean()) if moving.any() else None,
            "tip_speed_all": describe(tv[ok]), "tip_speed_moving": describe(tv[moving]) if moving.any() else None,
            "mean_disp30": float(d30[ok30].mean()) if ok30.any() else None,
            "per_joint_mean_abs_delta": np.nanmean(np.abs(np.concatenate([np.diff(d.action[d.frm[e]:d.to[e]], axis=0) for e in eps_])), axis=0),
            "episode_length_s": describe(d.length[eps_] / FPS_SIM),
        }
    h0 = per["task0"]
    for name, r in per.items():
        r["human_over_this"] = {
            "mean_delta_a": h0["delta_a"]["mean"] / r["delta_a"]["mean"],
            "mean_delta_a_moving": h0["mean_delta_a_moving"] / r["mean_delta_a_moving"] if r["mean_delta_a_moving"] else None,
            "median_tip_speed_moving": h0["tip_speed_moving"]["q50"] / r["tip_speed_moving"]["q50"] if r["tip_speed_moving"] else None,
            "mean_tip_speed_all": h0["tip_speed_all"]["mean"] / r["tip_speed_all"]["mean"],
            "mean_disp30": h0["mean_disp30"] / r["mean_disp30"] if r["mean_disp30"] else None,
        }
    # duration per orange: a human episode moves three oranges, a task-1/5 segment one
    res["seconds_per_orange_median"] = {"task0 (length/3)": float(np.median(d.length[G["task0"]]) / 3 / FPS_SIM),
                                        "task1": float(np.median(d.length[G["task1"]]) / FPS_SIM),
                                        "task5": float(np.median(d.length[G["task5"]]) / FPS_SIM)}
    res["per_group"] = per
    update_summary(Path(args.out), "speed", res)

    plt = plt_setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    ax = axes[0]
    for t in range(6):
        x = da[d.frames_of(G[f"task{t}"])]
        x = np.sort(x[np.isfinite(x)])
        ax.plot(np.maximum(x, 1e-3), np.linspace(0, 1, len(x)), color=COLORS[t], lw=1.6 if t == 0 else 1.0, label=f"{t} {TASK_NAMES[t]}")
    ax.axvline(eps, color="#666666", ls="--", lw=0.8)
    ax.text(eps, 0.02, f" ε={eps:.2f}\n (human q{EPS_P})", fontsize=6, color="#666666")
    ax.set_xscale("log"); ax.set_xlabel("|Δa| per step [lerobot units] (0 shown at 1e-3)"); ax.set_ylabel("ECDF")
    ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    ax = axes[1]
    names = [f"task{t}" for t in range(6)] + ["task4:policy_success", "task4:policy_before", "task4:policy_after"]
    vals = [per[n]["idle_fraction"] for n in names]
    vals2 = [per[n]["idle_disp30_fraction"] for n in names]
    cols = COLORS + [COLORS[4]] * 3
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, vals, 0.38, color=cols, edgecolor="white", linewidth=1)
    ax.bar(xs + 0.2, vals2, 0.38, color=cols, alpha=0.45, edgecolor="white", linewidth=1, hatch="///")
    ax.set_xticks(xs, ["0", "1", "2", "3", "4", "5", "4:succ", "4:before", "4:after"], rotation=45, fontsize=6)
    ax.set_ylabel("idle frame fraction")
    ax.set_title("solid: |Δa|<ε for ≥0.5 s\nhatched: 0.5 s net displacement < 30ε", fontsize=6.5)
    ax = axes[2]
    data = [tipv[d.frames_of(G[f"task{t}"])] for t in range(6)]
    data = [x[np.isfinite(x) & (da[d.frames_of(G[f"task{t}"])] >= eps)] for t, x in enumerate(data)]
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, medianprops={"color": "#191919"})
    for t, b in enumerate(bp["boxes"]):
        b.set_facecolor(COLORS[t]); b.set_alpha(0.7)
    ax.set_xticks(range(1, 7), [str(t) for t in range(6)])
    ax.set_xlabel("task"); ax.set_ylabel("grasp-point speed on moving steps [m/s]")
    fig.tight_layout()
    savefig(fig, Path(args.out), "fig3B_speed_idle")


# -------------------------------------------------------------------------------------------------- §3-C ending
def step_ending(args) -> None:
    d = Data(Path(args.root))
    G = subgroups(d, Path(args.root))
    tip = fk_tip(d.action)
    res: dict = {"definition": {
        "window": "last W frames of the episode, W = 60 (1 s) and 120 (2 s) at 60 steps/s",
        "gripper_open_end": f"gripper command at the last frame >= {OPEN} (repo OPEN); closed <= {CLOSED}",
        "release_in_window": f"gripper command <= {CLOSED} somewhere in the window and >= {OPEN} at its end",
        "tip_rise": "z of the grasp point (forward kinematics of the action targets) at the end minus at the window start",
        "toward_rest": "L2 distance of the 5 arm joints to the warmup pose decreases by >= 10 units over the window",
        "retreat": "tip_rise >= 0.02 m or toward_rest",
        "stationary": "grasp-point path length over the window < 0.01 m",
        "at_rest_end": "arm joints within L2 15 units of the warmup pose at the last frame",
    }}
    per = {}
    curves = {}
    for W in (60, 120):
        per[W] = {}
        for name, eps_ in G.items():
            if len(eps_) == 0:
                continue
            rows = []
            for e in eps_:
                a, b = d.frm[e], d.to[e]
                w0 = max(a, b - W)
                g = d.action[w0:b, 5]
                tp = tip[w0:b]
                dr = np.linalg.norm(d.action[w0:b, :5] - REST[:5], axis=1)
                rise = float(tp[-1, 2] - tp[0, 2])
                path = float(np.linalg.norm(np.diff(tp, axis=0), axis=1).sum())
                toward = bool(dr[-1] <= dr[0] - 10)
                rows.append({
                    "open_end": g[-1] >= OPEN, "closed_end": g[-1] <= CLOSED,
                    "release": bool((g <= CLOSED).any() and g[-1] >= OPEN),
                    "rise": rise, "path": path, "toward_rest": toward, "retreat": rise >= 0.02 or toward,
                    "stationary": path < 0.01, "at_rest_end": bool(dr[-1] <= 15),
                    "horizontal": float(np.linalg.norm(tp[-1, :2] - tp[0, :2])),
                })
            df = pd.DataFrame(rows)
            per[W][name] = {
                "episodes": len(df),
                **{f"frac_{k}": float(df[k].mean()) for k in ("open_end", "closed_end", "release", "toward_rest", "retreat",
                                                              "stationary", "at_rest_end")},
                "frac_retreat_and_open_end": float((df["retreat"] & df["open_end"]).mean()),
                "frac_stationary_and_open_end": float((df["stationary"] & df["open_end"]).mean()),
                "frac_stationary_and_closed_not_rest": float((df["stationary"] & df["closed_end"] & ~df["at_rest_end"]).mean()),
                "tip_rise_m": describe(df["rise"]), "tip_path_m": describe(df["path"]),
            }
    res["per_window"] = per
    man = manifest(Path(args.root))
    xt = {}
    for e in G["task5"]:
        k_ = f"after_release={man.get(int(e), {}).get('after_release')}|open_end={bool(d.action[d.to[e] - 1, 5] >= OPEN)}"
        xt[k_] = xt.get(k_, 0) + 1
    res["task5_after_release_x_open_end"] = xt
    # median trajectories of the last 2 s (for the figure)
    for t in range(6):
        Z, Gp = [], []
        for e in G[f"task{t}"]:
            a, b = d.frm[e], d.to[e]
            if b - a >= 120:
                Z.append(tip[b - 120:b, 2] - tip[b - 1, 2]); Gp.append(d.action[b - 120:b, 5])
        curves[t] = (np.array(Z), np.array(Gp))
    update_summary(Path(args.out), "ending", res)

    plt = plt_setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    tt = np.arange(-120, 0) / FPS_SIM
    for t in range(6):
        Z, Gp = curves[t]
        if not len(Z):
            continue
        axes[0].plot(tt, np.median(Z, 0) * 100, color=COLORS[t], label=f"{t} {TASK_NAMES[t]}")
        axes[0].fill_between(tt, np.percentile(Z, 25, 0) * 100, np.percentile(Z, 75, 0) * 100, color=COLORS[t], alpha=0.12, lw=0)
        axes[1].plot(tt, np.median(Gp, 0), color=COLORS[t])
    axes[0].set_xlabel("time to episode end [s]"); axes[0].set_ylabel("grasp-point z − z(end) [cm] (median, IQR)")
    axes[0].legend(frameon=False, fontsize=5, loc="lower left", ncol=2)
    axes[0].set_title("task 3 segments are < 2 s long (not drawn)", fontsize=6.5)
    axes[1].axhline(OPEN, color="#999999", ls="--", lw=0.7); axes[1].axhline(CLOSED, color="#999999", ls=":", lw=0.7)
    axes[1].set_xlabel("time to episode end [s]"); axes[1].set_ylabel("gripper command (median)")
    names = [f"task{t}" for t in range(6)] + ["task4:policy_success", "task4:policy_before", "task4:policy_after"]
    xs = np.arange(len(names))
    r1 = [per[60][n]["frac_retreat"] for n in names]
    r2 = [per[60][n]["frac_stationary"] for n in names]
    cols = COLORS + [COLORS[4]] * 3
    axes[2].bar(xs - 0.2, r1, 0.38, color=cols, edgecolor="white", linewidth=1)
    axes[2].bar(xs + 0.2, r2, 0.38, color=cols, alpha=0.45, hatch="///", edgecolor="white", linewidth=1)
    axes[2].set_xticks(xs, ["0", "1", "2", "3", "4", "5", "4:succ", "4:before", "4:after"], rotation=45, fontsize=6)
    axes[2].set_ylabel("fraction of episodes (last 1 s)")
    axes[2].set_title("solid: retreat (rise ≥2 cm or toward rest)\nhatched: stationary (path < 1 cm)", fontsize=6.5)
    fig.tight_layout()
    savefig(fig, Path(args.out), "fig3C_ending")


# ------------------------------------------------------------------------------------------------ §3-D/E decode
BACKBONES = ("b41", "b7", "imagenet")
GRID = (6, 8)  # rows x cols of the colour-statistics grid
COLOR_FEATURES = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "luma", "saturation"]


def color_stats(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """uint8 HxWx3 -> 8 global statistics (RGB mean/std, luma, HSV saturation) and the RGB mean of a 6x8 grid, in [0, 1]."""
    x = img[::4, ::4].astype(np.float32) / 255.0  # 120 x 160
    mean, std = x.reshape(-1, 3).mean(0), x.reshape(-1, 3).std(0)
    luma = float((x @ np.array([0.299, 0.587, 0.114], np.float32)).mean())
    mx, mn = x.max(2), x.min(2)
    sat = float(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0).mean())
    h, w = x.shape[:2]
    cells = x[: h // GRID[0] * GRID[0], : w // GRID[1] * GRID[1]].reshape(GRID[0], h // GRID[0], GRID[1], w // GRID[1], 3).mean((1, 3))
    return np.concatenate([mean, std, [luma, sat]]).astype(np.float32), cells.reshape(-1).astype(np.float32)


def load_backbones(args, device: str):
    import torch
    import torchvision
    from safetensors.torch import load_file

    nets, norms, info = {}, {}, {}
    from lerobot.policies.act.modeling_act import ACTPolicy

    for name, ck in (("b41", args.ckpt41), ("b7", args.ckpt7)):
        pol = ACTPolicy.from_pretrained(str(ck)).eval()
        nets[name] = pol.model.backbone.to(device).eval()  # IntermediateLayerGetter(resnet18, layer4 -> feature_map)
        sd = load_file(str(Path(ck) / "policy_preprocessor_step_3_normalizer_processor.safetensors"))
        norms[name] = {c: (sd[f"observation.images.{c}.mean"].reshape(1, 3, 1, 1).to(device),
                           sd[f"observation.images.{c}.std"].reshape(1, 3, 1, 1).to(device)) for c in CAMS}
        info[name] = {"ckpt": ck, "model_sha256": sha256(Path(ck) / "model.safetensors"),
                      "normalizer_image_mean": {c: sd[f"observation.images.{c}.mean"].flatten().tolist() for c in CAMS},
                      "normalizer_image_std": {c: sd[f"observation.images.{c}.std"].flatten().tolist() for c in CAMS}}
        del pol
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    body = torchvision.models._utils.IntermediateLayerGetter(m, return_layers={"layer4": "feature_map"})
    nets["imagenet"] = body.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).reshape(1, 3, 1, 1)
    norms["imagenet"] = {c: (mean, std) for c in CAMS}
    info["imagenet"] = {"weights": "torchvision ResNet18_Weights.IMAGENET1K_V1", "normalizer": "ImageNet mean/std"}
    return nets, norms, info


def feature_cache_path(args) -> Path:
    return Path(args.cache) / f"frames_sub{args.subsample}_tasks{args.feature_tasks.replace(',', '')}" \
                              f"{'_max' + str(args.max_episodes) if args.max_episodes else ''}.npz"


def step_features(args) -> None:
    import av
    import torch

    d = Data(Path(args.root))
    tasks = [int(t) for t in args.feature_tasks.split(",")]
    sel_eps = []
    for t in tasks:
        e = np.flatnonzero(d.ep_task == t)
        sel_eps += list(e[: args.max_episodes] if args.max_episodes else e)
    sel_eps = np.array(sorted(sel_eps))
    gs = np.concatenate([np.arange(d.frm[e], d.to[e], args.subsample) for e in sel_eps])  # frame_index % sub == 0
    row = {int(g): i for i, g in enumerate(gs)}
    M = len(gs)
    out_path = feature_cache_path(args)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[features] {len(sel_eps)} episodes, {M} sampled frames x {len(CAMS)} cameras -> {out_path}")
    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    running = [ln for ln in subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout.splitlines()
               if re.search(r"lerobot-train|lerobot_train|train_aug_fraction|train_task_fraction", ln) and "grep" not in ln
               and int(ln.split()[0]) != os.getpid()]
    if running and device == "mps":
        print(f"[features] training is running, MPS is left to it, using CPU (CLAUDE.md §3.1): {running[:2]}")
        device = "cpu"
    nets, norms, binfo = load_backbones(args, device)
    feats = {b: {c: np.zeros((M, 512), np.float16) for c in CAMS} for b in BACKBONES}
    colors = {c: np.zeros((M, len(COLOR_FEATURES)), np.float32) for c in CAMS}
    cells = {c: np.zeros((M, GRID[0] * GRID[1] * 3), np.float32) for c in CAMS}
    got = {c: np.zeros(M, bool) for c in CAMS}
    t_mismatch = {c: 0 for c in CAMS}
    fps = d.fps_meta
    sel_set = set(int(e) for e in sel_eps)
    t0 = time.time()

    def flush(cam, batch, rows_):
        x = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        with torch.no_grad():
            for b in BACKBONES:
                m_, s_ = norms[b][cam]
                f = nets[b]((x - m_) / s_)["feature_map"].mean((2, 3))
                feats[b][cam][rows_] = f.float().cpu().numpy().astype(np.float16)

    for cam in CAMS:
        key = f"observation.images.{cam}"
        e_df = d.eps[["episode_index", f"videos/{key}/chunk_index", f"videos/{key}/file_index",
                      f"videos/{key}/from_timestamp", f"videos/{key}/to_timestamp", "length"]].copy()
        e_df.columns = ["ep", "chunk", "file", "t0", "t1", "length"]
        for (chunk, fidx), grp in e_df.groupby(["chunk", "file"]):
            grp = grp.sort_values("t0")
            if not set(grp["ep"]) & sel_set:
                continue
            path = Path(args.root) / d.info["video_path"].format(video_key=key, chunk_index=int(chunk), file_index=int(fidx))
            starts, eps_ = grp["t0"].to_numpy(), grp["ep"].to_numpy()
            lens = grp["length"].to_numpy()
            first = grp[grp["ep"].isin(sel_set)]["t0"].min()
            last = grp[grp["ep"].isin(sel_set)]["t1"].max()
            with av.open(str(path)) as cont:
                st = cont.streams.video[0]
                st.thread_type = "AUTO"
                if first > 1.0:
                    cont.seek(int(max(first - 1.0, 0) / st.time_base), stream=st, backward=True, any_frame=False)
                batch, brows = [], []
                for fr in cont.decode(st):
                    t = float(fr.pts * st.time_base)
                    if t < first - 1e-3:
                        continue
                    if t > last + 1e-3:
                        break
                    j = int(np.searchsorted(starts, t + 1e-3, side="right") - 1)
                    if j < 0:
                        continue
                    k = int(round((t - starts[j]) * fps))
                    if abs(t - (starts[j] + k / fps)) > 1e-3:
                        t_mismatch[cam] += 1
                        continue
                    if k >= lens[j] or k % args.subsample or int(eps_[j]) not in sel_set:
                        continue
                    g = int(d.frm[eps_[j]] + k)
                    r = row[g]
                    img = fr.to_ndarray(format="rgb24")
                    colors[cam][r], cells[cam][r] = color_stats(img)
                    got[cam][r] = True
                    batch.append(img); brows.append(r)
                    if len(batch) == args.batch:
                        flush(cam, batch, brows); batch, brows = [], []
                if batch:
                    flush(cam, batch, brows)
            done = int(got[cam].sum())
            print(f"[features] {cam} file {int(fidx):03d}: {done}/{M} frames, {time.time() - t0:.0f} s", flush=True)
    meta = {"subsample": args.subsample, "tasks": tasks, "episodes": len(sel_eps), "frames": M,
            "decoded": {c: int(got[c].sum()) for c in CAMS}, "timestamp_mismatch": t_mismatch, "device": device,
            "backbones": binfo, "pooling": "global average of layer4 (512 x 15 x 20) per camera", "seconds": time.time() - t0,
            "color_features": COLOR_FEATURES, "grid": GRID}
    np.savez(out_path, g=gs, ep=d.ep_of[gs], fi=d.fi[gs], task=d.task_of[gs],
             **{f"color_{c}": colors[c] for c in CAMS}, **{f"cells_{c}": cells[c] for c in CAMS},
             **{f"feat_{b}_{c}": feats[b][c] for b in BACKBONES for c in CAMS}, **{f"got_{c}": got[c] for c in CAMS})
    out_path.with_suffix(".json").write_text(json.dumps(jsonable(meta), indent=1))
    # check the decoder against LeRobotDataset (the training pipeline) and the normalisation against the preprocessor
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    ds = LeRobotDataset("edge-inference/cohab-so101-pick-orange-dataset", root=Path(args.root), video_backend="pyav")
    rng = np.random.default_rng(1)
    checks = []
    for t in tasks:
        cand = np.flatnonzero(d.task_of[gs] == t)
        r = int(rng.choice(cand))
        it = ds[int(gs[r])]
        diffs = {}
        for cam in CAMS:
            ref = (it[f"observation.images.{cam}"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            mine_c, _ = color_stats(ref)
            diffs[cam] = float(np.abs(mine_c - colors[cam][r]).max())
        checks.append({"task": t, "global_index": int(gs[r]), "max_abs_colour_stat_diff_vs_LeRobotDataset": diffs})
    cfg = PreTrainedConfig.from_pretrained(str(args.ckpt41))
    cfg.device = device
    pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(args.ckpt41),
                                      preprocessor_overrides={"device_processor": {"device": device}})
    it = ds[int(gs[0])]
    batch = pre({"observation.state": it["observation.state"], **{f"observation.images.{c}": it[f"observation.images.{c}"] for c in CAMS}})
    pre_diff = {}
    for c in CAMS:
        m_, s_ = norms["b41"][c]
        mine = (it[f"observation.images.{c}"].to(device)[None] - m_) / s_
        pre_diff[c] = float((batch[f"observation.images.{c}"] - mine).abs().max())
    meta["checks"] = {"decoder_vs_LeRobotDataset": checks, "normalisation_vs_ckpt41_preprocessor_max_abs": pre_diff}
    out_path.with_suffix(".json").write_text(json.dumps(jsonable(meta), indent=1))
    update_summary(Path(args.out), "features", {"cache": out_path, **meta})


def load_cache(args) -> tuple[dict, dict]:
    p = feature_cache_path(args)
    if not p.exists():
        raise SystemExit(f"{p} is missing: run the features step first (same --subsample / --feature-tasks)")
    z = np.load(p)
    return {k: z[k] for k in z.files}, json.loads(p.with_suffix(".json").read_text())


def open_dataset(root: Path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset("edge-inference/cohab-so101-pick-orange-dataset", root=Path(root), video_backend="pyav")


def frame_rgb(ds, g: int) -> dict[str, np.ndarray]:
    it = ds[int(g)]
    return {c: (it[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) for c in CAMS}


def tile(img: np.ndarray, w: int = 256) -> np.ndarray:
    from PIL import Image

    h = int(round(img.shape[0] * w / img.shape[1]))
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


def logreg_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5, l2: float = 1e-3, seed: int = 0) -> dict:
    """Class-balanced L2 logistic regression, cross-validated with whole episodes held out; balanced accuracy and AUC."""
    import torch
    import torch.nn.functional as F

    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = {g: i % folds for i, g in enumerate(rng.permutation(ug))}
    f = np.array([fold_of[g] for g in groups])
    score = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xt = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr], dtype=torch.float32)
        sw = torch.where(yt > 0.5, 0.5 / yt.mean(), 0.5 / (1 - yt.mean()))
        W = torch.zeros(X.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=300, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = (sw * F.binary_cross_entropy_with_logits(Xt @ W + b, yt, reduction="none")).mean() + l2 * (W ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        score[te] = (torch.tensor((X[te] - mu) / sd, dtype=torch.float32) @ W + b).detach().numpy()
    yhat = score > 0
    bal = 0.5 * ((yhat[y == 1]).mean() + (~yhat[y == 0]).mean())
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return {"balanced_accuracy": float(bal), "auc": float(auc), "n_pos": int(n1), "n_neg": int(n0),
            "episodes": int(len(ug)), "folds": folds}


def unit_concat(Z: dict, b: str) -> np.ndarray:
    """Per-camera L2-normalised features, concatenated (front, wrist) and scaled to unit norm."""
    parts = []
    for c in CAMS:
        x = Z[f"feat_{b}_{c}"].astype(np.float32)
        parts.append(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8))
    return np.concatenate(parts, 1) / np.sqrt(2)


def step_visual(args) -> None:
    from aiku_hands.eval.wilson import wilson_interval  # noqa: F401  (kept for symmetry with conflict)

    d = Data(Path(args.root))
    Z, meta = load_cache(args)
    task = Z["task"]
    ep = Z["ep"]
    res: dict = {"cache": feature_cache_path(args), "subsample": args.subsample, "features": COLOR_FEATURES,
                 "pixel_range": "[0, 1], every 4th pixel"}
    per = {}
    for c in CAMS:
        C = Z[f"color_{c}"]
        per[c] = {}
        h = C[task == 0]
        h_ep = pd.DataFrame(h).groupby(ep[task == 0]).mean().to_numpy()
        for t in np.unique(task):
            x = C[task == t]
            x_ep = pd.DataFrame(x).groupby(ep[task == t]).mean().to_numpy()
            pooled = np.sqrt((h_ep.var(0) + x_ep.var(0)) / 2) + 1e-9
            per[c][int(t)] = {"frames": int(len(x)), "median": dict(zip(COLOR_FEATURES, np.median(x, 0))),
                              "q25": dict(zip(COLOR_FEATURES, np.percentile(x, 25, 0))),
                              "q75": dict(zip(COLOR_FEATURES, np.percentile(x, 75, 0))),
                              "cohens_d_episode_means_vs_task0": dict(zip(COLOR_FEATURES, (x_ep.mean(0) - h_ep.mean(0)) / pooled))}
    res["global_stats"] = per
    # static cells: the quarter of grid cells whose RGB mean varies least over the human frames
    static, bg = {}, {}
    for c in CAMS:
        cells = Z[f"cells_{c}"].reshape(len(task), GRID[0] * GRID[1], 3)
        v = cells[task == 0].mean(2).std(0)
        idx = np.argsort(v)[: GRID[0] * GRID[1] // 4]
        static[c] = idx
        bgv = cells[:, idx, :]  # frames x cells x 3
        hb = bgv[task == 0].reshape(-1, len(idx) * 3)
        bg[c] = {"cells": idx.tolist(), "task0_temporal_std_of_cells": v[idx]}
        for t in np.unique(task):
            x = bgv[task == t].reshape(-1, len(idx) * 3)
            dz = (np.median(x, 0) - np.median(hb, 0)) / (hb.std(0) + 1e-4)
            bg[c][int(t)] = {"mean_rgb_static_cells": bgv[task == t].mean((0, 1)),
                             "median_abs_diff_vs_task0_per_cell_channel": float(np.median(np.abs(np.median(x, 0) - np.median(hb, 0)))),
                             "max_abs_diff_vs_task0_per_cell_channel": float(np.max(np.abs(np.median(x, 0) - np.median(hb, 0)))),
                             "median_abs_z_vs_task0": float(np.median(np.abs(dz)))}
    res["static_cells"] = bg
    # separability of the source (task 0 vs task t) from the frames alone, whole episodes held out
    sep = {}
    feats = {
        "global_colour_stats (16)": np.concatenate([Z[f"color_{c}"] for c in CAMS], 1),
        "static_cells_rgb (72)": np.concatenate([Z[f"cells_{c}"].reshape(len(task), -1, 3)[:, static[c], :].reshape(len(task), -1) for c in CAMS], 1),
        "imagenet_resnet18 (1024)": unit_concat(Z, "imagenet"),
    }
    for fname, X in feats.items():
        sep[fname] = {}
        for t in np.unique(task):
            if t == 0:
                continue
            m_ = (task == 0) | (task == t)
            sep[fname][int(t)] = logreg_cv(X[m_], (task[m_] == t).astype(int), ep[m_])
        print(f"[visual] {fname}: " + ", ".join(f"t{t} bal.acc {v['balanced_accuracy']:.3f}" for t, v in sep[fname].items()))
    res["separability_logreg_cv"] = sep
    res["separability_note"] = ("balanced accuracy 0.5 = indistinguishable; global/static-cell statistics carry rendering and "
                                "lighting, ImageNet features also carry scene content (arm pose, orange layout)")
    update_summary(Path(args.out), "visual", res)

    # figures: montage per camera, colour statistics
    plt = plt_setup()
    ds = open_dataset(Path(args.root))
    rng = np.random.default_rng(0)
    picks = {}
    for t in range(6):
        eps_ = rng.choice(np.flatnonzero(d.ep_task == t), 6, replace=False)
        picks[t] = [int(d.frm[e] + rng.integers(d.length[e])) for e in eps_]
    imgs = {t: [frame_rgb(ds, g) for g in picks[t]] for t in range(6)}
    for c in CAMS:
        rows = [np.concatenate([np.pad(tile(im[c], 256), ((2, 2), (2, 2), (0, 0)), constant_values=255) for im in imgs[t]], 1)
                for t in range(6)]
        comp = np.concatenate(rows, 0)
        fig, ax = plt.subplots(figsize=(comp.shape[1] / 300, comp.shape[0] / 300 + 0.2))
        ax.imshow(comp, interpolation="none")
        hgt = comp.shape[0] / 6
        ax.set_yticks([hgt * (t + 0.5) for t in range(6)], [f"task {t}\n{TASK_NAMES[t]}" for t in range(6)], fontsize=4)
        ax.set_xticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{c} camera, 6 random frames per task (rows)", fontsize=5)
        savefig(fig, Path(args.out), f"fig3D_montage_{c}")
    res["montage_frames"] = picks
    update_summary(Path(args.out), "visual", res)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0))
    for i, c in enumerate(CAMS):
        C = Z[f"color_{c}"]
        for j, (fi_, lab) in enumerate(((6, "luma (mean)"), (7, "HSV saturation (mean)"), (3, "std of R (contrast)"))):
            ax = axes[i, j]
            data = [C[task == t, fi_] for t in range(6)]
            bp = ax.boxplot(data, showfliers=False, patch_artist=True, medianprops={"color": "#191919"})
            for t, b_ in enumerate(bp["boxes"]):
                b_.set_facecolor(COLORS[t]); b_.set_alpha(0.75)
            ax.set_xticks(range(1, 7), [str(t) for t in range(6)])
            ax.set_title(f"{c}: {lab}")
            if i == 1:
                ax.set_xlabel("task")
    fig.suptitle(f"Per-frame colour statistics (every {args.subsample}th frame; box IQR, whiskers 1.5 IQR)", fontsize=8.5)
    fig.tight_layout()
    savefig(fig, Path(args.out), "fig3D_colour_stats")
    # where the picture differs: median cell luma of task t minus task 0, on the 6 x 8 grid (static cells outlined)
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
    fig, axes = plt.subplots(2, 5, figsize=(7.4, 2.9))
    lw_ = np.array([0.299, 0.587, 0.114], np.float32)
    for i, c in enumerate(CAMS):
        cl = Z[f"cells_{c}"].reshape(len(task), GRID[0] * GRID[1], 3) @ lw_
        h0 = np.median(cl[task == 0], 0)
        diffs = [np.median(cl[task == t], 0) - h0 for t in range(1, 6)]
        vmax = float(np.max(np.abs(diffs))) * 255
        for k, t in enumerate(range(1, 6)):
            ax = axes[i, k]
            im = ax.imshow(diffs[k].reshape(GRID) * 255, cmap=cmap, vmin=-vmax, vmax=vmax)
            for cidx in static[c]:
                r_, c_ = divmod(int(cidx), GRID[1])
                ax.add_patch(Rectangle((c_ - 0.5, r_ - 0.5), 1, 1, fill=False, ec="#191919", lw=0.6))
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title(f"{c}: task {t} − task 0", fontsize=6.5)
        fig.colorbar(im, ax=axes[i, :].tolist(), fraction=0.02, pad=0.01).set_label("median luma diff [/255]", fontsize=6)
    fig.suptitle("Median luma per grid cell, corrective task minus human demos (outlined: the 12 cells most static in task 0)", fontsize=7.5)
    savefig(fig, Path(args.out), "fig3D_cell_luma_diff")


# ------------------------------------------------------------------------------------------------ §3-E conflict
def chunks(d: Data, gs: np.ndarray, n: int = CHUNK) -> tuple[np.ndarray, np.ndarray]:
    """Next n action rows from each frame (the row itself first), NaN past the episode end, and the valid length."""
    out = np.full((len(gs), n, 6), np.nan, np.float32)
    L = np.zeros(len(gs), np.int64)
    for i, g in enumerate(gs):
        end = d.to[d.ep_of[g]]
        m = min(n, end - g)
        out[i, :m] = d.action[g:g + m]
        L[i] = m
    return out, L


def chunk_l1(A: np.ndarray, LA: np.ndarray, B: np.ndarray, LB: np.ndarray, scale: np.ndarray | None = None) -> np.ndarray:
    """Mean over the common valid steps of the L1 norm (over the 6 dims) of the difference of two action chunks."""
    L = np.minimum(LA, LB)
    diff = np.abs(A - B)
    if scale is not None:
        diff = diff / scale
    valid = np.arange(A.shape[1])[None, :] < L[:, None]
    s_ = np.where(valid[:, :, None], np.nan_to_num(diff), 0).sum((1, 2))
    return s_ / np.maximum(L, 1)


def nn_search(Q: np.ndarray, R: np.ndarray, q_ep=None, r_ep=None, q_fi=None, r_fi=None, exclude: str = "none"):
    import torch

    Qt, Rt = torch.from_numpy(Q), torch.from_numpy(R)
    idx = np.empty(len(Q), np.int64)
    dist = np.empty(len(Q), np.float32)
    for i in range(0, len(Q), 1024):
        dd = torch.cdist(Qt[i:i + 1024], Rt)
        if exclude != "none":
            same = torch.from_numpy(q_ep[i:i + 1024, None] == r_ep[None, :])
            if exclude.startswith("pm"):
                same &= torch.from_numpy(np.abs(q_fi[i:i + 1024, None] - r_fi[None, :]) <= int(exclude[2:]))
            dd[same] = float("inf")
        v, j = dd.min(1)
        idx[i:i + 1024], dist[i:i + 1024] = j.numpy(), v.numpy()
    return idx, dist


def step_conflict(args) -> None:
    from aiku_hands.eval.wilson import wilson_interval

    d = Data(Path(args.root))
    Z, meta = load_cache(args)
    stats = json.loads((Path(args.root) / "meta/stats.json").read_text())
    a_std = np.array(stats["action"]["std"], np.float32)
    s_std = np.array(stats["observation.state"]["std"], np.float32)
    gs, task, ep, fi = Z["g"], Z["task"], Z["ep"], Z["fi"]
    A, LA = chunks(d, gs)
    ref = np.flatnonzero(task == 0)
    res: dict = {"definition": {
        "frames": f"every {args.subsample}th frame (frame_index % {args.subsample} == 0) of every episode of the tasks in the cache",
        "feature": "ResNet18 layer4 globally average-pooled per camera (512), each camera L2-normalised, front+wrist concatenated "
                   "(1024, unit norm); distance = Euclidean (monotone in cosine)",
        "images": "decoded RGB in [0,1], normalised with the checkpoint's image normaliser (ImageNet mean/std, lerobot "
                  "use_imagenet_stats=True) for b41/b7, ImageNet mean/std for the ImageNet backbone",
        "action_diff": f"mean over the next {CHUNK} action rows (row t first) of the L1 norm over the 6 dims, lerobot units; "
                       "when either chunk reaches its episode end, only the common rows are compared",
        "reference": "all sampled task-0 frames",
        "baselines": {"B1_other_episode": "task-0 query, nearest task-0 frame of another episode",
                      "B2_pm60": "task-0 query, nearest task-0 frame, same-episode frames within +-60 steps (1 s) excluded"},
        "similar": "absolute: feature distance <= the x-th percentile of B1's nearest-neighbour distances; relative: <= the "
                   "x-th percentile of the query set's own nearest-neighbour distances (its most task-0-like frames)",
        "conflict": "action_diff > the 90th (95th) percentile of B1's action_diff",
    }}
    qsets = {f"task{t}": np.flatnonzero(task == t) for t in np.unique(task) if t != 0}
    out_b = {}
    pair_store = {}
    for b in BACKBONES:
        F = unit_concat(Z, b)
        R = F[ref]
        sets = {}
        j, dist = nn_search(F[ref], R, ep[ref], ep[ref], fi[ref], fi[ref], exclude="other")
        sets["B1_other_episode"] = (ref, ref[j], dist)
        j, dist = nn_search(F[ref], R, ep[ref], ep[ref], fi[ref], fi[ref], exclude="pm60")
        sets["B2_pm60"] = (ref, ref[j], dist)
        for name, qi in qsets.items():
            j, dist = nn_search(F[qi], R)
            sets[name] = (qi, ref[j], dist)
        rows = {}
        b1_feat = sets["B1_other_episode"][2]
        qi_, ni_, _ = sets["B1_other_episode"]
        b1_act = chunk_l1(A[qi_], LA[qi_], A[ni_], LA[ni_])
        thr_feat = {x: float(np.percentile(b1_feat, x)) for x in (10, 25, 50)}
        thr_act = {p_: float(np.percentile(b1_act, p_)) for p_ in (90, 95)}
        for name, (qi, ni, dist) in sets.items():
            act = chunk_l1(A[qi], LA[qi], A[ni], LA[ni])
            act_z = chunk_l1(A[qi], LA[qi], A[ni], LA[ni], scale=a_std)
            first = np.abs(A[qi, 0] - A[ni, 0]).sum(1)
            st_l1 = np.abs(d.state[gs[qi]] - d.state[gs[ni]]).sum(1)
            st_z = (np.abs(d.state[gs[qi]] - d.state[gs[ni]]) / s_std).sum(1)
            trunc = float((np.minimum(LA[qi], LA[ni]) < CHUNK).mean())
            r = {"queries": int(len(qi)), "query_episodes": int(len(np.unique(ep[qi]))),
                 "feature_dist": describe(dist), "action_diff": describe(act), "action_diff_z": describe(act_z),
                 "first_action_diff": describe(first), "state_diff_l1": describe(st_l1), "state_diff_z": describe(st_z),
                 "frac_truncated_chunks": trunc, "frac_same_episode_nn": float((ep[ni] == ep[qi]).mean()),
                 "unconditional_conflict": {}, "similar_and_conflict": {}}
            for p_, ta in thr_act.items():
                k = int((act > ta).sum())
                r["unconditional_conflict"][f"q{p_}"] = {"k": k, "n": int(len(act)), "rate_ci": wilson_interval(k, len(act))}
            for x, tf in thr_feat.items():
                sim = dist <= tf
                r["similar_and_conflict"][f"x{x}"] = {"frac_similar": float(sim.mean()), "n_similar": int(sim.sum())}
                for p_, ta in thr_act.items():
                    k = int((sim & (act > ta)).sum())
                    n = int(sim.sum())
                    eps_with = int(len(np.unique(ep[qi][sim & (act > ta)])))
                    r["similar_and_conflict"][f"x{x}"][f"q{p_}"] = {
                        "k": k, "n": n, "rate_ci": wilson_interval(k, n) if n else None, "episodes_with_conflict": eps_with,
                        "median_state_diff_z_conflict": float(np.median(st_z[sim & (act > ta)])) if k else None,
                        "median_state_diff_z_nonconflict": float(np.median(st_z[sim & ~(act > ta)])) if n - k else None}
            r["similar_rel_and_conflict"] = {}
            for x in (10, 25, 50):
                sim = dist <= np.percentile(dist, x)
                n = int(sim.sum())
                r["similar_rel_and_conflict"][f"x{x}"] = {"feature_threshold": float(np.percentile(dist, x)), "n_similar": n}
                for p_, ta in thr_act.items():
                    k = int((sim & (act > ta)).sum())
                    r["similar_rel_and_conflict"][f"x{x}"][f"q{p_}"] = {
                        "k": k, "n": n, "rate_ci": wilson_interval(k, n), "episodes_with_conflict": int(len(np.unique(ep[qi][sim & (act > ta)]))),
                        "median_state_diff_z_conflict": float(np.median(st_z[sim & (act > ta)])) if k else None,
                        "median_state_diff_z_nonconflict": float(np.median(st_z[sim & ~(act > ta)])) if n - k else None}
            rows[name] = r
            pair_store[(b, name)] = (qi, ni, dist, act, st_z)
        # action difference in bins of feature distance (common bins from B1 quantiles)
        edges = np.unique(np.percentile(np.concatenate([v[2] for v in sets.values()]), np.linspace(0, 100, 11)))
        binned = {}
        for name, (qi, ni, dist) in sets.items():
            act = pair_store[(b, name)][3]
            k_ = np.clip(np.searchsorted(edges, dist, side="right") - 1, 0, len(edges) - 2)
            binned[name] = [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int((k_ == i).sum()),
                             "median_action_diff": float(np.median(act[k_ == i])) if (k_ == i).any() else None}
                            for i in range(len(edges) - 1)]
        for name, r in rows.items():
            r["feature_dist_median_over_B1"] = r["feature_dist"]["q50"] / rows["B1_other_episode"]["feature_dist"]["q50"]
            r["action_diff_median_over_B1"] = r["action_diff"]["q50"] / rows["B1_other_episode"]["action_diff"]["q50"]
        out_b[b] = {"thresholds_feature": thr_feat, "thresholds_action": thr_act, "sets": rows, "binned": binned}
        s5 = rows.get("task5", {}).get("similar_and_conflict", {}).get("x10", {}).get("q90", {})
        print(f"[conflict] {b}: B1 thr10 {thr_feat[10]:.4f}, act q90 {thr_act[90]:.2f}; task5 similar&conflict "
              f"{s5.get('k')}/{s5.get('n')}; B1 {rows['B1_other_episode']['similar_and_conflict']['x10']['q90']['k']}/"
              f"{rows['B1_other_episode']['similar_and_conflict']['x10']['q90']['n']}")
    res["backbones"] = out_b
    update_summary(Path(args.out), "conflict", res)

    # figures
    plt = plt_setup()
    names = ["B1_other_episode", "B2_pm60"] + list(qsets)
    style = {"B1_other_episode": ("#191919", "-"), "B2_pm60": ("#999999", "--")}
    style.update({f"task{t}": (COLORS[t], "-") for t in range(1, 6)})
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 6.4))
    for i, b in enumerate(BACKBONES):
        for name in names:
            if (b, name) not in pair_store:
                continue
            qi, ni, dist, act, _ = pair_store[(b, name)]
            col, ls = style[name]
            lw = 1.6 if name in ("task5", "task1", "B1_other_episode") else 0.9
            x = np.sort(act)
            axes[i, 0].plot(x, np.linspace(0, 1, len(x)), color=col, ls=ls, lw=lw, label=name)
            x = np.sort(dist)
            axes[i, 1].plot(x, np.linspace(0, 1, len(x)), color=col, ls=ls, lw=lw)
            bn = out_b[b]["binned"][name]
            mids = [(r_["lo"] + r_["hi"]) / 2 for r_ in bn if r_["n"] >= 20]
            meds = [r_["median_action_diff"] for r_ in bn if r_["n"] >= 20]
            axes[i, 2].plot(mids, meds, color=col, ls=ls, lw=lw, marker="o", ms=2.5)
        axes[i, 0].axvline(out_b[b]["thresholds_action"][90], color="#bbbbbb", lw=0.7, ls=":")
        axes[i, 1].axvline(out_b[b]["thresholds_feature"][10], color="#bbbbbb", lw=0.7, ls=":")
        axes[i, 0].set_xscale("log")
        axes[i, 0].set_ylabel(f"{b}\nECDF")
        axes[i, 2].set_ylabel("median action diff")
    axes[0, 0].legend(frameon=False, fontsize=5.5, loc="upper left")
    axes[2, 0].set_xlabel(f"action-chunk diff to NN (mean L1 over {CHUNK} rows)")
    axes[2, 1].set_xlabel("feature distance to NN in task 0")
    axes[2, 2].set_xlabel("feature distance (decile bins, n>=20)")
    axes[0, 0].set_title("action diff (dotted: B1 q90)")
    axes[0, 1].set_title("feature distance (dotted: B1 q10)")
    axes[0, 2].set_title("action diff vs feature distance")
    fig.tight_layout()
    savefig(fig, Path(args.out), "fig3E_conflict_distributions")
    # montage of the most conflicting visually similar pairs (backbone 4-1)
    ds = open_dataset(Path(args.root))
    listed = {}
    for name in ("task5", "task1"):
        if ("b41", name) not in pair_store:
            continue
        qi, ni, dist, act, st_z = pair_store[("b41", name)]
        ta = out_b["b41"]["thresholds_action"][90]
        cand = np.flatnonzero((dist <= out_b["b41"]["thresholds_feature"][10]) & (act > ta))
        label = "absolute x10"
        if len(cand) < 6:  # the set has (almost) no frame as close to task 0 as B1's closest tenth: use its own closest tenth
            cand = np.flatnonzero((dist <= np.percentile(dist, 10)) & (act > ta)); label = "relative x10"
        cand = cand[np.argsort(-act[cand])]
        chosen, seen = [], set()
        for c_ in cand:
            if ep[qi[c_]] in seen:
                continue
            seen.add(ep[qi[c_]]); chosen.append(c_)
            if len(chosen) == 6:
                break
        listed[name] = {"similarity": label, "pairs": [{"query_global": int(gs[qi[c_]]), "query_episode": int(ep[qi[c_]]),
                                                        "query_frame": int(fi[qi[c_]]), "nn_global": int(gs[ni[c_]]),
                                                        "nn_episode": int(ep[ni[c_]]), "nn_frame": int(fi[ni[c_]]),
                                                        "feature_dist": float(dist[c_]), "action_diff": float(act[c_]),
                                                        "state_diff_z": float(st_z[c_])} for c_ in chosen]}
        if not chosen:
            continue
        fig = plt.figure(figsize=(7.4, 1.25 * len(chosen) + 0.3))
        gsp = fig.add_gridspec(len(chosen), 5, width_ratios=[1, 1, 1, 1, 1.25], wspace=0.05, hspace=0.5,
                               top=1 - 0.35 / (1.25 * len(chosen) + 0.3))
        for r_, c_ in enumerate(chosen):
            qa, na = frame_rgb(ds, gs[qi[c_]]), frame_rgb(ds, gs[ni[c_]])
            for k_, (im, lab) in enumerate(((qa["front"], f"{name} ep{ep[qi[c_]]} f{fi[qi[c_]]} front"), (qa["wrist"], "wrist"),
                                            (na["front"], f"task0 ep{ep[ni[c_]]} f{fi[ni[c_]]} front"), (na["wrist"], "wrist"))):
                ax = fig.add_subplot(gsp[r_, k_])
                ax.imshow(tile(im, 200)); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                ax.set_title(lab, fontsize=4.5, pad=1.5)
            ax = fig.add_subplot(gsp[r_, 4])
            Lq = int(LA[qi[c_]]); Ln = int(LA[ni[c_]])
            for jj in range(6):
                ax.plot(A[qi[c_], :Lq, jj], color=COLORS[jj], lw=1.0)
                ax.plot(A[ni[c_], :Ln, jj], color=COLORS[jj], lw=1.0, ls="--")
            ax.set_title(f"feat {dist[c_]:.3f}  act {act[c_]:.0f}  state_z {st_z[c_]:.1f}", fontsize=4.5, pad=1.5)
            ax.tick_params(labelsize=4)
            ax.yaxis.tick_right()
        fig.suptitle(f"4-1 backbone: {name} frames (left) whose nearest task-0 frame (middle) is visually close "
                     f"({label}) but the next {CHUNK} actions differ most (right: query solid, NN dashed, colour = joint)", fontsize=5.5,
                     y=1 - 0.1 / (1.25 * len(chosen) + 0.3))
        savefig(fig, Path(args.out), f"fig3E_pairs_{name}")
    res["montage_pairs"] = listed
    update_summary(Path(args.out), "conflict", res)


# ------------------------------------------------------------------------------------------------------------ main
STEPS = {}  # filled below


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["verify", "integrity", "dist", "speed", "ending", "features", "visual", "conflict", "all"])
    for k in ("root", "human", "drive", "code", "cache", "ckpt41", "ckpt7", "out", "config41", "config7"):
        ap.add_argument(f"--{k}", type=Path, default=DEF[k])
    ap.add_argument("--subsample", type=int, default=10, help="§3-D/E: every n-th frame of an episode (frame_index %% n == 0)")
    ap.add_argument("--device", default="mps", help="§3-E feature extraction: mps or cpu")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--feature-tasks", default="0,1,2,3,4,5", help="§3-D/E: tasks whose frames are decoded")
    ap.add_argument("--max-episodes", type=int, default=0, help="debug: decode at most this many episodes per task")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    steps = list(STEPS) if args.step == "all" else [args.step]
    for s in steps:
        t0 = time.time()
        print(f"=== {s} ===")
        STEPS[s](args)
        print(f"=== {s} done in {time.time() - t0:.1f} s ===")


STEPS.update({"verify": step_verify, "integrity": step_integrity, "dist": step_dist, "speed": step_speed,
              "ending": step_ending, "features": step_features, "visual": step_visual, "conflict": step_conflict})

if __name__ == "__main__":
    main()
