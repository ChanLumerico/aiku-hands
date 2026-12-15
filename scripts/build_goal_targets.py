#!/usr/bin/env python
"""Per-frame goal targets for the goal-conditioned ACT (src/aiku_hands/policies/goal_act), from the demonstrations alone.

    python scripts/build_goal_targets.py --root <dataset root> --out <targets.npz>

For every frame: the stage of the NEXT gripper event of the same episode within `--ahead` rows (default 100), and where the
grasp point (SO-101 forward kinematics of the observed joints) is at that event:
    0  grasp    the gripper command closes (<= 20 after it was >= 38) with the grasp point at table height, arm unfolded,
                and the grasp point rises more than 3 cm before the command opens again (an orange was picked up)
    1  release  the gripper command opens (>= 38 after it was <= 20) right after such a grasp (the carried orange is let go)
    2  none     no such event within `--ahead` rows, or a row before the previous event
A row belongs to the event that follows it only after the previous event of the episode (no label crosses an event).
The table is keyed by the dataset's global frame `index`; `episode_index` / `frame_index` are stored for checks.
Also stored: the grid the policy classifies positions on (origin, shape, cell size), chosen to cover every event
position of the dataset with a 4 cm margin.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # aiku_hands, also when it is not pip-installed
from aiku_hands.losses.grasp_point import SO101GraspPoint  # noqa: E402

OPEN, CLOSED, TABLE_Z, LIFT_M, GRASP, RELEASE, NONE = 38.0, 20.0, 0.985, 0.03, 0, 1, 2


def events(grip: np.ndarray) -> np.ndarray:
    """rows where the gripper command crosses from the open side (>= 38) to the closed side (<= 20) or back"""
    keep = np.flatnonzero((grip >= OPEN) | (grip <= CLOSED))
    return keep[1:][np.diff((grip[keep] >= OPEN).astype(int)) != 0]


def label_episode(state: np.ndarray, action: np.ndarray, tip: np.ndarray, ahead: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(state)
    stage, xy, rows = np.full(n, NONE, np.int8), np.full((n, 2), np.nan, np.float32), np.full(n, -1, np.int16)
    prev, held = -1, False
    ev = events(action[:, 5])
    for j, t in enumerate(ev):
        grab = action[t, 5] <= CLOSED
        folded = state[t, 1] < -85 and state[t, 2] > 85
        end = ev[j + 1] if j + 1 < len(ev) else n  # the command stays on this side until here
        kind = NONE
        if grab and tip[t, 2] < TABLE_Z and not folded and tip[t:end, 2].max() > tip[t, 2] + LIFT_M:
            kind, held = GRASP, True
        elif not grab and held:
            kind, held = RELEASE, False
        else:
            held = False
        if kind != NONE:
            w = slice(max(t - ahead, prev + 1), t + 1)
            stage[w], xy[w], rows[w] = kind, tip[t, :2], t - np.arange(w.start, w.stop)
        prev = t
    return stage, xy, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ahead", type=int, default=100)
    ap.add_argument("--cell_m", type=float, default=0.02)
    a = ap.parse_args()
    df = pd.read_parquet(a.root / "data", columns=["index", "episode_index", "frame_index", "observation.state", "action"])
    df = df.sort_values("index").reset_index(drop=True)
    assert (df["index"].to_numpy() == np.arange(len(df))).all(), "global frame index is not 0..N-1"
    fk = SO101GraspPoint()
    stage, xy, rows = np.empty(len(df), np.int8), np.empty((len(df), 2), np.float32), np.empty(len(df), np.int16)
    for _, d in df.groupby("episode_index"):
        assert (np.diff(d["frame_index"].to_numpy()) == 1).all()
        s, act = np.stack(d["observation.state"]).astype(np.float64), np.stack(d["action"]).astype(np.float64)
        tip = fk.tip(torch.from_numpy(s[:, :5])).numpy()
        i = d.index.to_numpy()
        stage[i], xy[i], rows[i] = label_episode(s, act, tip, a.ahead)
    has = stage != NONE
    lo, hi = np.nanmin(xy, 0) - 0.04, np.nanmax(xy, 0) + 0.04
    shape = np.ceil((hi - lo) / a.cell_m).astype(int)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, stage=stage, xy=xy, rows=rows, episode_index=df["episode_index"].to_numpy().astype(np.int32),
                        frame_index=df["frame_index"].to_numpy().astype(np.int32), grid_origin=lo.astype(np.float32),
                        grid_shape=shape.astype(np.int32), cell_m=np.float32(a.cell_m), ahead=np.int32(a.ahead))
    ep = df["episode_index"].to_numpy()
    first = np.r_[True, (np.diff(rows.astype(int)) != -1) | (np.diff(ep) != 0)]  # first row of every labelled stretch
    print(f"frames {len(df)}, episodes {df['episode_index'].nunique()}; grasp rows {int((stage == GRASP).sum())}, release rows {int((stage == RELEASE).sum())}, "
          f"none rows {int((stage == NONE).sum())}")
    print(f"events: grasps {int(((rows == 0) & (stage == GRASP)).sum())}, releases {int(((rows == 0) & (stage == RELEASE)).sum())}; "
          f"labelled stretches {int((first & has).sum())}")
    print(f"grid origin {np.round(lo, 3).tolist()} m, shape {shape.tolist()} cells of {a.cell_m} m "
          f"(x {lo[0]:.3f}..{lo[0] + shape[0] * a.cell_m:.3f}, y {lo[1]:.3f}..{lo[1] + shape[1] * a.cell_m:.3f})")
    for name, m in (("train (episodes 0-89)", ep < 90), ("held out (90-99)", ep >= 90)):
        print(f"  {name}: grasp rows {int(((stage == GRASP) & m).sum())}, of them 25..100 rows ahead {int(((stage == GRASP) & m & (rows >= 25)).sum())}, "
              f"release rows {int(((stage == RELEASE) & m).sum())}, grasp events {int(((rows == 0) & (stage == GRASP) & m).sum())}")


if __name__ == "__main__":
    main()
