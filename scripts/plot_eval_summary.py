#!/usr/bin/env python3
"""README figures, recomputed from committed JSONL (docs/05: aggregates are never stored).

    python3 scripts/plot_eval_summary.py        # -> figures/eval_summary.{png,pdf}, figures/e002_train_vs_heldout.{png,pdf}
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments"
OUT = REPO / "figures"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

# (label, experiment dir, condition) — protocol_v1 evaluations only (ADR-0004)
ROWS = [
    ("E001 70k · h100", "E001_act_orange_2cam_b8", "h100"),
    ("E001 70k · h10", "E001_act_orange_2cam_b8", "h10"),
    ("E001 70k · temporal ens.", "E001_act_orange_2cam_b8", "te001"),
    ("E001 70k · h25 · no warmup", "E001_act_orange_2cam_b8", "h25_nowarm"),
    ("E001 70k · h25", "E001_act_orange_2cam_b8", "h25"),
    ("E001 70k · h25 · median start", "E001_act_orange_2cam_b8", "h25_restmed"),
    ("E002 40k (baseline)", "E002_act_orange_2cam_b8_val10", "e002_40k"),
    ("E002 100k", "E002_act_orange_2cam_b8_val10", "e002_100k"),
    ("E003 40k (chunk 50)", "E003_act_orange_2cam_b8_c50", "e003_40k"),
]


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def summary():
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=150)
    style(ax)
    ys = list(range(len(ROWS)))[::-1]
    for y, (lab, exp, cond) in zip(ys, ROWS):
        recs = [json.loads(x) for x in (EXP / exp / "metrics" / "rollouts_sim.jsonl").read_text().splitlines() if x.strip()]
        recs = [r for r in recs if r["condition"] == cond and r.get("success_def") == "protocol_v1"]
        n, k = len(recs), sum(r["success"] for r in recs)
        lo, hi = wilson(k, n)
        ax.plot([lo, hi], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(k / n, y, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(1.02, y, f"{k}/{n}", va="center", ha="left", color=INK, fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in ROWS], fontsize=9)
    ax.axhline(2.5, color=GRID, linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("success rate (protocol_v1) · Wilson 95% CI", color=INK2, fontsize=9)
    ax.set_title("Sim success under eval protocol v1 (LeIsaac PickOrange, 30 s)", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"eval_summary.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def curve():
    m = EXP / "E002_act_orange_2cam_b8_val10" / "metrics"
    tr = [json.loads(x) for x in (m / "train.jsonl").read_text().splitlines() if x.strip()]
    ev = [json.loads(x) for x in (m / "offline_eval.jsonl").read_text().splitlines() if x.strip()]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    xs = [r["step"] / 1000 for r in tr if r.get("l1_loss") is not None]
    ys = [r["l1_loss"] for r in tr if r.get("l1_loss") is not None]
    ax.plot(xs, ys, color=BLUE, linewidth=2, label="train L1 (90 ep)")
    ex = [e["step"] / 1000 for e in ev]
    ey = [e["eval_loss"] for e in ev]
    ax.plot(ex, ey, color=ORANGE, linewidth=2, marker="o", markersize=5, markeredgecolor="white", label="held-out L1 (10 ep, z=0)")
    ax.text(xs[-1], ys[-1] - 0.03, f"{ys[-1]:.3f}", color=INK, fontsize=9, ha="right")
    ax.text(ex[-1], ey[-1] + 0.02, f"{ey[-1]:.3f}", color=INK, fontsize=9, ha="right")
    ax.set_xlabel("training step (k)", color=INK2, fontsize=9)
    ax.set_ylabel("L1 (normalized actions)", color=INK2, fontsize=9)
    ax.set_ylim(0, max(0.6, max(ys[5:]) + 0.05))
    ax.set_title("E002: train L1 keeps falling, held-out L1 is flat from 5k", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"e002_train_vs_heldout.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    summary()
    curve()
    print("wrote", sorted(p.name for p in OUT.glob("e*_*.*")))
