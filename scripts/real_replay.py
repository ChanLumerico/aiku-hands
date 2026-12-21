#!/usr/bin/env python
"""Replay a recorded SIM trajectory on the REAL SO-101 follower — hardware check, NOT a real-world rollout.

⚠️ MOVES A REAL ARM when run with --live. Review before first use (CLAUDE.md §3.2). The real arm does not look at the
world: it copies the joint targets the policy produced in the simulator (sim/leisaac_act_rollout.py --traj_out). Use
it to check joint directions, speed, jitter and clearance on the real hardware; its outcome is not a real success.

Runs on the HANDS PC in the conda env `lerobot` (lerobot 0.6.1, scservo_sdk), with the follower's USB board plugged in:

    # 1) dry run (default): reads the arm, checks the trajectory, writes NOTHING to the motors, torque stays off
    python -B scripts/real_replay.py --traj runs/traj/t1/traj.jsonl --ep 1
    # 2) live, slow, short: a person at the arm, 12 V switch within reach
    python -B scripts/real_replay.py --traj runs/traj/t1/traj.jsonl --ep 1 --live --speed 0.25 --end_step 150

Safety layers (all on by default):
  * joint limits: every command is clipped to [--lo, --hi] (lerobot units; gripper 0..100); a trajectory that leaves
    them is refused unless --clip_traj.
  * timing: control runs at a fixed --ctrl_hz; the trajectory (one row per sim step, --sim_hz) is linearly
    interpolated at --speed x sim time, so a lower --speed really means slower joints.
  * rate limit: a joint moves at most --max_vel units/s toward its target (also during the approach).
  * exclusive port: the serial port is locked (TIOCEXCL) while the script runs, so no other program can open it and
    interleave packets with the replay.
  * start: torque is enabled with Goal_Position = present position (no jump), then the arm moves to the trajectory's
    first pose at --approach_speed units/s; you confirm (Enter) before the replay starts.
  * watchdog: stop if a bus read/write fails --max_comm_fail times in a row, if a tick overruns --tick_timeout_s, or if
    any joint lags its command by more than --max_track_err for --track_err_s (blocked / collision / stall).
  * stop keys: `q` or Ctrl-C -> freeze at the present position, then you choose: [h] go back slowly to the pose the arm
    started from and torque off, or [o] torque off now (the arm FALLS: support it). A 2nd Ctrl-C = torque off now.
  * on any exception: torque off (the arm falls). The 12 V switch is the hardware e-stop.
Only RAM registers are written (Goal_Position, Torque_Enable, Lock); nothing in EEPROM (calibration, gains) changes.
Logs every tick (flushed) to runs/real_replay/<timestamp>/ (ticks.jsonl, meta.json).
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import argparse
import fcntl
import json
import os
import select
import sys
import termios
import time
import tty
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
DEFAULT_CALIB = "~/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json"
KST = timezone(timedelta(hours=9))


class Stop(Exception):
    """Controlled stop (key, watchdog); the arm is frozen, not dropped."""


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", required=True, help="JSONL from sim/leisaac_act_rollout.py --traj_out")
    ap.add_argument("--ep", type=int, default=1, help="episode number inside the file")
    ap.add_argument("--field", choices=["action", "state"], default="action",
                    help="action = joint targets the policy sent (default); state = joint positions the sim reached")
    ap.add_argument("--start_step", type=int, default=1)
    ap.add_argument("--end_step", type=int, default=0, help="0 = to the end of the episode")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--calib", default=DEFAULT_CALIB)
    ap.add_argument("--sim_hz", type=float, default=60.0, help="sim steps per second in the trajectory (LeIsaac: 60)")
    ap.add_argument("--speed", type=float, default=0.25, help="replay speed vs the sim (0.25 = quarter speed)")
    ap.add_argument("--ctrl_hz", type=float, default=30.0, help="control ticks per second")
    ap.add_argument("--lo", type=float, nargs=6, default=[-95, -98, -98, -98, -98, 0])
    ap.add_argument("--hi", type=float, nargs=6, default=[95, 98, 98, 98, 98, 95])
    ap.add_argument("--clip_traj", action="store_true", help="clip a trajectory that leaves the limits instead of refusing")
    ap.add_argument("--max_vel", type=float, default=120.0, help="max units/s per joint (arm joints: 1 unit ~ 1 deg)")
    ap.add_argument("--approach_speed", type=float, default=15.0, help="units/s for the move to the first pose / home")
    ap.add_argument("--max_track_err", type=float, default=30.0, help="units; joint lag that counts as blocked")
    ap.add_argument("--track_err_s", type=float, default=0.5)
    ap.add_argument("--tick_timeout_s", type=float, default=0.25)
    ap.add_argument("--max_comm_fail", type=int, default=3)
    ap.add_argument("--live", action="store_true", help="really drive the motors (otherwise dry run)")
    ap.add_argument("--out_dir", default=None)
    return ap.parse_args()


def load_traj(a) -> np.ndarray:
    rows = []
    with open(os.path.expanduser(a.traj), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get(a.field) is None:  # e.g. state of the step on which the sim auto-reset
                continue
            if r["ep"] == a.ep and r["step"] >= a.start_step and (a.end_step <= 0 or r["step"] <= a.end_step):
                rows.append((r["step"], r[a.field]))
    if not rows:
        sys.exit(f"no steps for ep {a.ep} in {a.traj}")
    rows.sort()
    return np.asarray([v for _, v in rows], dtype=np.float64)


def resample(traj: np.ndarray, sim_hz: float, speed: float, ctrl_hz: float) -> np.ndarray:
    """Rows at sim steps -> rows at control ticks, sim time scaled by `speed`, linear interpolation."""
    n = len(traj)
    if n == 1:
        return traj.copy()
    t_end = (n - 1) / (sim_hz * speed)
    k = int(np.ceil(t_end * ctrl_hz)) + 1
    x = np.minimum(np.arange(k) / ctrl_hz * sim_hz * speed, n - 1)
    return np.stack([np.interp(x, np.arange(n), traj[:, j]) for j in range(traj.shape[1])], axis=1)


def check_traj(traj: np.ndarray, lo: np.ndarray, hi: np.ndarray, hz: float) -> dict:
    d = np.abs(np.diff(traj, axis=0)) if len(traj) > 1 else np.zeros((1, 6))
    out_lo, out_hi = (traj < lo).sum(0), (traj > hi).sum(0)
    rep = {"n_steps": len(traj), "duration_s": round(len(traj) / hz, 2),
           "min": traj.min(0).round(1).tolist(), "max": traj.max(0).round(1).tolist(),
           "max_delta_per_tick": d.max(0).round(2).tolist(), "p99_delta_per_tick": np.percentile(d, 99, axis=0).round(2).tolist(),
           "ticks_below_lo": out_lo.tolist(), "ticks_above_hi": out_hi.tolist()}
    return rep


class Keys:
    """Non-blocking single-key reader (q = stop). No-op when stdin is not a terminal."""

    def __init__(self):
        self.ok = sys.stdin.isatty()
        self.old = termios.tcgetattr(sys.stdin) if self.ok else None

    def __enter__(self):
        if self.ok:
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *exc):
        if self.ok:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old)

    def get(self) -> str | None:
        if self.ok and select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None

    def wait(self, allowed: str) -> str:
        while True:
            k = self.get()
            if k is not None and k.lower() in allowed:
                return k.lower()
            time.sleep(0.02)


class Arm:
    def __init__(self, port: str, calib_path: str, live: bool):
        from lerobot.motors import Motor, MotorCalibration, MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus

        cal = json.load(open(os.path.expanduser(calib_path)))
        motors = {n: Motor(cal[n]["id"], "sts3215",
                           MotorNormMode.RANGE_0_100 if n == "gripper" else MotorNormMode.RANGE_M100_100) for n in JOINTS}
        self.bus = FeetechMotorsBus(port, motors, calibration={n: MotorCalibration(**cal[n]) for n in JOINTS})
        self.bus.connect(handshake=False)
        try:  # nobody else may open the port while we run (root excepted)
            fcntl.ioctl(self.bus.port_handler.ser.fileno(), termios.TIOCEXCL)
        except Exception as e:  # noqa: BLE001
            self.bus.port_handler.closePort()
            raise RuntimeError(f"could not lock {port} for exclusive use: {e}") from e
        self.live, self.torque = live, False

    def read(self) -> np.ndarray:
        v = self.bus.sync_read("Present_Position")
        return np.asarray([v[n] for n in JOINTS], dtype=np.float64)

    def check_modes(self) -> None:
        for n in JOINTS:
            mode = self.bus.read("Operating_Mode", n, normalize=False)
            if mode != 0:
                raise RuntimeError(f"{n}: Operating_Mode={mode}, expected 0 (position). Not touching it.")
            if self.bus.read("Torque_Enable", n, normalize=False) != 0:
                raise RuntimeError(f"{n}: torque already enabled by someone else. Stop that program first.")

    def command(self, q: np.ndarray) -> None:
        if not self.live:
            raise RuntimeError("dry run must never write")  # belt and braces
        self.bus.sync_write("Goal_Position", {n: float(q[i]) for i, n in enumerate(JOINTS)})

    def torque_on_at_present(self) -> np.ndarray:
        q = self.read()
        self.command(q)  # goal = where it is -> enabling torque does not jump
        self.bus.enable_torque()
        self.torque = True
        return q

    def torque_off(self) -> None:
        if self.live and self.torque:
            try:
                self.bus.disable_torque(num_retry=3)
            finally:
                self.torque = False

    def close(self) -> None:
        try:
            self.torque_off()
        finally:
            self.bus.port_handler.closePort()


def main() -> int:
    a = parse_args()
    lo, hi = np.asarray(a.lo), np.asarray(a.hi)
    ctrl_hz = a.ctrl_hz
    dt = 1.0 / ctrl_hz
    max_step = a.max_vel / ctrl_hz
    traj = resample(load_traj(a), a.sim_hz, a.speed, ctrl_hz)
    rep = check_traj(traj, lo, hi, ctrl_hz)
    out_dir = Path(a.out_dir or f"runs/real_replay/{datetime.now(KST):%Y%m%d-%H%M%S}{'' if a.live else '_dry'}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[traj] ep {a.ep} field={a.field}: {rep['duration_s']} s at speed {a.speed}x "
          f"= {rep['n_steps']} ticks at {ctrl_hz:g} Hz")
    for k in ("min", "max", "max_delta_per_tick", "p99_delta_per_tick", "ticks_below_lo", "ticks_above_hi"):
        print(f"  {k:20s} {rep[k]}")
    n_out = sum(rep["ticks_below_lo"]) + sum(rep["ticks_above_hi"])
    if n_out and not a.clip_traj:
        print(f"[refuse] {n_out} trajectory values outside the limits; rerun with --clip_traj to clip them")
        return 2
    n_rate = int((np.abs(np.diff(np.vstack([traj[:1], traj]), axis=0)) > max_step).any(1).sum())
    print(f"[traj] ticks where the rate limit (--max_vel {a.max_vel} units/s) will bind: {n_rate}/{len(traj)}")

    arm = Arm(a.port, a.calib, a.live)
    log = open(out_dir / "ticks.jsonl", "a", encoding="utf-8")
    meta = {"args": vars(a), "traj_check": rep, "ctrl_hz": ctrl_hz, "max_step": max_step, "joints": JOINTS,
            "ts": datetime.now(KST).isoformat(timespec="seconds")}
    try:
        arm.check_modes()
        home = arm.read()
        meta["home"] = home.round(2).tolist()
        first = np.clip(traj[0], lo, hi)
        gap = first - home
        approach_s = float(np.abs(gap).max() / a.approach_speed)
        print(f"[arm] present = {home.round(1).tolist()} (torque off, position mode)")
        print(f"[arm] first   = {first.round(1).tolist()}")
        print(f"[arm] gap     = {gap.round(1).tolist()} -> approach {approach_s:.1f} s at {a.approach_speed} units/s")
        if not np.all((home >= lo - 5) & (home <= hi + 5)):
            print("[warn] the arm is outside the joint limits now; it will be pulled inside them during the approach")
        if not a.live:
            print(f"[dry] nothing was written to the motors. Log: {out_dir}")
            meta["mode"] = "dry"
            return 0

        meta["mode"] = "live"
        print("\n⚠️  LIVE: the arm will move. Person at the arm, 12 V switch within reach, table clear.")
        if input("Type 'yes' to enable torque and approach the first pose: ").strip() != "yes":
            print("aborted (no torque was enabled)")
            return 1
        with Keys() as keys:
            state = {"cmd": arm.torque_on_at_present(), "fails": 0, "lag_since": None}

            def tick(target: np.ndarray, phase: str, idx: int) -> None:
                t0 = time.perf_counter()
                if keys.get() in ("q", "Q"):
                    raise Stop("q pressed")
                tgt = np.clip(target, lo, hi)
                cmd = state["cmd"] + np.clip(tgt - state["cmd"], -max_step, max_step)
                try:
                    arm.command(cmd)
                    present = arm.read()
                    state["fails"] = 0
                except Exception as e:  # noqa: BLE001
                    state["fails"] += 1
                    if state["fails"] >= a.max_comm_fail:
                        raise RuntimeError(f"bus failed {state['fails']}x: {e}") from e
                    present = None
                state["cmd"] = cmd
                if present is not None:
                    lag = np.abs(present - cmd)
                    if (lag > a.max_track_err).any():
                        state["lag_since"] = state["lag_since"] or time.perf_counter()
                        if time.perf_counter() - state["lag_since"] > a.track_err_s:
                            raise Stop(f"joint lag {lag.round(1).tolist()} > {a.max_track_err} for {a.track_err_s} s")
                    else:
                        state["lag_since"] = None
                log.write(json.dumps({"t": round(time.time(), 3), "phase": phase, "idx": idx,
                                      "target": tgt.round(2).tolist(), "cmd": cmd.round(2).tolist(),
                                      "present": None if present is None else present.round(2).tolist()}) + "\n")
                log.flush()
                el = time.perf_counter() - t0
                if el > a.tick_timeout_s:
                    raise Stop(f"tick took {el:.3f} s > {a.tick_timeout_s}")
                time.sleep(max(0.0, dt - el))

            def move_to(goal: np.ndarray, phase: str) -> None:
                start = state["cmd"].copy()
                n = max(1, int(np.ceil(np.abs(goal - start).max() / a.approach_speed * ctrl_hz)))
                for k in range(1, n + 1):
                    tick(start + (goal - start) * k / n, phase, k)
                for k in range(int(ctrl_hz * 0.5)):  # settle
                    tick(goal, phase, n + k)

            def safe_end(reason: str) -> None:
                print(f"\n[stop] {reason}. Frozen at the present position.")
                try:
                    p = arm.read()
                    arm.command(p)
                    state["cmd"] = p
                except Exception as e:  # noqa: BLE001
                    print(f"[stop] could not freeze ({e}); torque off")
                    return
                print("  [h] go back slowly to the start pose, then torque off   [o] torque off NOW (arm falls)")
                if keys.wait("ho") == "h":
                    move_to(home, "home")

            try:
                move_to(first, "approach")
                print("[arm] at the first pose. Enter = start replay, q = stop")
                if keys.wait("\nq") == "q":
                    raise Stop("q before replay")
                for i, q in enumerate(traj):
                    tick(q, "replay", i)
                print("[arm] replay done; going back to the start pose")
                move_to(home, "home")
            except Stop as e:
                safe_end(str(e))
            except KeyboardInterrupt:
                try:
                    safe_end("Ctrl-C")
                except KeyboardInterrupt:
                    print("[stop] 2nd Ctrl-C: torque off now")
        return 0
    finally:
        try:
            arm.close()  # torque off (if it was on) + close port
        finally:
            (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
            log.close()
            print(f"[done] torque off. Log: {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
