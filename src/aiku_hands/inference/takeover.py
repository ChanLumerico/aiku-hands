"""A second policy that takes over when the arm has stalled, and two rules for letting go of an orange.

`Takeover(main, other)` wraps two policy servers (sim/act_policy_server.py `ActServer`) and answers like one. It sees
only what a policy server sees: the images and joints sent with each query and the commands returned so far (the sim
executes the first 25 rows of each answer, protocol h25). One model inference per query, no ground truth.

  main -> other  the arm has stalled (`Stall`), up to row 1,500 of the episode. `other` already answers this query.
  other -> main  the commands `other` had executed closed the gripper and opened it again at least MOVE_M away (it
                 carried something and let go), and one more query has passed. The stall history starts over.
  release        an orange has been held in one place for 17 queries (`HeldStill`): the gripper column of the answer
                 opens, at the median speed and width of the releases in the demonstrations. The arm stays the model's.
  place          optional, see place_free.py.

Joints are in lerobot units: [pan, lift, elbow, wrist_flex, wrist_roll] in -100..100, gripper in 0..100.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

H = 25  # rows the sim executes per query
OPEN, CLOSED = 38.0, 20.0  # gripper commands
HOLD = 8.0  # observed gripper minus its last command: above this, something keeps the jaw from closing
STILL_M = 0.05  # "in one place": grasp points within this distance
MOVE_M = 0.08  # 97 % of the closes that ended in the plate moved this far, 11 % of the closes that lifted nothing
OPEN_TO, OPEN_PER_ROW = 55.7, 5.3  # median release of the demonstrations


class Kinematics:
    """grasp point (world, m) of joint rows, from so101_fk.json"""

    def __init__(self) -> None:
        fk = json.loads(Path(__file__).with_name("so101_fk.json").read_text(encoding="utf-8"))
        self.usd, self.mot = np.array(fk["usd_limits_deg"])[:5], np.array(fk["motor_limits"])[:5]
        self.root, self.c_local, self.chain = np.array(fk["root"]), np.array(fk["c_local"]), fk["chain"]

    def tip(self, units: np.ndarray) -> np.ndarray:
        units = np.atleast_2d(np.asarray(units, dtype=float))[:, :5]
        share = (units - self.mot[:, 0]) / (self.mot[:, 1] - self.mot[:, 0])
        q = np.radians(share * (self.usd[:, 1] - self.usd[:, 0]) + self.usd[:, 0])
        out = []
        for row in q:
            T = self.root.copy()
            for j, link in enumerate(self.chain):
                a = link["sign"] * row[j]
                R = np.eye(4)
                i0, i1 = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[link["axis"]]
                R[i0, i0], R[i0, i1], R[i1, i0], R[i1, i1] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
                T = T @ np.array(link["X0"]) @ R @ np.array(link["X1_inv"])
            out.append(T[:3, 3] + T[:3, :3] @ self.c_local)
        return np.array(out)


def folded(state: np.ndarray) -> bool:
    return bool(state[1] < -85 and state[2] > 85)


class Stall:
    """Fed once per query. Returns the name of the rule that says the arm has stalled, or None.

    open    grasp point in one place for 17 queries, gripper open, no close command for 400 rows, arm not folded
    folded  arm folded at four queries in a row, after it has been unfolded at least once
    idle    grasp point in one place for 11 queries and nothing held for 20, whatever the gripper commands were
    """

    def __init__(self, kin: Kinematics, last_row: int = 1500) -> None:
        self.kin, self.last_row = kin, last_row
        self.reset()

    def reset(self, row0: int = 0) -> None:
        """row0: episode row at which this history starts (`last_row` counts from the start of the episode)"""
        self.states, self.tips, self.res, self.cmd = [], [], [], []  # per query: joints, grasp point, gripper residual; per row: gripper command
        self.armed, self.last_close, self.seen_out, self.last_held, self.row0 = False, -10**6, False, 0, row0

    def update(self, state: np.ndarray, executed_grip: np.ndarray | None) -> str | None:
        """executed_grip: the gripper commands executed since the previous query (None at the first query of a history)"""
        state = np.asarray(state, dtype=float)
        i = len(self.states)
        self.states.append(state)
        self.tips.append(self.kin.tip(state)[0])
        for g in [] if executed_grip is None else np.asarray(executed_grip, dtype=float):
            j = len(self.cmd)
            self.cmd.append(float(g))
            if j == 0:
                continue
            if g >= OPEN:
                self.armed = True
            if self.armed and g <= CLOSED:
                self.last_close, self.armed = j, False
        self.res.append(float(state[5] - self.cmd[-1]) if self.cmd else 0.0)
        if min(self.res[-2:]) > HOLD and i:
            self.last_held = i
        self.seen_out = self.seen_out or not folded(state)
        row = H * i - 1  # the last executed row of this history
        if self.row0 + row >= self.last_row or i == 0:
            return None
        if folded(state):
            return "folded" if self.seen_out and i >= 3 and all(folded(s) for s in self.states[-4:]) else None
        p = np.array(self.tips)
        still = lambda n: np.linalg.norm(p[-n:] - p[-1], axis=1).max() <= STILL_M  # noqa: E731
        if (i >= 17 and self.last_close <= row - 400 and min(s[5] for s in self.states[-3:]) >= OPEN
                and min(self.cmd[-2 * H:]) >= OPEN and still(17)):
            return "open"
        if i - self.last_held >= 20 and np.median(self.res[-3:]) <= HOLD and still(11):
            return "idle"
        return None


class HeldStill:
    """Fires when something has been held in one place for 17 queries. The history then starts over."""

    def __init__(self, kin: Kinematics, last_row: int = 1700) -> None:
        self.kin, self.last_row = kin, last_row
        self.reset()

    def reset(self) -> None:
        self.q, self.tips, self.res = 0, [], []

    def update(self, state: np.ndarray, last_grip: float | None) -> bool:
        """last_grip: the last gripper command before this query (None at the first)"""
        self.tips.append(self.kin.tip(state)[0])
        self.res.append(0.0 if last_grip is None else float(state[5] - last_grip))
        row, self.q = H * self.q - 1, self.q + 1
        p = np.array(self.tips[-17:])
        fire = bool(len(self.tips) > 17 and row < self.last_row and not folded(state)
                    and np.linalg.norm(p - p[-1], axis=1).max() <= STILL_M and np.median(self.res[-3:]) > HOLD)
        if fire:
            self.tips, self.res = [], []
        return fire


class Director:
    """Which of the two policies answers the next query."""

    def __init__(self, kin: Kinematics) -> None:
        self.kin, self.stall = kin, Stall(kin)
        self.reset()

    def reset(self) -> None:
        self.stall.reset()
        self.q, self.other, self.fresh = 0, False, True

    def step(self, state: np.ndarray, executed: np.ndarray | None) -> dict | None:
        """executed: the (25, 6) commands since the previous query, None at the first. Sets `other`; returns the change, if any."""
        event = None
        if self.other:
            self._follow(executed)
            if self.released is not None and self.q > self.released:
                self.other, self.fresh = False, True
                self.stall.reset(row0=H * self.q)
                event = dict(q=self.q, to="main", move_m=round(self.move, 3))
        if not self.other:  # right after a hand-back this is the first query of a new history and cannot fire
            why = self.stall.update(state, None if self.fresh else executed[:, 5])
            self.fresh = False
            if why:
                self.other, self.armed, self.at, self.released = True, bool(executed[-1, 5] >= OPEN), None, None
                event = dict(q=self.q, to="other", why=why)
        self.q += 1
        return event

    def _follow(self, rows: np.ndarray) -> None:
        for row in rows:
            if self.at is None:
                if row[5] >= OPEN:
                    self.armed = True
                elif self.armed and row[5] <= CLOSED:
                    self.at, self.armed = self.kin.tip(row)[0], False
            elif row[5] >= OPEN:
                move = float(np.linalg.norm((self.kin.tip(row)[0] - self.at)[:2]))
                self.at, self.armed = None, True
                if move >= MOVE_M and self.released is None:
                    self.released, self.move = self.q, move


class Takeover:
    """Two policy servers that answer as one (`info`, `reset`, `infer`). place: "off" | "on" | "strict" (place_free.py)"""

    def __init__(self, main, other, place: str = "off") -> None:
        if main.info["mode"] != "chunk" or other.info["mode"] != "chunk":
            raise ValueError("the takeover answers chunks only (no temporal ensembling)")
        if main.info["chunk_size"] != other.info["chunk_size"] or main.image_keys != other.image_keys:
            raise ValueError("the two policies differ in chunk size or cameras")
        kin = Kinematics()
        self.main, self.other, self.director, self.held, self.place = main, other, Director(kin), HeldStill(kin), None
        if place != "off":
            from aiku_hands.inference.place_free import PlaceFree

            self.place = PlaceFree(kin, strict=place == "strict")
        self.info = main.info | {"takeover": {"ckpt": other.info["ckpt"], "place": place}}
        self.last = None

    def reset(self) -> None:
        for part in (self.main, self.other, self.director, self.held, self.place):
            if part is not None:
                part.reset()
        self.last = None

    def infer(self, state: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        joints = np.asarray(state, dtype=np.float64).reshape(-1)
        event = self.director.step(joints, self.last)
        if event is not None:
            logging.info("takeover %s", event)
        chunk = (self.other if self.director.other else self.main).infer(state, images)
        last = None if self.last is None else self.last[-1]
        if self.held.update(joints, None if last is None else float(last[5])):
            logging.info("release at query %d", self.held.q - 1)
            chunk = np.array(chunk)
            chunk[:, 5] = np.minimum(last[5] + OPEN_PER_ROW * np.arange(1, len(chunk) + 1), OPEN_TO)
        if self.place is not None:
            self.place.see(joints, images["front"])
            sent, event = self.place.act(chunk, joints, last)
            chunk = np.asarray(sent, dtype=chunk.dtype)
            if event is not None:
                logging.info("place %s", event)
        self.last = np.asarray(chunk[:H], dtype=np.float64)
        return chunk
