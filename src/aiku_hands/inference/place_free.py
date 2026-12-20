"""Put a held orange down on a free spot inside the plate, from what the policy sees (no ground truth at run time).

The front image, the observed joints and the commands sent so far. Every query
  see()  finds the plate (white / blue) and the oranges by colour in the front image while the hand is away from the plate, aligns
         the image to a reference image by the table's wood grain (the front camera is moved a little in every episode) and turns
         pixels into table positions with one fixed map (place_map.npz). The last good view is remembered.
  act()  if something is held and the answer opens the gripper within the rows executed now (25), looks at the planned opening
         point. It is left alone when it is inside (<= KEEP_R from the plate centre) and >= KEEP_GAP from every orange in the
         plate. Otherwise the answer is replaced by: up, over the nearest free spot, down, open, up (wrist roll kept),
         and the policy continues afterwards.
Distances in cm, joints in lerobot units, 60 rows per second.

SIMULATOR ONLY as it is: place_map.npz (pixel -> table, and the reference image's key points) was fitted once on recorded simulator
images with the simulator's positions. A real camera needs its own calibration (pixel -> table, with the robot base in the same
frame), and the colour limits, the reference image, the plate height and the orange size must be measured again.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from aiku_hands.inference.takeover import H, HOLD, OPEN_PER_ROW, OPEN_TO

PLATE_Z = 92.0                 # height of the plate's origin on the table (world, cm)
NEAR = 18.0                    # only openings this close to the plate centre are placements
AWAY = 13.0                    # the hand must be this far from the plate centre for a view to count
KEEP_R, KEEP_GAP = 7.0, 4.0    # a planned opening inside these is left alone: in 1,200 episodes 10 of 2,331 such releases left the plate, 77 of 1,007 others
FAR_R, LOW_Z, WEAK = 11.0, 97.0, 15.0  # strict: an opening farther out than this, with the hand this low or the orange held this loosely, is a new try at an orange beside the plate, not a placement (13 of 15 and 6 of 10 empty trips, 0 of 333 and 2 of 315 good ones)
FREE_R, FREE_GAP = 5.0, 5.5    # a chosen spot: this close to the centre, this far from the other oranges
Z_OVER, Z_DOWN = 10.0, 6.0     # grasp point above PLATE_Z: while crossing the plate / when opening
V_MOVE, V_DOWN = 0.33, 0.25    # cm per row (20 and 15 cm/s; the policy carries at 10-30)
LIMIT = 97.0                   # joint range used (lerobot units, of +-100)
SETTLE = 5                     # rows the arm gets to catch up before the gripper opens

K3, K9, K15 = (np.ones((n, n), np.uint8) for n in (3, 9, 15))


def masks(im: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BGR image -> orange, plate, robot (yellow) masks"""
    hsv = cv2.cvtColor(cv2.medianBlur(im, 5), cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(int) for i in range(3))
    orange = cv2.morphologyEx(((h < 17) & (s > 185) & (v > 70)).astype(np.uint8), cv2.MORPH_CLOSE, K9)
    plate = (((s < 60) & (v > 100)) | ((h > 90) & (h < 135) & (s > 50))).astype(np.uint8)
    plate[:110] = 0
    plate = cv2.morphologyEx(cv2.morphologyEx(plate, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K15)
    return orange, plate, ((h >= 18) & (h < 36) & (s > 130)).astype(np.uint8)


def grain(im: np.ndarray):
    """ORB key points of the table only"""
    cover = cv2.dilate(np.clip(sum(masks(im)), 0, 1), np.ones((31, 31), np.uint8))
    m = 255 * (1 - cover)
    m[:40] = 0
    return cv2.ORB_create(3000, fastThreshold=5).detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), m)


def blobs(im: np.ndarray):
    """pixel centres of the plate (None if not found) and of the oranges"""
    orange, plate, _ = masks(im)
    n, lab, st, _ = cv2.connectedComponentsWithStats(plate)
    if n < 2 or st[1:, 4].max() < 4000:
        return None, []
    part = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
    edge = np.concatenate(cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
    hull = cv2.convexHull(edge)
    if len(hull) < 5:  # no ellipse: whatever it is, not the plate
        return None, []
    centre, out = cv2.fitEllipse(hull)[0], []
    n, lab, st, ce = cv2.connectedComponentsWithStats(orange)
    for i in range(1, n):
        if st[i, 4] < 250:
            continue
        k = max(1, round(st[i, 4] / 1500))  # touching oranges make one blob
        if k == 1:
            out.append(ce[i])
        else:
            pts = np.float32(np.argwhere(lab == i)[:, ::-1])
            cv2.setRNGSeed(0)
            out += list(cv2.kmeans(pts, k, None, (3, 20, .1), 3, cv2.KMEANS_PP_CENTERS)[2])
    return centre, out


def apply(m: np.ndarray, px) -> np.ndarray:
    px = np.float64(px).reshape(1, -1, 2)
    return cv2.perspectiveTransform(px, m)[0] if px.shape[1] else np.zeros((0, 2))


class View:
    """front image -> plate centre and oranges inside the plate (world xy, cm)"""

    def __init__(self, path: Path):
        z = np.load(path)
        self.pts, self.desc, self.plate_map, self.orange_map = z["pts"], z["desc"], z["plate_map"], z["orange_map"]

    def __call__(self, rgb: np.ndarray):
        im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        centre, oranges = blobs(im)
        kp, desc = grain(im)
        if centre is None or desc is None:
            return None
        pairs = [p for p in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc, self.desc, k=2) if len(p) == 2]
        good = [a for a, b in pairs if a.distance < .75 * b.distance]
        if len(good) < 20:
            return None
        m, ok = cv2.findHomography(np.float32([kp[g.queryIdx].pt for g in good]), np.float32([self.pts[g.trainIdx] for g in good]), cv2.RANSAC, 2.0)
        if m is None or ok.sum() < 15:
            return None
        plate = apply(self.plate_map, apply(m, centre))[0]
        xy = apply(self.orange_map, apply(m, oranges))
        return plate, xy[np.linalg.norm(xy - plate, axis=1) < 11]


def spot(plan: np.ndarray, plate: np.ndarray, oranges: np.ndarray) -> np.ndarray:
    """the free spot nearest to the planned point; if there is none, the one with the widest gap"""
    g = np.arange(-FREE_R, FREE_R + .01, .5)
    a = plate + np.array([(x, y) for x in g for y in g if x * x + y * y <= FREE_R ** 2])
    gap = np.linalg.norm(a[:, None] - oranges[None], axis=2).min(1) if len(oranges) else np.full(len(a), 99.)
    ok = gap >= FREE_GAP
    return a[ok][np.argmin(np.linalg.norm(a[ok] - plan, axis=1))] if ok.any() else a[int(np.argmax(gap))]


class Arm:
    """grasp point of a joint row, and the joint row nearest to a given one that puts it somewhere else (the roll is kept)"""

    def __init__(self, kin):
        self.kin = kin

    def pose(self, row: np.ndarray) -> np.ndarray:
        """x, y, z of the grasp point in cm"""
        return 100 * self.kin.tip(row)[0]

    def solve(self, row: np.ndarray, goal: np.ndarray) -> np.ndarray | None:
        """joint row with the grasp point at goal (cm), by least joint motion from `row`; None if it cannot be reached"""
        q = np.array(row[:5], float)
        for _ in range(60):
            p = self.pose(q)
            e = goal - p
            if np.linalg.norm(e) < .05:
                return q
            J = np.array([(self.pose(q + .5 * np.eye(5)[j]) - p) / .5 for j in range(4)]).T
            q[:4] = np.clip(q[:4] + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e), -8, 8), -LIMIT, LIMIT)
        return None


class PlaceFree:
    def __init__(self, kin, strict: bool = False):
        self.arm, self.view, self.strict = Arm(kin), View(Path(__file__).with_name("place_map.npz")), strict
        self.reset()

    def reset(self) -> None:
        self.q, self.seen, self.seen_q, self.todo = 0, None, None, np.zeros((0, 6))

    def see(self, state: np.ndarray, front: np.ndarray) -> None:
        v = self.view(front)
        if v is not None and np.linalg.norm(self.arm.pose(state)[:2] - v[0]) > AWAY:
            self.seen, self.seen_q = v, self.q

    def act(self, chunk: np.ndarray, state: np.ndarray, last: np.ndarray | None) -> tuple[np.ndarray, dict | None]:
        """chunk: the answer about to be returned. last: the last row commanded before this query. Returns the answer to send
        and, when a placement was looked at, a record of it."""
        event, self.q = None, self.q + 1
        if not len(self.todo):
            event = self._plan(np.asarray(chunk, float), np.asarray(state, float), last)
        if not len(self.todo):
            return chunk, event
        now, self.todo = self.todo[:H], self.todo[H:]
        out = np.array(chunk)
        out[:H], out[H:] = now, now[-1]  # only the first H rows are executed
        return out, event

    def _plan(self, chunk: np.ndarray, state: np.ndarray, last: np.ndarray | None) -> dict | None:
        if last is None or self.seen is None or state[5] - last[5] <= HOLD:
            return None
        opens = np.flatnonzero(chunk[:H, 5] > state[5] - HOLD)  # the command no longer squeezes what is held
        if not len(opens):
            return None
        j, (plate, oranges) = int(opens[0]), self.seen
        plan = self.arm.pose(chunk[j])
        dist = float(np.linalg.norm(plan[:2] - plate))
        if dist > NEAR:
            return None
        gap = float(np.linalg.norm(oranges - plan[:2], axis=1).min()) if len(oranges) else 99.
        ev = dict(q=self.q - 1, j=j, plan=plan[:3].round(1).tolist(), plate=plate.round(1).tolist(), oranges=oranges.round(1).tolist(),
                  seen_q=self.seen_q, dist=round(dist, 1), gap=round(gap, 1), done=False)
        if dist <= KEEP_R and gap >= KEEP_GAP:
            return ev | dict(why="kept")
        if self.strict and dist > FAR_R and (self.arm.pose(state)[2] < LOW_Z or state[5] - last[5] < WEAK):
            return ev | dict(why="not a placement")
        goal = spot(plan[:2], plate, oranges)
        start, here = np.array(last[:5], float), self.arm.pose(last)
        over = PLATE_Z + Z_OVER
        rows = [self.arm.solve(start, np.r_[here[:2], max(here[2], over)])]  # straight up first, so that nothing is pushed
        rows += [None if rows[0] is None else self.arm.solve(np.r_[chunk[j, :5]], np.r_[goal, z]) for z in (over, PLATE_Z + Z_DOWN)]
        if any(r is None for r in rows):
            return ev | dict(why="out of reach", goal=goal.round(1).tolist())
        up, above, down = rows
        path, q = [], start
        for r, v in ((up, V_DOWN), (above, V_MOVE), (down, V_DOWN)):
            n = int(np.ceil(np.linalg.norm(self.arm.pose(r)[:3] - self.arm.pose(q)[:3]) / v))
            path += [q + (r - q) * (i + 1) / n for i in range(n)]
            q = r
        path += [down] * SETTLE
        grip = [float(last[5])] * len(path)
        n = int(np.ceil((OPEN_TO - last[5]) / OPEN_PER_ROW))
        path, grip = path + [down] * n, grip + [min(last[5] + OPEN_PER_ROW * (i + 1), OPEN_TO) for i in range(n)]
        n = 16 + (-(len(path) + 16)) % H  # up again; filled up to whole answers
        path += [down + (above - down) * min(1., (i + 1) / 16) for i in range(n)]
        grip += [OPEN_TO] * n
        self.todo = np.c_[np.array(path), grip]
        return ev | dict(why="moved", done=True, goal=goal.round(1).tolist(), rows=len(path))
