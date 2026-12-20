#!/usr/bin/env python
"""Teacher "8-2" policy server for distillation data (sim/gen.py): two ACT checkpoints + the takeover rules.

8-2 (Notion "3. 문제2", 267/300) = `sim/act_policy_server.py --ckpt <main> --takeover_ckpt <other> --place_free off`:
  main   the everyday policy (4-1: corrective segments, dropout 0), runs/rp/rp_r2clean_d0_t<seed>
  other  the policy that takes over after a stall (exp 7, dropout kept), runs/rp/rp_a2s_t<seed>
  rules  src/aiku_hands/inference/takeover.py: Stall (open / folded / idle = the "wide" alarm), hand back after a
         carried release, HeldStill release. Exactly the code `act_policy_server.py --takeover_ckpt` runs.

This server answers the same bridge protocol (sim/act_bridge.py) with the same chunks. The only addition: every `infer`
reply also carries `teacher`, the rule state m_t after that query (which model answered, switch / release events,
stall and hold timers), read from the rule objects without changing them. `hello` adds `info["teacher"]`
(checkpoint fingerprints, rule constants). Clients that ignore the extra keys (sim/leisaac_act_rollout.py) see
exactly what act_policy_server.py would answer.

    python sim/teacher_8_2.py --main_ckpt <.../pretrained_model> --other_ckpt <.../pretrained_model> --device cuda
    python sim/teacher_8_2.py --mock      # no lerobot / checkpoints: scripted fake policies (tests/mock_sim)
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent
REPO = SIM.parent
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(REPO / "src"))
from act_bridge import DEFAULT_PORT, PROTOCOL_VERSION, listen, pack, unpack  # noqa: E402
from aiku_hands.inference import takeover as T  # noqa: E402

M_T_VERSION = 1
TEACHER = "8-2"


# ----------------------------------------------------------------------------- fingerprints
def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                return h.hexdigest()
            h.update(b)


def ckpt_fingerprint(ckpt: Path) -> dict:
    """sha256 of the files that define a lerobot checkpoint (weights, config, processors)."""
    out = {"path": str(ckpt)}
    for p in sorted(ckpt.glob("*")):
        if p.is_file() and (p.suffix in (".safetensors", ".json")):
            out[p.name] = sha256_file(p)
    return out


def rule_params(tk: T.Takeover) -> dict:
    return {
        "H": T.H, "OPEN": T.OPEN, "CLOSED": T.CLOSED, "HOLD": T.HOLD, "STILL_M": T.STILL_M, "MOVE_M": T.MOVE_M,
        "OPEN_TO": T.OPEN_TO, "OPEN_PER_ROW": T.OPEN_PER_ROW,
        "stall_last_row": tk.director.stall.last_row, "held_last_row": tk.held.last_row, "place": "off",
        "takeover_py_sha256": sha256_file(Path(T.__file__)),
        "so101_fk_sha256": sha256_file(Path(T.__file__).with_name("so101_fk.json")),
    }


# ----------------------------------------------------------------------------- m_t
def still_run(tips: list, radius: float = T.STILL_M) -> int:
    """Largest n such that the last n grasp points lie within `radius` of the last one: the quantity that
    Stall (n = 17 'open', 11 'idle') and HeldStill (n = 17) compare against."""
    if not tips:
        return 0
    p = np.asarray(tips, dtype=float)
    d = np.linalg.norm(p - p[-1], axis=1)[::-1]
    far = np.flatnonzero(d > radius)
    return int(far[0]) if len(far) else len(d)


def _f(x, nd: int = 4):
    return None if x is None else round(float(x), nd)


class Probe:
    """Wraps a Takeover and reports its rule state after every query, without changing what it answers.

    The two calls whose results Takeover.infer only logs (director.step -> switch event, held.update -> release)
    are wrapped on the instance: same arguments, same return value, the value is kept for the report. Everything
    else is read from the rule objects' attributes after the query."""

    def __init__(self, tk: T.Takeover) -> None:
        self.tk = tk
        self._event, self._fired, self._held_before = None, None, None
        step, update = tk.director.step, tk.held.update

        def director_step(state, executed):
            self._event = step(state, executed)
            return self._event

        def held_update(state, last_grip):
            h = tk.held  # HeldStill clears its history when it fires: keep the run length it fired on
            self._held_before = still_run(h.tips + [h.kin.tip(state)[0]])
            self._fired = update(state, last_grip)
            return self._fired

        tk.director.step = director_step
        tk.held.update = held_update

    @property
    def info(self) -> dict:
        return self.tk.info

    def reset(self) -> None:
        self.tk.reset()

    def infer(self, state: np.ndarray, images: dict) -> tuple[np.ndarray, dict]:
        self._event, self._fired, self._held_before = None, None, None
        chunk = self.tk.infer(state, images)
        return chunk, self.snapshot()

    def snapshot(self) -> dict:
        d, s, h = self.tk.director, self.tk.director.stall, self.tk.held
        ev = self._event or {}
        i = len(s.states) - 1  # index of the last query in the stall history (-1: empty)
        row = T.H * i - 1
        return {
            "v": M_T_VERSION,
            "q": d.q - 1,  # this query (Director.step counts it)
            "model": "other" if d.other else "main",  # who answered this query
            "event": ev.get("to"),  # "other" | "main" | None
            "why": ev.get("why"),  # open | folded | idle (switch to other)
            "move_m": ev.get("move_m"),  # carried distance that ended the takeover (switch to main)
            "release": bool(self._fired),  # HeldStill fired: gripper column of this chunk opened
            "stall": {  # history of the main policy (not updated while `other` answers)
                "i": i, "row0": s.row0, "still_n": still_run(s.tips),
                "rows_since_close": None if i < 0 else int(row - s.last_close),
                "q_since_held": None if i < 0 else int(i - s.last_held),
                "res": _f(s.res[-1]) if s.res else None,
                "res_med3": _f(np.median(s.res[-3:])) if s.res else None,
                "armed": bool(s.armed), "seen_out": bool(s.seen_out),
                "folded": bool(T.folded(s.states[-1])) if s.states else None,
                "tip": [_f(v) for v in s.tips[-1]] if s.tips else None,
            },
            "held": {
                "q": int(h.q), "n": len(h.tips),
                "still_n": int(self._held_before) if self._held_before is not None else still_run(h.tips),
                "res_med3": _f(np.median(h.res[-3:])) if h.res else None,
            },
            "dir": {  # takeover progress while `other` answers
                "carrying": bool(d.other and getattr(d, "at", None) is not None),
                "returning": bool(d.other and getattr(d, "released", None) is not None),
            },
        }


# ----------------------------------------------------------------------------- build
def build(a) -> Probe:
    if a.mock:
        sys.path.insert(0, str(REPO / "tests" / "mock_sim"))
        from mock_teacher_policies import FakePolicy  # noqa: E402

        main_srv, other_srv = FakePolicy("main"), FakePolicy("other")
        fp = {"main": {"path": "mock://main"}, "other": {"path": "mock://other"}}
        versions = {"lerobot": "mock", "torch": None, "device_name": "cpu"}
    else:
        from act_policy_server import ActServer, pick_device  # noqa: E402

        dev = pick_device(a.device)
        main_ckpt, other_ckpt = a.main_ckpt.expanduser(), a.other_ckpt.expanduser()
        if a.ema:
            main_ckpt = main_ckpt.with_name(main_ckpt.name + "_ema")
        fp = {"main": ckpt_fingerprint(main_ckpt), "other": ckpt_fingerprint(other_ckpt)}
        main_srv, other_srv = ActServer(main_ckpt, dev), ActServer(other_ckpt, dev)
        import torch

        versions = {"lerobot": main_srv.info.get("lerobot"), "torch": torch.__version__,
                    "device_name": torch.cuda.get_device_name(0) if dev == "cuda" else dev}
    probe = Probe(T.Takeover(main_srv, other_srv, "off"))
    probe.tk.info = probe.tk.info | {"teacher": {
        "name": TEACHER, "m_t_version": M_T_VERSION, "main": fp["main"], "other": fp["other"], "ema": bool(a.ema),
        "rules": rule_params(probe.tk), "python": platform.python_version(), **versions, "mock": bool(a.mock)}}
    return probe


def serve(srv: Probe, host: str, port: int) -> None:
    with listen(host, port) as lst:
        logging.info("listening on %s:%d", host, port)
        while True:
            conn = lst.accept()
            logging.info("client connected: %s", lst.last_accepted)
            n, t_sum = 0, 0.0
            try:
                while True:
                    msg = conn.recv()
                    cmd = msg.get("cmd")
                    try:
                        if cmd == "hello":
                            conn.send(srv.info)
                        elif cmd == "reset":
                            srv.reset()
                            conn.send({"ok": True})
                        elif cmd == "infer":
                            t0 = time.perf_counter()
                            act, mt = srv.infer(unpack(msg["state"]), {k: unpack(v) for k, v in msg["images"].items()})
                            dt = (time.perf_counter() - t0) * 1000
                            n, t_sum = n + 1, t_sum + dt
                            conn.send({"actions": pack(np.asarray(act).astype(np.float32)), "infer_ms": dt, "teacher": mt})
                        elif cmd == "bye":
                            break
                        else:
                            conn.send({"error": f"unknown cmd {cmd!r} (the teacher answers chunks only)"})
                    except Exception as e:  # report to client, keep serving
                        logging.exception("request failed")
                        conn.send({"error": f"{type(e).__name__}: {e}"})
            except (EOFError, ConnectionResetError):
                pass
            finally:
                conn.close()
                logging.info("client disconnected (%d inferences, mean %.1f ms)", n, t_sum / max(n, 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main_ckpt", type=Path, help="everyday policy, .../checkpoints/<step>/pretrained_model")
    ap.add_argument("--other_ckpt", type=Path, help="policy that takes over after a stall")
    ap.add_argument("--ema", action="store_true", help="main: serve pretrained_model_ema (not 8-2; 8-2 has no EMA)")
    ap.add_argument("--device", default="auto", help="cuda | mps | cpu | auto")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--mock", action="store_true", help="scripted fake policies instead of checkpoints (pipeline test)")
    a = ap.parse_args()
    if not a.mock and (a.main_ckpt is None or a.other_ckpt is None):
        ap.error("--main_ckpt and --other_ckpt are required (or --mock)")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    srv = build(a)
    logging.info("loaded %s", json.dumps(srv.info, default=str))
    assert srv.info.get("protocol") == PROTOCOL_VERSION
    serve(srv, a.host, a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
