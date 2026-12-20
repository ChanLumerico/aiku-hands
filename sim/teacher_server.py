#!/usr/bin/env python
"""Teacher policy server for distillation data (sim/gen.py): two ACT checkpoints + the takeover rules (+ place_free).

Exactly the policy `sim/act_policy_server.py --ckpt <main> --takeover_ckpt <other> --place_free <mode>` runs:
  main   the everyday policy
  other  the policy that takes over after a stall (exp 7, dropout kept), runs/rp/rp_a2s_t<seed>
  rules  src/aiku_hands/inference/takeover.py: Stall (open / folded / idle = the "wide" alarm), hand back after a
         carried release, HeldStill release; place_free.py with --place_free on|strict (simulator only).
Teachers used so far (Notion "3. 문제2", HANDS h_eval, protocol_v1, 6 pairs x 50):
  8-2    main rp_r2clean_d0_t<seed>,  place off   267/300
  swepl  main rp_r2d0e_t<seed>ema (EMA weights saved as a plain pretrained_model), place on   283/300
         = HANDS local/tools/policy_server_takeover.py SWITCH_ALARM=wide SWITCH_RELEASE=1 SWITCH_PLACE=1

This server answers the same bridge protocol (sim/act_bridge.py) with the same chunks. The only addition: every `infer`
reply also carries `teacher`, the rule state m_t after that query (which model answered, switch / release / place
events, stall and hold timers), read from the rule objects without changing them. `hello` adds `info["teacher"]`
(checkpoint fingerprints, rule constants, source hashes). Clients that ignore the extra keys
(sim/leisaac_act_rollout.py) see exactly what act_policy_server.py would answer.

    python sim/teacher_server.py --name swepl --main_ckpt <.../pretrained_model> --other_ckpt <...> --place_free on
    python sim/teacher_server.py --mock [--place_free on]   # no lerobot / checkpoints: scripted fake policies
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

M_T_VERSION = 2  # 2: + place (place_free state)
PLACE_MODES = ("off", "on", "strict")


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


def rule_params(tk: T.Takeover, place: str) -> dict:
    return {
        "H": T.H, "OPEN": T.OPEN, "CLOSED": T.CLOSED, "HOLD": T.HOLD, "STILL_M": T.STILL_M, "MOVE_M": T.MOVE_M,
        "OPEN_TO": T.OPEN_TO, "OPEN_PER_ROW": T.OPEN_PER_ROW,
        "stall_last_row": tk.director.stall.last_row, "held_last_row": tk.held.last_row, "place": place,
        "takeover_py_sha256": sha256_file(Path(T.__file__)),
        "so101_fk_sha256": sha256_file(Path(T.__file__).with_name("so101_fk.json")),
    } | ({} if tk.place is None else {
        "place_free_py_sha256": sha256_file(Path(T.__file__).with_name("place_free.py")),
        "place_map_sha256": sha256_file(Path(T.__file__).with_name("place_map.npz")),
        "place_strict": bool(tk.place.strict),
    })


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

    The calls whose results Takeover.infer only logs (director.step -> switch event, held.update -> release,
    place.act -> placement record) are wrapped on the instance: same arguments, same return value, the value is kept
    for the report. Everything else is read from the rule objects' attributes after the query."""

    def __init__(self, tk: T.Takeover) -> None:
        self.tk = tk
        self._event, self._fired, self._held_before, self._place = None, None, None, None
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
        if tk.place is not None:
            act = tk.place.act

            def place_act(chunk, state, last):
                sent, event = act(chunk, state, last)
                self._place = (event, sent is not chunk)  # replaced: this answer is (part of) a placement path
                return sent, event

            tk.place.act = place_act

    @property
    def info(self) -> dict:
        return self.tk.info

    def reset(self) -> None:
        self.tk.reset()

    def infer(self, state: np.ndarray, images: dict) -> tuple[np.ndarray, dict]:
        self._event, self._fired, self._held_before, self._place = None, None, None, None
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
            "place": self._place_state(),
        }

    def _place_state(self) -> dict | None:
        p = self.tk.place
        if p is None:
            return None
        ev, replaced = self._place or (None, False)
        ev = ev or {}
        return {
            "why": ev.get("why"),  # kept | not a placement | out of reach | moved (a placement was looked at)
            "done": bool(ev.get("done", False)),  # moved: a path to a free spot starts with this answer
            "replaced": bool(replaced),  # this answer's first H rows come from the placement path, not the model
            "todo": int(len(p.todo)),  # placement rows still to send after this answer
            "dist": ev.get("dist"), "gap": ev.get("gap"), "goal": ev.get("goal"), "rows": ev.get("rows"),
            "seen": p.seen is not None, "seen_q": p.seen_q,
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
    probe = Probe(T.Takeover(main_srv, other_srv, a.place_free))
    probe.tk.info = probe.tk.info | {"teacher": {
        "name": a.name, "m_t_version": M_T_VERSION, "main": fp["main"], "other": fp["other"], "ema": bool(a.ema),
        "place_free": a.place_free, "rules": rule_params(probe.tk, a.place_free), "python": platform.python_version(),
        **versions, "mock": bool(a.mock)}}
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
    ap.add_argument("--name", default="custom", help="teacher label recorded in info / manifest (8-2, swepl, ...)")
    ap.add_argument("--main_ckpt", type=Path, help="everyday policy, .../checkpoints/<step>/pretrained_model")
    ap.add_argument("--other_ckpt", type=Path, help="policy that takes over after a stall")
    ap.add_argument("--ema", action="store_true",
                    help="main: serve pretrained_model_ema next to --main_ckpt (swepl does not: its rp_r2d0e_t*ema run "
                         "dirs hold the EMA weights as a plain pretrained_model)")
    ap.add_argument("--place_free", default="off", choices=PLACE_MODES,
                    help="put a held orange down on a free spot inside the plate (swepl: on)")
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
